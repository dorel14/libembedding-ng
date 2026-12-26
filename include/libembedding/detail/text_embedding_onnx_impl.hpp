/*
 * libembedding - detail/text_embedding_onnx_impl.hpp
 * ONNX backend implementation for text embeddings
 * Include-only header (guarded by LIBEMBEDDING_IMPLEMENTATION)
 *
 * Auteur: David Orel
 * Version: 2.3.1
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_TEXT_EMBEDDING_ONNX_IMPL_HPP
#define LIBEMBEDDING_TEXT_EMBEDDING_ONNX_IMPL_HPP

#ifndef LIBEMBEDDING_IMPLEMENTATION
#error "This header must be included only when LIBEMBEDDING_IMPLEMENTATION is defined"
#endif

#include "../text_embedding.h"
#include "enum_check.hpp"
#include "onnx_session_impl.hpp"
#include "tokenizer_impl.hpp"
#include "pooling.hpp"
#include "normalize.hpp"
#include "batch.hpp"
#include "embedding_cache_impl.hpp"

#ifdef __cplusplus
/* This file is included from inside an extern "C" region (text_embedding_impl.hpp
 * opens one before including the backends). autotune_cache.hpp declares C++
 * overloads, which extern "C" forbids, so the quantization helper is pulled in
 * under C++ linkage: close the enclosing extern "C", include, then reopen it so
 * the rest of this file keeps its original linkage. The C function it defines
 * re-opens extern "C" itself. */
} /* extern "C" */
extern "C++" {
#endif
#include "quantization_auto_entry.hpp"
/* Returns std::vector: needs C++ linkage, like the helper above. */
#include "sparse_batching.hpp"
#include "gguf_lookup.hpp"
#include "onnx_quant_detect.hpp"
#ifdef __cplusplus
}
extern "C" {
#endif

#ifdef __cplusplus
extern "C" {
#endif
#include <cctype>
#include <cstdlib>
#include <cstring>
#ifdef __cplusplus
}
extern "C++" {
#endif
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <filesystem>
#include <memory>
#ifdef __cplusplus
}
extern "C" {
#endif

/* =========================================================================
 * ONNX backend: creation
 * ========================================================================= */

/* llama.cpp path for a registry text model: the GGUF registry entry matching
 * the model's name or code (same lookup as the reranker). `auto_fallback` is
 * true when backend AUTO switches here because the ONNX files are missing:
 * that switch is logged (LIBEMBEDDING_VERBOSE=1) and visible through
 * lembed_text_embedding_backend_name(). On failure the caller's error is
 * preserved for AUTO (the ONNX failure is the one worth reporting). */
static lembed_status_t lembed__text_create_gguf_equivalent(
        const lembed_text_options_t* options,
        bool auto_fallback,
        lembed_text_embedding_t** out) {
    lembed_model_info_t info;
    lembed_status_t s = lembed_get_text_model_info(options->model, &info);
    if (s != LEMBED_OK) return s;

    const lembed_gguf_model_info_t* gguf =
        lembed__gguf_for_model(info.model_name, info.model_code, info.dim);
    if (!gguf || !gguf->gguf_url || !gguf->gguf_url[0]) {
        if (!auto_fallback) {
            lembed::detail::set_error(
                std::string("No GGUF equivalent found for text model '") +
                info.model_name + "' and llama.cpp backend requested");
        }
        return auto_fallback ? LEMBED_ERROR_DOWNLOAD : LEMBED_ERROR_UNSUPPORTED;
    }

    char* path = nullptr;
    s = lembed_resolve_gguf_path(gguf->gguf_url, options->cache_dir, options->offline, &path);
    if (s != LEMBED_OK || !path) return s != LEMBED_OK ? s : LEMBED_ERROR_DOWNLOAD;
    if (auto_fallback) {
        lembed::detail::log_info(
            "libembedding: text model '%s': ONNX model not found, "
            "backend AUTO falls back to llama.cpp with GGUF '%s'\n",
            info.model_name, gguf->name);
    }
    s = lembed_text_embedding_create_from_gguf_path(path, options, out);
    lembed_free_string(path);
    return s;
}

/* T46: a graph with DynamicQuantizeLinear runs one text per ORT call, whatever
 * batch_strategy the caller asked for (see detail/onnx_quant_detect.hpp: its
 * int8 scale spans the whole batch, so batching makes a text's vector depend
 * on its neighbours). Logged under LIBEMBEDDING_VERBOSE=1. */
static void lembed__text_keep_dynamic_quant_sequential(lembed_text_embedding_t* ctx,
                                                       bool dynamic_quant) {
    if (!dynamic_quant || ctx->batch_strategy == LEMBED_BATCH_SEQUENTIAL) return;
    ctx->batch_strategy = LEMBED_BATCH_SEQUENTIAL;
    lembed::detail::log_info(
        "libembedding: text model '%s': dynamic int8 graph, batching disabled "
        "(one text per ONNX run keeps embeddings reproducible)\n",
        ctx->model_name_str.c_str());
}

lembed_status_t lembed_text_embedding_create(
        const lembed_text_options_t* options,
        lembed_text_embedding_t** out) {
    if (!options || !out) return LEMBED_ERROR_INVALID_ARGUMENT;

    /* Enum fields come from the caller: range-check them on their raw value
     * before any enum-typed read (see detail/enum_check.hpp). */
    {
        lembed_status_t es = lembed::detail::check_text_options(options, true);
        if (es != LEMBED_OK) return es;
    }

    /* Explicit llama.cpp: the registry model is served by its GGUF equivalent. */
    if (options->backend == LEMBED_BACKEND_LLAMACPP) {
        return lembed__text_create_gguf_equivalent(options, false, out);
    }

    {
        lembed_status_t ps = lembed::detail::onnx_provider_precheck((int)options->provider);
        if (ps != LEMBED_OK) return ps;
    }

    try {
        lembed_model_info_t info;
        lembed_status_t s = lembed_get_text_model_info(options->model, &info);
        if (s != LEMBED_OK) return s;

        char* model_dir_cstr = nullptr;
        s = lembed_ensure_text_model(options->model, options->cache_dir,
                                     options->show_download_progress,
                                     options->offline, &model_dir_cstr);
        /* AUTO only: ONNX files missing and not obtainable (offline or download
         * failure) -> GGUF equivalent if any. A refused model, a provider error
         * or a broken file stays an error the caller must see. */
        if (s == LEMBED_ERROR_DOWNLOAD && options->backend == LEMBED_BACKEND_AUTO) {
            const std::string onnx_err = lembed_last_error() ? lembed_last_error() : "";
            lembed_text_embedding_t* gctx = nullptr;
            if (lembed__text_create_gguf_equivalent(options, true, &gctx) == LEMBED_OK) {
                *out = gctx;
                return LEMBED_OK;
            }
            lembed::detail::set_error(onnx_err);
        }
        if (s != LEMBED_OK) return s;
        std::string model_dir(model_dir_cstr);
        lembed_free_string(model_dir_cstr);

        std::unique_ptr<lembed_text_embedding_t,
                        decltype(&lembed_text_embedding_free)>
            ctx(new lembed_text_embedding(), &lembed_text_embedding_free);
        ctx->backend_type = LEMBED_BACKEND_ONNX;
        ctx->pooling = (lembed_pooling_t)info.pooling;
        ctx->quantization = (lembed_quantization_t)info.quantization;
        ctx->dim = info.dim;
        /* Explicit option, else sentence_bert_config.json when the model
         * directory has one, else the registry value (the model's
         * max_seq_length, which is what SentenceTransformers/FastEmbed use). */
        ctx->max_length = lembed::detail::resolve_text_max_length(
            options->max_length, model_dir, info.max_tokens);
        ctx->model_name_str = info.model_name;
        ctx->batch_strategy = (lembed_batch_strategy_t)options->batch_strategy;
        ctx->num_threads = lembed::detail::resolve_thread_count(options->num_threads);
        ctx->batch_size = (options->batch_size > 0) ? options->batch_size
                                                     : LEMBED_DEFAULT_BATCH_SIZE;
        ctx->provider = options->provider;
        ctx->device_id = options->device_id;

        if (options->model == LEMBED_TEXT_EMBEDDING_GEMMA_300M) {
            ctx->output_key = "sentence_embedding";
        }

        std::string onnx_path = model_dir + "/" + info.model_file;
        ctx->onnx.session.load_from_file(onnx_path.c_str(),
                                          options->num_threads,
                                          (int)options->provider,
                                          (int)ctx->quantization);
        /* Registry FP32 entries are not scanned: reading a large FP32 file
         * would cost model creation for nothing. Every other registry entry
         * is (quantized files are small and the marker sits in the graph
         * nodes, serialized before the weights). */
        lembed__text_keep_dynamic_quant_sequential(
            ctx.get(), ctx->quantization != LEMBED_QUANTIZATION_NONE &&
                           lembed::detail::onnx_file_uses_dynamic_quantization(onnx_path));

        std::string tok_path = model_dir + "/tokenizer.json";
        ctx->onnx.tokenizer.load_from_file(tok_path, ctx->max_length);

        /* Allocated after the model is loaded so no error path can leak it */
        if (options->cache_size > 0) {
            ctx->cache = new lembed::detail::LRUCache((size_t)options->cache_size, 0);
        }

        lembed__text_update_desc(ctx.get());
        *out = ctx.release();
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        return lembed::detail::onnx_create_status(e, LEMBED_ERROR_ONNX_RUNTIME);
    } catch (...) {
        lembed::detail::set_error("unknown error while creating the text embedding");
        return LEMBED_ERROR_ONNX_RUNTIME;
    }
}

/* =========================================================================
 * Create (v2 - with explicit quantization override)
 * ========================================================================= */

lembed_status_t lembed_text_embedding_create_v2(
        const lembed_text_options_v2_t* options,
        lembed_text_embedding_t** out) {
    if (!options || !out) return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_text_options(&options->base, true);
        if (es == LEMBED_OK) es = lembed::detail::check_quantization(options->quantization);
        if (es != LEMBED_OK) return es;
    }

    /* A requested quantization mode selects a different set of weights, not a
     * different session configuration: each quantized sibling is its own
     * registry entry with its own model_file. It has to be resolved *before*
     * the model is created, otherwise the request silently loads the default
     * file and the override reaches only the ctx field, never the session. */
    lembed_text_options_t base = options->base;
    /* Explicit llama.cpp: quantization variants are ONNX registry entries, the
     * GGUF equivalent is resolved by lembed_text_embedding_create(). */
    if (base.backend == LEMBED_BACKEND_LLAMACPP) {
        return lembed_text_embedding_create(&base, out);
    }
    int requested = (int)options->quantization;
    int resolved = requested;

    if (options->quantization != LEMBED_QUANTIZATION_AUTO) {
        lembed_model_info_t info;
        if (lembed_get_text_model_info(base.model, &info) == LEMBED_OK &&
            (int)info.quantization != requested) {
            int variant = lembed_find_text_model_variant(info.model_name, requested);
            if (variant < 0) return LEMBED_ERROR_MODEL_NOT_FOUND;
            base.model = (lembed_text_model_t)variant;
            resolved = requested;
        }
    } else {
        /* AUTO: benchmark the variants the registry actually ships, once per
         * (model, machine, library version), then reuse the decision. A model
         * with no sibling variants resolves to itself without any measurement:
         * there is nothing to choose between. */
        lembed_model_info_t info;
        if (lembed_get_text_model_info(base.model, &info) == LEMBED_OK) {
            /* "Does this family ship more than one set of weights?" is answered
             * by walking the registry, not by testing a hardcoded list of
             * quantization modes: the list would have to be duplicated from
             * quantization_auto_impl.hpp and would drift the moment a mode is
             * added.
             *
             * It is deliberately computed here rather than through
             * quant_auto_collect_variants(). autotuner.h includes
             * quantization_auto_entry.hpp from *inside* that header's own
             * include, before text_embedding.h is reached, so when this file is
             * compiled in that order its own #include of
             * quantization_auto_entry.hpp is a no-op and any symbol from it would
             * be undeclared. Asking the registry keeps this file free of that
             * dependency. */
            int family_entries = 0;
            for (int k = 0; k < LEMBED_TEXT_MODEL_COUNT; k++) {
                lembed_model_info_t other;
                if (lembed_get_text_model_info((lembed_text_model_t)k, &other) != LEMBED_OK) {
                    continue;
                }
                if (other.model_name == info.model_name) family_entries++;
            }
            /* Exactly one entry means there is nothing to choose between. */
            if (family_entries > 1) {
                lembed_quantization_choice_t choice;
                if (lembed_quantization_auto_select(base.model, base.num_threads,
                                                    base.batch_size, 0, 0,
                                                    &choice) == LEMBED_OK &&
                    choice.variant_model >= 0) {
                    base.model = (lembed_text_model_t)choice.variant_model;
                    resolved = choice.quantization;
                }
                /* On failure we keep the requested entry: AUTO is an
                 * optimisation, not a reason to refuse to load. */
            }
        }
    }

    lembed_status_t s = lembed_text_embedding_create(&base, out);
    if (s != LEMBED_OK || !*out) return s;

    /* Registry entry and request now agree; keep them in sync so ctx never
     * reports a mode the loaded file does not implement.
     *
     * AUTO is a *request*, never a state. It is left untouched here: either the
     * model ships no sibling (nothing to choose between) or the selection failed,
     * and in both cases the weights really loaded are the entry the registry
     * describes. Writing the sentinel through would leave ctx->quantization
     * disagreeing with ctx->desc_v2.quantization, which create() filled from
     * info.quantization before this line, and would report a mode nothing
     * implements. */
    if (resolved != LEMBED_QUANTIZATION_AUTO) {
        (*out)->quantization = (lembed_quantization_t)resolved;
    }
    return LEMBED_OK;
}

lembed_status_t lembed_text_embedding_create_custom(
        const lembed_user_defined_model_t* model,
        lembed_execution_provider_t provider,
        int num_threads,
        lembed_text_embedding_t** out) {
    if (!model || !out || !model->onnx_data || !model->tokenizer_json)
        return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_provider(provider);
        if (es == LEMBED_OK) es = lembed::detail::check_pooling(model->pooling);
        if (es != LEMBED_OK) return es;
    }

    {
        lembed_status_t ps = lembed::detail::onnx_provider_precheck((int)provider);
        if (ps != LEMBED_OK) return ps;
    }

    try {
        std::unique_ptr<lembed_text_embedding_t,
                        decltype(&lembed_text_embedding_free)>
            ctx(new lembed_text_embedding(), &lembed_text_embedding_free);
        ctx->backend_type = LEMBED_BACKEND_ONNX;
        ctx->pooling = model->pooling;
        ctx->quantization = LEMBED_QUANTIZATION_NONE;
        ctx->dim = model->dim;
        ctx->max_length = (model->max_length > 0) ? model->max_length : LEMBED_DEFAULT_MAX_LENGTH;
        ctx->model_name_str = "custom-model";
        ctx->num_threads = lembed::detail::resolve_thread_count(num_threads);
        ctx->batch_size = LEMBED_DEFAULT_BATCH_SIZE;
        ctx->batch_strategy = LEMBED_BATCH_LENGTH_BUCKET;
        ctx->provider = provider;
        ctx->device_id = 0;

        ctx->onnx.session.load_from_memory(model->onnx_data, model->onnx_data_size,
                                            num_threads, (int)provider);
        lembed__text_keep_dynamic_quant_sequential(
            ctx.get(), lembed::detail::onnx_bytes_use_dynamic_quantization(
                           model->onnx_data, model->onnx_data_size));
        std::string tok_blob((const char*)model->tokenizer_json, model->tokenizer_json_size);
        ctx->onnx.tokenizer.load_from_blob(tok_blob, ctx->max_length);

        lembed__text_update_desc(ctx.get());
        *out = ctx.release();
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        return lembed::detail::onnx_create_status(e, LEMBED_ERROR_ONNX_RUNTIME);
    } catch (...) {
        lembed::detail::set_error("unknown error while creating the text embedding");
        return LEMBED_ERROR_ONNX_RUNTIME;
    }
}

/* =========================================================================
 * ONNX embed with batch strategy support
 * ========================================================================= */

static lembed_status_t lembed__onnx_embed(
        lembed_text_embedding_t* ctx,
        const char* const* texts,
        int num_texts,
        int batch_size,
        float* result_data,
        int* batches_run = nullptr) {
    int dim = ctx->dim;

    /* Prepare indices based on batch strategy */
    std::vector<int> indices(num_texts);
    for (int i = 0; i < num_texts; i++) indices[i] = i;

    std::vector<int> token_counts;
    if (ctx->batch_strategy == LEMBED_BATCH_LENGTH_BUCKET && num_texts > 1) {
        /* Pre-tokenize to get actual token counts, then sort by length */
        token_counts.resize(num_texts);
        for (int i = 0; i < num_texts; i++) {
            token_counts[i] = (int)ctx->onnx.tokenizer.encode(texts[i]).size();
        }
        std::sort(indices.begin(), indices.end(),
            [&token_counts](int a, int b) {
                return token_counts[a] > token_counts[b];
            });
    }

    int effective_batch = (ctx->batch_strategy == LEMBED_BATCH_SEQUENTIAL) ? 1 : batch_size;
    const bool bucketed = ctx->batch_strategy == LEMBED_BATCH_LENGTH_BUCKET && num_texts > 1;
    int batches = 0;

    for (int start = 0; start < num_texts;) {
        lembed::detail::BatchRange range;
        range.start = start;
        if (bucketed) {
            /* Sorted longest first, so the batch is padded to its first text:
             * cap batch * padded width, not only the number of texts. With the
             * default batch of 256 the whole corpus used to be one batch padded
             * to its longest text. */
            range.end = (int)lembed::detail::sparse_batch_end(
                (size_t)start, (size_t)num_texts,
                (size_t)std::min(ctx->max_length, token_counts[indices[start]]),
                effective_batch, lembed::detail::kDenseMaxBatchTokens);
        } else {
            range.end = std::min(start + std::max(1, effective_batch), num_texts);
        }
        start = range.end;
        batches++;
        int bsz = range.end - range.start;

        /* Tokenize batch (in sorted order if bucketing) */
        std::vector<std::string> batch_texts;
        batch_texts.reserve(bsz);
        for (int i = range.start; i < range.end; i++) {
            batch_texts.push_back(texts[indices[i]]);
        }

        auto enc = ctx->onnx.tokenizer.encode_batch(batch_texts);
        int seq_len = enc.seq_length;
        size_t flat_size = (size_t)bsz * seq_len;
        ctx->ids_buf_.resize(flat_size);
        ctx->mask_buf_.resize(flat_size);
        ctx->type_buf_.assign(flat_size, 0);

        for (int i = 0; i < bsz; i++) {
            for (int j = 0; j < seq_len; j++) {
                ctx->ids_buf_[i * seq_len + j] = enc.input_ids[i][j];
                ctx->mask_buf_[i * seq_len + j] = enc.attention_mask[i][j];
                if ((int)enc.token_type_ids[i].size() > j)
                    ctx->type_buf_[i * seq_len + j] = enc.token_type_ids[i][j];
            }
        }

        int oi = ctx->output_key.empty()
            ? ctx->onnx.session.select_output()
            : ctx->onnx.session.select_output(ctx->output_key.c_str());

        auto outputs = ctx->onnx.session.run(
            ctx->ids_buf_.data(), ctx->mask_buf_.data(), ctx->type_buf_.data(),
            bsz, seq_len, oi);
        auto& output = outputs[0];

        int ndim = (int)output.shape.size();
        int out_batch = (int)output.shape[0];
        int out_seq = (ndim >= 3) ? (int)output.shape[1] : 0;
        int out_dim = (ndim >= 3) ? (int)output.shape[2] :
                    (ndim == 2) ? (int)output.shape[1] : dim;

        ctx->pooled_buf_.resize((size_t)bsz * out_dim);
        if (ctx->pooling == LEMBED_POOLING_CLS) {
            lembed::detail::pool_cls(output.data.data(),
                out_batch, out_seq, out_dim, ndim, ctx->pooled_buf_.data());
        } else {
            lembed::detail::pool_mean(output.data.data(), ctx->mask_buf_.data(),
                out_batch, out_seq, out_dim, ndim, ctx->pooled_buf_.data());
        }

        lembed::detail::l2_normalize(ctx->pooled_buf_.data(), bsz, out_dim);

        /* Copy to output (reorder back to original positions) */
        for (int i = 0; i < bsz; i++) {
            int orig_idx = indices[range.start + i];
            std::memcpy(result_data + orig_idx * dim,
                       ctx->pooled_buf_.data() + i * dim,
                       dim * sizeof(float));
        }
    }

    if (batches_run) *batches_run = batches;
    return LEMBED_OK;
}

/* =========================================================================
 * ONNX stream implementation (extracted for clarity)
 * ========================================================================= */

static lembed_status_t lembed__onnx_embed_stream(
        lembed_text_embedding_t* ctx,
        const char* const* texts,
        int num_texts,
        int batch_size,
        void (*callback)(const float* embedding, int dim, void* userdata),
        void* userdata) {
    int dim = ctx->dim;
    int num_batches = lembed::detail::batch_count(num_texts, batch_size);

    for (int bi = 0; bi < num_batches; bi++) {
        auto range = lembed::detail::get_batch(bi, num_texts, batch_size);
        int bsz = range.end - range.start;

        std::vector<std::string> batch_texts;
        batch_texts.reserve(bsz);
        for (int i = range.start; i < range.end; i++)
            batch_texts.push_back(texts[i]);

        auto enc = ctx->onnx.tokenizer.encode_batch(batch_texts);
        int seq_len = enc.seq_length;
        size_t flat_size = (size_t)bsz * seq_len;
        ctx->ids_buf_.resize(flat_size);
        ctx->mask_buf_.resize(flat_size);
        ctx->type_buf_.assign(flat_size, 0);

        for (int i = 0; i < bsz; i++) {
            for (int j = 0; j < seq_len; j++) {
                ctx->ids_buf_[i * seq_len + j] = enc.input_ids[i][j];
                ctx->mask_buf_[i * seq_len + j] = enc.attention_mask[i][j];
                if ((int)enc.token_type_ids[i].size() > j)
                    ctx->type_buf_[i * seq_len + j] = enc.token_type_ids[i][j];
            }
        }

        int oi = ctx->output_key.empty()
            ? ctx->onnx.session.select_output()
            : ctx->onnx.session.select_output(ctx->output_key.c_str());

        auto outputs = ctx->onnx.session.run(
            ctx->ids_buf_.data(), ctx->mask_buf_.data(), ctx->type_buf_.data(),
            bsz, seq_len, oi);

        auto& output = outputs[0];
        int ndim = (int)output.shape.size();
        int out_batch = (int)output.shape[0];
        int out_seq = (ndim >= 3) ? (int)output.shape[1] : 0;
        int out_dim = (ndim >= 3) ? (int)output.shape[2] :
                    (ndim == 2) ? (int)output.shape[1] : dim;

        ctx->pooled_buf_.resize((size_t)bsz * out_dim);
        if (ctx->pooling == LEMBED_POOLING_CLS) {
            lembed::detail::pool_cls(output.data.data(),
                out_batch, out_seq, out_dim, ndim, ctx->pooled_buf_.data());
        } else {
            lembed::detail::pool_mean(output.data.data(), ctx->mask_buf_.data(),
                out_batch, out_seq, out_dim, ndim, ctx->pooled_buf_.data());
        }

        lembed::detail::l2_normalize(ctx->pooled_buf_.data(), bsz, out_dim);

        for (int i = 0; i < bsz; i++) {
            callback(ctx->pooled_buf_.data() + (size_t)i * out_dim, dim, userdata);
        }
    }

    return LEMBED_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* LIBEMBEDDING_TEXT_EMBEDDING_ONNX_IMPL_HPP */
