/*
 * libembedding - detail/reranker_impl.hpp
 * Reranker C++ implementation (ONNX + llama.cpp backends)
 * Include-only header (included from reranker.h when LIBEMBEDDING_IMPLEMENTATION is defined)
 *
 * Auteur: David Orel
 * Version: 2.3.1
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_DETAIL_RERANKER_IMPL_HPP
#define LIBEMBEDDING_DETAIL_RERANKER_IMPL_HPP

#ifndef LIBEMBEDDING_IMPLEMENTATION
#error "This header must be included only when LIBEMBEDDING_IMPLEMENTATION is defined"
#endif

#include "../model_registry.h"
#include "../downloader.h"
#include "enum_check.hpp"
#include "model_loader_impl.hpp"
#include "onnx_session_impl.hpp"
#include "tokenizer_impl.hpp"
#include "batch.hpp"
#include "sparse_batching.hpp"
#include "embedding_cache_impl.hpp"
#include "log.hpp"
#include "gguf_lookup.hpp"
#include "onnx_quant_detect.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <atomic>
#include <exception>
#include <filesystem>
#include <mutex>
#include <thread>

/**
 * @brief Reranker context struct (ONNX + llama.cpp backends).
 *
 * Contains ONNX backend (session + tokenizer), llama.cpp backend (session),
 * quantization config, runtime metadata, stats counters, and optional LRU cache
 * for query+document scoring.
 */
struct lembed_reranker {
    lembed_backend_t backend_type;

    /* ONNX backend */
    struct OnnxBackend {
        lembed::detail::OnnxSession session;
        lembed::detail::TokenizerWrapper tokenizer;
    } onnx;

    /* llama.cpp backend */
    struct LlamaBackend {
        lembed::detail::LlamaSession session;
    } llama;

    lembed_quantization_t quantization;
    int max_length;

    /* True when the model's scores change with padding despite the attention
     * mask (see lembed__reranker_padding_sensitive): batches then only group
     * pairs of identical token length, i.e. are never padded. */
    bool padding_sensitive = false;

    /* True when the ONNX graph quantizes its activations at run time
     * (DynamicQuantizeLinear, see detail/onnx_quant_detect.hpp): the scale is
     * computed over the whole batch tensor, so a pair's score would depend on
     * the other pairs of its batch. Every pair then runs alone, which keeps
     * scores reproducible and the query+document cache key valid (T46). */
    bool one_pair_per_run = false;

    /* With one_pair_per_run on the CPU: the session runs on one thread and
     * this many pairs run at once, each from its own calling thread. A
     * 30-token pair keeps two threads busy only part of the time: on 2 cores,
     * 20 such pairs take 0.77x the time of the sequential 2-thread runs, with
     * bit-identical scores (gte-multilingual-reranker-base int8). 1 = off. */
    int pair_workers = 1;

    /* Runtime metadata for introspection */
    std::string model_name_str;
    int num_threads;
    int batch_size;
    lembed_execution_provider_t provider;
    int device_id;
    lembed_model_desc_t desc;
    lembed_model_desc_v2_t desc_v2;

    /* Stats counters */
    uint64_t texts_embedded = 0;
    uint64_t batches_run = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    double   total_latency_ms = 0.0;
    int      stats_calls = 0;

    /* Embedding cache (for re-ranked query results) */
    lembed::detail::LRUCache* cache = nullptr;

    /* Thread safety (docs/en/advanced_usage.md, "Thread safety"). The ONNX
     * tokenizer writes per-instance scratch strings and the GGUF backend
     * shares one llama_context, so calls on one context are serialised;
     * stats_mutex guards the counters so the stats getters never wait for an
     * inference. Lock order: call_mutex, then stats_mutex. */
    std::mutex call_mutex;
    mutable std::mutex stats_mutex;
};

#include "reranker_llama_impl.hpp"

/* Rerankers whose ONNX export is not padding-invariant.
 *
 * Measured (24 pairs of 2-400 words, batched vs reranked alone): the scores of
 * jina-reranker-v1-turbo-en (JinaBERT, ALiBi), FP32 and quantized, move by up
 * to 0.36 logit for every padded pair, while bge-reranker-base and
 * jina-reranker-v2-base-multilingual are bit-identical. Rerunning those pairs
 * unpadded costs no measurable throughput on that model (1 query x 64 docs:
 * 38-40 docs/s alone vs 25-42 batched, FP32). Matched on the repo name, so a
 * local copy of the model is covered too. */
static bool lembed__reranker_padding_sensitive(const std::string& id) {
    std::string s = id;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    return s.find("jina-reranker-v1-turbo") != std::string::npos;
}

/* Dynamic int8 graph: run every pair alone (see one_pair_per_run). */
static void lembed__reranker_keep_dynamic_quant_sequential(lembed_reranker_t* ctx,
                                                           bool dynamic_quant) {
    if (!dynamic_quant) return;
    ctx->one_pair_per_run = true;
    /* CPU only: other providers run the graph themselves. */
    if (ctx->provider == LEMBED_PROVIDER_CPU && ctx->num_threads > 1)
        ctx->pair_workers = ctx->num_threads;
    lembed::detail::log_info(
        "libembedding: reranker '%s': dynamic int8 graph, one pair per ONNX run, "
        "%d at once\n", ctx->model_name_str.c_str(), ctx->pair_workers);
}

/* Intra-op threads of the ONNX session: one when the pairs run side by side
 * (pair_workers), else the caller's setting (0 = auto). */
static int lembed__reranker_session_threads(const lembed_reranker_t* ctx, int requested) {
    return ctx->pair_workers > 1 ? 1 : requested;
}

static bool lembed__path_ends_with_gguf(const char* path) {
    if (!path) return false;
    std::string p = path;
    std::transform(p.begin(), p.end(), p.begin(), ::tolower);
    /* 5 characters: comparing a 4-character suffix with ".gguf" never matched,
     * so lembed_reranker_create_from_path() sent every .gguf file down the
     * ONNX directory path ("Cannot open file: <file>.gguf/model.onnx"). */
    return p.size() > 5 && p.substr(p.size() - 5) == ".gguf";
}

static lembed_status_t lembed__reranker_create_onnx_impl(
        const lembed_reranker_options_t* options,
        lembed_quantization_t quantization,
        int quantization_from_options,
        lembed_reranker_t** out) {
    lembed_reranker_t* ctx = nullptr;
    char* model_dir_cstr = nullptr;
    lembed_status_t s = LEMBED_OK;
    std::string model_dir;

    s = lembed::detail::onnx_provider_precheck((int)options->provider);
    if (s != LEMBED_OK) return s;

    try {
        lembed_model_info_t info;
        s = lembed_get_reranker_model_info(options->model, &info);
        if (s != LEMBED_OK) return s;

        s = lembed_ensure_reranker_model(options->model, options->cache_dir,
                                         options->show_download_progress,
                                         options->offline, &model_dir_cstr);
        if (s != LEMBED_OK) return s;
        model_dir = model_dir_cstr;
        lembed_free_string(model_dir_cstr);
        model_dir_cstr = nullptr;

        ctx = new lembed_reranker();
        ctx->backend_type = LEMBED_BACKEND_ONNX;
        ctx->quantization = quantization_from_options
            ? quantization
            : (lembed_quantization_t)info.quantization;
        ctx->max_length = (options->max_length > 0) ? options->max_length : info.max_tokens;
        ctx->model_name_str = info.model_name;
        ctx->padding_sensitive = lembed__reranker_padding_sensitive(info.model_code) ||
                                 lembed__reranker_padding_sensitive(info.model_name);
        ctx->num_threads = lembed::detail::resolve_thread_count(options->num_threads);
        ctx->batch_size = (options->batch_size > 0) ? options->batch_size
                                                     : LEMBED_DEFAULT_BATCH_SIZE;
        ctx->provider = options->provider;
        ctx->device_id = options->device_id;

        if (options->cache_size > 0) {
            ctx->cache = new lembed::detail::LRUCache((size_t)options->cache_size, 0);
        }

        std::string onnx_path = model_dir + "/" + info.model_file;
        /* Only quantized registry entries are scanned: an FP32 export has no
         * DynamicQuantizeLinear, and jina v2 is a 1.1 GB file. The registry
         * tag decides, not the v2 option, which defaults to NONE in Python.
         * Scanned before the session is made: it decides its thread count. */
        lembed__reranker_keep_dynamic_quant_sequential(
            ctx, info.quantization != LEMBED_QUANTIZATION_NONE &&
                     lembed::detail::onnx_file_uses_dynamic_quantization(onnx_path));
        ctx->onnx.session.load_from_file(onnx_path.c_str(),
                                         lembed__reranker_session_threads(ctx, options->num_threads),
                                         (int)options->provider,
                                         (int)ctx->quantization);

        std::string tok_path = model_dir + "/tokenizer.json";
        ctx->onnx.tokenizer.load_from_file(tok_path, ctx->max_length);

        ctx->desc.name = ctx->model_name_str.c_str();
        ctx->desc.dimension = 0;
        ctx->desc.max_length = ctx->max_length;
        ctx->desc.pooling = LEMBED_POOLING_MEAN;
        ctx->desc.num_threads = ctx->num_threads;
        ctx->desc.batch_size = ctx->batch_size;
        ctx->desc.provider = ctx->provider;
        ctx->desc.device_id = ctx->device_id;
        ctx->desc_v2.base = ctx->desc;
        ctx->desc_v2.quantization = (int)ctx->quantization;
        ctx->desc_v2.cache_size = ctx->cache ? (int)ctx->cache->capacity() : 0;

        *out = ctx;
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        if (ctx) {
            delete ctx->cache;
            delete ctx;
        }
        if (model_dir_cstr) lembed_free_string(model_dir_cstr);
        return lembed::detail::onnx_create_status(e, LEMBED_ERROR_ONNX_RUNTIME);
    } catch (...) {
        lembed::detail::set_error("unknown error while creating the reranker");
        if (ctx) {
            delete ctx->cache;
            delete ctx;
        }
        if (model_dir_cstr) lembed_free_string(model_dir_cstr);
        return LEMBED_ERROR_ONNX_RUNTIME;
    }
}

/* llama.cpp path for a registry reranker: the GGUF registry entry matching the
 * model's name or code. `auto_fallback` is true when the caller asked for
 * LEMBED_BACKEND_AUTO and the ONNX model was not found: that switch of backend
 * is kept (decision D3) but made visible, through a log line here
 * (LIBEMBEDDING_VERBOSE=1) and through lembed_reranker_backend_name(). */
static lembed_status_t lembed__reranker_create_gguf_impl(
        const lembed_reranker_options_t* options,
        bool auto_fallback,
        lembed_reranker_t** out) {
    lembed_model_info_t info;
    if (lembed_get_reranker_model_info(options->model, &info) == LEMBED_OK) {
        /* Exact model_code match first, display-name substring as last resort */
        const lembed_gguf_model_info_t* gguf_info =
            lembed__gguf_for_model(info.model_name, info.model_code, 0);
        if (gguf_info && gguf_info->gguf_url && gguf_info->gguf_url[0]) {
            if (!auto_fallback) {
                return lembed_reranker_create_from_gguf_path(gguf_info->gguf_url, options, out);
            }
            lembed::detail::log_info(
                "libembedding: reranker '%s': ONNX model not found, "
                "backend AUTO falls back to llama.cpp with GGUF '%s'\n",
                info.model_name, gguf_info->name);
            const std::string onnx_err = lembed_last_error() ? lembed_last_error() : "";
            lembed_status_t gs =
                lembed_reranker_create_from_gguf_path(gguf_info->gguf_url, options, out);
            if (gs == LEMBED_ERROR_UNSUPPORTED) {
                /* The GGUF exists but cannot score this model faithfully (or
                 * at all): the real problem is still the missing ONNX model,
                 * so report that, with the reason the fallback was refused. */
                const std::string gguf_err = lembed_last_error() ? lembed_last_error() : "";
                lembed::detail::set_error(onnx_err + " (the llama.cpp fallback was refused: " +
                                          gguf_err + ")");
                return LEMBED_ERROR_MODEL_NOT_FOUND;
            }
            return gs;
        }
    }
    if (!auto_fallback) {
        lembed::detail::set_error("No GGUF model found for reranker and llama.cpp backend requested");
    }
    return LEMBED_ERROR_MODEL_NOT_FOUND;
}

lembed_status_t lembed_reranker_create(
        const lembed_reranker_options_t* options,
        lembed_reranker_t** out) {
    if (!options || !out) return LEMBED_ERROR_INVALID_ARGUMENT;

    /* Enum fields come from the caller: range-check them on their raw value
     * before any enum-typed read (see detail/enum_check.hpp). */
    {
        lembed_status_t es = lembed::detail::check_reranker_options(options, true);
        if (es != LEMBED_OK) return es;
    }
    lembed_backend_t backend = options->backend;

    if (backend == LEMBED_BACKEND_LLAMACPP) {
        return lembed__reranker_create_gguf_impl(options, false, out);
    }

    /* ONNX, explicit or AUTO */
    lembed_status_t s = lembed__reranker_create_onnx_impl(
        options, LEMBED_QUANTIZATION_NONE, 0, out);
    /* Only AUTO falls back, and only when the ONNX model is missing: an
     * unavailable provider (LEMBED_ERROR_UNSUPPORTED) or a broken model is an
     * error the caller must see, not a reason to switch runtime. */
    if (s == LEMBED_OK || backend == LEMBED_BACKEND_ONNX ||
        s != LEMBED_ERROR_MODEL_NOT_FOUND) {
        return s;
    }
    return lembed__reranker_create_gguf_impl(options, true, out);
}

lembed_status_t lembed_reranker_create_v2(
        const lembed_reranker_options_v2_t* options,
        lembed_reranker_t** out) {
    if (!options || !out) return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_reranker_options(&options->base, true);
        if (es == LEMBED_OK) es = lembed::detail::check_quantization(options->quantization);
        if (es != LEMBED_OK) return es;
    }
    lembed_reranker_options_t base = options->base;
    if (base.backend == LEMBED_BACKEND_LLAMACPP) {
        return lembed_reranker_create(&base, out);
    }
    lembed_status_t s = lembed__reranker_create_onnx_impl(
        &base, (lembed_quantization_t)options->quantization, 1, out);
    /* Same fallback rule as lembed_reranker_create(). This used to call
     * lembed_reranker_create() again after a *successful* AUTO load, which
     * loaded the model a second time, leaked the first context and dropped the
     * requested quantization; and it never fell back when the ONNX model was
     * missing. */
    if (s == LEMBED_OK || base.backend != LEMBED_BACKEND_AUTO ||
        s != LEMBED_ERROR_MODEL_NOT_FOUND) {
        return s;
    }
    return lembed__reranker_create_gguf_impl(&base, true, out);
}

lembed_status_t lembed_reranker_create_from_path(
        const char* path,
        const lembed_reranker_options_t* options,
        lembed_reranker_t** out) {
    if (!path || !path[0] || !options || !out) return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_reranker_options(options, false);
        if (es != LEMBED_OK) return es;
    }

    if (lembed__path_ends_with_gguf(path)) {
        return lembed_reranker_create_from_gguf_path(path, options, out);
    }

    {
        lembed_status_t ps = lembed::detail::onnx_provider_precheck((int)options->provider);
        if (ps != LEMBED_OK) return ps;
    }

    lembed_reranker_t* ctx = nullptr;

    try {
        std::string onnx_data = lembed::detail::read_file_to_string(
            lembed::detail::local_onnx_model_path(path));
        std::string tok_data = lembed::detail::read_file_to_string(
            std::string(path) + "/tokenizer.json");

        std::string config_path = std::string(path) + "/config.json";
        int dim = 0, max_len = 0;
        if (lembed::detail::file_exists(config_path)) {
            std::string config_data = lembed::detail::read_file_to_string(config_path);
            lembed::detail::parse_config_json(config_data, &dim, &max_len);
        }

        /* The caller's length wins, as from the registry. */
        int max_length = (options->max_length > 0) ? options->max_length :
                         (max_len > 0) ? max_len : LEMBED_DEFAULT_MAX_LENGTH;

        ctx = new lembed_reranker();
        ctx->backend_type = LEMBED_BACKEND_ONNX;
        ctx->quantization = LEMBED_QUANTIZATION_NONE;
        ctx->max_length = max_length;
        ctx->model_name_str = path;
        ctx->padding_sensitive = lembed__reranker_padding_sensitive(path);
        ctx->num_threads = lembed::detail::resolve_thread_count(options->num_threads);
        ctx->batch_size = (options->batch_size > 0) ? options->batch_size
                                                     : LEMBED_DEFAULT_BATCH_SIZE;
        ctx->provider = options->provider;
        ctx->device_id = options->device_id;

        if (options->cache_size > 0) {
            ctx->cache = new lembed::detail::LRUCache((size_t)options->cache_size, 0);
        }

        /* A local directory has no registry tag: the bytes are already in
         * memory, so the whole graph is scanned, before the session is made
         * since it decides its thread count. */
        lembed__reranker_keep_dynamic_quant_sequential(
            ctx, lembed::detail::onnx_bytes_use_dynamic_quantization(
                     onnx_data.data(), onnx_data.size()));
        ctx->onnx.session.load_from_memory(
            (const void*)onnx_data.data(), onnx_data.size(),
            lembed__reranker_session_threads(ctx, options->num_threads),
            (int)options->provider, (int)ctx->quantization);

        ctx->onnx.tokenizer.load_from_blob(tok_data, ctx->max_length);

        ctx->desc.name = ctx->model_name_str.c_str();
        ctx->desc.dimension = 0;
        ctx->desc.max_length = ctx->max_length;
        ctx->desc.pooling = LEMBED_POOLING_MEAN;
        ctx->desc.num_threads = ctx->num_threads;
        ctx->desc.batch_size = ctx->batch_size;
        ctx->desc.provider = ctx->provider;
        ctx->desc.device_id = ctx->device_id;
        ctx->desc_v2.base = ctx->desc;
        ctx->desc_v2.quantization = (int)ctx->quantization;
        ctx->desc_v2.cache_size = ctx->cache ? (int)ctx->cache->capacity() : 0;

        *out = ctx;
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        if (ctx) {
            delete ctx->cache;
            delete ctx;
        }
        return lembed::detail::onnx_create_status(e, LEMBED_ERROR_IO);
    } catch (...) {
        lembed::detail::set_error("unknown error while loading the reranker model");
        if (ctx) {
            delete ctx->cache;
            delete ctx;
        }
        return LEMBED_ERROR_IO;
    }
}

lembed_status_t lembed_reranker_rerank(
        lembed_reranker_t* ctx,
        const char* query,
        const char* const* documents,
        int num_documents,
        int batch_size,
        lembed_rerank_results_t* result) {
    if (!ctx || !query || !documents || num_documents <= 0 || !result)
        return LEMBED_ERROR_INVALID_ARGUMENT;

    if (batch_size <= 0) batch_size = ctx->batch_size;

    /* One call at a time per context: see call_mutex. */
    std::lock_guard<std::mutex> call_lock(ctx->call_mutex);

    try {
        auto t_start = std::chrono::high_resolution_clock::now();

        std::vector<float> all_scores(num_documents, 0.0f);
        std::vector<int> miss_indices;
        miss_indices.reserve(num_documents);

        if (ctx->cache) {
            uint64_t hits = 0;
            for (int i = 0; i < num_documents; i++) {
                std::string key = std::string(query) + "\n" + documents[i];
                std::vector<float> cached;
                if (ctx->cache->get_copy(key, cached) && cached.size() == 1) {
                    all_scores[i] = cached[0];
                    hits++;
                } else {
                    miss_indices.push_back(i);
                }
            }
            std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
            ctx->cache_hits += hits;
            ctx->cache_misses += (uint64_t)miss_indices.size();
        } else {
            miss_indices.reserve(num_documents);
            for (int i = 0; i < num_documents; i++) {
                miss_indices.push_back(i);
            }
            std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
            ctx->cache_misses += num_documents;
        }

        int onnx_batches = 0; /* batches the ONNX path actually ran */
        if (!miss_indices.empty()) {
            if (ctx->backend_type == LEMBED_BACKEND_LLAMACPP) {
                std::vector<const char*> miss_docs;
                miss_docs.reserve(miss_indices.size());
                for (int idx : miss_indices) miss_docs.push_back(documents[idx]);
                std::vector<float> miss_scores(miss_indices.size());
                lembed__llama_rerank(ctx, query, miss_docs.data(),
                                     (int)miss_docs.size(), batch_size, miss_scores);
                for (size_t i = 0; i < miss_indices.size(); i++) {
                    all_scores[miss_indices[i]] = miss_scores[i];
                    if (ctx->cache) {
                        ctx->cache->put(std::string(query) + "\n" + documents[miss_indices[i]],
                                        &miss_scores[i], 1);
                    }
                }
            } else {
                /* Pairs are sorted longest first and each batch is bounded by
                 * padded tokens, not only by pair count: with the default batch
                 * of 256 a whole request used to be one batch padded to its
                 * longest pair (same defect, same fix as the dense path). */
                const int n_miss = (int)miss_indices.size();
                /* Real sequence pair (post_processor template, segment ids). */
                std::vector<std::vector<int>> pair_ids((size_t)n_miss);
                std::vector<std::vector<int>> pair_types((size_t)n_miss);
                std::vector<int> pair_tokens((size_t)n_miss, 0);
                for (int i = 0; i < n_miss; i++) {
                    ctx->onnx.tokenizer.encode_pair(query, documents[miss_indices[i]],
                                                    pair_ids[(size_t)i], pair_types[(size_t)i]);
                    pair_tokens[(size_t)i] = std::min(ctx->max_length,
                                                      (int)pair_ids[(size_t)i].size());
                }
                std::vector<int> order((size_t)n_miss);
                for (int i = 0; i < n_miss; i++) order[(size_t)i] = i;
                std::stable_sort(order.begin(), order.end(), [&pair_tokens](int a, int b) {
                    return pair_tokens[(size_t)a] > pair_tokens[(size_t)b];
                });
                const int max_batch_tokens = lembed::detail::kRerankMaxBatchTokens;

                /* Scores the pairs order[rs, re) in one ONNX run. Touches only
                 * their own all_scores slots, so runs may go side by side. */
                auto score_range = [&](int rs, int re) {
                    int bsz = re - rs;

                    std::vector<std::vector<int>> b_ids, b_types;
                    b_ids.reserve(bsz);
                    b_types.reserve(bsz);
                    for (int i = rs; i < re; i++) {
                        b_ids.push_back(pair_ids[(size_t)order[(size_t)i]]);
                        b_types.push_back(pair_types[(size_t)order[(size_t)i]]);
                    }

                    auto enc = ctx->onnx.tokenizer.encode_batch(b_ids, &b_types);
                    int seq_len = enc.seq_length;

                    std::vector<int64_t> ids_flat(bsz * seq_len);
                    std::vector<int64_t> mask_flat(bsz * seq_len);
                    std::vector<int64_t> type_flat(bsz * seq_len, 0);

                    for (int i = 0; i < bsz; i++) {
                        for (int j = 0; j < seq_len; j++) {
                            ids_flat[i * seq_len + j] = enc.input_ids[i][j];
                            mask_flat[i * seq_len + j] = enc.attention_mask[i][j];
                            type_flat[i * seq_len + j] = enc.token_type_ids[i][j];
                        }
                    }

                    auto outputs = ctx->onnx.session.run(
                        ids_flat.data(), mask_flat.data(), type_flat.data(),
                        bsz, seq_len);

                    auto& output = outputs[0];
                    for (int i = 0; i < bsz; i++) {
                        int doc_idx = miss_indices[order[(size_t)(rs + i)]];
                        all_scores[doc_idx] = output.data[i * ((int)output.shape.back())];
                    }
                };

                const int workers = ctx->one_pair_per_run
                                        ? std::min(ctx->pair_workers, n_miss) : 1;
                if (workers > 1) {
                    /* Every pair alone (dynamic int8), several at once: each
                     * worker takes the next pair, longest first, so they end
                     * together. The scores are those of sequential runs. */
                    std::atomic<int> next(0);
                    std::exception_ptr failure;
                    std::mutex failure_mutex;
                    auto work = [&]() {
                        try {
                            for (int i = next++; i < n_miss; i = next++) score_range(i, i + 1);
                        } catch (...) {
                            std::lock_guard<std::mutex> lock(failure_mutex);
                            if (!failure) failure = std::current_exception();
                            next = n_miss; /* the others stop at their next pair */
                        }
                    };
                    std::vector<std::thread> pool;
                    pool.reserve((size_t)workers - 1);
                    for (int w = 1; w < workers; w++) pool.emplace_back(work);
                    work();
                    for (auto& t : pool) t.join();
                    if (failure) std::rethrow_exception(failure);
                    onnx_batches = n_miss;
                } else {
                    for (int start = 0; start < n_miss;) {
                        const int first_len = pair_tokens[(size_t)order[(size_t)start]];
                        int end = (int)lembed::detail::sparse_batch_end(
                            (size_t)start, (size_t)n_miss, (size_t)first_len, batch_size,
                            max_batch_tokens);
                        if (ctx->one_pair_per_run) {
                            end = start + 1;
                        } else if (ctx->padding_sensitive) {
                            /* Never pad: keep only the pairs as long as the first. */
                            int same = start + 1;
                            while (same < end && pair_tokens[(size_t)order[(size_t)same]] == first_len)
                                same++;
                            end = same;
                        }
                        score_range(start, end);
                        start = end;
                        onnx_batches++;
                    }
                }

                if (ctx->cache) {
                    for (int idx : miss_indices) {
                        ctx->cache->put(std::string(query) + "\n" + documents[idx],
                                        &all_scores[idx], 1);
                    }
                }
            }
        }

        result->count = num_documents;
        result->items = (lembed_rerank_result_t*)malloc(
            num_documents * sizeof(lembed_rerank_result_t));
        if (!result->items) return LEMBED_ERROR_OUT_OF_MEMORY;

        for (int i = 0; i < num_documents; i++) {
            result->items[i].index = i;
            result->items[i].score = all_scores[i];
        }

        std::sort(result->items, result->items + num_documents,
                  [](const lembed_rerank_result_t& a, const lembed_rerank_result_t& b) {
                      return a.score > b.score;
                  });

        auto t_end = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
        ctx->texts_embedded += num_documents;
        ctx->batches_run += (ctx->backend_type == LEMBED_BACKEND_LLAMACPP)
                                ? (uint64_t)lembed::detail::batch_count((int)miss_indices.size(),
                                                                        batch_size)
                                : (uint64_t)onnx_batches;
        ctx->total_latency_ms += elapsed_ms;
        ctx->stats_calls++;

        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        return LEMBED_ERROR_ONNX_RUNTIME;
    }
}

const lembed_model_desc_t* lembed_reranker_desc(const lembed_reranker_t* ctx) {
    return ctx ? &ctx->desc : nullptr;
}

const lembed_model_desc_v2_t* lembed_reranker_desc_v2(const lembed_reranker_t* ctx) {
    return ctx ? &ctx->desc_v2 : nullptr;
}

const char* lembed_reranker_model_name(const lembed_reranker_t* ctx) {
    return ctx ? ctx->model_name_str.c_str() : nullptr;
}

int lembed_reranker_max_length(const lembed_reranker_t* ctx) {
    return ctx ? ctx->max_length : 0;
}

const char* lembed_reranker_backend_name(const lembed_reranker_t* ctx) {
    if (!ctx) return nullptr;
    return ctx->backend_type == LEMBED_BACKEND_LLAMACPP ? "llama.cpp" : "onnxruntime";
}

const char* lembed_reranker_effective_provider(const lembed_reranker_t* ctx) {
    if (!ctx) return nullptr;
    /* The llama.cpp reranker is always loaded with n_gpu_layers = 0
     * (reranker_llama_impl.hpp), so it runs on the ggml CPU backend. An ONNX
     * context exists only if its provider could be attached: an unavailable
     * one fails the create with LEMBED_ERROR_UNSUPPORTED. */
    if (ctx->backend_type == LEMBED_BACKEND_LLAMACPP) return "CPU";
    return lembed_execution_provider_name((int)ctx->provider);
}

void lembed_reranker_stats(const lembed_reranker_t* ctx, lembed_stats_t* out) {
    if (!out) return;
    if (!ctx) { memset(out, 0, sizeof(*out)); return; }
    std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
    out->texts_embedded = ctx->texts_embedded;
    out->batches_run = ctx->batches_run;
    out->avg_latency_ms = ctx->stats_calls > 0
        ? ctx->total_latency_ms / (double)ctx->stats_calls
        : 0.0;
}

void lembed_reranker_stats_v2(const lembed_reranker_t* ctx, lembed_stats_v2_t* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ctx) return;
    std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
    out->base.texts_embedded = ctx->texts_embedded;
    out->base.batches_run = ctx->batches_run;
    out->base.avg_latency_ms = ctx->stats_calls > 0
        ? ctx->total_latency_ms / (double)ctx->stats_calls
        : 0.0;
    out->cache_hits = ctx->cache_hits;
    out->cache_misses = ctx->cache_misses;
    out->cache_size = ctx->cache ? ctx->cache->capacity() : 0;
}

void lembed_reranker_free(lembed_reranker_t* ctx) {
    if (!ctx) return;
    if (ctx->cache) {
        delete ctx->cache;
        ctx->cache = nullptr;
    }
    delete ctx;
}

#endif /* LIBEMBEDDING_DETAIL_RERANKER_IMPL_HPP */
