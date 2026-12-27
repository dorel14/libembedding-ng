/*
 * libembedding - sparse_text_embedding.h
 * Sparse text embedding C API (SPLADE, BGE-M3)
 *
 * Auteur: David Orel
 * Version: 2.4.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_SPARSE_TEXT_EMBEDDING_H
#define LIBEMBEDDING_SPARSE_TEXT_EMBEDDING_H

#include "types.h"
#include "autotuner.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A zero batch_size selects the backend default (ONNX: 256, GGUF: 16). */
lembed_sparse_options_t lembed_sparse_options_default(void);


lembed_status_t lembed_sparse_text_embedding_create(
    const lembed_sparse_options_t* options,
    lembed_sparse_embedding_ctx_t** out);

lembed_status_t lembed_sparse_text_embedding_embed(
    lembed_sparse_embedding_ctx_t* ctx,
    const char* const* texts,
    int num_texts,
    int batch_size,
    const lembed_sparse_options_t* sparse_opts,
    lembed_sparse_embeddings_t* result);

/**
 * @brief Encode queries without running the model ("inference-free").
 *
 * For asymmetric sparse models that ship an idf.json next to the ONNX graph
 * (opensearch-neural-sparse-encoding-*): a query is its own distinct tokens,
 * special tokens excluded, each weighted by its IDF; tokens of weight 0 are
 * dropped. This is how those models were trained: on French Alloprof,
 * nDCG@10 0.549 against 0.495 for queries encoded by the model (#220).
 * Documents still go through lembed_sparse_text_embedding_embed().
 *
 * top_k, min_weight and storage_format of @p sparse_opts apply as for
 * documents (NULL: the context's values).
 *
 * @return LEMBED_ERROR_UNSUPPORTED when the model has no idf.json; use
 *         lembed_sparse_text_embedding_embed() for queries then.
 */
lembed_status_t lembed_sparse_text_embedding_embed_query(
    lembed_sparse_embedding_ctx_t* ctx,
    const char* const* texts,
    int num_texts,
    const lembed_sparse_options_t* sparse_opts,
    lembed_sparse_embeddings_t* result);

/** @brief 1 when the model has IDF weights for inference-free queries
 *  (lembed_sparse_text_embedding_embed_query()), 0 otherwise. */
int lembed_sparse_text_embedding_has_query_idf(const lembed_sparse_embedding_ctx_t* ctx);

/* Introspection
 * NOTE: desc/model_name return memory owned by the context: the pointers are
 * dangling after lembed_sparse_text_embedding_free(). Copy the fields you need. */
const lembed_model_desc_t* lembed_sparse_text_embedding_desc(const lembed_sparse_embedding_ctx_t* ctx);
const char* lembed_sparse_text_embedding_model_name(const lembed_sparse_embedding_ctx_t* ctx);
int lembed_sparse_text_embedding_max_length(const lembed_sparse_embedding_ctx_t* ctx);

/**
 * @brief Runtime that actually serves this context.
 *
 * "onnxruntime" (ONNX model) or "ggml-sparse" (GGUF model): the latter is this
 * library's own ggml graph for SPLADE heads, not llama.cpp, whose loader
 * cannot read these files.
 *
 * @param ctx Sparse embedding context.
 * @return Static string, never freed; NULL if @p ctx is NULL.
 */
const char* lembed_sparse_text_embedding_backend_name(const lembed_sparse_embedding_ctx_t* ctx);

/**
 * @brief Execution provider actually running the model.
 *
 * ONNX Runtime: "CPU", "CUDA", "CoreML", "DirectML" or "TensorRT" (spelling of
 * lembed_execution_provider_name()); an unavailable provider other than CPU
 * fails the create with LEMBED_ERROR_UNSUPPORTED. "ggml-sparse": always "CPU".
 *
 * @param ctx Sparse embedding context.
 * @return Static string, never freed; NULL if @p ctx is NULL.
 */
const char* lembed_sparse_text_embedding_effective_provider(const lembed_sparse_embedding_ctx_t* ctx);

/* Runtime statistics */
void lembed_sparse_text_embedding_stats(const lembed_sparse_embedding_ctx_t* ctx, lembed_stats_t* out);
/* Versioned stats (cache fields present for API parity with the dense/rerank
 * contexts). Sparse contexts have no embedding cache, so cache_hits,
 * cache_misses and cache_size are always 0. */
void lembed_sparse_text_embedding_stats_v2(const lembed_sparse_embedding_ctx_t* ctx, lembed_stats_v2_t* out);

void lembed_sparse_text_embedding_free(lembed_sparse_embedding_ctx_t* ctx);

/* Find optimal sparse configuration for a model and corpus.
 *
 * Deprecated: prefer lembed_sparse_autotune() (autotuner.h). This function
 * picks top_k and min_weight by throughput, which trades recall for speed
 * without saying so: both filters change which terms come out. The autotuner
 * tunes threads and batch size only and leaves the output unchanged. Kept for
 * ABI compatibility; its behaviour is unchanged.
 *
 * The ONNX session is created once and reused for every candidate: top_k and
 * min_weight are post-processing filters, so reloading the model per candidate
 * would be pure waste. storage_format only orders the output and is not
 * benchmarked; the result reports 0 (LEMBED_SPARSE_FORMAT_DICT).
 * texts: array of text samples for benchmarking (must be non-empty)
 * n_texts: number of texts (must be > 0)
 * result: output configuration with optimal top_k, min_weight, storage_format
 * Returns LEMBED_OK on success. */
lembed_status_t lembed_sparse_best_config(
    const char* model_name,
    const char* const* texts,
    int n_texts,
    lembed_sparse_tuning_result_t* result);

/* Load from local directory */
lembed_status_t lembed_sparse_text_embedding_create_from_path(
    const char* dir_path,
    const lembed_sparse_options_t* options,
    lembed_sparse_embedding_ctx_t** out);

/* Load a SPLADE model from a GGUF file.
 *
 * The GGUF runtime is this library's own ggml graph, not llama.cpp: llama.cpp's
 * loader cannot load these files (it looks for `blk.N.attn_q.weight` and
 * friends, which the SPLADE exports do not use; still true of the vendored
 * v1.0.0). The functions are named for the
 * format rather than the runtime on purpose.
 *
 * The file must carry an MLM/SPLADE head over a declared vocabulary; a dense
 * GGUF is refused with LEMBED_ERROR_UNSUPPORTED and a reason in
 * lembed_last_error() rather than silently producing nothing.
 *
 * ..._create_from_path() routes a path ending in ".gguf" here, so a caller that
 * only knows a file path does not have to know the backend. */
lembed_status_t lembed_sparse_text_embedding_create_from_gguf_path(
    const char* path,
    const lembed_sparse_options_t* options,
    lembed_sparse_embedding_ctx_t** out);

/* Download a GGUF sparse model from HuggingFace (repo + filename, same shape as
 * the dense llamacpp entry point) and load it. */
lembed_status_t lembed_sparse_text_embedding_create_from_gguf_model(
    const char* repo,
    const char* filename,
    const lembed_sparse_options_t* options,
    lembed_sparse_embedding_ctx_t** out);

/* Sets the token budget (batch x sequence length) of a GGUF sparse context; a
 * larger batch is split to stay under it. 0 = no cap. Returns
 * LEMBED_ERROR_UNSUPPORTED for a context that is not backed by the GGUF runtime. */
lembed_status_t lembed_sparse_text_embedding_set_max_batch_tokens(
    lembed_sparse_embedding_ctx_t* ctx,
    int max_batch_tokens);

#ifdef __cplusplus
}
#endif

/* ---- Implementation ---- */
#ifdef LIBEMBEDDING_IMPLEMENTATION
#ifndef LIBEMBEDDING_SPARSE_TEXT_EMBEDDING_IMPL
#define LIBEMBEDDING_SPARSE_TEXT_EMBEDDING_IMPL

#include "model_registry.h"
#include "downloader.h"
#include "detail/enum_check.hpp"
#include "detail/model_loader_impl.hpp"
#include "detail/onnx_quant_detect.hpp"
#include "detail/onnx_session_impl.hpp"
#include "detail/tokenizer_impl.hpp"
#include "detail/sparse_batching.hpp"
#include "detail/sparse_postprocess.hpp"
#include "detail/bge_m3_sparse_head.hpp"
#include "detail/batch.hpp"
#include "detail/gguf/gguf_sparse_session.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <chrono>
#include <thread>

struct lembed_sparse_embedding {
    lembed::detail::OnnxSession session;
    lembed::detail::TokenizerWrapper tokenizer;
    /* Non-null exactly when this context was built from a GGUF file. The two
     * backends are alternatives, never both: the ONNX session stays empty in
     * that case and is the only thing constructed when it is the one in use. */
    std::unique_ptr<lembed::gguf::SparseSession> gguf;
    lembed_sparse_model_t model;
    int max_length;

    /* Runtime metadata for introspection */
    std::string model_name_str;
    int num_threads;
    int batch_size;
    lembed_execution_provider_t provider;
    int device_id;
    lembed_model_desc_t desc;
    int top_k;
    float min_weight;
    /* Dynamic int8 graph: a batch would make a text's vector depend on its
     * neighbours (see detail/onnx_quant_detect.hpp). */
    bool one_text_per_run = false;

    /* Inference-free queries (OpenSearch-style asymmetric models): idf.json
     * next to the model gives each vocabulary token a weight. A query is
     * then its own distinct tokens weighted by idf, with no ONNX run, and the
     * special tokens are dropped from document vectors, as the model was
     * trained. Empty for every other model. */
    std::vector<float> idf;
    std::vector<int32_t> special_ids; /* sorted; filled only with idf */

    /* BAAI/bge-m3: the graph outputs hidden states, not vocabulary logits.
     * Weights come from its separate sparse head (detail/bge_m3_sparse_head.hpp,
     * #221); bge_m3_skip holds <s>, </s>, <pad>, <unk>. */
    bool bge_m3_head = false;
    std::vector<int> bge_m3_skip;

    /* Stats counters */
    uint64_t texts_embedded = 0;
    uint64_t batches_run = 0;
    double   total_latency_ms = 0.0;
    int      stats_calls = 0;
    int      storage_format = 0;  /* lembed_sparse_format_t */

    /* Thread safety (docs/en/advanced_usage.md, "Thread safety"). Both
     * backends hold per-context mutable state: the tokenizer's scratch strings
     * on ONNX, and on GGUF the workers' ggml backends and graph caches, which
     * SparseSession::embed() reuses on every call. Calls on one context are
     * therefore serialised; stats_mutex guards the counters alone so that the
     * stats getters never wait for an inference. Lock order: call_mutex, then
     * stats_mutex. */
    std::mutex call_mutex;
    mutable std::mutex stats_mutex;
};

/* Defined at the bottom of this file, in detail/sparse_text_embedding_gguf_impl.hpp.
 * Declared here because the single public embed entry point dispatches on the
 * backend rather than the caller having to know which one it holds. */
lembed_status_t lembed_sparse_text_embedding_embed_gguf(
    struct lembed_sparse_embedding* ctx,
    const char* const* texts,
    int num_texts,
    int batch_size,
    const lembed_sparse_options_t* sparse_opts,
    lembed_sparse_embeddings_t* result);

/* Case-insensitive ".gguf" test.
 *
 * Written out rather than with _stricmp (MSVC) or strcasecmp (POSIX): neither is
 * portable to both, and the library builds on Windows, Linux and macOS. Five
 * comparisons cost less than the #ifdef that would be needed to choose. */
static bool ends_with_gguf(const char* path, size_t len) {
    if (len < 5) return false;
    const char* s = path + len - 5;
    return s[0] == '.' &&
           (s[1] == 'g' || s[1] == 'G') && (s[2] == 'g' || s[2] == 'G') &&
           (s[3] == 'u' || s[3] == 'U') && (s[4] == 'f' || s[4] == 'F');
}

/* Reads <dir>/idf.json ({"token": weight, ...}) when it exists: the model is
 * then an asymmetric, inference-free one (see embed_query). Tokens unknown to
 * the tokenizer are ignored. A missing file leaves the context as it was; a
 * malformed one throws, since the model would silently score queries wrong. */
static void lembed__sparse_load_idf(lembed_sparse_embedding* ctx, const std::string& dir) {
    const std::string path = dir + "/idf.json";
    if (!lembed::detail::file_exists(path)) return;
    const std::string blob = lembed::detail::read_file_to_string(path);
    cJSON* root = cJSON_ParseWithLength(blob.data(), blob.size());
    if (!root || !cJSON_IsObject(root)) {
        cJSON_Delete(root);
        throw std::runtime_error("idf.json is not a JSON object: " + path);
    }
    const int vocab = ctx->tokenizer.vocab_size();
    std::vector<float> idf((size_t)(vocab > 0 ? vocab : 0), 0.0f);
    int known = 0;
    cJSON* item = nullptr;
    cJSON_ArrayForEach(item, root) {  /* linear walk: 100k+ entries */
        if (!item->string || !cJSON_IsNumber(item)) continue;
        const int id = ctx->tokenizer.token_to_id(item->string);
        if (id < 0 || id >= vocab) continue;
        idf[(size_t)id] = (float)item->valuedouble;
        known++;
    }
    cJSON_Delete(root);
    if (known == 0) throw std::runtime_error("idf.json matches no vocabulary token: " + path);
    ctx->idf = std::move(idf);
    ctx->special_ids.assign(ctx->tokenizer.special_token_ids().begin(),
                            ctx->tokenizer.special_token_ids().end());
    std::sort(ctx->special_ids.begin(), ctx->special_ids.end());
    ctx->special_ids.erase(std::unique(ctx->special_ids.begin(), ctx->special_ids.end()),
                           ctx->special_ids.end());
}

/* Drops the special tokens from a document vector (asymmetric models only). */
static void lembed__sparse_drop_special(const lembed_sparse_embedding* ctx,
                                        lembed::detail::SparseResult& sr) {
    if (ctx->special_ids.empty()) return;
    size_t w = 0;
    for (size_t r = 0; r < sr.indices.size(); r++) {
        if (std::binary_search(ctx->special_ids.begin(), ctx->special_ids.end(), sr.indices[r]))
            continue;
        sr.indices[w] = sr.indices[r];
        sr.values[w] = sr.values[r];
        w++;
    }
    sr.indices.resize(w);
    sr.values.resize(w);
}

#ifdef __cplusplus
extern "C" {
#endif

lembed_status_t lembed_sparse_text_embedding_create(
        const lembed_sparse_options_t* options,
        lembed_sparse_embedding_ctx_t** out) {
    if (!options || !out) return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_sparse_options(options, true);
        if (es != LEMBED_OK) return es;
    }

    {
        lembed_status_t ps = lembed::detail::onnx_provider_precheck((int)options->provider);
        if (ps != LEMBED_OK) return ps;
    }

    try {
        lembed_model_info_t info;
        lembed_status_t s = lembed_get_sparse_model_info(options->model, &info);
        if (s != LEMBED_OK) return s;

        char* model_dir_cstr = nullptr;
        s = lembed_ensure_sparse_model(options->model, options->cache_dir,
                                       options->show_download_progress,
                                       options->offline, &model_dir_cstr);
        if (s != LEMBED_OK) return s;
        std::string model_dir(model_dir_cstr);
        lembed_free_string(model_dir_cstr);

        std::unique_ptr<lembed_sparse_embedding_ctx_t,
                        decltype(&lembed_sparse_text_embedding_free)>
            ctx(new lembed_sparse_embedding(), &lembed_sparse_text_embedding_free);
        ctx->model = options->model;
        ctx->max_length = (options->max_length > 0) ? options->max_length : info.max_tokens;
        ctx->model_name_str = info.model_name;
        ctx->num_threads = lembed::detail::resolve_thread_count(options->num_threads);
        ctx->batch_size = (options->batch_size > 0) ? options->batch_size
                                                     : LEMBED_DEFAULT_BATCH_SIZE;
        ctx->provider = options->provider;
        ctx->device_id = options->device_id;

        std::string onnx_path = model_dir + "/" + info.model_file;
        ctx->session.load_from_file(onnx_path.c_str(),
                                    options->num_threads,
                                    (int)options->provider);
        /* Only quantized entries are scanned (an FP32 export has no
         * DynamicQuantizeLinear): their int8 scale spans the whole batch, so
         * each text runs alone, as for a local folder. */
        ctx->one_text_per_run =
            info.quantization != LEMBED_QUANTIZATION_NONE &&
            lembed::detail::onnx_file_uses_dynamic_quantization(onnx_path);

        std::string tok_path = model_dir + "/tokenizer.json";
        ctx->tokenizer.load_from_file(tok_path, ctx->max_length);
        lembed__sparse_load_idf(ctx.get(), model_dir);
        if (options->model == LEMBED_SPARSE_BGE_M3) {
            ctx->bge_m3_head = true;
            ctx->bge_m3_skip = {ctx->tokenizer.cls_token_id(), ctx->tokenizer.sep_token_id(),
                                ctx->tokenizer.pad_token_id(), ctx->tokenizer.unk_token_id()};
        }

        ctx->desc.name = ctx->model_name_str.c_str();
        ctx->desc.dimension = ctx->tokenizer.vocab_size();
        ctx->desc.max_length = ctx->max_length;
        ctx->desc.pooling = LEMBED_POOLING_MAX;
        ctx->desc.num_threads = ctx->num_threads;
        ctx->desc.batch_size = ctx->batch_size;
        ctx->desc.provider = ctx->provider;
        ctx->desc.device_id = ctx->device_id;
        ctx->top_k = options->top_k;
        ctx->min_weight = options->min_weight;
        ctx->storage_format = options->storage_format;

        *out = ctx.release();
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        return lembed::detail::onnx_create_status(e, LEMBED_ERROR_ONNX_RUNTIME);
    } catch (...) {
        lembed::detail::set_error("unknown error while creating the sparse embedding");
        return LEMBED_ERROR_ONNX_RUNTIME;
    }
}

lembed_status_t lembed_sparse_text_embedding_create_from_path(
        const char* dir_path,
        const lembed_sparse_options_t* options,
        lembed_sparse_embedding_ctx_t** out) {
    if (!dir_path || !dir_path[0] || !options || !out) return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_sparse_options(options, false);
        if (es != LEMBED_OK) return es;
    }

    /* A file, not a directory of ONNX artefacts. Routing on the extension means
     * a caller that only knows a path does not have to know the backend, and it
     * is unambiguous: an ONNX model directory cannot be called model.gguf. */
    if (ends_with_gguf(dir_path, strlen(dir_path))) {
        return lembed_sparse_text_embedding_create_from_gguf_path(dir_path, options,
                                                                   out);
    }

    {
        lembed_status_t ps = lembed::detail::onnx_provider_precheck((int)options->provider);
        if (ps != LEMBED_OK) return ps;
    }

    try {
        /* Read files from directory */
        std::string onnx_data = lembed::detail::read_file_to_string(
            lembed::detail::local_onnx_model_path(dir_path));
        std::string tok_data = lembed::detail::read_file_to_string(
            std::string(dir_path) + "/tokenizer.json");

        /* Read config.json (optional) */
        std::string config_path = std::string(dir_path) + "/config.json";
        bool has_config = lembed::detail::file_exists(config_path);
        int dim = 0, max_len = 0;
        if (has_config) {
            std::string config_data = lembed::detail::read_file_to_string(config_path);
            lembed::detail::parse_config_json(config_data, &dim, &max_len);
        }

        /* The caller's length wins, as from the registry. */
        int max_length = (options->max_length > 0) ? options->max_length :
                         (max_len > 0) ? max_len : LEMBED_DEFAULT_MAX_LENGTH;

        std::unique_ptr<lembed_sparse_embedding_ctx_t,
                        decltype(&lembed_sparse_text_embedding_free)>
            ctx(new lembed_sparse_embedding(), &lembed_sparse_text_embedding_free);
        ctx->model = LEMBED_SPARSE_MODEL_COUNT; /* sentinel: local model */
        ctx->max_length = max_length;
        ctx->model_name_str = dir_path;
        ctx->num_threads = lembed::detail::resolve_thread_count(options->num_threads);
        ctx->batch_size = (options->batch_size > 0) ? options->batch_size
                                                     : LEMBED_DEFAULT_BATCH_SIZE;
        ctx->provider = options->provider;
        ctx->device_id = options->device_id;

        /* Load ONNX from memory */
        ctx->session.load_from_memory(
            (const void*)onnx_data.data(), onnx_data.size(),
            options->num_threads, (int)options->provider);
        ctx->one_text_per_run = lembed::detail::onnx_bytes_use_dynamic_quantization(
            onnx_data.data(), onnx_data.size());

        /* Load tokenizer from memory */
        ctx->tokenizer.load_from_blob(tok_data, ctx->max_length);
        lembed__sparse_load_idf(ctx.get(), dir_path);

        ctx->desc.name = ctx->model_name_str.c_str();
        ctx->desc.dimension = ctx->tokenizer.vocab_size();
        ctx->desc.max_length = ctx->max_length;
        ctx->desc.pooling = LEMBED_POOLING_MAX;
        ctx->desc.num_threads = ctx->num_threads;
        ctx->desc.batch_size = ctx->batch_size;
        ctx->desc.provider = ctx->provider;
        ctx->desc.device_id = ctx->device_id;
        ctx->top_k = options->top_k;
        ctx->min_weight = options->min_weight;
        ctx->storage_format = options->storage_format;

        *out = ctx.release();
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        return lembed::detail::onnx_create_status(e, LEMBED_ERROR_IO);
    } catch (...) {
        lembed::detail::set_error("unknown error while loading the sparse model");
        return LEMBED_ERROR_IO;
    }
}

lembed_status_t lembed_sparse_text_embedding_embed(
        lembed_sparse_embedding_ctx_t* ctx,
        const char* const* texts,
        int num_texts,
        int batch_size,
        const lembed_sparse_options_t* sparse_opts,
        lembed_sparse_embeddings_t* result) {
    if (!ctx || !texts || num_texts <= 0 || !result)
        return LEMBED_ERROR_INVALID_ARGUMENT;

    if (batch_size <= 0) batch_size = ctx->batch_size;

    /* One call at a time per context, for both backends: see call_mutex. */
    std::lock_guard<std::mutex> call_lock(ctx->call_mutex);

    if (ctx->gguf) {
        return lembed_sparse_text_embedding_embed_gguf(ctx, texts, num_texts,
                                                       batch_size, sparse_opts,
                                                       result);
    }
    if (ctx->one_text_per_run) batch_size = 1;

    try {
        result->count = num_texts;
        result->items = (lembed_sparse_embedding_t*)calloc(
            num_texts, sizeof(lembed_sparse_embedding_t));
        if (!result->items) return LEMBED_ERROR_OUT_OF_MEMORY;

        auto t_start = std::chrono::high_resolution_clock::now();

        /* Tokenised once, then processed longest first in batches bounded by
         * both batch_size and the token budget; results go back to their input
         * slot. Same policy as the GGUF runtime (detail/sparse_batching.hpp).
         * The budget is what bounds memory: the output is [batch, seq_len,
         * vocab] F32, ~120 KB per token column on a BERT vocabulary, and the
         * old uncapped batch of 256 documents of 512 tokens asked ONNX Runtime
         * for 16 GB. */
        std::vector<std::vector<int>> token_ids((size_t)num_texts);
        for (int i = 0; i < num_texts; i++)
            token_ids[(size_t)i] = ctx->tokenizer.encode(texts[i] ? texts[i] : "");
        const std::vector<size_t> order =
            lembed::detail::sparse_batch_order(token_ids, batch_size);

        int num_batches = 0;
        for (size_t start = 0; start < order.size();) {
            const size_t end = lembed::detail::sparse_batch_end(
                start, order.size(), token_ids[order[start]].size(), batch_size,
                lembed::detail::kSparseMaxBatchTokens);
            const int bsz = (int)(end - start);
            num_batches++;

            std::vector<std::vector<int>> batch_ids;
            batch_ids.reserve((size_t)bsz);
            for (size_t i = start; i < end; i++)
                batch_ids.push_back(std::move(token_ids[order[i]]));

            auto enc = ctx->tokenizer.encode_batch(batch_ids);
            int seq_len = enc.seq_length;

            std::vector<int64_t> ids_flat(bsz * seq_len);
            std::vector<int64_t> mask_flat(bsz * seq_len);
            std::vector<int64_t> type_flat(bsz * seq_len, 0);

            for (int i = 0; i < bsz; i++) {
                for (int j = 0; j < seq_len; j++) {
                    ids_flat[i * seq_len + j] = enc.input_ids[i][j];
                    mask_flat[i * seq_len + j] = enc.attention_mask[i][j];
                }
            }

            auto outputs = ctx->session.run(
                ids_flat.data(), mask_flat.data(), type_flat.data(),
                bsz, seq_len);

            /* SPLADE: output is [batch, seq_len, vocab_size] */
            auto& output = outputs[0];
            int vocab_size = (output.shape.size() >= 3)
                ? (int)output.shape[2]
                : (int)output.shape[1];

            std::vector<lembed::detail::SparseResult> sparse_results;
            if (ctx->bge_m3_head) {
                /* bge-m3: [batch, seq_len, 1024] hidden states, weighted by
                 * its sparse head, one weight per input token (#221). */
                if (output.shape.size() < 3 || vocab_size != lembed::detail::kBgeM3Hidden)
                    throw std::runtime_error("bge-m3: expected token_embeddings [batch, seq, 1024]");
                sparse_results.reserve((size_t)bsz);
                for (int i = 0; i < bsz; i++) {
                    sparse_results.push_back(lembed::detail::bge_m3_token_weights(
                        output.data.data() + (size_t)i * seq_len * lembed::detail::kBgeM3Hidden,
                        ids_flat.data() + (size_t)i * seq_len,
                        mask_flat.data() + (size_t)i * seq_len, seq_len, ctx->bge_m3_skip));
                }
            } else {
                sparse_results = lembed::detail::splade_postprocess(
                    output.data.data(), mask_flat.data(),
                    bsz, seq_len, vocab_size);
            }

            /* Resolve filtering parameters.
             * An explicit sparse_opts always wins, including top_k == 0
             * which means "keep every term". The context-level values are
             * only used when the caller passes NULL. */
            const int top_k = sparse_opts ? sparse_opts->top_k : ctx->top_k;
            const float min_weight = sparse_opts ? sparse_opts->min_weight
                                                 : ctx->min_weight;
            const int storage_format = sparse_opts ? sparse_opts->storage_format
                                                   : ctx->storage_format;

            /* Copy to C output */
            for (int i = 0; i < bsz; i++) {
                auto& sr = sparse_results[i];

                lembed__sparse_drop_special(ctx, sr);
                lembed::detail::sparse_prune_and_sort(sr, top_k, min_weight,
                                                      storage_format);
                lembed::detail::sparse_result_store(
                    result, (int)order[start + (size_t)i], sr);
            }
            start = end;
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
        ctx->texts_embedded += num_texts;
        ctx->batches_run += num_batches;
        ctx->total_latency_ms += elapsed_ms;
        ctx->stats_calls++;

        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        lembed_sparse_embeddings_free(result);
        return LEMBED_ERROR_ONNX_RUNTIME;
    }
}

lembed_status_t lembed_sparse_text_embedding_embed_query(
        lembed_sparse_embedding_ctx_t* ctx,
        const char* const* texts,
        int num_texts,
        const lembed_sparse_options_t* sparse_opts,
        lembed_sparse_embeddings_t* result) {
    if (!ctx || !texts || num_texts <= 0 || !result)
        return LEMBED_ERROR_INVALID_ARGUMENT;
    result->items = nullptr;
    result->count = 0;
    if (ctx->idf.empty()) {
        lembed::detail::set_error(
            "this sparse model has no idf.json: encode queries with "
            "lembed_sparse_text_embedding_embed()");
        return LEMBED_ERROR_UNSUPPORTED;
    }
    std::lock_guard<std::mutex> call_lock(ctx->call_mutex);
    try {
        result->items = (lembed_sparse_embedding_t*)calloc(
            (size_t)num_texts, sizeof(lembed_sparse_embedding_t));
        if (!result->items) return LEMBED_ERROR_OUT_OF_MEMORY;
        result->count = num_texts;
        const int top_k = sparse_opts ? sparse_opts->top_k : ctx->top_k;
        const float min_weight = sparse_opts ? sparse_opts->min_weight : ctx->min_weight;
        const int storage_format = sparse_opts ? sparse_opts->storage_format
                                               : ctx->storage_format;
        for (int i = 0; i < num_texts; i++) {
            std::vector<int> ids = ctx->tokenizer.encode_plain(texts[i] ? texts[i] : "");
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            lembed::detail::SparseResult sr;
            for (int id : ids) {
                if (id < 0 || id >= (int)ctx->idf.size() || ctx->idf[(size_t)id] <= 0.0f)
                    continue;
                if (std::binary_search(ctx->special_ids.begin(), ctx->special_ids.end(), id))
                    continue;
                sr.indices.push_back(id);
                sr.values.push_back(ctx->idf[(size_t)id]);
            }
            lembed::detail::sparse_prune_and_sort(sr, top_k, min_weight, storage_format);
            lembed::detail::sparse_result_store(result, i, sr);
        }
        std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
        ctx->texts_embedded += (uint64_t)num_texts;
        ctx->stats_calls++;
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        lembed_sparse_embeddings_free(result);
        return LEMBED_ERROR_TOKENIZER;
    }
}

int lembed_sparse_text_embedding_has_query_idf(const lembed_sparse_embedding_ctx_t* ctx) {
    return (ctx && !ctx->idf.empty()) ? 1 : 0;
}

const lembed_model_desc_t* lembed_sparse_text_embedding_desc(const lembed_sparse_embedding_ctx_t* ctx) {
    return ctx ? &ctx->desc : nullptr;
}

const char* lembed_sparse_text_embedding_model_name(const lembed_sparse_embedding_ctx_t* ctx) {
    return ctx ? ctx->model_name_str.c_str() : nullptr;
}

int lembed_sparse_text_embedding_max_length(const lembed_sparse_embedding_ctx_t* ctx) {
    return ctx ? ctx->max_length : 0;
}

const char* lembed_sparse_text_embedding_backend_name(const lembed_sparse_embedding_ctx_t* ctx) {
    if (!ctx) return nullptr;
    return ctx->gguf ? "ggml-sparse" : "onnxruntime";
}

const char* lembed_sparse_text_embedding_effective_provider(const lembed_sparse_embedding_ctx_t* ctx) {
    if (!ctx) return nullptr;
    /* The GGUF runtime is a CPU ggml graph (ctx->provider is CPU there too). */
    return ctx->gguf ? "CPU" : lembed_execution_provider_name((int)ctx->provider);
}

void lembed_sparse_text_embedding_stats(const lembed_sparse_embedding_ctx_t* ctx, lembed_stats_t* out) {
    if (!out) return;
    if (!ctx) { memset(out, 0, sizeof(*out)); return; }
    std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
    out->texts_embedded = ctx->texts_embedded;
    out->batches_run = ctx->batches_run;
    out->avg_latency_ms = ctx->stats_calls > 0
        ? ctx->total_latency_ms / (double)ctx->stats_calls
        : 0.0;
}

void lembed_sparse_text_embedding_free(lembed_sparse_embedding_ctx_t* ctx) {
    delete ctx;
}

void lembed_sparse_text_embedding_stats_v2(const lembed_sparse_embedding_ctx_t* ctx, lembed_stats_v2_t* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ctx) return;
    std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
    out->base.texts_embedded = ctx->texts_embedded;
    out->base.batches_run = ctx->batches_run;
    out->base.avg_latency_ms = ctx->stats_calls > 0
        ? ctx->total_latency_ms / (double)ctx->stats_calls
        : 0.0;
}

/* Find optimal sparse configuration by benchmarking variants.
 *
 * The ONNX session is created ONCE and reused for every candidate
 * configuration: top_k / min_weight are post-processing filters, so
 * reloading the model per candidate would be pure waste (24 model
 * loads for the default grid). storage_format only orders the output,
 * so it is not benchmarked here.
 *
 * Deprecated in favour of lembed_sparse_autotune(), which does not tune
 * the output filters (see the declaration above).
 */
lembed_status_t lembed_sparse_best_config(
        const char* model_name,
        const char* const* texts,
        int n_texts,
        lembed_sparse_tuning_result_t* result) {
    if (!model_name || !texts || n_texts <= 0 || !result)
        return LEMBED_ERROR_INVALID_ARGUMENT;

    memset(result, 0, sizeof(*result));

    /* Resolve model: registry entry or local directory */
    int model_idx = 0;
    bool is_local = false;
    std::string model_path;
    if (lembed::detail::file_exists(model_name)) {
        is_local = true;
        model_path = model_name;
    } else {
        int idx = lembed_find_sparse_model_by_code(model_name);
        if (idx < 0) return LEMBED_ERROR_MODEL_NOT_FOUND;
        model_idx = idx;
    }

    /* Single shared session for all candidates.
     * Uses <thread> rather than autotune_cache.hpp so this public header
     * does not drag in <windows.h> (NOMINMAX / min-max macro clashes). */
    unsigned hw = std::thread::hardware_concurrency();
    int cores = (hw == 0) ? 1 : (int)hw;
    if (cores > 4) cores = 4;

    lembed_sparse_options_t base = lembed_sparse_options_default();
    base.model = static_cast<lembed_sparse_model_t>(model_idx);
    base.num_threads = cores;
    base.batch_size = 32;
    base.show_download_progress = 0;
    base.offline = 1;

    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    lembed_status_t s;
    if (is_local)
        s = lembed_sparse_text_embedding_create_from_path(model_path.c_str(), &base, &ctx);
    else
        s = lembed_sparse_text_embedding_create(&base, &ctx);
    if (s != LEMBED_OK) return s;

    int best_top_k = 0;
    float best_min_weight = 0.0f;
    double best_throughput = 0.0;
    int configs_tested = 0;

    const int top_k_options[]    = {16, 32, 64, 128};
    const float min_weight_options[] = {0.0f, 0.01f, 0.05f};

    auto t_start = std::chrono::high_resolution_clock::now();

    for (int tk : top_k_options) {
        for (float mw : min_weight_options) {
            lembed_sparse_options_t probe = base;
            probe.top_k = tk;
            probe.min_weight = mw;

            /* Warmup pass (allocator / first-inference cost) */
            lembed_sparse_embeddings_t warm = {0};
            if (lembed_sparse_text_embedding_embed(ctx, texts, n_texts, base.batch_size,
                                                   &probe, &warm) != LEMBED_OK)
                continue;
            lembed_sparse_embeddings_free(&warm);

            auto t0 = std::chrono::high_resolution_clock::now();
            lembed_sparse_embeddings_t emb = {0};
            s = lembed_sparse_text_embedding_embed(ctx, texts, n_texts, base.batch_size,
                                                   &probe, &emb);
            auto t1 = std::chrono::high_resolution_clock::now();

            if (s == LEMBED_OK && emb.count > 0) {
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double tp = (ms > 0.0) ? (n_texts / (ms / 1000.0)) : 0.0;
                if (tp > best_throughput) {
                    best_throughput = tp;
                    best_top_k = tk;
                    best_min_weight = mw;
                }
                configs_tested++;
            }
            lembed_sparse_embeddings_free(&emb);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    lembed_sparse_text_embedding_free(ctx);

    if (configs_tested == 0 || best_throughput <= 0.0) {
        memset(result, 0, sizeof(*result));
        return LEMBED_ERROR_ONNX_RUNTIME;
    }

    result->top_k = best_top_k;
    result->min_weight = best_min_weight;
    result->storage_format = 0;
    result->threads = cores;
    result->batch_size = base.batch_size;
    result->throughput_docs_sec = best_throughput;
    result->latency_ms = (n_texts > 0) ? (total_ms / n_texts) : 0.0;
    result->memory_mb = 0.0;

    return LEMBED_OK;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

/* The GGUF runtime's C entry points. Included last: they need
 * `struct lembed_sparse_embedding` and they call the downloader, both declared
 * above, and in turn they are what ..._create_from_path() routes to. */
#include "detail/sparse_text_embedding_gguf_impl.hpp"

#endif /* LIBEMBEDDING_SPARSE_TEXT_EMBEDDING_IMPL */
#endif /* LIBEMBEDDING_IMPLEMENTATION */

#endif /* LIBEMBEDDING_SPARSE_TEXT_EMBEDDING_H */

