/*
 * libembedding - image_embedding.h
 * Image embedding C API
 *
 * Auteur: David Orel
 * Version: 2.3.1
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_IMAGE_EMBEDDING_H
#define LIBEMBEDDING_IMAGE_EMBEDDING_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

lembed_image_options_t lembed_image_options_default(void);

lembed_status_t lembed_image_embedding_create(
    const lembed_image_options_t* options,
    lembed_image_embedding_t** out);

lembed_status_t lembed_image_embedding_create_from_path(
    const char* dir_path,
    const lembed_image_options_t* options,
    lembed_image_embedding_t** out);

/* Embed images from file paths */
lembed_status_t lembed_image_embedding_embed_files(
    lembed_image_embedding_t* ctx,
    const char* const* file_paths,
    int num_images,
    int batch_size,
    lembed_embeddings_t* result);

/* Embed images from memory buffers */
lembed_status_t lembed_image_embedding_embed_bytes(
    lembed_image_embedding_t* ctx,
    const unsigned char* const* image_data,
    const int* image_sizes,
    int num_images,
    int batch_size,
    lembed_embeddings_t* result);

int lembed_image_embedding_dim(const lembed_image_embedding_t* ctx);

/* Introspection
 * NOTE: desc/model_name return memory owned by the context: the pointers are
 * dangling after lembed_image_embedding_free(). Copy the fields you need. */
const lembed_model_desc_t* lembed_image_embedding_desc(const lembed_image_embedding_t* ctx);
const char* lembed_image_embedding_model_name(const lembed_image_embedding_t* ctx);
int lembed_image_embedding_max_length(const lembed_image_embedding_t* ctx);

/**
 * @brief Runtime that actually serves this context: always "onnxruntime".
 *
 * Provided for parity with the text, sparse and reranker contexts.
 *
 * @param ctx Image embedding context.
 * @return Static string, never freed; NULL if @p ctx is NULL.
 */
const char* lembed_image_embedding_backend_name(const lembed_image_embedding_t* ctx);

/**
 * @brief Execution provider actually running the model.
 *
 * "CPU", "CUDA", "CoreML", "DirectML" or "TensorRT" (spelling of
 * lembed_execution_provider_name()). A provider other than CPU that cannot be
 * attached makes the create function fail with LEMBED_ERROR_UNSUPPORTED.
 *
 * @param ctx Image embedding context.
 * @return Static string, never freed; NULL if @p ctx is NULL.
 */
const char* lembed_image_embedding_effective_provider(const lembed_image_embedding_t* ctx);

/* Runtime statistics */
void lembed_image_embedding_stats(const lembed_image_embedding_t* ctx, lembed_stats_t* out);
/* Versioned stats (cache fields present for API parity with the dense/rerank
 * contexts). Image contexts have no embedding cache, so cache_hits,
 * cache_misses and cache_size are always 0. */
void lembed_image_embedding_stats_v2(const lembed_image_embedding_t* ctx, lembed_stats_v2_t* out);

void lembed_image_embedding_free(lembed_image_embedding_t* ctx);

#ifdef __cplusplus
}
#endif

/* ---- Implementation ---- */
#ifdef LIBEMBEDDING_IMPLEMENTATION
#ifndef LIBEMBEDDING_IMAGE_EMBEDDING_IMPL
#define LIBEMBEDDING_IMAGE_EMBEDDING_IMPL

#ifndef LIBEMBEDDING_NO_IMAGE

#include "model_registry.h"
#include "downloader.h"
#include "detail/enum_check.hpp"
#include "detail/model_loader_impl.hpp"
#include "detail/onnx_session_impl.hpp"
#include "detail/onnx_quant_detect.hpp"
#include "detail/image_preprocess.hpp"
#include "detail/log.hpp"
#include "detail/normalize.hpp"
#include "detail/batch.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <chrono>

static_assert(sizeof(lembed__image_models) / sizeof(lembed__image_models[0]) ==
                  sizeof(lembed::detail::image_preprocess_specs) /
                      sizeof(lembed::detail::image_preprocess_specs[0]),
              "every registry image model needs a preprocessing spec");

struct lembed_image_embedding {
    lembed::detail::OnnxSession session;
    int dim;
    /* Preprocessing recipe; spec.crop_size is the model input side. */
    lembed::detail::image_preprocess_spec spec;
    /* T46 for images: a graph with DynamicQuantizeLinear computes its int8
     * scale over the whole batch, so an image's vector would depend on its
     * neighbours. Such a model runs one image per ORT call. */
    bool one_image_per_run = false;

    /* Runtime metadata for introspection */
    std::string model_name_str;
    int num_threads;
    int batch_size;
    lembed_execution_provider_t provider;
    int device_id;
    lembed_model_desc_t desc;

    /* Stats counters */
    uint64_t texts_embedded = 0;
    uint64_t batches_run = 0;
    double   total_latency_ms = 0.0;
    int      stats_calls = 0;

    /* Thread safety (docs/en/advanced_usage.md, "Thread safety"). Image
     * inference keeps no per-context scratch state (buffers are per call and
     * OrtApi::Run is thread-safe), so concurrent calls on one context run in
     * parallel. Only the counters are shared: stats_mutex guards them. */
    mutable std::mutex stats_mutex;
};

/* Turns on one image per ORT call when the graph quantizes its activations
 * at run time (see one_image_per_run). Logged under LIBEMBEDDING_VERBOSE=1. */
static void lembed__image_keep_dynamic_quant_sequential(lembed_image_embedding_t* ctx,
                                                        bool dynamic_quant) {
    if (!dynamic_quant) return;
    ctx->one_image_per_run = true;
    lembed::detail::log_info(
        "libembedding: image model '%s': dynamic int8 graph, batching disabled "
        "(one image per ONNX run keeps embeddings reproducible)\n",
        ctx->model_name_str.c_str());
}

/* Copies one batch of model outputs into `dst` as [bsz, dim]. A pooled output
 * ([bsz, dim], e.g. image_embeds) is copied as is. An unpooled one
 * ([bsz, tokens, dim], e.g. nomic-embed-vision's last_hidden_state) keeps the
 * first (CLS) token of each image, which is how those models are pooled. */
template <typename Output>
static void lembed__image_take_embeddings(const Output& output, int bsz, int dim,
                                          float* dst) {
    const auto& sh = output.shape;
    if (sh.size() == 2 && sh[0] == bsz && sh[1] == dim &&
        output.data.size() == (size_t)bsz * (size_t)dim) {
        std::memcpy(dst, output.data.data(), (size_t)bsz * dim * sizeof(float));
        return;
    }
    if (sh.size() == 3 && sh[0] == bsz && sh[1] > 0 && sh[2] == dim &&
        output.data.size() == (size_t)bsz * (size_t)sh[1] * (size_t)dim) {
        const size_t stride = (size_t)sh[1] * (size_t)dim;
        for (int i = 0; i < bsz; i++)
            std::memcpy(dst + (size_t)i * dim, output.data.data() + (size_t)i * stride,
                        (size_t)dim * sizeof(float));
        return;
    }
    throw std::runtime_error(
        "Image model output size does not match the configured dimension");
}

#ifdef __cplusplus
extern "C" {
#endif

lembed_status_t lembed_image_embedding_create(
        const lembed_image_options_t* options,
        lembed_image_embedding_t** out) {
    if (!options || !out) return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_image_options(options, true);
        if (es != LEMBED_OK) return es;
    }

    {
        lembed_status_t ps = lembed::detail::onnx_provider_precheck((int)options->provider);
        if (ps != LEMBED_OK) return ps;
    }

    try {
        lembed_model_info_t info;
        lembed_status_t s = lembed_get_image_model_info(options->model, &info);
        if (s != LEMBED_OK) return s;

        char* model_dir_cstr = nullptr;
        s = lembed_ensure_image_model(options->model, options->cache_dir,
                                      options->show_download_progress,
                                      options->offline, &model_dir_cstr);
        if (s != LEMBED_OK) return s;
        std::string model_dir(model_dir_cstr);
        lembed_free_string(model_dir_cstr);

        std::unique_ptr<lembed_image_embedding_t, decltype(&lembed_image_embedding_free)>
            ctx(new lembed_image_embedding(), &lembed_image_embedding_free);
        ctx->dim = info.dim;
        ctx->spec = lembed::detail::registry_image_spec(options->model);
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
        /* Only quantized registry entries are scanned (FP32 exports have no
         * DynamicQuantizeLinear and can be large). */
        lembed__image_keep_dynamic_quant_sequential(
            ctx.get(), info.quantization != LEMBED_QUANTIZATION_NONE &&
                           lembed::detail::onnx_file_uses_dynamic_quantization(onnx_path));

        ctx->desc.name = ctx->model_name_str.c_str();
        ctx->desc.dimension = ctx->dim;
        ctx->desc.max_length = 0;
        ctx->desc.pooling = LEMBED_POOLING_MEAN;
        ctx->desc.num_threads = ctx->num_threads;
        ctx->desc.batch_size = ctx->batch_size;
        ctx->desc.provider = ctx->provider;
        ctx->desc.device_id = ctx->device_id;

        *out = ctx.release();
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        return lembed::detail::onnx_create_status(e, LEMBED_ERROR_ONNX_RUNTIME);
    } catch (...) {
        lembed::detail::set_error("unknown error while creating the image embedding");
        return LEMBED_ERROR_ONNX_RUNTIME;
    }
}

lembed_status_t lembed_image_embedding_create_from_path(
        const char* dir_path,
        const lembed_image_options_t* options,
        lembed_image_embedding_t** out) {
    if (!dir_path || !dir_path[0] || !options || !out) return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_image_options(options, false);
        if (es != LEMBED_OK) return es;
    }

    {
        lembed_status_t ps = lembed::detail::onnx_provider_precheck((int)options->provider);
        if (ps != LEMBED_OK) return ps;
    }

    try {
        /* Read model.onnx (folder root, or onnx/ as in a HuggingFace repo) */
        std::string onnx_data = lembed::detail::read_file_to_string(
            lembed::detail::local_onnx_model_path(dir_path));

        /* Read config.json for dimension (optional) */
        int dim = 0, max_len = 0;
        std::string config_path = std::string(dir_path) + "/config.json";
        if (lembed::detail::file_exists(config_path)) {
            std::string config_data = lembed::detail::read_file_to_string(config_path);
            lembed::detail::parse_config_json(config_data, &dim, &max_len);
        }
        if (dim == 0) dim = options->dim;

        if (dim <= 0) {
            lembed::detail::set_error(
                "Cannot determine model dimension: no config.json found and "
                "options.dim not set");
            return LEMBED_ERROR_INVALID_ARGUMENT;
        }

        /* preprocessor_config.json (optional): the model's own recipe. Without
         * it, or when it cannot be reproduced, keep the historical recipe. */
        lembed::detail::image_preprocess_spec spec = lembed::detail::legacy_image_spec();
        std::string pre_path = std::string(dir_path) + "/preprocessor_config.json";
        if (lembed::detail::file_exists(pre_path) &&
            !lembed::detail::parse_preprocessor_config(
                lembed::detail::read_file_to_string(pre_path), &spec)) {
            /* Not an error: the folder still loads. Opt-in log like every
             * other diagnostic of the library (LIBEMBEDDING_VERBOSE=1). */
            lembed::detail::log_info(
                "libembedding: %s is not JSON or asks for a recipe this pipeline "
                "cannot reproduce; using the default image preprocessing "
                "(ImageNet mean/std, shortest edge 224)\n", pre_path.c_str());
        }

        std::unique_ptr<lembed_image_embedding_t, decltype(&lembed_image_embedding_free)>
            ctx(new lembed_image_embedding(), &lembed_image_embedding_free);
        ctx->dim = dim;
        ctx->spec = spec;
        ctx->model_name_str = dir_path;
        ctx->num_threads = lembed::detail::resolve_thread_count(options->num_threads);
        ctx->batch_size = (options->batch_size > 0) ? options->batch_size
                                                     : LEMBED_DEFAULT_BATCH_SIZE;
        ctx->provider = options->provider;
        ctx->device_id = options->device_id;

        ctx->session.load_from_memory(
            (const void*)onnx_data.data(), onnx_data.size(),
            options->num_threads, (int)options->provider);
        lembed__image_keep_dynamic_quant_sequential(
            ctx.get(), lembed::detail::onnx_bytes_use_dynamic_quantization(
                           onnx_data.data(), onnx_data.size()));

        ctx->desc.name = ctx->model_name_str.c_str();
        ctx->desc.dimension = ctx->dim;
        ctx->desc.max_length = 0;
        ctx->desc.pooling = LEMBED_POOLING_MEAN;
        ctx->desc.num_threads = ctx->num_threads;
        ctx->desc.batch_size = ctx->batch_size;
        ctx->desc.provider = ctx->provider;
        ctx->desc.device_id = ctx->device_id;

        *out = ctx.release();
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        return lembed::detail::onnx_create_status(e, LEMBED_ERROR_IO);
    } catch (...) {
        lembed::detail::set_error("unknown error while loading the image model");
        return LEMBED_ERROR_IO;
    }
}

lembed_status_t lembed_image_embedding_embed_files(
        lembed_image_embedding_t* ctx,
        const char* const* file_paths,
        int num_images,
        int batch_size,
        lembed_embeddings_t* result) {
    if (!ctx || !file_paths || num_images <= 0 || !result)
        return LEMBED_ERROR_INVALID_ARGUMENT;

    if (batch_size <= 0) batch_size = ctx->batch_size;
    if (ctx->one_image_per_run) batch_size = 1;

    try {
        int dim = ctx->dim;
        if ((size_t)num_images > ((size_t)-1) / (size_t)dim / sizeof(float))
            return LEMBED_ERROR_OUT_OF_MEMORY;
        result->dim = dim;
        result->num_embeddings = num_images;
        result->data = (float*)malloc((size_t)num_images * dim * sizeof(float));
        if (!result->data) return LEMBED_ERROR_OUT_OF_MEMORY;

        auto t_start = std::chrono::high_resolution_clock::now();
        int out_offset = 0;
        int num_batches = lembed::detail::batch_count(num_images, batch_size);

        for (int bi = 0; bi < num_batches; bi++) {
            auto range = lembed::detail::get_batch(bi, num_images, batch_size);
            int bsz = range.end - range.start;
            int ts = ctx->spec.crop_size;

            /* Preprocess images directly into batch buffer (zero-copy) */
            std::vector<float> batch_data((size_t)bsz * 3 * ts * ts);
            for (int i = 0; i < bsz; i++) {
                lembed::detail::preprocess_image_to_buffer(
                    file_paths[range.start + i],
                    batch_data.data() + (size_t)i * 3 * ts * ts,
                    ctx->spec);
            }

            /* Run ONNX with float input */
            int64_t shape[4] = { bsz, 3, ts, ts };

            /* Find the pixel_values input name (varies by model) */
            const char* input_name = "pixel_values";
            if (!ctx->session.has_input("pixel_values")) {
                if (ctx->session.has_input("input")) input_name = "input";
                else input_name = ctx->session.input_names()[0].c_str();
            }

            auto outputs = ctx->session.run_float(
                input_name, batch_data.data(), shape, 4);

            float* dst = result->data + (size_t)out_offset * dim;
            lembed__image_take_embeddings(outputs[0], bsz, dim, dst);

            /* L2 normalize */
            lembed::detail::l2_normalize(dst, bsz, dim);
            out_offset += bsz;
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
        ctx->texts_embedded += (uint64_t)num_images;
        ctx->batches_run += (uint64_t)num_batches;
        ctx->total_latency_ms += elapsed_ms;
        ctx->stats_calls++;
        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        if (result->data) { free(result->data); result->data = NULL; }
        return LEMBED_ERROR_ONNX_RUNTIME;
    }
}

lembed_status_t lembed_image_embedding_embed_bytes(
        lembed_image_embedding_t* ctx,
        const unsigned char* const* image_data,
        const int* image_sizes,
        int num_images,
        int batch_size,
        lembed_embeddings_t* result) {
    if (!ctx || !image_data || !image_sizes || num_images <= 0 || !result)
        return LEMBED_ERROR_INVALID_ARGUMENT;

    if (batch_size <= 0) batch_size = ctx->batch_size;
    if (ctx->one_image_per_run) batch_size = 1;

    try {
        int dim = ctx->dim;
        if ((size_t)num_images > ((size_t)-1) / (size_t)dim / sizeof(float))
            return LEMBED_ERROR_OUT_OF_MEMORY;
        result->dim = dim;
        result->num_embeddings = num_images;
        result->data = (float*)malloc((size_t)num_images * dim * sizeof(float));
        if (!result->data) return LEMBED_ERROR_OUT_OF_MEMORY;

        auto t_start = std::chrono::high_resolution_clock::now();
        int out_offset = 0;
        int num_batches = lembed::detail::batch_count(num_images, batch_size);

        for (int bi = 0; bi < num_batches; bi++) {
            auto range = lembed::detail::get_batch(bi, num_images, batch_size);
            int bsz = range.end - range.start;
            int ts = ctx->spec.crop_size;

            std::vector<float> batch_data((size_t)bsz * 3 * ts * ts);
            for (int i = 0; i < bsz; i++) {
                int idx = range.start + i;
                lembed::detail::preprocess_image_bytes_to_buffer(
                    image_data[idx], image_sizes[idx],
                    batch_data.data() + (size_t)i * 3 * ts * ts,
                    ctx->spec);
            }

            int64_t shape[4] = { bsz, 3, ts, ts };
            const char* input_name = "pixel_values";
            if (!ctx->session.has_input("pixel_values")) {
                if (ctx->session.has_input("input")) input_name = "input";
                else input_name = ctx->session.input_names()[0].c_str();
            }

            auto outputs = ctx->session.run_float(
                input_name, batch_data.data(), shape, 4);

            float* dst = result->data + (size_t)out_offset * dim;
            lembed__image_take_embeddings(outputs[0], bsz, dim, dst);
            lembed::detail::l2_normalize(dst, bsz, dim);
            out_offset += bsz;
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
        ctx->texts_embedded += num_images;
        ctx->batches_run += num_batches;
        ctx->total_latency_ms += elapsed_ms;
        ctx->stats_calls++;

        return LEMBED_OK;
    } catch (const std::exception& e) {
        lembed::detail::set_error(e.what());
        if (result->data) { free(result->data); result->data = NULL; }
        return LEMBED_ERROR_ONNX_RUNTIME;
    }
}

int lembed_image_embedding_dim(const lembed_image_embedding_t* ctx) {
    return ctx ? ctx->dim : 0;
}

const lembed_model_desc_t* lembed_image_embedding_desc(const lembed_image_embedding_t* ctx) {
    return ctx ? &ctx->desc : nullptr;
}

const char* lembed_image_embedding_model_name(const lembed_image_embedding_t* ctx) {
    return ctx ? ctx->model_name_str.c_str() : nullptr;
}

int lembed_image_embedding_max_length(const lembed_image_embedding_t* ctx) {
    return 0; /* N/A for image models */
}

const char* lembed_image_embedding_backend_name(const lembed_image_embedding_t* ctx) {
    return ctx ? "onnxruntime" : nullptr;
}

const char* lembed_image_embedding_effective_provider(const lembed_image_embedding_t* ctx) {
    return ctx ? lembed_execution_provider_name((int)ctx->provider) : nullptr;
}

void lembed_image_embedding_stats(const lembed_image_embedding_t* ctx, lembed_stats_t* out) {
    if (!out) return;
    if (!ctx) { memset(out, 0, sizeof(*out)); return; }
    std::lock_guard<std::mutex> stats_lock(ctx->stats_mutex);
    out->texts_embedded = ctx->texts_embedded;
    out->batches_run = ctx->batches_run;
    out->avg_latency_ms = ctx->stats_calls > 0
        ? ctx->total_latency_ms / (double)ctx->stats_calls
        : 0.0;
}

void lembed_image_embedding_free(lembed_image_embedding_t* ctx) {
    delete ctx;
}

void lembed_image_embedding_stats_v2(const lembed_image_embedding_t* ctx, lembed_stats_v2_t* out) {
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

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LIBEMBEDDING_NO_IMAGE */
#endif /* LIBEMBEDDING_IMAGE_EMBEDDING_IMPL */
#endif /* LIBEMBEDDING_IMPLEMENTATION */

#endif /* LIBEMBEDDING_IMAGE_EMBEDDING_H */

