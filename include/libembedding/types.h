/*
 * libembedding - C/C++ Embedding Library (header-only on Linux/macOS, shared lib/DLL on Windows)
 * types.h - Core types, opaque handles, enums, output structures
 *
 * Auteur: Adib Mohsin (pacifio/libembedding), David Orel
 * Version: 2.6.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_TYPES_H
#define LIBEMBEDDING_TYPES_H

#include "config.h"
#include "error.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Execution Provider
 * ========================================================================= */

typedef enum {
    LEMBED_PROVIDER_CPU = 0,
    LEMBED_PROVIDER_CUDA,
    LEMBED_PROVIDER_COREML,
    LEMBED_PROVIDER_DIRECTML,
    LEMBED_PROVIDER_TENSORRT,
    LEMBED_PROVIDER_LLAMACPP,
} lembed_execution_provider_t;

/* =========================================================================
 * Backend Type (auto-detected or explicit)
 * ========================================================================= */

typedef enum {
    LEMBED_BACKEND_ONNX = 0,
    LEMBED_BACKEND_LLAMACPP,
    LEMBED_BACKEND_AUTO,       /* Auto-detect based on model path/name */
} lembed_backend_t;

/* =========================================================================
 * Pooling Strategy
 * ========================================================================= */

typedef enum {
    LEMBED_POOLING_CLS = 0,
    LEMBED_POOLING_MEAN,
    /* Max over the tokens, for each vocabulary entry. Only reported by the
     * sparse models' descriptor; not accepted as an option. */
    LEMBED_POOLING_MAX,
} lembed_pooling_t;

/* =========================================================================
 * Quantization Mode
 * ========================================================================= */

typedef enum {
    LEMBED_QUANTIZATION_NONE = 0,
    LEMBED_QUANTIZATION_STATIC,
    LEMBED_QUANTIZATION_DYNAMIC,
    LEMBED_QUANTIZATION_AUTO,
    /* Weights stored as float16. Not quantization in the INT8 sense: there is no
     * QDQ pattern to fuse and no integer kernel to reach. It halves the file and
     * the resident set, and on a CPU without native FP16 arithmetic it converts
     * back to FP32 to compute, so it trades throughput for size.
     *
     * Added because several registry entries shipped FP16 weights behind a `_Q`
     * suffix and a "Quantized" description while declaring STATIC. Selecting
     * `quantization="static"` then returned float16 weights, which is not what
     * the caller asked for and is slower than plain FP32 on most CPUs.
     *
     * Appended last on purpose: the values above are part of the public ABI and
     * must keep their numbers. */
    LEMBED_QUANTIZATION_FP16,
} lembed_quantization_t;

/* =========================================================================
 * Quantization auto-selection result
 *
 * Declared here rather than in autotuner.h because the model creation path
 * resolves LEMBED_QUANTIZATION_AUTO and therefore needs the type without
 * dragging the tuning machinery in.
 * ========================================================================= */

/* One measured variant. file_mb is the size of the weights file, not the
 * resident set: peak RSS is a per-process high-water mark, so it can never be
 * attributed to a variant measured after another one. */
typedef struct {
    int    quantization;      /* lembed_quantization_t */
    double docs_per_sec;
    double latency_ms;
    double file_mb;
} lembed_quantization_measurement_t;

typedef struct {
    int    quantization;      /* winner, as a lembed_quantization_t */
    int    variant_model;     /* registry index of the entry to load */
    int    num_measured;      /* variants in measured[] */
    int    from_cache;        /* 1 = served from cache, 0 = benchmarked now */
    char   reason[192];
    lembed_quantization_measurement_t measured[4];
} lembed_quantization_choice_t;

/* =========================================================================
 * Text Embedding Models (~40 models, matching fastembed-rs)
 * ========================================================================= */

typedef enum {
    LEMBED_TEXT_ALL_MINILM_L6_V2 = 0,
    LEMBED_TEXT_ALL_MINILM_L6_V2_Q,
    LEMBED_TEXT_ALL_MINILM_L12_V2,
    LEMBED_TEXT_ALL_MINILM_L12_V2_Q,
    LEMBED_TEXT_ALL_MPNET_BASE_V2,
    LEMBED_TEXT_BGE_BASE_EN_V15,
    LEMBED_TEXT_BGE_BASE_EN_V15_Q,
    LEMBED_TEXT_BGE_LARGE_EN_V15,
    LEMBED_TEXT_BGE_LARGE_EN_V15_Q,
    LEMBED_TEXT_BGE_SMALL_EN_V15,        /* default */
    LEMBED_TEXT_BGE_SMALL_EN_V15_Q,
    LEMBED_TEXT_NOMIC_EMBED_TEXT_V1,
    LEMBED_TEXT_NOMIC_EMBED_TEXT_V15,
    LEMBED_TEXT_NOMIC_EMBED_TEXT_V15_Q,
    LEMBED_TEXT_PARAPHRASE_ML_MINILM_L12_V2,
    LEMBED_TEXT_PARAPHRASE_ML_MINILM_L12_V2_Q,
    LEMBED_TEXT_PARAPHRASE_ML_MPNET_BASE_V2,
    LEMBED_TEXT_BGE_SMALL_ZH_V15,
    LEMBED_TEXT_BGE_LARGE_ZH_V15,
    LEMBED_TEXT_BGE_M3,
    LEMBED_TEXT_MODERNBERT_EMBED_LARGE,
    LEMBED_TEXT_MULTILINGUAL_E5_SMALL,
    LEMBED_TEXT_MULTILINGUAL_E5_BASE,
    LEMBED_TEXT_MULTILINGUAL_E5_LARGE,
    LEMBED_TEXT_MXBAI_EMBED_LARGE_V1,
    LEMBED_TEXT_MXBAI_EMBED_LARGE_V1_Q,
    LEMBED_TEXT_GTE_BASE_EN_V15,
    LEMBED_TEXT_GTE_BASE_EN_V15_Q,
    LEMBED_TEXT_GTE_LARGE_EN_V15,
    LEMBED_TEXT_GTE_LARGE_EN_V15_Q,
    LEMBED_TEXT_CLIP_VIT_B32,
    LEMBED_TEXT_JINA_EMBEDDINGS_V2_BASE_CODE,
    LEMBED_TEXT_JINA_EMBEDDINGS_V2_BASE_EN,
    LEMBED_TEXT_EMBEDDING_GEMMA_300M,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_XS,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_XS_Q,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_S,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_S_Q,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_M,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_M_Q,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_M_LONG,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_M_LONG_Q,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_L,
    LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_L_Q,
    /* A real dynamic-INT8 export of BAAI/bge-small-en-v1.5, added because the
     * existing BGE_SMALL_EN_V15_Q entry ships FP16 weights and therefore says
     * nothing about INT8 throughput. See LEMBED_TEXT_BGE_SMALL_EN_V15_Q.
     * Appended last: the values above are part of the public ABI. */
    LEMBED_TEXT_BGE_SMALL_EN_V15_INT8,
    LEMBED_TEXT_MODEL_COUNT,
} lembed_text_model_t;

#define LEMBED_TEXT_MODEL_DEFAULT LEMBED_TEXT_BGE_SMALL_EN_V15

/* =========================================================================
 * Sparse Storage Format
 * ========================================================================= */

typedef enum {
    LEMBED_SPARSE_FORMAT_DICT = 0,      /* Dictionary: indices + values arrays, sorted by weight desc (default) */
    LEMBED_SPARSE_FORMAT_INDEX_ORDER = 1, /* Dictionary: indices + values arrays, sorted by index asc */
    LEMBED_SPARSE_FORMAT_CSR = 2,       /* Compressed Sparse Row: indptr + indices + values (requires API extension) */
    LEMBED_SPARSE_FORMAT_NUMPY = 3,     /* NumPy compatible: COO format for Python interop (requires API extension) */
} lembed_sparse_format_t;

typedef enum {
    LEMBED_SPARSE_SPLADE_PP_V1 = 0,     /* default */
    LEMBED_SPARSE_BGE_M3,
    LEMBED_SPARSE_SPLADE_PP_V1_INT8,    /* dynamic int8, one text per run */
    LEMBED_SPARSE_OPENSEARCH_MULTILINGUAL_V1_INT8, /* 15 languages; IDF queries */
    LEMBED_SPARSE_MODEL_COUNT,
} lembed_sparse_model_t;

#define LEMBED_SPARSE_MODEL_DEFAULT LEMBED_SPARSE_SPLADE_PP_V1

/* =========================================================================
 * Image Embedding Models
 * ========================================================================= */

typedef enum {
    LEMBED_IMAGE_CLIP_VIT_B32 = 0,       /* default */
    LEMBED_IMAGE_RESNET50,
    LEMBED_IMAGE_UNICOM_VIT_B16,
    LEMBED_IMAGE_UNICOM_VIT_B32,
    LEMBED_IMAGE_NOMIC_EMBED_VISION_V15,
    LEMBED_IMAGE_CLIP_VIT_B32_QUANTIZED,  /* INT8 quantized, 4x smaller */
    LEMBED_IMAGE_MODEL_COUNT,
} lembed_image_model_t;

#define LEMBED_IMAGE_MODEL_DEFAULT LEMBED_IMAGE_CLIP_VIT_B32

/* =========================================================================
 * Reranker Models
 * ========================================================================= */

typedef enum {
    LEMBED_RERANKER_BGE_BASE = 0,        /* default */
    LEMBED_RERANKER_BGE_V2_M3,
    LEMBED_RERANKER_JINA_V1_TURBO_EN,
    LEMBED_RERANKER_JINA_V2_BASE_MULTILINGUAL,
    LEMBED_RERANKER_JINA_V1_TURBO_EN_QUANTIZED,  /* INT8 quantized, 4x smaller */
    LEMBED_RERANKER_GTE_MULTILINGUAL_BASE,       /* multilingual, 306M, dynamic INT8, Apache-2.0 */
    LEMBED_RERANKER_HORIZON_MULTILINGUAL_SMALL,  /* multilingual, 141M, INT8 embeddings, Apache-2.0 */
    LEMBED_RERANKER_MMINILM_L12_MMARCO,          /* multilingual, 118M, dynamic INT8, Apache-2.0 */
    LEMBED_RERANKER_MODEL_COUNT,
} lembed_reranker_model_t;

#define LEMBED_RERANKER_MODEL_DEFAULT LEMBED_RERANKER_JINA_V1_TURBO_EN_QUANTIZED

/* =========================================================================
 * Multi-vector (late interaction, ColBERT) Models
 * ========================================================================= */

typedef enum {
    LEMBED_MULTIVECTOR_ANSWERAI_COLBERT_SMALL_V1 = 0,   /* default */
    LEMBED_MULTIVECTOR_MODEL_COUNT,
} lembed_multivector_model_t;

#define LEMBED_MULTIVECTOR_MODEL_DEFAULT LEMBED_MULTIVECTOR_ANSWERAI_COLBERT_SMALL_V1

/* =========================================================================
 * Model Info (returned by registry queries)
 * ========================================================================= */

typedef struct {
    const char* model_name;       /* Human-readable name, e.g. "BAAI/bge-small-en-v1.5" */
    const char* model_code;       /* HuggingFace repo, e.g. "Xenova/bge-small-en-v1.5" */
    const char* model_file;       /* ONNX file path within repo */
    const char* description;
    int         dim;              /* Embedding dimension (0 for sparse/reranker) */
    int         max_tokens;       /* Default max token length */
    int         pooling;          /* lembed_pooling_t */
    int         quantization;     /* lembed_quantization_t */
} lembed_model_info_t;

/* =========================================================================
 * Model Descriptor (runtime introspection)
 * Returned by lembed_*_desc() to expose the effective configuration
 * of an already-created embedding context.
 * ========================================================================= */
typedef struct {
    const char*                name;          /* model name or local path */
    int                        dimension;       /* embedding dimension; sparse: vocabulary size */
    int                        max_length;      /* effective max token length */
    int                        pooling;         /* lembed_pooling_t */
    int                        num_threads;     /* threads in use (0 = auto is resolved) */
    int                        batch_size;      /* batch_size configured */
    lembed_execution_provider_t provider;       /* execution provider in use */
    int                        device_id;       /* device id in use */
} lembed_model_desc_t;

/* =========================================================================
 * Runtime Statistics
 * Returned by lembed_*_stats() to expose usage counters for a context.
 * ========================================================================= */
typedef struct {
    uint64_t texts_embedded;    /* total texts processed since context creation */
    uint64_t batches_run;       /* total ONNX inference batches executed */
    double   avg_latency_ms;    /* average wall-clock time per embed() call (ms) */
} lembed_stats_t;

/* Versioned stats with cache fields — compatible with lembed_stats_t base */
typedef struct {
    lembed_stats_t base;
    uint64_t cache_hits;
    uint64_t cache_misses;
    int      cache_size;
} lembed_stats_v2_t;

/* =========================================================================
 * Versioned Model Descriptor (v2)
 * Extends lembed_model_desc_t with quantization and cache info.
 * ========================================================================= */
typedef struct {
    lembed_model_desc_t base;
    int                 quantization; /* lembed_quantization_t */
    int                 cache_size;   /* LRU cache capacity, 0 = disabled */
} lembed_model_desc_v2_t;


/* =========================================================================
 * Opaque Handles
 * ========================================================================= */

typedef struct lembed_text_embedding    lembed_text_embedding_t;
typedef struct lembed_sparse_embedding  lembed_sparse_embedding_ctx_t;
typedef struct lembed_image_embedding   lembed_image_embedding_t;
typedef struct lembed_reranker          lembed_reranker_t;

/* =========================================================================
 * Output Structures
 * ========================================================================= */

/* Dense embedding result (flat array: num_embeddings * dim) */
typedef struct {
    float*  data;
    int     num_embeddings;
    int     dim;
} lembed_embeddings_t;

/* Sparse embedding for a single text */
typedef struct {
    int32_t* indices;
    float*   values;
    int      length;
} lembed_sparse_embedding_t;

/* Batch of sparse embeddings */
typedef struct {
    lembed_sparse_embedding_t* items;
    int count;
} lembed_sparse_embeddings_t;

/* Rerank result for a single document */
typedef struct {
    int   index;
    float score;
} lembed_rerank_result_t;

/* Batch of rerank results */
typedef struct {
    lembed_rerank_result_t* items;
    int count;
} lembed_rerank_results_t;

/* =========================================================================
 * Init Options
 * ========================================================================= */

typedef struct {
    lembed_text_model_t         model;
    lembed_execution_provider_t provider;
    int                         device_id;
    const char*                 cache_dir;    /* NULL = default */
    int                         max_length;   /* 0 = model default */
    int                         num_threads;  /* 0 = auto */
    int                         show_download_progress;
    int                         batch_size;   /* 0 = default (256) */
    int                         offline;      /* 1 = skip downloads, use cache only */
    int                         pooling;      /* lembed_pooling_t, for local models without config.json */
    int                         dim;          /* embedding dim, for local models without config.json */
    /* llama.cpp specific options */
    int                         llama_n_ctx;  /* context size (0 = model default) */
    int                         llama_n_gpu_layers; /* GPU layers for llama.cpp (-1 = all, 0 = CPU) */
    int                         llama_verbose; /* 1 = enable llama.cpp logging */
    int                         llama_n_batch; /* max tokens per llama_encode() (0 = model default) */
    int                         auto_workers;   /* 1 = auto-detect optimal workers/sessions */
    int                         cache_size;     /* 0 = disabled, >0 = LRU cache capacity */
    /* Backend selection */
    lembed_backend_t            backend;       /* ONNX, LLAMACPP, or AUTO */
    /* ONNX batching strategy */
    int                         batch_strategy; /* lembed_batch_strategy_t (ONNX only) */
} lembed_text_options_t;

/* =========================================================================
 * Versioned Text Embedding Options (v2)
 * Extends lembed_text_options_t with quantization field.
 * ========================================================================= */
typedef struct {
    lembed_text_options_t base;
    int                   quantization; /* lembed_quantization_t */
} lembed_text_options_v2_t;

/* Batching strategy for ONNX backend.
 * A text model whose graph uses DynamicQuantizeLinear (dynamic int8) always
 * runs as LEMBED_BATCH_SEQUENTIAL: its int8 scale spans the whole batch, so
 * batching would make a text's vector depend on its neighbours. */
typedef enum {
    LEMBED_BATCH_SEQUENTIAL = 0,    /* One text at a time (no batching) */
    LEMBED_BATCH_FIXED = 1,         /* Fixed-size batches (naive, may pad heavily) */
    LEMBED_BATCH_LENGTH_BUCKET = 2, /* Sort by length, then batch (minimizes padding) */
} lembed_batch_strategy_t;

typedef struct {
    lembed_sparse_model_t       model;
    lembed_execution_provider_t provider;
    int                         device_id;
    const char*                 cache_dir;
    int                         max_length;
    int                         num_threads;
    int                         show_download_progress;
    int                         batch_size;   /* 0 = backend-specific default */
    int                         offline;
    int                         top_k;        /* max terms to keep (0 = all) */
    float                       min_weight;   /* pruning threshold */
    int                         storage_format; /* lembed_sparse_format_t */
    int                         workers;      /* GGUF only: independent graphs sharing
                                                 num_threads; 0 = auto (num_threads / 2) */
} lembed_sparse_options_t;

typedef struct {
    lembed_image_model_t        model;
    lembed_execution_provider_t provider;
    int                         device_id;
    const char*                 cache_dir;
    int                         num_threads;
    int                         show_download_progress;
    int                         batch_size;
    int                         offline;
    int                         dim;          /* for local models without config.json */
} lembed_image_options_t;

typedef struct {
    lembed_reranker_model_t     model;
    lembed_execution_provider_t provider;
    int                         device_id;
    const char*                 cache_dir;
    int                         max_length;
    int                         num_threads;
    int                         show_download_progress;
    int                         batch_size;
    int                         offline;
    /* Backend selection */
    lembed_backend_t            backend;       /* ONNX, LLAMACPP, or AUTO */
    /* llama.cpp specific options */
    int                         llama_n_ctx;  /* context size (0 = model default) */
    int                         llama_n_gpu_layers; /* GPU layers for llama.cpp (-1 = all, 0 = CPU) */
    int                         llama_verbose; /* 1 = enable llama.cpp logging */
    int                         llama_n_batch; /* max tokens per llama_encode() (0 = model default) */
    int                         auto_workers;   /* 1 = auto-detect optimal workers/sessions */
    int                         cache_size;     /* 0 = disabled, >0 = LRU cache capacity */
} lembed_reranker_options_t;

/* =========================================================================
 * Versioned Reranker Options (v2)
 * Extends lembed_reranker_options_t with quantization field.
 * ========================================================================= */
typedef struct {
    lembed_reranker_options_t base;
    int                       quantization; /* lembed_quantization_t */
} lembed_reranker_options_v2_t;

/* User-defined model (bring-your-own ONNX) */
typedef struct {
    const unsigned char* onnx_data;
    size_t               onnx_data_size;
    const unsigned char* tokenizer_json;
    size_t               tokenizer_json_size;
    const unsigned char* config_json;       /* optional, may be NULL */
    size_t               config_json_size;
    lembed_pooling_t     pooling;
    int                  dim;
    int                  max_length;
} lembed_user_defined_model_t;

/* =========================================================================
 * Memory Free Functions (forward declarations)
 * ========================================================================= */

void lembed_embeddings_free(lembed_embeddings_t* result);
void lembed_sparse_embeddings_free(lembed_sparse_embeddings_t* result);
void lembed_rerank_results_free(lembed_rerank_results_t* result);

/* Versioned option defaults */
lembed_text_options_v2_t lembed_text_options_default_v2(void);
lembed_reranker_options_v2_t lembed_reranker_options_default_v2(void);

#ifdef __cplusplus
}
#endif

/* ---- Implementation of defaults and free functions ---- */
#ifdef LIBEMBEDDING_IMPLEMENTATION
#ifndef LIBEMBEDDING_TYPES_IMPL
#define LIBEMBEDDING_TYPES_IMPL

#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

lembed_text_options_t lembed_text_options_default(void) {
    lembed_text_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.model = LEMBED_TEXT_MODEL_DEFAULT;
    opts.provider = LEMBED_PROVIDER_CPU;
    opts.show_download_progress = 1;
    opts.batch_size = LEMBED_DEFAULT_BATCH_SIZE;
    opts.pooling = LEMBED_POOLING_MEAN;
    opts.llama_n_gpu_layers = 0;
    opts.batch_strategy = LEMBED_BATCH_LENGTH_BUCKET;
    opts.backend = LEMBED_BACKEND_AUTO;  /* Auto-detect backend by default */
    opts.auto_workers = 0;                /* Manual worker count by default */
    opts.cache_size = 0;                  /* No cache by default */
    return opts;
}

lembed_sparse_options_t lembed_sparse_options_default(void) {
    lembed_sparse_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.model = LEMBED_SPARSE_MODEL_DEFAULT;
    opts.provider = LEMBED_PROVIDER_CPU;
    opts.show_download_progress = 1;
    opts.batch_size = 0;
    return opts;
}

lembed_image_options_t lembed_image_options_default(void) {
    lembed_image_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.model = LEMBED_IMAGE_MODEL_DEFAULT;
    opts.provider = LEMBED_PROVIDER_CPU;
    opts.show_download_progress = 1;
    opts.batch_size = LEMBED_DEFAULT_BATCH_SIZE;
    return opts;
}

lembed_reranker_options_t lembed_reranker_options_default(void) {
    lembed_reranker_options_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.model = LEMBED_RERANKER_MODEL_DEFAULT;
    opts.provider = LEMBED_PROVIDER_CPU;
    opts.show_download_progress = 1;
    opts.batch_size = LEMBED_DEFAULT_BATCH_SIZE;
    opts.backend = LEMBED_BACKEND_AUTO;
    opts.llama_n_gpu_layers = 0;
    opts.auto_workers = 0;
    opts.cache_size = 0;
    return opts;
}

lembed_text_options_v2_t lembed_text_options_default_v2(void) {
    lembed_text_options_v2_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.base = lembed_text_options_default();
    opts.quantization = LEMBED_QUANTIZATION_NONE;
    return opts;
}

lembed_reranker_options_v2_t lembed_reranker_options_default_v2(void) {
    lembed_reranker_options_v2_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.base = lembed_reranker_options_default();
    opts.quantization = LEMBED_QUANTIZATION_NONE;
    return opts;
}

void lembed_embeddings_free(lembed_embeddings_t* result) {
    if (result) {
        free(result->data);
        result->data = NULL;
        result->num_embeddings = 0;
        result->dim = 0;
    }
}

void lembed_sparse_embeddings_free(lembed_sparse_embeddings_t* result) {
    if (result) {
        for (int i = 0; i < result->count; i++) {
            free(result->items[i].indices);
            free(result->items[i].values);
        }
        free(result->items);
        result->items = NULL;
        result->count = 0;
    }
}

void lembed_rerank_results_free(lembed_rerank_results_t* result) {
    if (result) {
        free(result->items);
        result->items = NULL;
        result->count = 0;
    }
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LIBEMBEDDING_TYPES_IMPL */
#endif /* LIBEMBEDDING_IMPLEMENTATION */

#endif /* LIBEMBEDDING_TYPES_H */
