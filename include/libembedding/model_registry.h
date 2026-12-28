/*
 * libembedding - C Header-Only Embedding Library
 * model_registry.h - Model registry query API
 *
 * Auteur: Adib Mohsin (pacifio/libembedding), David Orel
 * Version: 2.5.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_MODEL_REGISTRY_H
#define LIBEMBEDDING_MODEL_REGISTRY_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Query model info by enum value */
lembed_status_t lembed_get_text_model_info(lembed_text_model_t model, lembed_model_info_t* out);
lembed_status_t lembed_get_sparse_model_info(lembed_sparse_model_t model, lembed_model_info_t* out);
lembed_status_t lembed_get_image_model_info(lembed_image_model_t model, lembed_model_info_t* out);
lembed_status_t lembed_get_reranker_model_info(lembed_reranker_model_t model, lembed_model_info_t* out);
lembed_status_t lembed_get_multivector_model_info(lembed_multivector_model_t model, lembed_model_info_t* out);

/* List all supported models (returns pointer to static data, do not free) */
lembed_status_t lembed_list_text_models(const lembed_model_info_t** out, int* count);
lembed_status_t lembed_list_sparse_models(const lembed_model_info_t** out, int* count);
lembed_status_t lembed_list_image_models(const lembed_model_info_t** out, int* count);
lembed_status_t lembed_list_reranker_models(const lembed_model_info_t** out, int* count);
lembed_status_t lembed_list_multivector_models(const lembed_model_info_t** out, int* count);

/* Lookup model enum from HuggingFace model code string, returns -1 if not found */
int lembed_find_text_model_by_code(const char* model_code);
int lembed_find_sparse_model_by_code(const char* model_code);
int lembed_find_image_model_by_code(const char* model_code);
int lembed_find_reranker_model_by_code(const char* model_code);
int lembed_find_multivector_model_by_code(const char* model_code);

/* Resolve a quantization request to the registry entry that provides it.
 *
 * The match is on model_name (the canonical registry name), not model_code: a
 * HuggingFace repo matches no entry. Each quantized sibling is its own registry
 * entry with its own model_file, so this selects a different set of weights,
 * not a different session configuration.
 *
 * Returns the entry index, or -1 when this model has no entry in the requested
 * mode. On -1 the thread-local error names the mode asked for and the modes the
 * model actually has.
 *
 * AUTO is not a weights selection: no registry entry carries that mode, so it
 * always returns -1 -- and it still sets the thread-local error, like any mode
 * that cannot be resolved. Callers that accept AUTO must therefore check for it
 * before calling: lembed_text_embedding_create_v2() resolves an explicit mode
 * only, and never calls this with AUTO. */
int lembed_find_text_model_variant(const char* model_name, int quantization);

/* Resolve a user-supplied model string to a registry entry, accepting either
 * form of the name: the HuggingFace repo (model_code) or the canonical
 * registry name (model_name).
 *
 * Every entry point that takes a model as a string should go through this.
 * The two names are genuinely different strings for the same model --
 * "Qdrant/all-MiniLM-L6-v2-onnx" and "sentence-transformers/all-MiniLM-L6-v2"
 * are one model -- and a caller holding one of them has no reason to know that
 * the other is the one some function expects. Requiring the caller to remember
 * which of the two a given function takes is a trap, not a type system: it is
 * invisible at compile time and fails at runtime with MODEL_NOT_FOUND.
 *
 * This mirrors what the Python bindings already do in resolve_text_model(), and
 * what the reranker benchmark already did on its own (bench_reranker_config
 * matched model_name or model_code). The C API now behaves the same way
 * everywhere.
 *
 * Resolution order: exact model_code, then exact model_name. Returns the entry
 * index, or -1 with the thread-local error set. On success the caller should
 * prefer info.model_code as the canonical string, so a cache keyed on it can be
 * found again by a caller that passed the other form. */
int lembed_resolve_text_model(const char* model);
int lembed_resolve_reranker_model(const char* model);
int lembed_resolve_sparse_model(const char* model);
int lembed_resolve_multivector_model(const char* model);

/* Download size, in MB, of a registry model: model_file plus its external
 * weights (".onnx_data"), as measured on HuggingFace. model_code and model_file
 * are the fields of a lembed_model_info_t. Returns -1 for a pair that is not in
 * the registry. */
int lembed_model_download_size_mb(const char* model_code, const char* model_file);

/* Largest registry model, in MB, that may be loaded on this platform; 0 means
 * no limit.
 *
 * On Android and iOS a phone's memory is the constraint: a registry model above
 * LEMBED_MOBILE_MODEL_LIMIT_MB is refused by name, before any download, with an
 * error that lists the light models of the same kind. Setting the environment
 * variable LIBEMBEDDING_ALLOW_LARGE_MODELS=1 lifts the limit (this returns 0).
 * A model passed by local path is never checked. Elsewhere this returns 0;
 * LIBEMBEDDING_FORCE_MOBILE_MODEL_LIMIT=1 applies the mobile limit on any
 * platform, to test an application's behaviour on a desktop. */
int lembed_mobile_model_limit_mb(void);

#define LEMBED_MOBILE_MODEL_LIMIT_MB 150

/* Licence restriction of a registry model (#201).
 *
 * The project accepts only MIT-compatible licences; the few registry entries
 * that are not stay in the enums (removing them would shift the indices) but
 * are refused at load time unless LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES is
 * set. model_code is the lembed_model_info_t field.
 *
 * Returns 1 when the model is under a restricted licence and sets *licence
 * (e.g. "CC-BY-NC-4.0") and *detail (a short reason) to static strings; either
 * pointer may be NULL. Returns 0, leaving them untouched, for every other
 * model, NULL included. */
int lembed_model_license_restriction(const char* model_code,
                                     const char** licence, const char** detail);

/* 1 when LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES is set to a value other than
 * "" or "0", so restricted models load and are listed; 0 otherwise. */
int lembed_restricted_licenses_allowed(void);

#ifdef __cplusplus
}
#endif

/* ---- Implementation ---- */
#ifdef LIBEMBEDDING_IMPLEMENTATION
#ifndef LIBEMBEDDING_MODEL_REGISTRY_IMPL
#define LIBEMBEDDING_MODEL_REGISTRY_IMPL

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <TargetConditionals.h>  /* TARGET_OS_IPHONE, for the mobile model limit */
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>             /* GetEnvironmentVariableA, see lembed__env_is_one */
#endif

/* Provides lembed::detail::set_error() used for registry diagnostics. */
#include "error.h"
/* Raw-value range checks for enums received from the caller. */
#include "detail/enum_check.hpp"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Text Model Registry Data
 * ========================================================================= */

static const lembed_model_info_t lembed__text_models[] = {
    /* LEMBED_TEXT_ALL_MINILM_L6_V2 */
    { "sentence-transformers/all-MiniLM-L6-v2", "Qdrant/all-MiniLM-L6-v2-onnx",
      "model.onnx", "Sentence Transformer model, MiniLM-L6-v2",
      384, 256, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_ALL_MINILM_L6_V2_Q */
    { "sentence-transformers/all-MiniLM-L6-v2", "Xenova/all-MiniLM-L6-v2",
      "onnx/model_quantized.onnx", "Quantized Sentence Transformer, MiniLM-L6-v2",
      384, 256, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_ALL_MINILM_L12_V2 */
    { "sentence-transformers/all-MiniLM-L12-v2", "Xenova/all-MiniLM-L12-v2",
      "onnx/model.onnx", "Sentence Transformer model, MiniLM-L12-v2",
      384, 128, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_ALL_MINILM_L12_V2_Q */
    { "sentence-transformers/all-MiniLM-L12-v2", "Xenova/all-MiniLM-L12-v2",
      "onnx/model_quantized.onnx", "Quantized Sentence Transformer, MiniLM-L12-v2",
      384, 128, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_ALL_MPNET_BASE_V2 */
    { "sentence-transformers/all-mpnet-base-v2", "Xenova/all-mpnet-base-v2",
      "onnx/model.onnx", "Sentence Transformer model, mpnet-base-v2",
      768, 384, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_BGE_BASE_EN_V15 */
    { "BAAI/bge-base-en-v1.5", "Xenova/bge-base-en-v1.5",
      "onnx/model.onnx", "v1.5 release of the base English model",
      768, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_BGE_BASE_EN_V15_Q */
    { "BAAI/bge-base-en-v1.5", "Qdrant/bge-base-en-v1.5-onnx-Q",
      "model_optimized.onnx", "FP16 v1.5 base English model (ORT-optimized graph)",
      768, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_FP16 },
    /* LEMBED_TEXT_BGE_LARGE_EN_V15 */
    { "BAAI/bge-large-en-v1.5", "Xenova/bge-large-en-v1.5",
      "onnx/model.onnx", "v1.5 release of the large English model",
      1024, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_BGE_LARGE_EN_V15_Q */
    { "BAAI/bge-large-en-v1.5", "Qdrant/bge-large-en-v1.5-onnx-Q",
      "model_optimized.onnx", "FP16 v1.5 large English model (ORT-optimized graph)",
      1024, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_FP16 },
    /* LEMBED_TEXT_BGE_SMALL_EN_V15 (default) */
    { "BAAI/bge-small-en-v1.5", "Xenova/bge-small-en-v1.5",
      "onnx/model.onnx", "v1.5 release of the fast and default English model",
      384, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_BGE_SMALL_EN_V15_Q */
    { "BAAI/bge-small-en-v1.5", "Qdrant/bge-small-en-v1.5-onnx-Q",
      "model_optimized.onnx", "FP16 v1.5 fast and default English model (ORT-optimized graph)",
      384, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_FP16 },
    /* LEMBED_TEXT_NOMIC_EMBED_TEXT_V1 */
    { "nomic-ai/nomic-embed-text-v1", "nomic-ai/nomic-embed-text-v1",
      "onnx/model.onnx", "8192 context length English model",
      768, 8192, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_NOMIC_EMBED_TEXT_V15 */
    { "nomic-ai/nomic-embed-text-v1.5", "nomic-ai/nomic-embed-text-v1.5",
      "onnx/model.onnx", "v1.5 8192 context length English model",
      768, 8192, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_NOMIC_EMBED_TEXT_V15_Q */
    { "nomic-ai/nomic-embed-text-v1.5", "nomic-ai/nomic-embed-text-v1.5",
      "onnx/model_quantized.onnx", "Quantized v1.5 8192 context length English model",
      768, 8192, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_PARAPHRASE_ML_MINILM_L12_V2 */
    { "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
      "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
      "onnx/model.onnx", "Multi-lingual model",
      384, 128, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_PARAPHRASE_ML_MINILM_L12_V2_Q */
    { "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
      "Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q",
      "model_optimized.onnx", "FP16 multi-lingual model (ORT-optimized graph)",
      384, 128, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_FP16 },
    /* LEMBED_TEXT_PARAPHRASE_ML_MPNET_BASE_V2 */
    { "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
      "Xenova/paraphrase-multilingual-mpnet-base-v2",
      "onnx/model.onnx", "Sentence-transformers model for clustering or semantic search",
      768, 128, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_BGE_SMALL_ZH_V15 */
    { "BAAI/bge-small-zh-v1.5", "Xenova/bge-small-zh-v1.5",
      "onnx/model.onnx", "v1.5 release of the small Chinese model",
      512, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_BGE_LARGE_ZH_V15 */
    { "BAAI/bge-large-zh-v1.5", "Xenova/bge-large-zh-v1.5",
      "onnx/model.onnx", "v1.5 release of the large Chinese model",
      1024, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_BGE_M3 */
    { "BAAI/bge-m3", "BAAI/bge-m3",
      "onnx/model.onnx", "Multilingual M3, 8192 context, 100+ languages",
      1024, 8192, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_MODERNBERT_EMBED_LARGE */
    { "lightonai/modernbert-embed-large", "lightonai/modernbert-embed-large",
      "onnx/model.onnx", "Large model of ModernBert Text Embeddings",
      1024, 8192, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_MULTILINGUAL_E5_SMALL */
    { "intfloat/multilingual-e5-small", "intfloat/multilingual-e5-small",
      "onnx/model.onnx", "Small multilingual E5 Text Embeddings",
      384, 512, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_MULTILINGUAL_E5_BASE */
    { "intfloat/multilingual-e5-base", "intfloat/multilingual-e5-base",
      "onnx/model.onnx", "Base multilingual E5 Text Embeddings",
      768, 512, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_MULTILINGUAL_E5_LARGE */
    { "intfloat/multilingual-e5-large", "Qdrant/multilingual-e5-large-onnx",
      "model.onnx", "Large multilingual E5 Text Embeddings",
      1024, 512, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_MXBAI_EMBED_LARGE_V1 */
    { "mixedbread-ai/mxbai-embed-large-v1", "mixedbread-ai/mxbai-embed-large-v1",
      "onnx/model.onnx", "Large English embedding model from MixedBread.ai",
      1024, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_MXBAI_EMBED_LARGE_V1_Q */
    { "mixedbread-ai/mxbai-embed-large-v1", "mixedbread-ai/mxbai-embed-large-v1",
      "onnx/model_quantized.onnx", "Quantized large English model from MixedBread.ai",
      1024, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_GTE_BASE_EN_V15 */
    { "Alibaba-NLP/gte-base-en-v1.5", "Alibaba-NLP/gte-base-en-v1.5",
      "onnx/model.onnx", "Base English embedding model from Alibaba",
      768, 8192, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_GTE_BASE_EN_V15_Q */
    { "Alibaba-NLP/gte-base-en-v1.5", "Alibaba-NLP/gte-base-en-v1.5",
      "onnx/model_quantized.onnx", "Quantized base English model from Alibaba",
      768, 8192, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_GTE_LARGE_EN_V15 */
    { "Alibaba-NLP/gte-large-en-v1.5", "Alibaba-NLP/gte-large-en-v1.5",
      "onnx/model.onnx", "Large English embedding model from Alibaba",
      1024, 8192, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_GTE_LARGE_EN_V15_Q */
    { "Alibaba-NLP/gte-large-en-v1.5", "Alibaba-NLP/gte-large-en-v1.5",
      "onnx/model_quantized.onnx", "Quantized large English model from Alibaba",
      1024, 8192, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_CLIP_VIT_B32 */
    { "openai/clip-vit-base-patch32", "Qdrant/clip-ViT-B-32-text",
      "model.onnx", "CLIP text encoder based on ViT-B/32",
      512, 77, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_JINA_EMBEDDINGS_V2_BASE_CODE */
    { "jinaai/jina-embeddings-v2-base-code", "jinaai/jina-embeddings-v2-base-code",
      "onnx/model.onnx", "Jina embeddings v2 base code",
      768, 8192, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_JINA_EMBEDDINGS_V2_BASE_EN */
    { "jinaai/jina-embeddings-v2-base-en", "jinaai/jina-embeddings-v2-base-en",
      "model.onnx", "Jina embeddings v2 base English",
      768, 8192, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_EMBEDDING_GEMMA_300M */
    { "google/embeddinggemma-300m", "onnx-community/embeddinggemma-300m-ONNX",
      "onnx/model.onnx", "EmbeddingGemma 300M parameter model from Google",
      768, 2048, LEMBED_POOLING_MEAN, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_XS */
    { "snowflake/snowflake-arctic-embed-xs", "snowflake/snowflake-arctic-embed-xs",
      "onnx/model.onnx", "Snowflake Arctic embed model, xs",
      384, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_XS_Q */
    { "snowflake/snowflake-arctic-embed-xs", "snowflake/snowflake-arctic-embed-xs",
      "onnx/model_quantized.onnx", "Quantized Snowflake Arctic embed, xs",
      384, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_S */
    { "snowflake/snowflake-arctic-embed-s", "snowflake/snowflake-arctic-embed-s",
      "onnx/model.onnx", "Snowflake Arctic embed model, small",
      384, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_S_Q */
    { "snowflake/snowflake-arctic-embed-s", "snowflake/snowflake-arctic-embed-s",
      "onnx/model_quantized.onnx", "Quantized Snowflake Arctic embed, small",
      384, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_M */
    { "snowflake/snowflake-arctic-embed-m", "Snowflake/snowflake-arctic-embed-m",
      "onnx/model.onnx", "Snowflake Arctic embed model, medium",
      768, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_M_Q */
    { "snowflake/snowflake-arctic-embed-m", "Snowflake/snowflake-arctic-embed-m",
      "onnx/model_quantized.onnx", "Quantized Snowflake Arctic embed, medium",
      768, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_M_LONG */
    { "snowflake/snowflake-arctic-embed-m-long", "snowflake/snowflake-arctic-embed-m-long",
      "onnx/model.onnx", "Snowflake Arctic embed, medium with 2048 context",
      768, 2048, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_M_LONG_Q */
    { "snowflake/snowflake-arctic-embed-m-long", "snowflake/snowflake-arctic-embed-m-long",
      "onnx/model_quantized.onnx", "Quantized Snowflake Arctic embed, medium 2048 ctx",
      768, 2048, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_L */
    { "snowflake/snowflake-arctic-embed-l", "snowflake/snowflake-arctic-embed-l",
      "onnx/model.onnx", "Snowflake Arctic embed model, large",
      1024, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_L_Q */
    { "snowflake/snowflake-arctic-embed-l", "snowflake/snowflake-arctic-embed-l",
      "onnx/model_quantized.onnx", "Quantized Snowflake Arctic embed, large",
      1024, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_DYNAMIC },
    /* A genuine INT8 export of BAAI/bge-small-en-v1.5, added so INT8 throughput
     * can be measured on BGE at all. The BGE_SMALL_EN_V15_Q entry above is FP16
     * and says nothing about INT8. This one is 33 MB against 127 MB FP32 (a
     * quarter, i.e. real int8 weights: 144 INT8 + 6 UINT8 initializers) and its
     * graph is the dynamic-quantization pattern -- 72 MatMulInteger fed by 48
     * DynamicQuantizeLinear -- hence the `dynamic` tag, not `static`.
     *
     * Must stay last: this table is indexed by the enum, and the enum value is
     * appended rather than inserted so the public values keep their numbers. */
    /* LEMBED_TEXT_BGE_SMALL_EN_V15_INT8 */
    { "BAAI/bge-small-en-v1.5", "onnx-community/bge-small-en-v1.5-ONNX",
      "onnx/model_quantized.onnx", "INT8 v1.5 fast and default English model (dynamic quantization)",
      384, 512, LEMBED_POOLING_CLS, LEMBED_QUANTIZATION_DYNAMIC },
};

/* =========================================================================
 * Sparse Model Registry Data
 * ========================================================================= */

static const lembed_model_info_t lembed__sparse_models[] = {
    /* LEMBED_SPARSE_SPLADE_PP_V1 */
    { "prithivida/Splade_PP_en_v1", "Qdrant/Splade_PP_en_v1",
      "model.onnx", "SPLADE++ sparse vector model, v1",
      0, 512, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_SPARSE_BGE_M3 */
    { "BAAI/bge-m3", "BAAI/bge-m3",
      "onnx/model.onnx", "BGE-M3 sparse embedding, 8192 context, 100+ languages",
      0, 8192, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_SPARSE_SPLADE_PP_V1_INT8: SPLADE++ v1 with INT8 MatMul weights
     * (per channel, dynamic activations), built and checked by
     * github.com/dorel14/splade-pp-en-v1-int8. 206 MB instead of 532; 3.8
     * docs/s instead of 1.5 on an i7-1065G7; BEIR SciFact nDCG@10 0.8136
     * against 0.8110. Its term weights differ from FP32 (cosine 0.997): an
     * index built with one cannot be queried with the other. */
    { "dorel14/Splade_PP_en_v1-int8", "dorel14/Splade_PP_en_v1-int8",
      "model.onnx", "SPLADE++ v1, INT8 (2.5x faster on CPU, same quality)",
      0, 512, 0, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_SPARSE_OPENSEARCH_MULTILINGUAL_V1_INT8: OpenSearch's multilingual
     * sparse model (15 languages, French included), exported to ONNX and made
     * INT8 by github.com/dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8
     * (layer 9's FFN output kept in FP32). Asymmetric: documents go through the
     * model, queries are weighted by idf.json with no model run
     * (lembed_sparse_text_embedding_embed_query). French Alloprof (#220):
     * nDCG@10 0.540 against 0.549 in FP32 and 0.429 for BM25; 4.4 docs/s on
     * 2 cores, 3.6 times FP32. */
    { "dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8",
      "dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8",
      "model.onnx", "OpenSearch multilingual sparse v1, INT8 (15 languages, IDF queries)",
      0, 512, 0, LEMBED_QUANTIZATION_DYNAMIC },
};

/* =========================================================================
 * Multi-vector (ColBERT) Model Registry Data
 *
 * Apache-2.0 (MIT-compatible). model_file is vespa_colbert.onnx: the graph the
 * multivector loader was validated against; the repo's model.onnx is a second,
 * unvalidated export and is deliberately not downloaded. dim is the projected
 * ColBERT vector size, max_tokens the document length (onnx_config.json).
 * ========================================================================= */

static const lembed_model_info_t lembed__multivector_models[] = {
    /* LEMBED_MULTIVECTOR_ANSWERAI_COLBERT_SMALL_V1 */
    { "answerdotai/answerai-colbert-small-v1", "answerdotai/answerai-colbert-small-v1",
      "vespa_colbert.onnx", "answerai-colbert-small-v1, ColBERT late-interaction model (English, 96-dim vectors)",
      96, 300, 0, LEMBED_QUANTIZATION_NONE },
};

/* =========================================================================
 * Image Model Registry Data
 * ========================================================================= */

static const lembed_model_info_t lembed__image_models[] = {
    /* LEMBED_IMAGE_CLIP_VIT_B32 */
    { "openai/clip-vit-base-patch32", "Qdrant/clip-ViT-B-32-vision",
      "model.onnx", "CLIP vision encoder based on ViT-B/32",
      512, 0, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_IMAGE_RESNET50 */
    { "microsoft/resnet-50", "Qdrant/resnet50-onnx",
      "model.onnx", "ResNet-50 image embedding model",
      2048, 0, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_IMAGE_UNICOM_VIT_B16 */
    { "open-metric-learning/unicom-vit-b-16", "Qdrant/Unicom-ViT-B-16",
      "model.onnx", "Unicom ViT-B-16 from open-metric-learning",
      768, 0, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_IMAGE_UNICOM_VIT_B32 */
    { "open-metric-learning/unicom-vit-b-32", "Qdrant/Unicom-ViT-B-32",
      "model.onnx", "Unicom ViT-B-32 from open-metric-learning",
      512, 0, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_IMAGE_NOMIC_EMBED_VISION_V15 */
    { "nomic-ai/nomic-embed-vision-v1.5", "nomic-ai/nomic-embed-vision-v1.5",
      "onnx/model.onnx", "Nomic embed vision v1.5",
      768, 0, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_IMAGE_CLIP_VIT_B32_QUANTIZED: the graph quantizes its activations
     * at run time (DynamicQuantizeLinear), so it is dynamic INT8, not static,
     * and runs one image per ONNX call (image_embedding.h). */
    { "openai/clip-vit-base-patch32-quantized", "Xenova/clip-vit-base-patch32",
      "onnx/vision_model_int8.onnx", "CLIP vision encoder (dynamic INT8)",
      512, 0, 0, LEMBED_QUANTIZATION_DYNAMIC },
};

/* =========================================================================
 * Reranker Model Registry Data
 * ========================================================================= */

static const lembed_model_info_t lembed__reranker_models[] = {
    /* LEMBED_RERANKER_BGE_BASE */
    { "BAAI/bge-reranker-base", "BAAI/bge-reranker-base",
      "onnx/model.onnx", "Reranker model for English and Chinese",
      0, 512, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_RERANKER_BGE_V2_M3 */
    { "BAAI/bge-reranker-v2-m3", "rozgo/bge-reranker-v2-m3",
      "model.onnx", "Multilingual reranker model",
      0, 512, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_RERANKER_JINA_V1_TURBO_EN */
    { "jinaai/jina-reranker-v1-turbo-en", "jinaai/jina-reranker-v1-turbo-en",
      "onnx/model.onnx", "Jina reranker v1 turbo English",
      0, 8192, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_RERANKER_JINA_V2_BASE_MULTILINGUAL */
    { "jinaai/jina-reranker-v2-base-multilingual", "jinaai/jina-reranker-v2-base-multilingual",
      "onnx/model.onnx", "Jina reranker v2 base multilingual",
      0, 8192, 0, LEMBED_QUANTIZATION_NONE },
    /* LEMBED_RERANKER_JINA_V1_TURBO_EN_QUANTIZED: the graph quantizes its
     * activations at run time (26 DynamicQuantizeLinear nodes), so it is
     * dynamic INT8, not static (no QDQ pairs). */
    { "jinaai/jina-reranker-v1-turbo-en-quantized", "jinaai/jina-reranker-v1-turbo-en",
      "onnx/model_quantized.onnx", "Jina reranker v1 turbo English (dynamic INT8)",
      0, 8192, 0, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_RERANKER_GTE_MULTILINGUAL_BASE (#203): the CPU-friendly
     * multilingual reranker, in place of jina-reranker-v2 (CC-BY-NC).
     * Alibaba-NLP/gte-multilingual-reranker-base (Apache-2.0, 306M, 70+
     * languages), ONNX export of onnx-community. 12 layers, XLM-R tokenizer
     * (Unigram), inputs input_ids + attention_mask + token_type_ids. The INT8
     * file: 50 DynamicQuantizeLinear nodes, so dynamic, one pair per run (T46);
     * the FP32 file is 1.2 GB. On 2 cores, 20 short passages: 0.8 s. */
    { "Alibaba-NLP/gte-multilingual-reranker-base", "onnx-community/gte-multilingual-reranker-base",
      "onnx/model_quantized.onnx", "GTE multilingual reranker base (dynamic INT8, 70+ languages)",
      0, 8192, 0, LEMBED_QUANTIZATION_DYNAMIC },
    /* LEMBED_RERANKER_HORIZON_MULTILINGUAL_SMALL (#206): 141M, 40+ languages,
     * Apache-2.0 (base mmBERT-small, MIT). The INT8 file only quantizes the
     * embedding table: no DynamicQuantizeLinear, so pairs are batched and the
     * scores stay within 0.001 of FP32 on average (model card). Trained with
     * 384 tokens per pair, but 512 ranks better: nDCG@10 on SciFact 0.7370
     * against 0.7319, and it is the length used in the model card. */
    { "Horizon-Labs/multilingual-reranker-small", "Horizon-Labs/multilingual-reranker-small",
      "onnx/model_quantized.onnx", "Horizon Labs multilingual reranker small (INT8 embeddings, 40+ languages)",
      0, 512, 0, LEMBED_QUANTIZATION_STATIC },
    /* LEMBED_RERANKER_MMINILM_L12_MMARCO: 118M, 384 hidden dimensions,
     * Apache-2.0, trained on mMARCO (14 languages, French included). The
     * fastest multilingual reranker here. The repository also has a signed
     * file (model_qint8_avx512_vnni.onnx), faster still, but its weights use
     * the full 8 bits and overflow on x86 CPUs without VNNI. */
    { "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
      "onnx/model_quint8_avx2.onnx", "mMiniLMv2 L12 multilingual reranker (dynamic INT8, 14 languages)",
      0, 512, 0, LEMBED_QUANTIZATION_DYNAMIC },
};

/* =========================================================================
 * Additional files lookup (models that need extra files beyond the ONNX model)
 * ========================================================================= */

typedef struct {
    int         model_enum;
    int         model_type;  /* 0=text, 1=sparse, 2=image, 3=reranker, 4=multivector */
    const char* files[4];    /* NULL-terminated list */
} lembed__additional_files_entry_t;

#define LEMBED__MODEL_TYPE_TEXT     0
#define LEMBED__MODEL_TYPE_SPARSE   1
#ifndef LIBEMBEDDING_NO_IMAGE
#define LEMBED__MODEL_TYPE_IMAGE    2
#endif
#define LEMBED__MODEL_TYPE_RERANKER 3
#define LEMBED__MODEL_TYPE_MULTIVECTOR 4

static const lembed__additional_files_entry_t lembed__additional_files[] = {
    { LEMBED_TEXT_BGE_M3,            LEMBED__MODEL_TYPE_TEXT,     { "onnx/model.onnx_data", "onnx/Constant_7_attr__value", NULL } },
    { LEMBED_TEXT_MULTILINGUAL_E5_LARGE, LEMBED__MODEL_TYPE_TEXT, { "model.onnx_data", NULL } },
    { LEMBED_TEXT_EMBEDDING_GEMMA_300M,  LEMBED__MODEL_TYPE_TEXT, { "onnx/model.onnx_data", NULL } },
    /* External data sits next to the graph: 414 KB of graph plus 33 MB of INT8
     * weights. Without this entry the downloader fetches only the graph and the
     * session fails to load the model. */
    { LEMBED_TEXT_BGE_SMALL_EN_V15_INT8, LEMBED__MODEL_TYPE_TEXT, { "onnx/model_quantized.onnx_data", NULL } },
    { LEMBED_SPARSE_BGE_M3,         LEMBED__MODEL_TYPE_SPARSE,   { "onnx/model.onnx_data", "onnx/Constant_7_attr__value", NULL } },
    /* The query weights: without them the model would be run on queries,
     * which it was not trained for (-5 points of nDCG@10 on French, #220). */
    { LEMBED_SPARSE_OPENSEARCH_MULTILINGUAL_V1_INT8, LEMBED__MODEL_TYPE_SPARSE, { "idf.json", NULL } },
    { LEMBED_RERANKER_BGE_V2_M3,    LEMBED__MODEL_TYPE_RERANKER, { "model.onnx.data", NULL } },
    /* The multivector loader reads its projection size, marker ids and lengths
     * from onnx_config.json; the generic downloader does not fetch it. */
    { LEMBED_MULTIVECTOR_ANSWERAI_COLBERT_SMALL_V1, LEMBED__MODEL_TYPE_MULTIVECTOR, { "onnx_config.json", NULL } },
};

static const int lembed__additional_files_count =
    (int)(sizeof(lembed__additional_files) / sizeof(lembed__additional_files[0]));

/* =========================================================================
 * Download sizes (MB) for the mobile limit
 *
 * model_file plus its external weights, rounded, measured on HuggingFace
 * (API tree/main, 2026-11-11). Keyed on (model_code, model_file) rather than
 * on the enums, so the four registries share one table and lembed_model_info_t
 * keeps its layout. test_model_registry fails for any registry entry missing
 * here: a new model needs its size.
 * ========================================================================= */

typedef struct {
    const char* model_code;
    const char* model_file;
    int         size_mb;
} lembed__model_size_t;

static const lembed__model_size_t lembed__model_sizes[] = {
    /* text */
    { "Qdrant/all-MiniLM-L6-v2-onnx", "model.onnx", 90 },
    { "Xenova/all-MiniLM-L6-v2", "onnx/model_quantized.onnx", 23 },
    { "Xenova/all-MiniLM-L12-v2", "onnx/model.onnx", 133 },
    { "Xenova/all-MiniLM-L12-v2", "onnx/model_quantized.onnx", 34 },
    { "Xenova/all-mpnet-base-v2", "onnx/model.onnx", 436 },
    { "Xenova/bge-base-en-v1.5", "onnx/model.onnx", 436 },
    { "Qdrant/bge-base-en-v1.5-onnx-Q", "model_optimized.onnx", 218 },
    { "Xenova/bge-large-en-v1.5", "onnx/model.onnx", 1337 },
    { "Qdrant/bge-large-en-v1.5-onnx-Q", "model_optimized.onnx", 668 },
    { "Xenova/bge-small-en-v1.5", "onnx/model.onnx", 133 },
    { "Qdrant/bge-small-en-v1.5-onnx-Q", "model_optimized.onnx", 66 },
    { "nomic-ai/nomic-embed-text-v1", "onnx/model.onnx", 548 },
    { "nomic-ai/nomic-embed-text-v1.5", "onnx/model.onnx", 547 },
    { "nomic-ai/nomic-embed-text-v1.5", "onnx/model_quantized.onnx", 137 },
    { "Xenova/paraphrase-multilingual-MiniLM-L12-v2", "onnx/model.onnx", 470 },
    { "Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q", "model_optimized.onnx", 235 },
    { "Xenova/paraphrase-multilingual-mpnet-base-v2", "onnx/model.onnx", 1110 },
    { "Xenova/bge-small-zh-v1.5", "onnx/model.onnx", 95 },
    { "Xenova/bge-large-zh-v1.5", "onnx/model.onnx", 1298 },
    { "BAAI/bge-m3", "onnx/model.onnx", 2268 },
    { "lightonai/modernbert-embed-large", "onnx/model.onnx", 1580 },
    { "intfloat/multilingual-e5-small", "onnx/model.onnx", 470 },
    { "intfloat/multilingual-e5-base", "onnx/model.onnx", 1110 },
    { "Qdrant/multilingual-e5-large-onnx", "model.onnx", 2236 },
    { "mixedbread-ai/mxbai-embed-large-v1", "onnx/model.onnx", 1337 },
    { "mixedbread-ai/mxbai-embed-large-v1", "onnx/model_quantized.onnx", 337 },
    { "Alibaba-NLP/gte-base-en-v1.5", "onnx/model.onnx", 556 },
    { "Alibaba-NLP/gte-base-en-v1.5", "onnx/model_quantized.onnx", 147 },
    { "Alibaba-NLP/gte-large-en-v1.5", "onnx/model.onnx", 1746 },
    { "Alibaba-NLP/gte-large-en-v1.5", "onnx/model_quantized.onnx", 446 },
    { "Qdrant/clip-ViT-B-32-text", "model.onnx", 254 },
    { "jinaai/jina-embeddings-v2-base-code", "onnx/model.onnx", 642 },
    { "jinaai/jina-embeddings-v2-base-en", "model.onnx", 547 },
    { "onnx-community/embeddinggemma-300m-ONNX", "onnx/model.onnx", 1235 },
    { "snowflake/snowflake-arctic-embed-xs", "onnx/model.onnx", 90 },
    { "snowflake/snowflake-arctic-embed-xs", "onnx/model_quantized.onnx", 23 },
    { "snowflake/snowflake-arctic-embed-s", "onnx/model.onnx", 133 },
    { "snowflake/snowflake-arctic-embed-s", "onnx/model_quantized.onnx", 34 },
    { "Snowflake/snowflake-arctic-embed-m", "onnx/model.onnx", 436 },
    { "Snowflake/snowflake-arctic-embed-m", "onnx/model_quantized.onnx", 110 },
    { "snowflake/snowflake-arctic-embed-m-long", "onnx/model.onnx", 548 },
    { "snowflake/snowflake-arctic-embed-m-long", "onnx/model_quantized.onnx", 138 },
    { "snowflake/snowflake-arctic-embed-l", "onnx/model.onnx", 1337 },
    { "snowflake/snowflake-arctic-embed-l", "onnx/model_quantized.onnx", 337 },
    { "onnx-community/bge-small-en-v1.5-ONNX", "onnx/model_quantized.onnx", 34 },
    /* sparse */
    { "Qdrant/Splade_PP_en_v1", "model.onnx", 532 },
    { "dorel14/Splade_PP_en_v1-int8", "model.onnx", 206 },
    { "dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8", "model.onnx", 503 },
    /* image */
    { "Qdrant/clip-ViT-B-32-vision", "model.onnx", 352 },
    { "Qdrant/resnet50-onnx", "model.onnx", 94 },
    { "Qdrant/Unicom-ViT-B-16", "model.onnx", 808 },
    { "Qdrant/Unicom-ViT-B-32", "model.onnx", 467 },
    { "nomic-ai/nomic-embed-vision-v1.5", "onnx/model.onnx", 374 },
    { "Xenova/clip-vit-base-patch32", "onnx/vision_model_int8.onnx", 89 },
    /* reranker */
    { "BAAI/bge-reranker-base", "onnx/model.onnx", 1112 },
    { "rozgo/bge-reranker-v2-m3", "model.onnx", 2271 },
    { "jinaai/jina-reranker-v1-turbo-en", "onnx/model.onnx", 151 },
    { "jinaai/jina-reranker-v2-base-multilingual", "onnx/model.onnx", 1114 },
    { "jinaai/jina-reranker-v1-turbo-en", "onnx/model_quantized.onnx", 38 },
    { "onnx-community/gte-multilingual-reranker-base", "onnx/model_quantized.onnx", 325 },
    { "Horizon-Labs/multilingual-reranker-small", "onnx/model_quantized.onnx", 268 },
    { "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "onnx/model_quint8_avx2.onnx", 119 },
    /* multivector */
    { "answerdotai/answerai-colbert-small-v1", "vespa_colbert.onnx", 127 },
};

static const int lembed__model_sizes_count =
    (int)(sizeof(lembed__model_sizes) / sizeof(lembed__model_sizes[0]));

/* =========================================================================
 * Query Functions
 * ========================================================================= */

lembed_status_t lembed_get_text_model_info(lembed_text_model_t model, lembed_model_info_t* out) {
    if (!out) return LEMBED_ERROR_INVALID_ARGUMENT;
    lembed_status_t s = lembed::detail::check_text_model(model);
    if (s != LEMBED_OK) return s;
    *out = lembed__text_models[(int)model];
    return LEMBED_OK;
}

lembed_status_t lembed_get_sparse_model_info(lembed_sparse_model_t model, lembed_model_info_t* out) {
    if (!out) return LEMBED_ERROR_INVALID_ARGUMENT;
    lembed_status_t s = lembed::detail::check_sparse_model(model);
    if (s != LEMBED_OK) return s;
    *out = lembed__sparse_models[(int)model];
    return LEMBED_OK;
}

lembed_status_t lembed_get_image_model_info(lembed_image_model_t model, lembed_model_info_t* out) {
    if (!out) return LEMBED_ERROR_INVALID_ARGUMENT;
    lembed_status_t s = lembed::detail::check_image_model(model);
    if (s != LEMBED_OK) return s;
    *out = lembed__image_models[(int)model];
    return LEMBED_OK;
}

lembed_status_t lembed_get_reranker_model_info(lembed_reranker_model_t model, lembed_model_info_t* out) {
    if (!out) return LEMBED_ERROR_INVALID_ARGUMENT;
    lembed_status_t s = lembed::detail::check_reranker_model(model);
    if (s != LEMBED_OK) return s;
    *out = lembed__reranker_models[(int)model];
    return LEMBED_OK;
}

lembed_status_t lembed_get_multivector_model_info(lembed_multivector_model_t model, lembed_model_info_t* out) {
    if (!out) return LEMBED_ERROR_INVALID_ARGUMENT;
    lembed_status_t s = lembed::detail::check_multivector_model(model);
    if (s != LEMBED_OK) return s;
    *out = lembed__multivector_models[(int)model];
    return LEMBED_OK;
}

lembed_status_t lembed_list_multivector_models(const lembed_model_info_t** out, int* count) {
    if (!out || !count) return LEMBED_ERROR_INVALID_ARGUMENT;
    *out = lembed__multivector_models;
    *count = LEMBED_MULTIVECTOR_MODEL_COUNT;
    return LEMBED_OK;
}

lembed_status_t lembed_list_text_models(const lembed_model_info_t** out, int* count) {
    if (!out || !count) return LEMBED_ERROR_INVALID_ARGUMENT;
    *out = lembed__text_models;
    *count = LEMBED_TEXT_MODEL_COUNT;
    return LEMBED_OK;
}

lembed_status_t lembed_list_sparse_models(const lembed_model_info_t** out, int* count) {
    if (!out || !count) return LEMBED_ERROR_INVALID_ARGUMENT;
    *out = lembed__sparse_models;
    *count = LEMBED_SPARSE_MODEL_COUNT;
    return LEMBED_OK;
}

lembed_status_t lembed_list_image_models(const lembed_model_info_t** out, int* count) {
    if (!out || !count) return LEMBED_ERROR_INVALID_ARGUMENT;
    *out = lembed__image_models;
    *count = LEMBED_IMAGE_MODEL_COUNT;
    return LEMBED_OK;
}

lembed_status_t lembed_list_reranker_models(const lembed_model_info_t** out, int* count) {
    if (!out || !count) return LEMBED_ERROR_INVALID_ARGUMENT;
    *out = lembed__reranker_models;
    *count = LEMBED_RERANKER_MODEL_COUNT;
    return LEMBED_OK;
}

int lembed_find_text_model_by_code(const char* model_code) {
    if (!model_code) return -1;
    for (int i = 0; i < LEMBED_TEXT_MODEL_COUNT; i++) {
        if (strcmp(lembed__text_models[i].model_code, model_code) == 0) return i;
    }
    return -1;
}

/* Name of a quantization mode, for diagnostics. */
const char* lembed__quantization_name(int quantization) {
    switch (quantization) {
        case LEMBED_QUANTIZATION_STATIC: return "static";
        case LEMBED_QUANTIZATION_DYNAMIC: return "dynamic";
        case LEMBED_QUANTIZATION_AUTO: return "auto";
        case LEMBED_QUANTIZATION_FP16: return "fp16";
        default: return "none";
    }
}

/* Resolve a quantization request to the registry entry that provides it.
 *
 * A quantized model is a different file, not a different session
 * configuration: the registry lists every quantized sibling as its own entry
 * with its own model_code. Selecting weights therefore means selecting a
 * registry entry, which is what this does.
 *
 * Returns the entry index, or -1. On -1 the thread-local error names the
 * requested mode and the modes this model actually has, because "unknown
 * quantization" would send the caller looking in the wrong place.
 */
int lembed_find_text_model_variant(const char* model_name, int quantization) {
    if (!model_name) return -1;
    for (int i = 0; i < LEMBED_TEXT_MODEL_COUNT; i++) {
        if (strcmp(lembed__text_models[i].model_name, model_name) == 0 &&
            (int)lembed__text_models[i].quantization == quantization) {
            return i;
        }
    }

    char available[128] = {0};
    for (int i = 0; i < LEMBED_TEXT_MODEL_COUNT; i++) {
        if (strcmp(lembed__text_models[i].model_name, model_name) != 0) continue;
        const char* name = lembed__quantization_name((int)lembed__text_models[i].quantization);
        size_t used = strlen(available);
        if (used + strlen(name) + 3 >= sizeof(available)) break;
        if (used) {
            available[used++] = ',';
            available[used++] = ' ';
        }
        memcpy(available + used, name, strlen(name));
        available[used + strlen(name)] = '\0';
    }

    char message[320];
    snprintf(message, sizeof(message),
             "Model '%s' has no '%s' variant (available: %s)",
             model_name, lembed__quantization_name(quantization),
             available[0] ? available : "none");
    lembed::detail::set_error(message);
    return -1;
}

/* Shared by the text and reranker resolvers: exact match on model_code, then
 * exact match on model_name. */
static int lembed__resolve_by_code_or_name(const lembed_model_info_t* models,
                                           int count,
                                           const char* model,
                                           const char* kind) {
    if (!model) return -1;
    for (int i = 0; i < count; i++) {
        if (strcmp(models[i].model_code, model) == 0) return i;
    }
    for (int i = 0; i < count; i++) {
        if (strcmp(models[i].model_name, model) == 0) return i;
    }

    char message[320];
    snprintf(message, sizeof(message),
             "Unknown %s model '%s' (expected a HuggingFace repo such as "
             "'Qdrant/all-MiniLM-L6-v2-onnx', or a registry name); "
             "call lembed_list_%s_models() to enumerate",
             kind, model, kind);
    lembed::detail::set_error(message);
    return -1;
}

int lembed_resolve_text_model(const char* model) {
    return lembed__resolve_by_code_or_name(lembed__text_models,
                                           LEMBED_TEXT_MODEL_COUNT,
                                           model, "text");
}

int lembed_resolve_reranker_model(const char* model) {
    return lembed__resolve_by_code_or_name(lembed__reranker_models,
                                           LEMBED_RERANKER_MODEL_COUNT,
                                           model, "reranker");
}

int lembed_resolve_sparse_model(const char* model) {
    return lembed__resolve_by_code_or_name(lembed__sparse_models,
                                           LEMBED_SPARSE_MODEL_COUNT,
                                           model, "sparse");
}

int lembed_resolve_multivector_model(const char* model) {
    return lembed__resolve_by_code_or_name(lembed__multivector_models,
                                           LEMBED_MULTIVECTOR_MODEL_COUNT,
                                           model, "multivector");
}

int lembed_find_multivector_model_by_code(const char* model_code) {
    if (!model_code) return -1;
    for (int i = 0; i < LEMBED_MULTIVECTOR_MODEL_COUNT; i++) {
        if (strcmp(lembed__multivector_models[i].model_code, model_code) == 0) return i;
    }
    return -1;
}

int lembed_find_sparse_model_by_code(const char* model_code) {
    if (!model_code) return -1;
    for (int i = 0; i < LEMBED_SPARSE_MODEL_COUNT; i++) {
        if (strcmp(lembed__sparse_models[i].model_code, model_code) == 0) return i;
    }
    return -1;
}

int lembed_find_reranker_model_by_code(const char* model_code) {
    if (!model_code) return -1;
    for (int i = 0; i < LEMBED_RERANKER_MODEL_COUNT; i++) {
        if (strcmp(lembed__reranker_models[i].model_code, model_code) == 0) return i;
    }
    return -1;
}

int lembed_find_image_model_by_code(const char* model_code) {
    if (!model_code) return -1;
    for (int i = 0; i < LEMBED_IMAGE_MODEL_COUNT; i++) {
        if (strcmp(lembed__image_models[i].model_code, model_code) == 0) return i;
    }
    return -1;
}

int lembed_model_download_size_mb(const char* model_code, const char* model_file) {
    if (!model_code || !model_file) return -1;
    for (int i = 0; i < lembed__model_sizes_count; i++) {
        if (strcmp(lembed__model_sizes[i].model_code, model_code) == 0 &&
            strcmp(lembed__model_sizes[i].model_file, model_file) == 0) {
            return lembed__model_sizes[i].size_mb;
        }
    }
    return -1;
}

static int lembed__env_is_one(const char* name) {
#ifdef _WIN32
    /* The process environment, not this module's CRT copy: libembedding.dll
     * may use another CRT than its host (ucrtbased in Debug), and getenv()
     * would then miss a variable the host set after loading the DLL. */
    char v[4];
    const unsigned long n = GetEnvironmentVariableA(name, v, (unsigned long)sizeof(v));
    return n == 1 && v[0] == '1';
#else
    const char* v = getenv(name);
    return v && strcmp(v, "1") == 0;
#endif
}

int lembed_mobile_model_limit_mb(void) {
    if (lembed__env_is_one("LIBEMBEDDING_ALLOW_LARGE_MODELS")) return 0;
#if defined(__ANDROID__) || (defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
    return LEMBED_MOBILE_MODEL_LIMIT_MB;
#else
    return lembed__env_is_one("LIBEMBEDDING_FORCE_MOBILE_MODEL_LIMIT")
        ? LEMBED_MOBILE_MODEL_LIMIT_MB : 0;
#endif
}

/* Licence audit of 2026-11-14 (roadmap T4): the only registry entries whose
 * licence is not MIT-compatible. One table for the loader
 * (detail/download_manager.hpp) and for the listings (Python list_*_models). */
static const struct {
    const char* model_code;
    const char* licence;
    const char* detail;
} lembed__restricted_licenses[] = {
    { "jinaai/jina-reranker-v2-base-multilingual", "CC-BY-NC-4.0",
      "research and evaluation only, no commercial use" },
    { "onnx-community/embeddinggemma-300m-ONNX", "Gemma Terms of Use",
      "not an OSI licence, with Google's use restrictions" },
};

int lembed_model_license_restriction(const char* model_code,
                                     const char** licence, const char** detail) {
    if (!model_code) return 0;
    const int n = (int)(sizeof(lembed__restricted_licenses) /
                        sizeof(lembed__restricted_licenses[0]));
    for (int i = 0; i < n; i++) {
        if (strcmp(lembed__restricted_licenses[i].model_code, model_code) == 0) {
            if (licence) *licence = lembed__restricted_licenses[i].licence;
            if (detail) *detail = lembed__restricted_licenses[i].detail;
            return 1;
        }
    }
    return 0;
}

int lembed_restricted_licenses_allowed(void) {
#ifdef _WIN32
    /* The process environment, for the CRT reason given in lembed__env_is_one. */
    char v[8];
    const unsigned long n = GetEnvironmentVariableA(
        "LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES", v, (unsigned long)sizeof(v));
    if (n == 0) return 0;
    return !(n == 1 && v[0] == '0');
#else
    const char* v = getenv("LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES");
    return (v && v[0] && strcmp(v, "0") != 0) ? 1 : 0;
#endif
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LIBEMBEDDING_MODEL_REGISTRY_IMPL */
#endif /* LIBEMBEDDING_IMPLEMENTATION */

#endif /* LIBEMBEDDING_MODEL_REGISTRY_H */




