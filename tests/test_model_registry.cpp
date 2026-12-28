/*
 * test_model_registry.c - Unit tests for the model registry
 * No model downloads required.
 */

#ifndef _WIN32
#define LIBEMBEDDING_IMPLEMENTATION
#endif
#include <libembedding/libembedding.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        failures++; \
    } else { \
        passes++; \
    } \
} while(0)

int main(void) {
    int passes = 0, failures = 0;

    /* Test: list text models */
    {
        const lembed_model_info_t* models;
        int count;
        lembed_status_t s = lembed_list_text_models(&models, &count);
        ASSERT(s == LEMBED_OK, "lembed_list_text_models returns OK");
        ASSERT(count == LEMBED_TEXT_MODEL_COUNT, "text model count matches enum");
        ASSERT(count > 0, "at least one text model");
    }

    /* Test: get specific text model info */
    {
        lembed_model_info_t info;
        lembed_status_t s = lembed_get_text_model_info(LEMBED_TEXT_BGE_SMALL_EN_V15, &info);
        ASSERT(s == LEMBED_OK, "get BGE small EN v1.5 OK");
        ASSERT(info.dim == 384, "BGE small dim is 384");
        ASSERT(strcmp(info.model_code, "Xenova/bge-small-en-v1.5") == 0, "BGE small model_code");
        ASSERT(info.pooling == LEMBED_POOLING_CLS, "BGE small uses CLS pooling");
    }

    /* Test: all text models have valid fields */
    {
        for (int i = 0; i < LEMBED_TEXT_MODEL_COUNT; i++) {
            lembed_model_info_t info;
            lembed_status_t s = lembed_get_text_model_info((lembed_text_model_t)i, &info);
            ASSERT(s == LEMBED_OK, "text model info OK");
            ASSERT(info.model_name != NULL && info.model_name[0] != '\0', "model_name non-empty");
            ASSERT(info.model_code != NULL && info.model_code[0] != '\0', "model_code non-empty");
            ASSERT(info.model_file != NULL && info.model_file[0] != '\0', "model_file non-empty");
            ASSERT(info.dim > 0, "dim > 0");
            ASSERT(info.max_tokens > 0, "max_tokens > 0");
        }
    }

    /* Test: invalid model enum */
    {
        lembed_model_info_t info;
        lembed_status_t s = lembed_get_text_model_info((lembed_text_model_t)999, &info);
        ASSERT(s == LEMBED_ERROR_INVALID_ARGUMENT, "invalid model returns error");
    }

    /* Test: sparse models */
    {
        const lembed_model_info_t* models;
        int count;
        lembed_status_t s = lembed_list_sparse_models(&models, &count);
        ASSERT(s == LEMBED_OK, "list sparse models OK");
        ASSERT(count == LEMBED_SPARSE_MODEL_COUNT, "sparse count matches");
        ASSERT(count == 4, "4 sparse models");
    }

    /* Test: image models */
    {
        const lembed_model_info_t* models;
        int count;
        lembed_status_t s = lembed_list_image_models(&models, &count);
        ASSERT(s == LEMBED_OK, "list image models OK");
        ASSERT(count == LEMBED_IMAGE_MODEL_COUNT, "image count matches");

        lembed_model_info_t info;
        s = lembed_get_image_model_info(LEMBED_IMAGE_CLIP_VIT_B32, &info);
        ASSERT(s == LEMBED_OK, "CLIP ViT-B-32 info OK");
        ASSERT(info.dim == 512, "CLIP dim is 512");
    }

    /* Test: reranker models */
    {
        const lembed_model_info_t* models;
        int count;
        lembed_status_t s = lembed_list_reranker_models(&models, &count);
        ASSERT(s == LEMBED_OK, "list reranker models OK");
        ASSERT(count == LEMBED_RERANKER_MODEL_COUNT, "reranker count matches");
    }

    /* Test: multivector (ColBERT) models. No network: the cache lookups are
     * offline and point at a directory that does not exist. */
    {
        const lembed_model_info_t* models = nullptr;
        int count = 0;
        lembed_status_t s = lembed_list_multivector_models(&models, &count);
        ASSERT(s == LEMBED_OK, "list multivector models OK");
        ASSERT(count == LEMBED_MULTIVECTOR_MODEL_COUNT, "multivector count matches enum");
        ASSERT(count == 1, "1 multivector model");
        ASSERT(lembed_list_multivector_models(nullptr, &count) == LEMBED_ERROR_INVALID_ARGUMENT,
               "list multivector rejects NULL out");

        lembed_model_info_t info;
        s = lembed_get_multivector_model_info(LEMBED_MULTIVECTOR_ANSWERAI_COLBERT_SMALL_V1, &info);
        ASSERT(s == LEMBED_OK, "answerai-colbert-small-v1 info OK");
        ASSERT(strcmp(info.model_code, "answerdotai/answerai-colbert-small-v1") == 0, "colbert model_code");
        ASSERT(strcmp(info.model_name, "answerdotai/answerai-colbert-small-v1") == 0, "colbert model_name");
        ASSERT(strcmp(info.model_file, "vespa_colbert.onnx") == 0, "colbert model_file");
        ASSERT(info.dim == 96, "colbert dim is 96");
        ASSERT(info.max_tokens == 300, "colbert document length is 300");
        ASSERT(info.quantization == LEMBED_QUANTIZATION_NONE, "colbert is fp32");
        ASSERT(LEMBED_MULTIVECTOR_MODEL_DEFAULT == LEMBED_MULTIVECTOR_ANSWERAI_COLBERT_SMALL_V1,
               "colbert is the default multivector model");

        ASSERT(lembed_get_multivector_model_info((lembed_multivector_model_t)999, &info)
                   == LEMBED_ERROR_INVALID_ARGUMENT, "invalid multivector enum rejected");
        ASSERT(lembed_get_multivector_model_info((lembed_multivector_model_t)-1, &info)
                   == LEMBED_ERROR_INVALID_ARGUMENT, "negative multivector enum rejected");
        ASSERT(lembed_get_multivector_model_info(LEMBED_MULTIVECTOR_ANSWERAI_COLBERT_SMALL_V1, nullptr)
                   == LEMBED_ERROR_INVALID_ARGUMENT, "NULL multivector out rejected");

        ASSERT(lembed_find_multivector_model_by_code("answerdotai/answerai-colbert-small-v1") == 0,
               "find multivector by code");
        ASSERT(lembed_find_multivector_model_by_code("no/such-model") == -1, "unknown multivector code");
        ASSERT(lembed_find_multivector_model_by_code(nullptr) == -1, "NULL multivector code");
        ASSERT(lembed_resolve_multivector_model("answerdotai/answerai-colbert-small-v1") == 0,
               "resolve multivector by name");
        ASSERT(lembed_resolve_multivector_model("no/such-model") == -1, "resolve unknown multivector");
        const char* err = lembed_last_error();
        ASSERT(err && strstr(err, "multivector"), "resolve error names the kind");

        /* Registry name, cache only, empty cache: a download error, not a
         * missing-directory error. */
        char* dir = nullptr;
        s = lembed_ensure_multivector_model(LEMBED_MULTIVECTOR_ANSWERAI_COLBERT_SMALL_V1,
                                            "lembed_no_such_cache_dir", 0, 1, &dir);
        ASSERT(s == LEMBED_ERROR_DOWNLOAD && dir == nullptr, "ensure multivector offline, empty cache");
        ASSERT(lembed_ensure_multivector_model(LEMBED_MULTIVECTOR_ANSWERAI_COLBERT_SMALL_V1,
                                               nullptr, 0, 1, nullptr) == LEMBED_ERROR_INVALID_ARGUMENT,
               "ensure multivector needs an output");

        lembed_multivector_options_t opts = lembed_multivector_options_default();
        lembed_multivector_t* mv = nullptr;
        opts.model_dir = "answerdotai/answerai-colbert-small-v1";
        opts.cache_dir = "lembed_no_such_cache_dir";
        opts.offline = 1;
        ASSERT(lembed_multivector_create(&opts, &mv) == LEMBED_ERROR_DOWNLOAD && mv == nullptr,
               "create by registry id, offline, empty cache -> DOWNLOAD");
        opts.model_dir = "no/such-model";
        ASSERT(lembed_multivector_create(&opts, &mv) == LEMBED_ERROR_IO && mv == nullptr,
               "create by unknown id -> IO (directory not found)");
    }

    /* Test: find model by code */
    {
        int idx = lembed_find_text_model_by_code("Xenova/bge-small-en-v1.5");
        ASSERT(idx == LEMBED_TEXT_BGE_SMALL_EN_V15, "find by code works");

        idx = lembed_find_text_model_by_code("nonexistent/model");
        ASSERT(idx == -1, "nonexistent model returns -1");
    }

    /* Test: default options */
    {
        lembed_text_options_t opts = lembed_text_options_default();
        ASSERT(opts.model == LEMBED_TEXT_MODEL_DEFAULT, "default text model");
        ASSERT(opts.provider == LEMBED_PROVIDER_CPU, "default provider CPU");
        ASSERT(opts.show_download_progress == 1, "default show progress");
        ASSERT(opts.batch_size == LEMBED_DEFAULT_BATCH_SIZE, "default batch_size 256");
        ASSERT(opts.offline == 0, "default offline false");
        ASSERT(opts.pooling == LEMBED_POOLING_MEAN, "default pooling MEAN");

        lembed_sparse_options_t sparse_opts = lembed_sparse_options_default();
        ASSERT(sparse_opts.batch_size == 0,
               "sparse batch size uses backend-specific default");
    }

    /* Test: model_desc_t is available */
    {
        lembed_model_desc_t desc;
        memset(&desc, 0, sizeof(desc));
        ASSERT(sizeof(desc) > 0, "model_desc_t is non-empty");
    }

    /* Test: error messages */
    {
        const char* msg = lembed_status_message(LEMBED_OK);
        ASSERT(strcmp(msg, "Success") == 0, "OK message");
        msg = lembed_status_message(LEMBED_ERROR_ONNX_RUNTIME);
        ASSERT(msg != NULL && strlen(msg) > 0, "error message non-empty");
    }

    /* Test: resolve_text_model accepts BOTH name forms.
     * The autotune entry points take a model as a string, and the registry
     * gives every model two different strings for it. Requiring the caller to
     * know which one a given function wants was a runtime trap; both must
     * resolve to the same entry. */
    {
        int by_code = lembed_resolve_text_model("Qdrant/all-MiniLM-L6-v2-onnx");
        int by_name = lembed_resolve_text_model("sentence-transformers/all-MiniLM-L6-v2");
        ASSERT(by_code == LEMBED_TEXT_ALL_MINILM_L6_V2, "resolve by model_code");
        ASSERT(by_name == LEMBED_TEXT_ALL_MINILM_L6_V2, "resolve by canonical model_name");
        ASSERT(by_code == by_name, "both forms resolve to the same entry");
    }

/* Resolution is exact-code-first, then exact-name. That has a consequence worth
     * pinning down: a repo belongs to exactly one entry, so a quantized repo
     * resolves to the quantized entry even when the caller passed the name of
     * its FP32 sibling. The canonical name carries no quantization, so it
     * resolves to the first entry declaring it -- the FP32 one. */
    {
        int by_q_repo = lembed_resolve_text_model("Xenova/all-MiniLM-L6-v2");
        int variant = lembed_find_text_model_variant(
            "sentence-transformers/all-MiniLM-L6-v2", LEMBED_QUANTIZATION_DYNAMIC);
        ASSERT(by_q_repo == LEMBED_TEXT_ALL_MINILM_L6_V2_Q,
               "a quantized repo resolves to the quantized entry");
        ASSERT(by_q_repo == variant, "and it is the entry variant lookup returns");

        int by_fp32_repo = lembed_resolve_text_model("Qdrant/all-MiniLM-L6-v2-onnx");
        ASSERT(by_fp32_repo == LEMBED_TEXT_ALL_MINILM_L6_V2, "FP32 repo resolves to FP32 entry");
        ASSERT(by_fp32_repo != by_q_repo, "the two are distinct sets of weights");
    }

    /* An unknown model must fail, and say so, rather than silently resolving to
     * entry 0 -- that bug once made every HuggingFace name load MiniLM-L6. */
    {
        ASSERT(lembed_resolve_text_model("does-not/exist-at-all") == -1,
               "unknown model returns -1");
        ASSERT(lembed_last_error() != NULL && strlen(lembed_last_error()) > 0,
               "unknown model sets a diagnostic");
    }
    ASSERT(lembed_resolve_text_model(NULL) == -1, "NULL model returns -1");

    /* Reranker: both forms resolve, and the INT8 entry keeps its own name so
     * it is deliberately *not* reachable as a "sibling" of the FP32 one. */
    {
        int f = lembed_resolve_reranker_model("jinaai/jina-reranker-v1-turbo-en");
        int q = lembed_resolve_reranker_model("jinaai/jina-reranker-v1-turbo-en-quantized");
        ASSERT(f == LEMBED_RERANKER_JINA_V1_TURBO_EN, "reranker resolve by name");
        ASSERT(q == LEMBED_RERANKER_JINA_V1_TURBO_EN_QUANTIZED, "reranker INT8 is its own entry");
        ASSERT(f != q, "reranker INT8 is a distinct entry");

        /* Its graph has DynamicQuantizeLinear and no QDQ pairs: dynamic INT8.
         * It used to declare STATIC, which applied the QDQ session settings. */
        lembed_model_info_t ri;
        memset(&ri, 0, sizeof(ri));
        ASSERT(lembed_get_reranker_model_info(LEMBED_RERANKER_JINA_V1_TURBO_EN_QUANTIZED, &ri) ==
                   LEMBED_OK,
               "reranker INT8 entry is readable");
        ASSERT(ri.quantization == LEMBED_QUANTIZATION_DYNAMIC,
               "reranker INT8 entry declares dynamic, not static");
    }

    /* #203: the multilingual reranker resolves by the model name and by the
     * repository it is downloaded from, declares the dynamic INT8 of its graph
     * (one pair per run, T46) and has a download size for the mobile limit. */
    {
        ASSERT(lembed_resolve_reranker_model("Alibaba-NLP/gte-multilingual-reranker-base") ==
                   LEMBED_RERANKER_GTE_MULTILINGUAL_BASE,
               "gte multilingual reranker resolves by its model name");
        ASSERT(lembed_resolve_reranker_model("onnx-community/gte-multilingual-reranker-base") ==
                   LEMBED_RERANKER_GTE_MULTILINGUAL_BASE,
               "gte multilingual reranker resolves by its repository");
        lembed_model_info_t gi;
        memset(&gi, 0, sizeof(gi));
        ASSERT(lembed_get_reranker_model_info(LEMBED_RERANKER_GTE_MULTILINGUAL_BASE, &gi) ==
                   LEMBED_OK,
               "gte multilingual reranker entry is readable");
        ASSERT(gi.quantization == LEMBED_QUANTIZATION_DYNAMIC,
               "gte multilingual reranker declares dynamic INT8");
        ASSERT(lembed_model_download_size_mb(gi.model_code, gi.model_file) > 0,
               "gte multilingual reranker has a download size");
    }

    /* #206: only the embedding table of the Horizon file is INT8, so it is not
     * dynamic and its pairs are batched. */
    {
        lembed_model_info_t hi;
        memset(&hi, 0, sizeof(hi));
        ASSERT(lembed_resolve_reranker_model("Horizon-Labs/multilingual-reranker-small") ==
                   LEMBED_RERANKER_HORIZON_MULTILINGUAL_SMALL,
               "horizon multilingual reranker resolves by its name");
        ASSERT(lembed_get_reranker_model_info(LEMBED_RERANKER_HORIZON_MULTILINGUAL_SMALL, &hi) ==
                   LEMBED_OK && hi.quantization == LEMBED_QUANTIZATION_STATIC &&
                   hi.max_tokens == 512,
               "horizon multilingual reranker entry");
        ASSERT(lembed_model_download_size_mb(hi.model_code, hi.model_file) > 0,
               "horizon multilingual reranker has a download size");
    }

    /* The unsigned INT8 file: the signed one overflows on x86 without VNNI. */
    {
        lembed_model_info_t mi;
        memset(&mi, 0, sizeof(mi));
        ASSERT(lembed_resolve_reranker_model("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1") ==
                   LEMBED_RERANKER_MMINILM_L12_MMARCO,
               "mMiniLM multilingual reranker resolves by its name");
        ASSERT(lembed_get_reranker_model_info(LEMBED_RERANKER_MMINILM_L12_MMARCO, &mi) ==
                   LEMBED_OK && mi.quantization == LEMBED_QUANTIZATION_DYNAMIC &&
                   mi.max_tokens == 512 &&
                   strcmp(mi.model_file, "onnx/model_quint8_avx2.onnx") == 0,
               "mMiniLM multilingual reranker entry");
        ASSERT(lembed_model_download_size_mb(mi.model_code, mi.model_file) > 0,
               "mMiniLM multilingual reranker has a download size");
    }

    /* The Qdrant/*-onnx-Q entries ship FP16 weights behind a _Q suffix and a
     * "Quantized" description. Their initializers are all FLOAT16 and their graph
     * is ORT-optimized, so declaring them STATIC made quantization="static" hand
     * back float16 weights: smaller on disk, slower than FP32 on any CPU without
     * native FP16 arithmetic, and not what the caller asked for. They now declare
     * LEMBED_QUANTIZATION_FP16, which also means quantization="static" correctly
     * finds no entry for these models instead of silently returning FP16. */
    {
        struct { int enum_value; const char* model_code; } fp16_entries[] = {
            { LEMBED_TEXT_BGE_BASE_EN_V15_Q,   "Qdrant/bge-base-en-v1.5-onnx-Q" },
            { LEMBED_TEXT_BGE_LARGE_EN_V15_Q,  "Qdrant/bge-large-en-v1.5-onnx-Q" },
            { LEMBED_TEXT_BGE_SMALL_EN_V15_Q,  "Qdrant/bge-small-en-v1.5-onnx-Q" },
            { LEMBED_TEXT_PARAPHRASE_ML_MINILM_L12_V2_Q,
              "Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q" },
        };
        for (size_t i = 0; i < sizeof(fp16_entries) / sizeof(fp16_entries[0]); i++) {
            lembed_model_info_t info;
            memset(&info, 0, sizeof(info));
            ASSERT(lembed_get_text_model_info((lembed_text_model_t)fp16_entries[i].enum_value,
                                             &info) == LEMBED_OK,
                   "FP16 entry is readable");
            ASSERT(info.quantization == LEMBED_QUANTIZATION_FP16,
                   "Qdrant -Q entry declares fp16, not static");
            ASSERT(strcmp(info.model_code, fp16_entries[i].model_code) == 0,
                   "FP16 entry model_code");
            ASSERT(strstr(info.description, "FP16") != NULL,
                   "FP16 entry description names the format");
            ASSERT(strstr(info.description, "Quantized") == NULL,
                   "FP16 entry description no longer claims it is quantized");
            ASSERT(lembed_resolve_text_model(info.model_code) == fp16_entries[i].enum_value,
                   "FP16 entry resolves by its repo");
        }

        /* And the mode that used to be accepted here must now be refused. */
        ASSERT(lembed_find_text_model_variant("BAAI/bge-small-en-v1.5",
                                              LEMBED_QUANTIZATION_STATIC) == -1,
               "bge-small has no static (INT8) variant: asking must fail, not return FP16");

        /* The genuine INT8 sibling keeps declaring dynamic. */
        lembed_model_info_t minilm_q;
        ASSERT(lembed_get_text_model_info(LEMBED_TEXT_ALL_MINILM_L6_V2_Q, &minilm_q) == LEMBED_OK,
               "MiniLM _Q readable");
        ASSERT(minilm_q.quantization == LEMBED_QUANTIZATION_DYNAMIC,
               "MiniLM _Q still declares dynamic INT8");
    }

    /* The INT8 SPLADE++ entry: found by its repository, dynamic INT8, and
     * appended after the existing sparse entries (their indices do not move). */
    {
        ASSERT(lembed_find_sparse_model_by_code("dorel14/Splade_PP_en_v1-int8") ==
                   (int)LEMBED_SPARSE_SPLADE_PP_V1_INT8,
               "INT8 SPLADE found by its repository");
        ASSERT(LEMBED_SPARSE_SPLADE_PP_V1 == 0 && LEMBED_SPARSE_BGE_M3 == 1,
               "existing sparse indices unchanged");
        lembed_model_info_t si;
        ASSERT(lembed_get_sparse_model_info(LEMBED_SPARSE_SPLADE_PP_V1_INT8, &si) == LEMBED_OK,
               "INT8 SPLADE readable");
        ASSERT(si.quantization == LEMBED_QUANTIZATION_DYNAMIC && si.max_tokens == 512,
               "INT8 SPLADE declares dynamic INT8 and 512 tokens");
    }

    /* The INT8 OpenSearch multilingual entry (#220): appended, dynamic INT8.
     * That its idf.json is downloaded is checked by test_sparse_idf_queries
     * (the additional-files table is internal, not exported by the DLL). */
    {
        const char* code = "dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8";
        ASSERT(lembed_find_sparse_model_by_code(code) ==
                   (int)LEMBED_SPARSE_OPENSEARCH_MULTILINGUAL_V1_INT8,
               "OpenSearch multilingual INT8 found by its repository");
        lembed_model_info_t oi;
        ASSERT(lembed_get_sparse_model_info(LEMBED_SPARSE_OPENSEARCH_MULTILINGUAL_V1_INT8, &oi) == LEMBED_OK,
               "OpenSearch multilingual INT8 readable");
        ASSERT(oi.quantization == LEMBED_QUANTIZATION_DYNAMIC && oi.max_tokens == 512,
               "OpenSearch multilingual INT8 declares dynamic INT8 and 512 tokens");
    }

    /* BGE-small now has a real INT8 sibling, so quantization="dynamic" resolves
     * to int8 weights instead of failing. This is the entry the benchmark's INT8
     * row measures; without it "no INT8 variant exists" was the honest answer. */
    {
        int idx = lembed_find_text_model_variant("BAAI/bge-small-en-v1.5",
                                                 LEMBED_QUANTIZATION_DYNAMIC);
        ASSERT(idx == LEMBED_TEXT_BGE_SMALL_EN_V15_INT8,
               "bge-small dynamic resolves to the INT8 entry");

        lembed_model_info_t info;
        memset(&info, 0, sizeof(info));
        ASSERT(lembed_get_text_model_info(LEMBED_TEXT_BGE_SMALL_EN_V15_INT8, &info) == LEMBED_OK,
               "BGE INT8 entry is readable");
        ASSERT(info.quantization == LEMBED_QUANTIZATION_DYNAMIC, "declares dynamic");
        ASSERT(strcmp(info.model_code, "onnx-community/bge-small-en-v1.5-ONNX") == 0,
               "INT8 repo is onnx-community");
        ASSERT(strcmp(info.model_file, "onnx/model_quantized.onnx") == 0,
               "INT8 graph file");
        ASSERT(info.dim == 384, "INT8 sibling keeps the same dimension");
        ASSERT(info.pooling == LEMBED_POOLING_CLS, "INT8 sibling keeps the same pooling");

        /* External data sits next to the graph; without the additional-files
         * entry the downloader fetches 414 KB of graph and the session cannot
         * load the 33 MB of weights. */
        lembed_model_info_t fp32;
        ASSERT(lembed_get_text_model_info(LEMBED_TEXT_BGE_SMALL_EN_V15, &fp32) == LEMBED_OK,
               "BGE FP32 sibling is readable");
        ASSERT(strcmp(info.model_code, fp32.model_code) != 0,
               "INT8 entry is a different repo from its FP32 sibling");
    }

    /* Guard the enum/table alignment.
     *
     * the registry is indexed directly by lembed_text_model_t, so the returned
     * entries and the enum must stay in the same order. Adding a registry entry
     * in the middle of the table while appending its enum value at the end
     * compiles, passes the count check, and silently shifts every later model by
     * one: an enum that used to name Snowflake Arctic now loads BGE. Pin the
     * order with a few anchors spread across the table, including the last entry. */
    {
        const lembed_model_info_t* models = NULL;
        int model_count = 0;
        ASSERT(lembed_list_text_models(&models, &model_count) == LEMBED_OK,
               "text model table is readable");
        struct { int expected; const char* code; } anchors[] = {
            { LEMBED_TEXT_ALL_MINILM_L6_V2,           "Qdrant/all-MiniLM-L6-v2-onnx" },
            { LEMBED_TEXT_ALL_MINILM_L6_V2_Q,         "Xenova/all-MiniLM-L6-v2" },
            { LEMBED_TEXT_BGE_SMALL_EN_V15,           "Xenova/bge-small-en-v1.5" },
            { LEMBED_TEXT_BGE_SMALL_EN_V15_Q,         "Qdrant/bge-small-en-v1.5-onnx-Q" },
            { LEMBED_TEXT_SNOWFLAKE_ARCTIC_EMBED_L_Q, "snowflake/snowflake-arctic-embed-l" },
            { LEMBED_TEXT_BGE_SMALL_EN_V15_INT8,      "onnx-community/bge-small-en-v1.5-ONNX" },
        };
        for (size_t i = 0; i < sizeof(anchors) / sizeof(anchors[0]); i++) {
            int idx = anchors[i].expected;
            ASSERT(idx >= 0 && idx < LEMBED_TEXT_MODEL_COUNT, "anchor index in range");
            ASSERT(idx < model_count &&
                       strcmp(models[idx].model_code, anchors[i].code) == 0,
                   "enum index selects the model it names");
        }
        /* The appended enum value must be the last table slot. */
        ASSERT(model_count == LEMBED_TEXT_MODEL_COUNT &&
                      strcmp(models[LEMBED_TEXT_MODEL_COUNT - 1].model_code,
                      "onnx-community/bge-small-en-v1.5-ONNX") == 0,
               "last table slot is the appended BGE INT8 entry");
    }

    /* Test: every registry entry has a download size. The mobile limit can
     * only refuse a model whose size it knows, so a new entry without one
     * would silently slip through on phones. */
    {
        typedef lembed_status_t (*list_fn)(const lembed_model_info_t**, int*);
        const list_fn lists[] = {
            lembed_list_text_models, lembed_list_sparse_models,
#ifndef LIBEMBEDDING_NO_IMAGE
            lembed_list_image_models,
#endif
            lembed_list_reranker_models,
            lembed_list_multivector_models,
        };
        int missing = 0;
        for (list_fn fn : lists) {
            const lembed_model_info_t* models = nullptr;
            int count = 0;
            fn(&models, &count);
            for (int i = 0; i < count; i++) {
                if (lembed_model_download_size_mb(models[i].model_code, models[i].model_file) <= 0) {
                    fprintf(stderr, "no download size for %s / %s\n",
                            models[i].model_code, models[i].model_file);
                    missing++;
                }
            }
        }
        ASSERT(missing == 0, "every registry model has a download size");
        ASSERT(lembed_model_download_size_mb("Xenova/bge-small-en-v1.5", "onnx/model.onnx") == 133,
               "bge-small fp32 is 133 MB");
        ASSERT(lembed_model_download_size_mb("no/such-model", "model.onnx") == -1,
               "unknown model has size -1");
        ASSERT(lembed_model_download_size_mb(nullptr, nullptr) == -1, "NULL gives -1");
    }

    /* Test: mobile model limit. LIBEMBEDDING_FORCE_MOBILE_MODEL_LIMIT applies
     * the Android/iOS rule here; offline=1 keeps everything off the network,
     * so a light model fails with "not in cache", never with the limit. */
    {
#ifdef _WIN32
#define LEMBED_TEST_SETENV(k, v) _putenv_s(k, v)
#else
#define LEMBED_TEST_SETENV(k, v) setenv(k, v, 1)
#endif
#if defined(__ANDROID__) || (defined(__APPLE__) && TARGET_OS_IPHONE)
        const bool mobile = true;
#else
        const bool mobile = false;
#endif
        LEMBED_TEST_SETENV("LIBEMBEDDING_ALLOW_LARGE_MODELS", "");
        LEMBED_TEST_SETENV("LIBEMBEDDING_FORCE_MOBILE_MODEL_LIMIT", "");
        ASSERT(lembed_mobile_model_limit_mb() == (mobile ? LEMBED_MOBILE_MODEL_LIMIT_MB : 0),
               "limit is 150 on mobile, 0 elsewhere");

        LEMBED_TEST_SETENV("LIBEMBEDDING_FORCE_MOBILE_MODEL_LIMIT", "1");
        ASSERT(lembed_mobile_model_limit_mb() == LEMBED_MOBILE_MODEL_LIMIT_MB,
               "FORCE_MOBILE_MODEL_LIMIT applies the limit");

        char* dir = nullptr;
        lembed_status_t s = lembed_ensure_text_model(LEMBED_TEXT_BGE_LARGE_EN_V15, nullptr, 0, 1, &dir);
        ASSERT(s == LEMBED_ERROR_UNSUPPORTED, "heavy model refused with UNSUPPORTED");
        const char* err = lembed_last_error();
        ASSERT(err && strstr(err, "limit for models on mobile devices") &&
                   strstr(err, "Xenova/bge-small-en-v1.5"),
               "refusal names the limit and a light alternative");
        if (dir) { lembed_free_string(dir); dir = nullptr; }

        s = lembed_ensure_text_model(LEMBED_TEXT_ALL_MINILM_L6_V2, nullptr, 0, 1, &dir);
        ASSERT(s != LEMBED_ERROR_UNSUPPORTED, "light model is not refused");
        if (dir) { lembed_free_string(dir); dir = nullptr; }

        s = lembed_ensure_reranker_model(LEMBED_RERANKER_BGE_BASE, nullptr, 0, 1, &dir);
        ASSERT(s == LEMBED_ERROR_UNSUPPORTED, "heavy reranker refused");
        if (dir) { lembed_free_string(dir); dir = nullptr; }

        LEMBED_TEST_SETENV("LIBEMBEDDING_ALLOW_LARGE_MODELS", "1");
        ASSERT(lembed_mobile_model_limit_mb() == 0, "ALLOW_LARGE_MODELS lifts the limit");
        s = lembed_ensure_text_model(LEMBED_TEXT_BGE_LARGE_EN_V15, nullptr, 0, 1, &dir);
        ASSERT(s != LEMBED_ERROR_UNSUPPORTED, "heavy model allowed with ALLOW_LARGE_MODELS");
        if (dir) { lembed_free_string(dir); dir = nullptr; }

        LEMBED_TEST_SETENV("LIBEMBEDDING_ALLOW_LARGE_MODELS", "");
        LEMBED_TEST_SETENV("LIBEMBEDDING_FORCE_MOBILE_MODEL_LIMIT", "");
#undef LEMBED_TEST_SETENV
    }

    printf("\n%d passed, %d failed\n", passes, failures);
    return failures > 0 ? 1 : 0;
}
