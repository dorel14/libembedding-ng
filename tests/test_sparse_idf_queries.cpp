/*
 * test_sparse_idf_queries.cpp - inference-free sparse queries (#220).
 *
 * OpenSearch's asymmetric sparse models ship an idf.json: documents go through
 * the model, a query is its own distinct tokens weighted by IDF, with no model
 * run, and special tokens are dropped from document vectors. Uses the registry
 * entries from the local cache (offline) and skips what is not cached. Never
 * downloads.
 *
 * Auteur: David Orel
 * Version: 2.4.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef _WIN32
#define LIBEMBEDDING_IMPLEMENTATION
#endif
#include <libembedding/libembedding.h>
#include "cJSON.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

static int passes = 0, failures = 0;

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d): %s\n", msg, __LINE__, lembed_last_error()); \
        failures++; \
    } else { \
        passes++; \
    } \
} while (0)

static lembed_sparse_embedding_ctx_t* open_cached(lembed_sparse_model_t model, std::string* dir) {
    lembed_sparse_options_t opts = lembed_sparse_options_default();
    opts.model = model;
    opts.offline = 1;
    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    if (lembed_sparse_text_embedding_create(&opts, &ctx) != LEMBED_OK) return nullptr;
    if (dir) {
        char* d = nullptr;
        if (lembed_ensure_sparse_model(model, nullptr, 0, 1, &d) == LEMBED_OK) {
            *dir = d;
            lembed_free_string(d);
        }
    }
    return ctx;
}

static std::string read_all(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

static void opensearch() {
    std::string dir;
    lembed_sparse_embedding_ctx_t* ctx =
        open_cached(LEMBED_SPARSE_OPENSEARCH_MULTILINGUAL_V1_INT8, &dir);
    if (!ctx) {
        printf("SKIP opensearch: %s\n", lembed_last_error());
        return;
    }
    ASSERT(lembed_sparse_text_embedding_has_query_idf(ctx) == 1, "has IDF query weights");
    {
        std::ifstream idf_file(dir + "/idf.json");
        ASSERT(idf_file.good(), "the registry download fetched idf.json");
    }

    /* idf.json and the tokenizer's special tokens, read independently. */
    cJSON* idf = cJSON_Parse(read_all(dir + "/idf.json").c_str());
    cJSON* tok = cJSON_Parse(read_all(dir + "/tokenizer.json").c_str());
    ASSERT(idf && tok, "read idf.json and tokenizer.json");
    std::set<int> special;
    cJSON* at = nullptr;
    cJSON_ArrayForEach(at, cJSON_GetObjectItem(tok, "added_tokens")) {
        if (cJSON_IsTrue(cJSON_GetObjectItem(at, "special")))
            special.insert(cJSON_GetObjectItem(at, "id")->valueint);
    }
    cJSON* vocab = cJSON_GetObjectItem(cJSON_GetObjectItem(tok, "model"), "vocab");
    const int france = cJSON_GetObjectItem(vocab, "France")->valueint;
    const double france_idf = cJSON_GetObjectItem(idf, "France")->valuedouble;

    lembed_stats_t before, after;
    lembed_sparse_text_embedding_stats(ctx, &before);
    const char* queries[] = {"Quelle est la capitale de la France ?", "France France France", ""};
    lembed_sparse_embeddings_t q;
    ASSERT(lembed_sparse_text_embedding_embed_query(ctx, queries, 3, nullptr, &q) == LEMBED_OK &&
               q.count == 3, "embed 3 queries");
    lembed_sparse_text_embedding_stats(ctx, &after);
    ASSERT(after.batches_run == before.batches_run, "queries run no model");

    bool found = false, no_special = true, positive = true;
    for (int k = 0; k < q.items[0].length; k++) {
        if (q.items[0].indices[k] == france) {
            found = std::fabs(q.items[0].values[k] - (float)france_idf) < 1e-6f;
        }
        no_special = no_special && !special.count(q.items[0].indices[k]);
        positive = positive && q.items[0].values[k] > 0.0f;
    }
    ASSERT(found, "'France' weighs its IDF");
    ASSERT(no_special && positive, "no special token, only positive weights");
    ASSERT(q.items[1].length == 1 && q.items[1].indices[0] == france,
           "a repeated token counts once");
    ASSERT(q.items[2].length == 0, "an empty query has no term");
    lembed_sparse_embeddings_free(&q);

    const char* docs[] = {"Paris est la capitale et la ville la plus peuplée de France."};
    lembed_sparse_embeddings_t d;
    ASSERT(lembed_sparse_text_embedding_embed(ctx, docs, 1, 0, nullptr, &d) == LEMBED_OK &&
               d.count == 1 && d.items[0].length > 0, "embed a document");
    bool doc_clean = true, has_france = false;
    for (int k = 0; d.count == 1 && k < d.items[0].length; k++) {
        doc_clean = doc_clean && !special.count(d.items[0].indices[k]);
        has_france = has_france || d.items[0].indices[k] == france;
    }
    ASSERT(doc_clean, "document vector has no special token");
    ASSERT(has_france, "document vector weighs 'France'");
    lembed_sparse_embeddings_free(&d);

    cJSON_Delete(idf);
    cJSON_Delete(tok);
    lembed_sparse_text_embedding_free(ctx);
}

static void symmetric_model() {
    lembed_sparse_embedding_ctx_t* ctx = open_cached(LEMBED_SPARSE_SPLADE_PP_V1_INT8, nullptr);
    if (!ctx) {
        printf("SKIP SPLADE INT8: %s\n", lembed_last_error());
        return;
    }
    ASSERT(lembed_sparse_text_embedding_has_query_idf(ctx) == 0, "SPLADE has no IDF weights");
    const char* queries[] = {"What is the capital of France?"};
    lembed_sparse_embeddings_t q;
    ASSERT(lembed_sparse_text_embedding_embed_query(ctx, queries, 1, nullptr, &q) ==
               LEMBED_ERROR_UNSUPPORTED && q.items == nullptr && q.count == 0,
           "embed_query is refused without idf.json");
    lembed_sparse_text_embedding_free(ctx);
}

int main() {
    ASSERT(lembed_sparse_text_embedding_has_query_idf(nullptr) == 0, "NULL context");
    lembed_sparse_embeddings_t r;
    ASSERT(lembed_sparse_text_embedding_embed_query(nullptr, nullptr, 0, nullptr, &r) ==
               LEMBED_ERROR_INVALID_ARGUMENT, "NULL arguments");
    opensearch();
    symmetric_model();
    printf("\n%d passed, %d failed\n", passes, failures);
    return failures > 0 ? 1 : 0;
}
