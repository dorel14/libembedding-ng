/*
 * libembedding - model_selector.hpp
 * Auto model selection based on hardware and use case
 *
 * Auteur: David Orel
 * Version: 2.1.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_MODEL_SELECTOR_HPP
#define LIBEMBEDDING_MODEL_SELECTOR_HPP

#include "libembedding/autotuner.h"
#include "libembedding/model_registry.h"
#include "libembedding/text_embedding.h"
#include "log.hpp"
#include "model_selection_record.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace lembed { namespace detail {

/* Model categories for different use cases */
struct ModelCategory {
    const char* model_code;
    const char* name;
    int dim;
    int max_tokens;
    int quantization;  /* 0=none, 1=static, 2=dynamic */
    double quality_score;  /* 1-10, higher is better quality */
};

/* Pre-categorized models for auto-selection */
static const ModelCategory g_models[] = {
    /* Fast models (speed priority) */
    {"Qdrant/all-MiniLM-L6-v2-onnx", "all-MiniLM-L6-v2", 384, 512, 0, 7.0},
    {"Xenova/all-MiniLM-L6-v2", "all-MiniLM-L6-v2-Q", 384, 512, 2, 6.5},
    {"Xenova/all-MiniLM-L12-v2", "all-MiniLM-L12-v2", 384, 512, 0, 7.5},

    /* Quality models */
    {"Xenova/bge-small-en-v1.5", "bge-small-en-v1.5", 384, 512, 0, 8.5},
    {"Xenova/bge-base-en-v1.5", "bge-base-en-v1.5", 768, 512, 0, 9.0},

    /* Multilingual models */
    {"Xenova/paraphrase-multilingual-MiniLM-L12-v2", "paraphrase-multilingual-MiniLM-L12-v2", 384, 512, 0, 7.0},
    {"intfloat/multilingual-e5-small", "multilingual-e5-small", 384, 512, 0, 8.0},
};

static const int g_n_models = sizeof(g_models) / sizeof(g_models[0]);
static_assert(sizeof(g_models) / sizeof(g_models[0]) <= LEMBED_MODEL_SELECTION_MAX_CANDIDATES,
              "the catalogue must fit in lembed_model_selection_v2_t::candidates");

/* Fingerprint of the catalogue: a stored decision made against another list of
 * models (or other quality scores) must not be reused. */
inline std::string selection_catalog_fingerprint() {
    std::string all;
    char buf[64];
    for (int i = 0; i < g_n_models; i++) {
        std::snprintf(buf, sizeof(buf), "|%d|%.3f|", g_models[i].quantization,
                      g_models[i].quality_score);
        all += g_models[i].model_code;
        all += buf;
    }
    return hash64_to_hex(fnv1a_update(1469598103934665603ULL, all.data(), all.size()))
        .substr(0, 12);
}

/* Fill the catalogue part of every candidate; measurements stay at zero. */
inline void selection_init(lembed_model_selection_v2_t& r, const char* use_case) {
    std::memset(&r, 0, sizeof(r));
    selection_copy(r.use_case, use_case);
    r.num_candidates = g_n_models;
    r.winner = -1;
    for (int i = 0; i < g_n_models; i++) {
        lembed_selection_candidate_t& c = r.candidates[i];
        selection_copy(c.model_code, g_models[i].model_code);
        selection_copy(c.model_name, g_models[i].name);
        c.dim = g_models[i].dim;
        c.quality_score = g_models[i].quality_score;
    }
}

/* Measure every candidate (one quick autotune each, itself cached per model),
 * score it and keep the best. */
inline lembed_status_t selection_measure(lembed_model_selection_v2_t& r) {
    selection_weights w = selection_weights_for(r.use_case);
    for (int i = 0; i < r.num_candidates; i++) {
        lembed_selection_candidate_t& c = r.candidates[i];
        lembed::detail::log_info("  Testing %s...\n", c.model_name);

        lembed_tuning_result_t tune = {0};
        if (lembed_autotune(c.model_code, LEMBED_AUTOTUNE_QUICK, &tune) != LEMBED_OK) {
            lembed::detail::log_info("    SKIP (autotune failed)\n");
            continue;
        }
        c.measured = 1;
        c.workers = tune.workers;
        c.threads = tune.threads;
        c.batch_size = tune.batch_size;
        c.throughput_docs_sec = tune.throughput_docs_sec;
        c.latency_ms = tune.latency_ms;
        c.memory_mb = tune.workers * 100.0; /* estimate, not measured */
        c.score = selection_score(w, c.throughput_docs_sec, c.quality_score, c.latency_ms,
                                  c.memory_mb);
        lembed::detail::log_info("    -> %.0f docs/s, score=%.1f\n", c.throughput_docs_sec,
                                 c.score);
        if (r.winner < 0 || c.score > r.candidates[r.winner].score) r.winner = i;
    }
    return r.winner < 0 ? LEMBED_ERROR_MODEL_NOT_FOUND : LEMBED_OK;
}

/* Select a model: reuse the stored decision unless `force`, otherwise measure,
 * explain and store. */
inline lembed_status_t auto_select_v2_impl(const char* use_case, int force,
                                           lembed_model_selection_v2_t& r) {
    if (!use_case) use_case = "balanced";
    if (!selection_use_case_valid(use_case)) return LEMBED_ERROR_INVALID_ARGUMENT;

    selection_init(r, use_case);
    const std::string catalog = selection_catalog_fingerprint();

    if (!force && selection_read(r, catalog)) {
        lembed::detail::log_info("Auto model selection (use_case=%s): stored decision %s\n",
                                 use_case, r.cache_path);
        return LEMBED_OK;
    }

    lembed::detail::log_info("Auto model selection (use_case=%s)...\n", use_case);
    lembed_status_t s = selection_measure(r);
    if (s != LEMBED_OK) return s;

    selection_build_reason(r);
    selection_copy(r.cache_path, selection_write(r, catalog).c_str());
    lembed::detail::log_info("  Winner: %s (score=%.1f)\n", r.candidates[r.winner].model_name,
                             r.candidates[r.winner].score);
    return LEMBED_OK;
}

/* Catalogue entry of the winner: its strings are static, which the v1 struct
 * (const char* fields) needs. */
inline const ModelCategory& selection_catalog_entry(int index) { return g_models[index]; }

}} /* namespace lembed::detail */

#endif /* LIBEMBEDDING_MODEL_SELECTOR_HPP */
