/*
 * libembedding - detail/model_selection_record.hpp
 * Auto model selection: scoring, explanation and the stored decision.
 *
 * Kept apart from model_selector.hpp, which measures the models: everything
 * here is pure or touches only the cache directory, so it is unit-tested
 * without a model (tests/test_model_selection_record.cpp).
 *
 * Auteur: David Orel
 * Version: 2.1.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_DETAIL_MODEL_SELECTION_RECORD_HPP
#define LIBEMBEDDING_DETAIL_MODEL_SELECTION_RECORD_HPP

#include "libembedding/autotuner.h"
#include "autotune_cache.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace lembed { namespace detail {

/* Weights of each use case. The score is a plain weighted sum:
 *   throughput * w_throughput + quality * w_quality
 *   + latency_ms * w_latency + memory_mb * w_memory
 * Latency and memory weights are negative. These are the weights the selector
 * has always used; they are exposed here so the reason can show each term. */
struct selection_weights {
    double w_throughput;
    double w_quality;
    double w_latency;
    double w_memory;
};

inline bool selection_use_case_valid(const char* use_case) {
    return use_case && (std::strcmp(use_case, "speed") == 0 ||
                        std::strcmp(use_case, "quality") == 0 ||
                        std::strcmp(use_case, "balanced") == 0);
}

inline selection_weights selection_weights_for(const char* use_case) {
    if (use_case && std::strcmp(use_case, "speed") == 0) return {10.0, 2.0, -0.5, -0.01};
    if (use_case && std::strcmp(use_case, "quality") == 0) return {0.1, 100.0, -0.1, -0.005};
    return {5.0, 10.0, -0.2, -0.01}; /* balanced */
}

inline double selection_score(const selection_weights& w, double throughput, double quality,
                              double latency_ms, double memory_mb) {
    return throughput * w.w_throughput + quality * w.w_quality + latency_ms * w.w_latency +
           memory_mb * w.w_memory;
}

/* Copy into a fixed char array, always terminated. */
template <size_t N>
inline void selection_copy(char (&dst)[N], const char* src) {
    std::snprintf(dst, N, "%s", src ? src : "");
}

/* Fill `reason` from the candidates and the winner. Shows each term of the
 * winner's score, so a reader can see what decided, then the runner-up and the
 * gap, then how many models were measured. */
inline void selection_build_reason(lembed_model_selection_v2_t& r) {
    const lembed_selection_candidate_t& w = r.candidates[r.winner];
    selection_weights k = selection_weights_for(r.use_case);

    int measured = 0;
    int runner = -1;
    for (int i = 0; i < r.num_candidates; i++) {
        if (!r.candidates[i].measured) continue;
        measured++;
        if (i == r.winner) continue;
        if (runner < 0 || r.candidates[i].score > r.candidates[runner].score) runner = i;
    }

    char runner_text[192];
    if (runner >= 0) {
        const lembed_selection_candidate_t& ru = r.candidates[runner];
        double gap = w.score != 0.0 ? (w.score - ru.score) / std::fabs(w.score) * 100.0 : 0.0;
        std::snprintf(runner_text, sizeof(runner_text),
                      " Runner-up: %s, score %.1f (%.1f%% lower).", ru.model_name, ru.score, gap);
    } else {
        std::snprintf(runner_text, sizeof(runner_text), " No other model could be measured.");
    }

    std::snprintf(
        r.reason, sizeof(r.reason),
        "%s chosen for '%s', score %.1f = throughput %.1f docs/s x %g (%.1f)"
        " + quality %.1f/10 x %g (%.1f) + latency %.2f ms x %g (%.1f)"
        " + memory ~%.0f MB, estimated, x %g (%.1f).%s %d of %d models measured.",
        w.model_name, r.use_case, w.score,
        w.throughput_docs_sec, k.w_throughput, w.throughput_docs_sec * k.w_throughput,
        w.quality_score, k.w_quality, w.quality_score * k.w_quality,
        w.latency_ms, k.w_latency, w.latency_ms * k.w_latency,
        w.memory_mb, k.w_memory, w.memory_mb * k.w_memory,
        runner_text, measured, r.num_candidates);
}

/* Identity of a stored decision. The file name also carries the hardware, the
 * ONNX Runtime and the library versions (get_cache_key()); `catalog` is a
 * fingerprint of the candidate list, so a changed catalogue is a miss. */
inline const char* selection_cache_subdir() { return "selection"; }

inline autotune_cache_identity selection_identity(const char* use_case,
                                                  const std::string& catalog) {
    autotune_cache_identity id;
    id.model = "auto_select";
    id.variant = std::string(use_case) + "_" + catalog;
    id.corpus = "synthetic";
    id.objective = -1;
    id.mode = (int)LEMBED_AUTOTUNE_QUICK;
    return id;
}

/* Numeric fields of an entry. `names` owns the key strings the fields point to. */
inline std::vector<cache_field> selection_fields(lembed_model_selection_v2_t& r, int n,
                                                 std::vector<std::string>& names) {
    names.clear();
    names.reserve((size_t)n * 9);
    std::vector<cache_field> f;
    f.push_back(cache_int("winner", r.winner));
    f.push_back(cache_int("num_candidates", r.num_candidates));
    for (int i = 0; i < n; i++) {
        lembed_selection_candidate_t& c = r.candidates[i];
        const char* keys[] = {"measured", "workers", "threads", "batch_size", "throughput",
                              "latency_ms", "memory_mb", "score"};
        for (const char* k : keys) names.push_back("c" + std::to_string(i) + "_" + k);
        size_t b = names.size() - 8;
        f.push_back(cache_int(names[b + 0].c_str(), c.measured));
        f.push_back(cache_int(names[b + 1].c_str(), c.workers));
        f.push_back(cache_int(names[b + 2].c_str(), c.threads));
        f.push_back(cache_int(names[b + 3].c_str(), c.batch_size));
        f.push_back(cache_double(names[b + 4].c_str(), c.throughput_docs_sec));
        f.push_back(cache_double(names[b + 5].c_str(), c.latency_ms));
        f.push_back(cache_double(names[b + 6].c_str(), c.memory_mb));
        f.push_back(cache_double(names[b + 7].c_str(), c.score));
    }
    return f;
}

/* The cache readers do not unescape: keep text fields free of quotes and
 * backslashes. They are for a human reading the file, never read back. */
inline std::string selection_plain(const char* s) {
    std::string out = s ? s : "";
    for (char& ch : out)
        if (ch == '"' || ch == '\\' || ch == '\n' || ch == '\r') ch = '\'';
    return out;
}

/* Store the decision. The candidates' names and catalogue data (code, name,
 * dim, quality) are not stored as numbers: they come from the catalogue the
 * fingerprint pins. Returns the path written, or "" on failure. */
inline std::string selection_write(const lembed_model_selection_v2_t& r,
                                   const std::string& catalog) {
    lembed_model_selection_v2_t copy = r;
    std::vector<std::string> names;
    std::vector<cache_field> fields = selection_fields(copy, copy.num_candidates, names);
    autotune_cache_identity id = selection_identity(r.use_case, catalog);

    std::ostringstream os;
    os.precision(10);
    os << "{\n";
    write_cache_identity(os, id);
    os << "  \"winner_model\": \"" << selection_plain(r.candidates[r.winner].model_code) << "\",\n";
    os << "  \"reason\": \"" << selection_plain(r.reason) << "\",\n";
    for (int i = 0; i < r.num_candidates; i++)
        os << "  \"c" << i << "_model\": \"" << selection_plain(r.candidates[i].model_code)
           << "\",\n";
    for (size_t k = 0; k < fields.size(); k++) {
        const cache_field& c = fields[k];
        os << "  \"" << c.name << "\": ";
        if (c.i) os << *c.i;
        else if (c.d) os << *c.d;
        os << (k + 1 < fields.size() ? ",\n" : "\n");
    }
    os << "}\n";

    std::string path = cache_entry_path(selection_cache_subdir(), id);
    return write_file_atomic(path, os.str()) ? path : std::string();
}

/* Read a stored decision into `r`, whose catalogue part (num_candidates, code,
 * name, dim, quality of each candidate) the caller has already filled. On any
 * mismatch or damage, `r` is left untouched and false is returned. */
inline bool selection_read(lembed_model_selection_v2_t& r, const std::string& catalog) {
    lembed_model_selection_v2_t tmp = r;
    std::vector<std::string> names;
    std::vector<cache_field> fields = selection_fields(tmp, r.num_candidates, names);
    autotune_cache_identity id = selection_identity(r.use_case, catalog);
    if (!read_cache_entry(selection_cache_subdir(), id, fields)) return false;
    if (tmp.num_candidates != r.num_candidates) return false;
    if (tmp.winner < 0 || tmp.winner >= tmp.num_candidates) return false;
    if (!tmp.candidates[tmp.winner].measured) return false;

    tmp.from_cache = 1;
    selection_copy(tmp.cache_path, cache_entry_path(selection_cache_subdir(), id).c_str());
    selection_build_reason(tmp);
    r = tmp;
    return true;
}

}} /* namespace lembed::detail */

#endif /* LIBEMBEDDING_DETAIL_MODEL_SELECTION_RECORD_HPP */
