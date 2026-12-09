/*
 * libembedding - tests/test_model_selection_record.cpp
 * Unit tests for the stored, explained model selection (no model, no network):
 *   - use-case weights reproduce the historical scores
 *   - the reason names the winner, each score term and the runner-up
 *   - a stored decision reads back identically, marked from_cache
 *   - another catalogue, another use case or a damaged file is a miss
 *
 * The cache root is redirected to a temporary directory so the test never
 * touches the user's real tuning results.
 *
 * Auteur: David Orel
 * Version: 2.0.5
 *
 * SPDX-License-Identifier: MIT
 */

#include <libembedding/autotuner.h>
#include <libembedding/detail/model_selection_record.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

using namespace lembed::detail;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

static void set_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

/* Two measured candidates and one skipped, as the selector would leave them. */
static std::unique_ptr<lembed_model_selection_v2_t> make_selection(const char* use_case) {
    std::unique_ptr<lembed_model_selection_v2_t> r(new lembed_model_selection_v2_t());
    selection_copy(r->use_case, use_case);
    r->num_candidates = 3;
    const char* codes[] = {"org/fast-model", "org/good-model", "org/missing-model"};
    const char* names[] = {"fast-model", "good-model", "missing-model"};
    double quality[] = {6.5, 8.5, 9.0};
    for (int i = 0; i < 3; i++) {
        selection_copy(r->candidates[i].model_code, codes[i]);
        selection_copy(r->candidates[i].model_name, names[i]);
        r->candidates[i].dim = 384;
        r->candidates[i].quality_score = quality[i];
    }
    return r;
}

static void measure(lembed_model_selection_v2_t& r) {
    selection_weights w = selection_weights_for(r.use_case);
    double tput[] = {200.0, 120.0};
    double lat[] = {5.0, 8.0};
    for (int i = 0; i < 2; i++) {
        lembed_selection_candidate_t& c = r.candidates[i];
        c.measured = 1;
        c.workers = 2;
        c.threads = 4;
        c.batch_size = 32;
        c.throughput_docs_sec = tput[i];
        c.latency_ms = lat[i];
        c.memory_mb = 200.0;
        c.score = selection_score(w, tput[i], c.quality_score, lat[i], 200.0);
    }
    r.winner = r.candidates[0].score >= r.candidates[1].score ? 0 : 1;
    selection_build_reason(r);
}

static void test_weights() {
    /* balanced: tput*5 + quality*10 - latency*0.2 - memory*0.01 */
    selection_weights b = selection_weights_for("balanced");
    CHECK(std::fabs(selection_score(b, 200, 6.5, 5, 200) - (1000 + 65 - 1 - 2)) < 1e-9,
          "balanced score");
    selection_weights q = selection_weights_for("quality");
    CHECK(std::fabs(selection_score(q, 100, 9, 10, 100) - (900 + 10 - 1 - 0.5)) < 1e-9,
          "quality score");
    selection_weights s = selection_weights_for("speed");
    CHECK(std::fabs(selection_score(s, 100, 7, 10, 100) - (1000 + 14 - 5 - 1)) < 1e-9,
          "speed score");
    CHECK(selection_use_case_valid("speed") && !selection_use_case_valid("fastest") &&
              !selection_use_case_valid(nullptr),
          "use case validation");
}

static void test_reason() {
    auto r = make_selection("balanced");
    measure(*r);
    std::string reason = r->reason;
    CHECK(r->winner == 0, "throughput wins under balanced");
    CHECK(reason.find("fast-model chosen for 'balanced'") == 0, "reason names the winner");
    CHECK(reason.find("throughput 200.0 docs/s") != std::string::npos, "reason shows throughput");
    CHECK(reason.find("quality 6.5/10") != std::string::npos, "reason shows quality");
    CHECK(reason.find("estimated") != std::string::npos, "memory flagged as an estimate");
    CHECK(reason.find("Runner-up: good-model") != std::string::npos, "reason names runner-up");
    CHECK(reason.find("2 of 3 models measured") != std::string::npos, "reason counts skips");

    auto q = make_selection("quality");
    measure(*q);
    CHECK(q->winner == 1, "quality picks the better model");
}

static void test_round_trip(const std::filesystem::path& root) {
    auto r = make_selection("balanced");
    measure(*r);
    std::string path = selection_write(*r, "catalogA");
    CHECK(!path.empty(), "decision written");
    CHECK(std::filesystem::exists(path), "decision file exists");
    CHECK(path.find("selection") != std::string::npos, "stored under selection/");

    auto back = make_selection("balanced");
    CHECK(selection_read(*back, "catalogA"), "decision reads back");
    CHECK(back->from_cache == 1, "marked from_cache");
    CHECK(back->winner == r->winner, "same winner");
    CHECK(std::string(back->cache_path) == path, "cache_path reported");
    CHECK(std::strcmp(back->reason, r->reason) == 0, "same reason");
    for (int i = 0; i < 3; i++) {
        CHECK(back->candidates[i].measured == r->candidates[i].measured, "measured flag");
        CHECK(back->candidates[i].workers == r->candidates[i].workers, "workers");
        CHECK(std::fabs(back->candidates[i].score - r->candidates[i].score) < 1e-6, "score");
    }

    auto other_catalog = make_selection("balanced");
    CHECK(!selection_read(*other_catalog, "catalogB"), "another catalogue is a miss");
    CHECK(other_catalog->from_cache == 0, "a miss leaves the result untouched");

    auto other_use = make_selection("speed");
    CHECK(!selection_read(*other_use, "catalogA"), "another use case is a miss");

    /* Damage the file: the winner points at a skipped candidate. */
    {
        std::ifstream in(path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        size_t pos = text.find("\"winner\": 0");
        CHECK(pos != std::string::npos, "winner line present");
        if (pos != std::string::npos) text.replace(pos, 11, "\"winner\": 2");
        std::ofstream out(path, std::ios::trunc);
        out << text;
    }
    auto damaged = make_selection("balanced");
    CHECK(!selection_read(*damaged, "catalogA"), "winner not measured is a miss");

    /* Truncated file. */
    {
        std::ofstream out(path, std::ios::trunc);
        out << "{\n  \"model\": \"auto_select\",\n";
    }
    auto truncated = make_selection("balanced");
    CHECK(!selection_read(*truncated, "catalogA"), "truncated file is a miss");

    /* Clearing everything removes the decision. */
    measure(*r);
    path = selection_write(*r, "catalogA");
    clear_autotune_cache(nullptr);
    CHECK(!std::filesystem::exists(path), "clear_autotune_cache(NULL) drops the decision");
    (void)root;
}

int main() {
    std::filesystem::path root =
        std::filesystem::temp_directory_path() / "lembed_test_model_selection_record";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root, ec);
    set_env("LOCALAPPDATA", root.string());
    set_env("HOME", root.string());

    test_weights();
    test_reason();
    test_round_trip(root);

    std::filesystem::remove_all(root, ec);
    std::printf("test_model_selection_record: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
