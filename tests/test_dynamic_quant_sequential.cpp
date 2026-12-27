/*
 * test_dynamic_quant_sequential.cpp - dynamic int8 text models and rerankers
 * run one input per ONNX call (T46).
 *
 * DynamicQuantizeLinear computes its int8 scale over the whole batch tensor, so
 * batching such a model makes a text's vector depend on its neighbours. The
 * library detects the operator in the graph and keeps one text per run, whatever
 * batch_strategy the caller asked for.
 *
 * Part A needs no model: the byte detector, including a marker split across two
 * read chunks. Part A2 checks the protobuf walk on synthetic models; part D,
 * opt-in through LEMBED_T46_SCAN_DIR, compares it with the byte search on real
 * files. Part B uses the dynamic int8 variant of all-MiniLM-L6-v2 from the
 * local cache and is skipped when it is absent. Part C does the same for the
 * int8 jina-reranker-v1-turbo-en: one pair per run, same score alone or among
 * other pairs. Part E: the INT8 SPLADE++ sparse entry, one text per run, same
 * weights alone or in a batch. Never downloads.
 *
 * Auteur: David Orel
 * Version: 1.16.7
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef _WIN32
#define LIBEMBEDDING_IMPLEMENTATION
#endif
#include <libembedding/libembedding.h>
#include <libembedding/detail/onnx_quant_detect.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using lembed::detail::onnx_bytes_use_dynamic_quantization;
using lembed::detail::onnx_file_uses_dynamic_quantization;

static int passes = 0, failures = 0;

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d): %s\n", msg, __LINE__, lembed_last_error()); \
        failures++; \
    } else { \
        passes++; \
    } \
} while (0)

static void write_file(const fs::path& p, const std::string& data) {
    std::ofstream out(p, std::ios::binary);
    out.write(data.data(), (std::streamsize)data.size());
}

static void part_a_detector() {
    const std::string marker = "DynamicQuantizeLinear";
    ASSERT(!onnx_bytes_use_dynamic_quantization(nullptr, 0), "null buffer");
    ASSERT(!onnx_bytes_use_dynamic_quantization("MatMul", 6), "plain op");
    ASSERT(!onnx_bytes_use_dynamic_quantization("DynamicQuantiz", 14), "truncated marker");
    std::string blob = std::string(100, '\0') + marker + std::string(10, 'x');
    ASSERT(onnx_bytes_use_dynamic_quantization(blob.data(), blob.size()), "marker in blob");

    std::error_code ec;
    const fs::path dir = fs::temp_directory_path() / "lembed_t46_detect";
    fs::create_directories(dir, ec);

    /* The file reader works in 1 MiB chunks: put the marker across the first
     * chunk boundary, then past it, then nowhere. */
    const size_t chunk = (size_t)1 << 20;
    const fs::path split = dir / "split.onnx";
    write_file(split, std::string(chunk - 7, 'a') + marker + std::string(64, 'b'));
    ASSERT(onnx_file_uses_dynamic_quantization(split.string()), "marker across chunk boundary");

    const fs::path late = dir / "late.onnx";
    write_file(late, std::string(3 * chunk + 11, 'a') + marker);
    ASSERT(onnx_file_uses_dynamic_quantization(late.string()), "marker in a later chunk");

    const fs::path plain = dir / "plain.onnx";
    write_file(plain, std::string(2 * chunk + 3, 'a') + "MatMul");
    ASSERT(!onnx_file_uses_dynamic_quantization(plain.string()), "FP32-like file");

    const fs::path empty = dir / "empty.onnx";
    write_file(empty, "");
    ASSERT(!onnx_file_uses_dynamic_quantization(empty.string()), "empty file");

    ASSERT(onnx_file_uses_dynamic_quantization((dir / "missing.onnx").string()),
           "unreadable file counts as quantized");
    fs::remove_all(dir, ec);
}

/* Minimal protobuf encoder for the walker tests. */
static std::string pb_varint(uint64_t v) {
    std::string s;
    while (v >= 0x80) {
        s.push_back((char)((v & 0x7F) | 0x80));
        v >>= 7;
    }
    s.push_back((char)v);
    return s;
}
static std::string pb_field(uint64_t field, const std::string& payload) {
    return pb_varint((field << 3) | 2) + pb_varint(payload.size()) + payload;
}
static std::string pb_int(uint64_t field, uint64_t v) {
    return pb_varint(field << 3) + pb_varint(v);
}
/* One GraphProto.node entry (field 1) with inputs, outputs, name and op_type. */
static std::string pb_node(const std::string& op) {
    return pb_field(1, pb_field(1, "x") + pb_field(2, "y") + pb_field(3, "n") + pb_field(4, op));
}
static std::string pb_model(const std::string& graph, const std::string& extra = "") {
    return pb_int(1, 8) + pb_field(2, "pytorch") + pb_field(7, graph) + extra;
}

/* Part A2: the protobuf walk reads op types only, so weight bytes that
 * happen to spell the marker no longer count, and nodes after a large
 * initializer, in a subgraph or in a local function are still found. */
static void part_a2_walker() {
    using lembed::detail::OnnxGraphScan;
    using lembed::detail::onnx_graph_scan_dynamic_quantization;
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path() / "lembed_t46_walk";
    fs::create_directories(dir, ec);
    const std::string marker = "DynamicQuantizeLinear";
    /* 3 MiB of raw weights containing the marker: past the seek threshold. */
    const std::string weights = std::string((size_t)3 << 20, '\x01') + marker;
    const std::string init = pb_field(5, pb_field(8, "w") + pb_field(9, weights));

    const fs::path fp32 = dir / "fp32.onnx";
    write_file(fp32, pb_model(init + pb_node("MatMul") + pb_node("Add") + pb_field(2, "g")));
    ASSERT(onnx_graph_scan_dynamic_quantization(fp32.string()) == OnnxGraphScan::not_found,
           "walk: FP32 graph with the marker inside its weights");
    ASSERT(!onnx_file_uses_dynamic_quantization(fp32.string()),
           "marker inside weights is not a dynamic op");
    const std::string fp32_mem = pb_model(init + pb_node("MatMul"));
    ASSERT(!onnx_bytes_use_dynamic_quantization(fp32_mem.data(), fp32_mem.size()),
           "in memory: marker inside weights is not a dynamic op");
    const std::string dyn_mem = pb_model(init + pb_node("DynamicQuantizeLinear"));
    ASSERT(onnx_bytes_use_dynamic_quantization(dyn_mem.data(), dyn_mem.size()),
           "in memory: dynamic node after a large initializer");

    const fs::path late = dir / "late_node.onnx";
    write_file(late, pb_model(init + pb_node("MatMul") + pb_node("DynamicQuantizeMatMul")));
    ASSERT(onnx_graph_scan_dynamic_quantization(late.string()) == OnnxGraphScan::found,
           "walk: dynamic node after a large initializer");

    /* If node whose then_branch attribute (field 6) holds the dynamic op. */
    const std::string sub = pb_node(marker) + pb_field(2, "then");
    const std::string if_node = pb_field(4, "If") + pb_field(5, pb_field(1, "then_branch") +
                                                                pb_field(6, sub));
    const fs::path nested = dir / "subgraph.onnx";
    write_file(nested, pb_model(pb_field(1, if_node) + init));
    ASSERT(onnx_graph_scan_dynamic_quantization(nested.string()) == OnnxGraphScan::found,
           "walk: dynamic node in a subgraph attribute");

    /* Model-local function (ModelProto.functions = 25, FunctionProto.node = 7). */
    const std::string fn = pb_field(1, "f") + pb_field(7, pb_field(4, marker));
    const fs::path func = dir / "function.onnx";
    write_file(func, pb_model(pb_node("f"), pb_field(25, fn)));
    ASSERT(onnx_graph_scan_dynamic_quantization(func.string()) == OnnxGraphScan::found,
           "walk: dynamic node in a local function");

    /* A length running past the end of the file is unparsable, and the byte
     * search still sees the marker written after it. */
    const std::string broken = pb_model(pb_node("MatMul")) + pb_varint((25 << 3) | 2) +
                               pb_varint(1000) + marker;
    const fs::path trunc = dir / "truncated.onnx";
    write_file(trunc, broken);
    ASSERT(onnx_graph_scan_dynamic_quantization(trunc.string()) == OnnxGraphScan::unparsable,
           "walk: truncated message is unparsable");
    ASSERT(onnx_file_uses_dynamic_quantization(trunc.string()),
           "truncated file falls back to the byte search");

    /* A two-byte tag (field 20) cut by the end of its graph message: the
     * graph holds 0xA0 only, 0x01 sits after it. */
    const std::string straddle_graph = pb_node("MatMul") + std::string(1, '\xA0');
    const std::string straddle = pb_int(1, 8) + pb_field(7, straddle_graph) + std::string(1, '\x01');
    ASSERT(!onnx_bytes_use_dynamic_quantization(straddle.data(), straddle.size()),
           "in memory: tag straddling its message end falls back, no marker");
    {
        lembed::detail::OnnxQuantWalker w(straddle.data(), straddle.size());
        ASSERT(w.run() == OnnxGraphScan::unparsable, "walk: tag straddling its message end");
    }

    fs::remove_all(dir, ec);
}

/* Part D (opt-in): LEMBED_T46_SCAN_DIR=<dir> compares the walk with the byte
 * search on every .onnx file under <dir> and prints both timings. Reads every
 * byte of every file, so it is off by default. */
static void part_d_scan_dir() {
    const char* root = std::getenv("LEMBED_T46_SCAN_DIR");
    if (!root || !*root) return;
    using clock = std::chrono::steady_clock;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->path().extension() != ".onnx") continue;
        const std::string p = it->path().string();
        const auto t0 = clock::now();
        const auto walk = lembed::detail::onnx_graph_scan_dynamic_quantization(p);
        const auto t1 = clock::now();
        const bool bytes = lembed::detail::onnx_file_bytes_use_dynamic_quantization(p);
        const auto t2 = clock::now();
        const double ms_walk = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double ms_bytes = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const char* w = walk == lembed::detail::OnnxGraphScan::found       ? "found"
                        : walk == lembed::detail::OnnxGraphScan::not_found ? "none"
                                                                           : "unparsable";
        printf("file: walk %-10s %8.2f ms | bytes %-5s %8.2f ms | %s\n", w, ms_walk,
               bytes ? "found" : "none", ms_bytes, p.c_str());
        if (walk != lembed::detail::OnnxGraphScan::unparsable) {
            ASSERT((walk == lembed::detail::OnnxGraphScan::found) == bytes,
                   "walk and byte search agree on a real model");
        }

        /* create_from_path scans the file once it is in memory. */
        std::ifstream in(p, std::ios::binary);
        const std::string blob((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto t3 = clock::now();
        const bool mem_walk = onnx_bytes_use_dynamic_quantization(blob.data(), blob.size());
        const auto t4 = clock::now();
        const bool mem_bytes =
            lembed::detail::onnx_bytes_contain_dynamic_quant_marker(blob.data(), blob.size());
        const auto t5 = clock::now();
        printf("mem:  walk %-10s %8.2f ms | bytes %-5s %8.2f ms\n", mem_walk ? "found" : "none",
               std::chrono::duration<double, std::milli>(t4 - t3).count(),
               mem_bytes ? "found" : "none",
               std::chrono::duration<double, std::milli>(t5 - t4).count());
        ASSERT(mem_walk == mem_bytes, "in-memory walk and byte search agree on a real model");
    }
}

static bool embed(lembed_text_embedding_t* ctx, const std::vector<const char*>& texts,
                  std::vector<float>& out, int* dim) {
    lembed_embeddings_t r;
    r.data = nullptr; r.num_embeddings = 0; r.dim = 0;
    if (lembed_text_embedding_embed(ctx, texts.data(), (int)texts.size(), 32, &r) != LEMBED_OK) {
        return false;
    }
    *dim = r.dim;
    out.assign(r.data, r.data + (size_t)r.num_embeddings * (size_t)r.dim);
    lembed_embeddings_free(&r);
    return true;
}

static void part_b_registry_variant() {
    const int variant = lembed_find_text_model_variant("sentence-transformers/all-MiniLM-L6-v2",
                                                       LEMBED_QUANTIZATION_DYNAMIC);
    if (variant < 0) {
        printf("SKIP part B: no dynamic all-MiniLM-L6-v2 entry in the registry\n");
        return;
    }
    lembed_text_options_t opts = lembed_text_options_default();
    opts.model = (lembed_text_model_t)variant;
    opts.offline = 1;
    opts.batch_strategy = LEMBED_BATCH_LENGTH_BUCKET;
    lembed_text_embedding_t* ctx = nullptr;
    if (lembed_text_embedding_create(&opts, &ctx) != LEMBED_OK) {
        printf("SKIP part B: %s\n", lembed_last_error());
        return;
    }

    const std::vector<const char*> texts = {
        "Hi.",
        "The quick brown fox jumps over the lazy dog.",
        "Embeddings map text to vectors.",
        "performance performance performance performance performance performance "
        "performance performance performance performance performance performance.",
        "Short one",
        "A medium sentence about batching several sequences into a single run.",
    };

    lembed_stats_t before, after;
    lembed_text_embedding_stats(ctx, &before);
    std::vector<float> batch;
    int dim = 0;
    ASSERT(embed(ctx, texts, batch, &dim), "embed the batch");
    lembed_text_embedding_stats(ctx, &after);
    ASSERT(after.batches_run - before.batches_run == texts.size(),
           "one ONNX run per text despite LENGTH_BUCKET");

    /* One text per run: the batch result is the single-text result, bit for bit
     * up to float noise. Batched, the int8 scales would move it (cosine ~0.98). */
    float worst = 0.0f;
    for (size_t i = 0; i < texts.size() && dim > 0; i++) {
        std::vector<float> one;
        int d = 0;
        if (!embed(ctx, {texts[i]}, one, &d) || d != dim) {
            ASSERT(false, "embed one text");
            continue;
        }
        for (int k = 0; k < dim; k++) {
            worst = std::fmax(worst, std::fabs(one[(size_t)k] - batch[i * (size_t)dim + (size_t)k]));
        }
    }
    ASSERT(dim > 0 && worst < 1e-6f, "batch vectors equal single-text vectors");
    lembed_text_embedding_free(ctx);
}

/* Scores by input index (the result is sorted by score). */
static bool rerank(lembed_reranker_t* ctx, const char* query,
                   const std::vector<const char*>& docs, std::vector<float>& out) {
    lembed_rerank_results_t r;
    r.items = nullptr; r.count = 0;
    if (lembed_reranker_rerank(ctx, query, docs.data(), (int)docs.size(), 32, &r) != LEMBED_OK) {
        return false;
    }
    out.assign(docs.size(), 0.0f);
    for (int i = 0; i < r.count; i++) out[(size_t)r.items[i].index] = r.items[i].score;
    lembed_rerank_results_free(&r);
    return true;
}

/* The int8 jina reranker has DynamicQuantizeLinear too. Its pairs of equal
 * token length used to share a batch (the model is padding-sensitive, so only
 * those), and their scores moved with their neighbours. */
static void part_c_reranker() {
    lembed_reranker_options_t opts = lembed_reranker_options_default();
    opts.model = LEMBED_RERANKER_JINA_V1_TURBO_EN_QUANTIZED;
    opts.offline = 1;
    lembed_reranker_t* ctx = nullptr;
    if (lembed_reranker_create(&opts, &ctx) != LEMBED_OK) {
        printf("SKIP part C: %s\n", lembed_last_error());
        return;
    }

    /* Same word count and simple words: equal token lengths, so these pairs
     * would be grouped into one batch without the dynamic-quant rule. */
    const char* query = "Which animal makes a sound?";
    const std::vector<const char*> docs = {
        "Dogs bark at night.",
        "Cats sleep all day.",
        "Birds sing at dawn.",
        "Cows eat green grass.",
        "Lions roar very loud.",
    };

    lembed_stats_t before, after;
    lembed_reranker_stats(ctx, &before);
    std::vector<float> batch;
    ASSERT(rerank(ctx, query, docs, batch), "rerank the documents");
    lembed_reranker_stats(ctx, &after);
    ASSERT(after.batches_run - before.batches_run == docs.size(),
           "one ONNX run per pair for a dynamic int8 reranker");

    float worst = 0.0f;
    for (size_t i = 0; i < docs.size() && batch.size() == docs.size(); i++) {
        std::vector<float> one;
        if (!rerank(ctx, query, {docs[i]}, one)) {
            ASSERT(false, "rerank one document");
            continue;
        }
        worst = std::fmax(worst, std::fabs(one[0] - batch[i]));
    }
    ASSERT(batch.size() == docs.size() && worst < 1e-6f,
           "a pair scores the same alone and among other pairs");
    lembed_reranker_free(ctx);

    /* Several pairs at once on a one-thread session (threads > 1), or one
     * after the other (threads = 1): the same scores either way, with and
     * without the score cache. 4 workers on 5 pairs: uneven shares. */
    for (int threads : {1, 4}) {
        for (int cache : {0, 64}) {
            lembed_reranker_options_t o = opts;
            o.num_threads = threads;
            o.cache_size = cache;
            lembed_reranker_t* c = nullptr;
            if (lembed_reranker_create(&o, &c) != LEMBED_OK) {
                ASSERT(false, "create the reranker with an explicit thread count");
                continue;
            }
            std::vector<float> got, again;
            bool ok = rerank(c, query, docs, got) && rerank(c, query, docs, again);
            float diff = 0.0f;
            for (size_t i = 0; ok && i < docs.size(); i++) {
                diff = std::fmax(diff, std::fabs(got[i] - batch[i]));
                diff = std::fmax(diff, std::fabs(again[i] - batch[i]));
            }
            char msg[96];
            snprintf(msg, sizeof msg, "threads=%d cache=%d: same scores as the default run",
                     threads, cache);
            ASSERT(ok && diff < 1e-6f, msg);
            lembed_reranker_free(c);
        }
    }
}

/* Part E: the INT8 SPLADE++ registry entry (dorel14/Splade_PP_en_v1-int8)
 * runs one text per call too, and a text gets the same weights alone or in a
 * batch. Skipped when the model is not cached. */
static void part_e_sparse_registry() {
    lembed_sparse_options_t opts = lembed_sparse_options_default();
    opts.model = LEMBED_SPARSE_SPLADE_PP_V1_INT8;
    opts.offline = 1;
    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    if (lembed_sparse_text_embedding_create(&opts, &ctx) != LEMBED_OK) {
        printf("SKIP part E: %s\n", lembed_last_error());
        return;
    }
    const std::vector<const char*> texts = {
        "What is the capital of France?",
        "Paris is the capital and most populous city of France.",
        "Hi.",
        "Sparse retrieval assigns a weight to every vocabulary term of a long "
        "document, and a short query reuses the same vocabulary.",
    };
    using Weights = std::vector<std::pair<int32_t, float>>;
    auto run = [&](const std::vector<const char*>& in, std::vector<Weights>& out) {
        lembed_sparse_embeddings_t r;
        r.items = nullptr; r.count = 0;
        if (lembed_sparse_text_embedding_embed(ctx, in.data(), (int)in.size(), 32,
                                               nullptr, &r) != LEMBED_OK)
            return false;
        out.clear();
        for (int i = 0; i < r.count; i++) {
            Weights w;
            for (int k = 0; k < r.items[i].length; k++)
                w.emplace_back(r.items[i].indices[k], r.items[i].values[k]);
            std::sort(w.begin(), w.end());
            out.push_back(std::move(w));
        }
        lembed_sparse_embeddings_free(&r);
        return true;
    };

    lembed_stats_t before, after;
    lembed_sparse_text_embedding_stats(ctx, &before);
    std::vector<Weights> batch;
    ASSERT(run(texts, batch) && batch.size() == texts.size(), "embed the sparse batch");
    lembed_sparse_text_embedding_stats(ctx, &after);
    ASSERT(after.batches_run - before.batches_run == texts.size(),
           "INT8 SPLADE entry: one ONNX run per text");

    bool same = batch.size() == texts.size();
    for (size_t i = 0; same && i < texts.size(); i++) {
        std::vector<Weights> one;
        if (!run({texts[i]}, one) || one.size() != 1 || one[0].size() != batch[i].size()) {
            same = false;
            break;
        }
        for (size_t k = 0; k < one[0].size(); k++) {
            if (one[0][k].first != batch[i][k].first ||
                std::fabs(one[0][k].second - batch[i][k].second) > 1e-6f) {
                same = false;
                break;
            }
        }
    }
    ASSERT(same, "INT8 SPLADE entry: same weights alone and in a batch");
    lembed_sparse_text_embedding_free(ctx);
}

int main() {
    part_a_detector();
    part_a2_walker();
    part_d_scan_dir();
    part_b_registry_variant();
    part_c_reranker();
    part_e_sparse_registry();
    printf("\n%d passed, %d failed\n", passes, failures);
    return failures > 0 ? 1 : 0;
}
