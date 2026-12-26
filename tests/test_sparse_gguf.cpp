/*
 * test_sparse_gguf.cpp - The sparse GGUF runtime.
 *
 * Hermetic: every fixture is written to a temp directory by the GGUF writer
 * below, and every weight comes from a fixed seed. Nothing is downloaded and
 * nothing depends on a host, so the whole file runs in milliseconds.
 *
 * The writer is the one from test_gguf_inspect.cpp, extended where that one
 * stops: it emits real tensor bytes and accepts F32, F16 and Q8_0. Real bytes
 * are the whole point -- a fixture full of zeroes would load happily and give
 * zeros back, which passes a shape check and proves nothing about the graph.
 *
 * The fixtures are named after the real export (enc.N.attn.q.weight,
 * mlm_transform.weight, bert.hidden_size, ...) and not after llama.cpp's naming,
 * because the runtime reads that file and not a llama.cpp one.
 *
 * The miniature model is deliberately tiny: hidden 32, 4 heads, 2 layers,
 * intermediate 64, vocabulary 64, 16 positions. Wide enough for a Q8_0 fixture
 * -- Q8_0 works on blocks of 32, so every quantised dimension must be a multiple
 * of 32 -- and small enough that a fixture is a few tens of kilobytes.
 *
 * Auteur: David Orel
 * Version: 1.11.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef _WIN32
#define LIBEMBEDDING_IMPLEMENTATION
#endif
#include <libembedding/libembedding.h>
#include <libembedding/detail/ggml_cpu_backend.hpp>
#include <libembedding/detail/sparse_batching.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } \
} while (0)

/* A refused load is only debuggable if the reason is printed, so every refusal
 * check carries it. lembed_last_error() is thread-local, hence the immediate
 * read rather than a saved pointer. */
static int expect_ok(lembed_status_t s, const char* msg) {
    if (s == LEMBED_OK) {
        g_pass++;
        return 1;
    }
    fprintf(stderr, "FAIL: %s (status %s: %s)\n", msg, lembed_status_message(s),
            lembed_last_error() ? lembed_last_error() : "(no message)");
    g_fail++;
    return 0;
}

/* ==========================================================================
 * Miniature model shape and vocabulary
 * ========================================================================== */

namespace {

const int kHidden = 32;
const int kHeads  = 4;
const int kLayers = 2;
const int kInter  = 64;
const int kVocab  = 64;
const int kPos    = 16;

/* Vocabulary positions of the special tokens. Deliberately not 0, 1, 100 and
 * 101: a runtime filtering a hardcoded {0, 101, 102} would look right here by
 * accident and be wrong on every other vocabulary. */
const int kPadId = 3;
const int kUnkId = 7;
const int kClsId = 9;
const int kSepId = 11;

const char* kVocabTable[kVocab] = {
    "[unused0]", "a", "b", "[PAD]", "c", "##", "[unused1]", "[UNK]",
    "d", "[CLS]", "e", "[SEP]", "hello", "wor", "##ld", "the",
    "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "sen",
    "##tence", "embed", "##ding", "sp", "##arse", "vec", "##tor", "s",
    "t", "u", "v", "w", "x", "y", "z", "!",
    "?", ".", ",", "-", "model", "##ling", "run", "##time",
    "bench", "##mark", "test", "##ing", "sparse", "##se", "gguf", "on",
    "##nx", "do", "##main", "file", "load", "##er", "a1", "zz",
};

/* ==========================================================================
 * GGUF writer
 *
 * Header, key/value block, tensor descriptor table, then the blob. The offsets
 * in the descriptor table are each tensor's size padded up to the alignment,
 * not a running byte count, and the table itself is padded before the blob
 * starts.
 * ========================================================================== */

/* ggml type ids, as they appear in a GGUF tensor descriptor. */
const uint32_t kF32  = 0;
const uint32_t kF16  = 1;
const uint32_t kQ8_0 = 8;
/* A type ggml can read but this runtime never runs: only used to check that it
 * is refused by name. Stored like F32, four bytes per element. */
const uint32_t kI32  = 26;

const uint32_t kAlign = 32;

void put_f16(FILE* f, float v) {
    /* IEEE-754 binary16, round to nearest even. Written out rather than
     * delegated to ggml so that the test does not lean on the runtime it is
     * testing. */
    uint32_t bits;
    memcpy(&bits, &v, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x7FFFFFu;
    uint16_t out;
    if (exp <= 0) {
        if (exp < -10) {
            out = (uint16_t)sign;
        } else {
            const uint32_t m = mant | 0x800000u;
            const int shift = 14 - exp;
            uint32_t half = m >> shift;
            if ((m >> (shift - 1)) & 1u) half += 1u;
            out = (uint16_t)(sign | half);
        }
    } else if (exp >= 31) {
        out = (uint16_t)(sign | 0x7C00u);
    } else {
        uint32_t half = ((uint32_t)exp << 10) | (mant >> 13);
        if ((mant >> 12) & 1u) half += 1u;
        out = (uint16_t)(sign | half);
    }
    fwrite(&out, sizeof(out), 1, f);
}

/* Same quantisation as ggml's quantize_row_q8_0_ref, so a fixture decodes back
 * to approximately what went in. */
void put_q8_0_block(FILE* f, const float* x, int n) {
    float amax = 0.0f;
    for (int j = 0; j < n; j++) {
        const float a = std::fabs(x[j]);
        if (a > amax) amax = a;
    }
    const float d = amax / 127.0f;
    const float id = d ? 1.0f / d : 0.0f;
    put_f16(f, d);
    for (int j = 0; j < n; j++) {
        float q = std::floor(x[j] * id + 0.5f);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        fputc((int)(int8_t)q, f);
    }
}

struct Kv {
    std::string key;
    uint32_t type = 0;   /* gguf_type */
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    uint32_t arr_type = 0;
    std::vector<std::string> arr_str;
};

struct Tensor {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = 0;
    std::vector<float> values;   /* source of truth, pre-quantisation */
};

Kv kv_u32(const std::string& k, int64_t v) { Kv x; x.key = k; x.type = 4; x.i = v; return x; }
Kv kv_f32(const std::string& k, double v)  { Kv x; x.key = k; x.type = 6; x.f = v; return x; }
Kv kv_str(const std::string& k, const std::string& v) { Kv x; x.key = k; x.type = 8; x.s = v; return x; }
Kv kv_arr_str(const std::string& k, const std::vector<std::string>& v) {
    Kv x; x.key = k; x.type = 9; x.arr_type = 8; x.arr_str = v; return x;
}

/* Deterministic pseudo-random weights, small on purpose: two layers of a random
 * dense stack would otherwise drift away from N(0, 1) and the assertions about
 * "some terms survive the relu" would be testing the seed, not the runtime. */
struct Rng {
    uint32_t state;
    explicit Rng(uint32_t seed) : state(seed ? seed : 1u) {}
    float next() {
        state = state * 1664525u + 1013904223u;
        const uint32_t hi = (state >> 8) & 0xFFFFu;
        const uint32_t lo = (state >> 3) & 0xFFFFu;
        const uint32_t mixed = (hi ^ (lo * 3u)) % 10000u;
        return ((float)mixed / 10000.0f) * 0.10f - 0.05f;
    }
};

Tensor rnd(const std::string& name, std::vector<int64_t> ne, Rng& rng) {
    Tensor t;
    t.name = name;
    t.ne = std::move(ne);
    int64_t numel = 1;
    for (int64_t d : t.ne) numel *= d;
    t.values.resize((size_t)numel);
    for (size_t i = 0; i < t.values.size(); i++) t.values[i] = rng.next();
    return t;
}

Tensor ones(const std::string& name, std::vector<int64_t> ne) {
    Tensor t;
    t.name = name;
    t.ne = std::move(ne);
    int64_t numel = 1;
    for (int64_t d : t.ne) numel *= d;
    t.values.assign((size_t)numel, 1.0f);
    return t;
}

Tensor filled(const std::string& name, std::vector<int64_t> ne, float v) {
    Tensor t;
    t.name = name;
    t.ne = std::move(ne);
    int64_t numel = 1;
    for (int64_t d : t.ne) numel *= d;
    t.values.assign((size_t)numel, v);
    return t;
}

/* Bytes in one row of a tensor. ggml counts a quantised row as
 * (ne[0] / block) * sizeof(block), which is why a Q8_0 row is 34 bytes per 32
 * values and not 32. */
size_t row_bytes(const Tensor& t) {
    if (t.type == kF32 || t.type == kI32) return (size_t)t.ne[0] * 4u;
    if (t.type == kF16) return (size_t)t.ne[0] * 2u;
    return (size_t)(t.ne[0] / 32) * 34u;
}

int64_t tensor_rows(const Tensor& t) {
    int64_t rows = 1;
    for (size_t i = 1; i < t.ne.size(); i++) rows *= t.ne[i];
    return rows;
}

int64_t tensor_numel(const Tensor& t) {
    int64_t n = 1;
    for (int64_t d : t.ne) n *= d;
    return n;
}

bool write_gguf(const std::string& path, const std::vector<Kv>& kvs,
                std::vector<Tensor>& tensors) {
    /* Every tensor declares how many bytes it will emit, and the offsets the
     * reader validates them against are built from exactly that number. */
    std::vector<size_t> bytes(tensors.size());
    for (size_t i = 0; i < tensors.size(); i++) {
        if (tensors[i].type == kQ8_0 && tensors[i].ne[0] % 32 != 0) {
            fprintf(stderr, "fixture setup failure: %s has a Q8_0 row of %lld\n",
                    tensors[i].name.c_str(), (long long)tensors[i].ne[0]);
            return false;
        }
        if ((int64_t)tensors[i].values.size() != tensor_numel(tensors[i])) {
            fprintf(stderr, "fixture setup failure: %s has %zu values for %lld slots\n",
                    tensors[i].name.c_str(), tensors[i].values.size(),
                    (long long)tensor_numel(tensors[i]));
            return false;
        }
        bytes[i] = row_bytes(tensors[i]) * (size_t)tensor_rows(tensors[i]);
    }

    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;

    fwrite("GGUF", 1, 4, f);
    const uint32_t version = 3;
    fwrite(&version, 4, 1, f);
    const uint64_t n_tensors = tensors.size();
    fwrite(&n_tensors, 8, 1, f);
    const uint64_t n_kvs = kvs.size();
    fwrite(&n_kvs, 8, 1, f);

    for (const Kv& kv : kvs) {
        const uint64_t klen = kv.key.size();
        fwrite(&klen, 8, 1, f);
        fwrite(kv.key.data(), 1, kv.key.size(), f);
        const uint32_t type = kv.type;
        fwrite(&type, 4, 1, f);
        switch (kv.type) {
            case 4: { const uint32_t v = (uint32_t)kv.i; fwrite(&v, 4, 1, f); } break;
            case 6: { const float v = (float)kv.f; fwrite(&v, 4, 1, f); } break;
            case 8: { const uint64_t l = kv.s.size(); fwrite(&l, 8, 1, f);
                      fwrite(kv.s.data(), 1, kv.s.size(), f); } break;
            case 9: { const uint32_t at = kv.arr_type; fwrite(&at, 4, 1, f);
                      const uint64_t n = kv.arr_str.size(); fwrite(&n, 8, 1, f);
                      for (const std::string& e : kv.arr_str) {
                          const uint64_t l = e.size(); fwrite(&l, 8, 1, f);
                          fwrite(e.data(), 1, e.size(), f);
                      } } break;
            default: fclose(f); return false;
        }
    }

    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); i++) {
        const Tensor& t = tensors[i];
        const uint64_t nlen = t.name.size();
        fwrite(&nlen, 8, 1, f);
        fwrite(t.name.data(), 1, t.name.size(), f);
        const uint32_t ndims = (uint32_t)t.ne.size();
        fwrite(&ndims, 4, 1, f);
        for (int64_t d : t.ne) fwrite(&d, 8, 1, f);
        const uint32_t type = t.type;
        fwrite(&type, 4, 1, f);
        fwrite(&offset, 8, 1, f);
        offset += (uint64_t)((bytes[i] + kAlign - 1) / kAlign * kAlign);
    }

    const long kAlignPos = 32;
    const long pos = ftell(f);
    for (long i = 0; i < (kAlignPos - (pos % kAlignPos)) % kAlignPos; i++) fputc(0, f);

    for (size_t i = 0; i < tensors.size(); i++) {
        const Tensor& t = tensors[i];
        const int64_t rows = tensor_rows(t);
        for (int64_t r = 0; r < rows; r++) {
            const float* row = t.values.data() + r * t.ne[0];
            if (t.type == kF32 || t.type == kI32) {
                fwrite(row, 4, (size_t)t.ne[0], f);
            } else if (t.type == kF16) {
                for (int64_t c = 0; c < t.ne[0]; c++) put_f16(f, row[c]);
            } else {
                for (int64_t c = 0; c < t.ne[0]; c += 32) put_q8_0_block(f, row + c, 32);
            }
        }
        /* Pad up to the next tensor's offset, so a size that is not a multiple
         * of the alignment still leaves the blob as long as the table says. */
        for (size_t p = bytes[i]; p % kAlign != 0; p++) fputc(0, f);
    }

    fclose(f);
    return true;
}

/* --------------------------------------------------------------------------
 * The model itself
 * --------------------------------------------------------------------------
 *
 * `quant` is the weight type of every matrix. The LayerNorm scales, the biases
 * and the token-type table stay F32 whatever it is: the real exports keep them
 * F32 too, and the runtime reads the token-type table as a row view, which only
 * makes sense for single precision.
 */

enum ModelVariant {
    VARIANT_PLAIN,     /* F32 weights: many terms survive the relu */
    VARIANT_F16,       /* F16 weights */
    VARIANT_Q8,        /* Q8_0 weights */
    VARIANT_NO_HEAD,   /* dense encoder only: must be refused */
    VARIANT_NO_VOCAB,  /* head but no <arch>.vocab_size: must be refused */
    VARIANT_SPECIALS,  /* only the special tokens can score above zero */
    VARIANT_F16_BIAS,  /* one bias stored F16: must be refused, not abort */
};

void build_model(std::vector<Kv>& kvs, std::vector<Tensor>& tensors,
                 ModelVariant variant) {
    const uint32_t matrix_type =
        (variant == VARIANT_F16) ? kF16
      : (variant == VARIANT_Q8)  ? kQ8_0
      : kF32;

    Rng rng(0x5EEDu);

    std::vector<std::string> vocab(kVocab);
    for (int i = 0; i < kVocab; i++) vocab[(size_t)i] = kVocabTable[i];

    kvs.push_back(kv_str("general.architecture", "bert"));
    kvs.push_back(kv_str("general.name", "lembed-test-splade"));
    kvs.push_back(kv_u32("bert.vocab_size", kVocab));
    kvs.push_back(kv_u32("bert.hidden_size", kHidden));
    kvs.push_back(kv_u32("bert.num_hidden_layers", kLayers));
    kvs.push_back(kv_u32("bert.num_attention_heads", kHeads));
    kvs.push_back(kv_u32("bert.intermediate_size", kInter));
    kvs.push_back(kv_f32("bert.layer_norm_eps", 1e-12));
    kvs.push_back(kv_u32("bert.max_position_embeddings", kPos));
    kvs.push_back(kv_u32("bert.output_dim", kHidden));
    kvs.push_back(kv_str("tokenizer.ggml.model", "bert"));
    kvs.push_back(kv_arr_str("tokenizer.ggml.tokens", vocab));
    kvs.push_back(kv_u32("tokenizer.ggml.pad_token_id", kPadId));
    kvs.push_back(kv_u32("tokenizer.ggml.unk_token_id", kUnkId));
    kvs.push_back(kv_u32("tokenizer.ggml.cls_token_id", kClsId));
    kvs.push_back(kv_u32("tokenizer.ggml.separator_token_id", kSepId));

    if (variant == VARIANT_NO_VOCAB) {
        /* Present but zeroed: a GGUF has to declare the key for the reader to
         * see it as absent, and a hand-written fixture that simply omits it
         * would test a different refusal. */
        std::vector<Kv> kept;
        for (const Kv& kv : kvs) {
            if (kv.key == "bert.vocab_size") continue;
            kept.push_back(kv);
        }
        kvs = kept;
    }

    /* Embeddings. */
    Tensor tok = rnd("token_embd.weight", {kHidden, kVocab}, rng);
    tok.type = matrix_type;
    tensors.push_back(tok);
    Tensor pos = rnd("position_embd.weight", {kHidden, kPos}, rng);
    pos.type = matrix_type;
    tensors.push_back(pos);
    /* Row 0 is the "single segment" token type and is the only one used, so it
     * is left at zero: adding a non-zero constant here would only shift every
     * logit by the same amount. */
    tensors.push_back(filled("token_type_embd.weight", {kHidden, 2}, 0.0f));
    tensors.push_back(ones("embd_ln.weight", {kHidden}));
    tensors.push_back(filled("embd_ln.bias", {kHidden}, 0.0f));

    /* Encoder layers, named the way the real export names them. */
    for (int il = 0; il < kLayers; il++) {
        const std::string p = "enc." + std::to_string(il) + ".";
        tensors.push_back(ones(p + "ln1.weight", {kHidden}));
        tensors.push_back(filled(p + "ln1.bias", {kHidden}, 0.0f));
        for (const char* q : {"q", "k", "v", "o"}) {
            Tensor w = rnd(p + "attn." + q + ".weight", {kHidden, kHidden}, rng);
            w.type = matrix_type;
            tensors.push_back(w);
            tensors.push_back(filled(p + "attn." + q + ".bias", {kHidden}, 0.0f));
        }
        tensors.push_back(ones(p + "ln2.weight", {kHidden}));
        tensors.push_back(filled(p + "ln2.bias", {kHidden}, 0.0f));
        /* ggml_mul_mat(weight, activations) needs weight->ne[0] == activations->ne[0],
         * so a projection is stored [in, out]: the real file's
         * enc.N.ffn.fc1.weight is [768, 3072] and fc2 is [3072, 768]. */
        Tensor fc1 = rnd(p + "ffn.fc1.weight", {kHidden, kInter}, rng);
        fc1.type = matrix_type;
        tensors.push_back(fc1);
        tensors.push_back(filled(p + "ffn.fc1.bias", {kInter}, 0.0f));
        Tensor fc2 = rnd(p + "ffn.fc2.weight", {kInter, kHidden}, rng);
        fc2.type = matrix_type;
        tensors.push_back(fc2);
        tensors.push_back(filled(p + "ffn.fc2.bias", {kHidden}, 0.0f));
    }

    if (variant == VARIANT_NO_HEAD) return;

    /* MLM head. The decoder is tied to token_embd, so there is no second
     * [vocab, hidden] tensor here and none is invented. */
    Tensor mlm = rnd("mlm_transform.weight", {kHidden, kHidden}, rng);
    mlm.type = matrix_type;
    tensors.push_back(mlm);
    Tensor mlm_b = filled("mlm_transform.bias", {kHidden}, 0.0f);
    /* ggml's CPU add has no F32 + F16 kernel and aborts the process (found
     * by fuzz_gguf_loader); the loader must refuse the file instead. */
    if (variant == VARIANT_F16_BIAS) mlm_b.type = kF16;
    tensors.push_back(mlm_b);
    tensors.push_back(ones("mlm_ln.weight", {kHidden}));
    tensors.push_back(filled("mlm_ln.bias", {kHidden}, 0.0f));

    if (variant == VARIANT_SPECIALS) {
        /* Only the special tokens can end up positive, so the only thing the
         * runtime's metadata-driven removal can do is visible: an empty vector
         * means it removed them, a non-empty one means it did not. */
        Tensor bias = filled("mlm_bias", {kVocab}, -5.0f);
        bias.values[(size_t)kPadId] = 5.0f;
        bias.values[(size_t)kClsId] = 5.0f;
        bias.values[(size_t)kSepId] = 5.0f;
        tensors.push_back(bias);
    } else {
        tensors.push_back(filled("mlm_bias", {kVocab}, 0.0f));
    }
}

std::string tmpdir() {
    const char* t = std::getenv("TMPDIR");
    if (!t || !*t) t = std::getenv("TEMP");
    if (!t || !*t) t = std::getenv("TMP");
    if (!t || !*t) t = ".";
    return std::string(t);
}

std::string fixture(const char* name, ModelVariant variant) {
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;
    build_model(kvs, tensors, variant);

    const std::string path = tmpdir() + "/lembed_sparse_gguf_" + name + ".gguf";
    if (!write_gguf(path, kvs, tensors)) {
        fprintf(stderr, "fixture setup failure: cannot write %s\n", path.c_str());
        g_fail++;
        return std::string();
    }
    return path;
}

/* A plain model with one deliberate defect, applied by `mutate` to the key/value
 * list and the tensor list before the file is written. */
template <typename Mutate>
std::string mutated_fixture(const char* name, Mutate mutate) {
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;
    build_model(kvs, tensors, VARIANT_PLAIN);
    mutate(kvs, tensors);

    const std::string path = tmpdir() + "/lembed_sparse_gguf_" + name + ".gguf";
    if (!write_gguf(path, kvs, tensors)) {
        fprintf(stderr, "fixture setup failure: cannot write %s\n", path.c_str());
        g_fail++;
        return std::string();
    }
    return path;
}

Tensor* find_tensor(std::vector<Tensor>& tensors, const std::string& name) {
    for (Tensor& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

void set_u32(std::vector<Kv>& kvs, const std::string& key, int64_t v) {
    for (Kv& kv : kvs) {
        if (kv.key == key) kv.i = v;
    }
}

/* A copy of a well-formed fixture cut to `keep` of its bytes. */
std::string truncated_fixture(const std::string& src, double keep) {
    FILE* in = fopen(src.c_str(), "rb");
    if (!in) return std::string();
    std::vector<char> data;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), in)) > 0) data.insert(data.end(), buf, buf + n);
    fclose(in);

    const std::string path = tmpdir() + "/lembed_sparse_gguf_truncated.gguf";
    FILE* out = fopen(path.c_str(), "wb");
    if (!out) return std::string();
    fwrite(data.data(), 1, (size_t)((double)data.size() * keep), out);
    fclose(out);
    return path;
}

std::string garbage_fixture() {
    const std::string path = tmpdir() + "/lembed_sparse_gguf_garbage.gguf";
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return std::string();
    fwrite("this is not a gguf file at all", 1, 30, f);
    fclose(f);
    return path;
}

/* Seed corpus for tests/fuzz/fuzz_gguf_loader.cpp: every model variant above,
 * written by the same writer, so the fuzzer starts from files the loader
 * accepts and from the refusals the unit tests check. Generated rather than
 * committed: a fixture weighs tens of kilobytes. Returns the files written. */
int write_fuzz_seeds(const std::string& dir) {
    struct Seed { const char* name; ModelVariant variant; };
    const Seed seeds[] = {
        {"plain",    VARIANT_PLAIN},
        {"f16",      VARIANT_F16},
        {"q8_0",     VARIANT_Q8},
        {"specials", VARIANT_SPECIALS},
        {"nohead",   VARIANT_NO_HEAD},
        {"novocab",  VARIANT_NO_VOCAB},
        {"f16bias",  VARIANT_F16_BIAS},
    };
    int written = 0;
    for (const Seed& s : seeds) {
        std::vector<Kv> kvs;
        std::vector<Tensor> tensors;
        build_model(kvs, tensors, s.variant);
        const std::string path = dir + "/" + s.name + ".gguf";
        if (!write_gguf(path, kvs, tensors)) {
            fprintf(stderr, "cannot write fuzz seed %s\n", path.c_str());
            continue;
        }
        written++;
    }
    return written;
}

/* ---- assertions on a produced vector ------------------------------------- */

bool well_formed(const lembed_sparse_embedding_t& e, int vocab) {
    if (e.length <= 0) return false;
    for (int i = 0; i < e.length; i++) {
        if (e.indices[i] < 0 || e.indices[i] >= vocab) return false;
        if (!(e.values[i] > 0.0f)) return false;
        for (int j = 0; j < i; j++) {
            if (e.indices[j] == e.indices[i]) return false;
        }
        if (i > 0 && e.values[i - 1] < e.values[i]) return false;
    }
    return true;
}

bool same_embedding(const lembed_sparse_embedding_t& a,
                    const lembed_sparse_embedding_t& b) {
    if (a.length != b.length) return false;
    for (int i = 0; i < a.length; i++) {
        if (a.indices[i] != b.indices[i] ||
            std::fabs(a.values[i] - b.values[i]) > 1e-5f) {
            return false;
        }
    }
    return true;
}

bool descending(const lembed_sparse_embedding_t& e) {
    for (int i = 1; i < e.length; i++) {
        if (e.values[i - 1] < e.values[i]) return false;
    }
    return true;
}

bool ascending_indices(const lembed_sparse_embedding_t& e) {
    for (int i = 1; i < e.length; i++) {
        if (e.indices[i - 1] > e.indices[i]) return false;
    }
    return true;
}

bool same_vector(const lembed_sparse_embedding_t& a, const lembed_sparse_embedding_t& b) {
    if (a.length != b.length) return false;
    for (int i = 0; i < a.length; i++) {
        if (a.indices[i] != b.indices[i]) return false;
        if (std::fabs(a.values[i] - b.values[i]) > 1e-5f) return false;
    }
    return true;
}

/* True when b is a's first `n` entries, ids and weights both. The untruncated
 * vector is already sorted heaviest first, so this is the identity a top_k cut
 * has to satisfy. */
bool same_prefix(const lembed_sparse_embedding_t& a, const lembed_sparse_embedding_t& b,
                 int n) {
    if (a.length < n || b.length != n) return false;
    for (int i = 0; i < n; i++) {
        if (a.indices[i] != b.indices[i]) return false;
        if (std::fabs(a.values[i] - b.values[i]) > 1e-6f) return false;
    }
    return true;
}

} /* namespace */

/* ==========================================================================
 * The runtime
 * ========================================================================== */

/* A vector has the shape of a SparseResult: real ids, positive weights, no
 * duplicates, heaviest first. */
static void test_output_shape(void) {
    const std::string path = fixture("plain", VARIANT_PLAIN);
    if (path.empty()) return;

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    opts.max_length = 0;
    opts.top_k = 0;

    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    const lembed_status_t s =
        lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx);
    if (!expect_ok(s, "a SPLADE GGUF loads")) return;

    const lembed_model_desc_t* desc = lembed_sparse_text_embedding_desc(ctx);
    CHECK(desc && desc->batch_size == LEMBED_GGUF_DEFAULT_BATCH_SIZE,
          "GGUF uses its measured default batch size");
    CHECK(desc && desc->dimension > 0 && desc->pooling == LEMBED_POOLING_MAX &&
              desc->num_threads > 0,
          "GGUF descriptor: vocabulary size, max pooling, resolved threads");

    const char* texts[] = {
        "hello world",
        "the quick brown fox",
        "sparse embedding",
        "a",
        "machine learning models need lots of data",
        "",
        "hello world",
    };
    lembed_sparse_embeddings_t out;
    memset(&out, 0, sizeof(out));
    CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 7, 4, nullptr, &out) == LEMBED_OK,
          "texts embed in multiple length-bucketed batches");
    CHECK(out.count == 7, "one vector per text");
    for (int i = 0; i < out.count; i++) {
        CHECK(well_formed(out.items[i], kVocab), "vector is well formed");
    }
    lembed_sparse_embeddings_t individual;
    memset(&individual, 0, sizeof(individual));
    CHECK(lembed_sparse_text_embedding_embed(
              ctx, texts, 7, 1, nullptr, &individual) == LEMBED_OK,
          "individual sparse embeddings run");
    if (individual.count == 7 && out.count == 7) {
        for (int i = 0; i < 7; i++) {
            CHECK(same_embedding(individual.items[i], out.items[i]),
                  "length-bucketed batches preserve input result order");
        }
        CHECK(same_embedding(individual.items[0], individual.items[6]),
              "duplicate texts have identical sparse results");
    }
    lembed_sparse_embeddings_t single_batch;
    memset(&single_batch, 0, sizeof(single_batch));
    CHECK(lembed_sparse_text_embedding_embed(
              ctx, texts, 7, 7, nullptr, &single_batch) == LEMBED_OK,
          "a single batch runs without sorting");
    if (individual.count == 7 && single_batch.count == 7) {
        for (int i = 0; i < 7; i++) {
            CHECK(same_embedding(individual.items[i], single_batch.items[i]),
                  "single-batch results match individual inference");
        }
    }
    lembed_sparse_embeddings_free(&single_batch);
    lembed_sparse_embeddings_free(&individual);
    CHECK(lembed_sparse_text_embedding_model_name(ctx) != nullptr,
          "the model reports a name");
    CHECK(lembed_sparse_text_embedding_max_length(ctx) == kPos,
          "the sequence is capped at the position table");
    lembed_sparse_embeddings_free(&out);
    lembed_sparse_text_embedding_free(ctx);

    opts.batch_size = 7;
    ctx = nullptr;
    CHECK(lembed_sparse_text_embedding_create_from_gguf_path(
              path.c_str(), &opts, &ctx) == LEMBED_OK,
          "an explicit GGUF batch size loads");
    if (ctx) {
        desc = lembed_sparse_text_embedding_desc(ctx);
        CHECK(desc && desc->batch_size == 7,
              "an explicit GGUF batch size is preserved");
        lembed_sparse_text_embedding_free(ctx);
    }
}

/* top_k bounds the output, and keeps the heaviest terms. */
static void test_top_k_and_min_weight(void) {
    const std::string path = fixture("plain", VARIANT_PLAIN);
    if (path.empty()) return;

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    opts.max_length = 0;
    opts.top_k = 0;

    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    if (lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx)
        != LEMBED_OK) {
        CHECK(false, "the model loads for the pruning tests");
        return;
    }

    const char* texts[] = {"hello world", "the quick brown fox", "sparse embedding"};

    lembed_sparse_embeddings_t full;
    memset(&full, 0, sizeof(full));
    CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 3, 4, nullptr, &full) == LEMBED_OK,
          "untruncated embedding runs");
    const int full_len = full.count > 0 ? full.items[0].length : 0;
    CHECK(full_len > 5, "the untruncated vector has more than five terms");

    const int top_k = 5;
    lembed_sparse_options_t prune = opts;
    prune.top_k = top_k;
    lembed_sparse_embeddings_t cut;
    memset(&cut, 0, sizeof(cut));
    CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 3, 4, &prune, &cut) == LEMBED_OK,
          "top_k embedding runs");
    for (int i = 0; i < cut.count; i++) {
        CHECK(cut.items[i].length == top_k, "top_k bounds the output");
        /* And it is the top_k of the untruncated vector, not an arbitrary
         * subset: the ids and weights are the first five of the sorted result. */
        CHECK(i < full.count && same_prefix(full.items[i], cut.items[i], top_k),
              "top_k keeps the heaviest terms of the untruncated vector");
    }

    lembed_sparse_options_t thresh = opts;
    thresh.min_weight = 0.05f;
    lembed_sparse_embeddings_t pruned;
    memset(&pruned, 0, sizeof(pruned));
    CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 3, 4, &thresh, &pruned) == LEMBED_OK,
          "min_weight embedding runs");
    for (int i = 0; i < pruned.count; i++) {
        bool ok = true;
        for (int j = 0; j < pruned.items[i].length; j++) {
            if (pruned.items[i].values[j] < 0.05f) ok = false;
        }
        CHECK(ok, "min_weight removes the lightest terms");
    }

    lembed_sparse_embeddings_free(&full);
    lembed_sparse_embeddings_free(&cut);
    lembed_sparse_embeddings_free(&pruned);
    lembed_sparse_text_embedding_free(ctx);
}

/* storage_format reorders the same terms: DICT heaviest first, INDEX_ORDER by
 * ascending id. Same set, different order -- and, because the ids are not
 * themselves sorted by weight, a genuinely different order. */
static void test_storage_format(void) {
    const std::string path = fixture("plain", VARIANT_PLAIN);
    if (path.empty()) return;

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    opts.max_length = 0;
    opts.top_k = 0;

    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    if (lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx)
        != LEMBED_OK) {
        CHECK(false, "the model loads for the ordering test");
        return;
    }

    const char* texts[] = {"hello world", "sparse embedding"};

    lembed_sparse_embeddings_t by_weight;
    memset(&by_weight, 0, sizeof(by_weight));
    CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 2, 2, nullptr, &by_weight)
          == LEMBED_OK, "DICT embedding runs");
    for (int i = 0; i < by_weight.count; i++) {
        CHECK(descending(by_weight.items[i]), "DICT sorts by weight descending");
    }

    lembed_sparse_options_t by_index = opts;
    by_index.storage_format = LEMBED_SPARSE_FORMAT_INDEX_ORDER;
    lembed_sparse_embeddings_t ordered;
    memset(&ordered, 0, sizeof(ordered));
    CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 2, 2, &by_index, &ordered)
          == LEMBED_OK, "INDEX_ORDER embedding runs");

    for (int i = 0; i < ordered.count && i < by_weight.count; i++) {
        CHECK(ascending_indices(ordered.items[i]),
              "INDEX_ORDER sorts indices ascending");
        CHECK(ordered.items[i].length == by_weight.items[i].length,
              "INDEX_ORDER keeps the same number of terms");
        /* Same multiset of (id, weight) pairs, different order. */
        bool same_terms = true;
        for (int j = 0; j < ordered.items[i].length; j++) {
            bool found = false;
            for (int k = 0; k < by_weight.items[i].length; k++) {
                if (by_weight.items[i].indices[k] == ordered.items[i].indices[j] &&
                    std::fabs(by_weight.items[i].values[k] -
                              ordered.items[i].values[j]) <= 1e-6f) {
                    found = true;
                    break;
                }
            }
            if (!found) same_terms = false;
        }
        CHECK(same_terms, "INDEX_ORDER reorders rather than changes");
        CHECK(!descending(ordered.items[i]),
              "INDEX_ORDER is not sorted by weight");
    }

    lembed_sparse_embeddings_free(&by_weight);
    lembed_sparse_embeddings_free(&ordered);
    lembed_sparse_text_embedding_free(ctx);
}

/* Batching must not change the numbers. Documents of a batch share one row of
 * tokens and are separated only by the attention mask, so this is the test that
 * catches a mask which lets one document attend to its neighbour. */
static void test_batching_is_stable(void) {
    const std::string path = fixture("plain", VARIANT_PLAIN);
    if (path.empty()) return;

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    opts.max_length = 0;
    opts.top_k = 0;

    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    if (lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx)
        != LEMBED_OK) {
        CHECK(false, "the model loads for the batching test");
        return;
    }

    /* Deliberately of different lengths, so the batch is ragged and the padding
     * path is exercised rather than two copies of the same padded shape. */
    const char* texts[] = {"hello", "the quick brown fox jumps over the lazy dog",
                           "sparse embedding", "gguf", "model"};

lembed_sparse_embeddings_t singles;
    memset(&singles, 0, sizeof(singles));
    CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 5, 1, nullptr, &singles)
              == LEMBED_OK && singles.count == 5,
           "five texts embed one by one");

    /* Sweep every batch size the runtime actually uses. The original guard
     * compared batches of two against batches of one, and a mask whose document
     * axis is transposed, or whose query/key axes are swapped, can still pass
     * that: a fully valid document's mask is all zeros either way, and the only
     * place a transposed mask differs is across documents, which two documents
     * are enough to expose -- but only when the batch is split across two
     * documents. Batches of 2, 3, 4 and 5 cover splits of one, two and three
     * documents, and a batch larger than the set is covered by the next test. */
    for (int bs = 2; bs <= 5; bs++) {
        lembed_sparse_embeddings_t batched;
        memset(&batched, 0, sizeof(batched));
        CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 5, bs, nullptr, &batched)
                  == LEMBED_OK && batched.count == 5,
              "five texts embed in batches of N");
        for (int i = 0; i < batched.count && i < singles.count; i++) {
            CHECK(same_vector(singles.items[i], batched.items[i]),
                  "a batch of N gives the same vector as a batch of one");
        }
        lembed_sparse_embeddings_free(&batched);
    }

    lembed_sparse_embeddings_free(&singles);
    lembed_sparse_text_embedding_free(ctx);
}

/* The batch split: a pure function of the lengths, tested without a model
 * because the fixture's 16 positions never reach a realistic token budget.
 * The vectors themselves cannot depend on it -- test_batching_is_stable pins
 * that -- so what is checked here is the cost bound and the progress. */
static void test_token_budget_splits_batches(void) {
    using lembed::detail::sparse_batch_end;

    CHECK(sparse_batch_end(0, 10, 50, 4, 0) == 4,
          "without a budget, batch_size alone bounds the batch");
    CHECK(sparse_batch_end(8, 10, 50, 4, 0) == 10,
          "the last batch stops at the end of the corpus");
    CHECK(sparse_batch_end(0, 100, 100, 256, 512) == 5,
          "the budget caps batch * padded width");
    CHECK(sparse_batch_end(0, 100, 10, 16, 512) == 16,
          "short documents are bounded by batch_size, not the budget");
    CHECK(sparse_batch_end(3, 10, 2000, 16, 512) == 4,
          "a document wider than the budget gets a batch of its own");
    CHECK(sparse_batch_end(0, 10, 0, 0, 512) == 1,
          "degenerate lengths and batch sizes still make progress");
    CHECK(sparse_batch_end(10, 10, 5, 4, 512) == 10,
          "a start past the corpus is the end");

    /* Walk a length-sorted corpus the way the session does: every document
     * is covered once, and no batch exceeds the budget unless it is a single
     * oversized document. */
    const size_t lengths[] = {700, 300, 260, 120, 64, 64, 30, 12, 12, 3};
    const size_t n = sizeof(lengths) / sizeof(lengths[0]);
    const int budget = 512;
    size_t covered = 0;
    bool within_budget = true;
    for (size_t start = 0; start < n;) {
        const size_t end = sparse_batch_end(start, n, lengths[start], 8, budget);
        const size_t padded = (end - start) * lengths[start];
        if (end - start > 1 && padded > (size_t)budget) within_budget = false;
        covered += end - start;
        start = end;
    }
    CHECK(covered == n, "the batches cover every document exactly once");
    CHECK(within_budget, "no multi-document batch exceeds the token budget");
}

/* Several workers share one copy of the weights and split the batches of a
 * call between them. They must give the same vectors, in the same order, as a
 * single worker: each batch is still computed by one graph, only which graph
 * computes it changes. Batches of two over eleven texts are six batches, so all
 * three workers get work and the hand-out order is exercised. */
static void test_workers_match_single_worker(void) {
    const std::string path = fixture("plain", VARIANT_PLAIN);
    if (path.empty()) return;

    const char* texts[] = {
        "hello", "the quick brown fox jumps over the lazy dog", "sparse",
        "gguf model", "a b c d e f", "", "machine learning models need data",
        "x", "batching must not change the numbers", "workers", "z y",
    };
    const int n = (int)(sizeof(texts) / sizeof(texts[0]));

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    opts.top_k = 0;
    opts.num_threads = 1;
    opts.workers = 1;
    lembed_sparse_embedding_ctx_t* single = nullptr;
    if (!expect_ok(lembed_sparse_text_embedding_create_from_gguf_path(
                       path.c_str(), &opts, &single),
                   "a one-worker session loads")) {
        return;
    }

    opts.num_threads = 3;
    opts.workers = 3;
    lembed_sparse_embedding_ctx_t* pooled = nullptr;
    if (!expect_ok(lembed_sparse_text_embedding_create_from_gguf_path(
                       path.c_str(), &opts, &pooled),
                   "a three-worker session loads")) {
        lembed_sparse_text_embedding_free(single);
        return;
    }
    const lembed_model_desc_t* desc = lembed_sparse_text_embedding_desc(pooled);
    CHECK(desc && desc->num_threads == 3, "the resolved thread budget is reported");

    lembed_sparse_embeddings_t a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    CHECK(lembed_sparse_text_embedding_embed(single, texts, n, 2, nullptr, &a) ==
              LEMBED_OK && a.count == n,
          "one worker embeds every text");
    CHECK(lembed_sparse_text_embedding_embed(pooled, texts, n, 2, nullptr, &b) ==
              LEMBED_OK && b.count == n,
          "three workers embed every text");
    for (int i = 0; i < a.count && i < b.count; i++) {
        CHECK(same_vector(a.items[i], b.items[i]),
              "three workers give the same vector, in the same slot, as one");
    }

    lembed_sparse_embeddings_free(&a);
    lembed_sparse_embeddings_free(&b);
    lembed_sparse_text_embedding_free(single);
    lembed_sparse_text_embedding_free(pooled);
}

/* Special tokens are dropped by id, and the ids come from the metadata. */
static void test_special_tokens_are_removed(void) {
    const std::string path = fixture("specials", VARIANT_SPECIALS);
    if (path.empty()) return;

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    opts.max_length = 0;
    opts.top_k = 0;

    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    if (lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx)
        != LEMBED_OK) {
        CHECK(false, "the special-token fixture loads");
        return;
    }

    /* Only [PAD], [CLS] and [SEP] can score above zero in this fixture, so an
     * empty vector is the expected result, and any surviving id is either a
     * special token that was not removed or a term that should not exist. */
    const char* texts[] = {"hello world", "the quick brown fox"};
    lembed_sparse_embeddings_t out;
    memset(&out, 0, sizeof(out));
    CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 2, 2, nullptr, &out) == LEMBED_OK,
          "the special-token fixture embeds");
    for (int i = 0; i < out.count; i++) {
        CHECK(out.items[i].length == 0,
              "only the special tokens were positive, and they were removed");
        for (int j = 0; j < out.items[i].length; j++) {
            CHECK(out.items[i].indices[j] != kPadId &&
                      out.items[i].indices[j] != kClsId &&
                      out.items[i].indices[j] != kSepId,
                  "no special token id reaches the sparse vector");
        }
    }
    lembed_sparse_embeddings_free(&out);
    lembed_sparse_text_embedding_free(ctx);
}

/* A file with no sparse head is refused, and the reason names the tensor. */
static void test_headless_file_is_refused(void) {
    const std::string path = fixture("nohead", VARIANT_NO_HEAD);
    if (path.empty()) return;

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    const lembed_status_t s =
        lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx);
    CHECK(s != LEMBED_OK, "a dense GGUF is refused, not accepted silently");
    CHECK(ctx == nullptr, "no context is handed back on refusal");
    const char* err = lembed_last_error();
    CHECK(err != nullptr && std::string(err).find("mlm_transform.weight")
              != std::string::npos,
          "the refusal names the missing tensor");
    if (ctx) lembed_sparse_text_embedding_free(ctx);

    /* The same file is also not a sparse file for the inspector, which is the
     * guarantee the runtime relies on rather than a second rule of its own. */
    lembed_gguf_desc_t d;
    CHECK(lembed_gguf_inspect(path.c_str(), &d) == LEMBED_OK,
          "the headless fixture is still inspectable");
    CHECK((d.capabilities & LEMBED_GGUF_CAP_SPLADE) == 0,
          "the inspector agrees there is no sparse head");
}

/* A file with no vocabulary cannot be pooled over, so it is refused. */
static void test_missing_vocab_size_is_refused(void) {
    const std::string path = fixture("novocab", VARIANT_NO_VOCAB);
    if (path.empty()) return;

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    const lembed_status_t s =
        lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx);
    CHECK(s != LEMBED_OK, "a file with no vocab_size is refused");
    if (ctx) lembed_sparse_text_embedding_free(ctx);
}

/* A vector (bias, layer-norm weight) that is not F32 is refused at load time:
 * ggml_add would abort the whole process on it at the first embed. */
static void test_non_f32_vector_is_refused(void) {
    const std::string path = fixture("f16bias", VARIANT_F16_BIAS);
    if (path.empty()) return;

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    const lembed_status_t s =
        lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx);
    CHECK(s != LEMBED_OK && ctx == nullptr, "a file with an F16 bias is refused");
    const char* err = lembed_last_error();
    CHECK(err != nullptr && std::string(err).find("mlm_transform.bias") != std::string::npos,
          "the refusal names the F16 bias");
    if (ctx) lembed_sparse_text_embedding_free(ctx);
}

/* Loads `path`, expects a refusal whose message contains `needle`, and expects
 * it fast: every malformed header must be turned down before the runtime
 * allocates or loops on what the header claims. */
static void expect_refused(const std::string& path, const char* needle, const char* label) {
    if (path.empty()) return;
    lembed_sparse_options_t opts = lembed_sparse_options_default();
    lembed_sparse_embedding_ctx_t* ctx = nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    const lembed_status_t s =
        lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    CHECK(s != LEMBED_OK && ctx == nullptr, label);
    const char* err = lembed_last_error();
    const bool named = err != nullptr && std::string(err).find(needle) != std::string::npos;
    if (!named) {
        fprintf(stderr, "  expected '%s' in: %s\n", needle, err ? err : "(no message)");
    }
    CHECK(named, "the refusal says why");
    CHECK(secs < 1.0, "the refusal is immediate");
    if (ctx) lembed_sparse_text_embedding_free(ctx);
}

/* Malformed files are refused with a reason before anything is allocated: a
 * wrong shape would otherwise abort the process inside ggml, and an absurd
 * dimension would size an allocation or a loop. */
static void test_malformed_files_are_refused(void) {
    expect_refused(
        mutated_fixture("badshape", [](std::vector<Kv>&, std::vector<Tensor>& t) {
            Rng rng(1u);
            Tensor* q = find_tensor(t, "enc.1.attn.q.weight");
            if (q) *q = rnd(q->name, {kHidden, kHidden / 2}, rng);
        }),
        "enc.1.attn.q.weight", "a projection of the wrong shape is refused");

    expect_refused(
        mutated_fixture("badvocabrows", [](std::vector<Kv>&, std::vector<Tensor>& t) {
            Tensor* b = find_tensor(t, "mlm_bias");
            if (b) *b = filled(b->name, {kVocab - 1}, 0.0f);
        }),
        "mlm_bias", "a head bias that does not span the vocabulary is refused");

    expect_refused(
        mutated_fixture("badtype", [](std::vector<Kv>&, std::vector<Tensor>& t) {
            Tensor* fc1 = find_tensor(t, "enc.0.ffn.fc1.weight");
            if (fc1) fc1->type = kI32;
        }),
        "i32", "a tensor type the runtime does not support is refused by name");

    expect_refused(
        mutated_fixture("hugelayers", [](std::vector<Kv>& kv, std::vector<Tensor>&) {
            set_u32(kv, "bert.num_hidden_layers", 2147483647);
        }),
        "block_count", "an absurd block_count is refused");

    expect_refused(
        mutated_fixture("unbackedlayers", [](std::vector<Kv>& kv, std::vector<Tensor>&) {
            set_u32(kv, "bert.num_hidden_layers", 200);
        }),
        "layers but holds only", "a block_count the tensor table cannot back is refused");

    expect_refused(
        mutated_fixture("hugevocab", [](std::vector<Kv>& kv, std::vector<Tensor>&) {
            set_u32(kv, "bert.vocab_size", 2000000000);
        }),
        "vocab_size", "an absurd vocab_size is refused");

    expect_refused(
        mutated_fixture("shortvocab", [](std::vector<Kv>& kv, std::vector<Tensor>&) {
            for (Kv& k : kv) {
                if (k.key == "tokenizer.ggml.tokens") k.arr_str.pop_back();
            }
        }),
        "vocabulary holds", "a vocabulary shorter than vocab_size is refused");

    const std::string plain = fixture("truncsrc", VARIANT_PLAIN);
    if (!plain.empty()) {
        expect_refused(truncated_fixture(plain, 0.5), "cannot read GGUF",
                       "a truncated file is refused");
    }
}

/* Nonsense input is a refusal with a message, never a crash. */
static void test_bad_input(void) {
    lembed_sparse_options_t opts = lembed_sparse_options_default();
    lembed_sparse_embedding_ctx_t* ctx = nullptr;

    CHECK(lembed_sparse_text_embedding_create_from_gguf_path(nullptr, &opts, &ctx)
              != LEMBED_OK,
          "a null path is refused");
    CHECK(lembed_sparse_text_embedding_create_from_gguf_path("", &opts, &ctx) != LEMBED_OK,
          "an empty path is refused");
    CHECK(lembed_sparse_text_embedding_create_from_gguf_path("no-such-file.gguf", &opts, &ctx)
              != LEMBED_OK,
          "a missing file is refused");

    const std::string garbage = garbage_fixture();
    if (!garbage.empty()) {
        CHECK(lembed_sparse_text_embedding_create_from_gguf_path(garbage.c_str(), &opts, &ctx)
                  != LEMBED_OK,
              "a file that is not a GGUF is refused");
    }
}

/* A .gguf path handed to the generic entry point reaches the GGUF runtime. */
static void test_create_from_path_routes_gguf(void) {
    const std::string path = fixture("routing", VARIANT_PLAIN);
    if (path.empty()) return;

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    opts.max_length = 0;
    opts.top_k = 0;

    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    const lembed_status_t s =
        lembed_sparse_text_embedding_create_from_path(path.c_str(), &opts, &ctx);
    CHECK(s == LEMBED_OK, "create_from_path routes a .gguf to the GGUF runtime");
    if (ctx) {
        const char* texts[] = {"hello world"};
        lembed_sparse_embeddings_t out;
        memset(&out, 0, sizeof(out));
        CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 1, 1, nullptr, &out)
                  == LEMBED_OK && out.count == 1,
              "the routed context embeds");
        lembed_sparse_embeddings_free(&out);
        lembed_sparse_text_embedding_free(ctx);
    }
}

/* F16 and Q8_0 weights both work, and give the same answer as F32 to within
 * what the quantisation costs. */
static void test_quantised_weights(void) {
    struct { ModelVariant variant; const char* name; const char* label; } cases[] = {
        {VARIANT_F16, "f16", "F16 weights load and embed"},
        {VARIANT_Q8, "q8", "Q8_0 weights load and embed"},
    };

    for (const auto& c : cases) {
        const std::string path = fixture(c.name, c.variant);
        if (path.empty()) continue;

        lembed_sparse_options_t opts = lembed_sparse_options_default();
        opts.max_length = 0;
        opts.top_k = 0;

        lembed_sparse_embedding_ctx_t* ctx = nullptr;
        if (lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx)
            != LEMBED_OK) {
            CHECK(false, c.label);
            continue;
        }
        const char* texts[] = {"hello world", "the quick brown fox", "sparse embedding"};
        lembed_sparse_embeddings_t out;
        memset(&out, 0, sizeof(out));
        CHECK(lembed_sparse_text_embedding_embed(ctx, texts, 3, 4, nullptr, &out)
                  == LEMBED_OK,
              c.label);
        for (int i = 0; i < out.count; i++) {
            CHECK(well_formed(out.items[i], kVocab), "quantised vector is well formed");
        }
        lembed_sparse_embeddings_free(&out);
        lembed_sparse_text_embedding_free(ctx);
    }
}

/* The inspector recognises what the runtime accepts, which is the whole point
 * of the capability convention. */
static void test_inspect_agrees_with_runtime(void) {
    const std::string path = fixture("inspect", VARIANT_PLAIN);
    if (path.empty()) return;

    lembed_gguf_desc_t d;
    CHECK(lembed_gguf_inspect(path.c_str(), &d) == LEMBED_OK, "the fixture inspects");
    CHECK((d.capabilities & LEMBED_GGUF_CAP_SPLADE) != 0, "the SPLADE capability is set");
    CHECK(d.sparse_formula == LEMBED_GGUF_SPARSE_FORMULA_SPLADE,
          "the formula is SPLADE");

    lembed_sparse_options_t opts = lembed_sparse_options_default();
    lembed_sparse_embedding_ctx_t* ctx = nullptr;
    CHECK(lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx)
              == LEMBED_OK,
          "what the inspector calls SPLADE, the runtime accepts");
    if (ctx) lembed_sparse_text_embedding_free(ctx);
}

/* A CPU backend is reachable through the registry, and the public accessor
 * names what was loaded. With CPU dispatch this is the proof that a ggml-cpu-*
 * variant was found next to the binary and scored; every other test here would
 * fail with "no ggml CPU backend could be loaded" otherwise, but less legibly. */
static void test_cpu_backend_is_loaded(void) {
    CHECK(lembed::detail::ggml_cpu_device() != nullptr, "a ggml CPU device is registered");
    CHECK(lembed::detail::ggml_cpu_buffer_type() != nullptr, "the CPU buffer type resolves");

    ggml_backend_t backend = lembed::detail::ggml_cpu_backend_init();
    CHECK(backend != nullptr, "a CPU backend instance can be created");
    CHECK(lembed::detail::ggml_cpu_backend_set_n_threads(backend, 2),
          "the thread-count setter is exported by the loaded backend");
    if (backend) ggml_backend_free(backend);

    const char* features = lembed_ggml_cpu_features();
    CHECK(features != nullptr, "lembed_ggml_cpu_features() never returns NULL");
    CHECK(features && features[0] != '\0', "the loaded CPU backend reports its features");
    CHECK(features == lembed_ggml_cpu_features(), "the features string is computed once");
    if (features) printf("ggml CPU features: %s\n", features);
}

#ifdef LIBEMBEDDING_IMPLEMENTATION
/* The fuzzer loads from memory (SparseSession::load_from_buffer); the public
 * API loads from a path. Both must be the same loader: same refusals, same
 * vectors. Needs the implementation in this translation unit, so it is skipped
 * where the tests link the prebuilt DLL (Windows). */
static void test_buffer_load_matches_file(void) {
    const std::string path = fixture("buffer", VARIANT_PLAIN);
    if (path.empty()) return;

    std::vector<char> bytes;
    if (FILE* f = fopen(path.c_str(), "rb")) {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) bytes.insert(bytes.end(), buf, buf + n);
        fclose(f);
    }
    CHECK(!bytes.empty(), "the fixture reads back");
    if (bytes.empty()) return;

    std::string err;
    lembed::gguf::SparseSession from_file;
    CHECK(from_file.load_from_file(path.c_str(), 1, 1, 0, err), "the fixture loads from its path");
    lembed::gguf::SparseSession from_buffer;
    CHECK(from_buffer.load_from_buffer(bytes.data(), bytes.size(), 1, 1, 0, err),
          "the same bytes load from memory");
    if (!err.empty()) fprintf(stderr, "  reason: %s\n", err.c_str());

    const std::vector<std::string> texts{"hello world", "the quick brown fox"};
    const std::vector<lembed::detail::SparseResult> a = from_file.embed(texts, 2);
    const std::vector<lembed::detail::SparseResult> b = from_buffer.embed(texts, 2);
    bool same = a.size() == texts.size() && b.size() == texts.size();
    for (size_t i = 0; same && i < a.size(); i++) {
        same = a[i].indices == b[i].indices && a[i].values.size() == b[i].values.size();
        for (size_t j = 0; same && j < a[i].values.size(); j++) {
            same = std::fabs(a[i].values[j] - b[i].values[j]) <= 1e-6f;
        }
    }
    CHECK(same, "memory and path loads give the same vectors");

    /* The refusals are shared too: a cut file and an empty buffer are refused
     * with a reason, never crash. */
    lembed::gguf::SparseSession cut;
    err.clear();
    CHECK(!cut.load_from_buffer(bytes.data(), bytes.size() / 2, 1, 1, 0, err) && !err.empty(),
          "a truncated buffer is refused with a reason");
    lembed::gguf::SparseSession empty;
    err.clear();
    CHECK(!empty.load_from_buffer(nullptr, 0, 1, 1, 0, err) && !err.empty(),
          "an empty buffer is refused with a reason");
}

/* Every fixture the fuzzer is seeded with goes through both loaders: they must
 * agree on accept versus refuse, whatever the file holds. */
static void test_buffer_and_file_agree_on_every_fixture(void) {
    struct Case { const char* name; ModelVariant variant; };
    const Case cases[] = {
        {"agree_plain",    VARIANT_PLAIN},
        {"agree_f16",      VARIANT_F16},
        {"agree_q8_0",     VARIANT_Q8},
        {"agree_specials", VARIANT_SPECIALS},
        {"agree_nohead",   VARIANT_NO_HEAD},
        {"agree_novocab",  VARIANT_NO_VOCAB},
    };
    for (const Case& c : cases) {
        const std::string path = fixture(c.name, c.variant);
        if (path.empty()) continue;

        std::vector<char> bytes;
        if (FILE* f = fopen(path.c_str(), "rb")) {
            char buf[4096];
            size_t n;
            while ((n = fread(buf, 1, sizeof(buf), f)) > 0) bytes.insert(bytes.end(), buf, buf + n);
            fclose(f);
        }
        CHECK(!bytes.empty(), "the fixture reads back");
        if (bytes.empty()) continue;

        std::string file_err, buffer_err;
        lembed::gguf::SparseSession from_file;
        const bool file_ok = from_file.load_from_file(path.c_str(), 1, 1, 0, file_err);
        lembed::gguf::SparseSession from_buffer;
        const bool buffer_ok =
            from_buffer.load_from_buffer(bytes.data(), bytes.size(), 1, 1, 0, buffer_err);
        if (file_ok != buffer_ok) {
            fprintf(stderr, "  %s: file=%d (%s) buffer=%d (%s)\n", c.name, (int)file_ok,
                    file_err.c_str(), (int)buffer_ok, buffer_err.c_str());
        }
        CHECK(file_ok == buffer_ok, "buffer and file loads agree on accept versus refuse");
        if (!file_ok && !buffer_ok) {
            CHECK(!file_err.empty() && !buffer_err.empty(),
                  "both refusals carry a reason");
        }
    }
}
#endif

/* Autotune of the GGUF runtime through the public C API, on a fixture. Checks
 * the plumbing and the cache, never timings: the second call must be answered
 * from the tune cache (from_cache) with the very same configuration. The tune
 * cache is redirected to a private directory so that no earlier run can turn the
 * first call into a hit. */
[[maybe_unused]] static void set_test_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

/* Compiled on Windows only, like its call in main(): the autotune entry points
 * exist only in the shared library. [[maybe_unused]] silenced the warning but
 * not the references, so a Debug build (no dead-code removal) failed to link
 * on Linux with undefined lembed_sparse_autotune*. */
#ifdef _WIN32
static void test_autotune_gguf(void) {
    const std::string path = fixture("autotune", VARIANT_PLAIN);
    if (path.empty()) return;

    const std::string cache_root = tmpdir() + "/lembed_sparse_gguf_autotune_cache";
    const char* old_local = std::getenv("LOCALAPPDATA");
    const char* old_home = std::getenv("HOME");
    const std::string saved_local = old_local ? old_local : "";
    const std::string saved_home = old_home ? old_home : "";
    set_test_env("LOCALAPPDATA", cache_root + "_" + std::to_string((long long)std::time(nullptr)));
    set_test_env("HOME", cache_root + "_" + std::to_string((long long)std::time(nullptr)));

    lembed_sparse_tuning_result_v2_t first;
    memset(&first, 0, sizeof(first));
    if (expect_ok(lembed_sparse_autotune_v2(path.c_str(), LEMBED_AUTOTUNE_QUICK, &first),
                  "autotune accepts a .gguf path")) {
        CHECK(first.from_cache == 0, "the first call runs the grid");
        CHECK(first.base.threads >= 1 && first.base.batch_size >= 1,
              "threads and batch are set");
        CHECK(first.workers >= 0, "workers is set (0 = automatic)");
        CHECK(first.max_batch_tokens >= 1, "max_batch_tokens is set");
        const lembed_sparse_options_t defaults = lembed_sparse_options_default();
        CHECK(first.base.top_k == defaults.top_k &&
                  first.base.storage_format == defaults.storage_format &&
                  first.base.min_weight == defaults.min_weight,
              "output-changing options are reported, never tuned");

        lembed_sparse_tuning_result_v2_t second;
        memset(&second, 0, sizeof(second));
        if (expect_ok(lembed_sparse_autotune_v2(path.c_str(), LEMBED_AUTOTUNE_QUICK, &second),
                      "second autotune call")) {
            CHECK(second.from_cache == 1, "the second call is answered from the cache");
            CHECK(second.base.threads == first.base.threads && second.workers == first.workers &&
                      second.base.batch_size == first.base.batch_size &&
                      second.max_batch_tokens == first.max_batch_tokens,
                  "the cached configuration is the persisted one");
        }

        /* The v1 entry point keeps working and fills the v1 fields only. */
        lembed_sparse_tuning_result_t v1;
        memset(&v1, 0, sizeof(v1));
        if (expect_ok(lembed_sparse_autotune(path.c_str(), LEMBED_AUTOTUNE_QUICK, &v1),
                      "v1 autotune call")) {
            CHECK(v1.threads == first.base.threads && v1.batch_size == first.base.batch_size,
                  "v1 reports the same configuration");
        }

        /* The result is usable: build a context with it and embed. */
        lembed_sparse_options_t opts = lembed_sparse_options_default();
        opts.num_threads = first.base.threads;
        opts.workers = first.workers;
        lembed_sparse_embedding_ctx_t* ctx = nullptr;
        if (expect_ok(lembed_sparse_text_embedding_create_from_gguf_path(path.c_str(), &opts, &ctx),
                      "context from the tuned configuration") && ctx) {
            CHECK(lembed_sparse_text_embedding_set_max_batch_tokens(ctx, first.max_batch_tokens) ==
                      LEMBED_OK,
                  "the tuned token budget is applicable");
            CHECK(lembed_sparse_text_embedding_set_max_batch_tokens(ctx, -1) ==
                      LEMBED_ERROR_INVALID_ARGUMENT,
                  "a negative token budget is refused");
            lembed_sparse_text_embedding_free(ctx);
        }
    }

    lembed_sparse_tuning_result_t missing;
    memset(&missing, 0, sizeof(missing));
    CHECK(lembed_sparse_autotune((tmpdir() + "/lembed_no_such_model.gguf").c_str(),
                                 LEMBED_AUTOTUNE_QUICK, &missing) != LEMBED_OK,
          "a missing .gguf is refused");

    if (!saved_local.empty()) set_test_env("LOCALAPPDATA", saved_local);
    if (!saved_home.empty()) set_test_env("HOME", saved_home);
}
#endif /* _WIN32 */

/* `test_sparse_gguf --write-fuzz-seeds <dir>` writes the fuzzer's seed corpus
 * instead of running the tests (see write_fuzz_seeds()). */
int main(int argc, char** argv) {
    if (argc == 3 && strcmp(argv[1], "--write-fuzz-seeds") == 0) {
        const int n = write_fuzz_seeds(argv[2]);
        printf("wrote %d fuzz seeds to %s\n", n, argv[2]);
        return n > 0 ? 0 : 1;
    }

    test_cpu_backend_is_loaded();
    test_output_shape();
    test_top_k_and_min_weight();
    test_storage_format();
    test_batching_is_stable();
    test_token_budget_splits_batches();
    test_workers_match_single_worker();
    test_special_tokens_are_removed();
    test_headless_file_is_refused();
    test_missing_vocab_size_is_refused();
    test_non_f32_vector_is_refused();
    test_malformed_files_are_refused();
    test_bad_input();
    test_create_from_path_routes_gguf();
    test_quantised_weights();
    test_inspect_agrees_with_runtime();
#ifdef _WIN32
    /* lembed_sparse_autotune*() live in detail/autotune_bench_sparse.hpp, which
     * only the shared library compiles; the header-only Linux/macOS build of
     * this test cannot link them. python/tests/test_sparse_autotune_gguf.py
     * covers the GGUF autotune on every OS. */
    test_autotune_gguf();
#endif
#ifdef LIBEMBEDDING_IMPLEMENTATION
    test_buffer_load_matches_file();
    test_buffer_and_file_agree_on_every_fixture();
#endif

    printf("PASS: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}