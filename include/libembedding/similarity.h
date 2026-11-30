/*
 * libembedding - similarity.h
 * Native similarity functions: cosine, dot product, euclidean distance
 *
 * Auteur: David Orel
 * Version: 1.17.4
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_SIMILARITY_H
#define LIBEMBEDDING_SIMILARITY_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Compute cosine similarity between two vectors.
 * cosine = dot(a,b) / (||a|| * ||b||)
 * Returns 0.0 if either vector has zero magnitude. */
float lembed_cosine_similarity(const float* a, const float* b, int dim);

/* Compute dot product of two vectors. */
float lembed_dot_product(const float* a, const float* b, int dim);

/* Compute euclidean (L2) distance between two vectors. */
float lembed_euclidean_distance(const float* a, const float* b, int dim);

/**
 * MaxSim late-interaction score (ColBERT): the sum, over the nq query vectors,
 * of the maximum dot product with any of the nd document vectors.
 *
 * Vectors are row-major, `dim` floats each. L2-normalised inputs give the
 * cosine MaxSim. nq == 0 or nd == 0 gives *out_score = 0. No state,
 * re-entrant. Portable C kernel that auto-vectorises, plus AVX2 and AVX-512F
 * kernels chosen at run time on x86-64 (bit-identical results, no FMA;
 * LIBEMBEDDING_MAXSIM_SCALAR=1 forces the portable kernel, and
 * LIBEMBEDDING_MAXSIM_ISA=scalar|avx2|avx512 caps the kernel level, both read
 * once on the first call, for A/B runs and tests); one
 * temporary copy of the query is allocated and freed within the call (a
 * scalar loop with the same results is used if that allocation fails).
 * Deterministic accumulation order.
 *
 * @param q          nq x dim query matrix (may be NULL when nq == 0)
 * @param nq         number of query vectors (>= 0)
 * @param d          nd x dim document matrix (may be NULL when nd == 0)
 * @param nd         number of document vectors (>= 0)
 * @param dim        vector dimension (> 0)
 * @param out_score  receives the score (must not be NULL)
 * @return LEMBED_OK, or LEMBED_ERROR_INVALID_ARGUMENT (NULL out pointer, NULL
 *         q/d with a non-zero count, negative count, dim <= 0); details via
 *         lembed_last_error().
 */
lembed_status_t lembed_maxsim(const float* q, int nq, const float* d, int nd,
                              int dim, float* out_score);

/**
 * MaxSim of one query against several documents: one score per document, in
 * input order (no sorting, no top-K, no index).
 *
 * Document i is rows offsets[i] .. offsets[i+1]-1 of `docs`; `offsets` has
 * num_docs + 1 entries, offsets[0] == 0, non-decreasing.
 *
 * @param q           nq x dim query matrix (may be NULL when nq == 0)
 * @param nq          number of query vectors (>= 0)
 * @param docs        concatenated document rows (may be NULL when offsets[num_docs] == 0)
 * @param offsets     num_docs + 1 row offsets
 * @param num_docs    number of documents (>= 0)
 * @param dim         vector dimension (> 0)
 * @param out_scores  caller-allocated, num_docs floats
 * @return LEMBED_OK, or LEMBED_ERROR_INVALID_ARGUMENT (NULL out pointer or
 *         offsets, negative count, dim <= 0, offsets[0] != 0, decreasing
 *         offsets, a document longer than INT_MAX rows, NULL q/docs with a
 *         non-zero count).
 */
lembed_status_t lembed_maxsim_batch(const float* q, int nq, const float* docs,
                                    const int64_t* offsets, int num_docs,
                                    int dim, float* out_scores);

#ifdef __cplusplus
}
#endif

/* ---- Implementation ---- */
#ifdef LIBEMBEDDING_IMPLEMENTATION
#ifndef LIBEMBEDDING_SIMILARITY_IMPL
#define LIBEMBEDDING_SIMILARITY_IMPL

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* x86-64 only: runtime-dispatched AVX2 MaxSim kernel (see below). Other
 * targets keep the portable kernel; on aarch64 NEON is baseline and is left to
 * the compiler's auto-vectoriser (no NEON intrinsics, no ARM hardware to
 * validate them on). */
#if defined(__x86_64__) || defined(_M_X64)
#define LEMBED__MAXSIM_X86 1
#if defined(__cplusplus)
#include <atomic>
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
#endif
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

float lembed_cosine_similarity(const float* a, const float* b, int dim) {
    if (!a || !b || dim <= 0) return 0.0f;
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (int i = 0; i < dim; i++) {
        dot    += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    if (norm_a == 0.0f || norm_b == 0.0f) return 0.0f;
    return dot / (sqrtf(norm_a) * sqrtf(norm_b));
}

float lembed_dot_product(const float* a, const float* b, int dim) {
    if (!a || !b || dim <= 0) return 0.0f;
    float dot = 0.0f;
    for (int i = 0; i < dim; i++) {
        dot += a[i] * b[i];
    }
    return dot;
}

float lembed_euclidean_distance(const float* a, const float* b, int dim) {
    if (!a || !b || dim <= 0) return 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

static lembed_status_t lembed__maxsim_invalid(const char* msg) {
#ifdef __cplusplus
    lembed::detail::set_error(msg);
#else
    lembed__set_error(msg);
#endif
    return LEMBED_ERROR_INVALID_ARGUMENT;
}

/*
 * MaxSim kernel. The query is repacked once per call in tiles of
 * LEMBED__MAXSIM_TILE rows, transposed (tile[k][lane]). For one document row the
 * dot products of a whole tile are then built together:
 *     acc[lane] += tile[k][lane] * d[k]      (k = 0 .. dim - 1)
 * Each lane keeps its own running sum, so there is no horizontal reduction and
 * the loop over lanes vectorises without fast-math (4 AVX2 registers of
 * accumulators for 32 lanes). Every lane sums its terms in the same order as a
 * plain scalar dot product, so results are deterministic and match the scalar
 * loop up to float contraction (FMA). Padding lanes of a partial tile are zero
 * and ignored.
 */
#define LEMBED__MAXSIM_TILE 32

/* Packed query size in floats, or 0 if it does not fit in size_t. */
static size_t lembed__maxsim_packed_floats(int nq, int dim) {
    size_t tiles = ((size_t)nq + LEMBED__MAXSIM_TILE - 1) / LEMBED__MAXSIM_TILE;
    size_t row = (size_t)dim * LEMBED__MAXSIM_TILE;
    if (tiles > ((size_t)-1) / sizeof(float) / row) return 0;
    return tiles * row;
}

/* Transposed, zero-padded copy of the query (nq >= 1); NULL on allocation failure. */
static float* lembed__maxsim_pack(const float* q, int nq, int dim) {
    size_t n = lembed__maxsim_packed_floats(nq, dim);
    float* packed = n ? (float*)malloc(n * sizeof(float)) : NULL;
    if (!packed) return NULL;
    for (int i0 = 0; i0 < nq; i0 += LEMBED__MAXSIM_TILE) {
        int m = nq - i0 < LEMBED__MAXSIM_TILE ? nq - i0 : LEMBED__MAXSIM_TILE;
        float* tile = packed + (size_t)(i0 / LEMBED__MAXSIM_TILE) * (size_t)dim * LEMBED__MAXSIM_TILE;
        for (int k = 0; k < dim; k++) {
            for (int l = 0; l < LEMBED__MAXSIM_TILE; l++) {
                tile[(size_t)k * LEMBED__MAXSIM_TILE + l] =
                    l < m ? q[(size_t)(i0 + l) * (size_t)dim + (size_t)k] : 0.0f;
            }
        }
    }
    return packed;
}

/* MSVC /fp:fast (used for the Release DLL) lets the compiler reassociate the
 * final sum over lanes and over queries, which makes the score depend on the
 * code generator. The kernels below keep strict IEEE evaluation order so that
 * the portable and AVX2 kernels, and a plain scalar loop, agree to the bit.
 * Popped after lembed__maxsim_core_plain.
 *
 * GCC and Clang may also contract `acc += q * d` into an FMA when FMA is part
 * of the baseline (-mfma, -march=native, or a distribution default such as
 * x86-64-v3), which changes the last bit. GCC gets fp-contract=off for this
 * block (push/pop, so the consumer's own code is untouched); Clang gets
 * `#pragma clang fp contract(off)` at the top of each kernel
 * (LEMBED__MAXSIM_NO_CONTRACT). */
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#define LEMBED__MAXSIM_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define LEMBED__MAXSIM_NO_CONTRACT
#endif

/* Dot products of one document row against every lane of a packed tile. */
static void lembed__maxsim_tile_dots(const float* tile, const float* dj, int dim, float* acc) {
    LEMBED__MAXSIM_NO_CONTRACT
    for (int l = 0; l < LEMBED__MAXSIM_TILE; l++) acc[l] = 0.0f;
    for (int k = 0; k < dim; k++) {
        const float dv = dj[k];
        const float* qk = tile + (size_t)k * LEMBED__MAXSIM_TILE;
        for (int l = 0; l < LEMBED__MAXSIM_TILE; l++) acc[l] += qk[l] * dv;
    }
}

#ifdef LEMBED__MAXSIM_X86
/*
 * AVX2 path, selected at run time (the published binaries are built without
 * AVX2, LIBEMBEDDING_ARCH_AVX2=OFF, so the portable kernel runs at SSE2 width
 * there). Requirements: CPUID.7.0:EBX bit 5 (AVX2) and OS support for YMM
 * state (CPUID.1:ECX OSXSAVE bit 27 and AVX bit 28, XCR0 bits 1 and 2).
 *
 * Same arithmetic as the portable kernel, lane for lane: separate 8-wide
 * multiply then add (never _mm256_fmadd_ps, and no contraction, see
 * LEMBED__MAXSIM_NO_CONTRACT above),
 * k ascending, and `_mm256_max_ps(acc, best)` which is exactly
 * `acc > best ? acc : best`. Results are therefore bit-identical to the
 * portable kernel. The only difference is speed: two document rows are
 * processed together (8 independent accumulator chains) to hide the add latency.
 *
 * LIBEMBEDDING_MAXSIM_SCALAR=1 in the environment forces the portable kernel
 * (A/B measurements, tests); read once, on the first call.
 */
/* Highest kernel the CPU and the OS support: 0 portable, 1 AVX2, 2 AVX-512
 * (AVX512F only, see the AVX-512 section below). */
#define LEMBED__MAXSIM_ISA_PORTABLE 0
#define LEMBED__MAXSIM_ISA_AVX2 1
#define LEMBED__MAXSIM_ISA_AVX512 2

static int lembed__maxsim_cpu_isa(void) {
    unsigned int ecx1, ebx7, xcr0;
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return 0;
    __cpuid(r, 1);
    ecx1 = (unsigned int)r[2];
    if (!(ecx1 & (1u << 27)) || !(ecx1 & (1u << 28))) return 0;
    xcr0 = (unsigned int)_xgetbv(0);
    if ((xcr0 & 6u) != 6u) return 0;
    __cpuidex(r, 7, 0);
    ebx7 = (unsigned int)r[1];
#else
    unsigned int eax, ebx, ecx, edx, lo, hi;
    if (__get_cpuid_max(0, 0) < 7) return 0;
    __cpuid(1, eax, ebx, ecx, edx);
    ecx1 = ecx;
    if (!(ecx1 & (1u << 27)) || !(ecx1 & (1u << 28))) return 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    (void)hi;
    xcr0 = lo;
    if ((xcr0 & 6u) != 6u) return 0;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    ebx7 = ebx;
#endif
    if (!((ebx7 >> 5) & 1u)) return LEMBED__MAXSIM_ISA_PORTABLE;
    /* AVX-512F: CPUID.7.0:EBX bit 16, and the OS must save opmask and ZMM
     * state too (XCR0 bits 5, 6, 7 on top of bits 1 and 2). */
    if (((ebx7 >> 16) & 1u) && (xcr0 & 0xE6u) == 0xE6u) return LEMBED__MAXSIM_ISA_AVX512;
    return LEMBED__MAXSIM_ISA_AVX2;
}

/* Kernel level used: 0 portable, 1 AVX2, 2 AVX-512. The detection is cached in
 * a relaxed atomic: concurrent first calls may each run the (idempotent)
 * detection and store the same value, with no data race. std::atomic when
 * compiled as C++ (how the library is built), C11 _Atomic when compiled as C,
 * plain int on a C compiler without atomics (single-threaded first call
 * assumed there).
 *
 * Environment (read once, on the first call, for A/B runs and tests):
 * LIBEMBEDDING_MAXSIM_SCALAR=1 forces the portable kernel and wins over
 * everything else; LIBEMBEDDING_MAXSIM_ISA=scalar|avx2|avx512 caps the kernel
 * at that level (never above what the CPU supports; any other value is
 * ignored, the best supported kernel is used). */
static int lembed__maxsim_isa(void) {
#if defined(__cplusplus)
    static std::atomic<int> state(-1);
#define LEMBED__MAXSIM_LOAD() state.load(std::memory_order_relaxed)
#define LEMBED__MAXSIM_STORE(v) state.store((v), std::memory_order_relaxed)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_ATOMICS__)
    static _Atomic int state = -1;
#define LEMBED__MAXSIM_LOAD() atomic_load_explicit(&state, memory_order_relaxed)
#define LEMBED__MAXSIM_STORE(v) atomic_store_explicit(&state, (v), memory_order_relaxed)
#else
    static int state = -1;
#define LEMBED__MAXSIM_LOAD() state
#define LEMBED__MAXSIM_STORE(v) (state = (v))
#endif
    int s = LEMBED__MAXSIM_LOAD();
    if (s < 0) {
        const char* env = getenv("LIBEMBEDDING_MAXSIM_SCALAR");
        if (env && strcmp(env, "1") == 0) {
            s = LEMBED__MAXSIM_ISA_PORTABLE;
        } else {
            int cap = LEMBED__MAXSIM_ISA_AVX512;
            const char* isa = getenv("LIBEMBEDDING_MAXSIM_ISA");
            if (isa && strcmp(isa, "scalar") == 0) cap = LEMBED__MAXSIM_ISA_PORTABLE;
            else if (isa && strcmp(isa, "avx2") == 0) cap = LEMBED__MAXSIM_ISA_AVX2;
            s = lembed__maxsim_cpu_isa();
            if (s > cap) s = cap;
        }
        LEMBED__MAXSIM_STORE(s);
    }
#undef LEMBED__MAXSIM_LOAD
#undef LEMBED__MAXSIM_STORE
    return s;
}

/* "avx2" only. Adding "no-fma" breaks the build when FMA is in the baseline
 * (GCC 15 on ubuntu-26.04, -march=native): the intrinsics then carry FMA and
 * GCC refuses to inline them into a no-fma function ("target specific option
 * mismatch"). Contraction is disabled by LEMBED__MAXSIM_NO_CONTRACT instead. */
#if defined(__GNUC__) || defined(__clang__)
#define LEMBED__MAXSIM_AVX2_FN __attribute__((target("avx2")))
#else
#define LEMBED__MAXSIM_AVX2_FN
#endif

/* Dot products of one document row against the 32 lanes of a tile. */
static LEMBED__MAXSIM_AVX2_FN void lembed__maxsim_tile_dots_avx2(const float* tile, const float* dj,
                                                                int dim, float* acc) {
    LEMBED__MAXSIM_NO_CONTRACT
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (int k = 0; k < dim; k++) {
        const __m256 dv = _mm256_set1_ps(dj[k]);
        const float* qk = tile + (size_t)k * LEMBED__MAXSIM_TILE;
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(qk), dv));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(qk + 8), dv));
        a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_loadu_ps(qk + 16), dv));
        a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_loadu_ps(qk + 24), dv));
    }
    _mm256_storeu_ps(acc, a0);
    _mm256_storeu_ps(acc + 8, a1);
    _mm256_storeu_ps(acc + 16, a2);
    _mm256_storeu_ps(acc + 24, a3);
}

static LEMBED__MAXSIM_AVX2_FN float lembed__maxsim_core_avx2(const float* packed, int nq, const float* d,
                                                            int nd, int dim) {
    LEMBED__MAXSIM_NO_CONTRACT
    float total = 0.0f;
    for (int i0 = 0; i0 < nq; i0 += LEMBED__MAXSIM_TILE) {
        int m = nq - i0 < LEMBED__MAXSIM_TILE ? nq - i0 : LEMBED__MAXSIM_TILE;
        const float* tile = packed + (size_t)(i0 / LEMBED__MAXSIM_TILE) * (size_t)dim * LEMBED__MAXSIM_TILE;
        float best[LEMBED__MAXSIM_TILE];
        float acc[LEMBED__MAXSIM_TILE];
        lembed__maxsim_tile_dots_avx2(tile, d, dim, best);
        __m256 b0 = _mm256_loadu_ps(best), b1 = _mm256_loadu_ps(best + 8);
        __m256 b2 = _mm256_loadu_ps(best + 16), b3 = _mm256_loadu_ps(best + 24);
        int j = 1;
        for (; j + 1 < nd; j += 2) {
            const float* dj = d + (size_t)j * (size_t)dim;
            const float* dn = dj + dim;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            __m256 c0 = a0, c1 = a0, c2 = a0, c3 = a0;
            for (int k = 0; k < dim; k++) {
                const __m256 dv = _mm256_set1_ps(dj[k]);
                const __m256 dw = _mm256_set1_ps(dn[k]);
                const float* qk = tile + (size_t)k * LEMBED__MAXSIM_TILE;
                const __m256 q0 = _mm256_loadu_ps(qk), q1 = _mm256_loadu_ps(qk + 8);
                const __m256 q2 = _mm256_loadu_ps(qk + 16), q3 = _mm256_loadu_ps(qk + 24);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(q0, dv));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(q1, dv));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(q2, dv));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(q3, dv));
                c0 = _mm256_add_ps(c0, _mm256_mul_ps(q0, dw));
                c1 = _mm256_add_ps(c1, _mm256_mul_ps(q1, dw));
                c2 = _mm256_add_ps(c2, _mm256_mul_ps(q2, dw));
                c3 = _mm256_add_ps(c3, _mm256_mul_ps(q3, dw));
            }
            /* Row j first, then row j + 1: same order as the scalar loop. */
            b0 = _mm256_max_ps(a0, b0); b1 = _mm256_max_ps(a1, b1);
            b2 = _mm256_max_ps(a2, b2); b3 = _mm256_max_ps(a3, b3);
            b0 = _mm256_max_ps(c0, b0); b1 = _mm256_max_ps(c1, b1);
            b2 = _mm256_max_ps(c2, b2); b3 = _mm256_max_ps(c3, b3);
        }
        if (j < nd) {
            lembed__maxsim_tile_dots_avx2(tile, d + (size_t)j * (size_t)dim, dim, acc);
            b0 = _mm256_max_ps(_mm256_loadu_ps(acc), b0);
            b1 = _mm256_max_ps(_mm256_loadu_ps(acc + 8), b1);
            b2 = _mm256_max_ps(_mm256_loadu_ps(acc + 16), b2);
            b3 = _mm256_max_ps(_mm256_loadu_ps(acc + 24), b3);
        }
        _mm256_storeu_ps(best, b0);
        _mm256_storeu_ps(best + 8, b1);
        _mm256_storeu_ps(best + 16, b2);
        _mm256_storeu_ps(best + 24, b3);
        for (int l = 0; l < m; l++) total += best[l];
    }
    return total;
}

/*
 * AVX-512 path (AVX512F only: no VNNI, no BF16, no FMA). A 32-lane tile is two
 * ZMM registers. Same arithmetic as the AVX2 kernel, lane for lane: separate
 * multiply then add (never _mm512_fmadd_ps), k ascending, and
 * `_mm512_max_ps(acc, best)` (acc > best ? acc : best), rows in ascending
 * order, so the score is bit-identical to the portable kernel. Four document
 * rows are processed together (8 independent accumulator chains) because the
 * add latency, not the load bandwidth, bounds the loop.
 */
#if defined(__GNUC__) || defined(__clang__)
#define LEMBED__MAXSIM_AVX512_FN __attribute__((target("avx512f")))
#else
#define LEMBED__MAXSIM_AVX512_FN
#endif

static LEMBED__MAXSIM_AVX512_FN float lembed__maxsim_core_avx512(const float* packed, int nq, const float* d,
                                                                int nd, int dim) {
    LEMBED__MAXSIM_NO_CONTRACT
    float total = 0.0f;
    for (int i0 = 0; i0 < nq; i0 += LEMBED__MAXSIM_TILE) {
        int m = nq - i0 < LEMBED__MAXSIM_TILE ? nq - i0 : LEMBED__MAXSIM_TILE;
        const float* tile = packed + (size_t)(i0 / LEMBED__MAXSIM_TILE) * (size_t)dim * LEMBED__MAXSIM_TILE;
        float best[LEMBED__MAXSIM_TILE];
        __m512 b0 = _mm512_setzero_ps(), b1 = b0;
        int j = 0;
        for (; j + 3 < nd; j += 4) {
            const float* d0 = d + (size_t)j * (size_t)dim;
            const float* d1 = d0 + dim;
            const float* d2 = d1 + dim;
            const float* d3 = d2 + dim;
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, c0 = a0, c1 = a0;
            __m512 e0 = a0, e1 = a0, f0 = a0, f1 = a0;
            for (int k = 0; k < dim; k++) {
                const float* qk = tile + (size_t)k * LEMBED__MAXSIM_TILE;
                const __m512 q0 = _mm512_loadu_ps(qk), q1 = _mm512_loadu_ps(qk + 16);
                const __m512 v0 = _mm512_set1_ps(d0[k]), v1 = _mm512_set1_ps(d1[k]);
                const __m512 v2 = _mm512_set1_ps(d2[k]), v3 = _mm512_set1_ps(d3[k]);
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(q0, v0));
                a1 = _mm512_add_ps(a1, _mm512_mul_ps(q1, v0));
                c0 = _mm512_add_ps(c0, _mm512_mul_ps(q0, v1));
                c1 = _mm512_add_ps(c1, _mm512_mul_ps(q1, v1));
                e0 = _mm512_add_ps(e0, _mm512_mul_ps(q0, v2));
                e1 = _mm512_add_ps(e1, _mm512_mul_ps(q1, v2));
                f0 = _mm512_add_ps(f0, _mm512_mul_ps(q0, v3));
                f1 = _mm512_add_ps(f1, _mm512_mul_ps(q1, v3));
            }
            /* Row j first (it initialises best), then j + 1 .. j + 3: scalar-loop order. */
            if (j == 0) { b0 = a0; b1 = a1; }
            else { b0 = _mm512_max_ps(a0, b0); b1 = _mm512_max_ps(a1, b1); }
            b0 = _mm512_max_ps(c0, b0); b1 = _mm512_max_ps(c1, b1);
            b0 = _mm512_max_ps(e0, b0); b1 = _mm512_max_ps(e1, b1);
            b0 = _mm512_max_ps(f0, b0); b1 = _mm512_max_ps(f1, b1);
        }
        for (; j < nd; j++) {
            const float* dj = d + (size_t)j * (size_t)dim;
            __m512 a0 = _mm512_setzero_ps(), a1 = a0;
            for (int k = 0; k < dim; k++) {
                const float* qk = tile + (size_t)k * LEMBED__MAXSIM_TILE;
                const __m512 v = _mm512_set1_ps(dj[k]);
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(_mm512_loadu_ps(qk), v));
                a1 = _mm512_add_ps(a1, _mm512_mul_ps(_mm512_loadu_ps(qk + 16), v));
            }
            if (j == 0) { b0 = a0; b1 = a1; }
            else { b0 = _mm512_max_ps(a0, b0); b1 = _mm512_max_ps(a1, b1); }
        }
        _mm512_storeu_ps(best, b0);
        _mm512_storeu_ps(best + 16, b1);
        for (int l = 0; l < m; l++) total += best[l];
    }
    return total;
}
#endif /* LEMBED__MAXSIM_X86 */

/* Score of one document (nd >= 1 rows) against a packed query (nq >= 1 rows); inputs already validated. */
static float lembed__maxsim_core(const float* packed, int nq, const float* d, int nd, int dim) {
#ifdef LEMBED__MAXSIM_X86
    const int isa = lembed__maxsim_isa();
    if (isa >= LEMBED__MAXSIM_ISA_AVX512) return lembed__maxsim_core_avx512(packed, nq, d, nd, dim);
    if (isa >= LEMBED__MAXSIM_ISA_AVX2) return lembed__maxsim_core_avx2(packed, nq, d, nd, dim);
#endif
    float total = 0.0f;
    for (int i0 = 0; i0 < nq; i0 += LEMBED__MAXSIM_TILE) {
        int m = nq - i0 < LEMBED__MAXSIM_TILE ? nq - i0 : LEMBED__MAXSIM_TILE;
        const float* tile = packed + (size_t)(i0 / LEMBED__MAXSIM_TILE) * (size_t)dim * LEMBED__MAXSIM_TILE;
        float best[LEMBED__MAXSIM_TILE];
        float acc[LEMBED__MAXSIM_TILE];
        lembed__maxsim_tile_dots(tile, d, dim, best);
        for (int j = 1; j < nd; j++) {
            lembed__maxsim_tile_dots(tile, d + (size_t)j * (size_t)dim, dim, acc);
            for (int l = 0; l < LEMBED__MAXSIM_TILE; l++) best[l] = acc[l] > best[l] ? acc[l] : best[l];
        }
        for (int l = 0; l < m; l++) total += best[l];
    }
    return total;
}

/* Allocation-free fallback with the same results, used when the packed copy
 * cannot be allocated. */
static float lembed__maxsim_core_plain(const float* q, int nq, const float* d, int nd, int dim) {
    LEMBED__MAXSIM_NO_CONTRACT
    float total = 0.0f;
    for (int i = 0; i < nq; i++) {
        const float* qi = q + (size_t)i * (size_t)dim;
        float best = 0.0f;
        for (int j = 0; j < nd; j++) {
            const float* dj = d + (size_t)j * (size_t)dim;
            float dot = 0.0f;
            for (int k = 0; k < dim; k++) dot += qi[k] * dj[k];
            if (j == 0 || dot > best) best = dot;
        }
        total += best;
    }
    return total;
}

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#undef LEMBED__MAXSIM_NO_CONTRACT

lembed_status_t lembed_maxsim(const float* q, int nq, const float* d, int nd,
                              int dim, float* out_score) {
    if (!out_score) return lembed__maxsim_invalid("lembed_maxsim: out_score is NULL");
    if (nq < 0 || nd < 0) return lembed__maxsim_invalid("lembed_maxsim: negative vector count");
    if (dim <= 0) return lembed__maxsim_invalid("lembed_maxsim: dim must be > 0");
    if ((nq > 0 && !q) || (nd > 0 && !d))
        return lembed__maxsim_invalid("lembed_maxsim: NULL matrix with a non-zero count");
    if (nq == 0 || nd == 0) {
        *out_score = 0.0f;
        return LEMBED_OK;
    }
    float* packed = lembed__maxsim_pack(q, nq, dim);
    if (packed) {
        *out_score = lembed__maxsim_core(packed, nq, d, nd, dim);
        free(packed);
    } else {
        *out_score = lembed__maxsim_core_plain(q, nq, d, nd, dim);
    }
    return LEMBED_OK;
}

lembed_status_t lembed_maxsim_batch(const float* q, int nq, const float* docs,
                                    const int64_t* offsets, int num_docs,
                                    int dim, float* out_scores) {
    if (!offsets || !out_scores)
        return lembed__maxsim_invalid("lembed_maxsim_batch: offsets or out_scores is NULL");
    if (nq < 0 || num_docs < 0)
        return lembed__maxsim_invalid("lembed_maxsim_batch: negative count");
    if (dim <= 0) return lembed__maxsim_invalid("lembed_maxsim_batch: dim must be > 0");
    if (offsets[0] != 0)
        return lembed__maxsim_invalid("lembed_maxsim_batch: offsets[0] must be 0");
    for (int i = 0; i < num_docs; i++) {
        if (offsets[i + 1] < offsets[i])
            return lembed__maxsim_invalid("lembed_maxsim_batch: offsets must be non-decreasing");
        if (offsets[i + 1] - offsets[i] > 2147483647LL)
            return lembed__maxsim_invalid("lembed_maxsim_batch: document has too many rows");
    }
    if (nq > 0 && !q)
        return lembed__maxsim_invalid("lembed_maxsim_batch: q is NULL with a non-zero count");
    if (offsets[num_docs] > 0 && !docs)
        return lembed__maxsim_invalid("lembed_maxsim_batch: docs is NULL with a non-zero row count");
    float* packed = (nq > 0 && num_docs > 0) ? lembed__maxsim_pack(q, nq, dim) : NULL;
    for (int i = 0; i < num_docs; i++) {
        int nd = (int)(offsets[i + 1] - offsets[i]);
        if (nq == 0 || nd == 0) {
            out_scores[i] = 0.0f;
            continue;
        }
        const float* doc = docs + (size_t)offsets[i] * (size_t)dim;
        out_scores[i] = packed ? lembed__maxsim_core(packed, nq, doc, nd, dim)
                               : lembed__maxsim_core_plain(q, nq, doc, nd, dim);
    }
    free(packed);
    return LEMBED_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* LIBEMBEDDING_SIMILARITY_IMPL */
#endif /* LIBEMBEDDING_IMPLEMENTATION */

#endif /* LIBEMBEDDING_SIMILARITY_H */




