---
nav_exclude: true
---

# Similarity C API

This module provides native similarity functions operating on raw float arrays.

## Reference

| Function | Returns | Description |
|----------|---------|-------------|
| `lembed_cosine_similarity(a, b, dim)` | `float` | Cosine similarity |
| `lembed_dot_product(a, b, dim)` | `float` | Dot product |
| `lembed_euclidean_distance(a, b, dim)` | `float` | Euclidean (L2) distance |
| `lembed_maxsim(q, nq, d, nd, dim, out_score)` | `lembed_status_t` | MaxSim (ColBERT) score of a query against one document |
| `lembed_maxsim_batch(q, nq, docs, offsets, num_docs, dim, out_scores)` | `lembed_status_t` | One MaxSim score per document, in input order |

## MaxSim (late interaction)

`lembed_maxsim` returns the sum, over the `nq` query vectors, of the maximum dot product with the `nd` document vectors. Matrices are row-major (`dim` floats per row); L2-normalised inputs give the cosine MaxSim. `nq == 0` or `nd == 0` gives a score of 0. No state, re-entrant. Portable C kernel that compilers auto-vectorise: one temporary copy of the query is allocated and freed within the call (a scalar loop with the same results is used if that allocation fails). Deterministic accumulation order.

On x86-64 an AVX2 kernel is selected **at run time** (CPUID: AVX2, plus OS support for the YMM state through OSXSAVE and `xgetbv`), even in binaries built without AVX2. It uses separate multiplies and adds (no FMA) in the same order as the portable kernel, so scores are **bit-identical** (the final sum is evaluated in strict order, including under MSVC `/fp:fast`; compared with earlier Windows DLL versions, scores may differ in the last bit, up to 3e-7 relative). This also holds when the consumer builds with FMA in the baseline (`-mfma`, `-march=native`, `x86-64-v3`): the MaxSim kernels turn floating-point contraction off locally. The one exception is Clang with `-ffp-contract=fast`, which ignores that pragma, so the last bit may differ there. Measured on an i7-1065G7 (Windows, MSVC Release, 1000 documents, 32 query vectors, median of 5 interleaved rounds, noisy machine): 2.0x to 3.1x on `lembed_maxsim_batch` depending on `dim` (96, 128) and document length (30 and 234 vectors), i.e. 1.6x to 2.0x the throughput of the numpy reference. Setting `LIBEMBEDDING_MAXSIM_SCALAR=1` in the environment (read on the first call) forces the portable kernel. On other architectures (including aarch64, where NEON is baseline) only the portable kernel is used: nothing was measured on ARM.

An **AVX-512F** kernel (CPUID.7.0:EBX bit 16, plus OS support for the opmask and ZMM state: `xgetbv` bits 1, 2, 5, 6, 7) is preferred over AVX2 when available. Same operations in the same order, still no FMA, so scores are bit-identical; it processes four document rows at a time. Measured on an i7-1065G7 (which has a single 512-bit unit, so the gain is bounded; server CPUs with two units may do better, not measured): +6% to +15% over AVX2 in a single-process micro-benchmark, documents out of cache (median of 41 interleaved rounds, 5 shapes); end to end through Python the median ranges from -1% to +16% with ±50% round-to-round noise, so treat it as indicative. Setting `LIBEMBEDDING_MAXSIM_ISA=scalar|avx2|avx512` in the environment (read on the first call, like `LIBEMBEDDING_MAXSIM_SCALAR`) caps the kernel at that level, never above what the CPU supports; any other value is ignored. `LIBEMBEDDING_MAXSIM_SCALAR=1` wins over `LIBEMBEDDING_MAXSIM_ISA`.

`lembed_maxsim_batch` scores one query against several concatenated documents: document `i` is rows `offsets[i]` to `offsets[i+1]-1` of `docs` (`offsets` has `num_docs + 1` entries, `offsets[0] == 0`, non-decreasing). No sorting, no top-K, no index. Returns `LEMBED_ERROR_INVALID_ARGUMENT` for a NULL output pointer, NULL `q`/`d` with a non-zero count, a negative count, `dim <= 0` or invalid offsets.

```c
float score;
lembed_status_t st = lembed_maxsim(q, nq, d, nd, dim, &score);
```

## Example

```c
#include <libembedding/similarity.h>
#include <stdio.h>

float a[] = {0.1f, 0.2f, 0.3f};
float b[] = {0.4f, 0.5f, 0.6f};
int dim = 3;

float sim = lembed_cosine_similarity(a, b, dim);
float dp  = lembed_dot_product(a, b, dim);
float dist = lembed_euclidean_distance(a, b, dim);

printf("Cosine: %f\n", sim);
printf("Dot product: %f\n", dp);
printf("Euclidean: %f\n", dist);
```

## See also

- [Python API Reference](../api_reference.html) — Python API overview
- [Similarity Functions](similarity.html) — Python version
