---
nav_exclude: true
---

# Quantization

> **Français:** [Quantification](../quantization.html)

This page describes the quantization modes the library knows, how to pick one, what the `auto` mode does, and which tensor types the sparse GGUF runtime accepts.

**Project rule: never assume a quantized model is faster. Measure** (see [Measuring](#measuring)).

## Available modes

C enum `lembed_quantization_t` (`include/libembedding/types.h`):

| C constant | Python name | Value | Meaning |
|---|---|---|---|
| `LEMBED_QUANTIZATION_NONE` | `"none"` | 0 | FP32 weights |
| `LEMBED_QUANTIZATION_STATIC` | `"static"` | 1 | Static INT8 |
| `LEMBED_QUANTIZATION_DYNAMIC` | `"dynamic"` | 2 | Dynamic INT8 |
| `LEMBED_QUANTIZATION_AUTO` | `"auto"` | 3 | Request for automatic selection (never a state: see below) |
| `LEMBED_QUANTIZATION_FP16` | `"fp16"` | 4 | float16 weights |

`FP16` is not INT8 quantization: it halves the file and the resident set, but on a CPU without native FP16 arithmetic it converts back to FP32 to compute, so it trades throughput for size (comment in `types.h`).

The numeric values are part of the public ABI; `FP16` was appended last so as not to shift them.

## A variant is a different file

In the registry, every quantized variant is **its own entry** with its own `model_file`, for example `onnx/model_quantized.onnx` next to the FP32 file (`include/libembedding/model_registry.h`). Choosing a quantization mode therefore selects different weights, not a different session configuration.

- Each registry entry's `quantization` field tells which mode it implements. In Python, `list_text_models()` returns `ModelInfo` objects whose `quantization` attribute is `"none"`, `"static"`, `"dynamic"`, `"auto"` or `"fp16"` (`python/src/libembedding/models.py`).
- Not every model has every variant. `lembed_find_text_model_variant(model_name, quantization)` returns the entry index, or `-1` when the model has no entry in that mode; the thread-local error then names the requested mode and the modes the model does have (`model_registry.h`).
- Matching is done on the canonical registry name (`model_name`), not on an arbitrary HuggingFace repo id.

## Choosing a mode

### Python

```python
from libembedding import TextEmbedding

# Explicit mode: loads the matching registry variant
emb = TextEmbedding("BAAI/bge-small-en-v1.5", quantization="dynamic")

# Automatic selection (measure, then cache the decision)
emb = TextEmbedding("BAAI/bge-small-en-v1.5", preferred_quantization="auto")
```

(`python/src/libembedding/text_embedding.py`.)

- `quantization=`: `None` (default) keeps the model's default mode. Accepted values are the keys of `_QUANTIZATION_ENUM`: `"none"`, `"static"`, `"dynamic"`, `"auto"`, `"fp16"` (case-insensitive). Any other value raises `ValueError`. Note: the `TextEmbedding` docstring only lists `"none"`, `"static"`, `"dynamic"`.
- `preferred_quantization=`: `None` by default; accepts the same names, and `"auto"` triggers automatic selection.
- `TextEmbedding`, `TextEmbeddingPool` and `Reranker` accept `quantization=`.
- If the model has no variant for the requested mode, creation fails with `LEMBED_ERROR_MODEL_NOT_FOUND`, which is `ModelNotFoundError` in Python.

### C

The `quantization` field of `lembed_text_options_v2_t` (type `lembed_quantization_t`) is read by `lembed_text_embedding_create_v2()` (`include/libembedding/detail/text_embedding_onnx_impl.hpp`). For an explicit mode that differs from the requested entry's mode, it resolves the variant before creating the model; with no such variant it returns `LEMBED_ERROR_MODEL_NOT_FOUND`.

## What `auto` does

`lembed_quantization_auto_select()` (`include/libembedding/autotuner.h`):

1. **Candidates**: only the variants the registry actually ships for that model are considered (`NONE`, `STATIC`, `DYNAMIC`, `FP16`, at most 4). FP32 is the baseline (`detail/quantization_auto_impl.hpp`, `quant_auto_collect_variants`).
2. **Single set of weights**: if the family has only one registry entry, nothing is measured and the requested model is loaded as is.
3. **Measurement**: the first time for a (model, machine, library version) triple, the variants are benchmarked and the decision is cached; later calls read the cache. Variants whose weights are absent are **skipped, never downloaded**.
4. **Parameters**: `num_docs` is clamped to [16, 256] (0 = default 16); `dry_run = 1` measures without writing the cache.
5. **Decision rule** (`quant_auto_pick`):
   - FP32 stays unless a variant is at least **1.05x** faster (`kQuantMinGain`);
   - if dynamic INT8 cleared that bar, it remains the default choice unless another variant is at least **1.15x** faster than it (`kQuantDynamicPreference`);
   - with no usable FP32 baseline measurement, FP32 is kept.
6. **Memory**: `file_mb` is the on-disk size of the weights (including the `_data` sidecar), not the resident set: peak RSS is a per-process high-water mark and cannot be attributed to a variant measured after another one.
7. **Failure**: if the selection fails during model creation, the requested entry is kept; `auto` is an optimisation, not a reason to refuse to load.

The result (`lembed_quantization_choice_t`, `types.h`) holds the winner, the entry index to load, the `measured[4]` table (docs/s, latency in ms, `file_mb`), `from_cache` and a `reason` sentence. In Python the selected mode is stored on the object (`self._quantization`) and the reason in `self._quantization_reason`.

For the cache file and the autotune cache format, see [C API — Autotune Cache](c_api/autotune_cache.html).

## Sparse GGUF runtime: tensor types

The in-house ggml runtime for sparse GGUF (see [Sparse GGUF runtime](gguf_sparse_runtime.html)) validates every required tensor at load time (`include/libembedding/detail/gguf/gguf_weights.hpp`, `validate_tensors`):

| Rule | Detail |
|---|---|
| Accepted types | `F32`, `F16`, `Q8_0` only. Any other type is refused by name: `tensor '<name>' has type <type>; this runtime supports f32, f16 and q8_0`. |
| Vectors (1-D) | Biases and LayerNorm weights must be `F32`: `tensor '<name>' is a vector of type <type>; vectors must be f32`. Converters keep 1-D tensors F32. |
| `token_type_embd.weight` | Must be `F32` (`token_type_embd.weight is not F32`). |
| Shape | Checked against what the graph expects; otherwise `tensor '<name>' has shape [...], expected [...]`. A missing tensor gives `missing tensor '<name>'`. |

These refusals are reported as `LEMBED_ERROR_UNSUPPORTED` with the detail in `lembed_last_error()` (`detail/sparse_text_embedding_gguf_impl.hpp`). See [Troubleshooting](troubleshooting.html).

This list applies to **sparse GGUF** only. It says nothing about the quantizations accepted by the dense llama.cpp backend, which reads GGUF files through llama.cpp itself.

## Quality by variant

Retrieval quality measured on BEIR SciFact (test: 5183 documents, 300 queries), brute-force cosine, no timing. "Cosine vs FP32" is the mean cosine between a document embedding and the FP32 registry entry's embedding of the same document.

| Model | Registry entry | Quantization | nDCG@10 | MRR@10 | Recall@100 | Cosine vs FP32 |
|---|---|---|---:|---:|---:|---:|
| bge-small-en-v1.5 | Xenova/bge-small-en-v1.5 | none | 0.7127 | 0.6822 | 0.9417 | 1.00000 |
| bge-small-en-v1.5 | onnx-community/bge-small-en-v1.5-ONNX | dynamic | 0.7077 | 0.6766 | 0.9467 | 0.99831 |
| bge-small-en-v1.5 | Qdrant/bge-small-en-v1.5-onnx-Q | fp16 | 0.7127 | 0.6822 | 0.9417 | 1.00000 |
| all-MiniLM-L6-v2 | Qdrant/all-MiniLM-L6-v2-onnx | none | 0.6541 | 0.6071 | 0.9317 | 1.00000 |
| all-MiniLM-L6-v2 | Xenova/all-MiniLM-L6-v2 | dynamic | 0.6519 | 0.6077 | 0.9367 | 0.99336 |

A registry variant is a different repository, so possibly a different export of the model: the table measures the entry a user gets, not the quantizer alone. Measured on an i7-1065G7 with ONNX Runtime 1.31.0, single run (no confidence interval: differences around 0.005 over 300 queries are not significant).

Reproduce:

```powershell
python benchmarks/quantization/bench_quality.py --models BAAI/bge-small-en-v1.5 sentence-transformers/all-MiniLM-L6-v2
```

The script writes `quality_results.json` and `quality_results.md` to `benchmarks/quantization/` (option `--out`), with machine metadata.

## Reranker quality (BEIR SciFact and NFCorpus)

Same question for the rerankers: what does reranking bring over the first stage, and what do the GGUF and INT8 files cost? First stage: `BAAI/bge-small-en-v1.5` FP32 through libembedding, brute-force cosine; every reranker then reorders the same candidates. No timing in this table.

Scoring 100 candidates per query with a base-size cross-encoder takes hours per model and dataset on a laptop CPU, so each reranker reorders the **top 20** candidates, and bge-reranker-v2-m3 (568M parameters) the **top 10** only. With 10 candidates, Recall@10 cannot move: only the order inside the top 10 changes.

| Reranker | Format | Precision | Candidates | SciFact nDCG@10 | SciFact MRR@10 | SciFact Recall@10 | NFCorpus nDCG@10 | NFCorpus MRR@10 | NFCorpus Recall@10 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| first stage only (bge-small-en-v1.5) | ONNX | FP32 | | 0.7127 | 0.6822 | 0.8362 | 0.3438 | 0.5300 | 0.1620 |
| bge-reranker-base | ONNX | FP32 | 20 | 0.7218 | 0.6918 | 0.8346 | 0.3335 | 0.5429 | 0.1591 |
| bge-reranker-base | GGUF | Q4_K_M | 20 | 0.7070 | 0.6709 | 0.8354 | 0.3336 | 0.5444 | 0.1586 |
| jina-reranker-v1-turbo-en | ONNX | FP32 | 20 | 0.7329 | 0.7089 | 0.8340 | 0.3577 | 0.5746 | 0.1668 |
| jina-reranker-v1-turbo-en | ONNX | INT8 dynamic | 20 | 0.7320 | 0.7065 | 0.8373 | 0.3587 | 0.5789 | 0.1687 |
| bge-reranker-v2-m3 | GGUF | Q4_K_M | 10 | 0.7341 | 0.7079 | 0.8362 | 0.3453 | 0.5393 | 0.1620 |
| Qwen3-Reranker-0.6B | GGUF | Q4_K_M | | not supported | | | | | |

What the table says:

- **With a good first stage the gain is small.** bge-small-en-v1.5 is already strong on SciFact: jina v1 and bge-reranker-v2-m3 add about 2 nDCG points, bge-reranker-base adds 1. On NFCorpus, bge-reranker-base lowers nDCG@10 by 1 point while raising MRR@10, jina v1 raises both, and bge-reranker-v2-m3 on its top 10 stays level with the first stage.
- **ONNX FP32 matches PyTorch.** bge-reranker-base in ONNX against the sentence-transformers `CrossEncoder` on the same SciFact candidates: Spearman 1.0000 per query, same nDCG@10 (0.7218). jina v1 has no PyTorch row: its remote code no longer loads with the installed `transformers`.
- **The GGUF Q4_K_M file of bge-reranker-base loses some ranking fidelity.** Spearman against the ONNX FP32 model: 0.972 (SciFact) and 0.951 (NFCorpus). On SciFact that costs 1.5 nDCG points and puts it below the first stage; on NFCorpus the two formats end level.
- **jina v1 INT8 dynamic keeps the ranking.** Spearman 0.991 and 0.985 against FP32, nDCG@10 within 0.001.
- **Qwen3-Reranker-0.6B is refused** (`LEMBED_ERROR_UNSUPPORTED`): it is a decoder-only model and the llama.cpp reranker path only serves encoders.

#### Other bge-reranker-v2-m3 files

Three exports outside the registry, compared with the registry Q4_K_M file on SciFact (top 10). Speed: 64 fixed pairs, batch 32, one subprocess per file, median of 3 runs on a quiet machine.

| File | Format | nDCG@10 | MRR@10 | Spearman vs Q4_K_M | Pairs/s | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|
| registry (smarttasks), Q4_K_M | GGUF | 0.7341 | 0.7079 | — | 0.92 | 540 |
| gpustack, Q8_0 (Apache-2.0) | GGUF | 0.7386 | 0.7136 | 0.954 | 0.52 | 538 |
| onnx-community, INT8 dynamic | ONNX | 0.7378 | 0.7131 | 0.920 | 1.74 | 1428 |
| onnx-community, FP16 | ONNX | 0.7377 | 0.7137 | 0.925 | 0.65 | 3466 |

- The three files gain about 0.004 nDCG@10 over Q4_K_M. That is below the noise of a single run over 300 queries.
- Q8_0 is 1.8× slower than Q4_K_M for no measurable gain.
- The onnx-community INT8 file is 1.9× faster but takes 2.6× the memory, and its repository states no licence. FP16 is slower than Q4_K_M and takes 6.4× the memory.
- The registry keeps the Q4_K_M file.

Measured on an i7-1065G7 (ONNX Runtime 1.31.0, llama.cpp v1.0.0), single run: a difference around 0.005 over about 300 queries is not significant.

Reproduce (the datasets are BEIR folders, see the script header):

```powershell
python benchmarks/reranking/bench_rerank_beir.py `
    --cap onnx-jina-v1=20 onnx-jina-v1-int8=20 onnx-bge-base=20 gguf-bge-base=20 gguf-bge-v2-m3=10 `
    --torch --torch-cap 20 --torch-datasets scifact
```

The script writes `results_beir.json` and `results_beir.md` to `benchmarks/reranking/`, with machine metadata. Scores are cached per query (`--cache-dir`), so an interrupted run resumes.

## SPLADE on CPU: throughput and INT8

Sparse encoding is slow by design: for every token, SPLADE computes a score over the whole vocabulary (30,522 terms). Expect 1 to 2 documents per second on a laptop, for abstracts of about 200 words.

| `prithivida/Splade_PP_en_v1` | docs/s |
|---|---:|
| FP32, `threads=4`, `batch_size=32` | 1.52 |
| FP32, `threads=4`, `batch_size=1` | 1.57 |
| FP32, `threads=8`, `batch_size=32` | 1.53 |
| INT8 (below), `threads=4` | 3.8 |
| INT8 (below), `threads=8` | 3.3 |

- **`batch_size` and `threads` barely matter.** Keep the defaults: `threads=0` already uses the physical cores.
- **`max_length` matters**: 512 to 128 tokens is about 3× faster in FP32, but longer texts are cut.
- **INT8 is the main lever**: 2.5× faster.

This file is published in the registry as `dorel14/Splade_PP_en_v1-int8` (recipe and checks in [dorel14/splade-pp-en-v1-int8](https://github.com/dorel14/splade-pp-en-v1-int8)):

```python
from libembedding import SparseTextEmbedding

model = SparseTextEmbedding("dorel14/Splade_PP_en_v1-int8")
```

`SparseTextEmbedding` has no `quantization` option: pick INT8 by its name. To build the file yourself and load the folder:

```python
# pip install onnx onnxruntime
import shutil
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

from libembedding import SparseTextEmbedding

SparseTextEmbedding("prithivida/Splade_PP_en_v1").close()  # downloads the FP32 model
src = Path.home() / ".cache/libembedding/models--Qdrant-Splade_PP_en_v1"
dst = Path("splade-int8")
dst.mkdir(exist_ok=True)
quantize_dynamic(
    src / "model.onnx",
    dst / "model.onnx",
    weight_type=QuantType.QInt8,
    per_channel=True,
    op_types_to_quantize=["MatMul"],
)
for name in ("tokenizer.json", "config.json"):
    shutil.copy(src / name, dst)

model = SparseTextEmbedding(str(dst))
```

Quality on BEIR SciFact (300 queries, 1,000 documents, 512 tokens):

| | nDCG@10 | Recall@100 | MRR@10 | File | Peak RSS |
|---|---:|---:|---:|---:|---:|
| FP32 | 0.8110 | 0.9660 | 0.7908 | 532 MB | 917 MB |
| INT8 | 0.8136 | 0.9667 | 0.7947 | 205 MB | 603 MB |

- The scores are equal within noise. The weights do change (mean cosine 0.997 to FP32), so encode documents and queries with the same file and rebuild an existing index.
- Such a file runs one text per ONNX call, so that a vector never depends on its neighbours (since the release after 2.3.0).
- These figures come from a CPU with VNNI instructions. Without VNNI (AVX2 only), the gain is smaller and INT8 products can saturate: add `reduce_range=True` and check the quality.

Measured on 2026-12-26 on an i7-1065G7 (ONNX Runtime 1.31.0): throughput over 24 SciFact documents in a single run, quality and peak RSS with ONNX Runtime alone, one text per call.

## Measuring

A smaller quantization is not necessarily faster: it depends on the CPU, the model, the batch and the sequence length. Before choosing:

- Measure your own variants with the same method (one sub-process per configuration, warmup separate from the timed run, median over at least 10 rounds, a gap below 5% is noise): see [Benchmark methodology](benchmark_methodology.html), which also requires the metadata (machine, model, corpus, date).
- Let `auto` measure for you (above), or use the tools in [Performance Tuning](performance_tuning.html).
- Do not reuse a figure measured on another machine: the `auto` cache is keyed on a hardware fingerprint for that reason.
