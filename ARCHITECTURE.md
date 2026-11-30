# Architecture

A map of libembedding-ng for a new contributor. It links to the detailed pages
instead of copying them. When this page and the code disagree, the code wins.
Repository rules (build, style, commits) are in [AGENTS.md](AGENTS.md) and
[CONTRIBUTING.md](CONTRIBUTING.md).

## Layout

| Path | Content |
|---|---|
| `include/libembedding/*.h` | Public C API, one header per module (`text_embedding.h`, `sparse_text_embedding.h`, `image_embedding.h`, `reranker.h`, `multivector_embedding.h`, `similarity.h`, `embedding_cache.h`, `autotuner.h`, ...). `libembedding.h` is the umbrella header. |
| `include/libembedding/detail/` | Internal C++17 implementations, include-only, compiled when `LIBEMBEDDING_IMPLEMENTATION` is defined. Namespace `lembed::detail`. `detail/gguf/` holds the in-house GGUF runtime. |
| `include/libembedding/cpp/` | Public C++ wrappers (providers, models, `EmbeddingPool`). |
| `python/src/libembedding/` | Python package (PyPI `libembedding-ng`, import `libembedding`). cffi binding in `_binding.py`, declarations in `_cdefs.h`. |
| `tests/` | C++ unit and integration tests, fuzz harnesses in `tests/fuzz/`. Python tests are in `python/tests/`. |
| `benchmarks/` | C++ and Python benchmarks, including the competitive, multivector and concurrency harnesses. |
| `docs/` | GitHub Pages site, French at the root and English in `docs/en/`. `docs/adr/` holds the decision records. `docs/archive/` holds retired pages. |
| `third_party/` | Vendored dependencies: pruned llama.cpp/ggml snapshot, ONNX Runtime (Windows), cJSON, stb, curl headers. See `third_party/README.md`. |

## Dual distribution

- **Linux and macOS**: header-only INTERFACE target. Exactly one `.cpp` in the user's
  project defines `LIBEMBEDDING_IMPLEMENTATION` before including the headers.
- **Windows**: a shared library (`libembedding.dll`) built by CMake with
  `LIBEMBEDDING_BUILD_SHARED`. Exported symbols are listed in `libembedding.def`.
- **Python wheels**: the wheel carries the compiled library and its runtime
  dependencies (a single copy of ONNX Runtime, ggml modules, libcurl where applicable).
  Seven wheels are published per release; see [platforms](docs/en/platforms.md).

Any change to the public C API must also be made in `python/src/libembedding/_cdefs.h`
and `libembedding.def`, or the Python side fails at load time.

## Backend selection

The backend is chosen by the model entry point, not by a flag
([ADR-001](docs/adr/ADR-001-routing-by-extension.md), [model routing](docs/en/model_routing.md)):
a `.gguf` path goes to llama.cpp; a `.onnx` path, a Hugging Face identifier or anything
unknown goes to ONNX Runtime. The logic is `resolve_effective_backend()` in
`include/libembedding/detail/session_factory.hpp`.

One documented exception: the `backend` field (`ONNX`, `LLAMACPP`, `AUTO`) is an
official option of **dense text** and the **reranker** only. It forces a backend, and in
`AUTO` falls back from ONNX to GGUF when the ONNX files are missing. Sparse and image
have no such field, and a new modality does not get one without a decision.

## Data flow

A dense text request goes through the same stages on both backends:

1. **Tokenizer** (`detail/tokenizer_*.hpp`): WordPiece, Unigram and byte-level BPE,
   with NFC normalisation on the BPE path, built from `tokenizer.json` for ONNX. The GGUF path
   uses the tokenizer embedded in the model.
2. **Session**: an ONNX Runtime session (`detail/onnx_session_impl.hpp`) or a llama.cpp
   context pool (`detail/llama_session_impl.hpp`). A native context runs one call at a time.
3. **Pooling** (`detail/pooling.hpp`): CLS or mean over token embeddings.
4. **Normalisation** (`detail/normalize.hpp`): L2 normalisation of each vector.

Sparse (SPLADE) and ColBERT multi-vector models share the tokenizer and session stages
but replace pooling: log(1 + ReLU) max-pooling over MLM logits for sparse, per-token
vectors plus `lembed_maxsim` for multi-vector. Sparse GGUF runs on an in-house ggml
runtime ([ADR-003](docs/adr/ADR-003-sparse-gguf-ggml-runtime.md)).

### Batch strategies

`lembed_batch_strategy_t` (`types.h`) applies to the ONNX dense path: `SEQUENTIAL` (one
text per run), `FIXED`, and `LENGTH_BUCKET` (the default: sort by token count, longest
first, and cap both the text count and the padded width). A model whose graph holds
`DynamicQuantizeLinear` is forced to one text per run so its vectors stay reproducible.
GGUF dense batches sequences through `llama_encode()`. Sparse batches are capped by a
token budget (`detail/sparse_batching.hpp`). Autotune (`autotuner.h`) picks batch size,
threads and quantisation by measurement.

### LRU cache

`embedding_cache.h` is a thread-safe LRU keyed by a string, with capacity and TTL. Use
`lembed_cache_get_copy()`: `lembed_cache_get()` returns a borrowed pointer and is
deprecated. Python exposes it as `EmbeddingCache`.

### Concurrency and the session router

C++ code uses `EmbeddingPool` (`cpp/embedding_pool.hpp`), and Python `TextEmbeddingPool`.
For many concurrent callers, Python adds `TextEmbeddingRouter` (`python/src/libembedding/router.py`):
a strict-FIFO scheduler over several sessions, with a bounded queue, a direct hand-off
of a released session to the oldest waiter, an `asyncio` interface and `RouterStats`.
See [concurrency](docs/en/concurrency.md).

## CPU dispatch of ggml variants

The llama.cpp backend does not ship one build per CPU. ggml builds one CPU module per
instruction-set level (`GGML_BACKEND_DL` and `GGML_CPU_ALL_VARIANTS`) and loads the best
one at run time. `detail/ggml_cpu_backend.hpp` reaches the CPU backend through ggml's
registry so the code has one path with or without dispatch, and searches for the modules
next to the library first. The CMake option is `LIBEMBEDDING_CPU_DISPATCH`: ON by
default, OFF on 32-bit ARM, where ggml has no variant set. libembedding's own code
targets the x86-64 baseline. ONNX Runtime keeps its own dispatch. See
[ADR-002](docs/adr/ADR-002-cpu-dispatch-ggml.md).

## C API conventions

Prefix `lembed_`, opaque handles, `*_options_default()` before `*_create()`,
library-allocated results freed by `*_free()`, `lembed_status_t` returns with a
thread-local `lembed_last_error()`. The full rules are in
[API conventions](docs/en/api_conventions.md).

## Decision records

- [ADR-001](docs/adr/ADR-001-routing-by-extension.md): backend routing by file extension.
- [ADR-002](docs/adr/ADR-002-cpu-dispatch-ggml.md): CPU dispatch through ggml.
- [ADR-003](docs/adr/ADR-003-sparse-gguf-ggml-runtime.md): in-house ggml runtime for sparse GGUF.
- [ADR-004](docs/adr/ADR-004-2-0-removals.md): removal list for 2.0.

Index: [docs/adr/README.md](docs/adr/README.md).
