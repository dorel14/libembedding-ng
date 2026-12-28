# libembedding-ng

<img src="docs/assets/logo-readme.png" alt="libembedding-ng logo" width="220" />

**Local-first embedding and reranking engine for C/C++ and Python.**

libembedding-ng provides a unified runtime for ONNX Runtime and llama.cpp models,
supporting dense embeddings, sparse embeddings, image embeddings and reranking
through a single API.

Designed for search engines, RAG systems, vector databases and AI applications,
it runs entirely locally with no external services required.

---

## What it is

libembedding-ng is a **local inference engine specialized in embeddings and reranking**.

It is not a general-purpose ML runtime. It is a focused, production-grade stack
for turning text, images and documents into vectors — with zero network dependency
once models are cached.

Unlike generic serving frameworks, libembedding-ng gives you:

- **One API for ONNX and GGUF** — switch backends without changing application code
- **Native C/C++ core** with **Python bindings** — same backend, two ergonomics
- **First-class Windows support** — native DLL, CMake build, no WSL required
- **Complete modality coverage** — dense, sparse, vision, and reranking in one library
- **Production helpers built-in** — autotuning, session pooling, streaming, benchmarking

No Rust toolchain. No external inference server. No mandatory cloud dependency.

---

## Quick Start

### Python

```bash
pip install libembedding-ng
```

```python
from libembedding import TextEmbedding, SparseTextEmbedding, Reranker
import numpy as np

# Dense text embeddings
model = TextEmbedding("BAAI/bge-small-en-v1.5")
embeddings = model.embed(["The cat sat on the mat", "A kitten on a rug"])
similarity = np.dot(embeddings[0], embeddings[1])  # 0.82

# Sparse embeddings (SPLADE)
sparse = SparseTextEmbedding()
results = sparse.embed(["machine learning"])
print(results[0].indices, results[0].values)

# Sparse embeddings from a GGUF export (this library's own ggml runtime)
sparse_gguf = SparseTextEmbedding.from_gguf_model(
    "cstr/splade-pp-en-v1-GGUF", "splade-pp-en-v1-q8_0.gguf"
)
results = sparse_gguf.embed(["machine learning"])

# Reranking
reranker = Reranker("BAAI/bge-reranker-base")
ranked = reranker.rerank("What is deep learning?", [
    "Deep learning uses neural networks",
    "The weather is sunny today",
])
print(ranked[0].score, ranked[0].index)  # highest relevance first
```

### C/C++

```c
#include <libembedding/text_embedding.h>

lembed_text_options_t opts = lembed_text_options_default();
lembed_text_embedding_t* embedder = NULL;
lembed_text_embedding_create(&opts, &embedder);

const char* texts[] = { "Hello world", "How are you?" };
lembed_embeddings_t result = {0};
lembed_text_embedding_embed(embedder, texts, 2, 0, &result);
// result.data = float[2][384], L2-normalized

lembed_embeddings_free(&result);
lembed_text_embedding_free(embedder);
```

---

## Why libembedding-ng

### Unified ONNX + GGUF runtime

Most embedding libraries lock you into one backend. libembedding-ng lets you run
ONNX models and GGUF models through the **same API**:

```python
# Same code path, different model format
onnx_model = TextEmbedding("BAAI/bge-small-en-v1.5")          # ONNX Runtime
gguf_model = TextEmbedding.from_gguf(                          # llama.cpp
    "Xenova/all-MiniLM-L6-v2-GGUF",
    filename="all-MiniLM-L6-v2-Q4_K_M.gguf",
    provider="llama.cpp",
)
```

This matters because GGUF quantized models are smaller, faster on CPU, and avoid
ONNX Runtime dependencies — while ONNX remains the best choice for maximum
throughput.

### Native performance, two languages

The core is written in C/C++17 with a pure C API (`extern "C"`) for maximum FFI
compatibility. Python bindings use `cffi` to call into the same native code path
with minimal overhead (~13%).

- **Linux / macOS** — header-only INTERFACE library (STB-style `LIBEMBEDDING_IMPLEMENTATION`)
- **Windows** — native DLL built by CMake, exposed to Python through cffi
- **No Rust, no Go, no external server** — just C/C++ and Python

### Complete modality coverage

| Modality | Backend | Models |
|----------|---------|--------|
| Dense text | ONNX / GGUF | BGE, MiniLM, Nomic, E5, GTE, ModernBERT, EmbeddingGemma, ... |
| Sparse text | ONNX | SPLADE++, BGE-M3 |
| Image | ONNX | CLIP ViT-B-32, ResNet-50, Nomic Vision, Unicom |
| Reranking | ONNX | BGE Reranker, Jina Reranker (FP32 + INT8 quantized) |
| Multi-vector (ColBERT) | ONNX | answerai-colbert-small-v1 |

### Production-grade tooling

- **Autotuner** — single API (`autotune_unified`) for text, sparse, image, and reranker workloads
- **Autotune cache with hardware fingerprint** — instant re-configuration across machines with similar hardware
- **Automatic model selection** — `auto_select_model()` picks the best model for your hardware
- **Session pooling** — `TextEmbeddingPool` for inter-session parallelism (up to ~4x throughput)
- **Streaming embeddings** — `embed_stream` for constant-memory processing of large corpora
- **Unified benchmark** — compare ONNX vs llama.cpp backends on the same corpus
- **Runtime introspection** — `desc()`, `model_name()`, `max_length()`, `stats()`

### Local-first, no strings attached

- Load models from disk (`model.onnx` + `tokenizer.json`) — no registry required
- Offline mode — `offline=1` prevents any network access
- Bring your own ONNX model — `create_custom()` accepts raw bytes
- GGUF models run entirely through llama.cpp — no ONNX Runtime needed

---

## Features

- **45 text embedding models** (BGE, MiniLM, Nomic, E5, CLIP, Jina, GTE, Snowflake, ModernBERT, EmbeddingGemma, etc.) with quantized variants
- **2 sparse embedding models** (SPLADE++, BGE-M3)
- **6 image embedding models** (CLIP ViT-B-32, ResNet-50, Unicom, Nomic Vision, CLIP ViT-B-32 INT8 quantized)
- **8 reranker models** (BGE Reranker, Jina Reranker, Jina V1 Turbo INT8 quantized, GTE multilingual INT8, Horizon Labs multilingual small, mMiniLM multilingual INT8)
- **llama.cpp / GGUF backend** — run any `.gguf` embedding model (Q4_K_M, Q8_0, etc.)
- **Unified auto-tuner** — single API (`autotune_unified`) for tuning text, sparse, image, and reranker workloads
- **Autotune cache with hardware fingerprint** — results cached by CPU + OS + RAM + software version for instant re-configuration
- **Automatic model selection** — `auto_select_model()` picks the best model for your hardware and use case
- **Quantized image and reranker models** (INT8, ~4x smaller, minimal accuracy impact)
- **Quantized text models** — dynamic INT8 is measured at 3.9x smaller weights, 1.7-2.0x faster and 1.8-2.1x less peak RAM; a few entries behind the `_Q` suffix are FP16, not INT8, and are 9.5x slower, see [Quantization: FP32 vs INT8](#quantization-fp32-vs-int8)
- **Python bindings** via `pip install libembedding-ng` — drop-in fastembed replacement
- Automatic model downloading and caching from HuggingFace Hub
- Pure C API (`extern "C"`) for maximum FFI compatibility
- **Dual distribution**: header-only `INTERFACE` library on Linux/macOS (STB-style `#define LIBEMBEDDING_IMPLEMENTATION`), plus a **compiled shared library** for FFI/bindings and a native **Windows DLL** (built by CMake, exposed to Python through cffi)
- CLS and Mean pooling with L2 normalization
- Batch processing with configurable batch sizes
- CPU inference (plus CoreML on Apple platforms); GPU providers are planned after 1.x
- Custom/user-defined model support (bring your own ONNX)
- Local model loading from a directory (`model.onnx` + `tokenizer.json`, optional `config.json`)
- Runtime introspection: `desc()`, `model_name()`, `max_length()`, `stats()` (texts, batches, latency)
- Similarity helpers: cosine, dot product, euclidean distance
- Streaming embeddings (`embed_stream`) for constant-memory processing of large corpora
- Multi-worker `TextEmbeddingPool` (inter-session parallelism, up to ~4x throughput)
- Autotuner and automatic model selection for optimal CPU configuration
- **Unified benchmark** — compare ONNX vs llama.cpp backends on the same corpus
- Offline mode (cache-only, no downloads)

---

## Requirements

| Dependency | Required | Notes |
|---|---|---|
| **ONNX Runtime** >= 1.16 | Yes | Bundled in PyPI wheels and on Windows. On macOS/Linux, copied next to executables at build time. |
| **llama.cpp** | Yes | Vendored in `third_party/llama.cpp` and built with `add_subdirectory` (no download). Always enabled — provides the GGUF backend. The snapshot is trimmed to what the `llama`/`ggml` targets need (`cmake/`, `ggml/`, `include/`, `src/`, `vendor/`, `LICENSE`); see `third_party/README.md`. |
| **libcurl** >= 7.0 | Optional | For model downloading. Copied next to executables on all platforms. Disabled with `-DLIBEMBEDDING_NO_DOWNLOAD=ON`. On Windows the runtime DLL is **not** vendored: run `pwsh -File scripts/fetch_windows_libcurl.ps1` (see below). The Linux, Android and iOS packages link a static libcurl over mbedTLS instead (`scripts/build_curl_mbedtls.sh`). |
| **cJSON** | Bundled | Included in `third_party/` |
| **stb_image** | Bundled | Included in `third_party/`. Disable with `-DLIBEMBEDDING_NO_IMAGE=ON` |
| **CMake** >= 3.18 | Build only | |
| **C++17 compiler** | Build only | GCC 7+, Clang 5+, MSVC 2017+ |

No Rust toolchain required. The tokenizer is implemented natively in C++ (supports WordPiece and BPE models via `tokenizer.json`).

### CPU requirements

The x86-64 wheels and release binaries run on any x86-64 CPU; no AVX or AVX2 is
assumed:

- libembedding's own code (tokenizer, pooling, SPLADE pooling, similarity) is
  compiled for the x86-64 baseline. CI runs the unit tests under Intel SDE as
  Nehalem (SSE4.2), Sandy Bridge (AVX), Haswell (AVX2), Skylake-X (AVX-512) and
  Ice Lake (AVX-512 VNNI).
- GGUF models run on ggml, which ships one CPU library per instruction-set level
  (`ggml-cpu-x64` … `ggml-cpu-alderlake`) and loads the best one for the machine
  at run time. `libembedding.ggml_cpu_features()` (C: `lembed_ggml_cpu_features()`)
  names the one it picked; record it with any GGUF benchmark.
- ONNX models run on ONNX Runtime, which selects its own kernels at run time.

The Linux x86_64 wheel (`manylinux_2_31_x86_64`) needs glibc 2.31 or later. The
Linux aarch64 wheel (`manylinux_2_31_aarch64`) runs on 64-bit ARM Linux with
glibc 2.31 or later: Raspberry Pi 3/4/5 under 64-bit Raspberry Pi OS (bullseye,
bookworm), Ubuntu 20.04 and later, AWS Graviton, Ampere. ggml ships eight ARM CPU
libraries (`ggml-cpu-armv8.0_1` … `ggml-cpu-armv9.2_2`) and loads the best one at
run time. CI builds it in a `manylinux_2_28` container and tests it on GitHub's
ARM runners; it has not been tested on a physical Raspberry Pi yet. The Linux
armv7l wheel (`manylinux_2_35_armv7l`) targets 32-bit Raspberry Pi OS 12
(bookworm) and Debian 12 armhf on ARMv7 boards: ONNX Runtime is built from
source for it (without telemetry), ggml as a single ARMv7 NEON library, and CI
tests it under QEMU. numpy and cffi come from piwheels.org there (Raspberry Pi
OS's default index; piwheels' numpy needs `sudo apt install libopenblas0`); see
[Platforms](docs/en/platforms.md). The Linux wheels download through
a libcurl linked statically over mbedTLS (HTTP only), so they bundle no system
libcurl or TLS library; HTTPS uses the system CA bundle, and `SSL_CERT_FILE` or
`CURL_CA_BUNDLE` override it.

Every wheel ships the licence texts of the native code it bundles (ONNX Runtime,
llama.cpp/ggml, cJSON, stb, and curl, mbedTLS or zlib where linked) in its
`.dist-info/licenses/` directory; `python/licenses/THIRD_PARTY_NOTICES.md` lists
which wheel bundles what.

The Android wheels (`android_24_arm64_v8a`, `android_24_x86_64`) target CPython
3.13 on Android 7.0 (API 24) and later, the PEP 738 builds used by BeeWare and
Chaquopy. PyPI has no Android cffi or numpy: install them from Chaquopy's index
(`pip install --extra-index-url https://chaquo.com/pypi-13.1 libembedding-ng`).
Models download as on other platforms, through a libcurl linked statically over
mbedTLS that reads the system certificate store. CI tests the x86_64 wheel on an
emulator, including a model download; the arm64 wheel is built from the same
sources but has not been run on a device yet.

iOS (15.1 and later, arm64 device and simulator) is supported as a native
library, not as a Python wheel. `scripts/build_ios.sh <iphoneos|iphonesimulator>
<work-dir>` builds a self-contained `libembedding.dylib` that links ONNX Runtime
1.30.0 (the newest onnxruntime-c pod), a static ggml/llama, and a static libcurl
over mbedTLS (`scripts/build_curl_mbedtls.sh`), and wraps it as a dynamic
`libembedding.framework` with a C module map, so Swift can `import libembedding`.
The `iOS` workflow joins both SDKs' frameworks into `libembedding.xcframework`,
with the licence texts of everything linked in, runs the Swift package in
`examples/ios` against it with `xcodebuild test`, and uploads it as the
`libembedding-ios-xcframework` artifact. Models download
as on other platforms into `$HOME/Library/Caches/libembedding`. iOS exposes no
certificate file, and curl offers SecTrust only with OpenSSL or GnuTLS, so
Mozilla's CA bundle (curl.se/ca, pinned by SHA-256) is compiled into the dylib
(`-DLIBEMBEDDING_CA_BUNDLE_EMBED=<pem>`); `SSL_CERT_FILE` or `CURL_CA_BUNDLE`
override it. CI runs the unit tests on a simulator, including a model download
checked against the x86_64 reference embeddings; nothing has run on a physical
iPhone yet.

On Android and iOS, only light registry models load by name: a model whose files
exceed 150 MB (`LEMBED_MOBILE_MODEL_LIMIT_MB`) is refused before any download
with `LEMBED_ERROR_UNSUPPORTED` (`UnsupportedError` in Python), and the error
lists the light models of the same kind. The light text models include
bge-small-en-v1.5, all-MiniLM-L6/L12-v2, snowflake-arctic-embed-xs/s and the
quantized variants of several base models. No sparse model is light: SPLADE++
is 532 MB. `list_*_models()` only returns the light ones there, and
`ModelInfo.download_size_mb` gives every model's size.
`LIBEMBEDDING_ALLOW_LARGE_MODELS=1` lifts the limit. A model passed by local path
is never checked. `LIBEMBEDDING_FORCE_MOBILE_MODEL_LIMIT=1` applies the limit on
a desktop, to test an app's behaviour.

The full platform matrix, the Android and iOS build details and the numerical
parity check are in the documentation:
[docs/en/platforms.md](docs/en/platforms.md) (French: [docs/platforms.md](docs/platforms.md)).

The macOS wheel is arm64 (Apple Silicon, macOS 14 or later). ggml ships three
CPU libraries there (`apple_m1`, `apple_m2_m3` with i8mm, `apple_m4` with SME)
and loads the best one at run time, along with its Accelerate BLAS backend.
For a local build that will never leave the machine,
`-DLIBEMBEDDING_ARCH_AVX2=ON` compiles libembedding's own code for AVX2; the
hot paths are in ONNX Runtime and ggml, and on an i7-1065G7 the difference was
within noise (dense, sparse ONNX and sparse GGUF, 0.98–1.01×).

### Windows: libcurl runtime DLL

`third_party/curl` ships the libcurl headers and the import library
(`lib/libcurl.dll.a`) but **no runtime DLL** — no binary is versioned in this
repository. The link therefore succeeds while `libembedding.dll` and every test
or example executable fail at load time. Fetch the runtime once per checkout:

```powershell
pwsh -File scripts/fetch_windows_libcurl.ps1
```

The script downloads the official *curl-for-win* build matching the version in
`third_party/curl/include/curl/curlver.h`, verifies its SHA-256 against the
pinned value, and installs `libcurl-x64.dll` into `third_party/curl/bin/`
(canonical location, git-ignored) together with a `.libcurl-source.txt`
provenance record. `-CurlVersion` forces another version, `-Force` re-downloads.

Alternatives at configure time: `-DCURL_LIBRARY=<vcpkg>\installed\x64-windows\lib\libcurl.lib`
(what CI does), `-DCURL_RUNTIME_DLL=<path>\libcurl-x64.dll`,
`-DLIBEMBEDDING_NO_DOWNLOAD=ON` (no download code at all) or
`-DLIBEMBEDDING_CURL_STATIC=ON` (runtime managed by you). If none of these
applies, CMake fails at **configure** time instead of letting the executables
die later.

> **Diagnostic** — a test that dies with `0xC0000135` (`STATUS_DLL_NOT_FOUND`)
> or that `ctest` reports as `Timeout` while it really only took milliseconds is
> almost always this missing DLL. Run the executable directly to see the real
> exit code: `ctest` masks it.

---

## Installation

### Python

```bash
pip install libembedding-ng
```

### C/C++ Build

```bash
./build.ps1           # Release build (Windows PowerShell)
./build.ps1 Debug     # Debug build
```

Or manually:

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --parallel
```

### Run Tests

```powershell
.\run_tests.ps1                # Unit tests only (no network)
.\run_tests.ps1 --integration  # Include integration tests (downloads models)
```

Contributing: see [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: see [SECURITY.md](SECURITY.md).

### Run Examples

```powershell
.\run_examples.ps1 basic_embedding
.\run_examples.ps1 batch_embedding
```

---

## Integration Guide

### Step 1: Add to Your Project

libembedding ships as a **header-only `INTERFACE` library** on Linux/macOS (copy `include/libembedding/` or use `FetchContent`) and as a **compiled shared library / DLL** on Windows and for the Python bindings. Copy the `include/libembedding/` directory into your project, or use CMake's `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(libembedding
    GIT_REPOSITORY https://github.com/dorel14/libembedding
    GIT_TAG main
)
FetchContent_MakeAvailable(libembedding)

target_link_libraries(your_app PRIVATE libembedding::libembedding)
```

> This is the maintained fork. The original upstream is
> [pacifio/libembedding](https://github.com/pacifio/libembedding). On Windows, link
> against the built `libembedding.dll` instead of compiling the implementation inline.

Or with an existing checkout:

```cmake
add_subdirectory(path/to/libembedding)
target_link_libraries(your_app PRIVATE libembedding::libembedding)
```

To install the CMake package and consume it from another project:

```powershell
cmake -S . -B build
cmake --build build --config Release
cmake --install build --config Release --prefix C:/path/to/libembedding-install
```

```cmake
find_package(libembedding CONFIG REQUIRED)
target_link_libraries(your_app PRIVATE libembedding::libembedding)
```

On Linux/macOS, the installed package still uses the header-only implementation:
define `LIBEMBEDDING_IMPLEMENTATION` in exactly one `.cpp` file. ONNX Runtime
must be discoverable by CMake, for example through `ONNXRUNTIME_ROOT`.

### Step 2: Implementation File

Create **exactly one** `.cpp` file in your project that defines the implementation:

```cpp
// embedding_impl.cpp
#define LIBEMBEDDING_IMPLEMENTATION
#include <libembedding/libembedding.h>
```

This compiles all the library implementation code into a single translation unit. The implementation file **must** be C++ (`.cpp`) because the internal detail headers use C++17. All other files in your project include headers normally and can use the C API from either C or C++.

### Step 3: Use the API

```cpp
// any_file.cpp (or .c if only using declarations, not LIBEMBEDDING_IMPLEMENTATION)
#include <libembedding/text_embedding.h>

void my_function(void) {
    lembed_text_options_t opts = lembed_text_options_default();
    lembed_text_embedding_t* embedder = NULL;

    lembed_text_embedding_create(&opts, &embedder);
    // ... use embedder ...
    lembed_text_embedding_free(embedder);
}
```

> **Note:** On Linux/macOS, files that `#define LIBEMBEDDING_IMPLEMENTATION` must be compiled as C++ (`.cpp`); files that only call the C API (without the implementation define) can be plain C. On Windows, libembedding is consumed as a prebuilt `libembedding.dll` (built by CMake) and linked through its import library / cffi bindings, so no in-project implementation file is required.

---

## Performance Recommendations

### llama.cpp Backend

For CPU-bound embedding workloads with small BERT-style models, the optimal configuration is:

- **threads = 1** per session
- **workers/sessions = physical_cores × 2** (capped at 8)
- **batch_size = 8-32**
- **Use `LENGTH_BUCKET` batching** when text lengths vary significantly

```python
from libembedding import TextEmbedding

# Auto-detect optimal worker count
model = TextEmbedding(
    "BAAI/bge-small-en-v1.5",
    auto_workers=True,        # auto-detect sessions
    cache_size=4096,          # optional LRU cache
)

# Or use a preset mode
model = TextEmbedding.from_mode("balanced")
```

### ONNX Backend

- Use `LENGTH_BUCKET` batch strategy to minimize padding overhead
- Set `threads` to the number of physical cores
- `batch_size = 32-128` depending on available RAM

### Verified Baseline (i7-1065G7, MiniLM-L6-v2 Q4_K_M)

| Sessions | Threads | Strategy | Throughput |
|----------|---------|----------|------------|
| 1 | 1 | naive | 41.8 docs/s |
| 1 | 4 | naive | 72.1 docs/s |
| 6 | 1 | naive | **125.9 docs/s** |
| 8 | 1 | naive | 129.4 docs/s |
| 6 | 2 | naive | 87.6 docs/s |

Key takeaway: intra-session multithreading beyond 1 thread degrades throughput for embedding models. Prefer more single-threaded sessions.

---

## C API Reference

### Error Handling

Every function returns `lembed_status_t`. On failure, call `lembed_last_error()` for a detailed message (thread-local).

```c
lembed_status_t s = lembed_text_embedding_create(&opts, &embedder);
if (s != LEMBED_OK) {
    fprintf(stderr, "Error [%s]: %s\n",
            lembed_status_message(s),  // e.g. "ONNX Runtime error"
            lembed_last_error());      // e.g. "Failed to load model: ..."
}
```

Status codes:

| Code | Meaning |
|---|---|
| `LEMBED_OK` | Success |
| `LEMBED_ERROR_INVALID_ARGUMENT` | NULL pointer or out-of-range enum |
| `LEMBED_ERROR_OUT_OF_MEMORY` | malloc failed |
| `LEMBED_ERROR_ONNX_RUNTIME` | ONNX Runtime session or inference error |
| `LEMBED_ERROR_TOKENIZER` | Tokenizer loading or encoding error |
| `LEMBED_ERROR_DOWNLOAD` | Model download failed |
| `LEMBED_ERROR_IO` | File I/O error |
| `LEMBED_ERROR_MODEL_NOT_FOUND` | Unknown model enum |
| `LEMBED_ERROR_UNSUPPORTED` | Feature disabled at compile time |
| `LEMBED_ERROR_BATCH_SIZE` | Batch size incompatible with dynamic quantization |
| `LEMBED_ERROR_LLAMA` | llama.cpp backend error (model load, inference, etc.) |

---

### Text Embedding

Generate dense vector representations of text. The default model is `BAAI/bge-small-en-v1.5` (384 dimensions).

```c
#include <libembedding/text_embedding.h>

// 1. Configure options
lembed_text_options_t opts = lembed_text_options_default();
opts.model = LEMBED_TEXT_ALL_MINILM_L6_V2;  // or any LEMBED_TEXT_* enum
opts.num_threads = 4;                        // 0 = auto

// 2. Create embedder (downloads model on first use)
lembed_text_embedding_t* embedder = NULL;
lembed_status_t s = lembed_text_embedding_create(&opts, &embedder);

// 3. Embed texts
const char* texts[] = { "Hello world", "How are you?" };
lembed_embeddings_t result = {0};
s = lembed_text_embedding_embed(embedder, texts, 2, 0 /* batch_size */, &result);

// 4. Access results
//    result.data  — flat float array [num_embeddings * dim]
//    result.dim   — embedding dimension (e.g. 384)
//    result.num_embeddings — number of embeddings
for (int i = 0; i < result.num_embeddings; i++) {
    float* vec = result.data + i * result.dim;
    // vec[0..dim-1] is the L2-normalized embedding for texts[i]
}

// 5. Cleanup
lembed_embeddings_free(&result);
lembed_text_embedding_free(embedder);
```

**Available text models** (45 total):

| Enum | Model | Dim | Pooling |
|---|---|---|---|
| `LEMBED_TEXT_BGE_SMALL_EN_V15` | BAAI/bge-small-en-v1.5 (default) | 384 | CLS |
| `LEMBED_TEXT_ALL_MINILM_L6_V2` | sentence-transformers/all-MiniLM-L6-v2 | 384 | Mean |
| `LEMBED_TEXT_BGE_BASE_EN_V15` | BAAI/bge-base-en-v1.5 | 768 | CLS |
| `LEMBED_TEXT_BGE_LARGE_EN_V15` | BAAI/bge-large-en-v1.5 | 1024 | CLS |
| `LEMBED_TEXT_NOMIC_EMBED_TEXT_V15` | nomic-ai/nomic-embed-text-v1.5 | 768 | Mean |
| `LEMBED_TEXT_BGE_M3` | BAAI/bge-m3 (multilingual) | 1024 | CLS |
| `LEMBED_TEXT_MULTILINGUAL_E5_LARGE` | intfloat/multilingual-e5-large | 1024 | Mean |
| `LEMBED_TEXT_GTE_LARGE_EN_V15` | Alibaba-NLP/gte-large-en-v1.5 | 1024 | CLS |
| `LEMBED_TEXT_CLIP_VIT_B32` | openai/clip-vit-base-patch32 (text) | 512 | Mean |
| ... | *Use `lembed_list_text_models()` for the full list* | | |

Quantized variants (suffix `_Q`) are available for most models.

---

### Sparse Text Embedding

Generate sparse vectors (term weights) using SPLADE++ or BGE-M3.

```c
#include <libembedding/sparse_text_embedding.h>

lembed_sparse_options_t opts = lembed_sparse_options_default();
// opts.model = LEMBED_SPARSE_SPLADE_PP_V1;  // default
// opts.model = LEMBED_SPARSE_BGE_M3;

lembed_sparse_embedding_ctx_t* embedder = NULL;
lembed_sparse_text_embedding_create(&opts, &embedder);

const char* texts[] = { "machine learning algorithms" };
lembed_sparse_embeddings_t result = {0};
lembed_sparse_text_embedding_embed(embedder, texts, 1, 0, NULL, &result);

// Each result has (indices, values, length)
for (int i = 0; i < result.items[0].length; i++) {
    int32_t token_id = result.items[0].indices[i];
    float weight     = result.items[0].values[i];
    // Use for sparse retrieval (e.g. inverted index lookup)
}

lembed_sparse_embeddings_free(&result);
lembed_sparse_text_embedding_free(embedder);
```

---

### Image Embedding

Generate dense vectors from images using CLIP or ResNet models.

```c
#include <libembedding/image_embedding.h>

lembed_image_options_t opts = lembed_image_options_default();
// opts.model = LEMBED_IMAGE_CLIP_VIT_B32;  // default, 512-dim

lembed_image_embedding_t* embedder = NULL;
lembed_image_embedding_create(&opts, &embedder);

// From file paths
const char* files[] = { "photo.jpg", "diagram.png" };
lembed_embeddings_t result = {0};
lembed_image_embedding_embed_files(embedder, files, 2, 0, &result);

// Or from memory buffers
// lembed_image_embedding_embed_bytes(embedder, buffers, sizes, 2, 0, &result);

lembed_embeddings_free(&result);
lembed_image_embedding_free(embedder);
```

| Enum | Model | Dim |
|---|---|---|
| `LEMBED_IMAGE_CLIP_VIT_B32` | CLIP ViT-B/32 (default) | 512 |
| `LEMBED_IMAGE_CLIP_VIT_B32_QUANTIZED` | CLIP ViT-B/32 INT8 quantized | 512 |
| `LEMBED_IMAGE_RESNET50` | ResNet-50 | 2048 |
| `LEMBED_IMAGE_UNICOM_VIT_B16` | Unicom ViT-B/16 | 768 |
| `LEMBED_IMAGE_UNICOM_VIT_B32` | Unicom ViT-B/32 | 512 |
| `LEMBED_IMAGE_NOMIC_EMBED_VISION_V15` | Nomic embed vision v1.5 | 768 |

---

### Reranker

Score and sort documents by relevance to a query using cross-encoder models.

```c
#include <libembedding/reranker.h>

lembed_reranker_options_t opts = lembed_reranker_options_default();
// opts.model = LEMBED_RERANKER_BGE_BASE;  // default

lembed_reranker_t* reranker = NULL;
lembed_reranker_create(&opts, &reranker);

const char* query = "What is deep learning?";
const char* docs[] = {
    "Deep learning uses neural networks with many layers",
    "The weather is sunny today",
    "Neural networks are inspired by biological brains"
};

lembed_rerank_results_t result = {0};
lembed_reranker_rerank(reranker, query, docs, 3, 0, &result);

// Results are pre-sorted by score (descending)
for (int i = 0; i < result.count; i++) {
    printf("#%d score=%.4f doc[%d]=\"%s\"\n",
           i + 1, result.items[i].score,
           result.items[i].index,
           docs[result.items[i].index]);
}

lembed_rerank_results_free(&result);
lembed_reranker_free(reranker);
```

| Enum | Model |
|---|---|
| `LEMBED_RERANKER_BGE_BASE` | BAAI/bge-reranker-base |
| `LEMBED_RERANKER_BGE_V2_M3` | BAAI/bge-reranker-v2-m3 (multilingual) |
| `LEMBED_RERANKER_JINA_V1_TURBO_EN` | jinaai/jina-reranker-v1-turbo-en |
| `LEMBED_RERANKER_JINA_V2_BASE_MULTILINGUAL` | jinaai/jina-reranker-v2-base-multilingual |
| `LEMBED_RERANKER_JINA_V1_TURBO_EN_QUANTIZED` | jinaai/jina-reranker-v1-turbo-en (INT8) |
| `LEMBED_RERANKER_GTE_MULTILINGUAL_BASE` | Alibaba-NLP/gte-multilingual-reranker-base (multilingual, INT8) |
| `LEMBED_RERANKER_HORIZON_MULTILINGUAL_SMALL` | Horizon-Labs/multilingual-reranker-small (multilingual, INT8 embeddings) |
| `LEMBED_RERANKER_MMINILM_L12_MMARCO` | cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (multilingual, INT8, fastest) |

---

### Model Registry

Query available models at runtime without creating an embedder.

```c
#include <libembedding/model_registry.h>

// List all text models
const lembed_model_info_t* models;
int count;
lembed_list_text_models(&models, &count);

for (int i = 0; i < count; i++) {
    printf("%-40s dim=%-4d %s pooling  %s\n",
           models[i].model_name,
           models[i].dim,
           models[i].pooling == LEMBED_POOLING_CLS ? "CLS" : "Mean",
           models[i].description);
}

// Get info for a specific model
lembed_model_info_t info;
lembed_get_text_model_info(LEMBED_TEXT_BGE_SMALL_EN_V15, &info);
printf("Code: %s, File: %s\n", info.model_code, info.model_file);

// Find model by HuggingFace repo code
int idx = lembed_find_text_model_by_code("Xenova/bge-small-en-v1.5");
// idx == LEMBED_TEXT_BGE_SMALL_EN_V15
```

The `lembed_model_info_t` struct:

```c
typedef struct {
    const char* model_name;    // e.g. "BAAI/bge-small-en-v1.5"
    const char* model_code;    // HF repo, e.g. "Xenova/bge-small-en-v1.5"
    const char* model_file;    // e.g. "onnx/model.onnx"
    const char* description;
    int         dim;           // embedding dimension
    int         max_tokens;    // max input token length
    int         pooling;       // LEMBED_POOLING_CLS or LEMBED_POOLING_MEAN
    int         quantization;  // LEMBED_QUANTIZATION_NONE/STATIC/DYNAMIC
} lembed_model_info_t;
```

---

### Custom Models (Bring Your Own ONNX)

Use any ONNX model not in the built-in registry:

```c
#include <libembedding/text_embedding.h>

// Load your ONNX model and tokenizer.json into memory
unsigned char* onnx_bytes = load_file("my_model.onnx", &onnx_size);
unsigned char* tok_bytes  = load_file("tokenizer.json", &tok_size);

lembed_user_defined_model_t model = {
    .onnx_data          = onnx_bytes,
    .onnx_data_size     = onnx_size,
    .tokenizer_json     = tok_bytes,
    .tokenizer_json_size = tok_size,
    .pooling            = LEMBED_POOLING_MEAN,
    .dim                = 768,
    .max_length         = 512,
};

lembed_text_embedding_t* embedder = NULL;
lembed_text_embedding_create_custom(&model, LEMBED_PROVIDER_CPU, 0, &embedder);

// Use exactly like built-in models
lembed_embeddings_t result = {0};
lembed_text_embedding_embed(embedder, texts, n, 0, &result);

lembed_embeddings_free(&result);
lembed_text_embedding_free(embedder);
```

---

### Options Reference

All option structs have a `_default()` constructor that returns safe defaults:

```c
typedef struct {
    lembed_text_model_t         model;           // default: LEMBED_TEXT_BGE_SMALL_EN_V15
    lembed_execution_provider_t provider;       // default: LEMBED_PROVIDER_CPU
    int                         device_id;      // default: 0
    const char*                 cache_dir;      // default: NULL (~/.cache/libembedding)
    int                         max_length;     // default: 0 (model's default)
    int                         num_threads;    // default: 0 (auto)
    int                         show_download_progress; // default: 1
    int                         batch_size;     // default: 256 (LEMBED_DEFAULT_BATCH_SIZE)
    int                         offline;        // default: 0 (0=allow download, 1=cache-only)
    int                         pooling;        // default: LEMBED_POOLING_MEAN (for local models)
    int                         dim;            // default: 0 (for local models without config.json)
    /* llama.cpp backend options (only used when provider = LEMBED_PROVIDER_LLAMACPP) */
    int                         llama_n_ctx;    // context size (0 = model default)
    int                         llama_n_gpu_layers; // GPU layers; ignored: ggml is built CPU-only
    int                         llama_verbose;  // 1 = enable llama.cpp logging
    int                         llama_n_batch;  // max tokens per llama_encode (0 = model default)
    int                         auto_workers;   // 1 = auto-detect optimal workers/sessions
    int                         cache_size;     // 0 = disabled, >0 = LRU cache capacity
    /* ONNX..AUTO. AUTO follows the file extension; ONNX / LLAMACPP force a
       backend. Acted upon by the text and reranker options only. */
    lembed_backend_t            backend;        // default: LEMBED_BACKEND_AUTO
    /* ONNX batching strategy */
    int                         batch_strategy; // LEMBED_BATCH_LENGTH_BUCKET (ONNX only)
} lembed_text_options_t;
```

The `batch_size`, `offline`, `pooling`, and `dim` fields are available in all option structs (`lembed_sparse_options_t`, `lembed_image_options_t`, `lembed_reranker_options_t`).

**Execution providers:**

| Enum | Backend |
|---|---|
| `LEMBED_PROVIDER_CPU` | CPU (default, always available) |
| `LEMBED_PROVIDER_COREML` | Apple CoreML (macOS/iOS), `LEMBED_ERROR_UNSUPPORTED` if it cannot be attached |
| `LEMBED_PROVIDER_LLAMACPP` | llama.cpp backend for GGUF models (always enabled, CPU); `LEMBED_ERROR_UNSUPPORTED` on an ONNX model |
| `LEMBED_PROVIDER_CUDA` | Reserved: `LEMBED_ERROR_UNSUPPORTED` (GPU support is planned after 1.x) |
| `LEMBED_PROVIDER_DIRECTML` | Reserved: `LEMBED_ERROR_UNSUPPORTED` (GPU support is planned after 1.x) |
| `LEMBED_PROVIDER_TENSORRT` | Reserved: `LEMBED_ERROR_UNSUPPORTED` (GPU support is planned after 1.x) |

GPU acceleration is out of scope before 1.x. The CUDA, DirectML and TensorRT
values exist so the enum stays stable, but no build enables them
(`USE_CUDA`, `USE_DML`, `USE_TENSORRT` in `detail/onnx_session_impl.hpp`). A
provider other than `LEMBED_PROVIDER_CPU` that cannot be attached makes the
create function fail with `LEMBED_ERROR_UNSUPPORTED` and a reason in
`lembed_last_error()` instead of silently running on the CPU.
`lembed_*_backend_name(ctx)` and `lembed_*_effective_provider(ctx)` report the
runtime and provider actually serving a context (see
[docs/en/api_reference.md](docs/en/api_reference.md#effective-backend-and-provider-c-api)).
ggml is built without GPU backends, so `llama_n_gpu_layers` has no effect.

### Versioned options (v2)

`lembed_text_options_v2_t` and `lembed_reranker_options_v2_t` extend the base options with a `quantization` field while keeping full backward compatibility via the `base` member:

```c
typedef struct {
    lembed_text_options_t base;
    int                   quantization; /* lembed_quantization_t */
} lembed_text_options_v2_t;
```

Use `lembed_text_options_default_v2()` / `lembed_reranker_options_default_v2()` to initialize both fields at once.

### Compile-Time Configuration

| Option | Default | Description |
|---|---|---|
| `LIBEMBEDDING_NO_DOWNLOAD` | OFF | Disable model downloading (offline only) |
| `LIBEMBEDDING_NO_IMAGE` | OFF | Disable image embedding support |
| `LIBEMBEDDING_BUILD_TESTS` | ON | Build tests |
| `LIBEMBEDDING_BUILD_EXAMPLES` | ON | Build examples |
| `LIBEMBEDDING_BUILD_BENCHMARKS` | OFF | Build benchmarks |
| `LIBEMBEDDING_BUILD_SHARED` | OFF | Build shared library for bindings (Windows: always SHARED) |
| `LIBEMBEDDING_CURL_STATIC` | OFF | libcurl is linked statically or its runtime is managed by the caller |
| `LIBEMBEDDING_CPU_DISPATCH` | ON (OFF on 32-bit ARM) | Build every ggml CPU variant and select one at run time |
| `LIBEMBEDDING_ARCH_AVX2` | OFF | Compile libembedding's own code for AVX2 (not portable; never for wheels or release binaries) |
| `LIBEMBEDDING_BUILD_FUZZERS` | OFF | Build libFuzzer harnesses (clang, ASan + UBSan) |
| `LIBEMBEDDING_CA_BUNDLE_EMBED` | empty | PEM file compiled into the library and used when no system CA file or directory is found (iOS) |

---

### Local Model Loading (`create_from_path`)

Load models from a local directory containing `model.onnx` + `tokenizer.json`.
The ONNX file may sit at the root of the directory or in an `onnx/` subfolder,
as in HuggingFace repos and the library cache (text, sparse, reranker, image):

```c
#include <libembedding/text_embedding.h>

lembed_text_options_t opts = lembed_text_options_default();
opts.dim = 384;
opts.pooling = LEMBED_POOLING_MEAN;

lembed_text_embedding_t* embedder = NULL;
/* dir_path must contain model.onnx (or onnx/model.onnx), tokenizer.json,
 * and optionally config.json */
lembed_status_t s = lembed_text_embedding_create_from_path(
    "/path/to/model_dir", &opts, &embedder);

if (s == LEMBED_OK) {
    /* Use exactly like built-in models */
    lembed_embeddings_t result = {0};
    lembed_text_embedding_embed(embedder, texts, n, 0, &result);
    lembed_embeddings_free(&result);
    lembed_text_embedding_free(embedder);
}
```

If `config.json` is present, `dim`, `max_length`, and `pooling` are auto-detected. Without it, specify via the options struct.

`create_from_path` is available for all model types: `lembed_text_embedding_create_from_path()`, `lembed_sparse_text_embedding_create_from_path()`, `lembed_image_embedding_create_from_path()`, `lembed_reranker_create_from_path()`.

---

### llama.cpp / GGUF Backend

In addition to ONNX Runtime, libembedding can load GGUF embedding models through the llama.cpp backend. This allows running quantized models (Q4_K_M, Q8_0, etc.) that are smaller and faster on certain hardware.

The llama.cpp backend is always enabled by default, so no extra flag is required:

```bash
cmake ..
cmake --build . --parallel
```

Or via CMake, point to a custom llama.cpp installation if needed:

```cmake
set(LLAMACPP_ROOT "/path/to/llama.cpp")
```

llama.cpp is vendored in `third_party/llama.cpp` and built with `add_subdirectory` (no download at configure time). The `LEMBED_PROVIDER_LLAMACPP` execution provider and GGUF loading functions are always available:

```c
#include <libembedding/gguf_registry.h>
#include <libembedding/text_embedding.h>
#include <libembedding/llamacpp_backend.h>

/* Check if llama.cpp backend is compiled in */
int available = lembed_llama_backend_available();  /* 1 if compiled, 0 otherwise */
const char* ver = lembed_llama_version();          /* version string */

/* Load a GGUF model from a local file */
lembed_text_options_t opts = lembed_text_options_default();
opts.provider = LEMBED_PROVIDER_LLAMACPP;

lembed_text_embedding_t* embedder = NULL;
lembed_text_embedding_create_from_gguf_path(
    "/path/to/model.Q4_K_M.gguf", &opts, &embedder);

/* List recommended GGUF models */
const lembed_gguf_model_info_t* models;
int count;
lembed_list_gguf_models(&models, &count);
for (int i = 0; i < count; i++) {
    printf("%-32s dim=%-4d quality=%.3f\n",
           models[i]->name, models[i]->dim, models[i]->quality_mteb);
}
```

**Recommended GGUF models** are listed in the registry. Query them with `lembed_list_gguf_models()`, `lembed_find_gguf_model()`, or `lembed_default_gguf_model()`.

#### Sparse models: a separate runtime

**Sparse** GGUF models do not go through llama.cpp. llama.cpp (checked at v0.3.0,
still true of the vendored v1.0.0) cannot load
this family of files at all — their tensor names (`enc.N.attn.q.weight`,
`embd_ln.weight`) and metadata keys (`bert.hidden_size`,
`bert.num_attention_heads`) are not the ones it looks for
(`blk.N.attn_q.weight`, `%s.embedding_length`), and a missing required tensor is
fatal. Sparse models therefore run on libembedding's own ggml graph, on the same
CPU backend that is already vendored:

```c
#include <libembedding/sparse_text_embedding.h>

/* A local file, or a HuggingFace repo + filename */
lembed_sparse_options_t opts = lembed_sparse_options_default();
opts.top_k = 256;

lembed_sparse_embedding_ctx_t* embedder = NULL;
lembed_sparse_text_embedding_create_from_gguf_path(
    "/path/to/splade-pp-en-v1-q8_0.gguf", &opts, &embedder);

/* ... or, equivalently */
lembed_sparse_text_embedding_create_from_gguf_model(
    "cstr/splade-pp-en-v1-GGUF", "splade-pp-en-v1-q8_0.gguf", &opts, &embedder);
```

`lembed_sparse_text_embedding_create_from_path()` routes a path ending in `.gguf`
here automatically. The file must carry an MLM/SPLADE head over a declared
vocabulary; a dense GGUF is refused with a reason rather than accepted.

Measured against the sparse ONNX model on the same texts, cosine similarity is
0.9998 (worst case over 12 texts), i.e. Q8_0 quantisation noise rather than an
implementation divergence. See `docs/gguf_sparse_runtime.md` and
`docs/archive/LE-9.6-results.md`.

This file is registered as `SPLADE-PP-En-v1-GGUF` (Apache-2.0, ~112 MB):
`lembed_list_sparse_gguf_models()` / `lembed_find_sparse_gguf_model()` in C,
and in Python `SparseTextEmbedding("SPLADE-PP-En-v1-GGUF")` downloads and loads
it. The name is matched exactly, so the ONNX model's names still load ONNX.

---

### Unified Auto-Tuner and Benchmark

libembedding includes a comprehensive auto-tuning system that optimizes thread count, batch size, and worker count for your specific hardware. The unified API covers all task types:

```python
from libembedding import autotune, autotune_unified

# Quick auto-tune for text embedding (QUICK by default; ~13 s cold on an
# i7-1065G7 4C/8T — indicative, depends on CPU, model and workload)
result = autotune("BAAI/bge-small-en-v1.5")
print(result.threads, result.batch_size, result.workers)

# Unified API — same pattern for all task types ("embedding", "reranking", "sparse", "image")
result = autotune_unified(
    "reranking",
    "jinaai/jina-reranker-v1-turbo-en-quantized",
    full=False,                  # True = FULL grid
    objective="latency",         # default: "throughput" (embedding/sparse/image), "balanced" (reranking)
    max_latency_ms=300.0,        # p95 budget per tuning call; falls back to the best unconstrained config
    min_tokens=128,              # reranking: floor for max_tokens (truncation trade-off)
)
```

In C, `lembed_autotune_ex()` exposes the same controls (objective, custom workload,
p95 budget, `min_tokens`) for every task; see `docs/c_api/autotuner.md`. Sparse
tuning only sets threads × batch: `top_k`, `min_weight` and `storage_format` change
the output and are not tuned. Measured tuning times and the measurement protocol
are in `docs/performance_tuning.md`.

The **unified benchmark** compares ONNX and llama.cpp backends on identical corpora:

```python
from libembedding import Benchmark, CorpusType, Objective

bench = Benchmark()
print(bench.hardware)   # Hardware fingerprint
print(bench.software)   # Software versions

# Compare backends for the same model
comparison = bench.compare_all(
    onnx_path="/path/to/model.onnx",
    gguf_path="/path/to/model.Q4_K_M.gguf",
    corpus=CorpusType.MIXED,
    objective=Objective.BALANCED,
)
print(comparison.recommendation)
```

**Autotune cache**: Results are cached using a hardware fingerprint (CPU name, core count, RAM, OS, SIMD features) combined with software versions and model quantization. Subsequent runs load instantly from `lembed_tune_cache_path()`. (This is the benchmark cache, `lembed_tune_cache_*`. The `autotune*` / `lembed_autotune_ex()` tuners use their own store under `%LOCALAPPDATA%\libembedding\autotune` / `~/.cache/libembedding/autotune`, keyed by model, hardware, runtime versions, workload, objective, mode and constraints.)

**Automatic model selection**: Let libembedding pick the best model for your hardware:

```python
from libembedding import auto_select_model

best = auto_select_model("balanced")  # or "speed" / "quality"
print(best.model_name, best.dim, best.threads)
print(best.reason)  # why it won: score terms, runner-up, gap
```

Only the first call on a machine measures the candidates. The decision is stored in
the autotune cache (`selection/`) and reused by later calls (`best.from_cache`);
`force=True` ranks again.

---

### Offline Mode

Use `options.offline = 1` to require models be available in cache without attempting downloads:

```c
lembed_text_options_t opts = lembed_text_options_default();
opts.offline = 1;  // error if model not cached, never downloads
lembed_text_embedding_create(&opts, &embedder);
```

For fully embedded builds (no network/curl dependency at compile time), use `-DLIBEMBEDDING_NO_DOWNLOAD=ON` or `#define LIBEMBEDDING_NO_DOWNLOAD`.

---

### Runtime Introspection (`desc()`, `model_name()`, `max_length()`, `stats()`)

Query runtime configuration of a created context:

```c
/* Get model descriptor */
const lembed_model_desc_t* desc = lembed_text_embedding_desc(embedder);
printf("Model: %s (dim=%d, threads=%d, batch=%d, provider=%d)\n",
       desc->name, desc->dimension, desc->num_threads, desc->batch_size, desc->provider);

/* Convenience accessors */
printf("Name: %s\n", lembed_text_embedding_model_name(embedder));
printf("Max length: %d\n", lembed_text_embedding_max_length(embedder));

/* Runtime statistics */
lembed_stats_t stats = {0};
lembed_text_embedding_stats(embedder, &stats);
printf("Texts embedded: %llu, Batches: %llu, Avg latency: %.2f ms\n",
       stats.texts_embedded, stats.batches_run, stats.avg_latency_ms);
```

`lembed_model_desc_t` struct:
```c
typedef struct {
    const char*                name;          /* model name or local path */
    int                        dimension;     /* embedding dimension */
    int                        max_length;    /* effective max token length */
    int                        pooling;       /* CLS or MEAN */
    int                        num_threads;   /* threads configured */
    int                        batch_size;    /* batch_size configured */
    lembed_execution_provider_t provider;      /* execution provider in use */
    int                        device_id;     /* device id in use */
} lembed_model_desc_t;
```

---

### Streaming API (`embed_stream`)

Process large numbers of texts without allocating a single result buffer. Uses a callback pattern — each embedding is delivered individually:

```c
void on_embedding(const float* embedding, int dim, void* userdata) {
    /* Do something with this single embedding */
    /* userdata is passed through from the caller */
}

lembed_text_embedding_embed_stream(
    embedder, texts, num_texts,
    0 /* batch_size = use context default */,
    on_embedding, userdata);
```

---

### Similarity Functions

Native C functions for comparing embedding vectors:

```c
#include <libembedding/similarity.h>

float sim = lembed_cosine_similarity(vec_a, vec_b, dim);
float dot = lembed_dot_product(vec_a, vec_b, dim);
float dist = lembed_euclidean_distance(vec_a, vec_b, dim);
```

---

### Version

```c
#include <libembedding/config.h>
const char* version = lembed_version();  /* e.g. "1.6.0" */
```

---

### Memory Management

The library allocates output buffers internally. Always free them with the matching free function:

| Allocator | Free function |
|---|---|
| `lembed_text_embedding_embed()` | `lembed_embeddings_free(&result)` |
| `lembed_sparse_text_embedding_embed()` | `lembed_sparse_embeddings_free(&result)` |
| `lembed_image_embedding_embed_*()` | `lembed_embeddings_free(&result)` |
| `lembed_reranker_rerank()` | `lembed_rerank_results_free(&result)` |
| `lembed_text_embedding_create()` | `lembed_text_embedding_free(ctx)` |
| `lembed_ensure_*_model()` | `lembed_free_string(path)` |

---

### Environment Variables

| Variable | Purpose |
|---|---|
| `LIBEMBEDDING_CACHE_DIR` | Override default model cache directory |
| `FASTEMBED_CACHE_DIR` | Alternative cache dir (compatibility with fastembed) |
| `HF_ENDPOINT` | Custom HuggingFace Hub endpoint URL |
| `LIBEMBEDDING_DOWNLOAD_STALL_TIMEOUT` | Seconds without any byte received before a download is aborted and retried (default 30; up to 3 attempts) |
| `ORT_DISABLE_TELEMETRY` | ONNX Runtime telemetry. libembedding sets it to `1` when unset; set it to `0` to keep ORT's telemetry |
| `LIBEMBEDDING_VERBOSE` | `1` prints diagnostics on stderr (autotune progress, auto model selection, cache cleanup dry runs); silent by default |
| `LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES` | `1` loads the registry models whose licence is not MIT-compatible (`jina-reranker-v2-base-multilingual`, CC-BY-NC-4.0; `embeddinggemma-300m`, Gemma), refused by default |
| `LIBEMBEDDING_NO_PROGRESS` | Python only. `1`, `true`, `yes` or `on` hides the download progress bar when `show_download_progress` is left to its default (`None`) |
| `HF_HUB_DISABLE_PROGRESS_BARS` | Python only. Same effect as `LIBEMBEDDING_NO_PROGRESS`, honoured for consistency with the HuggingFace tools |
| `ONNXRUNTIME_ROOT` | Path to ONNX Runtime installation (for CMake) |

**Download progress bar (Python).** Since 2.0.2, `show_download_progress`
defaults to `None` in every Python class that downloads models
(`TextEmbedding`, `SparseTextEmbedding`, `ImageEmbedding`, `Reranker`,
`MultiVectorEmbedding`, `TextEmbeddingPool`): the bar shows only when
`sys.stderr` is a terminal and neither variable above is set to a true value,
so a library, a service or CI no longer print it. Pass `True` or `False` to
force the choice. The C API default (`show_download_progress = 1`) is unchanged.

**No telemetry.** libembedding sends nothing anywhere. ONNX Runtime 1.31 does:
its official Linux and macOS builds, bundled in the wheels, report a hashed
device id, model file names and hashes and run durations to Microsoft by
default. libembedding turns that off before its first ONNX Runtime call
(`ORT_DISABLE_TELEMETRY=1`, plus `DisableTelemetryEvents()` for the Windows ETW
provider), unless you set `ORT_DISABLE_TELEMETRY` yourself.

---

## Compile-Time Configuration

Define these **before** including any libembedding header:

```c
#define LIBEMBEDDING_NO_DOWNLOAD  // Disable model downloading (offline only)
#define LIBEMBEDDING_NO_IMAGE     // Disable image embedding (removes stb dependency)
```

Or via CMake:

```bash
cmake .. -DLIBEMBEDDING_NO_DOWNLOAD=ON -DLIBEMBEDDING_NO_IMAGE=ON
```

CMake options:

| Option | Default | Description |
|---|---|---|
| `LIBEMBEDDING_NO_DOWNLOAD` | OFF | Disable model downloading (offline-only) |
| `LIBEMBEDDING_NO_IMAGE` | OFF | Disable image embedding (removes stb_image dependency) |
| `LIBEMBEDDING_BUILD_SHARED` | OFF | Build shared library / DLL (required for Python bindings) |
| `LIBEMBEDDING_BUILD_BENCHMARKS` | OFF | Build benchmark executables |
| `LIBEMBEDDING_BUILD_TESTS` | ON | Build unit tests |

---

## Benchmarks

### Comparison with other implementations — not published

An earlier version of this README published a table comparing libembedding C++,
libembedding Python, fastembed-rs (Rust) and fastembed (Python), stated as
"measured on Apple M-series (macOS arm64)" and claiming 5-8x faster throughput,
8.6x lower single-text latency and 3.5x less memory than fastembed.

**That table has been removed.** All four measurement harnesses hardcoded
`"platform": "macOS arm64"` in their output, so every run — including Windows
ones — reported itself as an Apple Silicon measurement. The `platform` field
could not serve as evidence of provenance, and the maintainer has no Mac to
reproduce the figures on. The claims are therefore unverified and withdrawn;
the table and the reasoning are archived at
`docs/archive/benchmarks/cross-implementation-macos-claim/`.

The harnesses now report the real platform, so the comparison can be re-measured
and published with traceable provenance. Until then, treat any cross-implementation
speed claim about libembedding as unsubstantiated.

### Quantization — measured and reproducible

The quantization benchmark below is the one published comparison whose provenance
is verifiable: the environment block records host, CPU, ONNX Runtime version and
execution provider, and the weight dtypes are read from the ONNX files themselves.


### Quantization: FP32 vs INT8

Measured by `benchmarks/quantization/bench_quantization.py` on 2026-10-02
(host `PC_Asus`, Windows 11 AMD64, **Intel Core i7-1065G7**, **ONNX Runtime
1.29.0**, `CPUExecutionProvider`, Python 3.12.10, libembedding 1.8.0). Corpus of
1,000 texts (50 warmup + 950 timed), models pre-cached. Each variant runs in its
own subprocess, so peak RSS is attributable to the configuration that produced
it.

| Model | Variant | docs/s | Peak MB | Weight MB |
|-------|---------|--------|---------|-----------|
| MiniLM FP32 | `none` | 100 | 206 | 86 |
| MiniLM INT8 | `dynamic` | 172 | 118 | 22 |
| BGE FP32 | `none` | 51 | 249 | 127 |
| BGE INT8 | `dynamic` | 104 | 120 | 32 |

> **On an Intel Core i7-1065G7 CPU, INT8 ONNX models reduced model size by
> ~4x, reduced peak memory by ~2x, and increased throughput by ~1.7-2.0x
> compared to FP32 models.**

Best measured throughput per variant, rounded; the exact same-batch numbers are
in the per-batch tables below. Every number is backed by a `_quantized` weight
file whose initializer dtypes were read and recorded in the report — the FP16 trap
described further down could not have passed unnoticed.

The full method, with every mode measured at every batch size and each quantized
variant compared against the FP32 baseline **at the same batch size** — comparing
a batch-64 variant to a batch-8 baseline would measure the batch size, not the
quantization:

| Model | Variant | Weight size | Throughput | Peak RAM | vs FP32 (same batch) |
|-------|---------|-------------|------------|----------|---------|
| `all-MiniLM-L6-v2` | FP32 (`none`) | 86.2 MB | 90.5 docs/s @ batch 64 | 206 MB | -- |
| `all-MiniLM-L6-v2` | INT8 (`dynamic`) | **21.9 MB** (3.9x smaller) | **151.7 docs/s** @ batch 64 | **117 MB** | **1.7x faster**, 1.8x less RAM |
| `bge-small-en-v1.5` | FP32 (`none`) | 126.9 MB | 47.4 docs/s @ batch 64 | 249 MB | -- |
| `bge-small-en-v1.5` | INT8 (`dynamic`) | **32.2 MB** (3.9x smaller) | **95.5 docs/s** @ batch 64 | **120 MB** | **2.0x faster**, 2.1x less RAM |
| `bge-small-en-v1.5` | **FP16** (`LEMBED_QUANTIZATION_FP16`) | 63.4 MB (2.0x smaller) | 5.0 docs/s @ batch 64 | 177 MB | **9.5x slower**, 1.4x less RAM |

**Dynamic INT8 is the win on both models**, and it wins on every axis at once:
1.7x faster on MiniLM, 2.0x faster on BGE, 3.9x smaller on disk, and 1.8 to 2.1x
less resident memory. Nothing here is a trade-off except the accuracy, which this
benchmark does not measure.

> **One more trap, and it is a naming problem.** The four `Qdrant/*-onnx-Q`
> registry entries — `bge-small-en-v1.5` among them — ship **FP16** weights, not
> INT8: every one of their 149 initializers is `FLOAT16` and they carry an
> ORT-optimized graph (`Attention` + `SkipLayerNormalization` + `FastGelu` fused).
> They used to declare `LEMBED_QUANTIZATION_STATIC` and be described as
> "Quantized", so `quantization="static"` handed back float16 weights — 9.5x
> *slower* than FP32, which is what a reader of an earlier version of this table
> would conclude about "INT8". FP16 is the pathological case on a CPU without
> native FP16 arithmetic: it halves the file, then converts back to FP32 to
> compute. The registry now declares these `LEMBED_QUANTIZATION_FP16`, the
> descriptions say FP16, and `quantization="static"` correctly fails with
> `ModelNotFoundError` rather than silently returning float16.
>
> The genuine INT8 export of `bge-small-en-v1.5` is
> `onnx-community/bge-small-en-v1.5-ONNX` (`onnx/model_quantized.onnx`, 33 MB,
> 144 `INT8` + 6 `UINT8` initializers, 72 `MatMulInteger` fed by 48
> `DynamicQuantizeLinear`). It is registered as
> `LEMBED_TEXT_BGE_SMALL_EN_V15_INT8` and is what the INT8 row above measures.
>
> Run `python benchmarks/verify_quantization_modes.py` to check every registry
> entry's declared mode against the dtypes actually present in its file. It
> reports 0 mismatches; before the `fp16` fix it reported 4.

- **Accuracy is not measured here.** Dynamic INT8 embeddings vary slightly with
  batch composition (cosine ~0.984 vs the FP32 baseline). Validate on your own
  corpus before switching a quality-critical index.
- **Peak RAM is a real measurement now.** Each configuration ran alone, so the
  high-water mark is attributable. It exceeds the weight file because ONNX Runtime
  memory-maps the file and allocates its own arena on top — but the *difference*
  between configurations is real, and it moves in the same direction as the weight
  file for both models.
- **The reliable win is disk, cache and download footprint** -- the practical
  constraint for container images, air-gapped installs and cold starts.

#### Full per-batch results

`BAAI/bge-small-en-v1.5`:

| Batch | Variant | docs/s | ms/doc | Weights | Peak RAM | vs FP32 |
|-------|---------|--------|--------|---------|----------|---------|
| 8 | FP32 (`none`) | 48.2 | 20.75 | 126.9 MB | 249 MB | -- |
| 8 | INT8 (`dynamic`) | 98.0 | 10.21 | 32.2 MB | 120 MB | 2.0x faster |
| 8 | FP16 | 5.0 | 198.99 | 63.4 MB | 178 MB | 9.6x slower |
| 32 | FP32 (`none`) | 50.5 | 19.82 | 126.9 MB | 249 MB | -- |
| 32 | INT8 (`dynamic`) | 103.5 | 9.66 | 32.2 MB | 120 MB | 2.0x faster |
| 32 | FP16 | 5.0 | 201.47 | 63.4 MB | 177 MB | 10.1x slower |
| 64 | FP32 (`none`) | 47.4 | 21.10 | 126.9 MB | 249 MB | -- |
| 64 | INT8 (`dynamic`) | 95.5 | 10.47 | 32.2 MB | 120 MB | 2.0x faster |
| 64 | FP16 | 5.0 | 199.18 | 63.4 MB | 177 MB | 9.5x slower |
| 128 | FP32 (`none`) | 47.8 | 20.91 | 126.9 MB | 249 MB | -- |
| 128 | INT8 (`dynamic`) | 90.5 | 11.06 | 32.2 MB | 120 MB | 1.9x faster |
| 128 | FP16 | 5.0 | 200.67 | 63.4 MB | 178 MB | 9.6x slower |

`sentence-transformers/all-MiniLM-L6-v2`:

| Batch | Variant | docs/s | ms/doc | Weights | Peak RAM | vs FP32 |
|-------|---------|--------|--------|---------|----------|---------|
| 8 | FP32 (`none`) | 97.1 | 10.30 | 86.2 MB | 206 MB | -- |
| 8 | INT8 (`dynamic`) | 172.4 | 5.80 | 21.9 MB | 118 MB | 1.8x faster |
| 32 | FP32 (`none`) | 96.3 | 10.38 | 86.2 MB | 206 MB | -- |
| 32 | INT8 (`dynamic`) | 165.0 | 6.06 | 21.9 MB | 118 MB | 1.7x faster |
| 64 | FP32 (`none`) | 90.5 | 11.05 | 86.2 MB | 206 MB | -- |
| 64 | INT8 (`dynamic`) | 151.7 | 6.59 | 21.9 MB | 117 MB | 1.7x faster |
| 128 | FP32 (`none`) | 99.6 | 10.04 | 86.2 MB | 206 MB | -- |
| 128 | INT8 (`dynamic`) | 164.0 | 6.10 | 21.9 MB | 118 MB | 1.6x faster |

#### How to read these numbers

- **Peak RAM is measured, not dismissed.** Every configuration ran in its own
  process, so the resident high-water mark belongs to that configuration. It
  exceeds the weight file because ONNX Runtime memory-maps the file and
  allocates its own arena on top -- 118 MB for a 21.9 MB file, 249 MB for a
  126.9 MB file -- but the *difference* between configurations is real.
- **Run-to-run variance is around 10%.** The MiniLM FP32 batch-64 baseline has
  measured 82.7, 89.0, 90.5 and 99.6 docs/s across four runs on the same machine.
  Treat the small differences as noise and the order-of-magnitude ones
  (1.7x, 2.0x, 9.5x) as real; the tables print two decimals because the raw run
  does, not because the third digit is meaningful.
- **Every configuration ran on the same runtime.** The report records
  `onnxruntime` and `execution_provider` per configuration and fails loudly if
  they differ, because quantized throughput depends on the runtime as much as on
  the weights. It also records the initializer dtypes found in each weights file,
  so a mislabelled variant cannot enter the tables unnoticed.
- **The quantized path is stable across batch sizes here** (142.8 to 159.5 docs/s
  on MiniLM, 83.1 to 94.7 on BGE), so the batch size is not what drives the
  comparison. An earlier run showed MiniLM `dynamic` collapsing to 112.1 docs/s
  at batch 128; that has not reproduced, and it is the kind of outlier the
  ~10% variance note explains.
- **Not every mode exists for every model.** The registry now offers exactly
  `dynamic` (real INT8) for MiniLM, and `none` + `dynamic` + `fp16` for
  `bge-small-en-v1.5`. No model has a `static` (INT8-with-calibration) entry.
  Absent combinations are reported as *not measured* with the available modes
  listed, never as a failed run.
- **`quantization=` selects the weights, not just the session options.** Each
  quantized sibling is its own registry entry with its own `model_file`, and the
  requested mode is resolved *before* the session is created. When a model has no
  entry in that mode, creation fails with `LEMBED_ERROR_MODEL_NOT_FOUND` (Python:
  `ModelNotFoundError`) naming the modes the model actually has:

  ```python
  from libembedding import TextEmbedding

  # Resolved to the registry entry that provides the requested mode
  TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", quantization="dynamic")
  TextEmbedding("BAAI/bge-small-en-v1.5", quantization="dynamic")   # real INT8
  TextEmbedding("BAAI/bge-small-en-v1.5", quantization="fp16")      # float16

  # Naming the repo directly is equivalent and unambiguous -- this is what the
  # benchmark does
  TextEmbedding("Xenova/all-MiniLM-L6-v2", quantization="dynamic")
  TextEmbedding("onnx-community/bge-small-en-v1.5-ONNX", quantization="dynamic")
  ```

  Asking for a mode a model does not have is an error, not a silent fallback:

  ```python
  TextEmbedding("BAAI/bge-small-en-v1.5", quantization="static")
  # ModelNotFoundError: Model 'BAAI/bge-small-en-v1.5' has no 'static'
  # variant (available: dynamic, fp16, none)
  ```

  In C, either the `_Q` enum or the `quantization` field of the v2 options selects
  the entry:

  ```c
  opts.model = LEMBED_TEXT_BGE_SMALL_EN_V15_Q;   /* or LEMBED_TEXT_ALL_MINILM_L6_V2_Q */
  ```

  This resolution did not always exist: the mode used to be stamped on the context
  without changing the loaded file. That is why the archived 2026-09-27 benchmark is
  void — it measured the same FP32 weights under three labels, and the 2026-09-29
  run published before the fix is void too. The 2026-10-02 run above is the first
  one that both resolves registry entries and measures a genuine INT8 file.

  - **`preferred_quantization="auto"` measures and picks for you.** The variants the
  registry actually ships are benchmarked once per (model, machine, library
  version), the winner is cached, and later loads read the cache:

  ```python
  from libembedding import TextEmbedding

  m = TextEmbedding("BAAI/bge-small-en-v1.5", preferred_quantization="auto")
  m.quantization         # 'dynamic'
  m.quantization_reason  # '1.69x the fp32 variant (15 -> 26 docs/s)'
  ```

  Measured on an i7-1065G7:

  | Variant | docs/s | Weights | Decision |
  |---|---|---|---|
  | FP32 | 15.1 | 126.9 MB | baseline |
  | **INT8 dynamic** | **25.6** (1.7x) | **32.2 MB** (3.9x smaller) | **selected** |
  | FP16 | 2.5 (6x slower) | 63.4 MB | rejected |

  > **These numbers are not comparable with the tables above.** Auto-selection
  > measures a fixed 16-document synthetic corpus, because that is what runs once
  > per machine and then gets cached. The batch tables above use 950 timed real
  > texts. Same machine, same weights, 50.5 docs/s against 15.1 for FP32 — the
  > gap is the corpus, not a regression. What the selection compares is the
  > *ratio* between variants, and that holds either way.

  The rule, in order:

  1. no measurable FP32 baseline → FP32;
  2. a variant must beat FP32 by **more than 5 %** — under that, the difference is
     inside the noise of a short benchmark and a weights swap is not worth it;
  3. **dynamic INT8 is preferred**: another variant must beat it by **more than
     15 %** to take over, because it is the safer of the quantized options quality
     wise. FP16, at 6x slower on a CPU without native FP16 arithmetic, never comes
     close.

  Two implementation points worth knowing:

  - **The cache key is the hardware fingerprint.** It is baked into the file name
    (CPU, ONNX Runtime version, library version) and the entry identity is
    re-checked on read, so a decision measured on another machine is never served.
    The `quantization=` field of the entry is the *result*, not part of the key.
    `clear_autotune_cache(model_name)` invalidates it, along with the rest of that
    model's tuning entries.
  - **Cost: ~3.5 s on the very first load of a model, then free.** The variants
    are not comparable in price — FP16 was 6x slower than INT8 on the same machine
    and would have dominated the whole selection — so measurement runs in two
    phases: a probe bounded to 4 documents *and* 250 ms per variant that drops the
    clear losers, then a full measurement of the survivors only. The warmup is a
    2-document slice, not the whole corpus. A surviving variant is therefore loaded
    twice, once to probe and once to measure; the probe session is freed first so
    the two never sit in memory at the same time, but the weights file is read
    twice. That only happens on a cache miss.
  - **AUTO never downloads anything to measure it**, and neither does the decision
    it reaches: a variant whose weights are absent from disk is skipped. If no FP32
    baseline can be measured, the entry you asked for is kept rather than silently
    promoted to FP32.

  The decision rule is a pure function separated from the measurement, so it is
  covered by unit tests that run in milliseconds without a model
  (`tests/test_quantization_auto.cpp`).

  In C, `LEMBED_QUANTIZATION_AUTO` in the v2 options resolves the same way, and
  `lembed_quantization_auto_select()` exposes the measurement directly:

  ```c
  lembed_quantization_choice_t choice;
  if (lembed_quantization_auto_select(LEMBED_TEXT_BGE_SMALL_EN_V15,
                                      /*threads*/ 0, /*batch*/ 32,
                                      /*num_docs*/ 0, /*dry_run*/ 0,
                                      &choice) == LEMBED_OK) {
      /* choice.quantization, choice.reason, choice.measured[] */
  }
  ```

- **`quantization="auto"` is still a no-op for weights**, and stays that way on
  purpose: it loads the FP32 default and `.quantization` reports `"auto"`. Use
  `preferred_quantization="auto"` for a measured decision. Also note
  `Reranker(quantization=...)` does not resolve a variant: pass the name of
  the quantized entry, `jinaai/jina-reranker-v1-turbo-en-quantized`.

- **Accuracy is not measured here.** Dynamic INT8 embeddings vary slightly with
  batch composition (cosine ~0.984 vs the FP32 baseline). Validate on your own
  corpus before switching a quality-critical index.

Full report, including the machine block, archived verbatim at
`docs/archive/benchmarks/quantization-2026-10-02/` — every figure above is
traceable to it line by line. `benchmarks/quantization/results.html` is only the
benchmark's output path and is overwritten by each run. Earlier runs are archived
in `docs/archive/benchmarks/quantization-2026-09-27/`,
`quantization-2026-09-29/` and `quantization-2026-09-30/`; all three are void —
the first measured FP32 weights under three labels, the second predates the
variant-selection fix, and the third measured FP16 files while calling them
INT8. An incomplete run is archived in
`docs/archive/benchmarks/quantization-2026-09-30-partial/`.

### Reproducing benchmarks

```bash
# C++, Rust, and fastembed (Python) benchmarks
cd benchmarks
pip3 install fastembed
cd bench_fastembed_rs && cargo build --release && cd ..
cd .. && mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DLIBEMBEDDING_BUILD_BENCHMARKS=ON -DLIBEMBEDDING_BUILD_SHARED=ON
cmake --build . --parallel
cd ../benchmarks && ./run_benchmarks.sh

# Python bindings vs fastembed
pip install libembedding-ng
PYTHONPATH=../python/src python3 bench_python_compare.py
```

### Reproducing the quantization benchmark

Each variant runs in its own subprocess, so peak memory is attributable and one
crashing configuration cannot take the run down:

```bash
# From the repository root
python benchmarks/quantization/bench_quantization.py --num-texts 1000

# Restrict to one model / one mode
python benchmarks/quantization/bench_quantization.py \
  --models BAAI/bge-small-en-v1.5 --quantizations none static
```

Writes `benchmarks/quantization/results.json` and `results.html`. Run it on an
otherwise idle machine: the comparison is only meaningful if the FP32 baseline
and the quantized variants see the same conditions.

---

## Performance Characteristics

Based on comprehensive benchmarks (Intel i7-1065G7, Windows 11):

### Key Findings

- **Python bindings add ~13% overhead** compared to native C++ (4.4ms vs 3.9ms single-text)
- **Request-level parallelism** (multiple ONNX sessions) significantly outperforms ORT intra-op threading on small Transformers
- **Dynamic INT8 quantized models** (`DynamicQuantizeLinear` in the graph) compute their int8 scale over the whole batch, so batching them would make a vector depend on its neighbours (cosine down to 0.970). They run one input per ONNX call instead: texts and reranker pairs since 1.17, images since 2.0
- **ONNX Runtime memory** stabilizes after warmup (~70 MB) with no observable growth
- **Throughput is strongly dependent on input length** - always interpret docs/s together with token counts

### Optimal Configuration for CPU

| Parameter | Recommended | Why |
|-----------|-------------|-----|
| `workers` | 8 (or CPU cores) | Request-level parallelism |
| `threads` | 1 per worker | Avoids ORT intra-op contention |
| `batch_size` | 32-64 | Balances throughput/latency |

### Text Length Impact (MiniLM-L6-v2, 8 workers)

| Tokens | Docs/s | ms/text |
|--------|--------|---------|
| 16 | 166 | 6.0 |
| 64 | 59 | 16.9 |
| 128 | 31 | 32.6 |
| 256 | 15 | 68.6 |

### Model Comparison (8 workers, ~16 tok/text)

| Model | Docs/s | RAM | Deterministic |
|-------|--------|-----|---------------|
| MiniLM-L6-v2-Q | 474-696 | 230 MB | ~1.6% variance |
| MiniLM-L6-v2 | 305-361 | 740 MB | Yes |
| BGE-small-en | 143-150 | 1.1 GB | Yes |

### Python Multi-Worker Pool

```python
from libembedding import TextEmbeddingPool

# 8 workers = ~4x throughput vs single session
pool = TextEmbeddingPool("sentence-transformers/all-MiniLM-L6-v2", workers=8)
embeddings = pool.embed(texts)
pool.close()
```

| Config | Docs/s | Speedup |
|--------|--------|---------|
| Single (4 threads) | 94 | 1.0x |
| Pool (8 workers) | 180 | ~4x |

---

## Architecture

```
                     +-----------------------+
                     |   libembedding.h      |  <-- single include
                     |   (umbrella header)   |
                     +-----------+-----------+
                                 |
       +--------+--------+---+---+---+--------+--------+
       |        |        |       |   |        |        |
    types.h  error.h  model   text  image  sparse  reranker.h
                     registry emb.  emb.   emb.
                        .h    .h    .h     .h
                               |       |        |
                     +---------+-----------+-----------+
                     |       detail/ (C++ internals)   |
                     |                                 |
                     |  onnx_session_impl.hpp          |
                     |  llama_session_impl.hpp (llama.cpp) |
                     |  tokenizer_impl.hpp (built-in)  |
                     |  pooling.hpp / normalize.hpp    |
                     |  downloader_impl.hpp            |
                     |  sparse_postprocess.hpp         |
                     |  image_preprocess.hpp           |
                     +---------------------------------+
                                 |
                     +-----------+-----------+-----------+
                     |    External deps      |           |
                     |  ONNX Runtime (C API) |  llama.cpp  |
                     |  cJSON (bundled)      |  (optional) |
                     |  stb_image (bundled)  |           |
                     |  libcurl (optional)   |           |
                     +-----------------------------+--------+
```

---

### Python llama.cpp Example

```python
from libembedding import TextEmbedding, LlamaError

# Load a GGUF model (requires build with llama.cpp support)
try:
    model = TextEmbedding.from_gguf(
        "Xenova/all-MiniLM-L6-v2-GGUF",
        filename="all-MiniLM-L6-v2-Q4_K_M.gguf",
        provider="llama.cpp",
        n_gpu_layers=0,
    )
    embeddings = model.embed(["Hello world"])
except LlamaError as e:
    print(f"llama.cpp error: {e}")
    print(f"Details: {e.last_error}")
```

The `LlamaError` exception is raised for llama.cpp-specific failures. Use `TextEmbedding.supports_llamacpp()` to check at runtime.

---

## Documentation

Full documentation is available on **GitHub Pages** (bilingual FR/EN):

- **English**: https://dorel14.github.io/libembedding-ng/
- **Français**: https://dorel14.github.io/libembedding-ng/

The docs cover installation, quick start, API reference, model catalog, performance tuning, and advanced usage (local models, providers, cache, offline mode, GGUF/llama.cpp, LRU cache, dynamic scheduler, FAST/BALANCED/QUALITY modes).

### LLM-friendly docs (`llm.txt`)

A concise project summary and a complete documentation dump are available at the
repository root for LLM consumption:

- **`llm.txt`** — concise summary, key links, and quick-start snippets
- **`llm_full.txt`** — full concatenated documentation (README + all FR/EN doc pages + code examples)

These files are **auto-generated** by `scripts/generate_llm_docs.py` and
committed by the [Generate LLM Documentation](.github/workflows/generate-llm-txt.yml)
GitHub Actions workflow on every push that changes docs or the README.

---

## License

MIT
