---
layout: default
title: Source provenance
nav_exclude: true
---

# Source provenance

Audit of `dev` at version 2.0.4 (December 2026), from the Git history and the source
headers. Documentation, not legal advice.

## Upstream fork

The repository started as a fork of
[pacifio/libembedding](https://github.com/pacifio/libembedding), MIT licence, by
Adib Mohsin: two commits in March and April 2026 (`a4cdd4b2` "init lib",
`d8d4e7d7` "python lib"). Development continued in this fork from August 2026.

About 6 to 9 % of today's source lines still come from those two commits (3.6k
to 5.2k lines out of about 61k in `include/`, `python/`, `tests/`, `cmake/`,
`scripts/` and `examples/`, depending on whether moved lines are followed). They
are concentrated in the first public headers and the earliest tests and examples:

| File | Share from upstream |
|---|---|
| `include/libembedding/detail/pooling.hpp` | 88 % |
| `include/libembedding/detail/normalize.hpp` | 80 % |
| `include/libembedding/detail/batch.hpp` | 71 % |
| `include/libembedding/error.h` | 69 % |
| `include/libembedding/types.h` | 57 % |
| `include/libembedding/model_registry.h` | 46 % |
| `include/libembedding/image_embedding.h`, `text_embedding.h`, `sparse_text_embedding.h`, `libembedding.h`, `downloader.h`, `config.h` | 7 to 39 % |
| `include/libembedding/detail/tokenizer_impl.hpp`, `downloader_impl.hpp`, `image_preprocess.hpp`, `sparse_postprocess.hpp` | 11 to 29 % |
| `cmake/FindONNXRuntime.cmake`, `CMakeLists.txt` | 57 %, 12 % |
| `python/src/libembedding/` (`exceptions.py`, `_status.py`, `models.py`, `image_embedding.py`, others) | 3 to 56 % |
| `examples/basic_embedding.cpp`, `batch_embedding.cpp`, `python/example.py`; several early tests; `benchmarks/corpus.txt` | most of each file |

That code stays under its MIT licence, with Adib's copyright notice in
[LICENSE](../../LICENSE). The headers of the files that are mostly his name him
as an author.

## Code derived from other projects

| Code | Follows | Licence | Notice |
|---|---|---|---|
| Image resampler and alpha compositing, `include/libembedding/detail/image_preprocess.hpp` | Pillow `src/libImaging/Resample.c` and `AlphaComposite.c` (same algorithm, constants and fixed-point arithmetic, rewritten in C++) | MIT-CMU | file header; `python/licenses/Pillow.LICENSE` |
| Unicode tables, `detail/tokenizer_unicode.hpp`, `tokenizer_nfc.hpp`, `tokenizer_bytelevel.hpp` | generated from the Unicode Character Database 15.0 (via Python `unicodedata`) | Unicode License v3 | `python/licenses/Unicode.LICENSE` |
| In-house ggml BERT/SPLADE graph, `detail/gguf/gguf_bert_graph.hpp` | layer order of llama.cpp `src/models/bert.cpp`, on purpose, using the ggml API | MIT (llama.cpp) | `python/licenses/llama.cpp.LICENSE` |
| SentencePiece charsmap reader, `detail/tokenizer_unigram.hpp` | reads the darts-clone double array stored in `tokenizer.json` (format interoperability, about 40 lines) | — (darts-clone: BSD-2-Clause; SentencePiece: Apache-2.0) | not required for format interoperability |

The tokenizers (WordPiece, Unigram, BPE), the MaxSim kernels (scalar, AVX2,
AVX-512F), the ONNX protobuf reader, pooling, quantization detection and the Python
bindings are written in this repository. The tokenizers reimplement the behaviour of
HuggingFace `tokenizers` and are checked against its output; no source code of it is
copied.

## Vendored libraries (`third_party/`)

| Component | Version | Licence | Licence text |
|---|---|---|---|
| llama.cpp + ggml | v1.0.0 (b1b770d), pruned snapshot | MIT | `third_party/llama.cpp/LICENSE` |
| ↳ llamafile sgemm, YaRN rope (compiled into ggml-cpu) | — | MIT (own notices) | `python/licenses/llama.cpp-extra.LICENSE` |
| ↳ `vendor/` (nlohmann json, cpp-httplib, hash, miniaudio, …) | — | MIT / BSD-2 / public domain | in each folder; not compiled |
| ONNX Runtime | 1.31.0, headers only (binaries from NuGet at build time) | MIT, plus its third-party notices | shipped as `onnxruntime.LICENSE` and `onnxruntime.ThirdPartyNotices.txt` |
| cJSON | 1.7.19 | MIT | in the source header; `python/licenses/cJSON.LICENSE` |
| stb_image, stb_image_resize2 | 2.30, 2.18 | MIT or public domain | in the source; `python/licenses/stb.LICENSE` |
| libcurl headers | 8.21.0 | curl licence | shipped as `curl.COPYING` |

Built at wheel time, not vendored: libcurl 8.21.0 with Mbed TLS 3.6.7 (static, Linux,
Android, armv7l; Mbed TLS used under Apache-2.0), libcurl 8.23.0 and zlib from vcpkg
(Windows). The macOS wheel uses the system libcurl.

Known housekeeping items: `third_party/curl/include` also holds headers of libraries
that are not used (LibreSSL, libssh2, nghttp2/3, ngtcp2, zstd, brotli, zlib, libpsl),
and cJSON exists twice (`third_party/cJSON/` and `third_party/cJSON.c`).
