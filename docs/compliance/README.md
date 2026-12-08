---
layout: default
title: Licences and provenance
nav_exclude: true
---

# Licences and provenance

libembedding-ng is under the MIT licence ([LICENSE](../../LICENSE)). This folder
records what else applies to the code, the binary wheels, the models the library
downloads, and the data used by its tests and benchmarks. It comes from an audit of
version 2.0.4 (December 2026). It is documentation, not legal advice.

| Document | Covers |
|---|---|
| [PROVENANCE.md](PROVENANCE.md) | Where the source code comes from: the upstream fork, the code derived from other projects, the vendored libraries |
| [MODEL_LICENSES.md](MODEL_LICENSES.md) | Licence of every model in the registries, and of the repositories the files are downloaded from |
| [DATA_LICENSES.md](DATA_LICENSES.md) | Test fixtures, test images and benchmark corpora |
| [python/licenses/THIRD_PARTY_NOTICES.md](../../python/licenses/THIRD_PARTY_NOTICES.md) | Third-party code inside the wheels, with the licence texts next to it (shipped in every wheel) |
| [DCO.md](../../DCO.md), [CONTRIBUTING.md](../../CONTRIBUTING.md) | How contributions are licensed and what to declare |

## In short

- **Code.** MIT. The repository is a fork of `pacifio/libembedding` (MIT, Adib
  Mohsin), whose notice is kept in `LICENSE`. Part of the image preprocessing follows
  Pillow (MIT-CMU), and the tokenizer's Unicode tables come from the Unicode Character
  Database (Unicode License v3); both notices ship in the wheels.
- **Wheels.** They bundle ONNX Runtime, llama.cpp / ggml, cJSON, stb, libcurl (with
  Mbed TLS or zlib depending on the platform) and, on Linux, libgomp. All are
  permissive or come with a runtime exception; the licence texts are in
  `.dist-info/licenses/`.
- **Models.** No model is bundled. Each is downloaded on demand from Hugging Face and
  stays under its own licence, which the user accepts by downloading it. Two entries
  under non-MIT-compatible terms are blocked by default (see MODEL_LICENSES.md).
- **Data.** Test data are written or generated in the repository. Third-party
  benchmark corpora are downloaded at run time, not committed.
