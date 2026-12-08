# Third-party components in the libembedding-ng wheels

libembedding-ng itself is under the MIT licence (`LICENSE`). Each wheel also
ships native code from the projects below; their licence texts are in this
directory (`<name>-<version>.dist-info/licenses/licenses/` once installed).

| Component | Licence | Wheels | Licence file |
|---|---|---|---|
| ONNX Runtime | MIT, with its own third-party notices | all | `onnxruntime.LICENSE`, `onnxruntime.ThirdPartyNotices.txt` |
| llama.cpp / ggml | MIT | all | `llama.cpp.LICENSE` |
| ggml-cpu: llamafile sgemm (Mozilla Foundation), YaRN rope (J. Quesnelle, B. Peng) | MIT | all | `llama.cpp-extra.LICENSE` |
| Image resampler and alpha compositing, following Pillow (inside libembedding) | MIT-CMU | all | `Pillow.LICENSE` |
| Tokenizer Unicode tables, generated from the Unicode Character Database (inside libembedding) | Unicode License v3 | all | `Unicode.LICENSE` |
| cJSON | MIT | all | `cJSON.LICENSE` |
| stb_image, stb_image_resize2 | MIT or public domain | all | `stb.LICENSE` |
| curl (libcurl, static, HTTP only) | curl licence (MIT-style) | Linux, Android | `curl.COPYING` |
| Mbed TLS (static) | Apache-2.0 (dual-licensed with GPL-2.0-or-later; used under Apache-2.0) | Linux, Android | `mbedtls.LICENSE` |
| curl (libcurl.dll, from vcpkg) | curl licence (MIT-style) | Windows | `curl.COPYING` |
| zlib (libz.dll, from vcpkg) | zlib licence | Windows | `zlib.LICENSE` |
| libgomp (GCC OpenMP runtime) | GPL-3.0-or-later WITH GCC-exception-3.1 | Linux | see below |

The macOS wheel uses the system libcurl and bundles no download library.

ONNX Runtime publishes no armv7l build: the Linux armv7l wheel bundles ONNX
Runtime compiled from the unmodified sources of the same release tag, with
its telemetry disabled at build time (`--no_telemetry`).

libgomp is grafted by auditwheel from the build toolchain, unmodified. The
GCC Runtime Library Exception 3.1 allows it to be distributed with programs
under any licence: <https://www.gnu.org/licenses/gcc-exception-3.1.html>.
The same exception covers the parts of libstdc++ and libgcc linked statically
into the Linux binaries. The Android binaries link LLVM libc++ statically
(Apache-2.0 WITH LLVM-exception). The Windows binaries need the Microsoft
Visual C++ Redistributable on the host; the wheel ships none of its DLLs.

The model files libembedding downloads at run time are not part of the wheels;
each comes with its own licence on its HuggingFace page.
