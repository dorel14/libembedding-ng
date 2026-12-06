# Roadmap

Where libembedding-ng stands and where it goes next. Dates are release dates; the
detailed history is in [CHANGELOG.md](CHANGELOG.md).

## Shipped highlights

- Stable C, C++ and Python API: dense text, sparse, image, reranking, and ColBERT
  multi-vector (`lembed_multivector_*`, `lembed_maxsim`), with the answerai-colbert-small-v1
  registry entry.
- Two backends: ONNX Runtime 1.31.0 and llama.cpp v1.0.0 (GGUF), for dense text and
  reranking. Sparse works on ONNX and on GGUF through an in-house ggml runtime.
- Hugging Face-exact tokenizers: WordPiece, Unigram, byte-level BPE, `Whitespace`.
- Autotune for text, reranker, sparse and automatic quantisation; LRU cache.
- Runtime CPU dispatch of the ggml variants on Windows, Linux (x64, aarch64) and macOS
  (Apple Silicon variants and Accelerate BLAS). Wheels embed every variant.
- Seven wheels per release: manylinux x86_64, aarch64 and armv7l, macOS arm64,
  Windows amd64, Android arm64-v8a and x86_64.
- Python session router (`TextEmbeddingRouter`, `asyncio`) for concurrent requests.
  Measurements show it is fair under load (p99 at most 1.3 times p95, against 8 to 24 s
  for a plain `queue.Queue`) and that it adds 0.4 to 1.1 ms of hand-off cost per request
  when every session is busy.
- Benchmarks against SentenceTransformers, FastEmbed and pylate. In FP32 ONNX at batch 32,
  libembedding is 55 % faster than both SentenceTransformers and FastEmbed. ColBERT without
  query expansion is 28 % faster at batch 1 and 46 % faster at batch 32, with the same
  ranking (Spearman 1.0000). Methodology and raw tables: `benchmarks/`.
- AVX2 path for `lembed_maxsim` (2.8 to 3.1 times faster on long documents).

## Next, in priority order

1. **Performance**
   - Finish the CPU-dispatch follow-ups: load time with all ggml variants present, wheel
     size, and validation of the Linux variants under Intel SDE.
   - NEON and AVX-512 paths for `lembed_maxsim`.
2. **Quality**
   - Validate every registry model against its reference (a fidelity matrix:
     embeddings against ONNX or PyTorch, Recall@K).
   - Reranker nDCG and MRR on BEIR: done for SciFact and NFCorpus (T28,
     `benchmarks/reranking/results_beir.md`). Other bge-reranker-v2-m3 files (ONNX
     INT8 and FP16, GGUF Q8_0) compared: none justifies a registry change. Left:
     bge-reranker-v2-m3 on the full 100 candidates, and a reranker path for
     decoder-only models (Qwen3).
3. **Small and optional**
   - Report a loaded model's memory in `info()`, only if it needs no ABI change.

## Later (V2)

These need a new options struct or a new ADR, so they wait for a breaking release.

- A `backend` option for sparse embeddings, through a `lembed_sparse_options_v2_t`.
- Generalising the native GGUF runtime beyond BERT-family encoders.

## Out of scope

- Vector search: no ANN index, HNSW, IVF, PQ, sharding or top-K nearest neighbours.
- GPU backends (CUDA, DirectML, CoreML, TensorRT, Vulkan, Metal) until after 1.x.
- A general-purpose ML framework.

The architecture is described in [ARCHITECTURE.md](ARCHITECTURE.md), decisions in
[docs/adr/](docs/adr/README.md).
