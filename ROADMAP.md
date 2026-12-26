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
- AVX2 path for `lembed_maxsim` (2.8 to 3.1 times faster on long documents), and an
  AVX-512F one (6 to 15 % faster than AVX2).
- Registry models checked against ONNX Runtime with the Hugging Face tokenizers (fidelity
  matrix in `docs/en/models.md`), and rerankers scored on BEIR SciFact and NFCorpus
  (`benchmarks/reranking/results_beir.md`).
- 2.1.0 (2026-12-09): the automatic model selection is stored and explained; quantization
  choice in `TextEmbeddingPool`.
- 2.2.0 (2026-12-26): gte-multilingual-reranker-base (70+ languages, Apache-2.0);
  `threads=0` means the usable physical cores on every backend; added tokens cut out of the
  text as Hugging Face does; long BPE pieces merged in O(n log n); models under a
  restricted licence left out of the listings.
- After 2.2.0: the sparse descriptor reports its vocabulary size, max pooling and the threads
  in use (#198); the `Reranker` docstrings state how calls behave between threads (#200);
  SentencePiece-style BPE tokenizer for mmBERT and Gemma models, token-exact with Hugging
  Face (#206).

## Next, in priority order

1. **Sparse throughput** ([#199](https://github.com/dorel14/libembedding-ng/issues/199))
   - A performance note for SPLADE on CPU: what to expect, and which settings do not matter.
   - A `quantization` option for sparse, if a dynamic INT8 file proves faster at equal quality.
2. **Optional**
   - Horizon-Labs/multilingual-reranker-small in the registry, now that its tokenizer is
     supported.
   - On Linux, return the memory of the parsed `tokenizer.json` to the system
     (`malloc_trim`), if a measurement on a whole session shows a gain.
   - bge-reranker-v2-m3 on the full 100 BEIR candidates, and a reranker path for
     decoder-only models (Qwen3).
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
