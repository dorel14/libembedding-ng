---
nav_exclude: true
---

# Available models

libembedding ships with a registry of pre-configured models. You can list them dynamically from Python:

> **Android and iOS:** only light models (≤ 150 MB) load by name, and
> `list_*_models()` returns only those. See
> [Platforms — mobile model limit](platforms.html).

> **Licence column:** the licence was read on each model's HuggingFace card
> (survey of 2026-11-14). A downloaded model keeps its own licence, independent of
> libembedding's MIT licence. When the repository actually downloaded is a conversion
> with no licence tag (Xenova, Qdrant, onnx-community…), it inherits the licence of the
> original model, shown in parentheses.

```python
import libembedding

for m in libembedding.list_text_models():
    print(f"{m.model_name:45} dim={m.dim:<5} {m.pooling} quant={m.quantization}")
```

## Text models (45 models)

> **Truncation length.** Without an explicit `max_length`, an ONNX text model truncates
> at the `max_seq_length` of its `sentence_bert_config.json`, like SentenceTransformers
> and FastEmbed: 256 for `all-MiniLM-L6-v2`, 128 for `all-MiniLM-L12-v2` and both
> `paraphrase-multilingual-*` models, 384 for `all-mpnet-base-v2`, 512 for BGE, E5, MxBai
> and Arctic, 8192 for BGE-M3, GTE, Nomic, Jina and ModernBERT. Priority: explicit
> `max_length`, then `sentence_bert_config.json` when it sits in the model directory
> (local directory or cache), then the registry value (`max_tokens`, shown by
> `list_text_models()`), then `max_position_embeddings` of `config.json` for a local
> directory. These models used to truncate at 512: vectors of texts longer than 256
> (resp. 128, 384) tokens change and now line up with SentenceTransformers.

### English — BGE

| HuggingFace name | Dim | Pooling | Quantization | Licence |
|------------------|-----|---------|--------------|---------|
| `BAAI/bge-small-en-v1.5` | 384 | CLS | none | MIT (BAAI/bge-small-en-v1.5) |
| `BAAI/bge-small-en-v1.5` | 384 | CLS | static | MIT |
| `BAAI/bge-small-en-v1.5` | 384 | CLS | dynamic | MIT (BAAI/bge-small-en-v1.5) |
| `BAAI/bge-base-en-v1.5` | 768 | CLS | none | MIT |
| `BAAI/bge-base-en-v1.5` | 768 | CLS | static | MIT |
| `BAAI/bge-large-en-v1.5` | 1024 | CLS | none | MIT (BAAI/bge-large-en-v1.5) |
| `BAAI/bge-large-en-v1.5` | 1024 | CLS | static | MIT (BAAI/bge-large-en-v1.5) |

### English — MiniLM / MPNet

| HuggingFace name | Dim | Pooling | Quantization | Licence |
|------------------|-----|---------|--------------|---------|
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Mean | none | Apache-2.0 |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Mean | dynamic | Apache-2.0 |
| `sentence-transformers/all-MiniLM-L12-v2` | 384 | Mean | none | Apache-2.0 (sentence-transformers/all-MiniLM-L12-v2) |
| `sentence-transformers/all-MiniLM-L12-v2` | 384 | Mean | dynamic | Apache-2.0 (sentence-transformers/all-MiniLM-L12-v2) |
| `sentence-transformers/all-mpnet-base-v2` | 768 | Mean | none | Apache-2.0 (sentence-transformers/all-mpnet-base-v2) |

### Multilingual — E5 / MiniLM / MPNet

| HuggingFace name | Dim | Pooling | Quantization | Licence |
|------------------|-----|---------|--------------|---------|
| `intfloat/multilingual-e5-small` | 384 | Mean | none | MIT |
| `intfloat/multilingual-e5-base` | 768 | Mean | none | MIT |
| `intfloat/multilingual-e5-large` | 1024 | Mean | none | MIT |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | Mean | none | Apache-2.0 (sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | Mean | static | Apache-2.0 |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 768 | Mean | none | Apache-2.0 (sentence-transformers/paraphrase-multilingual-mpnet-base-v2) |

### Chinese — BGE

| HuggingFace name | Dim | Pooling | Quantization | Licence |
|------------------|-----|---------|--------------|---------|
| `BAAI/bge-small-zh-v1.5` | 512 | CLS | none | MIT (BAAI/bge-small-zh-v1.5) |
| `BAAI/bge-large-zh-v1.5` | 1024 | CLS | none | MIT (BAAI/bge-large-zh-v1.5) |

### Multilingual — BGE-M3 / ModernBERT

| HuggingFace name | Dim | Pooling | Quantization | Licence |
|------------------|-----|---------|--------------|---------|
| `BAAI/bge-m3` | 1024 | CLS | none | MIT |
| `lightonai/modernbert-embed-large` | 1024 | Mean | none | Apache-2.0 |

### Nomic

| HuggingFace name | Dim | Pooling | Quantization | Context | Licence |
|------------------|-----|---------|--------------|---------|---------|
| `nomic-ai/nomic-embed-text-v1` | 768 | Mean | none | 8192 | Apache-2.0 |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | Mean | none | 8192 | Apache-2.0 |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | Mean | dynamic | 8192 | Apache-2.0 |

### GTE (Alibaba)

| HuggingFace name | Dim | Pooling | Quantization | Context | Licence |
|------------------|-----|---------|--------------|---------|---------|
| `Alibaba-NLP/gte-base-en-v1.5` | 768 | CLS | none | 8192 | Apache-2.0 |
| `Alibaba-NLP/gte-base-en-v1.5` | 768 | CLS | dynamic | 8192 | Apache-2.0 |
| `Alibaba-NLP/gte-large-en-v1.5` | 1024 | CLS | none | 8192 | Apache-2.0 |
| `Alibaba-NLP/gte-large-en-v1.5` | 1024 | CLS | dynamic | 8192 | Apache-2.0 |

### MixedBread

| HuggingFace name | Dim | Pooling | Quantization | Licence |
|------------------|-----|---------|--------------|---------|
| `mixedbread-ai/mxbai-embed-large-v1` | 1024 | CLS | none | Apache-2.0 |
| `mixedbread-ai/mxbai-embed-large-v1` | 1024 | CLS | dynamic | Apache-2.0 |

### CLIP

| HuggingFace name | Dim | Pooling | Quantization | Note | Licence |
|------------------|-----|---------|--------------|------|---------|
| `openai/clip-vit-base-patch32` | 512 | Mean | none | CLIP text encoder | MIT (OpenAI CLIP repository; the HF card has no tag) |

### Jina

| HuggingFace name | Dim | Pooling | Quantization | Context | Licence |
|------------------|-----|---------|--------------|---------|---------|
| `jinaai/jina-embeddings-v2-base-en` | 768 | Mean | none | 8192 | Apache-2.0 |
| `jinaai/jina-embeddings-v2-base-code` | 768 | Mean | none | 8192 | Apache-2.0 |

### EmbeddingGemma (Google)

| HuggingFace name | Dim | Pooling | Quantization | Context | Licence |
|------------------|-----|---------|--------------|---------|---------|
| `google/embeddinggemma-300m` | 768 | Mean | none | 2048 | ⚠ Gemma Terms of Use (not OSI) |

> **Warning:** the project accepts only MIT-compatible licences. The Gemma licence is
> not an OSI licence (the `google/embeddinggemma-300m` repository is gated; the model is
> downloaded through `onnx-community/embeddinggemma-300m-ONNX`). It is therefore refused
> by default (`LEMBED_ERROR_UNSUPPORTED`, before any download);
> `LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES=1` loads it anyway, once you have read its
> licence. It is also left out of `list_text_models()` unless that variable is set.

### Snowflake Arctic

| HuggingFace name | Dim | Pooling | Quantization | Licence |
|------------------|-----|---------|--------------|---------|
| `snowflake/snowflake-arctic-embed-xs` | 384 | CLS | none | Apache-2.0 |
| `snowflake/snowflake-arctic-embed-xs` | 384 | CLS | dynamic | Apache-2.0 |
| `snowflake/snowflake-arctic-embed-s` | 384 | CLS | none | Apache-2.0 |
| `snowflake/snowflake-arctic-embed-s` | 384 | CLS | dynamic | Apache-2.0 |
| `snowflake/snowflake-arctic-embed-m` | 768 | CLS | none | Apache-2.0 |
| `snowflake/snowflake-arctic-embed-m` | 768 | CLS | dynamic | Apache-2.0 |
| `snowflake/snowflake-arctic-embed-m-long` | 768 | CLS | none | Apache-2.0 |
| `snowflake/snowflake-arctic-embed-m-long` | 768 | CLS | dynamic | Apache-2.0 |
| `snowflake/snowflake-arctic-embed-l` | 1024 | CLS | none | Apache-2.0 |
| `snowflake/snowflake-arctic-embed-l` | 1024 | CLS | dynamic | Apache-2.0 |

> **Note:** Variants suffixed with `_Q` use quantization (static or dynamic) to reduce model size — 2 to 4x on dense text embeddings, per the [quantization benchmark](performance_tuning.html#quantization-fp32-vs-int8) — at the cost of slight accuracy loss. The throughput effect depends on the model and on the weights' actual format, and must be measured, not assumed. Two traps: the `_Q` suffix and the "quantized" label often mean **FP16**, not INT8 — initializers can be `FLOAT16`, which is the case for all four `Qdrant/*-onnx-Q` entries. On the reference CPU (Intel Core i7-1065G7, ONNX Runtime 1.29.0), dynamic INT8 came out **1.7x faster** than FP32 on MiniLM and **2.0x** on BGE, with 3.9x less disk and 1.8-2.1x less peak RAM; the BGE `_Q` entry, being FP16, came out **9.5x slower**. Benchmark your own model before choosing.

---

## Image models (6 models)

| HuggingFace name | Dim | Description | Licence |
|------------------|-----|-------------|---------|
| `openai/clip-vit-base-patch32` | 512 | CLIP ViT-B/32 (default) | MIT (OpenAI CLIP repository) |
| `microsoft/resnet-50` | 2048 | ResNet-50 | Apache-2.0 |
| `open-metric-learning/unicom-vit-b-16` | 768 | Unicom ViT-B/16 | MIT |
| `open-metric-learning/unicom-vit-b-32` | 512 | Unicom ViT-B/32 | MIT |
| `nomic-ai/nomic-embed-vision-v1.5` | 768 | Nomic embed vision v1.5 | Apache-2.0 |
| `Xenova/clip-vit-base-patch32` | 512 | CLIP ViT-B/32 INT8 quantized | MIT |

### Image preprocessing

Each image model follows the recipe of its HuggingFace
`preprocessor_config.json`, to the pixel:

| Model | Resize | Crop | Mean / std |
|-------|--------|------|------------|
| CLIP ViT-B/32 (FP32 and INT8), Unicom B/16 and B/32 | shortest edge to 224, ratio kept | centre 224 | CLIP |
| ResNet-50 | shortest edge to 256 (224 / `crop_pct` 0.875) | centre 224 | ImageNet |
| Nomic embed vision v1.5 | exact 224 × 224, ratio not kept | centre 224 | CLIP |

The filter is Pillow's bicubic (`resample: 3`), reproduced exactly; transparency
is composited on white, as `transformers` does. On PNG files the vectors are
those of the same ONNX file fed by the `transformers` image processor (cosine
1.0000). JPEG files keep a small gap from the decoder (stb_image here, libjpeg
in Pillow): cosine ≥ 0.9997 in FP32, 0.994 on the INT8 CLIP.

A local folder (`create_from_path`) reads its own `preprocessor_config.json`
(`image_mean`, `image_std`, `size`, `crop_size`, `crop_pct`, `resample`).
Without that file, or when its recipe cannot be reproduced (non-square resize
or crop, no crop), it keeps the former recipe: ImageNet mean and std, shortest
edge to 224, stb filter.

> **Breaking change in 2.0.0: image vectors change.** Up to 1.18.x, every model got the
> ImageNet normalisation and a filter that differs from Pillow's (cosine 0.81
> to 0.997 against the reference, depending on model and image). Image indexes
> built with an earlier version must be rebuilt.

The INT8 CLIP (`Xenova/clip-vit-base-patch32`) quantizes its activations at run
time (`DynamicQuantizeLinear`): the scale is computed over the whole batch, so
batching it would make an image's vector depend on its neighbours (cosine 0.98
to 0.99 between a batch of 5 and the image alone). Since 2.0.0 such a model runs
one image per ONNX call, whatever the batch size, and is labelled `dynamic`.

nomic-embed-vision-v1.5 returns its unpooled hidden states; the library keeps the
first (CLS) token of each image, as the model card does. It runs since 2.0.0
(cosine ≥ 0.99995 against the reference).

---

## GGUF models (llama.cpp backend)

GGUF models are loaded by file path or HuggingFace repo + file (not by enum). They use
the llama.cpp backend. The registry below (`lembed_list_gguf_models()`, source:
`include/libembedding/detail/gguf_registry_impl.hpp`) lists the files that were checked.

| Registry name | Original model | GGUF repository | Quant. | Dim | Size | Licence |
|---|---|---|---|---|---|---|
| `Snowflake-XS-Q4` (default) | `snowflake/snowflake-arctic-embed-xs` | `ChristianAzinn/snowflake-arctic-embed-xs-gguf` | Q4_K_M | 384 | ~20 MB | Apache-2.0 |
| `MiniLM-L6-Q4` | `sentence-transformers/all-MiniLM-L6-v2` | `second-state/All-MiniLM-L6-v2-Embedding-GGUF` | Q4_K_M | 384 | ~20 MB | Apache-2.0 |
| `MiniLM-L6-Q8` | `sentence-transformers/all-MiniLM-L6-v2` | `second-state/All-MiniLM-L6-v2-Embedding-GGUF` | Q8_0 | 384 | ~24 MB | Apache-2.0 |
| `Snowflake-S-Q4` | `snowflake/snowflake-arctic-embed-s` | `ChristianAzinn/snowflake-arctic-embed-s-gguf` | Q4_K_M | 384 | ~28 MB | Apache-2.0 |
| `E5-small-Q4` | `intfloat/e5-small-v2` | `ChristianAzinn/e5-small-v2-gguf` | Q4_K_M | 384 | ~28 MB | MIT |
| `GIST-small-Q4` | `avsolatorio/GIST-small-Embedding-v0` | `ChristianAzinn/gist-small-embedding-v0-gguf` | Q4_K_M | 384 | ~28 MB | MIT |
| `BGE-Reranker-v2-M3` (reranker, default) | `BAAI/bge-reranker-v2-m3` | `smarttasks/bge-reranker-v2-m3-GGUF` | Q4_K_M | — | ~438 MB | Apache-2.0 |
| `BGE-Reranker-Base` (reranker) | `BAAI/bge-reranker-base` | `sinjab/bge-reranker-base-Q4_K_M-GGUF` | Q4_K_M | — | ~219 MB | MIT (conversion tagged Apache-2.0) |
| `BGE-Reranker-Large` (reranker) | `BAAI/bge-reranker-large` | `sinjab/bge-reranker-large-Q4_K_M-GGUF` | Q4_K_M | — | ~407 MB | MIT (conversion tagged Apache-2.0) |
| `Qwen3-Reranker-0.6B` (reranker) | `Qwen/Qwen3-Reranker-0.6B` | `sinjab/Qwen3-Reranker-0.6B-Q4_K_M-GGUF` | Q4_K_M | — | ~396 MB | Apache-2.0 — **not supported yet** (decoder-only, `LEMBED_ERROR_UNSUPPORTED` at create), planned for 1.17 |
| `Jina-Reranker-v1-Turbo-En` (reranker) | `jinaai/jina-reranker-v1-turbo-en` | `sinjab/jina-reranker-v1-turbo-en-Q8_0-GGUF` | Q8_0 | — | ~36 MB | Apache-2.0 — **refused** (`LEMBED_ERROR_UNSUPPORTED` at create): its scores were wrong (Pearson 0.78 against ONNX) because llama.cpp tokenizes it with GPT-2 byte-level splitting, while the model's own tokenizer is a Whitespace BPE. Use the ONNX model. |

Any other GGUF file can still be loaded by path; the registry only records files that were checked.

Browse the full registry at runtime:

```python
import libembedding
# Note: GGUF models are listed via lembed_list_gguf_models() in C
```

```c
#include <libembedding/gguf_registry.h>

const lembed_gguf_model_info_t* models;
int count;
lembed_list_gguf_models(&models, &count);
for (int i = 0; i < count; i++) {
    printf("%-24s dim=%-4d quality=%.3f\n",
           models[i]->name, models[i]->dim, models[i]->quality_mteb);
}
```

---

## Sparse models (3 models)

| HuggingFace name | Dim | Max tokens | Description | Licence |
|------------------|-----|-----------|-------------|---------|
| `prithivida/Splade_PP_en_v1` | variable | 512 | SPLADE++ v1 (default) | Apache-2.0 |
| `BAAI/bge-m3` | variable | 8192 | BGE-M3, 100+ languages: lexical weights from its sparse head, one per token of the text (French Alloprof nDCG@10 0.524, 0.54 docs/s on 2 vCPUs) | MIT |
| `dorel14/Splade_PP_en_v1-int8` | variable | 512 | SPLADE++ v1 in INT8: 2.5 times faster on CPU, same quality | Apache-2.0 |
| `dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8` | variable | 512 | OpenSearch multilingual v1 in INT8: 15 languages including French, inference-free queries | Apache-2.0 |

**For non-English text, take `dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8`.**
It is OpenSearch's multilingual model, exported to ONNX and quantized to INT8 by
[dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8](https://github.com/dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8).
The FFN projection of layer 9 stays in FP32, because it carries most of the quantization
error. The model is 503 MB.

It is asymmetric: documents go through the model (`embed()`), queries do not.
`query_embed()` weights the query's tokens with `idf.json`, without running the model.
Encoding queries with `embed()` costs 5 points of nDCG@10.

Measurements (#220) on `mteb/AlloprofRetrieval` (French), 300 queries and 1,000 documents,
on 2 vCPUs:

| | nDCG@10 | Recall@100 | docs/s |
|---|---:|---:|---:|
| BM25 | 0.429 | 0.803 | — |
| English SPLADE++ INT8 | 0.317 | 0.770 | 2.1 |
| OpenSearch FP32 | 0.549 | 0.883 | 1.2 |
| OpenSearch INT8 (registry) | 0.540 | 0.887 | 4.4 |

`embed(..., prune_ratio=0.1)` halves the terms per document for 0.1 point of nDCG@10.
Special tokens are dropped from document vectors, as in training.

`dorel14/Splade_PP_en_v1-int8` is the same model with its MatMul weights in INT8 (per
channel, dynamic activations): 206 MB instead of 532. It is built and checked by
[dorel14/splade-pp-en-v1-int8](https://github.com/dorel14/splade-pp-en-v1-int8).
BEIR SciFact (300 queries, 1,000 documents): nDCG@10 0.8136 against 0.8110 in FP32.
Its term weights differ slightly from FP32 (cosine 0.997): encode documents and queries
with the same model, and rebuild an existing index. It runs one text per ONNX call, like
any dynamic INT8 model (see [Quantization](quantization.md)).

> **Note:** Sparse embeddings have no fixed dimension. The returned dimension equals the number of active tokens in the vocabulary.

### Sparse GGUF models (1 model)

Run by libembedding's own ggml runtime, not llama.cpp. Listed by
`lembed_list_sparse_gguf_models()`; in Python, pass the registry name.

| Registry name | File | Size | Licence | Validation |
|---------------|------|------|---------|------------|
| `SPLADE-PP-En-v1-GGUF` | `cstr/splade-pp-en-v1-GGUF`, `splade-pp-en-v1-q8_0.gguf` | ~112 MB | Apache-2.0 | cosine ≥ 0.995 against the ONNX `prithivida/Splade_PP_en_v1` (measured min 0.9998) |

```python
from libembedding import SparseTextEmbedding
model = SparseTextEmbedding("SPLADE-PP-En-v1-GGUF")   # downloads the Q8_0 file
```

The name is matched exactly (case-insensitive): `"Splade_PP_en_v1"` and the
other names of the ONNX model keep loading the ONNX model.

---

## Reranker models (8 models)

| HuggingFace name | Max tokens | Description | Licence |
|------------------|-----------|-------------|---------|
| `BAAI/bge-reranker-base` | 512 | BGE Reranker base (default) | MIT |
| `BAAI/bge-reranker-v2-m3` | 512 | Multilingual BGE Reranker v2 | Apache-2.0 (BAAI/bge-reranker-v2-m3) |
| `jinaai/jina-reranker-v1-turbo-en` | 8192 | Jina Reranker v1 turbo English | Apache-2.0 |
| `jinaai/jina-reranker-v2-base-multilingual` | 8192 | Jina Reranker v2 multilingual | ⚠ CC-BY-NC-4.0, non-commercial |
| `jinaai/jina-reranker-v1-turbo-en` (quantized) | 8192 | Jina Reranker v1 turbo (INT8) | Apache-2.0 |
| `Alibaba-NLP/gte-multilingual-reranker-base` | 8192 | GTE multilingual (70+ languages), dynamic INT8 | Apache-2.0 |
| `Horizon-Labs/multilingual-reranker-small` | 512 | Horizon Labs multilingual small (40+ languages), INT8 embeddings | Apache-2.0 |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | 512 | mMiniLMv2 L12 (14 languages), dynamic INT8, the fastest multilingual one | Apache-2.0 (trained on MS MARCO translations) |

> **Multilingual reranker on a small CPU** (#203): `Alibaba-NLP/gte-multilingual-reranker-base`
> (306M parameters, XLM-R tokenizer, 325 MB dynamic INT8 file) ranks 20 short French
> passages in 0.8 s on 2 cores, against 5 to 6 s for `BAAI/bge-reranker-v2-m3`. On BEIR
> SciFact (top 20 of bge-small-en) it gives the best nDCG@10 measured among the
> registry models: 0.7380, against 0.7341 for bge-reranker-v2-m3 Q4_K_M (top 10),
> 0.7320 for jina-reranker-v1-turbo INT8 and 0.7127 without a reranker
> (`benchmarks/reranking/results_beir_multilingual.md`). The INT8 is dynamic: one pair
> per run, for reproducible scores (T46).
>
> `Horizon-Labs/multilingual-reranker-small` (#206, 141M parameters, 268 MB) is on par:
> nDCG@10 0.7370 on the same SciFact candidates. On an i7-1065G7 (4 cores) it ranks 20 short
> French passages in 1.0 to 1.1 s, against 1.1 to 1.2 s for gte, but loads more slowly (3.5 s
> against 1.5 s: its tokenizer has 580,000 merges). It covers 40+ languages and 512 tokens
> per pair by default; prefer gte for more languages.
>
> `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (118M parameters, 119 MB) is for **short
> passages under a tight latency**: 20 French passages of about 90 characters take 213 ms on
> 2 cores of an i7-1065G7, against 535 ms for gte. Its quality depends on the texts:
>
> | Top 20 reranked | Short memories, French (MRR) | Short memories, English (MRR) | Alloprof, French (nDCG@10) |
> |---|---:|---:|---:|
> | No reranker (BM25 + e5-small) | 0.800 | 0.789 | 0.382 |
> | gte-multilingual-reranker-base | 0.801 | 0.844 | 0.470 |
> | mMiniLMv2-L12 | 0.827 | 0.837 | 0.414 |
>
> Prefer gte for long or specialised texts: on Alloprof (150 school questions, 1,000
> documents) the mMiniLM gain is within noise. Short memories: 50 queries per language, so
> one query is worth 0.02. Measured on 2026-12-28.

> **Warning:** the project accepts only MIT-compatible licences. The CC-BY-NC-4.0 licence
> of `jinaai/jina-reranker-v2-base-multilingual` is not (the model card restricts it to
> research and evaluation). It is therefore refused by default
> (`LEMBED_ERROR_UNSUPPORTED`, before any download);
> `LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES=1` loads it anyway, once you have read its
> licence. It is also left out of `list_reranker_models()` unless that variable is set.

---

## Multi-vector models (1 model)

| HuggingFace name | Dim | Max tokens (document) | Size | Description | Licence |
|------------------|-----|-----------------------|------|-------------|---------|
| `answerdotai/answerai-colbert-small-v1` | 96 | 300 | 127 MB | ColBERT (late interaction), English, ONNX FP32 (`vespa_colbert.onnx`) | Apache-2.0 |

`MultiVectorEmbedding("answerdotai/answerai-colbert-small-v1")` downloads
`vespa_colbert.onnx`, `tokenizer.json` and `onnx_config.json` into the cache on first
use (same `cache_dir`, `offline` and `show_download_progress` options as the other
models). An existing local directory of that name wins over the registry. List:
`libembedding.list_multivector_models()` or `MultiVectorEmbedding.list_supported_models()`;
in C: `lembed_list_multivector_models()`, `lembed_ensure_multivector_model()`.

---

## Compatibility matrix (reference validation)

A model is *validated* only once libembedding reproduces a reference. The reference
is the **same ONNX file** run with Python `onnxruntime`, fed with the ids, attention
mask and token types of HuggingFace `tokenizers`, then pooled and normalised as the
registry entry says. Weights and runtime are shared, so the gap measured here comes
from libembedding's tokenizer, input packing and pooling only. The test is
`python/tests/test_model_reference.py` (marker `network`, skipped when the model is
not cached or `onnxruntime`/`tokenizers` are missing); the report is regenerated with
`python python/tests/model_reference.py --json report.json`.

Corpus: the 54 texts of `tests/data/tokenizer/corpus.json` (English, accented Latin,
Vietnamese, Greek, Cyrillic, Arabic, Hebrew, Devanagari, CJK, Korean, Thai, emoji,
punctuation, combining marks, full-width) plus a text of more than 512 tokens.
Truncation is set to 512 on both sides. Measured with the WordPiece normalisation fix
of PR #62 (0 id mismatches against HF on the corpus).

Status on the minimum cosine: **validated** >= 0.999, **degraded** 0.99 to 0.999,
**broken** < 0.99. Measured on 2026-11-22, after the Unigram (PR #68), byte-level BPE
(PR #79) and `Whitespace` BPE (PR #97) tokenizers; quantized siblings in the same row.
The larger models (up to 2.3 GB) were measured on 2026-12-07; their baselines are in
`python/tests/data/model_baselines.json`.

| Model | Tokenizer family | Min / mean cosine (all) | English min | Status |
|---|---|---|---|---|
| all-MiniLM-L6-v2, L12-v2 | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| bge-small-en-v1.5, bge-base-en-v1.5 | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| nomic-embed-text-v1.5 | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| nomic-embed-text-v1 | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| mxbai-embed-large-v1 (FP32 and quantized) | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| gte-base-en-v1.5, gte-large-en-v1.5 (FP32 and quantized) | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| snowflake-arctic-embed-xs / s / m / m-long / l | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| all-mpnet-base-v2 | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| bge-large-en-v1.5 (FP32 and optimized), bge-small-zh-v1.5, bge-large-zh-v1.5 | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| jina-embeddings-v2-base-en | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| Splade_PP_en_v1 (sparse, cosine of the vectors) | WordPiece | 1.000 / 1.000 | 1.000 | validated |
| paraphrase-multilingual-MiniLM-L12-v2, paraphrase-multilingual-mpnet-base-v2 | Unigram (SentencePiece) | 1.000 / 1.000 | 1.000 | validated |
| multilingual-e5-small / base / large | Unigram (SentencePiece) | 1.000 / 1.000 | 1.000 | validated |
| bge-m3 (dense and sparse; sparse compared with FlagEmbedding's lexical weights) | Unigram (SentencePiece) | 1.000 / 1.000 | 1.000 | validated; sparse correct since #221 (before: the SPLADE recipe read over the 1024 hidden dimensions, vectors unrelated to the text) |
| clip-vit-base-patch32 (text) | BPE byte-level | 1.000 / 1.000 | 1.000 | validated |
| jina-embeddings-v2-base-code | BPE byte-level | 1.000 / 1.000 | 1.000 | validated |
| modernbert-embed-large | BPE byte-level | 1.000 / 1.000 | 1.000 | validated since 2.0.4 (before: mean 0.70, BPE merges written as `["a", "b"]` pairs were ignored) |
| jina-reranker-v1-turbo-en (reranker, Pearson of the scores; quantized 0.99996) | BPE (not byte-level, `Whitespace`) | 1.000 | n/a | validated |
| bge-reranker-base, bge-reranker-v2-m3 (reranker, Pearson of the scores) | Unigram (SentencePiece) | 1.000 | n/a | validated |
| gte-multilingual-reranker-base INT8 (reranker, Pearson of the scores, French, German, Spanish, Russian and Chinese pairs included) | Unigram (SentencePiece) | 1.000 | n/a | validated (#203) |
| Horizon-Labs/multilingual-reranker-small INT8 embeddings (reranker, Pearson of the scores, same pairs) | BPE (SentencePiece-style) | 1.000 | n/a | validated (#206) |
| mmarco-mMiniLMv2-L12-H384-v1 INT8 (reranker, Pearson of the scores, same pairs) | Unigram (SentencePiece) | 1.000 | n/a | validated |

Reading: **every measured model matches the reference** on the whole multilingual
corpus, whatever the tokenizer family (WordPiece, Unigram, byte-level BPE, `Whitespace`
BPE). The reranker (ONNX and GGUF) encodes a real pair, like HF (GGUF builds it from
the vocabulary's special tokens); its reference is the raw logit over 8 pairs,
Russian and Chinese included.

**Added tokens** (`added_tokens` of `tokenizer.json`) are cut out of the text as HF does,
for every family. Tokens with `normalized: false` (most special tokens) are matched in the
raw text, the others after normalisation, longest match first, with `lstrip`, `rstrip`
and `single_word` honoured. Before this fix (#206), ModernBERT tokenized its 109 tokens for
runs of spaces and markers (`|||IP_ADDRESS|||`) as plain text: any text with double
spaces, indented code or aligned columns got other ids than in HF. Likewise, a literal
`[SEP]` or `<mask>` was split character by character in the other families. The fidelity
corpus covers these cases since then.

Not measured here: embeddinggemma-300m and jina-reranker-v2-base-multilingual, whose
licences are not MIT-compatible (the download is refused), and the GGUF models. The
image models have their own baselines in the same file.

## Querying model information

### From Python

```python
import libembedding

# List all models in a category
text_models = libembedding.list_text_models()
sparse_models = libembedding.list_sparse_models()
image_models = libembedding.list_image_models()
reranker_models = libembedding.list_reranker_models()
multivector_models = libembedding.list_multivector_models()

# Inspect a specific model
for m in text_models:
    if m.model_name == "BAAI/bge-small-en-v1.5":
        print(f"dim={m.dim}, max_tokens={m.max_tokens}, pooling={m.pooling}")
        break
```

### From C

```c
#include <libembedding/model_registry.h>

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
```
