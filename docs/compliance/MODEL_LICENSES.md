---
layout: default
title: Model licences
nav_exclude: true
---

# Model licences

No model file is part of the repository or the wheels. libembedding downloads each
model on first use, from the Hugging Face repository listed below, into the local
cache; the tokenizer and configuration files come from the same repository. Each
model stays under its own licence, which applies to whoever downloads and uses it.
Check the model card before a commercial deployment. This page is documentation, not
legal advice.

Licences come from the Hugging Face API (`cardData.license`) and the official model
cards, read on 2026-12-08. "none" means the download repository declares no licence;
the licence of the source model is then the reference.

## Licence guard

`include/libembedding/detail/download_manager.hpp` refuses to download two entries
whose terms are not compatible with the project's MIT licence, unless
`LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES=1` is set:

| Entry | Licence |
|---|---|
| `jinaai/jina-reranker-v2-base-multilingual` | CC-BY-NC-4.0 (non-commercial) |
| `onnx-community/embeddinggemma-300m-ONNX` | Gemma Terms of Use |

ADR-004 plans to remove both from the registry; they are still listed in 2.0.4.

## ONNX registry (`include/libembedding/model_registry.h`)

| Kind | Model | Download repository | Source model licence | Download repo licence |
|---|---|---|---|---|
| text | all-MiniLM-L6-v2 | Qdrant/all-MiniLM-L6-v2-onnx; Xenova/all-MiniLM-L6-v2 (int8) | Apache-2.0 | Apache-2.0 |
| text | all-MiniLM-L12-v2 | Xenova/all-MiniLM-L12-v2 | Apache-2.0 | none |
| text | all-mpnet-base-v2 | Xenova/all-mpnet-base-v2 | Apache-2.0 | none |
| text | bge-base-en-v1.5 | Xenova/bge-base-en-v1.5; Qdrant/bge-base-en-v1.5-onnx-Q | MIT | MIT |
| text | bge-large-en-v1.5 | Xenova/bge-large-en-v1.5; Qdrant/bge-large-en-v1.5-onnx-Q | MIT | none |
| text | bge-small-en-v1.5 | Xenova/…; Qdrant/…-onnx-Q; onnx-community/bge-small-en-v1.5-ONNX | MIT | none / MIT / none |
| text | bge-small-zh-v1.5, bge-large-zh-v1.5 | Xenova/… | MIT | none |
| text, sparse | bge-m3 | BAAI/bge-m3 | MIT | — |
| text | nomic-embed-text-v1, v1.5 | nomic-ai/… | Apache-2.0 | — |
| text | paraphrase-multilingual-MiniLM-L12-v2 | Xenova/…; Qdrant/…-onnx-Q | Apache-2.0 | none / Apache-2.0 |
| text | paraphrase-multilingual-mpnet-base-v2 | Xenova/… | Apache-2.0 | none |
| text | modernbert-embed-large | lightonai/… | Apache-2.0 | — |
| text | multilingual-e5-small, -base | intfloat/… | MIT | — |
| text | multilingual-e5-large | Qdrant/multilingual-e5-large-onnx | MIT | MIT |
| text | mxbai-embed-large-v1 | mixedbread-ai/… | Apache-2.0 | — |
| text | gte-base-en-v1.5, gte-large-en-v1.5 | Alibaba-NLP/… | Apache-2.0 | — |
| text | jina-embeddings-v2-base-en, -base-code | jinaai/… | Apache-2.0 | — |
| text | snowflake-arctic-embed-xs | Snowflake/… | Apache-2.0 (stated in the model card's licence section) | — |
| text | snowflake-arctic-embed-s, -m, -m-long, -l | Snowflake/… | Apache-2.0 | — |
| text | clip-vit-base-patch32 (text) | Qdrant/clip-ViT-B-32-text | see CLIP below | MIT |
| text | embeddinggemma-300m | onnx-community/embeddinggemma-300m-ONNX | Gemma Terms (**blocked**) | Gemma Terms |
| sparse | Splade_PP_en_v1 | Qdrant/Splade_PP_en_v1 | Apache-2.0 | Apache-2.0 |
| multivector | answerai-colbert-small-v1 | answerdotai/… | Apache-2.0 | — |
| image | clip-vit-base-patch32 | Qdrant/clip-ViT-B-32-vision | see CLIP below | MIT |
| image | clip-vit-base-patch32-quantized | Xenova/clip-vit-base-patch32 | see CLIP below | MIT |
| image | resnet-50 | Qdrant/resnet50-onnx | Apache-2.0 (Microsoft) | Apache-2.0 |
| image | unicom-vit-b-16, -b-32 | Qdrant/Unicom-ViT-B-16, -B-32 | MIT (deepglint/unicom code); the original model repositories are no longer accessible | MIT |
| image | nomic-embed-vision-v1.5 | nomic-ai/… | Apache-2.0 | — |
| reranker | bge-reranker-base | BAAI/… | MIT | — |
| reranker | bge-reranker-v2-m3 | rozgo/bge-reranker-v2-m3 (third-party ONNX export) | Apache-2.0 | none |
| reranker | jina-reranker-v1-turbo-en (+ int8) | jinaai/… | Apache-2.0 | — |
| reranker | jina-reranker-v2-base-multilingual | jinaai/… | CC-BY-NC-4.0 (**blocked**) | — |
| reranker | gte-multilingual-reranker-base (int8) | onnx-community/gte-multilingual-reranker-base (third-party ONNX export) | Apache-2.0 | none |
| reranker | multilingual-reranker-small (int8 embeddings) | Horizon-Labs/multilingual-reranker-small | Apache-2.0 (base model mmBERT-small: MIT) | — |
| reranker | mmarco-mMiniLMv2-L12-H384-v1 (int8) | cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | Apache-2.0 (see Training data below) | — |

## GGUF registry (`include/libembedding/detail/gguf_registry_impl.hpp`)

| Entry | Download repository | Repo licence | Source model licence |
|---|---|---|---|
| Snowflake-XS-Q4, Snowflake-S-Q4 | ChristianAzinn/snowflake-arctic-embed-{xs,s}-gguf | Apache-2.0 | Apache-2.0 |
| MiniLM-L6-Q4, -Q8 | second-state/All-MiniLM-L6-v2-Embedding-GGUF | Apache-2.0 | Apache-2.0 |
| E5-small-Q4 | ChristianAzinn/e5-small-v2-gguf | MIT | MIT |
| GIST-small-Q4 | ChristianAzinn/gist-small-embedding-v0-gguf | MIT | MIT |
| BGE-Reranker-v2-M3 | smarttasks/bge-reranker-v2-m3-GGUF | Apache-2.0 | Apache-2.0 |
| BGE-Reranker-Base, -Large | sinjab/bge-reranker-{base,large}-Q4_K_M-GGUF | Apache-2.0 | MIT (BAAI; the MIT notice still applies) |
| Qwen3-Reranker-0.6B (refused at load: decoder) | sinjab/Qwen3-Reranker-0.6B-Q4_K_M-GGUF | Apache-2.0 | Apache-2.0 |
| Jina-Reranker-v1-Turbo-En (refused at load, #168) | sinjab/jina-reranker-v1-turbo-en-Q8_0-GGUF | Apache-2.0 | Apache-2.0 |
| SPLADE-PP-En-v1-GGUF | cstr/splade-pp-en-v1-GGUF | Apache-2.0 | Apache-2.0 |

Quantizing or converting a model does not change its licence.

## Points of attention

- **CLIP** (`openai/clip-vit-base-patch32`, three entries). The model card declares
  no licence (the OpenAI CLIP code is MIT), and states that "any deployed use case of
  the model, whether commercial or not, is currently out of scope". Read it before
  deploying the CLIP entries; nomic-embed-vision-v1.5 (Apache-2.0) is an alternative
  for image embeddings.
- **bge-reranker-v2-m3 (ONNX)** is downloaded from a third-party export
  (`rozgo/bge-reranker-v2-m3`) that declares no licence. The source model is
  Apache-2.0 (BAAI).
- **gte-multilingual-reranker-base** is downloaded from the `onnx-community` export,
  which declares no licence either. The source model is Apache-2.0 (Alibaba-NLP).
- **Undeclared download repositories** (Xenova and two others above): the
  licence of the source model applies.
- **Unicom**: the original model repositories are no longer accessible; the only
  licence evidence is the Qdrant export (MIT) and the deepglint/unicom code (MIT).
- **Training data**: ResNet-50 is trained on ImageNet, CLIP and Unicom on large web
  image sets. mmarco-mMiniLMv2-L12-H384-v1 is trained on translations of MS MARCO, a
  dataset published for non-commercial research. Their licences cover the weights; the
  status of the training data is outside this audit.

## Adding a model to a registry

A new entry needs a licence compatible with MIT (MIT, Apache-2.0, BSD and similar),
declared on the model card or in the repository, and a row in this file. Prefer the
official repository, or an export that declares the licence of its source.
