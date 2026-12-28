---
title: Modèles
nav_order: 4
---

# Modèles disponibles

libembedding intègre un registre de modèles pré-configurés. Vous pouvez les lister dynamiquement depuis Python :

> **Android et iOS :** seuls les modèles légers (≤ 150 Mo) se chargent par nom,
> et `list_*_models()` ne renvoie qu'eux. Voir
> [Plateformes — limite des modèles sur mobile](platforms.html).

> **Colonne Licence :** la licence est lue sur la carte HuggingFace de chaque modèle
> (relevé du 2026-11-14). Un modèle téléchargé conserve sa propre licence, indépendante
> de la licence MIT de libembedding. Lorsque le dépôt réellement téléchargé est une
> conversion sans étiquette de licence (Xenova, Qdrant, onnx-community…), elle hérite de
> celle du modèle d'origine, indiqué entre parenthèses.

```python
import libembedding

for m in libembedding.list_text_models():
    print(f"{m.model_name:45} dim={m.dim:<5} {m.pooling} quant={m.quantization}")
```

## Modèles de texte (45 modèles)

> **Longueur de troncature.** Sans `max_length` explicite, un modèle texte ONNX tronque à
> la valeur `max_seq_length` de son `sentence_bert_config.json`, comme SentenceTransformers
> et FastEmbed : 256 pour `all-MiniLM-L6-v2`, 128 pour `all-MiniLM-L12-v2` et les deux
> `paraphrase-multilingual-*`, 384 pour `all-mpnet-base-v2`, 512 pour BGE, E5, MxBai et
> Arctic, 8192 pour BGE-M3, GTE, Nomic, Jina et ModernBERT. Ordre de priorité :
> `max_length` explicite, puis `sentence_bert_config.json` s'il se trouve dans le dossier
> du modèle (dossier local ou cache), puis la valeur du registre (`max_tokens`, visible
> dans `list_text_models()`), puis `max_position_embeddings` de `config.json` pour un
> dossier local. Avant la 1.17 ces modèles tronquaient à 512 : les vecteurs de textes de
> plus de 256 (resp. 128, 384) jetons changent, et s'alignent sur SentenceTransformers.

### Anglais — BGE

| Nom HuggingFace | Dim | Pooling | Quantification | Licence |
|-----------------|-----|---------|----------------|---------|
| `BAAI/bge-small-en-v1.5` | 384 | CLS | none | MIT (BAAI/bge-small-en-v1.5) |
| `BAAI/bge-small-en-v1.5` | 384 | CLS | static | MIT |
| `BAAI/bge-small-en-v1.5` | 384 | CLS | dynamic | MIT (BAAI/bge-small-en-v1.5) |
| `BAAI/bge-base-en-v1.5` | 768 | CLS | none | MIT |
| `BAAI/bge-base-en-v1.5` | 768 | CLS | static | MIT |
| `BAAI/bge-large-en-v1.5` | 1024 | CLS | none | MIT (BAAI/bge-large-en-v1.5) |
| `BAAI/bge-large-en-v1.5` | 1024 | CLS | static | MIT (BAAI/bge-large-en-v1.5) |

### Anglais — MiniLM / MPNet

| Nom HuggingFace | Dim | Pooling | Quantification | Licence |
|-----------------|-----|---------|----------------|---------|
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Mean | none | Apache-2.0 |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Mean | dynamic | Apache-2.0 |
| `sentence-transformers/all-MiniLM-L12-v2` | 384 | Mean | none | Apache-2.0 (sentence-transformers/all-MiniLM-L12-v2) |
| `sentence-transformers/all-MiniLM-L12-v2` | 384 | Mean | dynamic | Apache-2.0 (sentence-transformers/all-MiniLM-L12-v2) |
| `sentence-transformers/all-mpnet-base-v2` | 768 | Mean | none | Apache-2.0 (sentence-transformers/all-mpnet-base-v2) |

### Multilingue — E5 / MiniLM / MPNet

| Nom HuggingFace | Dim | Pooling | Quantification | Licence |
|-----------------|-----|---------|----------------|---------|
| `intfloat/multilingual-e5-small` | 384 | Mean | none | MIT |
| `intfloat/multilingual-e5-base` | 768 | Mean | none | MIT |
| `intfloat/multilingual-e5-large` | 1024 | Mean | none | MIT |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | Mean | none | Apache-2.0 (sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | Mean | static | Apache-2.0 |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 768 | Mean | none | Apache-2.0 (sentence-transformers/paraphrase-multilingual-mpnet-base-v2) |

### Chinois — BGE

| Nom HuggingFace | Dim | Pooling | Quantification | Licence |
|-----------------|-----|---------|----------------|---------|
| `BAAI/bge-small-zh-v1.5` | 512 | CLS | none | MIT (BAAI/bge-small-zh-v1.5) |
| `BAAI/bge-large-zh-v1.5` | 1024 | CLS | none | MIT (BAAI/bge-large-zh-v1.5) |

### Multilingue — BGE-M3 / ModernBERT

| Nom HuggingFace | Dim | Pooling | Quantification | Licence |
|-----------------|-----|---------|----------------|---------|
| `BAAI/bge-m3` | 1024 | CLS | none | MIT |
| `lightonai/modernbert-embed-large` | 1024 | Mean | none | Apache-2.0 |

### Nomic

| Nom HuggingFace | Dim | Pooling | Quantification | Context | Licence |
|-----------------|-----|---------|----------------|---------|---------|
| `nomic-ai/nomic-embed-text-v1` | 768 | Mean | none | 8192 | Apache-2.0 |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | Mean | none | 8192 | Apache-2.0 |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | Mean | dynamic | 8192 | Apache-2.0 |

### GTE (Alibaba)

| Nom HuggingFace | Dim | Pooling | Quantification | Context | Licence |
|-----------------|-----|---------|----------------|---------|---------|
| `Alibaba-NLP/gte-base-en-v1.5` | 768 | CLS | none | 8192 | Apache-2.0 |
| `Alibaba-NLP/gte-base-en-v1.5` | 768 | CLS | dynamic | 8192 | Apache-2.0 |
| `Alibaba-NLP/gte-large-en-v1.5` | 1024 | CLS | none | 8192 | Apache-2.0 |
| `Alibaba-NLP/gte-large-en-v1.5` | 1024 | CLS | dynamic | 8192 | Apache-2.0 |

### MixedBread

| Nom HuggingFace | Dim | Pooling | Quantification | Licence |
|-----------------|-----|---------|----------------|---------|
| `mixedbread-ai/mxbai-embed-large-v1` | 1024 | CLS | none | Apache-2.0 |
| `mixedbread-ai/mxbai-embed-large-v1` | 1024 | CLS | dynamic | Apache-2.0 |

### CLIP

| Nom HuggingFace | Dim | Pooling | Quantification | Note | Licence |
|-----------------|-----|---------|----------------|------|---------|
| `openai/clip-vit-base-patch32` | 512 | Mean | none | Encodeur texte CLIP | MIT (dépôt OpenAI CLIP ; la carte HF n'a pas d'étiquette) |

### Jina

| Nom HuggingFace | Dim | Pooling | Quantification | Context | Licence |
|-----------------|-----|---------|----------------|---------|---------|
| `jinaai/jina-embeddings-v2-base-en` | 768 | Mean | none | 8192 | Apache-2.0 |
| `jinaai/jina-embeddings-v2-base-code` | 768 | Mean | none | 8192 | Apache-2.0 |

### EmbeddingGemma (Google)

| Nom HuggingFace | Dim | Pooling | Quantification | Context | Licence |
|-----------------|-----|---------|----------------|---------|---------|
| `google/embeddinggemma-300m` | 768 | Mean | none | 2048 | ⚠ Gemma Terms of Use (non OSI) |

> **Attention :** le projet n'accepte que des licences compatibles MIT. La licence Gemma
> n'est pas une licence OSI (le dépôt `google/embeddinggemma-300m` est à accès restreint ;
> le modèle est téléchargé via `onnx-community/embeddinggemma-300m-ONNX`). Il est donc
> refusé par défaut (`LEMBED_ERROR_UNSUPPORTED`, avant tout téléchargement) ;
> `LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES=1` le charge quand même, une fois sa licence lue.
> Il est aussi absent de `list_text_models()` tant que cette variable n'est pas définie.

### Snowflake Arctic

| Nom HuggingFace | Dim | Pooling | Quantification | Licence |
|-----------------|-----|---------|----------------|---------|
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

> **Note :** Les variantes suffixées par `_Q` utilisent la quantification (static ou dynamic) pour réduire la taille du modèle — de 2 à 4x sur les embeddings texte denses, d'après le [benchmark de quantification](performance_tuning.html#quantification--fp32-vs-int8) — au détriment d'une légère perte de précision. L'effet sur le débit dépend du modèle et du format réel des poids, et doit être mesuré, pas supposé. Deux pièges : le suffixe `_Q` et l'étiquette « quantized » désignent souvent du **FP16**, pas de l'INT8 — les poids peuvent être en `FLOAT16` (c'est le cas des quatre entrées `Qdrant/*-onnx-Q`). Sur le CPU de référence (Intel Core i7-1065G7, ONNX Runtime 1.29.0), l'INT8 dynamique s'est révélé **1,7x plus rapide** que le FP32 sur MiniLM et **2,0x** sur BGE, avec 3,9x de disque en moins et 1,8 à 2,1x de RAM en moins ; l'entrée BGE `_Q`, en FP16, s'est révélée **9,5x plus lente**. Benchmarkez votre propre modèle avant de choisir.

---

## Modèles d'images (6 modèles)

| Nom HuggingFace | Dim | Description | Licence |
|-----------------|-----|-------------|---------|
| `openai/clip-vit-base-patch32` | 512 | CLIP ViT-B/32 (défaut) | MIT (dépôt OpenAI CLIP) |
| `microsoft/resnet-50` | 2048 | ResNet-50 | Apache-2.0 |
| `open-metric-learning/unicom-vit-b-16` | 768 | Unicom ViT-B/16 | MIT |
| `open-metric-learning/unicom-vit-b-32` | 512 | Unicom ViT-B/32 | MIT |
| `nomic-ai/nomic-embed-vision-v1.5` | 768 | Nomic embed vision v1.5 | Apache-2.0 |
| `Xenova/clip-vit-base-patch32` | 512 | CLIP ViT-B/32 INT8 quantifié | MIT |

### Prétraitement des images

Chaque modèle d'image suit la recette de son `preprocessor_config.json`
HuggingFace, au pixel près :

| Modèle | Redimensionnement | Recadrage | Moyenne / écart type |
|--------|-------------------|-----------|----------------------|
| CLIP ViT-B/32 (FP32 et INT8), Unicom B/16 et B/32 | plus petit côté à 224, ratio conservé | centre 224 | CLIP |
| ResNet-50 | plus petit côté à 256 (224 / `crop_pct` 0,875) | centre 224 | ImageNet |
| Nomic embed vision v1.5 | 224 × 224 exact, ratio non conservé | centre 224 | CLIP |

Le filtre est le bicubique de Pillow (`resample: 3`), reproduit à l'identique ;
la transparence est composée sur fond blanc, comme dans `transformers`. Sur des
PNG, les vecteurs sont ceux du même fichier ONNX alimenté par le processeur
d'images de `transformers` (cosinus 1,0000). Les JPEG gardent un petit écart dû
au décodeur (stb_image ici, libjpeg dans Pillow) : cosinus ≥ 0,9997 en FP32,
0,994 sur le CLIP INT8.

Un dossier local (`create_from_path`) lit son propre `preprocessor_config.json`
(`image_mean`, `image_std`, `size`, `crop_size`, `crop_pct`, `resample`). Sans
ce fichier, ou si sa recette n'est pas reproductible (redimensionnement ou
recadrage non carré, pas de recadrage), il garde l'ancienne recette :
moyenne et écart type ImageNet, plus petit côté à 224, filtre de stb.

> **Rupture en 2.0.0 : les vecteurs d'image changent.** Jusqu'à la 1.18.x, tous
> les modèles recevaient la normalisation ImageNet et un filtre différent de
> celui de Pillow (cosinus de 0,81 à 0,997 contre la référence selon le modèle
> et l'image). Les index d'images construits avec une version antérieure
> doivent être recalculés.

Le CLIP INT8 (`Xenova/clip-vit-base-patch32`) quantifie ses activations à
l'exécution (`DynamicQuantizeLinear`) : l'échelle est calculée sur tout le lot,
donc le traiter par lots rendrait le vecteur d'une image dépendant de ses
voisines (cosinus 0,98 à 0,99 entre un lot de 5 et l'image seule). Depuis la
2.0.0, un tel modèle passe une image par appel ONNX, quelle que soit la taille
de lot, et il est étiqueté `dynamic`.

nomic-embed-vision-v1.5 renvoie ses états cachés non poolés ; la bibliothèque
garde le premier token (CLS) de chaque image, comme la carte du modèle. Il
fonctionne depuis la 2.0.0 (cosinus ≥ 0,99995 contre la référence).

---

## Modèles GGUF (backend llama.cpp)

Les modèles GGUF sont chargés par chemin de fichier ou par dépôt HuggingFace + fichier
(pas par enum). Ils utilisent le backend llama.cpp. Le registre ci-dessous
(`lembed_list_gguf_models()`, source : `include/libembedding/detail/gguf_registry_impl.hpp`)
liste les fichiers vérifiés.

| Nom du registre | Modèle d'origine | Dépôt GGUF | Quant. | Dim | Taille | Licence |
|---|---|---|---|---|---|---|
| `Snowflake-XS-Q4` (défaut) | `snowflake/snowflake-arctic-embed-xs` | `ChristianAzinn/snowflake-arctic-embed-xs-gguf` | Q4_K_M | 384 | ~20 Mo | Apache-2.0 |
| `MiniLM-L6-Q4` | `sentence-transformers/all-MiniLM-L6-v2` | `second-state/All-MiniLM-L6-v2-Embedding-GGUF` | Q4_K_M | 384 | ~20 Mo | Apache-2.0 |
| `MiniLM-L6-Q8` | `sentence-transformers/all-MiniLM-L6-v2` | `second-state/All-MiniLM-L6-v2-Embedding-GGUF` | Q8_0 | 384 | ~24 Mo | Apache-2.0 |
| `Snowflake-S-Q4` | `snowflake/snowflake-arctic-embed-s` | `ChristianAzinn/snowflake-arctic-embed-s-gguf` | Q4_K_M | 384 | ~28 Mo | Apache-2.0 |
| `E5-small-Q4` | `intfloat/e5-small-v2` | `ChristianAzinn/e5-small-v2-gguf` | Q4_K_M | 384 | ~28 Mo | MIT |
| `GIST-small-Q4` | `avsolatorio/GIST-small-Embedding-v0` | `ChristianAzinn/gist-small-embedding-v0-gguf` | Q4_K_M | 384 | ~28 Mo | MIT |
| `BGE-Reranker-v2-M3` (reranker, défaut) | `BAAI/bge-reranker-v2-m3` | `smarttasks/bge-reranker-v2-m3-GGUF` | Q4_K_M | — | ~438 Mo | Apache-2.0 |
| `BGE-Reranker-Base` (reranker) | `BAAI/bge-reranker-base` | `sinjab/bge-reranker-base-Q4_K_M-GGUF` | Q4_K_M | — | ~219 Mo | MIT (conversion étiquetée Apache-2.0) |
| `BGE-Reranker-Large` (reranker) | `BAAI/bge-reranker-large` | `sinjab/bge-reranker-large-Q4_K_M-GGUF` | Q4_K_M | — | ~407 Mo | MIT (conversion étiquetée Apache-2.0) |
| `Qwen3-Reranker-0.6B` (reranker) | `Qwen/Qwen3-Reranker-0.6B` | `sinjab/Qwen3-Reranker-0.6B-Q4_K_M-GGUF` | Q4_K_M | — | ~396 Mo | Apache-2.0 — **pas encore pris en charge** (décodeur seul, `LEMBED_ERROR_UNSUPPORTED` à la création), prévu en 1.17 |
| `Jina-Reranker-v1-Turbo-En` (reranker) | `jinaai/jina-reranker-v1-turbo-en` | `sinjab/jina-reranker-v1-turbo-en-Q8_0-GGUF` | Q8_0 | — | ~36 Mo | Apache-2.0 — **refusé** (`LEMBED_ERROR_UNSUPPORTED` à la création) : ses scores étaient faux (Pearson 0,78 contre ONNX), car llama.cpp le découpe en tokens à la manière de GPT-2 (niveau octet), alors que son propre tokenizer est un BPE découpé sur les espaces. Utiliser le modèle ONNX. |

Tout autre fichier GGUF reste chargeable par chemin ; le registre ne recense que des fichiers vérifiés.

---

## Modèles sparse (3 modèles)

| Nom HuggingFace | Dim | Tokens max | Description | Licence |
|-----------------|-----|-----------|-------------|---------|
| `prithivida/Splade_PP_en_v1` | variable | 512 | SPLADE++ v1 (défaut) | Apache-2.0 |
| `BAAI/bge-m3` | variable | 8192 | BGE-M3, 100+ langues : poids lexicaux de sa tête sparse, un par jeton du texte (Alloprof FR, nDCG@10 0,524, 0,54 doc/s sur 2 vCPU) | MIT |
| `dorel14/Splade_PP_en_v1-int8` | variable | 512 | SPLADE++ v1 en INT8 : 2,5 fois plus rapide sur CPU, même qualité | Apache-2.0 |
| `dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8` | variable | 512 | OpenSearch multilingue v1 en INT8 : 15 langues dont le français, requêtes sans inférence | Apache-2.0 |

**Pour du texte français, prenez `dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8`.**
C'est le modèle multilingue d'OpenSearch, exporté en ONNX et quantifié en INT8 par
[dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8](https://github.com/dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8).
La projection FFN de la couche 9 y reste en FP32, car c'est elle qui porte l'essentiel de
l'erreur de quantification. Le modèle fait 503 Mo.

Il est asymétrique : les documents passent par le modèle (`embed()`), les requêtes non.
`query_embed()` pondère les tokens de la requête par `idf.json`, sans faire tourner le
modèle. Encoder les requêtes avec `embed()` coûte 5 points de nDCG@10.

Mesures (#220) sur `mteb/AlloprofRetrieval`, 300 requêtes et 1 000 documents, sur 2 vCPU :

| | nDCG@10 | Recall@100 | docs/s |
|---|---:|---:|---:|
| BM25 | 0,429 | 0,803 | — |
| SPLADE++ anglais INT8 | 0,317 | 0,770 | 2,1 |
| OpenSearch FP32 | 0,549 | 0,883 | 1,2 |
| OpenSearch INT8 (registry) | 0,540 | 0,887 | 4,4 |

`embed(..., prune_ratio=0.1)` divise par deux le nombre de termes par document, pour
0,1 point de nDCG@10. Les tokens spéciaux sont retirés des vecteurs de documents, comme à
l'entraînement.

`dorel14/Splade_PP_en_v1-int8` est le même modèle, avec les poids des MatMul en INT8
(par canal, activations dynamiques) : 206 Mo au lieu de 532. Il est construit et
vérifié par [dorel14/splade-pp-en-v1-int8](https://github.com/dorel14/splade-pp-en-v1-int8).
BEIR SciFact (300 requêtes, 1 000 documents) : nDCG@10 0,8136 contre 0,8110 en FP32.
Ses poids de termes diffèrent un peu du FP32 (cosinus 0,997) : encodez documents et
requêtes avec le même modèle, et reconstruisez un index existant. Il traite un texte
par appel ONNX, comme tout modèle INT8 dynamique (voir [Quantification](quantization.md)).

> **Note :** Les embeddings sparse n'ont pas de dimension fixe. La dimension retournée correspond au nombre de tokens actifs dans le vocabulaire.

### Modèles sparse GGUF (1 modèle)

Exécutés par le runtime ggml de libembedding, pas par llama.cpp. Listés par
`lembed_list_sparse_gguf_models()` ; en Python, passer le nom du registre.

| Nom du registre | Fichier | Taille | Licence | Validation |
|-----------------|---------|--------|---------|------------|
| `SPLADE-PP-En-v1-GGUF` | `cstr/splade-pp-en-v1-GGUF`, `splade-pp-en-v1-q8_0.gguf` | ~112 Mo | Apache-2.0 | cosinus ≥ 0.995 contre l'ONNX `prithivida/Splade_PP_en_v1` (minimum mesuré 0.9998) |

```python
from libembedding import SparseTextEmbedding
model = SparseTextEmbedding("SPLADE-PP-En-v1-GGUF")   # télécharge le fichier Q8_0
```

Le nom est comparé exactement (sans tenir compte de la casse) : `"Splade_PP_en_v1"`
et les autres noms du modèle ONNX chargent toujours le modèle ONNX.

---

## Modèles de reranking (8 modèles)

| HuggingFace name | Max tokens | Description | Licence |
|------------------|-----------|-------------|---------|
| `BAAI/bge-reranker-base` | 512 | BGE Reranker base (défaut) | MIT |
| `BAAI/bge-reranker-v2-m3` | 512 | BGE Reranker v2 multilingue | Apache-2.0 (BAAI/bge-reranker-v2-m3) |
| `jinaai/jina-reranker-v1-turbo-en` | 8192 | Jina Reranker v1 turbo anglais | Apache-2.0 |
| `jinaai/jina-reranker-v2-base-multilingual` | 8192 | Jina Reranker v2 multilingue | ⚠ CC-BY-NC-4.0, usage non commercial |
| `jinaai/jina-reranker-v1-turbo-en` (quantized) | 8192 | Jina Reranker v1 turbo (INT8) | Apache-2.0 |
| `Alibaba-NLP/gte-multilingual-reranker-base` | 8192 | GTE multilingue (70+ langues), INT8 dynamique | Apache-2.0 |
| `Horizon-Labs/multilingual-reranker-small` | 512 | Horizon Labs multilingue small (40+ langues), embeddings INT8 | Apache-2.0 |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | 512 | mMiniLMv2 L12 (14 langues), INT8 dynamique, le plus rapide des multilingues | Apache-2.0 (entraîné sur des traductions de MS MARCO) |

> **Reranker multilingue sur petit CPU** (#203) : `Alibaba-NLP/gte-multilingual-reranker-base`
> (306 M paramètres, tokenizer XLM-R, fichier INT8 dynamique de 325 Mo) classe 20 passages
> français courts en 0,8 s sur 2 cœurs, contre 5 à 6 s pour `BAAI/bge-reranker-v2-m3`.
> Sur BEIR SciFact (top 20 de bge-small-en), il donne le meilleur nDCG@10 mesuré parmi les
> modèles du registre : 0,7380, contre 0,7341 pour bge-reranker-v2-m3 Q4_K_M (top 10),
> 0,7320 pour jina-reranker-v1-turbo INT8 et 0,7127 sans reranker
> (`benchmarks/reranking/results_beir_multilingual.md`). L'INT8 est dynamique : une
> paire par run, pour des scores reproductibles (T46).
>
> `Horizon-Labs/multilingual-reranker-small` (#206, 141 M paramètres, 268 Mo) fait jeu égal :
> nDCG@10 de 0,7370 sur les mêmes candidats SciFact. Sur un i7-1065G7 (4 cœurs), il classe
> 20 passages français courts en 1,0 à 1,1 s, contre 1,1 à 1,2 s pour gte, mais se charge
> plus lentement (3,5 s contre 1,5 s : son tokenizer a 580 000 fusions). Il couvre plus de
> 40 langues et 512 jetons par paire par défaut ; préférer gte pour davantage de langues.
>
> `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (118 M paramètres, 119 Mo) convient aux
> **passages courts quand la latence compte** : 20 passages français d'environ 90 caractères
> prennent 213 ms sur 2 cœurs d'un i7-1065G7, contre 535 ms pour gte. Sa qualité dépend des
> textes :
>
> | 20 premiers résultats reclassés | Souvenirs courts, français (MRR) | Souvenirs courts, anglais (MRR) | Alloprof, français (nDCG@10) |
> |---|---:|---:|---:|
> | Sans reranker (BM25 + e5-small) | 0,800 | 0,789 | 0,382 |
> | gte-multilingual-reranker-base | 0,801 | 0,844 | 0,470 |
> | mMiniLMv2-L12 | 0,827 | 0,837 | 0,414 |
>
> Préférer gte pour des textes longs ou spécialisés : sur Alloprof (150 questions scolaires,
> 1 000 documents), le gain de mMiniLM est dans le bruit. Souvenirs courts : 50 questions par
> langue, donc une question vaut 0,02. Mesuré le 2026-12-28.

> **Attention :** le projet n'accepte que des licences compatibles MIT. La licence
> CC-BY-NC-4.0 de `jinaai/jina-reranker-v2-base-multilingual` ne l'est pas (la carte du
> modèle le réserve à la recherche et à l'évaluation). Il est donc refusé par défaut
> (`LEMBED_ERROR_UNSUPPORTED`, avant tout téléchargement) ;
> `LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES=1` le charge quand même, une fois sa licence lue.
> Il est aussi absent de `list_reranker_models()` tant que cette variable n'est pas définie.

---

## Modèles multi-vecteurs (1 modèle)

| HuggingFace name | Dim | Max tokens (document) | Taille | Description | Licence |
|------------------|-----|-----------------------|--------|-------------|---------|
| `answerdotai/answerai-colbert-small-v1` | 96 | 300 | 127 Mo | ColBERT (interaction tardive), anglais, ONNX FP32 (`vespa_colbert.onnx`) | Apache-2.0 |

`MultiVectorEmbedding("answerdotai/answerai-colbert-small-v1")` télécharge
`vespa_colbert.onnx`, `tokenizer.json` et `onnx_config.json` dans le cache au premier
usage (mêmes options `cache_dir`, `offline`, `show_download_progress` que les autres
modèles). Un répertoire local existant du même nom l'emporte sur le registre. Liste :
`libembedding.list_multivector_models()` ou `MultiVectorEmbedding.list_supported_models()` ;
en C : `lembed_list_multivector_models()`, `lembed_ensure_multivector_model()`.

---

## Matrice de compatibilité (validation par référence)

Un modèle n'est *validé* que lorsque libembedding reproduit une référence. La référence
est le **même fichier ONNX** exécuté avec `onnxruntime` Python, alimenté par les ids, le
masque d'attention et les types de jetons de `tokenizers` (HuggingFace), puis poolé et
normalisé comme l'indique l'entrée du registry. Poids et runtime sont communs : l'écart
mesuré vient uniquement du tokenizer, de la mise en forme des entrées et du pooling de
libembedding. Le test est `python/tests/test_model_reference.py` (marqueur `network`,
ignoré si le modèle n'est pas en cache ou si `onnxruntime`/`tokenizers` manquent) ; le
rapport se régénère avec `python python/tests/model_reference.py --json report.json`.

Corpus : les 54 textes de `tests/data/tokenizer/corpus.json` (anglais, latin accentué,
vietnamien, grec, cyrillique, arabe, hébreu, devanagari, CJK, coréen, thaï, emoji,
ponctuation, accents combinants, pleine chasse) plus un texte de plus de 512 jetons.
La troncature est fixée à 512 des deux côtés. Mesuré avec la correction de normalisation
WordPiece de la PR #62 (0 écart d'ids avec HF sur le corpus).

Statut selon le cosinus minimal : **validé** >= 0,999, **dégradé** 0,99 à 0,999,
**cassé** < 0,99. Mesuré le 2026-11-22, après les tokenizers Unigram (PR #68),
BPE byte-level (PR #79) et BPE `Whitespace` (PR #97) ; les variantes quantifiées sont
dans la même ligne. Les modèles plus gros (jusqu'à 2,3 Go) ont été mesurés le
2026-12-07 ; leurs baselines sont dans `python/tests/data/model_baselines.json`.

| Modèle | Famille de tokenizer | Cosinus min / moyen (tous) | Anglais min | Statut |
|---|---|---|---|---|
| all-MiniLM-L6-v2, L12-v2 | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| bge-small-en-v1.5, bge-base-en-v1.5 | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| nomic-embed-text-v1.5 | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| nomic-embed-text-v1 | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| mxbai-embed-large-v1 (FP32 et quantifié) | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| gte-base-en-v1.5, gte-large-en-v1.5 (FP32 et quantifié) | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| snowflake-arctic-embed-xs / s / m / m-long / l | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| all-mpnet-base-v2 | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| bge-large-en-v1.5 (FP32 et optimisé), bge-small-zh-v1.5, bge-large-zh-v1.5 | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| jina-embeddings-v2-base-en | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| Splade_PP_en_v1 (sparse, cosinus des vecteurs) | WordPiece | 1,000 / 1,000 | 1,000 | validé |
| paraphrase-multilingual-MiniLM-L12-v2, paraphrase-multilingual-mpnet-base-v2 | Unigram (SentencePiece) | 1,000 / 1,000 | 1,000 | validé |
| multilingual-e5-small / base / large | Unigram (SentencePiece) | 1,000 / 1,000 | 1,000 | validé |
| bge-m3 (dense et sparse ; sparse comparé aux poids lexicaux de FlagEmbedding) | Unigram (SentencePiece) | 1,000 / 1,000 | 1,000 | validé ; sparse juste depuis #221 (avant : la recette SPLADE lue sur les 1024 dimensions cachées, vecteurs sans rapport avec le texte) |
| clip-vit-base-patch32 (texte) | BPE byte-level | 1,000 / 1,000 | 1,000 | validé |
| jina-embeddings-v2-base-code | BPE byte-level | 1,000 / 1,000 | 1,000 | validé |
| modernbert-embed-large | BPE byte-level | 1,000 / 1,000 | 1,000 | validé depuis 2.0.4 (avant : moyenne 0,70, les fusions BPE écrites en paires `["a", "b"]` étaient ignorées) |
| jina-reranker-v1-turbo-en (reranker, Pearson des scores ; quantifié 0,99996) | BPE (non byte-level, `Whitespace`) | 1,000 | n/d | validé |
| bge-reranker-base, bge-reranker-v2-m3 (reranker, Pearson des scores) | Unigram (SentencePiece) | 1,000 | n/d | validé |
| gte-multilingual-reranker-base INT8 (reranker, Pearson des scores, paires FR, DE, ES, RU et ZH comprises) | Unigram (SentencePiece) | 1,000 | n/d | validé (#203) |
| Horizon-Labs/multilingual-reranker-small, embeddings INT8 (reranker, Pearson des scores, mêmes paires) | BPE (façon SentencePiece) | 1,000 | n/d | validé (#206) |
| mmarco-mMiniLMv2-L12-H384-v1 INT8 (reranker, Pearson des scores, mêmes paires) | Unigram (SentencePiece) | 1,000 | n/d | validé |

Lecture : **tous les modèles mesurés reproduisent la référence** sur tout le corpus
multilingue, quelle que soit la famille de tokenizer (WordPiece, Unigram, BPE byte-level,
BPE `Whitespace`). Le reranker (ONNX et GGUF) encode une vraie paire, comme HF (le GGUF
la construit depuis les tokens spéciaux du vocabulaire) ; sa référence est le logit brut
sur 8 paires, dont russe et chinois.

**Tokens ajoutés** (`added_tokens` du `tokenizer.json`) : ils sont découpés dans le texte
comme le fait HF, pour toutes les familles. Les tokens `normalized: false` (la plupart
des tokens spéciaux) sont cherchés dans le texte brut, les autres après normalisation,
avec la correspondance la plus longue et les options `lstrip`, `rstrip` et `single_word`.
Avant ce correctif (#206), ModernBERT tokenisait comme du texte ordinaire ses 109 tokens de
suites d'espaces et de marqueurs (`|||IP_ADDRESS|||`) : tout texte à doubles espaces, code
indenté ou tableau aligné recevait d'autres ids que dans HF. De même, un `[SEP]` ou un
`<mask>` écrit en clair était découpé caractère par caractère dans les autres familles.
Le corpus de fidélité couvre ces cas depuis.

Non mesurés ici : embeddinggemma-300m et jina-reranker-v2-base-multilingual, dont la
licence n'est pas compatible MIT (le téléchargement est refusé), et les modèles GGUF.
Les modèles d'image ont leurs propres baselines dans le même fichier.

## Obtention des informations de modèle

### Depuis Python

```python
import libembedding

# Lister tous les modèles d'une catégorie
text_models = libembedding.list_text_models()
sparse_models = libembedding.list_sparse_models()
image_models = libembedding.list_image_models()
reranker_models = libembedding.list_reranker_models()
multivector_models = libembedding.list_multivector_models()

# Inspecter un modèle
for m in text_models:
    if m.model_name == "BAAI/bge-small-en-v1.5":
        print(f"dim={m.dim}, max_tokens={m.max_tokens}, pooling={m.pooling}")
        break
```

### Depuis le C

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
