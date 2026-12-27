---
title: Quantification
nav_order: 8
---

# Quantification

> **English:** [Quantization](en/quantization.html)

Cette page décrit les modes de quantification que la bibliothèque connaît, la façon d'en choisir un, ce que fait le mode `auto`, et les types de tenseurs acceptés par le runtime sparse GGUF.

**Règle du projet : ne jamais supposer qu'une quantification est plus rapide. Mesurer** (voir [Mesurer](#mesurer)).

## Modes disponibles

Énumération C `lembed_quantization_t` (`include/libembedding/types.h`) :

| Constante C | Nom Python | Valeur | Sens |
|---|---|---|---|
| `LEMBED_QUANTIZATION_NONE` | `"none"` | 0 | Poids FP32 |
| `LEMBED_QUANTIZATION_STATIC` | `"static"` | 1 | INT8 statique |
| `LEMBED_QUANTIZATION_DYNAMIC` | `"dynamic"` | 2 | INT8 dynamique |
| `LEMBED_QUANTIZATION_AUTO` | `"auto"` | 3 | Demande de sélection automatique (jamais un état : voir plus bas) |
| `LEMBED_QUANTIZATION_FP16` | `"fp16"` | 4 | Poids float16 |

`FP16` n'est pas une quantification INT8 : il divise par deux le fichier et la mémoire résidente, mais sur un CPU sans arithmétique FP16 native il reconvertit en FP32 pour calculer. Il échange donc du débit contre de la taille (commentaire de `types.h`).

Les valeurs numériques font partie de l'ABI publique ; `FP16` a été ajouté en dernier pour ne pas les décaler.

## Une variante est un autre fichier

Dans le registre, chaque variante quantifiée est **sa propre entrée** avec son propre `model_file`, par exemple `onnx/model_quantized.onnx` à côté du fichier FP32 (`include/libembedding/model_registry.h`). Choisir un mode de quantification revient donc à choisir d'autres poids, pas une autre configuration de session.

- Le champ `quantization` de chaque entrée du registre dit quel mode elle implémente. En Python, `list_text_models()` renvoie des `ModelInfo` dont l'attribut `quantization` vaut `"none"`, `"static"`, `"dynamic"`, `"auto"` ou `"fp16"` (`python/src/libembedding/models.py`).
- Tous les modèles n'ont pas toutes les variantes. `lembed_find_text_model_variant(model_name, quantization)` renvoie l'index de l'entrée, ou `-1` si le modèle n'a pas ce mode ; l'erreur thread-local nomme alors le mode demandé et ceux que le modèle possède (`model_registry.h`).
- La correspondance se fait sur le nom canonique du registre (`model_name`), pas sur un identifiant HuggingFace arbitraire.

## Choisir un mode

### Python

```python
from libembedding import TextEmbedding

# Mode explicite : charge la variante correspondante du registre
emb = TextEmbedding("BAAI/bge-small-en-v1.5", quantization="dynamic")

# Sélection automatique (mesure, puis décision mise en cache)
emb = TextEmbedding("BAAI/bge-small-en-v1.5", preferred_quantization="auto")
```

(`python/src/libembedding/text_embedding.py`.)

- `quantization=` : `None` (défaut) garde le mode par défaut du modèle. Les valeurs acceptées sont les clés de `_QUANTIZATION_ENUM` : `"none"`, `"static"`, `"dynamic"`, `"auto"`, `"fp16"` (insensible à la casse). Toute autre valeur lève `ValueError`. Note : la docstring de `TextEmbedding` ne cite que `"none"`, `"static"`, `"dynamic"`.
- `preferred_quantization=` : `None` par défaut ; accepte les mêmes noms, `"auto"` déclenche la sélection automatique.
- `TextEmbedding` (et `TextEmbeddingPool`, `Reranker`) acceptent `quantization=`.
- Si le modèle n'a pas de variante pour le mode demandé, la création échoue avec `LEMBED_ERROR_MODEL_NOT_FOUND`, soit `ModelNotFoundError` en Python.

### C

Le champ `quantization` de `lembed_text_options_v2_t` (type `lembed_quantization_t`) est lu par `lembed_text_embedding_create_v2()` (`include/libembedding/detail/text_embedding_onnx_impl.hpp`). Pour un mode explicite différent de celui de l'entrée demandée, la fonction résout la variante avant de créer le modèle ; sans variante, elle renvoie `LEMBED_ERROR_MODEL_NOT_FOUND`.

## Que fait `auto`

`lembed_quantization_auto_select()` (`include/libembedding/autotuner.h`) :

1. **Candidats** : seules les variantes réellement présentes dans le registre pour ce modèle sont considérées (`NONE`, `STATIC`, `DYNAMIC`, `FP16`, au plus 4). FP32 est la référence (`detail/quantization_auto_impl.hpp`, `quant_auto_collect_variants`).
2. **Un seul jeu de poids** : si la famille n'a qu'une entrée dans le registre, rien n'est mesuré et le modèle demandé est chargé tel quel.
3. **Mesure** : première fois pour un triplet (modèle, machine, version de la bibliothèque), les variantes sont benchmarkées ; la décision est mise en cache, les appels suivants relisent le cache. Les variantes dont les poids sont absents sont **ignorées, jamais téléchargées**.
4. **Paramètres** : `num_docs` est borné à [16, 256] (0 = 16 par défaut) ; `dry_run = 1` mesure sans écrire le cache.
5. **Règle de décision** (`quant_auto_pick`) :
   - FP32 reste choisi sauf si une variante est au moins **1,05x** plus rapide (`kQuantMinGain`) ;
   - si INT8 dynamique a passé ce seuil, il reste le choix par défaut sauf si une autre variante est au moins **1,15x** plus rapide que lui (`kQuantDynamicPreference`) ;
   - sans mesure de référence FP32 exploitable, FP32 est conservé.
6. **Mémoire** : `file_mb` est la taille des poids sur disque (fichier annexe `_data` compris), pas la mémoire résidente, car le pic RSS est un maximum par processus et ne peut pas être attribué à une variante mesurée après une autre.
7. **Échec** : si la sélection échoue à la création du modèle, l'entrée demandée est conservée ; `auto` est une optimisation, pas une raison de refuser le chargement.

Le résultat (`lembed_quantization_choice_t`, `types.h`) contient le gagnant, l'index d'entrée à charger, le tableau `measured[4]` (débit docs/s, latence ms, `file_mb`), `from_cache` et une phrase `reason`. En Python, le mode retenu est mémorisé sur l'objet (`self._quantization`) et la raison dans `self._quantization_reason`.

Pour le fichier de cache et le format du cache d'autotune, voir [C API — Cache Autotune](c_api/autotune_cache.html).

## Runtime sparse GGUF : types de tenseurs

Le runtime ggml maison pour le sparse GGUF (voir [Runtime sparse GGUF](gguf_sparse_runtime.html)) valide chaque tenseur requis au chargement (`include/libembedding/detail/gguf/gguf_weights.hpp`, `validate_tensors`) :

| Règle | Détail |
|---|---|
| Types acceptés | `F32`, `F16`, `Q8_0` uniquement. Tout autre type est refusé par son nom : `tensor '<nom>' has type <type>; this runtime supports f32, f16 and q8_0`. |
| Vecteurs (1-D) | Biais et poids de LayerNorm doivent être `F32` : `tensor '<nom>' is a vector of type <type>; vectors must be f32`. Les convertisseurs gardent les tenseurs 1-D en F32. |
| `token_type_embd.weight` | Doit être `F32` (`token_type_embd.weight is not F32`). |
| Forme | Vérifiée contre ce que le graphe attend ; sinon `tensor '<nom>' has shape [...], expected [...]`. Un tenseur absent donne `missing tensor '<nom>'`. |

Ces refus sont remontés par `LEMBED_ERROR_UNSUPPORTED` avec le détail dans `lembed_last_error()` (`detail/sparse_text_embedding_gguf_impl.hpp`). Voir [Dépannage](troubleshooting.html).

Cette liste concerne le **sparse GGUF**. Elle ne dit rien des quantifications acceptées par le backend dense llama.cpp, qui lit les GGUF via llama.cpp lui-même.

## Qualité par variante

Qualité de recherche mesurée sur BEIR SciFact (test : 5183 documents, 300 requêtes), similarité cosinus exhaustive, sans mesure de temps. La colonne « Cosinus vs FP32 » est le cosinus moyen entre l'embedding d'un document et celui de l'entrée FP32 du même modèle.

| Modèle | Entrée du registre | Quantification | nDCG@10 | MRR@10 | Recall@100 | Cosinus vs FP32 |
|---|---|---|---:|---:|---:|---:|
| bge-small-en-v1.5 | Xenova/bge-small-en-v1.5 | none | 0,7127 | 0,6822 | 0,9417 | 1,00000 |
| bge-small-en-v1.5 | onnx-community/bge-small-en-v1.5-ONNX | dynamic | 0,7077 | 0,6766 | 0,9467 | 0,99831 |
| bge-small-en-v1.5 | Qdrant/bge-small-en-v1.5-onnx-Q | fp16 | 0,7127 | 0,6822 | 0,9417 | 1,00000 |
| all-MiniLM-L6-v2 | Qdrant/all-MiniLM-L6-v2-onnx | none | 0,6541 | 0,6071 | 0,9317 | 1,00000 |
| all-MiniLM-L6-v2 | Xenova/all-MiniLM-L6-v2 | dynamic | 0,6519 | 0,6077 | 0,9367 | 0,99336 |

Une variante du registre est un autre dépôt, donc potentiellement un autre export du modèle : le tableau mesure l'entrée que l'utilisateur obtient, pas le seul effet du quantificateur. Mesuré sur un i7-1065G7, ONNX Runtime 1.31.0, une seule exécution (pas d'intervalle de confiance : les écarts de l'ordre de 0,005 sur 300 requêtes ne sont pas significatifs).

Reproduire :

```powershell
python benchmarks/quantization/bench_quality.py --models BAAI/bge-small-en-v1.5 sentence-transformers/all-MiniLM-L6-v2
```

Le script écrit `quality_results.json` et `quality_results.md` dans `benchmarks/quantization/` (option `--out`), avec les métadonnées de la machine.

## Qualité des rerankers (BEIR SciFact et NFCorpus)

Même question pour les rerankers : qu'apporte le reranking par rapport au premier étage, et que coûtent les fichiers GGUF et INT8 ? Premier étage : `BAAI/bge-small-en-v1.5` FP32 via libembedding, similarité cosinus exhaustive ; chaque reranker réordonne ensuite les mêmes candidats. Aucune mesure de temps dans ce tableau.

Noter 100 candidats par requête avec un cross-encoder de taille base prend des heures par modèle et par jeu de données sur un CPU de portable : chaque reranker réordonne donc les **20 premiers** candidats, et bge-reranker-v2-m3 (568 M de paramètres) les **10 premiers** seulement. Avec 10 candidats, le Recall@10 ne peut pas bouger : seul l'ordre à l'intérieur du top 10 change.

| Reranker | Format | Précision | Candidats | SciFact nDCG@10 | SciFact MRR@10 | SciFact Recall@10 | NFCorpus nDCG@10 | NFCorpus MRR@10 | NFCorpus Recall@10 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| premier étage seul (bge-small-en-v1.5) | ONNX | FP32 | | 0,7127 | 0,6822 | 0,8362 | 0,3438 | 0,5300 | 0,1620 |
| bge-reranker-base | ONNX | FP32 | 20 | 0,7218 | 0,6918 | 0,8346 | 0,3335 | 0,5429 | 0,1591 |
| bge-reranker-base | GGUF | Q4_K_M | 20 | 0,7070 | 0,6709 | 0,8354 | 0,3336 | 0,5444 | 0,1586 |
| jina-reranker-v1-turbo-en | ONNX | FP32 | 20 | 0,7329 | 0,7089 | 0,8340 | 0,3577 | 0,5746 | 0,1668 |
| jina-reranker-v1-turbo-en | ONNX | INT8 dynamique | 20 | 0,7320 | 0,7065 | 0,8373 | 0,3587 | 0,5789 | 0,1687 |
| bge-reranker-v2-m3 | GGUF | Q4_K_M | 10 | 0,7341 | 0,7079 | 0,8362 | 0,3453 | 0,5393 | 0,1620 |
| Qwen3-Reranker-0.6B | GGUF | Q4_K_M | | non pris en charge | | | | | |

Ce que dit le tableau :

- **Avec un bon premier étage, le gain est faible.** bge-small-en-v1.5 est déjà fort sur SciFact : jina v1 et bge-reranker-v2-m3 ajoutent environ 2 points de nDCG, bge-reranker-base 1 point. Sur NFCorpus, bge-reranker-base baisse le nDCG@10 d'un point tout en montant le MRR@10, jina v1 monte les deux, et bge-reranker-v2-m3 sur son top 10 reste au niveau du premier étage.
- **ONNX FP32 égale PyTorch.** bge-reranker-base en ONNX contre le `CrossEncoder` de sentence-transformers sur les mêmes candidats SciFact : Spearman 1,0000 par requête, même nDCG@10 (0,7218). jina v1 n'a pas de ligne PyTorch : son code distant ne se charge plus avec la version de `transformers` installée.
- **Le fichier GGUF Q4_K_M de bge-reranker-base perd un peu de fidélité de classement.** Spearman contre le modèle ONNX FP32 : 0,972 (SciFact) et 0,951 (NFCorpus). Sur SciFact cela coûte 1,5 point de nDCG et le place sous le premier étage ; sur NFCorpus les deux formats finissent à égalité.
- **jina v1 INT8 dynamique garde le classement.** Spearman 0,991 et 0,985 contre FP32, nDCG@10 à 0,001 près.
- **Qwen3-Reranker-0.6B est refusé** (`LEMBED_ERROR_UNSUPPORTED`) : c'est un modèle décodeur seul, et le chemin reranker llama.cpp ne sert que des encodeurs.

#### Autres fichiers de bge-reranker-v2-m3

Trois exports hors registry, comparés au fichier Q4_K_M du registry sur SciFact (top 10). Vitesse : 64 paires fixes, lot de 32, un sous-processus par fichier, médiane de 3 passes sur machine calme.

| Fichier | Format | nDCG@10 | MRR@10 | Spearman vs Q4_K_M | Paires/s | RSS max (Mo) |
|---|---|---:|---:|---:|---:|---:|
| registry (smarttasks), Q4_K_M | GGUF | 0,7341 | 0,7079 | — | 0,92 | 540 |
| gpustack, Q8_0 (Apache-2.0) | GGUF | 0,7386 | 0,7136 | 0,954 | 0,52 | 538 |
| onnx-community, INT8 dynamique | ONNX | 0,7378 | 0,7131 | 0,920 | 1,74 | 1428 |
| onnx-community, FP16 | ONNX | 0,7377 | 0,7137 | 0,925 | 0,65 | 3466 |

- Les trois fichiers gagnent environ 0,004 de nDCG@10 sur Q4_K_M. C'est sous le bruit d'une seule exécution sur 300 requêtes.
- Q8_0 est 1,8× plus lent que Q4_K_M, sans gain mesurable.
- Le fichier INT8 d'onnx-community est 1,9× plus rapide mais prend 2,6× la mémoire, et son dépôt n'indique aucune licence. FP16 est plus lent que Q4_K_M et prend 6,4× la mémoire.
- Le registry garde le fichier Q4_K_M.

Mesuré sur un i7-1065G7 (ONNX Runtime 1.31.0, llama.cpp v1.0.0), une seule exécution : un écart de l'ordre de 0,005 sur environ 300 requêtes n'est pas significatif.

Reproduire (les jeux de données sont des dossiers BEIR, voir l'en-tête du script) :

```powershell
python benchmarks/reranking/bench_rerank_beir.py `
    --cap onnx-jina-v1=20 onnx-jina-v1-int8=20 onnx-bge-base=20 gguf-bge-base=20 gguf-bge-v2-m3=10 `
    --torch --torch-cap 20 --torch-datasets scifact
```

Le script écrit `results_beir.json` et `results_beir.md` dans `benchmarks/reranking/`, avec les métadonnées de la machine. Les scores sont mis en cache par requête (`--cache-dir`), donc une exécution interrompue reprend où elle s'était arrêtée.

## SPLADE sur CPU : débit et INT8

L'encodage sparse est lent par nature : pour chaque token, SPLADE calcule un score sur tout le vocabulaire (30 522 termes). Comptez 1 à 2 documents par seconde sur un portable, pour des résumés d'environ 200 mots.

| `prithivida/Splade_PP_en_v1` | docs/s |
|---|---:|
| FP32, `threads=4`, `batch_size=32` | 1,52 |
| FP32, `threads=4`, `batch_size=1` | 1,57 |
| FP32, `threads=8`, `batch_size=32` | 1,53 |
| INT8 (ci-dessous), `threads=4` | 3,8 |
| INT8 (ci-dessous), `threads=8` | 3,3 |

- **`batch_size` et `threads` ne changent presque rien.** Gardez les valeurs par défaut : `threads=0` utilise déjà les cœurs physiques.
- **`max_length` compte** : passer de 512 à 128 tokens va environ 3 fois plus vite en FP32, mais les textes plus longs sont coupés.
- **L'INT8 est le vrai levier** : 2,5 fois plus rapide.

Ce fichier est publié dans le registry sous le nom `dorel14/Splade_PP_en_v1-int8` (recette et contrôles dans [dorel14/splade-pp-en-v1-int8](https://github.com/dorel14/splade-pp-en-v1-int8)) :

```python
from libembedding import SparseTextEmbedding

model = SparseTextEmbedding("dorel14/Splade_PP_en_v1-int8")
```

`SparseTextEmbedding` n'a pas d'option `quantization` : on choisit l'INT8 par son nom. Pour fabriquer le fichier vous-même, puis charger le dossier :

```python
# pip install onnx onnxruntime
import shutil
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

from libembedding import SparseTextEmbedding

SparseTextEmbedding("prithivida/Splade_PP_en_v1").close()  # télécharge le modèle FP32
src = Path.home() / ".cache/libembedding/models--Qdrant-Splade_PP_en_v1"
dst = Path("splade-int8")
dst.mkdir(exist_ok=True)
quantize_dynamic(
    src / "model.onnx",
    dst / "model.onnx",
    weight_type=QuantType.QInt8,
    per_channel=True,
    op_types_to_quantize=["MatMul"],
)
for name in ("tokenizer.json", "config.json"):
    shutil.copy(src / name, dst)

model = SparseTextEmbedding(str(dst))
```

Qualité sur BEIR SciFact (300 requêtes, 1 000 documents, 512 tokens) :

| | nDCG@10 | Recall@100 | MRR@10 | Fichier | Pic RSS |
|---|---:|---:|---:|---:|---:|
| FP32 | 0,8110 | 0,9660 | 0,7908 | 532 Mo | 917 Mo |
| INT8 | 0,8136 | 0,9667 | 0,7947 | 205 Mo | 603 Mo |

- Les scores sont égaux au bruit près. Les poids, eux, changent (cosinus moyen de 0,997 avec le FP32) : encodez documents et requêtes avec le même fichier, et reconstruisez un index existant.
- Un tel fichier traite un texte par appel ONNX, pour qu'un vecteur ne dépende jamais de ses voisins (depuis la version qui suit la 2.3.0).
- Ces chiffres viennent d'un CPU doté des instructions VNNI. Sans VNNI (AVX2 seul), le gain est plus faible et les produits INT8 peuvent saturer : ajoutez `reduce_range=True` et vérifiez la qualité.

Mesuré le 2026-12-26 sur un i7-1065G7 (ONNX Runtime 1.31.0) : débit sur 24 documents SciFact en un seul run, qualité et pic RSS avec ONNX Runtime seul, un texte par appel.

## Mesurer

Une quantification plus petite n'est pas forcément plus rapide : cela dépend du CPU, du modèle, du batch et de la longueur des séquences. Avant de choisir :

- Mesurer vos propres variantes avec la même méthode (un sous-process par configuration, warmup séparé du run chronométré, médiane sur au moins 10 tours, écart inférieur à 5 % = bruit) : voir [Méthodologie benchmark](benchmark_methodology.html), qui impose aussi les métadonnées (machine, modèle, corpus, date).
- Laisser `auto` mesurer pour vous (ci-dessus), ou utiliser les outils de [Performance](performance_tuning.html).
- Ne pas réutiliser un chiffre mesuré sur une autre machine : le cache `auto` est d'ailleurs indexé par empreinte matérielle.
