---
title: API Python
nav_order: 3
---

# Référence API Python

## Classes principales

### TextEmbedding

Génère des embeddings denses (vecteurs) à partir de textes.

#### Constructeur

```python
TextEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    provider="cpu",
    threads=0,
    batch_size=256,
    offline=False,
    show_download_progress=None,
    cache_dir=None,
    max_length=0,
    dim=0,
    pooling="mean",
    auto_workers=False,
    cache_size=0,
    quantization=None,
    preferred_quantization=None,
    truncate_dim=None,
    backend="auto",
    num_threads=None,  # déprécié
)
```

**Paramètres :**

| Paramètre | Type | Défaut | Description |
|-----------|------|---------|-------------|
| `model_name` | `str` | `"BAAI/bge-small-en-v1.5"` | Nom HuggingFace, code de repo, ou chemin local vers un répertoire contenant `model.onnx` + `tokenizer.json` |
| `provider` | `str` | `"cpu"` | Provider d'exécution : `"cpu"`, `"coreml"` (Apple), `"llamacpp"` ; `"cuda"`, `"directml"`, `"tensorrt"` sont acceptés mais tournent sur CPU (GPU prévu après la 1.x) |
| `threads` | `int` | `0` | Nombre de threads (`0` = auto) |
| `batch_size` | `int` | `256` | Taille de batch interne pour l'inférence |
| `offline` | `bool` | `False` | `True` = utilise uniquement le cache, pas de téléchargement |
| `show_download_progress` | `bool \| None` | `None` | Barre de progression du téléchargement. `True` / `False` forcent le choix. `None` l'affiche seulement si `sys.stderr` est un terminal et si ni `LIBEMBEDDING_NO_PROGRESS` ni `HF_HUB_DISABLE_PROGRESS_BARS` ne valent `1`, `true`, `yes` ou `on` (casse ignorée) : une bibliothèque, un service ou la CI restent silencieux. Avant la 2.0.2, le défaut était `True`. Même défaut pour `SparseTextEmbedding`, `ImageEmbedding`, `Reranker`, `MultiVectorEmbedding` et `TextEmbeddingPool` (seul le premier worker du pool affiche la barre). |
| `cache_dir` | `str \| None` | `None` | Répertoire de cache des modèles (`None` = `~/.cache/libembedding`) |
| `max_length` | `int` | `0` | Longueur max en tokens (`0` = défaut du modèle) |
| `dim` | `int` | `0` | Dimension de l'embedding pour modèles locaux sans `config.json` |
| `pooling` | `str` | `"mean"` | Stratégie de pooling pour modèles locaux : `"cls"` ou `"mean"` |
| `auto_workers` | `bool` | `False` | `True` = auto-détection du nombre optimal de sessions/workers pour llama.cpp |
| `cache_size` | `int` | `0` | Taille du cache LRU d'embeddings (`0` = désactivé) |
| `quantization` | `str \| None` | `None` | Mode de quantification : `"none"`, `"static"`, `"dynamic"`, `"fp16"` (None = défaut du modèle). **Sélectionne l'entrée de registre qui fournit ce mode**, donc un autre fichier de poids — ce n'est pas une simple option de session. Un mode absent du registre pour ce modèle lève `ModelNotFoundError` en indiquant les modes disponibles. ⚠️ `"auto"` est accepté par ce paramètre mais **ne sélectionne aucun poids** : il charge l'entrée par défaut (FP32) et la propriété `.quantization` rapporte `"auto"`. Pour une auto-sélection mesurée, utiliser `preferred_quantization="auto"`. ⚠️ `"fp16"` n'est pas de l'INT8 : ce sont des poids `FLOAT16` servis par un graphe optimisé ORT. Sur un CPU sans arithmétique FP16 native, ils sont plus lents que FP32 tout en occupant moins de disque — utile pour la taille, pas pour le débit. Les quatre entrées `Qdrant/*-onnx-Q` (dont `bge-small-en-v1.5`) sont dans ce cas ; leur suffixe `_Q` et leur description historique « Quantized » ne Changeaient pas. |
| `preferred_quantization` | `str \| None` | `None` | `"auto"` = **sélection mesurée** : les variantes réellement livrées par le registre pour ce modèle sont benchmarkées une fois par (modèle, machine, version de la lib), le gagnant est mis en cache, et les chargements suivants lisent le cache. Règle : sans baseline FP32 mesurable → FP32 ; une variante doit battre FP32 de **plus de 5 %** ; et **l'INT8 dynamique est préféré** — une autre variante doit le battre de **plus de 15 %**. Coût : ~3,5 s au tout premier chargement d'un modèle, puis gratuit. Voir [Quantification](#quantification--fp32-vs-int8) pour les mesures. |
| `truncate_dim` | `int \| None` | `None` | Troncature [Matryoshka](matryoshka.md) : garde les `truncate_dim` premières composantes de chaque vecteur puis les renormalise en L2. Entre `1` et la dimension native (sinon `ValueError`). Réservé aux modèles entraînés en Matryoshka (`nomic-embed-text-v1.5`, `mxbai-embed-large-v1`, `embeddinggemma-300m`). |
| `backend` | `str` | `"auto"` | `"auto"`, `"onnx"` ou `"llama"`. `"auto"` garde le routage par modèle (registre ou répertoire : ONNX Runtime ; `.gguf` : llama.cpp) et ne bascule vers l'équivalent GGUF du registre que si les fichiers ONNX manquent et ne peuvent pas être téléchargés. `"llama"` sert un modèle du registre par son équivalent GGUF (erreur s'il n'y en a pas) ; `"onnx"` refuse un modèle `.gguf`. Voir [Routage des modèles](model_routing.md). |
| `num_threads` | `int \| None` | `None` | **Déprécié** — utiliser `threads` à la place |

#### Méthodes et propriétés

| Membre | Type | Description |
|--------|------|-------------|
| `embed(texts, batch_size=None)` | `np.ndarray` | Embed les textes. Retourne un tableau de forme `(n, dim)` en `float32`. L2-normalisé. |
| `embed_stream(texts, callback, batch_size=None)` | `None` | Embed en streaming — appelle `callback(array, dim, userdata)` pour chaque embedding |
| `embed_batched(texts, batch_size=None)` | `Generator` | Calcule par lots de `batch_size` textes (mémoire bornée) et génère **un vecteur `(dim,)` par texte**, comme `embed_iter`, jamais un tableau `(n, dim)` par lot |
| `dim` | `int` (property) | Dimension des vecteurs renvoyés (`truncate_dim` s'il est défini) |
| `native_dim` | `int` (property) | Dimension produite par le modèle, avant troncature |
| `truncate_dim` | `int \| None` (property) | Taille de troncature Matryoshka, `None` si les vecteurs sont complets |
| `quantization` | `str` (property) | Mode de quantification effectivement utilisé (`"none"`, `"static"`, `"dynamic"`, `"fp16"`). Avec `preferred_quantization="auto"`, indique le mode sélectionné. |
| `quantization_reason` | `str` (property) | Justification du choix quand `preferred_quantization="auto"` a tourné, ex. `"1.69x the fp32 variant (15 -> 26 docs/s)"`. Vide si aucun mode n'a été mesuré (mode explicite, ou modèle sans variante quantifiée). |
| `batch_size` | `int` (property) | Taille de batch configurée |
| `name` | `str` (property) | Nom du modèle ou chemin local |
| `model_name` | `str` (property) | Nom de registre du modèle chargé |
| `backend` | `str` (property) | Runtime qui sert réellement le modèle : `"onnxruntime"` ou `"llama.cpp"` (voir [Backend et provider effectifs](#backend-et-provider-effectifs)) |
| `provider` | `str` (property) | Provider d'exécution réellement utilisé, en minuscules : `"cpu"`, `"cuda"`, `"coreml"`, `"directml"`, `"tensorrt"` ; `"gpu"` pour llama.cpp avec des couches déportées |
| `info()` | `ModelDesc` | Descripteur du modèle chargé |
| `stats()` | `Stats` | Statistiques d'utilisation runtime |
| `close()` | `None` | Libère les ressources C sous-jacentes |
| `__enter__()` | `self` | Support du context manager |
| `__exit__()` | `None` | Appelle `close()` automatiquement |
| `from_mode(mode="balanced", **kwargs)` | `TextEmbedding` | (classmethod) Crée un TextEmbedding depuis un mode prédéfini : `"fast"`, `"balanced"`, `"quality"` |

> **Pas de méthode `list_supported_models()` sur `TextEmbedding`** — elle n'existe
> que sur `SparseTextEmbedding`, `ImageEmbedding` et `Reranker`. Pour les modèles
> texte, utilisez la fonction de module `list_text_models()`.

> **Pas de `from_gguf()` ni de `supports_llamacpp()`.** Le chargement GGUF passe
> par le constructeur : `_is_gguf_model()` reconnaît l'extension `.gguf` et
> bascule sur le backend llama.cpp. Pour un dépôt HuggingFace, passer
> `"repo/filename.gguf"` ; pour un fichier local, passer le chemin.
> `detect_backend(model_name)` indique le backend retenu.

#### Exemple

```python
from libembedding import TextEmbedding
import numpy as np

model = TextEmbedding("BAAI/bge-small-en-v1.5")
embeddings = model.embed(["Hello world", "How are you?"])
print(embeddings.shape)   # (2, 384)
print(embeddings.dtype)   # float32

# Recherche sémantique simple
query = model.embed(["What is AI?"])
scores = embeddings @ query.T
best_idx = scores.argmax()
```

---

### SparseTextEmbedding

Génère des embeddings **sparse** (vecteurs creux avec indices de tokens et poids).
`batch_size=None` utilise le défaut du backend : 256 pour ONNX et 16 pour GGUF.
Le réglage GGUF est un compromis mesuré entre débit, stabilité et nombre de
lots ; batch 2 peut réduire davantage le padding et la mémoire à débit similaire.
Les deux réglages peuvent être surchargés par l'appelant.

#### Constructeur

```python
SparseTextEmbedding(
    model_name="prithivida/Splade_PP_en_v1",
    provider="cpu",
    device_id=0,
    cache_dir=None,
    max_length=0,
    threads=0,
    batch_size=None,
    offline=False,
    show_download_progress=None,
    top_terms=0,
    min_weight=0.0,
    storage_format="dict",  # "dict" ou "index_order"
    workers=0,              # GGUF seulement : graphes indépendants partageant `threads`
    num_threads=None,  # déprécié
)
```

**Modèles disponibles :**

| Nom HuggingFace | Description |
|-----------------|-------------|
| `prithivida/Splade_PP_en_v1` | SPLADE++ (défaut) |
| `BAAI/bge-m3` | BGE-M3 multilingue (poids lexicaux de FlagEmbedding, corrigé par #221) |
| `dorel14/Splade_PP_en_v1-int8` | SPLADE++ en INT8 |
| `dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8` | OpenSearch multilingue (15 langues), requêtes par IDF |

#### Méthodes et propriétés

| Membre | Type | Description |
|--------|------|-------------|
| `embed(texts, batch_size=0, prune_ratio=None)` | `list[SparseEmbedding]` | Encode des documents. `prune_ratio` (par exemple `0.1`) ne garde que les poids d'au moins cette fraction du plus grand poids du vecteur |
| `query_embed(texts)` | `list[SparseEmbedding]` | Encode des requêtes. Avec un modèle asymétrique (`inference_free_queries`), sans faire tourner le modèle : les tokens de la requête pondérés par `idf.json`. Sinon, identique à `embed()` |
| `inference_free_queries` | `bool` (property) | `True` si le modèle fournit des poids IDF pour les requêtes |
| `batch_size` | `int` (property) | Taille de batch configurée |
| `name` | `str` (property) | Nom du modèle |
| `backend` | `str` (property) | `"onnxruntime"` ou `"ggml-sparse"` (runtime ggml maison des GGUF SPLADE, pas llama.cpp) |
| `provider` | `str` (property) | Provider d'exécution réellement utilisé (`"cpu"` pour `"ggml-sparse"`) |
| `info()` | `ModelDesc` | Descripteur du modèle |
| `stats()` | `Stats` | Statistiques d'utilisation runtime |
| `close()` | `None` | Libère les ressources |
| `list_supported_models()` | `list[ModelInfo]` | (static) Liste les modèles sparse |

#### Exemple

```python
from libembedding import SparseTextEmbedding

sparse = SparseTextEmbedding()
results = sparse.embed(["machine learning algorithms"])

for r in results:
    print(r.indices.shape, r.values.shape)
    # indices : tableau int32 des token IDs
    # values : tableau float32 des poids
```

---

### ImageEmbedding

Génère des embeddings denses à partir d'images.

#### Constructeur

```python
ImageEmbedding(
    model_name="Qdrant/clip-ViT-B-32-vision",
    provider="cpu",
    device_id=0,
    cache_dir=None,
    threads=0,
    batch_size=30,
    offline=False,
    show_download_progress=None,
    dim=0,
    num_threads=None,  # déprécié
)
```

#### Méthodes et propriétés

| Membre | Type | Description |
|--------|------|-------------|
| `embed_files(paths, batch_size=None)` | `np.ndarray` | Embed à partir de chemins de fichiers. Forme : `(n, dim)` |
| `embed_bytes(images, batch_size=None)` | `np.ndarray` | Embed à partir de données bytes brutes (JPEG, PNG, etc.) |
| `dim` | `int` (property) | Dimension de l'embedding |
| `batch_size` | `int` (property) | Taille de batch configurée |
| `name` | `str` (property) | Nom du modèle |
| `backend` | `str` (property) | Toujours `"onnxruntime"` |
| `provider` | `str` (property) | Provider d'exécution réellement utilisé |
| `info()` | `ModelDesc` | Descripteur du modèle |
| `close()` | `None` | Libère les ressources |
| `list_supported_models()` | `list[ModelInfo]` | (static) Liste les modèles image |

#### Exemple

```python
from libembedding import ImageEmbedding

model = ImageEmbedding()
embeddings = model.embed_files(["photo.jpg", "diagram.png"])
print(embeddings.shape)  # (2, 512)
```

---

### Reranker

Score et trie des documents par pertinence par rapport à une requête (cross-encoder).

Sur ONNX, requête et document sont encodés comme une vraie paire de séquences, selon le `post_processor` du `tokenizer.json` (gabarit de paire, tokens spéciaux, `token_type_ids`), avec troncature `longest_first` ; à défaut, style BERT `[CLS] q [SEP] d [SEP]`. Sur GGUF (llama.cpp), la paire est construite depuis les tokens spéciaux du vocabulaire (BERT : `[CLS] q [SEP] d [SEP]` ; XLM-R : `<s> q </s></s> d </s>`), même troncature.

#### Constructeur

```python
Reranker(
    model_name="BAAI/bge-reranker-base",
    provider="cpu",
    device_id=0,
    cache_dir=None,
    max_length=0,
    threads=0,
    batch_size=256,
    offline=False,
    show_download_progress=None,
    backend="auto",
    quantization=None,
    cache_size=0,
    num_threads=None,  # déprécié
)
```

**Modèles disponibles :**

| Nom HuggingFace | Description |
|-----------------|-------------|
| `BAAI/bge-reranker-base` | BGE Reranker base (défaut) |
| `BAAI/bge-reranker-v2-m3` | BGE Reranker v2 multilingue |
| `jinaai/jina-reranker-v1-turbo-en` | Jina Reranker v1 turbo |
| `jinaai/jina-reranker-v2-base-multilingual` | Jina Reranker v2 base multilingue |
| `jinaai/jina-reranker-v1-turbo-en-quantized` | Jina Reranker v1 turbo English (INT8) |
| `Alibaba-NLP/gte-multilingual-reranker-base` | GTE Reranker multilingue, 70+ langues (INT8) |
| `Horizon-Labs/multilingual-reranker-small` | Horizon Labs Reranker small multilingue, 40+ langues (embeddings INT8) |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | mMiniLMv2 L12 multilingue, 14 langues, le plus rapide des multilingues (INT8) |

> **`quantization=` ne change pas les poids du reranker.** Contrairement à
> `TextEmbedding`, il ne résout pas l'entrée de registre : il ne règle que des
> options de session ONNX Runtime. Pour obtenir l'INT8, passer le **nom** de
> l'entrée quantifiée — `jinaai/jina-reranker-v1-turbo-en-quantized`, qui pointe
> sur `onnx/model_quantized.onnx` du dépôt `jinaai/jina-reranker-v1-turbo-en`.
> Contrairement aux modèles texte, les entrées reranker quantifiées ont un
> `model_name` **distinct** de leur version FP32, ce qui est précisément pourquoi
> aucune résolution par mode n'y est possible aujourd'hui.

#### Méthodes et propriétés

| Membre | Type | Description |
|--------|------|-------------|
| `rerank(query, documents, batch_size=0)` | `list[RerankResult]` | Retourne les résultats triés par score décroissant |
| `batch_size` | `int` (property) | Taille de batch configurée |
| `name` | `str` (property) | Nom du modèle |
| `backend` | `str` (property) | `"onnxruntime"` ou `"llama.cpp"` : avec `backend="auto"`, un modèle sans fichiers ONNX peut être servi par son équivalent GGUF, et c'est ici que la bascule se voit |
| `provider` | `str` (property) | Provider d'exécution réellement utilisé (`"cpu"` pour llama.cpp) |
| `info()` | `ModelDesc` | Descripteur du modèle |
| `stats()` | `Stats` | Statistiques d'utilisation runtime |
| `close()` | `None` | Libère les ressources |
| `list_supported_models()` | `list[ModelInfo]` | (static) Liste les modèles reranker |
| `auto(profile="balanced", **kwargs)` | `Reranker` | (static) Crée un Reranker auto-configuré par profil |

Une instance peut être partagée entre threads, mais ses appels s'exécutent l'un après
l'autre : un seul appel utilise déjà tous les threads configurés. Voir
[Thread safety](advanced_usage.md#thread-safety).

#### Exemple

```python
from libembedding import Reranker

reranker = Reranker("BAAI/bge-reranker-base")
ranked = reranker.rerank(
    "What is deep learning?",
    [
        "Deep learning uses neural networks",
        "The weather is sunny today",
        "Neural networks are inspired by biological brains",
    ],
)

for r in ranked:
    print(f"doc[{r.index}] score={r.score:.4f}")
```

---

### MultiVectorEmbedding

Embeddings multi-vecteurs (interaction tardive, ColBERT) : une matrice float32
`[n_tokens, dim]` par texte. Backend ONNX Runtime uniquement. Le modèle est soit un
**répertoire local** (`model.onnx` ou `vespa_colbert.onnx`, `tokenizer.json`, et
`onnx_config.json` optionnel), soit une **entrée du registre**
(`"answerdotai/answerai-colbert-small-v1"`, téléchargée dans le cache au premier
usage ; un répertoire existant l'emporte). La lib embarque ; elle n'indexe ni ne recherche :
le scoring se fait avec `maxsim` / `maxsim_batch`. Alias :
`LateInteractionTextEmbedding` (nommage FastEmbed). API C :
`multivector_embedding.h` (`lembed_multivector_*`).

#### Constructeur

```python
MultiVectorEmbedding(
    model_dir, *, provider="cpu", threads=0, batch_size=0,
    query_maxlen=None, doc_maxlen=None, normalize=True,
    query_expansion=None, attend_to_expansion=None,
    cache_dir=None, offline=False, show_download_progress=None,
)
```

`cache_dir` / `offline` / `show_download_progress` : modèles du registre uniquement
(`show_download_progress=None` : même règle que `TextEmbedding`, barre affichée sur un
terminal seulement ; le défaut était `False` avant la 2.0.2).
`MultiVectorEmbedding.list_supported_models()` liste le registre.
`query_maxlen` / `doc_maxlen` : surcharge des longueurs (défaut modèle : 32 / 300).
`query_expansion` : padding des requêtes avec `[MASK]` (`None` = activé).
`attend_to_expansion` : `None` = suit le modèle.

#### Méthodes et propriétés

| Membre | Type | Description |
|--------|------|-------------|
| `embed(texts, *, mode="document")` | `list[np.ndarray]` | Une matrice `[n_i, dim]` par texte ; `mode` = `"document"` ou `"query"` |
| `query_embed(query)` | `Iterator[np.ndarray]` | Requête(s) (`str` ou liste), mode `query` |
| `passage_embed(texts)` | `Iterator[np.ndarray]` | Documents, mode `document` |
| `dim` | `int` (property) | Dimension des vecteurs |
| `backend` | `str` (property) | `"onnxruntime"` |
| `info()` / `stats()` | `ModelDesc` / `Stats` | Descripteur et statistiques |
| `close()` | `None` | Libère les ressources (idempotent) ; utilisable avec `with` |

Les erreurs sont des sous-classes de `LembedError` (répertoire ou fichier
manquant : `IOError` ; chemin `.gguf` : `UnsupportedError` ; téléchargement du
registre impossible : `DownloadError`).

#### Exemple

```python
from libembedding import MultiVectorEmbedding, maxsim

with MultiVectorEmbedding("/chemin/vers/answerai-colbert-small-v1") as mv:
    (q,) = mv.query_embed("what is the capital of France?")   # (32, 96)
    docs = list(mv.passage_embed(["Paris is the capital of France.",
                                  "Bananas grow in tropical climates."]))
    scores = [maxsim(q, d) for d in docs]                      # le 1er est le plus haut
```

Pour beaucoup de documents, `embed_ragged()` renvoie une paire `(data, offsets)` (un seul
tableau float32 `(total, dim)` et des offsets int64 `n + 1`) que `maxsim_batch(q, (data, offsets))`
transmet au code natif sans aucune copie ; passer une liste de matrices oblige à les
concaténer à chaque appel (environ 90 Mo pour 1000 documents longs).

```python
    data, offsets = mv.embed_ragged(texts)       # document i = data[offsets[i]:offsets[i + 1]]
    scores = maxsim_batch(q, (data, offsets))    # zéro copie
```

#### Performances

Mesuré contre pylate (même modèle, mêmes longueurs 32 / 300) sur i7-1065G7, 3 rounds :
`MultiVectorEmbedding` est 1,14 à 1,5 fois plus rapide à batch 32 (documents courts
242 contre 160 textes/s, SciFact 10,8 contre 9,5), jusqu'à 3 fois plus rapide à batch 1,
charge le modèle en 0,9 s contre 8,5 s et consomme 247 à 493 Mo contre 553 à 1021 Mo.
Les scores MaxSim concordent avec pylate (Spearman 1,0000). Le noyau `maxsim` est
mono-thread : sur des documents longs (236 vecteurs) il est plus lent que numpy/BLAS.
Protocole et limites : `benchmarks/multivector/results.md`.

---

## Types de données

### TextEmbeddingPool

Pool de sessions ONNX pour le parallélisme inter-sessions. Voir [performance_tuning.html](performance_tuning.html).

```python
@dataclass(frozen=True)
class TextEmbeddingPool:
    model_name: str
    workers: int = 0                  # nombre de sessions (0 = auto-detect)
    threads_per_worker: int = 1       # threads par session
    batch_size: int = 256
    provider: str = "cpu"
    offline: bool = False
    show_download_progress: bool | None = None  # None = terminal seulement
    cache_dir: str | None = None
    max_length: int = 0
    dim: int = 0
    pooling: str = "mean"
    autotune: bool = False            # auto-tune tous les paramètres
    autotune_texts: list[str] = None  # corpus pour l'autotune
    autotune_max_samples: int = 100   # taille d'échantillon max
    cache_size: int = 0               # LRU cache par worker (0 = désactivé)
    quantization: str | None = None   # mode de quantification
    preferred_quantization: str | None = None  # "auto" : mesuré une fois
    truncate_dim: int | None = None   # troncature Matryoshka
    backend: str = "auto"             # "auto", "onnx" ou "llama"
```

`preferred_quantization` et `backend` ont le même sens que pour `TextEmbedding`.
Avec `preferred_quantization="auto"`, seul le premier worker mesure les variantes ;
les autres chargent la variante gagnante, sans nouvelle mesure. Le pool ne mélange
donc jamais deux variantes.

**Méthodes :**

| Membre | Type | Description |
|--------|------|-------------|
| `embed(texts)` | `np.ndarray` | Embed les textes en parallèle |
| `num_workers` | `int` (property) | Nombre de workers actifs |
| `quantization` | `str` (property) | Mode utilisé par tous les workers |
| `quantization_reason` | `str` (property) | Raison du choix de `"auto"` (vide sinon) |
| `dim` | `int` (property) | Dimension de l'embedding |
| `close()` | `None` | Libère les ressources |

### TuningResult

Résultat de l'autotune pour un modèle.

```python
@dataclass(frozen=True)
class TuningResult:
    workers: int
    threads: int
    batch_size: int
    throughput_docs_sec: float
    latency_ms: float
    memory_mb: float
```

### SparseTuningResult

```python
@dataclass(frozen=True)
class SparseTuningResult:
    top_k: int
    min_weight: float
    storage_format: int
    threads: int
    batch_size: int
    throughput_docs_sec: float
    latency_ms: float
    memory_mb: float
```

### ImageTuningResult

```python
@dataclass(frozen=True)
class ImageTuningResult:
    threads: int
    batch_size: int
    throughput_docs_sec: float
    latency_ms: float
    memory_mb: float
```

### RerankerTuningResult

```python
@dataclass(frozen=True)
class RerankerTuningResult:
    threads: int
    batch_size: int
    max_tokens: int
    throughput_docs_sec: float
    latency_ms: float
    p95_latency_ms: float
    memory_mb: float
```

### ModelSelectionResult

Résultat de la sélection automatique de modèle.

```python
@dataclass(frozen=True)
class ModelSelectionResult:
    model_code: str
    model_name: str
    dim: int
    workers: int
    threads: int
    batch_size: int
    throughput_docs_sec: float
    latency_ms: float
    memory_mb: float
    score: float
```

### Fonctions globales

| Fonction | Description |
|----------|-------------|
| `autotune(model_name, full=False, texts=None, max_sample_size=100)` | Auto-tune un modèle. Retourne `TuningResult`. `texts` fournit un corpus de mesure (échantillonné à `max_sample_size`) ; `None` utilise un corpus synthétique. |
| `autotune_unified(task="embedding", model_name=None, *, full=False, objective=None, texts=None, max_latency_ms=0.0, min_tokens=0, max_sample_size=100)` | **Recommandé.** Auto-tune unifié pour les quatre tâches (`"embedding"`, `"reranking"`, `"image"`, `"sparse"`). Retourne `UnifiedTuningResult`. Voir [Unified Tuning](#unified-tuning). |
| `clear_autotune_cache_unified(task, model_name=None)` | Efface le cache d'autotune d'une tâche pour un modèle (`None` = tous les modèles de la tâche). |
| `sparse_autotune(model_name, *, full=False)` | Historique : auto-tune l'embedding sparse (threads × batch). Retourne `SparseTuningResult`. |
| `image_autotune(model_name, *, full=False)` | Historique : auto-tune l'embedding image. Retourne `ImageTuningResult`. |
| `reranker_autotune(model_name, *, full=False, objective="balanced")` | Historique : auto-tune le reranker. Retourne `RerankerTuningResult`. |
| `reranker_auto_config(model_name, target_latency_ms=500, objective="balanced")` | Configuration automatique du reranker pour un budget de latence. |
| `reranker_auto_config_profile(profile="balanced", model_name=...)` | Configuration du reranker via un profil. |
| `reranker_autotune_constrained(model_name, *, full=False, objective="balanced", min_tokens=64, max_latency_ms=500.0)` | Historique : auto-tune avec contraintes. |
| `clear_reranker_autotune_cache(model_name=None)` | Efface le cache d'autotune du reranker. |
| `auto_select_model(use_case="balanced", *, force=False)` | Sélectionne le meilleur modèle. Retourne `ModelSelectionResult` avec `reason`, `candidates` (`ModelCandidate`), `from_cache` et `cache_path`. La décision est enregistrée : les appels suivants ne mesurent rien. `force=True` reclasse. |
| `clear_autotune_cache(model_name=None)` | Efface le cache d'autotune texte (avec `None`, **tout** le répertoire d'autotune). |
| `cache_path()` | Chemin du fichier de cache d'autotune. |

---

### Unified Tuning

L'auto-tune unifié fournit un point d'entrée unique pour tous les types de tâches (texte, sparse, image, reranking). Il s'appuie sur `lembed_autotune_ex()` côté C.

```python
from libembedding import autotune_unified

result = autotune_unified(
    "reranking",
    "jinaai/jina-reranker-v1-turbo-en-quantized",
    objective="latency",                      # défaut : "throughput" (embedding, sparse, image), "balanced" (reranking)
    texts=[*documents, query],                # reranking : le DERNIER texte est la requête
    max_latency_ms=300.0,                     # budget p95 par appel de tuning (0 = aucun)
    min_tokens=128,                           # reranking uniquement
)
```

Si aucune configuration ne tient dans `max_latency_ms`, la meilleure configuration sans contrainte est renvoyée : comparer `result.p95_latency_ms` au budget. `texts` est refusé pour `"image"`. Pour `"sparse"`, `top_k`, `min_weight` et `storage_format` ne sont pas réglés par le tuner : ils reflètent les valeurs par défaut du modèle. Détails, grilles, méthodologie et mesures : [Performance](performance_tuning.html#auto-tune-unifié-api-unifiée).

#### UnifiedTuningResult

```python
@dataclass(frozen=True)
class UnifiedTuningResult:
    task: str
    threads: int
    batch_size: int
    workers: int            # embedding uniquement
    max_tokens: int         # reranking uniquement
    throughput_docs_sec: float
    latency_ms: float       # par appel ; amortie par texte pour "embedding"
    p95_latency_ms: float
    memory_mb: float        # estimation (delta de RSS), pas un pic absolu
    top_k: int = 0          # sparse : valeur par défaut du modèle (non réglée)
    min_weight: float = 0.0 # sparse : idem
    storage_format: int = 0 # sparse : idem
```

---

### LlamaError

Sous-classe de `LembedError`, levée pour les erreurs du backend llama.cpp/GGUF.
Comme les autres exceptions, elle expose :

- `status_code` (`int`) — `LEMBED_ERROR_LLAMA`
- `message` (`str`) — `"llama.cpp error"`
- `detail` (`str`) — détail technique renvoyé par llama.cpp

```python
from libembedding import LlamaError

try:
    model = TextEmbedding("/path/to/model.gguf")
except LlamaError as e:
    print(f"Erreur llama.cpp: {e.detail}")
```

---

### SparseEmbedding

```python
@dataclass(frozen=True)
class SparseEmbedding:
    indices: np.ndarray  # int32 — token IDs
    values:  np.ndarray  # float32 — poids des tokens
```

### RerankResult

```python
@dataclass(frozen=True)
class RerankResult:
    index: int   # index du document dans la liste d'entrée
    score: float # score de pertinence (plus élevé = plus pertinent)
```

### ModelInfo

```python
@dataclass(frozen=True)
class ModelInfo:
    model_name:    str   # ex: "BAAI/bge-small-en-v1.5"
    model_code:    str   # code HF repo, ex: "Xenova/bge-small-en-v1.5"
    model_file:    str   # ex: "onnx/model.onnx"
    description:   str
    dim:           int   # dimension de l'embedding
    max_tokens:    int   # longueur max en tokens
    pooling:       str   # "cls" ou "mean"
    quantization:  str   # "none", "static", "dynamic"
    download_size_mb: int = -1  # taille du téléchargement en Mo, -1 si inconnue
```

### ModelDesc

```python
@dataclass(frozen=True)
class ModelDesc:
    name: str
    dimension: int     # modèles sparse : taille du vocabulaire
    max_length: int
    pooling: str       # "cls" ou "mean" ; "max" pour les modèles sparse
    num_threads: int   # threads utilisés : threads=0 (auto) est résolu
    batch_size: int
    provider: str = "cpu"          # provider demandé ("llama" pour tout contexte GGUF)
    device_id: int = 0
    quantization: str = "none"
    cache_size: int = 0
    backend: str = ""              # "onnxruntime", "llama.cpp" ou "ggml-sparse"
    effective_provider: str = ""   # provider réellement utilisé : "cpu", "cuda", ...
```

`backend` et `effective_provider` sont ajoutés en fin de classe avec une valeur
par défaut : le code qui construit un `ModelDesc` par position continue de
fonctionner. `info()` les remplit toujours.

### Backend et provider effectifs

Chaque modèle indique quel runtime le sert et sur quel provider il tourne
réellement (propriétés `backend` / `provider`, champs `info().backend` /
`info().effective_provider`) :

| `backend` | Signification | `provider` |
|---|---|---|
| `"onnxruntime"` | Modèle ONNX | `"cpu"`, ou le provider demandé s'il a pu être attaché |
| `"llama.cpp"` | Modèle GGUF dense ou reranker | `"cpu"` ; `"gpu"` si `llama_n_gpu_layers != 0` et que ggml dispose d'un périphérique GPU (aucun dans les builds livrés) |
| `"ggml-sparse"` | Modèle GGUF SPLADE (runtime ggml maison) | `"cpu"` |

**Provider demandé explicitement mais indisponible : erreur.** `"cpu"` est la
valeur par défaut et il n'existe pas de provider « auto » : toute autre valeur
est une demande explicite. Si elle ne peut pas être attachée (build sans CUDA,
DirectML ou TensorRT, CoreML hors Apple, `"llama"` sur un modèle ONNX, valeur
inconnue), la construction lève `UnsupportedError` avec la raison, au lieu de
tourner sur CPU sans le dire. La vérification a lieu avant l'analyse du modèle.

```python
from libembedding import TextEmbedding
from libembedding.exceptions import UnsupportedError

try:
    model = TextEmbedding("BAAI/bge-small-en-v1.5", provider="cuda")
except UnsupportedError as e:
    print(e.detail)  # "Execution provider CUDA was requested but is not available: ..."

model = TextEmbedding("BAAI/bge-small-en-v1.5")
print(model.backend, model.provider)  # onnxruntime cpu
```

**Bascule `Reranker(backend="auto")` vers GGUF : conservée mais visible.** Quand
le modèle demandé n'a pas de fichiers ONNX et qu'un équivalent GGUF existe, le
reranker est servi par llama.cpp : `reranker.backend` vaut alors `"llama.cpp"`,
et `LIBEMBEDDING_VERBOSE=1` écrit la bascule sur stderr.

---

### Stats

Statistiques d'utilisation runtime pour un contexte d'embedding.

```python
@dataclass(frozen=True)
class Stats:
    texts_embedded: int    # total texts processed
    batches_run: int       # total ONNX batches executed
    avg_latency_ms: float  # average latency per embed() call (ms)
    cache_hits: int = 0    # LRU cache hits (0 if disabled)
    cache_misses: int = 0  # LRU cache misses (0 if disabled)
```

Disponible via la méthode `.stats()` sur `TextEmbedding`, `Reranker`, `ImageEmbedding` et `SparseTextEmbedding`.

### EmbeddingCache

Cache LRU thread-safe pour les embeddings denses. Peut être utilisé standalone ou via le paramètre `cache_size` des constructeurs.

```python
from libembedding import EmbeddingCache

cache = EmbeddingCache(capacity=4096, ttl_seconds=0, dim=0)
cache.put("text", np.array([...], dtype=np.float32))
vec = cache.get("text")  # np.ndarray | None
cache.clear()
```

| Méthode | Retour | Description |
|---------|--------|-------------|
| `put(text, vec)` | `None` | Stocker un embedding |
| `get(text, dim=None)` | `np.ndarray \| None` | Récupérer un embedding |
| `clear()` | `None` | Supprimer toutes les entrées |
| `capacity` | `int` | Capacité maximale |
| `current_size` | `int` | Nombre actuel d'entrées |
| `close()` | `None` | Libérer les ressources C |

---

## Fonctions de similarité

Comparaison native de vecteurs d'embedding.

| Fonction | Description |
|----------|-------------|
| `cosine_similarity(a, b)` | Similarité cosinus |
| `dot_product(a, b)` | Produit scalaire |
| `euclidean_distance(a, b)` | Distance euclidienne (L2) |
| `maxsim(query, doc)` | Score MaxSim (ColBERT) : somme sur les lignes de `query` du produit scalaire max avec les lignes de `doc` (matrices float32 2-D) |
| `maxsim_batch(query, docs)` | Un score MaxSim par document (`docs` : séquence de matrices float32, ou paire `(data, offsets)` transmise sans copie, voir `MultiVectorEmbedding.embed_ragged`), dans l'ordre d'entrée |

```python
from libembedding import cosine_similarity, dot_product, euclidean_distance
import numpy as np

a = np.array([0.1, 0.2, 0.3], dtype=np.float32)
b = np.array([0.4, 0.5, 0.6], dtype=np.float32)

sim = cosine_similarity(a, b)
dp = dot_product(a, b)
dist = euclidean_distance(a, b)
```

---

## Benchmark unifié

Comparaison des backends ONNX et llama.cpp avec auto-tuning.

| Classe/Constante | Description |
|------------------|-------------|
| `Benchmark` | Benchmark avec auto-tuning et comparaison multi-backends |
| `BenchmarkResult` | Résultat pour un modèle x backend |
| `ComparisonResult` | Résultats de comparaison avec recommandation |
| `Metrics` | Métriques d'un benchmark (throughput, latencies, mémoire) |
| `HardwareInfo` | Informations hardware détectées |
| `CorpusType` | Catégories de corpus (SHORT, MEDIUM, LONG, MIXED, MULTILINGUAL, EDGE_CASES) |
| `Objective` | Objectifs d'optimisation (LATENCY, THROUGHPUT, BALANCED, MEMORY) |

```python
from libembedding import Benchmark, Objective, detect_backend, cache_path, clear_cache

# Détection backend
backend = detect_backend("BAAI/bge-small-en-v1.5")

# Benchmark
bench = Benchmark()
result = bench.autotune("path/to/model.gguf", "llama.cpp", objective=Objective.BALANCED)
comparison = bench.compare_all(onnx_path="model.onnx", gguf_path="model.gguf")

# Utilitaires
path = cache_path()
clear_cache()
```

---

## Gestion des erreurs

Toutes les exceptions héritent de `LembedError` :

```python
from libembedding import LembedError
from libembedding.exceptions import (
    InvalidArgumentError,
    OutOfMemoryError,
    OnnxRuntimeError,
    TokenizerError,
    DownloadError,
    IOError,
    ModelNotFoundError,
    UnsupportedError,
    BatchSizeError,
    LlamaError,
)
```

**Hiérarchie :**

```
LembedError (Exception)
├── InvalidArgumentError   — argument NULL ou hors plage
├── OutOfMemoryError       — échec d'allocation
├── OnnxRuntimeError       — erreur ONNX Runtime
├── TokenizerError         — erreur de chargement/encodage du tokenizer
├── DownloadError          — échec de téléchargement
├── IOError                — erreur fichier
├── ModelNotFoundError     — modèle inconnu
├── UnsupportedError       — fonctionnalité désactivée à la compilation, ou modèle du registre au-dessus de la limite mobile (Android/iOS)
├── BatchSizeError         — taille de batch incompatible
└── LlamaError             — erreur du backend llama.cpp/GGUF
```

#### Exemple de gestion

```python
from libembedding import TextEmbedding
from libembedding.exceptions import ModelNotFoundError, OnnxRuntimeError

try:
    model = TextEmbedding("modele/inexistant")
except ModelNotFoundError as e:
    print(f"Modèle non trouvé : {e.detail}")
except OnnxRuntimeError as e:
    print(f"Erreur ONNX : {e.detail}")
except LembedError as e:
    print(f"Erreur libembedding [{e.status_code}] : {e.message}")
```

Chaque exception possède :
- `status_code` (`int`) — code d'erreur C
- `message` (`str`) — message générique (ex: `"ONNX Runtime error"`)
- `detail` (`str`) — détail technique (ex: message d'erreur ORT)

---

## Fonctions utilitaires

```python
import libembedding

# Lister les modèles par catégorie
libembedding.list_text_models()      # list[ModelInfo]
libembedding.list_sparse_models()    # list[ModelInfo]
libembedding.list_image_models()     # list[ModelInfo]
libembedding.list_reranker_models()  # list[ModelInfo]

# Les modèles sous licence non compatible MIT (ModelInfo.restricted, licence
# dans ModelInfo.license) sont refusés au chargement et absents des listes,
# sauf si LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES est défini (#201).
libembedding.list_reranker_models(include_restricted=True)  # les inclut
libembedding.restricted_licenses_allowed()                  # bool

# Limite de taille des modèles du registre (Mo) : 150 sur Android et iOS,
# 0 (aucune limite) ailleurs. Sur mobile, list_*_models() ne renvoie que les
# modèles dans la limite. Voir Plateformes.
libembedding.mobile_model_limit_mb()  # int
```

Voir [Plateformes](platforms.html) pour la limite mobile (`UnsupportedError`,
`LIBEMBEDDING_ALLOW_LARGE_MODELS`, `LIBEMBEDDING_FORCE_MOBILE_MODEL_LIMIT`).

### Auto-tuning workers (C API)

```c
#include <libembedding/worker_autotune.h>

lembed_worker_config_t cfg = lembed_detect_optimal_workers();
printf("Physical cores: %d\n", cfg.physical_cores);
printf("Optimal workers: %d\n", cfg.optimal_workers);
printf("Optimal threads: %d\n", cfg.optimal_threads);

int workers = lembed_recommended_workers_for_model("/path/to/model.gguf");
```

### Embedding modes (C API)

```c
#include <libembedding/embedding_mode.h>

lembed_embedding_mode_t mode = LEMBED_MODE_BALANCED;
lembed_text_model_t model = lembed_recommended_model_for_mode(mode);
const char* mode_str = lembed_mode_to_string(mode);  // "balanced"
```

### Embedding cache (C API)

```c
#include <libembedding/embedding_cache.h>

lembed_cache_config_t cfg = lembed_cache_config_default();
cfg.capacity = 4096;
cfg.ttl_seconds = 3600;  // 1 heure

lembed_cache_t* cache = lembed_cache_create(&cfg);
float* vec = NULL;
int dim = 0;
if (lembed_cache_get(cache, "Hello world", &vec, &dim)) {
    // cache hit
} else {
    // cache miss : calculer l'embedding puis stocker
    float embedding[384];
    // ... calcul ...
    lembed_cache_put(cache, "Hello world", embedding, 384);
}

lembed_cache_free(cache);
```

### Backend et provider effectifs (C API)

Deux accesseurs par type de contexte. Ils renvoient des chaînes statiques (à ne
pas libérer), `NULL` si le contexte est `NULL`. Aucun champ n'est ajouté à
`lembed_model_desc_t` : sa taille (ABI) ne change pas.

| Fonction | Valeurs |
|---|---|
| `lembed_text_embedding_backend_name(ctx)` | `"onnxruntime"`, `"llama.cpp"` |
| `lembed_text_embedding_effective_provider(ctx)` | `"CPU"`, `"CUDA"`, `"CoreML"`, `"DirectML"`, `"TensorRT"` ; llama.cpp : `"CPU"`, ou `"GPU"` si des couches sont déportées sur un périphérique GPU ggml |
| `lembed_sparse_text_embedding_backend_name(ctx)` | `"onnxruntime"`, `"ggml-sparse"` |
| `lembed_sparse_text_embedding_effective_provider(ctx)` | idem ONNX ; `"CPU"` pour `"ggml-sparse"` |
| `lembed_reranker_backend_name(ctx)` | `"onnxruntime"`, `"llama.cpp"` |
| `lembed_reranker_effective_provider(ctx)` | idem ONNX ; `"CPU"` pour llama.cpp |
| `lembed_image_embedding_backend_name(ctx)` | `"onnxruntime"` |
| `lembed_image_embedding_effective_provider(ctx)` | idem ONNX |

Les noms de provider suivent l'orthographe de `lembed_execution_provider_name()`.

```c
lembed_text_options_t opts = lembed_text_options_default();
opts.provider = LEMBED_PROVIDER_CUDA;
lembed_text_embedding_t* ctx = NULL;
lembed_status_t s = lembed_text_embedding_create(&opts, &ctx);
if (s == LEMBED_ERROR_UNSUPPORTED) {
    /* "Execution provider CUDA was requested but is not available: ..." */
    fprintf(stderr, "%s\n", lembed_last_error());
    opts.provider = LEMBED_PROVIDER_CPU;
    s = lembed_text_embedding_create(&opts, &ctx);
}
printf("%s on %s\n", lembed_text_embedding_backend_name(ctx),
       lembed_text_embedding_effective_provider(ctx));  /* onnxruntime on CPU */
```

**Changement de comportement (décision D3).** Un provider autre que
`LEMBED_PROVIDER_CPU` qui ne peut pas être attaché à la session ONNX Runtime fait
échouer la création avec `LEMBED_ERROR_UNSUPPORTED` et un message dans
`lembed_last_error()`, au lieu de basculer silencieusement sur CPU.
`LEMBED_PROVIDER_CPU` est la valeur par défaut des structures d'options et il
n'existe pas de provider « auto » : toute autre valeur est une demande explicite.
Cela vaut aussi pour `LEMBED_PROVIDER_LLAMACPP` passé à un modèle ONNX et pour
une valeur hors énumération. Les chemins GGUF (llama.cpp, `ggml-sparse`)
ignorent le provider comme avant.

La bascule `LEMBED_BACKEND_AUTO` du reranker (modèle ONNX introuvable, entrée
GGUF correspondante) est conservée : `lembed_reranker_backend_name()` renvoie
alors `"llama.cpp"` et `LIBEMBEDDING_VERBOSE=1` journalise la bascule.
