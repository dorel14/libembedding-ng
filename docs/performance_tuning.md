---
title: Performance
nav_order: 5
---

# Performance Tuning

Ce guide couvre les fonctionnalités avancées de performance de libembedding : pool de sessions, auto-tuning, sélection automatique de modèle, bucketing, cache LRU, et modes FAST/BALANCED/QUALITY.

## Sommaire

1. [Pool de sessions (EmbeddingPool)](#pool-de-sessions-embeddingpool)
2. [Auto-Tuning](#auto-tuning)
3. [Sélection automatique de modèle](#sélection-automatique-de-modèle)
4. [Performance llama.cpp / GGUF](#performance-llamacpp--gguf)
5. [Benchmarks](#benchmarks)
6. [Bonnes pratiques](#bonnes-pratiques)
7. [Prérequis CPU](#prérequis-cpu)

---

## Prérequis CPU

Les wheels et binaires x86-64 publiés tournent sur tout CPU x86-64, sans AVX ni AVX2 supposés :

- le code propre à libembedding (tokenizer, pooling, pooling SPLADE, similarité) est compilé pour la
  base x86-64 ; la CI exécute les tests unitaires sous Intel SDE en Nehalem (SSE4.2), Sandy Bridge
  (AVX), Haswell (AVX2), Skylake-X (AVX-512) et Ice Lake (AVX-512 VNNI) ;
- les modèles GGUF tournent sur ggml, livré avec une bibliothèque CPU par niveau de jeu
  d'instructions (`ggml-cpu-x64` … `ggml-cpu-alderlake`) : la meilleure pour la machine est chargée à
  l'exécution, et `libembedding.ggml_cpu_features()` (C : `lembed_ggml_cpu_features()`) indique
  laquelle. À consigner avec tout benchmark GGUF ;
- les modèles ONNX tournent sur ONNX Runtime, qui choisit ses noyaux à l'exécution.

La wheel Linux aarch64 (`manylinux_2_31_aarch64`) tourne sous Linux ARM 64 bits avec glibc 2.31 ou
plus : Raspberry Pi 3/4/5 sous Raspberry Pi OS 64 bits (bullseye, bookworm), Ubuntu 20.04 et
suivants, AWS Graviton, Ampere. ggml fournit huit bibliothèques CPU ARM (`ggml-cpu-armv8.0_1` …
`ggml-cpu-armv9.2_2`) et charge la meilleure à l'exécution. La CI la construit dans un conteneur
`manylinux_2_28` et la teste sur les runners ARM de GitHub ; elle n'a pas encore été testée sur un
Raspberry Pi physique. Sous Raspberry Pi OS 32 bits (armv7l, wheel `manylinux_2_35_armv7l`), ggml
n'a qu'une bibliothèque CPU, compilée pour ARMv7-A avec NEON (pas de sélection à l'exécution). Sous Linux,
les téléchargements HTTPS utilisent le bundle CA du système ; `SSL_CERT_FILE` ou `CURL_CA_BUNDLE`
le remplacent.

La wheel macOS est arm64 (Apple Silicon, macOS 14 ou plus). ggml y est livré avec trois
bibliothèques CPU : `ggml-cpu-apple_m1` (dotprod), `ggml-cpu-apple_m2_m3` (+ i8mm) et
`ggml-cpu-apple_m4` (+ SME). La meilleure est chargée à l'exécution, avec le backend BLAS
d'Accelerate (`ggml-blas`). Sur le runner M1 de la CI, la sélection à l'exécution est au niveau du
build natif : 0,98× en dense GGUF, 1,04× en reranker GGUF (médianes sur 4 tours entrelacés). Pour un build local
qui ne quittera pas la machine, `-DLIBEMBEDDING_ARCH_AVX2=ON` compile le code de libembedding en
AVX2. Les chemins chauds étant dans ONNX Runtime et ggml, l'écart mesuré sur un i7-1065G7 est resté
dans le bruit (dense, sparse ONNX, sparse GGUF : 0,98 à 1,01×).

---

## Pool de sessions (EmbeddingPool)

Pour les petites architectures Transformer (MiniLM, BGE-small, E5-small), le parallélisme **inter-sessions** (plusieurs sessions ONNX indépendantes) est plus efficace que le parallélisme **intra-session** (threads ONNX).

### Quand l'utiliser

| Scénario | Recommandation |
|----------|----------------|
| < 100 embeddings | `TextEmbedding` simple suffit |
| > 100 embeddings | `TextEmbeddingPool` recommandé |
| Production / haut débit | `TextEmbeddingPool` + `autotune=True` |

### Utilisation

```python
from libembedding import TextEmbeddingPool

# Pool avec 8 workers (sessions ONNX indépendantes)
pool = TextEmbeddingPool(
    "Qdrant/all-MiniLM-L6-v2-onnx",
    workers=8,               # nombre de sessions parallèles
    threads_per_worker=1,    # 1 thread par session (évite la contention)
    batch_size=64,
    offline=True,
)

embeddings = pool.embed(texts)
pool.close()
```

### Gain de performance

| Configuration | Docs/s (textes courts) | Speedup |
|---------------|------------------------|---------|
| 1 session × 4 threads | ~100 | 1.0x |
| 4 workers × 1 thread | ~265 | 2.6x |
| **8 workers × 1 thread** | **~360** | **3.6x** |

> **Règle d'or** : `workers × threads ≤ nombre de cœurs CPU`

**Comptez les cœurs physiques, pas les threads logiques.** Avec l'hyperthreading
(SMT), un processeur 4 cœurs annonce 8 threads logiques, mais deux threads d'un
même cœur se partagent ses unités de calcul vectoriel. Mesuré sur un i7-1065G7
(4 cœurs, 8 threads logiques) avec ONNX Runtime : passer de 4 à 8 threads fait
perdre 20 à 30 % de débit au lieu d'en gagner. Le produit `workers × threads`
doit donc rester inférieur ou égal au nombre de **cœurs physiques**.

Valeurs par défaut quand `threads` n'est pas fixé (`threads=0`) :

- **ONNX et GGUF (llama.cpp)** : même règle pour les deux backends (#202) :
  le nombre de **cœurs physiques** sur lesquels le processus peut tourner. Le
  masque d'affinité est respecté (`taskset`, cpuset d'un conteneur,
  `start /affinity`), les threads SMT ne sont pas comptés. Une VM à 2 cœurs
  prend 2 threads, l'i7-1065G7 de mesure en prend 4. Avec plusieurs workers,
  passez `threads=` explicitement.
- **Sparse GGUF** : tous les CPU logiques autorisés, deux threads par worker
  (le réglage mesuré le plus rapide).
- **Autotune et `TextEmbeddingRouter`** : ils partent du nombre de cœurs
  physiques détecté, donc ils appliquent déjà cette règle.

---

## Auto-Tuning

L'auto-tuning trouve automatiquement la configuration optimale (workers, threads, batch_size) pour votre machine et votre corpus.

### Utilisation simple

```python
from libembedding import TextEmbeddingPool

# Autotune avec corpus synthétique (défaut)
pool = TextEmbeddingPool(
    "Qdrant/all-MiniLM-L6-v2-onnx",
    autotune=True,           # active l'auto-tuning
    offline=True,
)
# → benchmark au premier appel (~13 s en QUICK sur un i7-1065G7 4C/8T,
#   indicatif : dépend du CPU et du modèle), puis cache instantané
```

### Autotune avec votre corpus (recommandé)

Pour des résultats plus précis, fournissez un échantillon de vos vrais textes :

```python
# Utilisez un échantillon représentatif de vos données
sample_texts = votre_csv["text_column"].head(1000).tolist()

pool = TextEmbeddingPool(
    "Qdrant/all-MiniLM-L6-v2-onnx",
    autotune=True,
    autotune_texts=sample_texts,    # votre corpus
    autotune_max_samples=100,        # échantillonne 100 textes représentatifs
    offline=True,
)
```

### Cache d'autotuning

Les résultats sont mis en cache par machine + modèle, dans un **seul magasin** pour
les quatre tâches : `%LOCALAPPDATA%\libembedding\autotune` (`~/.cache/libembedding/autotune`
hors Windows). Le texte est à la racine ; `reranker/`, `sparse/` et `image/` ont
leur sous-répertoire. Le nom de fichier encode l'empreinte matérielle et un hash
court de la variante (workload, objectif, mode).

| Événement | Comportement |
|-----------|--------------|
| Premier appel | Benchmark + sauvegarde cache |
| Même machine + modèle + workload | Cache hit (quelques ms) |
| Changement de CPU/ORT/version de la lib/modèle | Cache miss → re-benchmark |
| Même modèle, workload différent | Cache miss (l'empreinte du workload fait partie de la clef) |
| Même workload, objectif, mode ou contrainte différent | Cache miss |

Une entrée de cache est réutilisée uniquement si **toutes** ses dimensions
d'identité correspondent : modèle, empreinte matérielle et logicielle, empreinte
du workload, objectif, mode et contraintes (budget p95, `min_tokens`). Un fichier
de cache corrompu ou tronqué est traité comme un miss, jamais comme un résultat.
Les écritures sont atomiques (fichier temporaire puis renommage), donc une
interruption ne laisse pas de résultat partiel. Les résultats sparse, image et
les résultats contraints sont désormais mis en cache (avant, un appel sparse ou
image répété relançait un tuning de 95 à 170 s). Les anciennes entrées du tuner
texte sont invalidées : elles avaient été mesurées sur le modèle par défaut
quel que soit le modèle demandé.

Mesurer sur son propre corpus :

```python
from libembedding import autotune

result = autotune(
    "Qdrant/all-MiniLM-L6-v2-onnx",
    texts=my_documents,   # échantillonné à max_sample_size (100 par défaut)
)
```

```python
from libembedding import clear_autotune_cache

# Effacer le cache d'un modèle (toutes ses variantes : synthetic et custom)
clear_autotune_cache("Qdrant/all-MiniLM-L6-v2-onnx")

# Effacer tout le cache
clear_autotune_cache()
```

### API complète

```python
# TextEmbedding avec autotune
model = TextEmbedding(
    "Qdrant/all-MiniLM-L6-v2-onnx",
    autotune=True,
    autotune_texts=sample_texts,
    autotune_max_samples=100,
    offline=True,
)

# TextEmbeddingPool avec autotune
pool = TextEmbeddingPool(
    "Qdrant/all-MiniLM-L6-v2-onnx",
    autotune=True,
    autotune_texts=sample_texts,
    autotune_max_samples=100,
    offline=True,
)
```

### Auto-tune unifié (API unifiée)

`autotune_unified()` est le point d'entrée unique pour les quatre tâches
(`"embedding"`, `"reranking"`, `"sparse"`, `"image"`). Il s'appuie sur
`lembed_autotune_ex()` côté C ([référence C](c_api/autotuner.html)).

```python
from libembedding import autotune_unified, clear_autotune_cache_unified

# Défauts : QUICK, corpus synthétique, objectif "throughput"
# (embedding, sparse, image) ou "balanced" (reranking)
result = autotune_unified("embedding", "BAAI/bge-small-en-v1.5")

# Reranker sur vos vraies données : le DERNIER texte est la requête.
# Budget p95 de 300 ms pour une requête complète, sans tronquer sous 128 tokens.
result = autotune_unified(
    "reranking",
    "jinaai/jina-reranker-v1-turbo-en-quantized",
    objective="latency",
    texts=[*candidate_documents, user_query],
    max_latency_ms=300.0,
    min_tokens=128,
)
print(result.threads, result.batch_size, result.max_tokens)
if result.p95_latency_ms > 300.0:
    print("budget non tenable : meilleure configuration sans contrainte renvoyée")

# Purger le cache d'une tâche pour un modèle (None = tous les modèles de la tâche)
clear_autotune_cache_unified("reranking", "jinaai/jina-reranker-v1-turbo-en-quantized")
```

Paramètres : `full=False` (QUICK) ou `True` (FULL) ; `objective` (`"latency"`,
`"throughput"`, `"balanced"`, `"memory"`, `None` = défaut de la tâche) ; `texts`
(workload personnalisé, échantillonné à `max_sample_size=100` ; refusé pour
`"image"`) ; `max_latency_ms` (budget p95 par appel de tuning, `0` = aucun) ;
`min_tokens` (reranking uniquement). `model_name` n'a de défaut que pour
`"embedding"` et `"reranking"`.

**Objectifs.** `latency` minimise le coût de queue P50 + ½(P95 − P50) ;
`throughput` maximise le débit ; `balanced` moyenne les deux coûts normalisés ;
`memory` minimise le delta de RSS (plancher 16 Mo).

**Budget et repli.** Seules les configurations dont le p95 tient dans
`max_latency_ms` sont éligibles. Si aucune ne convient, la meilleure
configuration **sans contrainte** est renvoyée (pas d'erreur) : comparez
`result.p95_latency_ms` au budget. Pour le reranker, le repli conserve le
plancher `min_tokens`. Un appel de tuning est une requête sur tout le workload
(les documents d'une requête de reranking, ou le batch complet) ; les latences du
résultat sont **par appel**, sauf pour `"embedding"` où elles sont amorties
**par texte**.

**`min_tokens` et troncature.** Le tuner du reranker choisit `max_tokens`
(256/64 en QUICK ; 256/128/64/32 en FULL), qui **tronque les documents** : c'est un
compromis qualité/vitesse, pas une pure optimisation. `min_tokens` fixe le plancher
acceptable. À performances égales (écart de 5 %), la configuration qui tronque le
moins l'emporte.

**Ce que le tuner ne règle volontairement pas.** Pour le sparse, `top_k`,
`min_weight` et `storage_format` changent les vecteurs produits, pas seulement la
vitesse : ils ne sont plus choisis par le tuner (seuls threads × batch le sont).
`UnifiedTuningResult` expose ces trois champs avec les valeurs par défaut du modèle,
à titre informatif.

**Grilles.** Texte : découpages des cœurs physiques *P* entre workers et threads
(1×P, 2×P/2, P×1 en QUICK ; + 1×logiques et 4×P/4 en FULL) × batch (32 en QUICK ;
16/32/64/128 en FULL), sur un corpus synthétique de 32 (QUICK) ou 256 (FULL)
textes. Reranker : threads (cœurs physiques et logiques en QUICK ; + 1, 2, P/2 en
FULL) × `max_tokens` × batch. Sparse (ONNX) et image : threads × batch.

**Runtime GGUF sparse.** `sparse_autotune()` (et `lembed_sparse_autotune()`, dont
la structure de résultat est inchangée ; `lembed_sparse_autotune_v2()` renvoie en
plus `workers`, `max_batch_tokens` et `from_cache`) acceptent aussi le nom du registre GGUF sparse (`"SPLADE-PP-En-v1-GGUF"`, déjà en
cache local : le tuner ne télécharge jamais) ou un chemin se terminant par
`.gguf` ; le backend se choisit par le nom (l'option `backend` n'existe que pour le reranker et le texte dense, pas pour le sparse).
La grille est threads × workers (graphes partageant les poids) × batch ×
`max_batch_tokens` (budget de tokens par batch, 512 par défaut). `top_k` et
`min_weight` ne sont jamais réglés. La configuration par défaut est le point 0 de
la grille et elle est renvoyée si aucun candidat ne la bat : le résultat n'est
jamais pire que le défaut sur le même benchmark. Les entrées vont dans le même
cache de tuning (sous-dossier `sparse/`), indexées par le chemin du fichier (ou le
nom du registre) plus sa taille et sa date de modification ; un second appel
renvoie la configuration stockée sans benchmark (`from_cache=True`). Appliquer le
résultat avec `threads=`, `workers=` et `set_max_batch_tokens()` :

```python
r = sparse_autotune("model.gguf")
m = SparseTextEmbedding("model.gguf", threads=r.threads, workers=r.workers)
m.set_max_batch_tokens(r.max_batch_tokens)
```

### Méthodologie de mesure

Les quatre tuners partagent le même moteur :

- **Protocole.** QUICK : 1 warmup + 3 appels chronométrés par configuration ;
  FULL : 2 warmups + 10 appels. Chaque appel est chronométré individuellement
  (horloge monotone) ; on en tire P50 et P95.
- **Racing.** Une configuration dont les **deux premiers** appels chronométrés
  dépassent 2,5 × la meilleure P50 déjà vue est arrêtée sans finir ses appels
  (sauf pour l'objectif `memory`, qui ne s'appuie pas sur la latence).
- **Réutilisation de session.** Les points de la grille qui ne diffèrent que par
  le batch partagent la même session ONNX Runtime au lieu d'en recréer une.
- **Coûts sans unité.** Chaque terme est divisé par la meilleure valeur observée
  sur les configurations éligibles ; un coût est « combien de fois pire que le
  meilleur » (plus petit = meilleur). Les contraintes (budget p95, `min_tokens`)
  filtrent *avant* normalisation, donc une configuration inéligible ne fausse pas
  les références.
- **Égalité à 5 %.** Les coûts à moins de 5 % du meilleur sont traités comme une
  égalité, tranchée vers la configuration préférée (premier point de la grille :
  moins de sessions, moins de troncature, batch plus petit). Le choix ne bascule
  donc pas sur du bruit de mesure.
- **Mémoire.** `memory_mb` est une **estimation** : croissance du RSS entre
  « création + warmup », pas un pic absolu. Le pic RSS est une marque haute par
  processus : à ne pas lire comme l'empreinte exacte d'une configuration.

### Mesures du banc bench_autotune

Mesuré avec `benchmarks/bench_autotune.cpp` (API C publique uniquement), mode
QUICK, build Release, **i7-1065G7 (4C/8T)**, avant → après la refonte du moteur
(commits `e263a90` et suivants) :

| Tâche (modèle) | Tuning à froid | Appel répété (cache) | Débit config choisie vs défauts de la lib |
|----------------|----------------|----------------------|-------------------------------------------|
| texte (`all-MiniLM-L6-v2`) | 22,7 → 12,6 s | ~10–15 ms (déjà en cache avant) | ×1,77 |
| reranker (`jina-reranker-v1-turbo-en`) | 144 → 47 s | ~10–15 ms (déjà en cache avant) | ×3,26 |
| sparse (`Splade_PP_en_v1`) | 96 → 33 s | 95,6 s → 11 ms | ×1,01 |
| image (`clip-ViT-B-32-vision`) | 166 → 28 s | 168 s → 13 ms | ×1,01 |

Comment lire ce tableau :

- Le débit est mesuré sur un **workload d'évaluation distinct** de celui du
  tuner, contre les défauts de la bibliothèque.
- **Texte ×1,77** : le ×1,23 mesuré auparavant portait sur le *mauvais modèle*
  (l'ancien tuner mesurait toujours le modèle par défaut).
- **Reranker ×3,26** : obtenu surtout par **troncature à 64 tokens**. C'est un gain
  de vitesse payé en contexte vu par le modèle ; utilisez `min_tokens` si la
  qualité de classement compte.
- **Sparse ×1,01 et image ×1,01** : les défauts sont déjà quasi optimaux sur cette
  machine ; le tuner le confirme, il ne fabrique pas de gain.
- **Le bruit d'évaluation observé est de 6 à 14 %** sur ce portable : ne pas
  présenter les petits écarts comme significatifs. Ces durées dépendent du CPU, du
  modèle et du workload : elles sont indicatives, pas des garanties.

Reproduire (la CMake Windows est multi-config ; les modèles doivent déjà être en
cache local, rien n'est téléchargé) :

```powershell
cmake -S . -B build -DLIBEMBEDDING_BUILD_BENCHMARKS=ON
cmake --build build --config Release --target bench_autotune
build/benchmarks/Release/bench_autotune.exe --task text   # text | rerank | sparse | image
# options : --model <code> (modèle de la tâche), --runs <n> (défaut 5, médiane rapportée)
```

Le rapport JSON sort sur stdout, la progression sur stderr.

### Benchmark llama.cpp / GGUF

Avec le backend llama.cpp, comparez ONNX et GGUF :

```python
from libembedding import Benchmark, CorpusType, Objective

bench = Benchmark()
comparison = bench.compare_all(
    onnx_path="/path/to/model.onnx",
    gguf_path="/path/to/model.Q4_K_M.gguf",
    corpus=CorpusType.MIXED,
    objective=Objective.BALANCED,
)
print(comparison.recommendation.backend)
```

---

## Sélection automatique de modèle

Pour choisir automatiquement le meilleur modèle selon votre hardware et votre cas d'usage :

```python
from libembedding import auto_select_model, TextEmbeddingPool

# Sélection automatique
result = auto_select_model("balanced")  # "speed", "quality", ou "balanced"

print(f"Modèle: {result.model_name}")
print(f"Dimension: {result.dim}")
print(f"Config: {result.workers} workers × {result.threads} threads")
print(f"Throughput: {result.throughput_docs_sec:.0f} docs/s")
print(result.reason)        # pourquoi ce modèle a gagné
print(result.from_cache)    # True : décision relue, rien n'a été mesuré
print(result.cache_path)    # fichier qui garde la décision

# Utilisation directe
pool = TextEmbeddingPool(
    result.model_code,
    workers=result.workers,
    threads_per_worker=result.threads,
    batch_size=result.batch_size,
)
```

### Décision enregistrée et justifiée

Le premier appel sur une machine mesure chaque modèle du catalogue (un autotune
rapide par modèle, soit une à deux minutes). La décision est ensuite écrite dans le
cache d'autotune (`%LOCALAPPDATA%\libembedding\autotune\selection\` sous Windows,
`~/.cache/libembedding/autotune/selection/` ailleurs). Les appels suivants, dans
n'importe quel processus, la relisent sans rien mesurer. Inutile donc de noter le
modèle choisi pour le fixer à la main.

La décision est refaite quand le matériel, la version mineure d'ONNX Runtime ou de la
bibliothèque, ou le catalogue changent, et après `clear_autotune_cache()`.
`auto_select_model(..., force=True)` reclasse les modèles sans relire la décision.

`result.reason` détaille chaque terme du score du gagnant, le second et l'écart.
`result.candidates` liste tous les modèles pesés (`ModelCandidate` : débit, latence,
qualité, score, ou `measured=False` si le modèle n'a pas pu être mesuré). La mémoire
est une estimation (workers × 100 Mo), pas une mesure. Le fichier de décision est
lisible : il contient la même raison.

En C : `lembed_auto_select_model_v2(use_case, force, &result)` remplit
`lembed_model_selection_v2_t` (`reason`, `candidates`, `from_cache`, `cache_path`).
`lembed_auto_select_model()` relit aussi la décision enregistrée.

### Cas d'usage

| Use case | Recommandation |
|----------|----------------|
| Temps réel, latence critique | `"speed"` |
| Recherche sémantique, qualité maximale | `"quality"` |
| Production généraliste | `"balanced"` (défaut) |

### Candidats et cache des modèles

La sélection passe un autotune QUICK sur chaque candidat. Elle ne mesure que
les candidats déjà présents dans le cache des modèles : elle ne télécharge
rien et ne laisse rien derrière elle (aucun dossier de modèle n'est créé pour
un candidat absent, qui est simplement ignoré). Pour qu'un modèle soit pris en
compte, le télécharger d'abord.

| Candidat | Dossier du cache | Téléchargement |
|---|---|---|
| `Qdrant/all-MiniLM-L6-v2-onnx` | `models--Qdrant-all-MiniLM-L6-v2-onnx` | 90 Mo |
| `Xenova/all-MiniLM-L6-v2` (INT8) | `models--Xenova-all-MiniLM-L6-v2` | 23 Mo |
| `Xenova/all-MiniLM-L12-v2` | `models--Xenova-all-MiniLM-L12-v2` | 133 Mo |
| `Xenova/bge-small-en-v1.5` | `models--Xenova-bge-small-en-v1.5` | 133 Mo |
| `Xenova/bge-base-en-v1.5` | `models--Xenova-bge-base-en-v1.5` | 436 Mo |
| `Xenova/paraphrase-multilingual-MiniLM-L12-v2` | `models--Xenova-paraphrase-multilingual-MiniLM-L12-v2` | 470 Mo |
| `intfloat/multilingual-e5-small` | `models--intfloat-multilingual-e5-small` | 470 Mo |

Le cache est le dossier par défaut : `LIBEMBEDDING_CACHE_DIR`, puis
`FASTEMBED_CACHE_DIR`, puis `~/.cache/libembedding`.

---

## Performance llama.cpp / GGUF

Pour le backend llama.cpp sur CPU, la configuration optimale diffère de ONNX :

### Recommandations

| Paramètre | Valeur recommandée | Raison |
|-----------|---------------------|--------|
| `threads` | **1** par session | Évite la contention sur les petits modèles BERT |
| `workers` / `sessions` | **physical_cores × 2** (max 8) | Scaling quasi-linéaire jusqu'à saturation |
| `batch_size` | 8-32 | Selon la longueur moyenne des textes |
| `batch_strategy` | `LENGTH_BUCKET` | Réduit le padding pour des corpus hétérogènes |

### Auto-tuning workers

```python
from libembedding import TextEmbedding

# Détection automatique du nombre optimal de sessions
model = TextEmbedding(
    "BAAI/bge-small-en-v1.5-GGUF",
    auto_workers=True,
    cache_size=4096,
)
```

### Modes prédéfinis

```python
# FAST : priorité vitesse (all-MiniLM-L6-v2, 384 dim, ~90 Mo)
model = TextEmbedding.from_mode("fast")

# BALANCED : compromis vitesse/qualité (défaut)
model = TextEmbedding.from_mode("balanced")

# QUALITY : priorité qualité
model = TextEmbedding.from_mode("quality")
```

### Cache LRU

```python
# Active un cache LRU de 4096 entrées
model = TextEmbedding(
    "BAAI/bge-small-en-v1.5-GGUF",
    cache_size=4096,
)
```

### Baseline i7-1065G7 (MiniLM-L6-v2 Q4_K_M)

| Sessions | Threads | Docs/s |
|----------|---------|--------|
| 1 | 1 | 41.8 |
| 1 | 4 | 72.1 |
| 4 | 1 | 105.9 |
| **6** | **1** | **125.9** |
| 8 | 1 | 129.4 |
| 6 | 2 | 87.6 |

**Conclusion** : au-delà de 2 sessions, `threads=1` est systématiquement plus rapide. Le multithreading intra-session dégrade les performances sur les embeddings BERT.

---

## Benchmarks

### Configuration testée

- CPU : Intel i7-1065G7 (4c/8t)
- OS : Windows 11
- Modèle : all-MiniLM-L6-v2 (384-dim)
- Backend : ONNX Runtime et llama.cpp (GGUF Q4_K_M)

### Impact de la longueur des textes (ONNX)

| Tokens/texte | Docs/s (8 workers) | ms/texte |
|--------------|---------------------|----------|
| 16 | 696 | 6.0 |
| 64 | 150 | 16.9 |
| 128 | 62 | 32.6 |
| 256 | 15 | 68.6 |

> **Note** : Le throughput est fortement dépendant de la longueur des textes. Les benchmarks avec textes courts ne prédisent pas les performances avec textes longs.

### Comparaison ONNX vs llama.cpp

| Backend | Config | Docs/s | RAM |
|---------|--------|--------|-----|
| ONNX | 8 workers × 1 thread | ~128 | ~500 MB |
| llama.cpp GGUF Q4_K_M | 6 sessions × 1 thread | ~126 | ~20 MB |

### Comparaison des configurations llama.cpp

| Sessions | Threads | Docs/s | Efficacité |
|----------|---------|--------|------------|
| 1 | 1 | 41.8 | Basse |
| 1 | 4 | 72.1 | Moyenne |
| 4 | 1 | 105.9 | Bonne |
| **6** | **1** | **125.9** | **Optimale** |
| 8 | 1 | 129.4 | Saturation |
| 6 | 2 | 87.6 | Dégradée |

**Conclusion** : Le parallélisme inter-sessions (6×1) est optimal sur cette machine. Au-delà de 2 sessions, le multithreading intra-session dégrade les performances.

### Comparaison des modèles

| Modèle | Docs/s (8w×1t) | RAM (8 workers) | Déterministe |
|--------|----------------|-----------------|--------------|
| MiniLM-L6-v2-Q (INT8) | 474-696 | 230 MB | ~1.6% variance |
| MiniLM-L6-v2 (FP32) | 305-361 | 740 MB | Oui |
| BGE-small-en (FP32) | 143-150 | 1.1 GB | Oui |

### Quantification : FP32 vs INT8

Mesuré par `benchmarks/quantization/bench_quantization.py` le 2026-10-01
(hôte `PC_Asus`, Windows 11 AMD64, provider CPU, Python 3.12.10,
libembedding 1.8.0, commit `c2dbe95`). Corpus de 1 000 textes (50 de warmup +
950 chronométrés), modèles pré-cachés. Chaque variante tourne dans son propre
sous-processus : le pic RSS est donc attribuable à la configuration qui l'a
produit. Tous les modes sont mesurés à toutes les tailles de batch, et chaque
variante quantifiée est comparée à la référence FP32 **à batch identique** —
comparer une variante batch 64 à une référence batch 8 mesurerait la taille de
batch, pas la quantification :

| Modèle | Variante | Poids | Débit | Pic RAM | vs FP32 (même batch) |
|--------|----------|-------|-------|---------|---------|
| `all-MiniLM-L6-v2` | FP32 (`none`) | 86,2 Mo | 90,5 docs/s @ batch 64 | 206 Mo | — |
| `all-MiniLM-L6-v2` | INT8 (`dynamic`) | **21,9 Mo** (3,9x plus petit) | **151,7 docs/s** @ batch 64 | **117 Mo** | **1,7x plus rapide**, 1,8x moins de RAM |
| `bge-small-en-v1.5` | FP32 (`none`) | 126,9 Mo | 47,4 docs/s @ batch 64 | 249 Mo | — |
| `bge-small-en-v1.5` | INT8 (`dynamic`) | **32,2 Mo** (3,9x plus petit) | **95,5 docs/s** @ batch 64 | **120 Mo** | **2,0x plus rapide**, 2,1x moins de RAM |
| `bge-small-en-v1.5` | **FP16** (`LEMBED_QUANTIZATION_FP16`) | 63,4 Mo (2,0x plus petit) | 5,0 docs/s @ batch 64 | 177 Mo | **9,5x plus lent**, 1,4x moins de RAM |

**L'INT8 dynamique est le gagnant sur les deux modèles**, et il gagne sur tous
les axes à la fois : 1,7x plus rapide sur MiniLM, 2,0x plus rapide sur BGE, 3,9x
plus petit sur disque, et 1,8 à 2,1x moins de RAM résidente. Il n'y a aucun
arbitrage ici, sauf la précision — que ce benchmark ne mesure pas.

> **Un autre piège, et c'est un problème de nommage.** Les quatre entrées
> `Qdrant/*-onnx-Q` du registre — dont `bge-small-en-v1.5` — livrent des poids
> **FP16**, pas INT8 : la totalité de leurs 149 initialiseurs est `FLOAT16` et
> elles portent un graphe optimisé par ORT (`Attention` +
> `SkipLayerNormalization` + `FastGelu` fusionnés). Elles déclaraient
> `LEMBED_QUANTIZATION_STATIC` avec une description « Quantized », donc
> `quantization="static"` renvoyait des poids float16 — **9,5x plus lent** que
> FP32, ce qu'un lecteur d'une version antérieure de ce tableau aurait conclu de
> « l'INT8 ». Le FP16 est le cas pathologique sur un CPU sans arithmétique FP16
> native : le fichier est divisé par deux, puis le calcul revient en FP32. Le
> registre déclare maintenant ces entrées `LEMBED_QUANTIZATION_FP16`, les
> descriptions disent FP16, et `quantization="static"` échoue proprement via
> `ModelNotFoundError` au lieu de renvoyer silencieusement du float16.
>
> L'export INT8 authentique de `bge-small-en-v1.5` est
> `onnx-community/bge-small-en-v1.5-ONNX` (`onnx/model_quantized.onnx`, 33 Mo,
> 144 initialiseurs `INT8` + 6 `UINT8`, 72 `MatMulInteger` alimentés par 48
> `DynamicQuantizeLinear`). Il est enregistré sous
> `LEMBED_TEXT_BGE_SMALL_EN_V15_INT8` et c'est lui que mesure la ligne INT8
> ci-dessus.
>
> Lancez `python benchmarks/verify_quantization_modes.py` pour vérifier, pour
> chaque entrée du registre, que le mode déclaré correspond aux dtypes
> réellement présents dans son fichier. Il remonte 0 incohérence ; avant le
> correctif `fp16` il en remontait 4.

- **La précision n'est pas mesurée ici.** Les embeddings INT8 dynamiques varient
  légèrement avec la composition du batch (cosinus ~0,984 face à la référence
  FP32). Validez sur votre propre corpus avant de basculer un index critique.
- **Le pic RAM est une vraie mesure.** Chaque configuration a tourné seule, donc
  la marque haute du jeu résident lui appartient. Il dépasse le fichier de poids
  parce qu'ONNX Runtime mappe le fichier en mémoire et alloue sa propre arène
  par-dessus — mais *l'écart* entre configurations est réel, et il varie dans le
  même sens que le fichier de poids pour les deux modèles.
- **Le gain fiable reste le disque, le cache et le téléchargement** — la vraie
  contrainte en image de conteneur, en installation hors-ligne et en démarrage
  à froid.

#### Résultats détaillés par batch

`BAAI/bge-small-en-v1.5` :

| Batch | Variante | docs/s | ms/doc | Poids | Pic RAM | vs FP32 |
|-------|----------|--------|--------|-------|---------|---------|
| 8 | FP32 (`none`) | 48,2 | 20,75 | 126,9 Mo | 249 Mo | — |
| 8 | INT8 (`dynamic`) | 98,0 | 10,21 | 32,2 Mo | 120 Mo | 2,0x plus rapide |
| 8 | FP16 | 5,0 | 198,99 | 63,4 Mo | 178 Mo | 9,6x plus lent |
| 32 | FP32 (`none`) | 50,5 | 19,82 | 126,9 Mo | 249 Mo | — |
| 32 | INT8 (`dynamic`) | 103,5 | 9,66 | 32,2 Mo | 120 Mo | 2,0x plus rapide |
| 32 | FP16 | 5,0 | 201,47 | 63,4 Mo | 177 Mo | 10,1x plus lent |
| 64 | FP32 (`none`) | 47,4 | 21,10 | 126,9 Mo | 249 Mo | — |
| 64 | INT8 (`dynamic`) | 95,5 | 10,47 | 32,2 Mo | 120 Mo | 2,0x plus rapide |
| 64 | FP16 | 5,0 | 199,18 | 63,4 Mo | 177 Mo | 9,5x plus lent |
| 128 | FP32 (`none`) | 47,8 | 20,91 | 126,9 Mo | 249 Mo | — |
| 128 | INT8 (`dynamic`) | 90,5 | 11,06 | 32,2 Mo | 120 Mo | 1,9x plus rapide |
| 128 | FP16 | 5,0 | 200,67 | 63,4 Mo | 178 Mo | 9,6x plus lent |

`sentence-transformers/all-MiniLM-L6-v2` :

| Batch | Variante | docs/s | ms/doc | Poids | Pic RAM | vs FP32 |
|-------|----------|--------|--------|-------|---------|---------|
| 8 | FP32 (`none`) | 97,1 | 10,30 | 86,2 Mo | 206 Mo | — |
| 8 | INT8 (`dynamic`) | 172,4 | 5,80 | 21,9 Mo | 118 Mo | 1,8x plus rapide |
| 32 | FP32 (`none`) | 96,3 | 10,38 | 86,2 Mo | 206 Mo | — |
| 32 | INT8 (`dynamic`) | 165,0 | 6,06 | 21,9 Mo | 118 Mo | 1,7x plus rapide |
| 64 | FP32 (`none`) | 90,5 | 11,05 | 86,2 Mo | 206 Mo | — |
| 64 | INT8 (`dynamic`) | 151,7 | 6,59 | 21,9 Mo | 117 Mo | 1,7x plus rapide |
| 128 | FP32 (`none`) | 99,6 | 10,04 | 86,2 Mo | 206 Mo | — |
| 128 | INT8 (`dynamic`) | 164,0 | 6,10 | 21,9 Mo | 118 Mo | 1,6x plus rapide |

#### Comment lire ces chiffres

- **Le pic RAM est mesuré, pas écarté.** Chaque configuration a tourné dans son
  propre processus, donc la marque haute du jeu résident lui appartient. Il
  dépasse le fichier de poids parce qu'ONNX Runtime mappe le fichier en mémoire
  et alloue sa propre arène par-dessus — 118 Mo pour un fichier de 21,9 Mo,
  249 Mo pour un fichier de 126,9 Mo — mais *l'écart* entre configurations est
  réel.
- **La variabilité entre deux exécutions est de l'ordre de 10 %.** La référence
  MiniLM FP32 batch 64 a été mesurée à 82,7, 89,0, 90,5 puis 99,6 docs/s sur la
  même machine au cours de quatre exécutions. Traitez les faibles écarts comme du
  bruit et les écarts d'ordre de grandeur (1,7x, 2,0x, 9,5x) comme réels ; les
  tableaux affichent deux décimales parce que l'exécution brute le fait, pas
  parce que le troisième chiffre est significatif.
- **Le chemin quantifié est stable sur les batchs** (151,7 à 172,4 docs/s sur
  MiniLM, 90,5 à 103,5 sur BGE) : la taille de batch n'est donc pas ce qui
  pilote la comparaison. Une exécution antérieure montrait un effondrement du
  mode `dynamic` de MiniLM à 112,1 docs/s au batch 128 ; cela ne s'est pas
  reproduit, et c'est le type de valeur aberrante que la variabilité de ~10 %
  explique.
- **Tous les modes n'existent pas pour tous les modèles.** Le registre propose
  exactement `dynamic` (vrai INT8) pour MiniLM, et `none` + `dynamic` + `fp16`
  pour `bge-small-en-v1.5`. Aucun modèle n'a d'entrée `static` (INT8 avec
  calibration). Les combinaisons absentes sont déclarées *non mesurées* avec les
  modes disponibles, jamais comme un échec.
- **`quantization=` sélectionne les poids, pas seulement les options de session.**
  Chaque variante quantifiée est sa propre entrée de registre avec son propre
  `model_file`, et le mode demandé est résolu *avant* la création de la session.
  Si le modèle n'a pas d'entrée dans ce mode, la création échoue avec
  `LEMBED_ERROR_MODEL_NOT_FOUND` (Python : `ModelNotFoundError`) en indiquant les
  modes réellement disponibles :

  ```python
  from libembedding import TextEmbedding

  # Résolu vers l'entrée de registre qui fournit le mode demandé
  TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", quantization="dynamic")
  TextEmbedding("BAAI/bge-small-en-v1.5", quantization="dynamic")   # vrai INT8
  TextEmbedding("BAAI/bge-small-en-v1.5", quantization="fp16")      # float16

  # Nommer directement le dépôt est équivalent et sans ambiguïté —
  # c'est ce que fait le benchmark
  TextEmbedding("Xenova/all-MiniLM-L6-v2", quantization="dynamic")
  TextEmbedding("onnx-community/bge-small-en-v1.5-ONNX", quantization="dynamic")
  ```

  Demander un mode qu'un modèle n'a pas est une erreur, pas un repli silencieux :

  ```python
  TextEmbedding("BAAI/bge-small-en-v1.5", quantization="static")
  # ModelNotFoundError: Model 'BAAI/bge-small-en-v1.5' has no 'static'
  # variant (available: dynamic, fp16, none)
  ```

  En C, l'enum de modèle sélectionne l'entrée, ou le champ `quantization` des
  options v2 :

  ```c
  opts.model = LEMBED_TEXT_BGE_SMALL_EN_V15_INT8;  /* ou ..._Q pour le FP16 */
  ```

  Cette résolution n'a pas toujours existé : le mode était simplement marqué sur
  le contexte sans changer le fichier chargé. C'est pourquoi le benchmark archivé
  du 2026-09-27 est sans valeur — il mesurait les mêmes poids FP32 sous trois
  étiquettes, et l'exécution du 2026-09-29 publiée avant le correctif est
  également sans valeur. L'exécution du 2026-10-01 ci-dessus est la première qui
  résout les entrées de registre *et* mesure un vrai fichier INT8.

  Deux réserves : `quantization="auto"` ne sélectionne **aucun** poids (il charge
  l'entrée FP32 par défaut alors que `.quantization` rapporte `"auto"`) —
  utilisez `preferred_quantization="auto"` pour une auto-sélection mesurée. Et
  `Reranker(quantization=...)` ne résout pas non plus une variante : passez le nom
  de l'entrée quantifiée, `jinaai/jina-reranker-v1-turbo-en-quantized`.

- **L'INT8 dynamique traite un texte par appel ONNX.** `DynamicQuantizeLinear`
  calcule son échelle int8 sur tout le tenseur du lot : dans un lot avec padding,
  le vecteur d'un texte dépend de ses voisins (cosinus jusqu'à 0,970 face au même
  texte seul, gte-base). Depuis la 1.17, la bibliothèque détecte l'opérateur dans
  le graphe (entrées du registre, dossiers locaux et modèles en mémoire) et garde
  un texte par run quel que soit `batch_strategy` ; la bascule est journalisée
  avec `LIBEMBEDDING_VERBOSE=1`. Les embeddings sont alors reproductibles : un
  texte a le même vecteur seul, dans n'importe quel lot ou depuis le cache LRU.
  Mesuré sur SciFact (2026-11-27, 4 threads, batch 32) : traiter ces modèles par
  lots change le nDCG@10 de 0,003 au plus, n'apporte rien sur les documents et
  +27 à +90 % sur les requêtes courtes. Pour ce débit sur des textes courts, le
  FP32 par lots est l'option reproductible. La perte de qualité vient de la
  quantification elle-même : nDCG@10 FP32 contre INT8 = 0,7127 contre 0,7077
  sur bge-small-en-v1.5 et 0,7679 contre 0,7429 sur gte-base-en-v1.5. À valider
  sur votre propre corpus avant de basculer un index critique.

- **Le reranker INT8 dynamique note une paire par appel ONNX.**
  `jinaai/jina-reranker-v1-turbo-en-quantized` contient aussi
  `DynamicQuantizeLinear` : le score d'une paire dépendait des autres paires de
  son lot. Depuis la 1.17.1, le reranker applique la même détection (entrées
  quantifiées du registre et dossiers locaux) et note chaque paire seule. Le
  score d'une paire ne dépend donc plus des autres documents de la requête, et
  le cache LRU (clé requête + document) reste exact. Mesuré sur SciFact
  (2026-11-28, 300 requêtes × 20 candidats, 4 threads) : coût nul (10,8 contre
  11,1 paires/s, dans le bruit, car ce modèle ne regroupait déjà que les paires
  de même longueur), nDCG@10 inchangé (0,7320). Le FP32 donne 0,7329 à
  7,1 paires/s.

  Sur CPU, avec plus d'un thread, ces paires passent maintenant plusieurs à la
  fois : la session ONNX tourne sur un thread et autant de paires que de
  threads sont notées en même temps, chacune seule dans son appel. Les scores
  restent identiques au bit près. Une paire de 30 jetons n'occupe pas deux
  threads tout le temps, d'où le gain. Mesuré le 2026-12-26 sur 2 vCPU avec
  gte-multilingual-reranker-base INT8, 20 passages français courts : 298 →
  226 ms (médiane de 5 tours alternés). Côté hermes-whoosh-memory, une
  recherche avec reclassement passe de 345-439 ms à 264-276 ms au p50. Le
  revers : une requête d'un seul document n'a rien à faire en parallèle et
  tourne sur un thread, donc environ deux fois plus lente (16 → 26 ms pour une
  paire courte, 87 → 170 ms pour 300 jetons). Avec un nombre impair de
  documents, la dernière paire tourne seule : à 3 ou 5 documents, le temps est
  celui d'avant. Avec `num_threads = 1`, les paires passent l'une après
  l'autre sur un seul thread.

Rapport complet, bloc d'environnement inclus, archivé verbatim dans
`docs/archive/benchmarks/quantization-2026-10-01/` : chaque chiffre publié
ci-dessus s'y retrouve ligne à ligne.
`benchmarks/quantization/results.html` n'est que le chemin de sortie du
benchmark, écrasé à chaque exécution. Les exécutions antérieures sont archivées
dans `quantization-2026-09-27/`, `quantization-2026-09-29/` et
`quantization-2026-09-30/` ; toutes trois sont sans valeur — la première
mesurait des poids FP32 sous trois étiquettes, la deuxième précède le correctif
de sélection de variante, la troisième mesurait des fichiers FP16 en les nommant
INT8. Une exécution incomplète est archivée dans
`quantization-2026-09-30-partial/`.

```bash
# Chaque variante tourne dans son propre sous-processus : le pic mémoire est
# attribuable et une configuration qui crash n'entraîne pas le benchmark.
python benchmarks/quantization/bench_quantization.py --num-texts 1000
```

---

## Bonnes pratiques

### 1. Pour les gros corpus (> 100K textes)

```python
# Échantillonnage stratifié automatique
pool = TextEmbeddingPool(
    "Qdrant/all-MiniLM-L6-v2-onnx",
    autotune=True,
    autotune_texts=large_corpus,      # vos 2M de textes
    autotune_max_samples=100,         # échantillonne 100 textes représentatifs
    offline=True,
)
# → ~56s pour autotuner (une fois)
# → 66 docs/s en production
# → ~8h pour 2M de textes
```

### 2. Pour la recherche sémantique

```python
# Privilégiez la qualité
pool = TextEmbeddingPool(
    "Xenova/bge-small-en-v1.5",      # meilleure qualité que MiniLM
    autotune=True,
    autotune_texts=documents,         # vos documents
    offline=True,
)
```

### 3. Pour le temps réel

```python
# Privilégiez la vitesse
pool = TextEmbeddingPool(
    "Xenova/all-MiniLM-L6-v2",        # version quantifiée INT8
    autotune=True,
    autotune_texts=queries,           # vos requêtes courtes
    offline=True,
)
```

### 4. Stratégie de batch

| Taille de batch | Usage |
|-----------------|-------|
| 8-16 | Textes longs (> 100 tokens) |
| 32-64 | Usage général |
| 128-256 | Textes courts (< 20 tokens) |

### 5. Bonnes pratiques générales

- **Réutilisez le pool** : créez-le une fois, réutilisez-le pour tous les embeddings
- **Autotune une seule fois** : le cache évite de re-benchmarker
- **Utilisez vos propres textes** pour l'autotune (plus précis que le corpus synthétique)
- **Fermez le pool** : `pool.close()` ou context manager `with`
- **Mode offline** en production : `offline=True` évite les téléchargements

### Exemple complet : Pipeline RAG

```python
from libembedding import TextEmbeddingPool, auto_select_model
import numpy as np

# 1. Sélection automatique du modèle (une fois)
result = auto_select_model("balanced")
print(f"Modèle sélectionné: {result.model_name}")

# 2. Création du pool avec config optimale
with TextEmbeddingPool(
    result.model_code,
    workers=result.workers,
    threads_per_worker=result.threads,
    batch_size=result.batch_size,
    offline=True,
) as pool:

    # 3. Embedding des documents
    doc_embeddings = pool.embed(documents)

    # 4. Embedding des requêtes
    query_embeddings = pool.embed(queries)

    # 5. Recherche du plus proche voisin
    scores = doc_embeddings @ query_embeddings.T
    top_k = np.argsort(scores, axis=0)[-5:]
```
