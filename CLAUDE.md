# CLAUDE.md — libembedding-ng

Bibliothèque d'embeddings (dense, sparse, image, reranking) en C/C++ header-only avec
bindings Python (cffi), deux backends : ONNX Runtime et llama.cpp (GGUF).
Package PyPI : `libembedding-ng`, importé sous `libembedding`. Licence MIT.

Les règles générales du dépôt (structure, conventions, options CMake, archivage) sont
dans AGENTS.md, importé ici :

@AGENTS.md

Ce fichier ajoute ce qui sert à Claude Code au quotidien : manière de travailler,
commandes de validation, pièges déjà payés, et état de la roadmap.

---

## 1. Manière de travailler (non négociable)

- **Environnement : Windows + PowerShell.** Toutes les commandes proposées sont en PowerShell.
- **Modifications de code uniquement par édition directe des fichiers** (outil d'édition).
  Jamais de modification via script batch, Python, `sed`, ou autre outil de réécriture en masse.
- **Builds uniquement dans `build/`** (ou `build-<variante>/` pour un audit isolé en worktree).
  Nettoyer les artefacts dès qu'ils ne servent plus.
- **Vérifier, ne pas supposer.** Avant d'affirmer un fait sur le code, le lire (fichier:ligne).
  Les plans du projet distinguent toujours « vérifié dans le dépôt » de « supposé » : faire pareil.
- **Plan d'abord pour tout changement non trivial.** Format des plans du projet :
  Contexte → Décisions actées → Tâches ordonnées → Validation → Risques → Hors périmètre.
  Les plans vivent dans `.kilo/plans/`.
- **Si la validation de base est rouge, s'arrêter** : corriger d'abord, ne pas empiler les phases.
- **Rayon d'action** : après chaque tâche, `git diff --name-only` ne doit lister que les fichiers
  prévus. `git diff` ne doit montrer que des changements sémantiques (LF imposé par
  `.gitattributes`, pas de BOM UTF-8).
- **Gros changements de `third_party/`** (bump llama.cpp, ONNX Runtime…) : dans un
  **worktree Git séparé**, baseline conservée pour comparaison, puis `git worktree remove`.
- Rendre compte avant de continuer si un échec sort du périmètre du plan en cours.

## 2. Version et commits

- **Aucun bump manuel de version.** semantic-release calcule la version à partir des commits
  conventionnels sur `main`. Ne pas éditer `config.h` / `python/pyproject.toml` pour la version.
- `python scripts/sync_version.py --check` doit rester vert.
- **Ne jamais éditer `CHANGELOG.md` à la main.**
- Commits conventionnels (`feat:`, `fix(scope):`, `test:`, `docs:`, `perf:`, `refactor:`),
  une feature testée = un commit.

## 3. Commandes de validation (protocole V0→V5)

Depuis la racine du dépôt, en PowerShell :

| Étape | Commande | Critère |
|---|---|---|
| V0 | relire les fichiers concernés avant d'éditer | — |
| V2 | `cmake -S . -B build` puis `cmake --build build --config Debug` | 0 erreur, 0 nouveau warning projet (ignorer `third_party/`) |
| V3 | `ctest --test-dir build -C Debug --timeout 120` | tous verts, **sans manipuler `PATH`** |
| V4 | `cd python` puis `pytest tests/ -q` (interpréteur `.venv`) | 0 échec ; relever le baseline réel, ne pas réutiliser un ancien chiffre |
| V4b | `pytest tests/ -q -m "not network"` | passe sans réseau |
| V5 | `ruff check python/src python/tests` ; `pyright python/src` ; `python scripts/sync_version.py --check` | tout vert |
| Docs | `python scripts/generate_llm_docs.py` | si `README.md`, `docs/`, `examples/` ou le script ont changé |

Raccourci : `.\run_tests.ps1` (build Debug + ctest).
La CI exige une couverture Python ≥ 75 % (`--cov-fail-under=75`, dans `tests.yml`,
`build-wheel.yml` et `release.yml`). Mesuré le 2026-12-08 : 87-88 % avec les tests
réseau, 78 % sans réseau ; le seuil garde de la marge si un téléchargement échoue.

## 4. Pièges déjà rencontrés

- **`ctest` « Timeout » = souvent une DLL manquante.** Le process meurt avec `0xC0000135`
  (`STATUS_DLL_NOT_FOUND`). Lancer l'exe directement et lire `$LASTEXITCODE`.
- **DLL libcurl Windows** : jamais commitée. `pwsh -File scripts/fetch_windows_libcurl.ps1`
  la place dans `third_party/curl/bin/`. Sans elle, la configure échoue (voulu).
- **llama.cpp vendorisé = snapshot élagué v1.0.0 (ggml 1.0.0)**. Après tout remplacement :
  `pwsh -File scripts/prune_llama_cpp.ps1`. Les options forcées à `OFF` dans le
  `CMakeLists.txt` racine ne doivent jamais passer à `ON` (dossiers supprimés).
- **MSVC Debug** : `/O2` et `/RTC1` sont incompatibles ; les flags d'optimisation
  (`/O2 /Oi /Ot /arch:AVX2`) vont en Release/RelWithDebInfo seulement. `/GL` reste interdit.
- **Toute modification de l'API C publique** doit être reportée dans
  `python/src/libembedding/_cdefs.h` **et** `libembedding.def`, sinon `AttributeError` côté Python.
- **Cache LRU** : `lembed_cache_get()` rend un pointeur emprunté (déprécié) ;
  utiliser `lembed_cache_get_copy()` (copie sous verrou).
- **llama.cpp et BERT** : aucune logit MLM n'est exposée pour l'architecture BERT
  (`res->t_logits` jamais assigné). Le sparse GGUF passe donc par un runtime ggml maison,
  pas par `llama_get_logits_ith()`.
- **Tenseurs quantifiés (Q8_0)** : ne jamais lire `n * sizeof(float)` brut, ça dépasse
  `ggml_nbytes` et fait avorter le process. Lectures déquant-sûres uniquement.
- **Dense llama.cpp** : `llama_encode()` + `llama_get_embeddings_seq(ctx, 0)`,
  `batch.logits[i] = 0`. Utiliser `llama_model_load_from_file` / `llama_model_free`.
- **macOS** : les dylibs vendorisées doivent passer par `install_name_tool`
  (`@loader_path`) puis `delocate-wheel`, aucun chemin `build/` ou `/Users/runner/` dans `otool -L`.
- **Benchmarks** : un sous-process par backend (le pic RSS est un high-water mark par process),
  warmup séparé du run chronométré, médiane retenue.
- **cJSON** : un tableau est une liste chaînée, donc `cJSON_GetArrayItem(arr, i)` dans une
  boucle est quadratique (5 s pour charger les 39k merges BPE de jina avant #165). Toujours
  parcourir avec `cJSON_ArrayForEach`.
- **llama.cpp et paires BERT** : le graphe BERT donne le type de token 0 à tout le monde
  (`src/models/bert.cpp`) ; les cross-encoders GGUF qui déclarent deux types sont refusés
  (#168). Pour jina v1, la vraie cause est ailleurs : son tokenizer HF (`RobertaProcessing`)
  met déjà tout en type 0, mais llama.cpp le découpe façon GPT-2 (niveau octet) au lieu de
  son BPE `Whitespace`. Passer le type 1 via `llama_batch.embd` a été essayé : Pearson 0,85
  seulement (2026-12-07).

## 5. Garde-fous de périmètre

- **Pas de recherche vectorielle** : ni HNSW, IVF, PQ, sharding, top-K nearest neighbors.
- **Le backend se choisit par extension / point d'entrée** (`.gguf` → llama.cpp, `.onnx` /
  identifiant HF / inconnu → ONNX Runtime). Exception actée (2026-11-21, option A) : le champ
  `backend` (`ONNX` / `LLAMACPP` / `AUTO`) est une option officielle **du reranker et du texte
  dense** (forcer un backend, repli ONNX → GGUF en `AUTO` si les fichiers ONNX sont
  introuvables). Sparse et image n'ont pas ce champ (changer la struct = rupture d'ABI : sparse
  demanderait `lembed_sparse_options_v2`). Ne pas étendre `backend=` à d'autres modalités sans
  décision.
- Ne pas transformer la lib en framework ML généraliste.
- **Modèles du registry** : licences compatibles MIT uniquement (pas de CC-BY-NC) ;
  ajouter peu de modèles, chacun validé (fidélité vs ONNX/PyTorch, Recall@K).
- GPU (CUDA, DirectML, CoreML, TensorRT, Vulkan, Metal) : hors périmètre jusqu'après 1.x.
- Ne jamais présumer qu'une quantification est plus rapide : mesurer.

## 6. État de la roadmap (au 2026-12-28)

Le détail vit dans `.kilo/plans/roadmap.md` et `.kilo/plans/le11-corrections.md` ;
cette section n'en est qu'un résumé.

Fait : API C/C++/Python stable, autotune (texte, reranker, sparse, quantization auto),
cache LRU, backend llama.cpp dense + reranker, sparse ONNX (`top_k`/`min_weight`) et
sparse GGUF (LE-9.4), ONNX Runtime 1.31.0, tokenizers HF-exacts (WordPiece, Unigram,
BPE byte-level, `Whitespace`), tests Linux en CI, smoke-test de perf en CI (non
bloquant), llama.cpp v1.0.0 (T44, #141 : A/B sans régression > 5 %, T45 revérifié).
- **P2.6 — CPU dispatch runtime** : phases 0 à 2 closes (Windows, puis Linux x64 et
  aarch64, PR #102), phase 5 macOS close (#149 : variantes apple_m1, apple_m2_m3,
  apple_m4 et BLAS Accelerate chargés à l'exécution, validé par la CI faute de matériel
  Apple Silicon). Les wheels embarquent toutes les variantes ggml. iOS reste sans dispatch.
- **Wheels** : 7 wheels publiées à chaque release (manylinux x86_64, aarch64 et armv7l,
  macOS arm64, Windows amd64, Android arm64-v8a et x86_64).
- **LE-11** : benchmarks concurrentiels faits ; leurs écarts sont traités dans
  `.kilo/plans/le11-corrections.md`. E7 clos : le binding Python passait un texte par
  run ORT (corrigé en 1.16.7). Remesure du 2026-11-28 dans
  `benchmarks/competitive/results.md` : en FP32 ONNX à batch 32, libembedding est
  +55 % devant SentenceTransformers et FastEmbed.
- **Train 1.16.x** (correctifs depuis `main`) : 1.16.4 (validation des enums de l'API C),
  1.16.5 (texte coréen en GGUF WordPiece, T45), 1.16.6 (lots de séquences en GGUF dense,
  +50 % de débit dès 8 textes), 1.16.7 (lots ONNX dense depuis Python).
- **1.17.0 publiée le 2026-11-28** : ColBERT (`lembed_multivector_*`, `lembed_maxsim`,
  binding Python, entrée registry answerai-colbert-small-v1), routeur de sessions Python
  (`TextEmbeddingRouter`, asyncio). T46 : un modèle int8 dynamique (`DynamicQuantizeLinear`)
  passe un texte par run ONNX, pour des vecteurs reproductibles.
- **Train 1.17.x** : 1.17.1 (reranker jina INT8 dynamique, une paire par run),
  1.17.2 (les fichiers FP16 refont des lots depuis Python), 1.17.3 (étiquette
  `DYNAMIC` du reranker jina INT8). 1.17.4 : llama.cpp v1.0.0 (T44) et chemin AVX2 de
  `lembed_maxsim` (T14b, ×2,8 à ×3,1 sur documents longs).
- **1.18.0 publiée le 2026-12-01** : dispatch CPU runtime sur macOS (#149), harnais T32
  (`benchmarks/concurrency/`), ColBERT sans expansion de requête (#151), docs #153 et #155
  (ARCHITECTURE.md, ROADMAP.md, audit README/docs), codeql-action v4 (#143), clé
  `token_source` du harnais renommée.
- **T14b, noyau AVX-512F de `lembed_maxsim`** (#157, fusionnée dans `dev` le
  2026-12-01) : +6 à +15 % face à AVX2 en processus sur i7-1065G7, bit-exact, plafonné par
  `LIBEMBEDDING_MAXSIM_ISA` (`scalar`, `avx2`, `avx512`). NEON : le noyau portable
  s'auto-vectorise à `-O3` sur aarch64 (flag Release des wheels), pas de noyau explicite.
- **LE-11 E10** clos (#142) : cellules perturbées, ligne FP16 et lignes GGUF
  remesurées le 2026-11-29 ; le bruit restant (8 threads, petits lots) est structurel.
  ColBERT sans expansion de requête (défaut du modèle) mesuré le 2026-11-29 (#151,
  `benchmarks/multivector/results.md`) : +28 % (batch 1) et +46 % (batch 32) pour
  libembedding, ratio contre pylate 2,34× et 1,54×, fidélité Spearman 1,0000.
- **T32** : harnais `benchmarks/concurrency/` et A/B file vs routeur vs asyncio
  (2026-11-29, `results.md`). Le routeur est équitable (p99 ≤ 1,3 × p95, contre 8 à 24 s
  pour une `queue.Queue`) ; C5 passe. Doc : `indexing` n'aide pas les lots de documents
  (#153). Passage de main mesuré le 2026-11-30 : 0,10 ms (réveil du thread) ; couper le
  spinning ORT coûte 12 à 20 % de débit (rejeté). Décision : aucun correctif, C1 reformulé
  à router ≥ 0,90 × file, C4 devient informatif (coût du saut boucle → worker).
  Campagne sur machine calme du 2026-11-30 au soir (5 tours, B=1, C=4/8/16, données
  dans `benchmarks/concurrency/results/2026-11-30/`) : C1 passe pour les deux modèles,
  minimum 0,912 (MiniLM 1x4 C=4) ; les deux cellules du 2026-11-29 (0,847 et 0,865)
  ne se reproduisent pas. Les marges sont minces : des tours isolés passent sous 0,90
  (plus bas 0,731). Point clos.
- **T10** clos (#160) : sous Intel SDE (nhm, snb, hsw, skx, icl), la CI vérifie la
  variante ggml chargée et le niveau AVX-512F de MaxSim, sous Linux et Windows.
- **GGUF dense** : `llama_encode` prend 99,5 % du temps, l'écart est dans les noyaux
  ggml. Seul réglage retenu : 16 séquences par encode au lieu de 8 (campagne calme du
  2026-12-01, +5,0 % MiniLM et +6,8 % bge sur textes courts, textes longs inchangés).
- **2.0.0 publiée le 2026-12-05** (#173, rupture #166 : les vecteurs d'image changent).
  Une PR `dev` → `main` qui porte un `BREAKING CHANGE:` se merge en merge commit, jamais
  en squash. Vérifier la version avant le merge : `semantic-release --noop version
  --print` dans un clone temporaire, sur une branche `main` locale à ce clone.
- **Train 2.0.x** (issues #174 à #177, intégration whoosh-NG) : 2.0.1 (#178,
  `LembedClosedError` après `close()`, propriété `closed`, finaliseurs `weakref.finalize`),
  2.0.2 (#179 et #180 : barre de téléchargement seulement sur un terminal par défaut,
  `LIBEMBEDDING_NO_PROGRESS` / `HF_HUB_DISABLE_PROGRESS_BARS` ; doc de `embed_batched`).
  Un nouveau fichier doit porter le tampon `Version:` de la version courante de `main`,
  sinon le contrôle des tampons bloque la release (cas de #180).
- **T25 clos** (`.kilo/plans/t25-registry-fidelity.md`) : baselines rafraîchies (#162) ;
  prétraitement image selon la recette HF de chaque modèle, rééchantillonneur identique à
  Pillow (#164, cosinus de 0,81-0,94 à ≥ 0,9997, 1,0 sur PNG) ; nomic-vision fonctionne,
  clip int8 étiqueté `DYNAMIC` et une image par run, `create_from_path` accepte
  `onnx/model.onnx` (#167). Gros modèles mesurés le 2026-12-07 (18 baselines, tous à
  cosinus ou Pearson 1,0). Ils ont révélé que ModernBERT tokenisait octet par octet :
  les merges BPE écrits en paires `["a", "b"]` (tokenizers >= 0.20) étaient ignorés,
  corrigé en 2.0.4 (#186). embeddinggemma et jina-reranker-v2 restent bloqués par le
  garde-fou de licence (voulu).
- **Reranker GGUF à deux types de tokens refusé** (#168) : jina-reranker-v1-turbo GGUF
  donnait Pearson 0,78. Cause revue le 2026-12-07 : la tokenisation de llama.cpp (GPT-2
  byte-level au lieu du BPE `Whitespace`), pas les types de tokens. Le refus reste ; seul
  vrai correctif possible : tokeniser avec notre BPE HF-exact construit depuis le vocabulaire
  GGUF (non décidé).
- **Benchmarks concurrentiels complétés** (`benchmarks/competitive/results.md`) : reranker
  +93 % (jina) et +75 % (bge) face à FastEmbed au lot 32 (#163) ; image à égalité avec
  FastEmbed, RSS 3 à 27 % plus bas (#170) ; chargement à froid sans piège quadratique
  après #165 (merges BPE en temps linéaire : jina 5,0 → 0,40 s, CLIP texte 8,5 → 0,93 s)
  et #169.

- **T28** (#172) : nDCG/MRR des rerankers sur BEIR SciFact et NFCorpus
  (`benchmarks/reranking/results_beir.md`). bge-reranker-base ONNX identique à PyTorch
  (Spearman 1,0000) ; GGUF Q4_K_M −1,5 point de nDCG sur SciFact ; jina INT8 sans perte.
  Qwen3-Reranker GGUF refusé (décodeur). Un long process qui charge torch et ORT ensemble
  a calé (9 h pour 25 requêtes), non reproduit en process neuf : un process par modèle.
- **2.1.0 publiée le 2026-12-09** (#197) : sélection automatique de modèle stockée et
  expliquée (`lembed_auto_select_model_v2`, #196), quantification dans `TextEmbeddingPool`
  (#195).
- **2.2.0 publiée le 2026-12-26** (#209) :
  - `threads=0` = cœurs physiques utilisables sur tous les backends (#204, `cpu_count.hpp`).
    Le masque d'affinité est respecté, pas les quotas CPU (`docker run --cpus`). Sous Linux,
    compter par `thread_siblings_list` : `core_id` se répète entre clusters ARM big.LITTLE.
  - Modèles à licence restreinte absents des listes par défaut (#204, `include_restricted`).
    Une position dans `list_*_models()` n'est donc un indice d'enum qu'avec
    `include_restricted=True`.
  - Reranker gte-multilingual-reranker-base INT8 (#205) : sur i7-1065G7, 1,1 s pour
    20 passages français contre 5,6 s pour bge-reranker-v2-m3 Q4_K_M ; nDCG@10 SciFact
    0,7380 ; Pearson 1,0. L'export `onnx-community` ne déclare pas de licence (source
    Apache-2.0). mMiniLMv2 écarté (sous le premier étage sur SciFact, données MS MARCO).
  - Tokens ajoutés découpés comme HF pour toutes les familles (#207) : les vecteurs
    ModernBERT changent sur les textes à espaces multiples ou indentés.
  - Fusion BPE par tas au-delà de 64 symboles (#208) : 10 000 lettres sans coupure,
    1,3 s → 20 ms (jina).

Ouvert :
- Suite T28 close (#183) : le registry garde Q4_K_M pour bge-reranker-v2-m3 (Q8_0
  plus lent, INT8 ONNX 2,6 fois plus de RSS). Scan `DynamicQuantize` remplacé par un
  parcours du graphe protobuf (#184). Coût fixe d'environ 180 ms par `create` : c'est la
  session ORT elle-même (optimisation du graphe), clos sans correctif.
- **2.3.0 publiée le 2026-12-26** (#213) : les trois points #198/#200, #206 et `max_length`
  ci-dessous.
- **#198 et #200** : le descripteur sparse donne la taille du
  vocabulaire, `pooling='max'` (`LEMBED_POOLING_MAX`, refusé comme option) et le nombre de
  threads résolu, ce dernier pour tous les modèles ONNX ; docstrings du `Reranker`.
- **#199** : mesuré après 2.3.0. INT8 dynamique par canal de SPLADE++ : ×2,5 (1,5 → 3,8 docs/s,
  i7-1065G7), nDCG@10 SciFact 0,8136 contre 0,8110 ; `MatMulNBits` 8 bits fidèle
  (cosinus 0,99993) mais à peine plus rapide, écarté. Note et recette dans
  `docs/quantization.md` ; un dossier sparse INT8 dynamique passe un texte par run. Clos en
  2.4.0 : le fichier est dans le registry (`dorel14/Splade_PP_en_v1-int8`), l'INT8 se
  choisit par le nom du modèle, sans option `quantization`.
- **2.3.1 à 2.5.0 publiées les 2026-12-26 et 27** :
  - 2.3.1 (#216) : un reranker INT8 dynamique note plusieurs paires à la fois sur CPU, une par
    thread (gte, 20 passages, 2 vCPU : 298 → 226 ms, scores identiques) ; un document seul est
    plus lent (16 → 26 ms).
  - 2.5.0 (#222) : sparse multilingue OpenSearch INT8. Modèle asymétrique : `query_embed()`
    pondère les tokens de la requête par `idf.json`, sans modèle ; encoder les requêtes avec
    `embed()` coûte 5 points de nDCG@10 (Alloprof).
  - 2.5.0 (#223) : bge-m3 sparse passe par sa tête `sparse_linear`
    (`detail/bge_m3_sparse_head.hpp`). Avant, la recette SPLADE lisait les 1024 dimensions
    cachées comme des tokens : tout index bge-m3 sparse antérieur est à refaire.
- **#206** : type `BPE_SENTENCEPIECE` (mmBERT, Gemma), choisi seulement si
  le JSON est entièrement compris ; 0 écart avec HF sur 9 378 textes (Horizon-Labs et
  embeddinggemma), Pearson 1,0 sur les scores de Horizon-Labs. D5 livré : `malloc_trim`
  à la fin de `load_from_blob` (glibc seulement) ; RSS après 5 inférences, wheel 2.2.0 en
  conteneur : Horizon 614 → 443 Mo, multilingual-e5-small 644 → 574, MiniLM 219 → 183,
  pour 4 à 40 ms par chargement. Horizon-Labs est dans le registry (INT8 des embeddings
  seulement, donc étiquette `STATIC` et lots normaux). 512 jetons par paire : nDCG@10 SciFact 0,7370,
  contre 0,7319 à 384 ; 7 à 10 % plus rapide que gte sur i7-1065G7, à 384 jetons.
- **`max_length` d'un dossier local** (reranker, sparse) : `config.json` l'emportait sur
  l'option de l'appelant, donc 8192 jetons au lieu de 384 avec mmBERT ; corrigé avec #206.
