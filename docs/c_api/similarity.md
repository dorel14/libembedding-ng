---
title: Fonctions de similarité — C API
nav_order: 9
---

# Similarité C API

Ce module fournit des fonctions de similarité natives opérant directement sur des tableaux `float`.

## Référence

| Fonction | Retour | Description |
|----------|--------|-------------|
| `lembed_cosine_similarity(a, b, dim)` | `float` | Similarité cosinus |
| `lembed_dot_product(a, b, dim)` | `float` | Produit scalaire |
| `lembed_euclidean_distance(a, b, dim)` | `float` | Distance euclidienne (L2) |
| `lembed_maxsim(q, nq, d, nd, dim, out_score)` | `lembed_status_t` | Score MaxSim (ColBERT) d'une requête contre un document |
| `lembed_maxsim_batch(q, nq, docs, offsets, num_docs, dim, out_scores)` | `lembed_status_t` | Un score MaxSim par document, dans l'ordre d'entrée |

## MaxSim (interaction tardive)

`lembed_maxsim` renvoie la somme, sur les `nq` vecteurs de la requête, du produit scalaire maximal avec les `nd` vecteurs du document. Les matrices sont row-major (`dim` floats par ligne) ; des entrées normalisées L2 donnent le MaxSim cosinus. `nq == 0` ou `nd == 0` donne un score de 0. Aucun état, ré-entrant. Noyau C portable que le compilateur vectorise : une copie temporaire de la requête est allouée puis libérée dans l'appel (repli sur une boucle scalaire aux mêmes résultats si l'allocation échoue). Ordre d'accumulation déterministe.

Sur x86-64, un noyau AVX2 est choisi **à l'exécution** (CPUID : AVX2, plus support OS de l'état YMM via OSXSAVE et `xgetbv`), même dans les binaires compilés sans AVX2. Il utilise des multiplications et additions séparées (pas de FMA) dans le même ordre que le noyau portable : les scores sont **identiques au bit près** (la somme finale est évaluée dans l'ordre strict, y compris sous MSVC `/fp:fast` ; par rapport aux versions précédentes de la DLL Windows, les scores peuvent différer du dernier bit, jusqu'à 3e-7 en relatif). C'est vrai aussi quand le consommateur compile avec FMA dans la base (`-mfma`, `-march=native`, `x86-64-v3`) : les noyaux MaxSim désactivent localement la contraction flottante. Seule exception : Clang avec `-ffp-contract=fast`, qui ignore ce pragma, donc le dernier bit peut alors différer. Mesuré sur i7-1065G7 (Windows, MSVC Release, 1000 documents, 32 vecteurs de requête, médiane de 5 tours entrelacés, machine bruitée) : de ×2,0 à ×3,1 sur `lembed_maxsim_batch` selon `dim` (96, 128) et la longueur des documents (30 et 234 vecteurs), soit ×1,6 à ×2,0 le débit de la référence numpy. `LIBEMBEDDING_MAXSIM_SCALAR=1` dans l'environnement (lu au premier appel) force le noyau portable. Sur les autres architectures (dont aarch64, où NEON est de base), le noyau portable reste seul utilisé : rien n'a été mesuré sur ARM.

Un noyau **AVX-512F** (CPUID.7.0:EBX bit 16, plus support OS des états opmask et ZMM : `xgetbv` bits 1, 2, 5, 6, 7) passe avant l'AVX2 quand il est disponible. Mêmes opérations, même ordre, toujours sans FMA, donc scores identiques au bit près ; il traite quatre lignes de document à la fois. Mesuré sur i7-1065G7 (qui n'a qu'une unité 512 bits : le gain est borné, les CPU serveur à deux unités peuvent faire mieux, non mesuré) : +6 % à +15 % par rapport à l'AVX2 en micro-benchmark dans un seul processus, documents hors cache (médiane de 41 tours entrelacés, 5 formes) ; en bout en bout via Python la médiane va de -1 % à +16 % avec un bruit de ±50 % d'un tour à l'autre, donc à prendre comme indicatif. `LIBEMBEDDING_MAXSIM_ISA=scalar|avx2|avx512` dans l'environnement (lu au premier appel, comme `LIBEMBEDDING_MAXSIM_SCALAR`) plafonne le noyau à ce niveau, sans jamais dépasser ce que le CPU supporte ; toute autre valeur est ignorée. `LIBEMBEDDING_MAXSIM_SCALAR=1` l'emporte sur `LIBEMBEDDING_MAXSIM_ISA`.

`lembed_maxsim_batch` score une requête contre plusieurs documents concaténés : le document `i` occupe les lignes `offsets[i]` à `offsets[i+1]-1` de `docs` (`offsets` a `num_docs + 1` entrées, `offsets[0] == 0`, croissantes). Ni tri, ni top-K, ni index. Retour `LEMBED_ERROR_INVALID_ARGUMENT` pour un pointeur de sortie NULL, un `q`/`d` NULL avec un compte non nul, un compte négatif, `dim <= 0` ou des offsets invalides.

```c
float score;
lembed_status_t st = lembed_maxsim(q, nq, d, nd, dim, &score);
```

## Exemple

```c
#include <libembedding/similarity.h>
#include <stdio.h>

float a[] = {0.1f, 0.2f, 0.3f};
float b[] = {0.4f, 0.5f, 0.6f};
int dim = 3;

float sim = lembed_cosine_similarity(a, b, dim);
float dp  = lembed_dot_product(a, b, dim);
float dist = lembed_euclidean_distance(a, b, dim);

printf("Cosine: %f\n", sim);
printf("Dot product: %f\n", dp);
printf("Euclidean: %f\n", dist);
```

## Voir aussi

- [API Python](../api_reference.html) — Vue d'ensemble de l'API Python
- [Fonctions de similarité](similarity.html) — Version Python
