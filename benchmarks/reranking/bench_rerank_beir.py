"""Reranker quality on BEIR: nDCG@10, MRR@10 and Recall@10 after reranking.

Speed of the rerankers is measured elsewhere (``LE-8.10-results.md``,
``benchmarks/competitive/``); this script answers the quality half: how much
does each reranker lift a first-stage ranking, and does the GGUF or quantized
file of a model keep the ranking of its ONNX FP32 reference?

Protocol, identical for every reranker:

1. First stage: ``BAAI/bge-small-en-v1.5`` (FP32 registry entry) through
   libembedding embeds the corpus and the queries (the BGE query instruction
   is prepended to queries), brute-force cosine in numpy, top ``--depth``
   (100) candidates per query. Its own nDCG@10 / MRR@10 / Recall@10 is the
   baseline row, and its Recall@depth is the ceiling no reranker can pass.
2. Each reranker scores the same (query, candidate) pairs with
   ``Reranker.rerank``; candidates are re-sorted by score (stable, ties keep
   the first-stage order). A model given ``--cap KEY=N`` reranks only the top
   N candidates; the rest keep their first-stage order below them. Metrics at
   10 are unaffected as long as N >= 10, but the cap is reported.
3. Optional PyTorch reference (``--torch``): sentence-transformers
   ``CrossEncoder`` on the same pairs, for the ONNX models that have a
   checkpoint on the Hugging Face hub. The report gives the reference
   nDCG@10 and, per libembedding row of the same model, the mean Spearman
   correlation of the scores within each query. Rows of a GGUF or quantized
   file also get the mean Spearman against the ONNX FP32 row of the same model
   (or, without one, against the model's first registry row).

Metrics follow BEIR (pytrec_eval): nDCG@10 with linear gains (NFCorpus has
graded judgements, SciFact binary), MRR@10, Recall@k over the judged relevant
documents of the query.

No timing is reported: the rerankers run one after another in one process, on
whatever machine load there is, so nothing here is a speed claim.

First-stage candidates and every model's scores are cached as JSON under
``--cache-dir``; a rerun only computes what is missing, so a long run can be
interrupted and resumed. Delete the cache to start over.

Datasets: BEIR folders (``corpus.jsonl``, ``queries.jsonl``,
``qrels/<split>.tsv``), read with the loader of
``benchmarks/sparse/bench_sparse_onnx_vs_gguf.py``::

    https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
    https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip

Set ``LIBEMBEDDING_LIBRARY`` to the freshly built DLL when running from a source
checkout.

Usage (the published run: top 20 for every model, top 10 for the slow
bge-reranker-v2-m3, PyTorch reference on SciFact only)::

    python benchmarks/reranking/bench_rerank_beir.py \\
        --cap onnx-jina-v1=20 onnx-jina-v1-int8=20 onnx-bge-base=20 \\
              gguf-bge-base=20 gguf-bge-v2-m3=10 \\
        --torch --torch-cap 20 --torch-datasets scifact

Auteur: David Orel
Version: 1.0.0

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "python" / "src"))
sys.path.insert(0, str(_REPO_ROOT / "benchmarks"))  # _benchmeta
sys.path.insert(0, str(_REPO_ROOT / "benchmarks" / "sparse"))  # dataset loader

import _benchmeta as bm
from bench_sparse_onnx_vs_gguf import Dataset, load_beir
from libembedding import Reranker, TextEmbedding
from libembedding.models import list_text_models

_CACHE = Path.home() / ".cache" / "libembedding"
DEFAULT_DATASETS = {
    "scifact": _CACHE / "datasets" / "beir-scifact" / "scifact",
    "nfcorpus": _CACHE / "datasets" / "beir-nfcorpus" / "nfcorpus",
}
FIRST_STAGE = "BAAI/bge-small-en-v1.5"
FIRST_STAGE_PREFIX = "Represent this sentence for searching relevant passages: "
SLOW_QUERY_S = 120.0  # one query slower than this is reported as a possible stall


@dataclass(frozen=True)
class Spec:
    key: str
    label: str  # model name shown in the report
    fmt: str  # "ONNX" | "GGUF"
    precision: str
    model: str  # registry name or local path
    backend: str  # Reranker(backend=...)
    torch_ref: str = ""  # Hugging Face id of the PyTorch reference, if any
    base: str = ""  # model name of a non-registry (--extra) row; "" = registry row


def _gguf(repo_dir: str, file: str) -> str:
    return str(_CACHE / repo_dir / file)


SPECS = [
    Spec("onnx-bge-base", "BAAI/bge-reranker-base", "ONNX", "FP32",
         "BAAI/bge-reranker-base", "onnx", "BAAI/bge-reranker-base"),
    Spec("onnx-jina-v1", "jinaai/jina-reranker-v1-turbo-en", "ONNX", "FP32",
         "jinaai/jina-reranker-v1-turbo-en", "onnx", "jinaai/jina-reranker-v1-turbo-en"),
    Spec("onnx-jina-v1-int8", "jinaai/jina-reranker-v1-turbo-en", "ONNX", "INT8 dynamic",
         "jinaai/jina-reranker-v1-turbo-en-quantized", "onnx",
         "jinaai/jina-reranker-v1-turbo-en"),
    Spec("onnx-gte-multilingual-int8", "Alibaba-NLP/gte-multilingual-reranker-base", "ONNX",
         "INT8 dynamic", "Alibaba-NLP/gte-multilingual-reranker-base", "onnx"),
    Spec("onnx-horizon-small-int8", "Horizon-Labs/multilingual-reranker-small", "ONNX",
         "INT8 embeddings", "Horizon-Labs/multilingual-reranker-small", "onnx"),
    Spec("onnx-mminilm-l12-int8", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "ONNX",
         "INT8 dynamic", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "onnx"),
    Spec("gguf-bge-base", "BAAI/bge-reranker-base", "GGUF", "Q4_K_M",
         _gguf("models--sinjab-bge-reranker-base-Q4_K_M-GGUF",
               "bge-reranker-base-Q4_K_M.gguf"), "llama", "BAAI/bge-reranker-base"),
    Spec("gguf-bge-v2-m3", "BAAI/bge-reranker-v2-m3", "GGUF", "Q4_K_M",
         _gguf("models--smarttasks-bge-reranker-v2-m3-GGUF",
               "bge-reranker-v2-m3-Q4_K_M.gguf"), "llama"),
    Spec("gguf-qwen3-0.6b", "Qwen/Qwen3-Reranker-0.6B", "GGUF", "Q4_K_M",
         _gguf("models--sinjab-Qwen3-Reranker-0.6B-Q4_K_M-GGUF",
               "Qwen3-Reranker-0.6B-Q4_K_M.gguf"), "llama"),
]
SPEC_BY_KEY = {s.key: s for s in SPECS}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def metrics(ranked: dict[str, list[str]], qrels: dict[str, dict[str, int]],
            recall_at: tuple[int, ...] = (10,)) -> dict[str, float]:
    """BEIR-style nDCG@10 (linear gain), MRR@10 and Recall@k, averaged over queries."""
    ndcg, mrr = [], []
    recall: dict[int, list[float]] = {k: [] for k in recall_at}
    for qid, got in ranked.items():
        rel = qrels[qid]
        dcg = sum(rel.get(d, 0) / math.log2(r + 2) for r, d in enumerate(got[:10]))
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
        ndcg.append(dcg / idcg if idcg else 0.0)
        mrr.append(next((1.0 / (r + 1) for r, d in enumerate(got[:10]) if d in rel), 0.0))
        for k in recall_at:
            recall[k].append(len(set(got[:k]) & set(rel)) / len(rel))
    out = {"ndcg@10": float(np.mean(ndcg)), "mrr@10": float(np.mean(mrr))}
    for k in recall_at:
        out[f"recall@{k}"] = float(np.mean(recall[k]))
    return out


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation (average ranks for ties); nan if constant."""
    from scipy.stats import spearmanr

    rho = spearmanr(a, b).statistic
    return float(rho)


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f)
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# First stage
# --------------------------------------------------------------------------- #


def first_stage_entry() -> tuple[str, str]:
    for info in list_text_models():
        if info.model_name == FIRST_STAGE and info.quantization == "none":
            return info.model_code, info.quantization
    raise SystemExit(f"no FP32 registry entry for {FIRST_STAGE}")


def embed_normalized(model: TextEmbedding, texts: list[str]) -> np.ndarray:
    emb = np.asarray(model.embed(texts, normalized=True), dtype=np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def first_stage(ds: Dataset, depth: int, cache: Path) -> dict[str, list[str]]:
    """Top ``depth`` document ids per query id, cached."""
    if cache.exists():
        cached = read_json(cache)
        if cached.get("depth") == depth and set(cached["candidates"]) >= set(ds.query_ids):
            return {q: cached["candidates"][q] for q in ds.query_ids}
    code, quant = first_stage_entry()
    print(f"  first stage: {code} [{quant}] on {len(ds.docs)} docs", flush=True)
    model = TextEmbedding(code, quantization=quant, provider="cpu", batch_size=32,
                          show_download_progress=False)
    docs = embed_normalized(model, ds.docs)
    qs = embed_normalized(model, [FIRST_STAGE_PREFIX + q for q in ds.queries])
    model.close()
    scores = qs @ docs.T
    k = min(depth, docs.shape[0])
    out: dict[str, list[str]] = {}
    for qi, qid in enumerate(ds.query_ids):
        row = scores[qi]
        top = np.argpartition(-row, k - 1)[:k]
        top = top[np.argsort(-row[top], kind="stable")]
        out[qid] = [ds.doc_ids[d] for d in top]
    write_json(cache, {"model": code, "depth": depth, "candidates": out})
    return out


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def score_libembedding(spec: Spec, ds: Dataset, cands: dict[str, list[str]],
                       cap: int, cache: Path) -> tuple[dict[str, list[float]], dict]:
    """Scores of the first ``cap`` candidates per query, cached per query."""
    state = read_json(cache) if cache.exists() else {"cap": cap, "scores": {}, "info": {}}
    if state.get("cap") != cap:
        state = {"cap": cap, "scores": {}, "info": {}}
    todo = [q for q in ds.query_ids if q not in state["scores"]]
    if todo:
        text = dict(zip(ds.doc_ids, ds.docs))
        query = dict(zip(ds.query_ids, ds.queries))
        with Reranker(spec.model, backend=spec.backend, provider="cpu",
                      show_download_progress=False) as rr:
            info = rr.info()
            state["info"] = {
                "backend": rr.backend,
                "max_length": getattr(info, "max_length", None),
                "quantization": str(getattr(info, "quantization", "")),
            }
            # Progress counters for the console only (busy machine, one process
            # for every model): never written to the report.
            pairs, t0 = 0, time.perf_counter()
            for n, qid in enumerate(todo, 1):
                docs = [text[d] for d in cands[qid][:cap]]
                tq = time.perf_counter()
                res = rr.rerank(query[qid], docs)
                spent = time.perf_counter() - tq
                if spent > SLOW_QUERY_S:  # make a stall visible early
                    print(f"    WARNING {spec.key}: query {qid} took {spent:.0f} s "
                          f"for {len(docs)} documents", flush=True)
                sc = [0.0] * len(docs)
                for r in res:
                    sc[r.index] = float(r.score)
                state["scores"][qid] = sc
                pairs += len(docs)
                if n % 5 == 0 or n == len(todo):
                    write_json(cache, state)
                if n % 25 == 0 or n == len(todo):
                    rate = pairs / max(time.perf_counter() - t0, 1e-9)
                    print(f"    {spec.key}: {n}/{len(todo)} queries (~{rate:.1f} pairs/s)",
                          flush=True)
            # As many runs as pairs means one pair per run (dynamic int8 graph, T46).
            st = rr.stats()
            state["info"]["pairs_scored"] = int(st.texts_embedded)
            state["info"]["runs"] = int(st.batches_run)
            write_json(cache, state)
    return {q: state["scores"][q] for q in ds.query_ids}, state["info"]


def score_torch(model_id: str, ds: Dataset, cands: dict[str, list[str]], depth: int,
                cache: Path) -> dict[str, list[float]]:
    """sentence-transformers CrossEncoder scores, cached per query."""
    state = read_json(cache) if cache.exists() else {"cap": depth, "scores": {}}
    if state.get("cap") != depth:
        state = {"cap": depth, "scores": {}}
    todo = [q for q in ds.query_ids if q not in state["scores"]]
    if todo:
        from sentence_transformers import CrossEncoder

        text = dict(zip(ds.doc_ids, ds.docs))
        query = dict(zip(ds.query_ids, ds.queries))
        model = CrossEncoder(model_id, max_length=512, device="cpu",
                             trust_remote_code=True)
        for n, qid in enumerate(todo, 1):
            pairs = [(query[qid], text[d]) for d in cands[qid][:depth]]
            # Default activation (sigmoid for one-label models) is monotonic:
            # neither the ranking nor a Spearman correlation depends on it.
            sc = model.predict(pairs, batch_size=32, show_progress_bar=False)
            state["scores"][qid] = [float(x) for x in np.asarray(sc).reshape(-1)]
            if n % 25 == 0 or n == len(todo):
                write_json(cache, state)
                print(f"    torch {model_id}: {n}/{len(todo)} queries", flush=True)
    return {q: state["scores"][q] for q in ds.query_ids}


def rerank_order(cands: dict[str, list[str]],
                 scores: dict[str, list[float]]) -> dict[str, list[str]]:
    """Candidates re-sorted by score; unscored tail (cap) keeps first-stage order."""
    out = {}
    for qid, docs in cands.items():
        sc = scores[qid]
        head = sorted(range(len(sc)), key=lambda i: -sc[i])  # stable on ties
        out[qid] = [docs[i] for i in head] + docs[len(sc):]
    return out


def mean_spearman(a: dict[str, list[float]], b: dict[str, list[float]]) -> float:
    vals = []
    for qid, sa in a.items():
        n = min(len(sa), len(b[qid]))
        rho = spearman(sa[:n], b[qid][:n])
        if not math.isnan(rho):
            vals.append(rho)
    return float(np.mean(vals)) if vals else float("nan")


# --------------------------------------------------------------------------- #
# Speed check (optional, quiet machine only)
# --------------------------------------------------------------------------- #

_RESULT_PREFIX = "__RESULT__ "
SPEED_QUERIES = 2  # first two SciFact queries ...
SPEED_DOCS = 32  # ... times their top 32 first-stage candidates = 64 pairs
SPEED_BATCH = 32
SPEED_RUNS = 3


def speed_pairs(ds: Dataset, cands: dict[str, list[str]]) -> list[list]:
    """Fixed (query, documents) groups for the speed check: 64 pairs."""
    text = dict(zip(ds.doc_ids, ds.docs))
    return [[ds.queries[i], [text[d] for d in cands[ds.query_ids[i]][:SPEED_DOCS]]]
            for i in range(SPEED_QUERIES)]


def speed_worker(model: str, backend: str, pairs_file: str) -> int:
    """Runs in its own process: one warmup pass, then SPEED_RUNS timed passes."""
    groups = read_json(Path(pairs_file))
    n_pairs = sum(len(docs) for _, docs in groups)
    with Reranker(model, backend=backend, provider="cpu", batch_size=SPEED_BATCH,
                  show_download_progress=False) as rr:
        for q, docs in groups:  # warmup, not timed
            rr.rerank(q, docs, batch_size=SPEED_BATCH)
        rates = []
        for _ in range(SPEED_RUNS):
            t0 = time.perf_counter()
            for q, docs in groups:
                rr.rerank(q, docs, batch_size=SPEED_BATCH)
            rates.append(n_pairs / (time.perf_counter() - t0))
        backend_name = rr.backend
    out = {
        "backend": backend_name,
        "pairs": n_pairs,
        "runs_pairs_per_s": rates,
        "median_pairs_per_s": float(np.median(rates)),
        "peak_rss_mb": bm.peak_rss_mb(),
    }
    print(_RESULT_PREFIX + json.dumps(out), flush=True)
    return 0


def run_speed(keys: list[str], ds: Dataset, cands: dict[str, list[str]],
              cache: Path) -> list[dict]:
    """One subprocess per model, so that peak RSS belongs to that model alone."""
    import subprocess

    pairs_file = cache / "speed_pairs.json"
    write_json(pairs_file, speed_pairs(ds, cands))
    rows = []
    for key in keys:
        spec = SPEC_BY_KEY[key]
        row = {"key": key, "label": spec.label, "format": spec.fmt,
               "precision": spec.precision}
        proc = subprocess.run(  # fixed argv, no shell
            [sys.executable, str(Path(__file__).resolve()), "--speed-worker",
             spec.model, spec.backend, str(pairs_file)],
            capture_output=True, text=True, check=False,
        )
        line = next((s for s in proc.stdout.splitlines() if s.startswith(_RESULT_PREFIX)), "")
        if line:
            row.update(json.loads(line[len(_RESULT_PREFIX):]))
            print(f"  speed {key}: {row['median_pairs_per_s']:.2f} pairs/s, "
                  f"peak RSS {row['peak_rss_mb']:.0f} MB", flush=True)
        else:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
            row["error"] = f"exit {proc.returncode}: {tail[0][:160]}"
            print(f"  speed {key}: FAILED {row['error']}", flush=True)
        rows.append(row)
    return rows


def speed_md(rows: list[dict], label: str) -> str:
    lines = [
        "## Speed (quiet machine)",
        "",
        (
            f"Informative only. {label}: the first {SPEED_QUERIES} queries times their top "
            f"{SPEED_DOCS} first-stage candidates ({SPEED_QUERIES * SPEED_DOCS} fixed pairs), "
            f"batch {SPEED_BATCH}, one subprocess per model, one warmup pass then "
            f"{SPEED_RUNS} timed passes, median kept. Peak RSS is the subprocess high-water "
            "mark."
        ),
        "",
        "| Reranker | Format | Precision | Median pairs/s | Runs (pairs/s) | Peak RSS (MB) |",
        "|---|---|---|---:|---|---:|",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['label']} | {r['format']} | {r['precision']} "
                         f"| not run: {r['error']} | | |")
            continue
        runs = ", ".join(f"{x:.2f}" for x in r["runs_pairs_per_s"])
        lines.append(f"| {r['label']} | {r['format']} | {r['precision']} "
                     f"| {r['median_pairs_per_s']:.2f} | {runs} | {r['peak_rss_mb']:.0f} |")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def fmt(v, digits=4) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def results_md(results: dict) -> str:
    lines = []
    for ds in results.values():
        depth = ds["depth"]
        ceilings = ", ".join(
            f"Recall@{k[7:]} = {fmt(v)}" for k, v in ds["first_stage"].items()
            if k.startswith("recall@") and k != "recall@10"
        )
        lines += [
            f"### {ds['label']}",
            "",
            (
                f"First stage: `{ds['first_stage_model']}` FP32, top {depth} by cosine. "
                f"Ceiling of a reranker given N candidates: {ceilings}. "
                "Spearman columns: mean per-query rank correlation of the scores; the "
                "reference file is the ONNX FP32 row of the same model, or its first "
                "registry row when there is no ONNX FP32 one."
            ),
            "",
            (
                "| Reranker | Format | Precision | Candidates | nDCG@10 | MRR@10 | Recall@10 "
                "| Spearman vs PyTorch | Spearman vs reference file |"
            ),
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        fs = ds["first_stage"]
        lines.append(
            f"| first stage only ({ds['first_stage_model']}) | ONNX | FP32 | {ds['depth']} "
            f"| {fmt(fs['ndcg@10'])} | {fmt(fs['mrr@10'])} | {fmt(fs['recall@10'])} | | |"
        )
        for row in ds["rows"]:
            if "error" in row:
                lines.append(
                    f"| {row['label']} | {row['format']} | {row['precision']} | "
                    f"| not run: {row['error_short']} | | | | |"
                )
                continue
            lines.append(
                f"| {row['label']} | {row['format']} | {row['precision']} | {row['cap']} "
                f"| {fmt(row['ndcg@10'])} | {fmt(row['mrr@10'])} | {fmt(row['recall@10'])} "
                f"| {fmt(row.get('spearman_vs_torch'))} | {fmt(row.get('spearman_vs_ref'))} |"
            )
        for row in ds.get("torch_rows", []):
            lines.append(
                f"| {row['label']} (PyTorch reference) | PyTorch | FP32 | {row['cap']} "
                f"| {fmt(row['ndcg@10'])} | {fmt(row['mrr@10'])} | {fmt(row['recall@10'])} "
                f"| 1.0000 | |"
            )
        for row in ds.get("torch_failed", []):
            lines.append(
                f"| {row['label']} (PyTorch reference) | PyTorch | FP32 | "
                f"| not run: {row['error']} | | | | |"
            )
        lines.append("")
    return "\n".join(lines)


def short_error(exc: BaseException) -> str:
    """First line of the message, without a trailing local file path."""
    msg = str(exc).split("\n")[0].strip()
    head, sep, tail = msg.rpartition(": ")
    if sep and (":\\" in tail or tail.startswith("/")):
        msg = head
    return (msg[:160] + "...") if len(msg) > 160 else msg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS),
                    help="dataset names, or NAME=PATH for a BEIR folder")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-queries", type=int, default=0, help="0 = all judged queries")
    ap.add_argument("--depth", type=int, default=100, help="first-stage candidates per query")
    ap.add_argument("--rerankers", nargs="+", default=[s.key for s in SPECS],
                    choices=[s.key for s in SPECS])
    ap.add_argument("--extra", nargs="*", default=[],
                    metavar="KEY=MODEL|FORMAT|PRECISION|PATH[|NOTE]",
                    help="extra reranker from a local ONNX folder or GGUF file "
                         "(non-registry candidate, NOTE defaults to 'non-registry'), e.g. "
                         "'m3-q8=BAAI/bge-reranker-v2-m3|GGUF|Q8_0|C:/m/model.gguf'")
    ap.add_argument("--cap", nargs="*", default=[], metavar="KEY=N",
                    help="rerank only the top N candidates for this reranker")
    ap.add_argument("--torch", action="store_true",
                    help="add PyTorch CrossEncoder reference rows (sentence-transformers)")
    ap.add_argument("--torch-cap", type=int, default=0,
                    help="candidates scored by the PyTorch reference (0 = --depth)")
    ap.add_argument("--torch-datasets", nargs="*", default=[],
                    help="datasets that get the PyTorch reference (default: all)")
    ap.add_argument("--cache-dir", type=Path, default=_CACHE / "bench-rerank-beir")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent / "results_beir",
                    help="output path without extension (writes .json and .md)")
    ap.add_argument("--extra-datasets", nargs="*", default=[],
                    help="datasets that get the --extra rows (default: all)")
    ap.add_argument("--speed", nargs="*", default=[], metavar="KEY",
                    help="also time these rerankers on 64 fixed pairs of the first "
                         "dataset (quiet machine only; one subprocess each)")
    ap.add_argument("--speed-worker", nargs=3, metavar=("MODEL", "BACKEND", "PAIRS"),
                    help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.speed_worker:
        return speed_worker(*args.speed_worker)

    for item in args.extra:
        key, _, rest = item.partition("=")
        parts = rest.split("|")
        if not key or key in SPEC_BY_KEY or len(parts) not in (4, 5):
            ap.error(f"bad --extra {item!r}")
        name, fmt_, precision, path = parts[:4]
        note = parts[4] if len(parts) == 5 else "non-registry"
        # "auto": a local folder goes through create_from_path; "llama" for a .gguf.
        backend = "llama" if path.lower().endswith(".gguf") else "auto"
        SPEC_BY_KEY[key] = Spec(key, f"{name} ({note})", fmt_, precision, path, backend,
                                base=name)
        args.rerankers.append(key)

    caps = {}
    for item in args.cap:
        key, _, n = item.partition("=")
        if key not in SPEC_BY_KEY or not n.isdigit():
            ap.error(f"bad --cap {item!r}")
        caps[key] = int(n)

    for key in args.speed:
        if key not in SPEC_BY_KEY:
            ap.error(f"bad --speed {key!r}")
    speed_rows: list[dict] | None = None
    speed_label = ""

    results: dict = {}
    for item in args.datasets:
        name, _, path = item.partition("=")
        root = Path(path) if path else DEFAULT_DATASETS[name]
        ds = load_beir(root, args.split, 0, args.max_queries)
        label = f"BEIR {name} {args.split} ({len(ds.docs)} docs, {len(ds.queries)} queries)"
        print(label, flush=True)
        tag = f"{name}-{args.split}-q{len(ds.queries)}"
        cache = args.cache_dir / tag
        cands = first_stage(ds, args.depth, cache / "first_stage.json")
        entry = {
            "label": label,
            "first_stage_model": FIRST_STAGE,
            "depth": args.depth,
            # Recall at every cap too: the ceiling of a capped reranker.
            "first_stage": metrics(
                cands, ds.qrels,
                tuple(sorted({10, args.depth, args.torch_cap or args.depth, *caps.values()})),
            ),
            "rows": [],
            "torch_rows": [],
            "torch_failed": [],
        }
        torch_scores: dict[str, dict[str, list[float]]] = {}
        if args.torch and (not args.torch_datasets or name in args.torch_datasets):
            refs = {SPEC_BY_KEY[k].torch_ref for k in args.rerankers if SPEC_BY_KEY[k].torch_ref}
            torch_cap = min(args.torch_cap or args.depth, args.depth)
            for ref in sorted(refs):
                try:
                    sc = score_torch(ref, ds, cands, torch_cap,
                                     cache / f"torch-{ref.replace('/', '--')}.json")
                except Exception as exc:  # noqa: BLE001 - a missing reference must not kill the run
                    print(f"  torch {ref}: FAILED {short_error(exc)}", flush=True)
                    entry["torch_failed"].append(
                        {"label": ref, "error": f"{type(exc).__name__}: {short_error(exc)}"})
                    continue
                torch_scores[ref] = sc
                row = {"label": ref, "cap": torch_cap}
                row.update(metrics(rerank_order(cands, sc), ds.qrels))
                entry["torch_rows"].append(row)
                print(f"  torch {ref}: ndcg@10={row['ndcg@10']:.4f}", flush=True)
        scores_by_key: dict[str, dict[str, list[float]]] = {}
        onnx_ref: dict[str, str] = {}  # model name -> key of its ONNX FP32 row
        registry_ref: dict[str, str] = {}  # model name -> key of its first registry row
        for key in args.rerankers:
            spec = SPEC_BY_KEY[key]
            if spec.base and args.extra_datasets and name not in args.extra_datasets:
                continue  # non-registry rows only on the datasets asked for
            cap = min(caps.get(key, args.depth), args.depth)
            # Local paths are reported relative to the home folder.
            shown = spec.model.replace(str(Path.home()), "~")
            row = {"key": key, "label": spec.label, "format": spec.fmt,
                   "precision": spec.precision, "model": shown, "cap": cap}
            try:
                sc, info = score_libembedding(spec, ds, cands, cap, cache / f"{key}.json")
            except Exception as exc:  # noqa: BLE001 - an unsupported model is a result too
                row["error_short"] = short_error(exc)
                row["error"] = f"{type(exc).__name__}: {row['error_short']}"
                entry["rows"].append(row)
                print(f"  {key}: FAILED {row['error']}", flush=True)
                continue
            row["info"] = info
            row.update(metrics(rerank_order(cands, sc), ds.qrels))
            if spec.torch_ref in torch_scores:
                row["spearman_vs_torch"] = mean_spearman(sc, torch_scores[spec.torch_ref])
            # Does this file keep the ranking of the same model's reference row
            # (ONNX FP32, else the registry entry), if that row ran earlier?
            base = spec.base or spec.label
            ref_key = onnx_ref.get(base) or registry_ref.get(base)
            if ref_key and ref_key != key:
                row["spearman_vs_ref"] = mean_spearman(sc, scores_by_key[ref_key])
                row["ref_key"] = ref_key
            scores_by_key[key] = sc
            if spec.fmt == "ONNX" and spec.precision == "FP32":
                onnx_ref.setdefault(base, key)
            if not spec.base:  # registry row
                registry_ref.setdefault(base, key)
            entry["rows"].append(row)
            print(f"  {key}: ndcg@10={row['ndcg@10']:.4f} mrr@10={row['mrr@10']:.4f} "
                  f"recall@10={row['recall@10']:.4f} "
                  f"spearman={fmt(row.get('spearman_vs_torch'))}", flush=True)
        results[name] = entry
        if args.speed and speed_rows is None and name == args.datasets[0].partition("=")[0]:
            print(f"speed check on {label}", flush=True)
            speed_rows = run_speed(args.speed, ds, cands, cache)
            speed_label = label

    machine = bm.collect_machine_metadata()
    # libembedding_version comes from the installed package metadata, which can
    # differ from the DLL under test (LIBEMBEDDING_LIBRARY): record both.
    machine["libembedding_dll_version"] = bm._cstr("lembed_version")
    # threads 0 = library default; batch/warmup/iterations describe the speed
    # check when there is one, the quality pass otherwise (one pass, no warmup).
    timed = speed_rows is not None
    run = bm.RunParams(
        threads=0,
        batch=SPEED_BATCH if timed else 0,
        warmup=1 if timed else 0,
        iterations=SPEED_RUNS if timed else 1,
        format="onnx+gguf",
        quantization="per row",
        dataset=", ".join(r["label"] for r in results.values()),
    )
    payload: dict = {"quality": results}
    if timed:
        payload["speed"] = {"dataset": speed_label, "rows": speed_rows}
    report = bm.build_report(machine, run, results=payload,
                             title="Reranker quality on BEIR (T28)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bm.write_json(report, args.out.with_suffix(".json"))
    md = [
        "# Reranker quality on BEIR (T28)",
        "",
        "Generated by `benchmarks/reranking/bench_rerank_beir.py`. The quality tables",
        "carry no timing. Same first-stage candidates for every reranker.",
        "",
        results_md(results),
    ]
    if timed:
        md.append(speed_md(speed_rows or [], speed_label))
    md.append(bm.to_markdown(report))
    with open(args.out.with_suffix(".md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md))
    print(f"wrote {args.out.with_suffix('.json')} and .md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
