"""Competitive reranker throughput: libembedding vs FastEmbed vs SentenceTransformers.

Auteur: David Orel
Version: 1.18.0
SPDX-License-Identifier: MIT

Plan: ``.kilo/plans/reranker-competitive.md``. Same protocol and code style as
``bench_competitive.py`` (one subprocess per cell, warmup separate from the timed
passes, rounds interleaved with the library order rotated, peak RSS per process).

Workload: ``--queries`` BEIR SciFact queries, each scored against ``--cands``
candidate abstracts (1 relevant + the relevant abstracts of other queries), cut to
1/4, 2/4, 3/4 or all of ``--words`` words in a cycle (mixed lengths, and no
library truncates). One call = one query against its
candidates, so ``batch`` is the library's internal batch size over the candidates.
Throughput is pairs/s over the whole workload; per-call latency (p50/p95 of one
query x ``--cands`` candidates) is recorded too.

Both ONNX libraries load the *same* ``model.onnx`` (the libembedding cache copy,
passed to FastEmbed through ``specific_model_path``). SentenceTransformers runs
the torch FP32 weights (its own default; no ``optimum`` in the environment).

Usage (the venv needs sentence-transformers, fastembed, scipy, psutil, numpy)::

    python bench_reranker_competitive.py full   [--out results_reranker.json] [options]
    python bench_reranker_competitive.py report [--json ...] [--md ...]
    python bench_reranker_competitive.py smoke  [--models ...]      # a few pairs, 1 round
    python bench_reranker_competitive.py worker --kind perf --lib L --model M --batch B --threads T

``full`` rewrites the JSON after each cell and skips the cells already present.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _benchmeta as bm

HERE = Path(__file__).resolve().parent
LE_CACHE = Path.home() / ".cache" / "libembedding"
SCIFACT = LE_CACHE / "datasets" / "beir-scifact" / "scifact"

N_QUERIES = 10
N_CANDS = 32
WORDS = 120
MAX_LENGTH = 512
WARMUP_QUERIES = 2
RUNS = 3
HEADLINE_BATCH = 32
REFERENCE_LIB = "sentence-transformers"

JINA = "jinaai/jina-reranker-v1-turbo-en"
BGE = "BAAI/bge-reranker-base"

# libembedding-gguf rows are extra rows: a different file and quantization, not the same
# weights as the ONNX/torch rows (the table says so).
MODELS: dict[str, dict] = {
    "jina-turbo": {
        "label": "jina-reranker-v1-turbo-en",
        "dir": LE_CACHE / "models--jinaai-jina-reranker-v1-turbo-en",
        "libembedding": JINA,
        "fastembed": JINA,
        "sentence-transformers": JINA,
        "libembedding-gguf": str(
            LE_CACHE / "models--sinjab-jina-reranker-v1-turbo-en-Q8_0-GGUF"
            / "jina-reranker-v1-turbo-en-Q8_0.gguf"
        ),
    },
    "bge-base": {
        "label": "bge-reranker-base",
        # Slow model (~3 pairs/s on 4 cores): a smaller workload keeps a cell near 3 min.
        "queries": 6,
        "cands": 16,
        "dir": LE_CACHE / "models--BAAI-bge-reranker-base",
        "libembedding": BGE,
        "fastembed": BGE,
        "sentence-transformers": BGE,
        "libembedding-gguf": str(
            LE_CACHE / "models--sinjab-bge-reranker-base-Q4_K_M-GGUF"
            / "bge-reranker-base-Q4_K_M.gguf"
        ),
    },
}
LIB_ORDER = ["libembedding", "libembedding-gguf", "fastembed", "sentence-transformers"]
LIB_LABEL = {
    "libembedding": "libembedding (ONNX FP32)",
    "libembedding-gguf": "libembedding (GGUF, other file)",
    "fastembed": "FastEmbed (ONNX, same file)",
    "sentence-transformers": "SentenceTransformers (torch FP32)",
}
BATCHES = [1, 8, 32]
THREADS = [0, 4]


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------


def _natural_key(s: str):
    return (len(s), s)


def shape(args, model: str) -> tuple[int, int]:
    """(queries, candidates): the command-line value, else the model's own default."""
    return (
        args.queries or MODELS[model].get("queries", N_QUERIES),
        args.cands or MODELS[model].get("cands", N_CANDS),
    )


def load_workload(n_queries: int = N_QUERIES, n_cands: int = N_CANDS, words: int = WORDS):
    """Deterministic ``[(query, [candidate, ...], relevant_index)]`` from BEIR SciFact.

    Query i gets its own relevant abstract at index 0 and the relevant abstracts of
    queries i+1 .. i+n_cands-1 (modulo the pool) as distractors.
    """
    qrels: dict[str, str] = {}
    with open(SCIFACT / "qrels" / "test.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(qid, did)
    queries = {}
    with open(SCIFACT / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]
    qids = sorted((q for q in qrels if q in queries), key=_natural_key)
    qids = qids[: max(n_queries, n_cands)]
    needed = {qrels[q] for q in qids}
    docs = {}
    with open(SCIFACT / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if str(row["_id"]) in needed:
                text = f"{row.get('title') or ''} {row['text']}".strip()
                docs[str(row["_id"])] = text
    pool = [docs[qrels[q]] for q in qids]

    def cut(text: str, k: int) -> str:
        # Candidate k is cut to 1/4, 2/4, 3/4 or all of ``words`` (cycle), so the
        # pair lengths are mixed instead of all sitting at the cap.
        if not words:
            return text
        return " ".join(text.split()[: max(8, words * (k % 4 + 1) // 4)])

    work = []
    for i in range(n_queries):
        cands = [cut(pool[(i + j) % len(pool)], i * n_cands + j) for j in range(n_cands)]
        work.append((queries[qids[i]], cands, 0))
    return work


def corpus_stats(model: str, work) -> dict:
    """Token statistics of the (query, document) pairs with the model's own tokenizer."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODELS[model]["dir"] / "tokenizer.json"))
    tok.enable_truncation(MAX_LENGTH)
    pairs = [(q, d) for q, cands, _ in work for d in cands]
    lens = [len(e.ids) for e in tok.encode_batch(pairs)]
    return {
        "n_pairs": len(pairs), "n_queries": len(work), "n_cands": len(work[0][1]),
        "tokens_min": min(lens), "tokens_mean": statistics.fmean(lens),
        "tokens_max": max(lens), "tokens_total": sum(lens),
    }


# --------------------------------------------------------------------------
# Loaders: one callable (query, docs, batch) -> list[float] aligned with docs
# --------------------------------------------------------------------------


def load_reranker(lib: str, model: str, batch: int, threads: int):
    spec = MODELS[model][lib]
    if lib.startswith("libembedding"):
        from libembedding import Reranker

        r = Reranker(
            spec, backend="llama" if lib.endswith("gguf") else "onnx", threads=threads,
            batch_size=batch, max_length=MAX_LENGTH, offline=True,
            show_download_progress=False,
        )

        def run_le(q: str, docs: list[str]) -> list[float]:
            out = [0.0] * len(docs)
            for item in r.rerank(q, docs, batch_size=batch):
                out[item.index] = item.score
            return out

        return run_le
    if lib == "fastembed":
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        fe = TextCrossEncoder(
            spec, threads=threads if threads > 0 else None,
            specific_model_path=str(MODELS[model]["dir"]),
        )
        return lambda q, docs: [float(s) for s in fe.rerank(q, docs, batch_size=batch)]
    if lib == "sentence-transformers":
        import torch
        from sentence_transformers import CrossEncoder

        if threads > 0:
            torch.set_num_threads(threads)
        ce = CrossEncoder(spec, device="cpu", trust_remote_code=True, max_length=MAX_LENGTH)
        # Identity activation: raw logits, like FastEmbed (the default is a sigmoid).
        ident = torch.nn.Identity()

        def run_st(q: str, docs: list[str]) -> list[float]:
            s = ce.predict(
                [(q, d) for d in docs], batch_size=batch, show_progress_bar=False,
                activation_fn=ident,
            )
            return [float(x) for x in s]

        return run_st
    raise SystemExit(f"unknown library: {lib}")


def thread_facts() -> dict:
    facts: dict = {}
    with contextlib.suppress(Exception):
        import psutil

        facts["process_threads"] = psutil.Process().num_threads()
    if "torch" in sys.modules:
        facts["torch_threads"] = sys.modules["torch"].get_num_threads()
    return facts


# --------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------


def worker_perf(args) -> int:
    work = load_workload(*shape(args, args.model), args.words)
    run, load_ms = bm.timed_load(lambda: load_reranker(args.lib, args.model, args.batch, args.threads))
    for q, cands, _ in work[: args.warmup]:
        run(q, cands)
    samples, calls_ms = [], []
    n_pairs = sum(len(c) for _, c, _ in work)
    for _ in range(args.runs):
        start = time.perf_counter()
        for q, cands, _ in work:
            t0 = time.perf_counter()
            run(q, cands)
            calls_ms.append((time.perf_counter() - t0) * 1000.0)
        samples.append(n_pairs / (time.perf_counter() - start))
    lat = bm.summarize_latencies(calls_ms)
    out = {
        "pairs_per_s": statistics.median(samples), "samples": samples, "load_ms": load_ms,
        "peak_rss_mb": bm.peak_rss_mb(), "n_pairs": n_pairs,
        "call_p50_ms": lat.get("p50_ms"), "call_p95_ms": lat.get("p95_ms"),
        **thread_facts(),
    }
    print("RESULT " + json.dumps(out))
    return 0


def worker_quality(args) -> int:
    """Score every pair of the workload once; save the scores for the aggregator."""
    import numpy as np

    work = load_workload(*shape(args, args.model), args.words)
    run = load_reranker(args.lib, args.model, HEADLINE_BATCH, 0)
    scores = np.array([run(q, cands) for q, cands, _ in work], dtype=np.float64)
    np.save(args.out, scores)
    print("RESULT " + json.dumps({"shape": list(scores.shape)}))
    return 0


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------


def save_json(data: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def run_worker(argv: list[str], timeout: int) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "worker", *argv]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": f"timeout {timeout}s"}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT "):
            return {"status": "ok", **json.loads(line[7:])}
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
    return {"status": "error", "error": " / ".join(tail)[:400], "rc": proc.returncode}


def cell_id(c: dict) -> str:
    return f"{c['model']}|{c['lib']}|b{c['batch']}|t{c['threads']}|r{c['round']}"


def plan_cells(args) -> list[dict]:
    """Headline cells (b32, default threads) first with all rounds, then the grid."""
    wanted = args.models.split(",") if args.models else list(MODELS)
    batches = args.batches or BATCHES
    threads_list = [int(t) for t in args.threads.split(",")] if args.threads else THREADS
    headline, grid = [], []
    for rnd in range(args.rounds):
        for mname in wanted:
            libs = [lib for lib in LIB_ORDER if lib in MODELS[mname]]
            if args.libs:
                libs = [lib for lib in libs if lib in args.libs.split(",")]
            shift = rnd % len(libs) if libs else 0
            libs = libs[shift:] + libs[:shift]  # rotate the order between rounds
            for b in batches:
                for t in threads_list:
                    is_head = b == HEADLINE_BATCH and t == 0
                    if rnd >= args.grid_rounds and not is_head:
                        continue
                    for lib in libs:
                        (headline if is_head else grid).append(
                            {"model": mname, "lib": lib, "batch": b, "threads": t, "round": rnd}
                        )
    return headline + grid


def lib_versions() -> dict:
    v = {}
    for name in ("libembedding", "sentence_transformers", "fastembed", "torch", "onnxruntime", "numpy"):
        with contextlib.suppress(Exception):
            if name == "libembedding":
                import libembedding

                v[name] = getattr(libembedding, "__version__", "?")
            else:
                v[name] = __import__(name).__version__
    return v


def _corr(a, b) -> tuple[float, float]:
    from scipy.stats import pearsonr, spearmanr

    p = pearsonr(a, b).statistic
    s = spearmanr(a, b).statistic
    return (0.0 if math.isnan(p) else float(p), 0.0 if math.isnan(s) else float(s))


def fidelity(args, data: dict, out: Path, scratch: Path) -> None:
    """Pearson and Spearman of the raw scores against the reference library, plus per-query order."""
    import numpy as np

    wanted = args.models.split(",") if args.models else list(MODELS)
    qual = data.setdefault("fidelity", {})
    for mname in wanted:
        scores = {}
        result = qual.setdefault(mname, {})
        for lib in LIB_ORDER:
            if lib not in MODELS[mname] or (args.libs and lib not in args.libs.split(",")):
                continue
            path = scratch / f"fid_{mname}_{lib}.npy"
            res = run_worker(
                ["--kind", "quality", "--lib", lib, "--model", mname, "--out", str(path),
                 "--queries", str(shape(args, mname)[0]), "--cands", str(shape(args, mname)[1]),
                 "--words", str(args.words)],
                args.timeout,
            )
            if res["status"] == "ok":
                scores[lib] = np.load(path)
            else:
                result[lib] = res
        # SentenceTransformers is the reference; when it cannot load a model (jina:
        # its remote code needs transformers.onnx, gone in transformers 5), FastEmbed
        # is the reference: it runs the very same ONNX file.
        ref_lib = REFERENCE_LIB if REFERENCE_LIB in scores else "fastembed"
        for lib, s in scores.items():
            entry: dict = {"status": "ok"}
            if ref_lib in scores and lib != ref_lib:
                ref = scores[ref_lib]
                p, sp = _corr(s.ravel(), ref.ravel())
                per_q = [_corr(s[i], ref[i])[1] for i in range(len(s))]
                same_top1 = float(np.mean(s.argmax(axis=1) == ref.argmax(axis=1)))
                same_order = float(np.mean([
                    list(np.argsort(-s[i])) == list(np.argsort(-ref[i])) for i in range(len(s))
                ]))
                entry.update(
                    ref=ref_lib, pearson=p, spearman=sp,
                    spearman_per_query_min=float(min(per_q)), top1_agreement=same_top1,
                    identical_order_queries=same_order, max_abs_diff=float(np.abs(s - ref).max()),
                )
            entry["relevant_at_top1"] = float(np.mean(s.argmax(axis=1) == 0))
            result[lib] = entry
        save_json(data, out)
        print(f"fidelity {mname}: {json.dumps(result)}", flush=True)


def cmd_full(args) -> int:
    import tempfile

    out = Path(args.out)
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data.setdefault("cells", {})
    data["machine"] = bm.collect_machine_metadata()
    wanted = args.models.split(",") if args.models else list(MODELS)
    data["protocol"] = {
        "shape": {m: shape(args, m) for m in wanted}, "words": args.words, "max_length": MAX_LENGTH,
        "warmup_queries": args.warmup, "runs": args.runs, "rounds": args.rounds,
        "grid_rounds": args.grid_rounds, "headline_batch": HEADLINE_BATCH,
    }
    data["versions"] = lib_versions()
    data["corpus"] = {
        m: corpus_stats(m, load_workload(*shape(args, m), args.words)) for m in wanted
    }
    cells = plan_cells(args)
    todo = [c for c in cells if cell_id(c) not in data["cells"]
            or (args.retry_errors and data["cells"][cell_id(c)]["status"] != "ok")]
    print(f"{len(cells)} cells planned, {len(todo)} to run", flush=True)
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        argv = ["--kind", "perf", "--lib", c["lib"], "--model", c["model"], "--batch", str(c["batch"]),
                "--threads", str(c["threads"]), "--queries", str(shape(args, c["model"])[0]),
                "--cands", str(shape(args, c["model"])[1]), "--words", str(args.words), "--warmup", str(args.warmup), "--runs", str(args.runs)]
        res = run_worker(argv, args.timeout)
        data["cells"][cell_id(c)] = {**c, **res}
        save_json(data, out)
        msg = f"{res['pairs_per_s']:.2f} pairs/s" if res["status"] == "ok" else res["error"][:80]
        print(f"[{i}/{len(todo)} {time.time() - t0:.0f}s] {cell_id(c)} -> {msg}", flush=True)
        time.sleep(args.pause)
    if not args.skip_fidelity:
        fidelity(args, data, out, Path(tempfile.mkdtemp(prefix="lembed_rerank_")))
    return 0


def cmd_smoke(args) -> int:
    """A few pairs, one run per library and model: proves each cell runs, checks agreement."""
    import tempfile

    args.queries, args.cands, args.words = 4, 8, WORDS
    args.timeout = 1800
    scratch = Path(tempfile.mkdtemp(prefix="lembed_rerank_smoke_"))
    data: dict = {}
    for m in args.models.split(",") if args.models else list(MODELS):
        for lib in LIB_ORDER:
            if lib not in MODELS[m] or (args.libs and lib not in args.libs.split(",")):
                continue
            res = run_worker(
                ["--kind", "perf", "--lib", lib, "--model", m, "--batch", "8", "--threads", "0",
                 "--queries", "4", "--cands", "8", "--words", str(WORDS), "--warmup", "1", "--runs", "1"],
                args.timeout,
            )
            line = f"{res['pairs_per_s']:.2f} pairs/s, load {res['load_ms']:.0f} ms" if res["status"] == "ok" else res["error"]
            print(f"smoke {m} / {lib}: {res['status']} {line}", flush=True)
    fidelity(args, data, scratch / "smoke.json", scratch)
    return 0


def aggregate(data: dict) -> dict:
    groups: dict = {}
    for c in data["cells"].values():
        if c["status"] == "ok":
            groups.setdefault((c["model"], c["lib"], c["batch"], c["threads"]), []).append(c)
    agg = {}
    for key, cs in groups.items():
        d = [c["pairs_per_s"] for c in cs]
        agg[key] = {
            "pairs": statistics.median(d), "min": min(d), "max": max(d), "n": len(cs),
            "p50": statistics.median([c["call_p50_ms"] for c in cs]),
            "p95": statistics.median([c["call_p95_ms"] for c in cs]),
            "load_ms": statistics.median([c["load_ms"] for c in cs]),
            "rss": statistics.median([c["peak_rss_mb"] for c in cs]),
            "threads_seen": statistics.median([c.get("process_threads", math.nan) for c in cs]),
        }
    return agg


def cmd_report(args) -> int:
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    agg = aggregate(data)
    lines: list[str] = []
    w = lines.append
    w("<!-- generated by `bench_reranker_competitive.py report`; do not edit this block by hand -->\n")
    for m in (m for m in MODELS if any(k[0] == m for k in agg)):
        libs = [lib for lib in LIB_ORDER if any(k[0] == m and k[1] == lib for k in agg)]
        cs = data.get("corpus", {}).get(m)
        w(f"### {MODELS[m]['label']}\n")
        if cs:
            w(f"Corpus: {cs['n_queries']} queries x {cs['n_cands']} candidates = {cs['n_pairs']} pairs; "
              f"tokens per pair min {cs['tokens_min']} / mean {cs['tokens_mean']:.0f} / max {cs['tokens_max']}, "
              f"total {cs['tokens_total']}.\n")
        keys = [k for k in agg if k[0] == m]
        batches = sorted({k[2] for k in keys})
        threads_set = sorted({k[3] for k in keys})
        for t in threads_set:
            tl = "default" if t == 0 else str(t)
            w(f"Threads {tl}, pairs/s (median of rounds, min-max); call p50 / p95 ms in brackets:\n")
            w("| Library | " + " | ".join(f"b{b}" for b in batches) + " | Peak RSS (MB) | Load (ms) |")
            w("|---|" + "---|" * (len(batches) + 2))
            for lib in libs:
                row = []
                for b in batches:
                    a = agg.get((m, lib, b, t))
                    row.append(
                        f"{a['pairs']:.2f} ({a['min']:.2f}-{a['max']:.2f}) [{a['p50']:.0f} / {a['p95']:.0f}] n={a['n']}"
                        if a else "-"
                    )
                ref = agg.get((m, lib, HEADLINE_BATCH, t)) or next(
                    (agg[(m, lib, b, t)] for b in batches if (m, lib, b, t) in agg), None)
                tail = f"{ref['rss']:.0f} | {ref['load_ms']:.0f}" if ref else "- | -"
                w(f"| {LIB_LABEL[lib]} | " + " | ".join(row) + f" | {tail} |")
            w("")
    fid = data.get("fidelity", {})
    if fid:
        w("### Fidelity of raw scores against the reference (SentenceTransformers, identity activation; FastEmbed where ST cannot load the model)\n")
        w("| Model | Library | Pearson | Spearman | min per-query Spearman | top-1 agree | identical order | rel@top1 |")
        w("|---|---|---|---|---|---|---|---|")
        for m, per in fid.items():
            for lib, e in per.items():
                if e.get("status") != "ok":
                    w(f"| {m} | {LIB_LABEL[lib]} | error | | | | | |")
                    continue
                w(f"| {m} | {LIB_LABEL[lib]} | {e.get('pearson', 1.0):.5f} | {e.get('spearman', 1.0):.5f} | "
                  f"{e.get('spearman_per_query_min', 1.0):.4f} | {e.get('top1_agreement', 1.0):.2f} | "
                  f"{e.get('identical_order_queries', 1.0):.2f} | {e['relevant_at_top1']:.2f} |")
        w("")
    errs = [c for c in data["cells"].values() if c["status"] != "ok"]
    if errs:
        w("### Failed cells\n")
        for c in errs:
            w(f"- {c['model']} / {c['lib']} / b{c['batch']} / t{c['threads']} / r{c['round']}: {c['error']}")
        w("")
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.md}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--models", help="comma list (default: all)")
        p.add_argument("--libs", help="comma list (default: all available per model)")
        p.add_argument("--queries", type=int, default=0, help="0 = the model's default")
        p.add_argument("--cands", type=int, default=0, help="0 = the model's default")
        p.add_argument("--words", type=int, default=WORDS)

    full = sub.add_parser("full", help="run the campaign (resumable)")
    common(full)
    full.add_argument("--out", default=str(HERE / "results_reranker.json"))
    full.add_argument("--batches", type=lambda s: [int(x) for x in s.split(",")])
    full.add_argument("--threads", help="comma list, 0 = library default")
    full.add_argument("--rounds", type=int, default=5)
    full.add_argument("--grid-rounds", type=int, default=5, help="rounds for the non-headline cells")
    full.add_argument("--warmup", type=int, default=WARMUP_QUERIES, help="warmup queries")
    full.add_argument("--runs", type=int, default=RUNS, help="timed passes per cell")
    full.add_argument("--pause", type=float, default=3.0)
    full.add_argument("--timeout", type=int, default=3600)
    full.add_argument("--retry-errors", action="store_true")
    full.add_argument("--skip-fidelity", action="store_true")

    smoke = sub.add_parser("smoke", help="a few pairs, 1 round: each cell runs, scores agree")
    smoke.add_argument("--models")
    smoke.add_argument("--libs")

    rep = sub.add_parser("report", help="render the JSON as markdown tables")
    rep.add_argument("--json", default=str(HERE / "results_reranker.json"))
    rep.add_argument("--md", default=str(HERE / "results_reranker_tables.md"))

    wk = sub.add_parser("worker", help="one measurement in this process (used by full)")
    common(wk)
    wk.add_argument("--kind", choices=["perf", "quality"], required=True)
    wk.add_argument("--lib", required=True)
    wk.add_argument("--model", required=True)
    wk.add_argument("--batch", type=int, default=HEADLINE_BATCH)
    wk.add_argument("--threads", type=int, default=0)
    wk.add_argument("--warmup", type=int, default=WARMUP_QUERIES)
    wk.add_argument("--runs", type=int, default=RUNS)
    wk.add_argument("--out")

    args = ap.parse_args()
    if args.cmd == "full":
        return cmd_full(args)
    if args.cmd == "smoke":
        args.queries, args.cands, args.words = 4, 8, WORDS
        return cmd_smoke(args)
    if args.cmd == "report":
        return cmd_report(args)
    return worker_quality(args) if args.kind == "quality" else worker_perf(args)


if __name__ == "__main__":
    sys.exit(main())
