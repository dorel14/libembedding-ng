"""Concurrency benchmark worker (T32): one configuration per process.

Auteur: David Orel
SPDX-License-Identifier: MIT

C closed-loop clients send requests of B texts to N sessions of T intra-op
threads each. The latency of a request includes the wait for a free session.

Modes:

* ``queue``: N ``TextEmbedding`` in a ``queue.Queue``, C threads (the T32
  prototype of 2026-11-24, and what an application writes by hand);
* ``router``: ``TextEmbeddingRouter.embed`` called from C threads;
* ``async``: C asyncio tasks awaiting ``TextEmbeddingRouter.aembed``;
* ``bare``: one ``TextEmbedding`` called directly, C = 1 only (reference for
  the router's per-call overhead).

Usage (one process = one configuration; ``run_ab.py`` drives the campaign)::

    python bench_concurrency.py --model BAAI/bge-small-en-v1.5 --mode router \\
        --sessions 2 --threads 2 --corpus ../corpus.txt --out cell.json --emb cell.npy

Peak RSS is a per-process high-water mark, hence one process per configuration.
"""

from __future__ import annotations

import argparse
import asyncio
import queue
import random
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _benchmeta as bm

MODES = ("queue", "router", "async", "bare")


def build_corpus(path: Path) -> tuple[list[str], list[str]]:
    """Queries (first 9 words of a line) and documents (4 to 7 joined lines).

    Same construction and seed as the T32 prototype, so the figures compare.
    """
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(1234)
    queries = [" ".join(ln.split()[:9]) for ln in lines]
    docs = []
    for i in range(len(lines) - 8):
        k = rng.randint(4, 7)
        docs.append(" ".join(lines[i : i + k]))
    return queries, docs


def token_stats(tokenizer: str | None, queries: list[str], docs: list[str]) -> dict[str, Any]:
    """Mean token counts with the model's own tokenizer (special tokens included).

    Falls back to whitespace words, flagged by ``count_source``. That key was
    ``token_source`` until 2026-11-29: secret scanners take a long value under
    a "token" key for a credential (GitGuardian on #150).
    """
    out: dict[str, Any] = {
        "avg_words_query": float(np.mean([len(q.split()) for q in queries])),
        "avg_words_doc": float(np.mean([len(d.split()) for d in docs])),
        "count_source": "words",
    }
    if tokenizer and Path(tokenizer).is_file():
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(tokenizer)
            # Some exports pad to a fixed length (Qdrant's MiniLM: Fixed 128),
            # which libembedding ignores: it pads a batch to its longest text.
            tok.no_padding()
            out["avg_tokens_query"] = float(
                np.mean([len(e.ids) for e in tok.encode_batch(queries)])
            )
            out["avg_tokens_doc"] = float(np.mean([len(e.ids) for e in tok.encode_batch(docs)]))
            out["count_source"] = Path(tokenizer).parent.name
        except Exception as exc:  # noqa: BLE001 - report it, do not die over metadata
            out["token_error"] = repr(exc)
    return out


def summarize(lat_s: list[float], batch: int, elapsed: float) -> dict[str, float]:
    ms = [x * 1000.0 for x in lat_s]
    n = len(ms)
    return {
        "requests": n,
        "texts_s": n * batch / elapsed,
        "req_s": n / elapsed,
        "p50": bm.percentile(ms, 50.0),
        "p95": bm.percentile(ms, 95.0),
        "p99": bm.percentile(ms, 99.0),
        "max": max(ms),
    }


def run_threads(
    call: Callable[[list[str]], Any], clients: int, src: list[str], batch: int, dur: float
) -> tuple[list[float], float]:
    """C threads, closed loop, for ``dur`` seconds. Returns latencies and elapsed time."""
    lats: list[list[float]] = [[] for _ in range(clients)]
    stop = threading.Event()
    start = threading.Barrier(clients + 1)

    def worker(ix: int) -> None:
        rng = random.Random(ix * 7919 + batch)
        start.wait()
        while not stop.is_set():
            texts = [src[rng.randrange(len(src))] for _ in range(batch)]
            t = time.perf_counter()
            call(texts)
            lats[ix].append(time.perf_counter() - t)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(clients)]
    for th in threads:
        th.start()
    start.wait()
    t1 = time.perf_counter()
    time.sleep(dur)
    stop.set()
    for th in threads:
        th.join()
    return [x for per in lats for x in per], time.perf_counter() - t1


def run_async(router: Any, clients: int, src: list[str], batch: int, dur: float) -> tuple[list[float], float]:
    """C asyncio tasks on one event loop, closed loop, for ``dur`` seconds."""

    async def main() -> tuple[list[float], float]:
        lats: list[float] = []
        loop = asyncio.get_running_loop()
        t1 = time.perf_counter()
        end = loop.time() + dur

        async def client(ix: int) -> None:
            rng = random.Random(ix * 7919 + batch)
            while loop.time() < end:
                texts = [src[rng.randrange(len(src))] for _ in range(batch)]
                t = time.perf_counter()
                await router.aembed(texts)
                lats.append(time.perf_counter() - t)

        await asyncio.gather(*(client(i) for i in range(clients)))
        return lats, time.perf_counter() - t1

    return asyncio.run(main())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--sessions", type=int, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--clients", default="1,4,8,16")
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--duration", type=float, default=8.0, help="seconds per batch-1 cell (x2.5 for larger batches)")
    ap.add_argument("--warmup", type=float, default=1.5, help="seconds of untimed load before each cell")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json of the model, for real token counts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--emb", required=True, help=".npy file for the fidelity embeddings")
    a = ap.parse_args()

    clients = [int(x) for x in a.clients.split(",")]
    batches = [int(x) for x in a.batches.split(",")]
    if a.mode == "bare":
        if a.sessions != 1:
            ap.error("--mode bare needs --sessions 1")
        clients = [1]

    from libembedding import TextEmbedding, TextEmbeddingRouter

    kw: dict[str, Any] = {"provider": "cpu", "batch_size": 32, "offline": True, "show_download_progress": False}
    queries, docs = build_corpus(Path(a.corpus))
    fid = queries[:8] + docs[:8]

    t0 = time.perf_counter()
    sessions: list[Any] = []
    router: Any = None
    if a.mode in ("queue", "bare"):
        sessions = [TextEmbedding(a.model, threads=a.threads, **kw) for _ in range(a.sessions)]
    else:
        router = TextEmbeddingRouter(a.model, sessions=a.sessions, threads=a.threads, max_queue=256, **kw)
    load_s = time.perf_counter() - t0

    # Fidelity: the fixed set through the mode's own path, whole and one text per call.
    intra = 0.0
    if a.mode in ("queue", "bare"):
        per = [np.vstack([s.embed(fid), s.embed(fid[:1])]) for s in sessions]
        intra = max(float(np.abs(e - per[0]).max()) for e in per)
        emb = per[0]
    elif a.mode == "router":
        emb = np.vstack([router.embed(fid), router.embed(fid[:1])])
    else:

        async def fid_async() -> np.ndarray:
            return np.vstack([await router.aembed(fid), await router.aembed(fid[:1])])

        emb = asyncio.run(fid_async())
    np.save(a.emb, emb)

    pool: queue.Queue[Any] = queue.Queue()
    for s in sessions:
        pool.put(s)

    def queue_call(texts: list[str]) -> Any:
        s = pool.get()
        try:
            return s.embed(texts)
        finally:
            pool.put(s)

    call: Callable[[list[str]], Any]
    if a.mode == "bare":
        call = sessions[0].embed
    elif a.mode == "queue":
        call = queue_call
    else:
        call = router.embed

    cells = []
    for batch in batches:
        src = queries if batch == 1 else docs
        dur = a.duration * (1.0 if batch == 1 else 2.5)
        for c in clients:
            if a.mode == "async":
                run_async(router, c, src, batch, a.warmup)
                lat, el = run_async(router, c, src, batch, dur)
            else:
                run_threads(call, c, src, batch, a.warmup)
                lat, el = run_threads(call, c, src, batch, dur)
            cell = {"C": c, "B": batch, **summarize(lat, batch, el)}
            cells.append(cell)
            print(
                f"  {a.mode} {a.sessions}x{a.threads} B={batch} C={c}: "
                f"{cell['texts_s']:.0f} t/s p50={cell['p50']:.1f} p95={cell['p95']:.1f} p99={cell['p99']:.1f}",
                file=sys.stderr,
                flush=True,
            )

    if router is not None:
        router.close()
    for s in sessions:
        s.close()

    run = bm.RunParams(
        threads=a.threads,
        batch=batches,
        warmup=int(a.warmup * 1000),  # milliseconds of untimed load per cell
        iterations=1,
        format="onnx",
        quantization="fp32",
        dataset="benchmarks/corpus.txt (T32 queries and documents)",
    )
    results = {
        # machine.libembedding_version is the installed distribution's metadata,
        # which may differ from the library under test (LIBEMBEDDING_LIBRARY).
        "native_version": bm._cstr("lembed_version"),
        "model": a.model,
        "mode": a.mode,
        "sessions": a.sessions,
        "threads": a.threads,
        "clients": clients,
        "duration_s": a.duration,
        "load_s": load_s,
        "peak_rss_mb": bm.peak_rss_mb(),
        "intra_maxdiff": intra,
        **token_stats(a.tokenizer, queries, docs),
        "cells": cells,
    }
    report = bm.build_report(bm.collect_machine_metadata(), run, results, title="T32 concurrency")
    bm.write_json(report, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
