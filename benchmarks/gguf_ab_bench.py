"""One-process GGUF throughput probe for A/B comparisons of two builds (T44).

Auteur: David Orel
SPDX-License-Identifier: MIT

Measures one model on one build in one process and prints a single JSON line.
The caller picks the build with ``LIBEMBEDDING_LIBRARY`` and drives the
interleaving (see the T44 pull request runbook): the peak RSS of a process is a
high-water mark, and a library loaded once cannot be unloaded, so every
measurement is its own process.

Kinds:

* ``dense``  : ``TextEmbedding(<gguf>).embed(texts)``
* ``rerank`` : ``Reranker(<gguf>).rerank(query, documents)``
* ``sparse`` : ``SparseTextEmbedding(<gguf>).embed(texts)``

The warmup runs first and is not timed. The reported figure is the median of
``--passes`` timed passes, in documents per second.

Usage::

    $env:LIBEMBEDDING_LIBRARY = "<path>\\libembedding.dll"
    python benchmarks/gguf_ab_bench.py --kind dense --model <file.gguf>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "datas" / "customers_sample.txt"


def load_texts(count: int) -> list[str]:
    lines = [ln.strip() for ln in DATA.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise SystemExit(f"empty corpus: {DATA}")
    return [lines[i % len(lines)] for i in range(count)]


def peak_rss_mb() -> float:
    """Peak working set of this process in MB (0.0 when psutil is missing)."""
    try:
        import psutil
    except ImportError:
        return 0.0
    info = psutil.Process().memory_info()
    return round(getattr(info, "peak_wset", info.rss) / (1024 * 1024), 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", choices=("dense", "rerank", "sparse"), required=True)
    ap.add_argument("--model", required=True, help="path to a .gguf file")
    ap.add_argument("--texts", type=int, default=256, help="documents per pass")
    ap.add_argument("--warmup", type=int, default=32, help="documents in the warmup")
    ap.add_argument("--passes", type=int, default=3, help="timed passes (median kept)")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = library default")
    ap.add_argument("--threads", type=int, default=0, help="0 = library default")
    args = ap.parse_args()

    import libembedding
    from libembedding import _binding

    texts = load_texts(args.texts)
    warm = texts[: args.warmup]
    kw: dict = {"threads": args.threads, "offline": True, "show_download_progress": False}
    run_kw: dict = {}
    if args.batch_size:
        run_kw["batch_size"] = args.batch_size

    t_load = time.perf_counter()
    if args.kind == "dense":
        model = libembedding.TextEmbedding(args.model, **kw)

        def run(batch: list[str]) -> None:
            model.embed(batch, **run_kw)

    elif args.kind == "sparse":
        model = libembedding.SparseTextEmbedding(args.model, **kw)

        def run(batch: list[str]) -> None:
            model.embed(batch, **run_kw)

    else:
        model = libembedding.Reranker(args.model, backend="llamacpp", **kw)
        query = "customer located in a European country"

        def run(batch: list[str]) -> None:
            model.rerank(query, batch, **run_kw)

    load_ms = (time.perf_counter() - t_load) * 1000.0

    run(warm)
    rates = []
    for _ in range(args.passes):
        t0 = time.perf_counter()
        run(texts)
        rates.append(len(texts) / (time.perf_counter() - t0))

    print(
        json.dumps(
            {
                "kind": args.kind,
                "model": Path(args.model).name,
                "library": str(getattr(_binding, "_lib_path", "")),
                "docs_per_s": round(statistics.median(rates), 2),
                "passes": [round(r, 2) for r in rates],
                "load_ms": round(load_ms, 1),
                "peak_rss_mb": peak_rss_mb(),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
