"""T32 A/B campaign: queue vs router vs asyncio, one subprocess per configuration.

Auteur: David Orel
SPDX-License-Identifier: MIT

Rounds are interleaved (every configuration of round r before any of round
r + 1) and the mode order rotates from one round to the next, so a slow drift of
the machine does not favour one mode. A configuration whose JSON already exists
is skipped: re-running the same command resumes the campaign.

Usage::

    python run_ab.py --out results/2026-11-29 [--rounds 3] [--duration 8]
    python agg.py results/2026-11-29

To measure the source tree rather than an installed wheel, the library and the
Python sources are taken from the checkout by default (``--library``).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

# Hugging Face repo of the FP32 ONNX file of each model (model_registry.h:142
# and :178), whose tokenizer.json gives the real token counts.
MODELS = {
    "BAAI/bge-small-en-v1.5": "Xenova/bge-small-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2": "Qdrant/all-MiniLM-L6-v2-onnx",
}
# The three router presets at P = 4 physical cores: latency, balanced, indexing.
CONFIGS = [(1, 4), (2, 2), (4, 1)]
MODES = ["queue", "router", "async"]


def default_library() -> Path:
    if os.name == "nt":
        return REPO / "build" / "Release" / "libembedding.dll"
    return REPO / "build" / ("libembedding.dylib" if sys.platform == "darwin" else "libembedding.so")


def tokenizer_path(repo: str) -> Path:
    root = Path(os.environ.get("LIBEMBEDDING_CACHE_DIR", Path.home() / ".cache" / "libembedding"))
    return root / ("models--" + repo.replace("/", "-")) / "tokenizer.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory for the per-configuration JSON and NPY files")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--warmup", type=float, default=1.5)
    ap.add_argument("--clients", default="1,4,8,16")
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--library", default=str(default_library()))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    if a.library:
        if not Path(a.library).is_file():
            print(f"ERROR: library not found: {a.library}", file=sys.stderr)
            return 1
        env["LIBEMBEDDING_LIBRARY"] = a.library
        env["PYTHONPATH"] = str(REPO / "python" / "src")
    models = a.models.split(",")

    failed = 0
    for r in range(a.rounds):
        modes = MODES[r % len(MODES) :] + MODES[: r % len(MODES)]
        for model in models:
            tag = model.replace("/", "_")
            jobs = [(m, n, t) for (n, t) in CONFIGS for m in modes] + [("bare", 1, 4)]
            for mode, n, t in jobs:
                # Not Path.with_suffix: "bge-small-en-v1.5" already has a dot.
                stem = f"{tag}_{mode}_{n}x{t}_r{r}"
                out_json, out_npy = out / f"{stem}.json", out / f"{stem}.npy"
                if out_json.exists():
                    continue
                cmd = [
                    sys.executable, str(HERE / "bench_concurrency.py"),
                    "--model", model, "--mode", mode, "--sessions", str(n), "--threads", str(t),
                    "--clients", a.clients, "--batches", a.batches,
                    "--duration", str(a.duration), "--warmup", str(a.warmup),
                    "--corpus", str(REPO / "benchmarks" / "corpus.txt"),
                    "--tokenizer", str(tokenizer_path(MODELS.get(model, model))),
                    "--out", str(out_json), "--emb", str(out_npy),
                ]  # fmt: skip
                t0 = time.time()
                p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                print(f"round {r} {model} {mode} {n}x{t} rc={p.returncode} {time.time() - t0:.0f}s", flush=True)
                if p.returncode:
                    failed += 1
                    print(p.stderr[-2000:], flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
