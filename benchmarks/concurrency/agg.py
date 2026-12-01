"""Aggregate a T32 A/B campaign: Markdown tables and the RFC criteria.

Auteur: David Orel
SPDX-License-Identifier: MIT

Each metric is the median over rounds of the per-round value. The criteria are
those of the session-router RFC (A/B bench section), as restated on 2026-11-30
(see results.md):

* C1: router throughput >= 0.90 x queue, every cell, same sessions x threads
  (0.97 until 2026-11-30);
* C2: router p50 at C = 1 at most 0.3 ms above a bare ``TextEmbedding`` (1x4);
* C3: router p99 at C >= 8, batch 1, bge-small <= 3 x the cell's p95 and <= 150 ms;
* C4: ``aembed`` throughput against router (sync) at the same C, reported but
  not judged: it measures the documented cost of the event-loop-to-worker hop
  (it was ">= 0.95" until 2026-11-30);
* C5: the balanced (2x2) and indexing (4x1) presets gain over latency (1x4)
  at C >= 4, batch 1.

Usage::

    python agg.py results/2026-11-29 [--md results_tables.md] [--json results.json]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

METRICS = ("texts_s", "p50", "p95", "p99", "max")
C1_MIN_RATIO = 0.90
CFG_NAMES = {"1x4": "latency", "2x2": "balanced", "4x1": "indexing"}


def load(directory: Path) -> tuple[dict[tuple[str, str, str], list[dict[str, Any]]], dict[str, Any]]:
    runs: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    machine: dict[str, Any] = {}
    for f in sorted(directory.glob("*.json")):
        rep = json.loads(f.read_text(encoding="utf-8"))
        res = rep["results"]
        cfg = f"{res['sessions']}x{res['threads']}"
        runs[(res["model"], res["mode"], cfg)].append(res)
        machine = machine or rep["machine"]
    return runs, machine


def cell(runs: list[dict[str, Any]], b: int, c: int) -> dict[str, float] | None:
    vals = [x for r in runs for x in r["cells"] if x["B"] == b and x["C"] == c]
    if not vals:
        return None
    out = {m: st.median(v[m] for v in vals) for m in METRICS}
    ts = [v["texts_s"] for v in vals]
    out["texts_min"], out["texts_max"], out["rounds"] = min(ts), max(ts), len(vals)
    return out


def fidelity(directory: Path, model: str) -> float:
    tag = model.replace("/", "_")
    ref_files = sorted(directory.glob(f"{tag}_queue_1x4_r*.npy"))
    if not ref_files:
        return float("nan")
    ref = np.load(ref_files[0])
    return max(float(np.abs(np.load(f) - ref).max()) for f in directory.glob(f"{tag}_*.npy"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory")
    ap.add_argument("--md", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    d = Path(a.directory)
    runs, machine = load(d)
    if not runs:
        print(f"no results in {d}", file=sys.stderr)
        return 1
    models = sorted({k[0] for k in runs})
    native = sorted({r.get("native_version", "unknown") for v in runs.values() for r in v})
    lines: list[str] = []
    # pass is None for an informational line (C4).
    verdicts: list[tuple[str, bool | None, str]] = []
    summary: dict[str, Any] = {"machine": machine, "models": {}}

    def get(model: str, mode: str, cfg: str, b: int, c: int) -> dict[str, float] | None:
        return cell(runs.get((model, mode, cfg), []), b, c)

    lines.append(
        f"Machine: {machine.get('cpu_model')} ({machine.get('physical_cores')} physical cores), "
        f"{machine.get('os')}, ORT {machine.get('onnxruntime_version')}, native library "
        f"{', '.join(native)} (commit {machine.get('git_commit')}"
        f"{', dirty' if machine.get('git_dirty') else ''})."
    )
    for model in models:
        m_sum: dict[str, Any] = {"cells": {}}
        anyrun = next(r for k, v in runs.items() if k[0] == model for r in v)
        lines.append(f"\n## {model}\n")
        if "avg_tokens_query" in anyrun:
            # "token_source" in the 2026-11-29 files, renamed since: secret
            # scanners read a long value under a "token" key as a credential.
            source = anyrun.get("count_source", anyrun.get("token_source"))
            lines.append(
                f"Tokens per text (tokenizer `{source}`): queries "
                f"{anyrun['avg_tokens_query']:.1f}, documents {anyrun['avg_tokens_doc']:.1f}.\n"
            )
        for b in (1, 8):
            lines.append(f"\n### Batch {b}: texts/s median [min-max] and p50 / p95 / p99 (ms)\n")
            lines.append("| Config | Mode | C=1 | C=4 | C=8 | C=16 |")
            lines.append("|---|---|---|---|---|---|")
            for cfg in ("1x4", "2x2", "4x1"):
                for mode in ("bare", "queue", "router", "async"):
                    if (model, mode, cfg) not in runs:
                        continue
                    row = []
                    for c in (1, 4, 8, 16):
                        x = get(model, mode, cfg, b, c)
                        if x is None:
                            row.append("")
                            continue
                        m_sum["cells"][f"{mode}/{cfg}/B{b}/C{c}"] = x
                        row.append(
                            f"{x['texts_s']:.0f} [{x['texts_min']:.0f}-{x['texts_max']:.0f}] "
                            f"{x['p50']:.1f} / {x['p95']:.1f} / {x['p99']:.1f}"
                        )
                    lines.append(f"| {cfg} ({CFG_NAMES[cfg]}) | {mode} | " + " | ".join(row) + " |")
        lines.append("\n| Config | Mode | peak RSS (MB) | load (s) |")
        lines.append("|---|---|---|---|")
        for (mm, mode, cfg), rs in sorted(runs.items()):
            if mm == model:
                lines.append(
                    f"| {cfg} | {mode} | {st.median(r['peak_rss_mb'] for r in rs):.0f} | "
                    f"{st.median(r['load_s'] for r in rs):.2f} |"
                )
        fid = fidelity(d, model)
        m_sum["fidelity_max_abs_diff"] = fid
        lines.append(f"\nFidelity: max |diff| against queue 1x4 over every mode and config: {fid:.2e}.")
        summary["models"][model] = m_sum

        # C1 and C4
        worst1, worst4 = (9.0, ""), (9.0, "")
        for cfg in ("1x4", "2x2", "4x1"):
            for b in (1, 8):
                for c in (1, 4, 8, 16):
                    q, r_, y = (get(model, m, cfg, b, c) for m in ("queue", "router", "async"))
                    if q and r_:
                        ratio = r_["texts_s"] / q["texts_s"]
                        if ratio < worst1[0]:
                            worst1 = (ratio, f"{cfg} B={b} C={c}")
                    if r_ and y:
                        ratio = y["texts_s"] / r_["texts_s"]
                        if ratio < worst4[0]:
                            worst4 = (ratio, f"{cfg} B={b} C={c}")
        if worst1[1]:
            verdicts.append(
                (f"C1 {model}", worst1[0] >= C1_MIN_RATIO, f"min router/queue {worst1[0]:.3f} ({worst1[1]})")
            )
        if worst4[1]:
            verdicts.append((f"C4 {model}", None, f"min async/router {worst4[0]:.3f} ({worst4[1]})"))
        # C2
        for b in (1, 8):
            bare, rt = get(model, "bare", "1x4", b, 1), get(model, "router", "1x4", b, 1)
            if bare and rt:
                delta = rt["p50"] - bare["p50"]
                verdicts.append((f"C2 {model} B={b}", delta <= 0.3, f"router p50 - bare p50 = {delta:+.3f} ms"))
        # C3 (bge only, as the RFC states)
        if "bge" in model:
            for cfg in ("1x4", "2x2", "4x1"):
                for c in (8, 16):
                    x = get(model, "router", cfg, 1, c)
                    q = get(model, "queue", cfg, 1, c)
                    if x:
                        ok = x["p99"] <= 3 * x["p95"] and x["p99"] <= 150.0
                        qtxt = f"; queue p99 {q['p99']:.1f} ms" if q else ""
                        verdicts.append(
                            (f"C3 {model} {cfg} C={c}", ok,
                             f"p99 {x['p99']:.1f} ms, p95 {x['p95']:.1f} ms{qtxt}")
                        )  # fmt: skip
        # C5
        for cfg in ("2x2", "4x1"):
            gains = []
            for c in (4, 8, 16):
                base, x = get(model, "router", "1x4", 1, c), get(model, "router", cfg, 1, c)
                if base and x:
                    gains.append(x["texts_s"] / base["texts_s"] - 1)
            if gains:
                verdicts.append(
                    (f"C5 {model} {CFG_NAMES[cfg]}", min(gains) > 0,
                     "gain vs latency at C=4/8/16: " + ", ".join(f"{g:+.0%}" for g in gains))
                )  # fmt: skip

    lines.append("\n## RFC criteria\n")
    lines.append("| Criterion | Result | Figures |")
    lines.append("|---|---|---|")
    for name, ok, txt in verdicts:
        result = "info" if ok is None else ("pass" if ok else "FAIL")
        lines.append(f"| {name} | {result} | {txt} |")
    summary["criteria"] = [{"name": n, "pass": ok, "figures": t} for n, ok, t in verdicts]

    text = "\n".join(lines) + "\n"
    print(text)
    if a.md:
        Path(a.md).write_text(text, encoding="utf-8", newline="\n")
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
