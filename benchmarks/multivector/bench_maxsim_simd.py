"""A/B benchmark of the MaxSim kernels (portable vs runtime-dispatched AVX2).

Usage (PowerShell, repo-root .venv):
    $env:LIBEMBEDDING_LIBRARY = "<path>\\libembedding.dll"
    python bench_maxsim_simd.py [rounds]

One process per (case, kernel) so nothing is shared between runs. The portable
kernel is forced with LIBEMBEDDING_MAXSIM_SCALAR=1 (read by the library on its
first call); the other child lets the library choose (AVX2 when the CPU and the
OS support it). Rounds interleave the two kernels. Inside a child: separate
warm-up, then 7 timed runs of lembed_maxsim_batch over 1000 documents (ragged
zero-copy path), median docs/s; a numpy reference (max over q @ d.T per
document) is timed in the same process. Prints medians over the rounds with the
min and max, and checks that both kernels return bit-identical scores.

Workload: nq = 32 query vectors, dim in (96, 128), documents of 30 and 234
rows, 1000 documents, random L2-normalised float32.

Auteur: David Orel
Version: 1.17.0

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

CHILD = "--child"
NQ, NDOCS = 32, 1000
CASES = [(96, 30), (96, 234), (128, 30), (128, 234)]


def child(dim: int, nd: int) -> None:
    import numpy as np

    from libembedding.similarity import maxsim_batch

    rng = np.random.default_rng(7)

    def unit(shape: tuple[int, int]) -> np.ndarray:
        x = rng.standard_normal(shape).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    q = unit((NQ, dim))
    data = unit((NDOCS * nd, dim))
    offs = (np.arange(NDOCS + 1, dtype=np.int64)) * nd
    docs = [data[i * nd : (i + 1) * nd] for i in range(NDOCS)]

    def timed(fn, warm: int, runs: int) -> float:
        for _ in range(warm):
            fn()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return NDOCS / statistics.median(ts)

    scores = maxsim_batch(q, (data, offs))
    digest = hashlib.sha256(scores.tobytes()).hexdigest()[:16]
    res = {
        "maxsim": timed(lambda: maxsim_batch(q, (data, offs)), 3, 7),
        "numpy": timed(lambda: [(q @ d.T).max(1).sum() for d in docs], 1, 5),
        "digest": digest,
    }
    print(json.dumps(res))


def run(dim: int, nd: int, scalar: bool) -> dict:
    env = dict(os.environ)
    env.pop("LIBEMBEDDING_MAXSIM_SCALAR", None)
    if scalar:
        env["LIBEMBEDDING_MAXSIM_SCALAR"] = "1"
    out = subprocess.run(
        [sys.executable, __file__, CHILD, str(dim), str(nd)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == CHILD:
        child(int(sys.argv[2]), int(sys.argv[3]))
        return
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    print(f"nq={NQ}, {NDOCS} docs, {rounds} rounds, LIBEMBEDDING_LIBRARY={os.environ.get('LIBEMBEDDING_LIBRARY')}")
    print(f"{'dim':>4}{'nd':>5}{'portable':>11}{'avx2':>11}{'speedup':>9}{'(min-max)':>14}{'numpy':>10}{'avx2/np':>9}  bit-identical")
    for dim, nd in CASES:
        port, avx, ratios, nump = [], [], [], []
        same = True
        for _ in range(rounds):
            a = run(dim, nd, True)
            b = run(dim, nd, False)
            port.append(a["maxsim"])
            avx.append(b["maxsim"])
            nump.append(b["numpy"])
            ratios.append(b["maxsim"] / a["maxsim"])
            same = same and a["digest"] == b["digest"]
        np_med = statistics.median(nump)
        mp, ma = statistics.median(port), statistics.median(avx)
        print(
            f"{dim:>4}{nd:>5}{mp:>11.0f}{ma:>11.0f}{statistics.median(ratios):>9.2f}"
            f"  {min(ratios):.2f}-{max(ratios):.2f}{np_med:>10.0f}{ma / np_med:>9.2f}  {same}"
        )


if __name__ == "__main__":
    main()
