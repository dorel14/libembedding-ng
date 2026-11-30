"""A/B benchmark of the MaxSim kernels (portable, AVX2, AVX-512).

Usage (PowerShell, repo-root .venv):
    $env:LIBEMBEDDING_LIBRARY = "<path>\\libembedding.dll"
    python bench_maxsim_simd.py [rounds]

One process per (case, kernel) so nothing is shared between runs. The kernel is
capped with LIBEMBEDDING_MAXSIM_ISA=scalar|avx2|avx512 (read by the library on
its first call; never above what the CPU supports, so on a CPU without AVX-512
the "avx512" column repeats AVX2). Rounds interleave the three kernels. Inside a
child: separate warm-up, then 15 timed runs of lembed_maxsim_batch over 1000
documents (ragged zero-copy path), median docs/s; one numpy reference run (max
over q @ d.T per document) is timed in the same process. Prints medians over
the rounds with the min and max of the AVX-512/AVX2 ratio, and checks that the
three kernels return bit-identical scores. Separate processes on a laptop are
noisy (ratios swing by tens of percent between rounds): use many rounds.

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
        "maxsim": timed(lambda: maxsim_batch(q, (data, offs)), 5, 15),
        "numpy": timed(lambda: [(q @ d.T).max(1).sum() for d in docs], 0, 1),
        "digest": digest,
    }
    print(json.dumps(res))


KERNELS = ("scalar", "avx2", "avx512")


def run(dim: int, nd: int, kernel: str) -> dict:
    env = dict(os.environ)
    env.pop("LIBEMBEDDING_MAXSIM_SCALAR", None)
    # LIBEMBEDDING_MAXSIM_ISA caps the kernel; it never exceeds what the CPU has.
    env["LIBEMBEDDING_MAXSIM_ISA"] = kernel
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
    print("docs/s, median over rounds [min-max]; ratios are per-round medians")
    print(f"{'dim':>4}{'nd':>5}{'portable':>11}{'avx2':>11}{'avx512':>11}{'avx2/port':>10}{'avx512/avx2':>12}{'(min-max)':>14}  bit-identical")
    for dim, nd in CASES:
        res = {k: [] for k in KERNELS}
        digests = {k: set() for k in KERNELS}
        for _ in range(rounds):
            for k in KERNELS:  # interleaved: every round runs the three kernels back to back
                r = run(dim, nd, k)
                res[k].append(r["maxsim"])
                digests[k].add(r["digest"])
        r_avx2 = [a / p for a, p in zip(res["avx2"], res["scalar"])]
        r_512 = [z / a for z, a in zip(res["avx512"], res["avx2"])]
        same = len({d for s in digests.values() for d in s}) == 1
        print(
            f"{dim:>4}{nd:>5}{statistics.median(res['scalar']):>11.0f}{statistics.median(res['avx2']):>11.0f}"
            f"{statistics.median(res['avx512']):>11.0f}{statistics.median(r_avx2):>10.2f}"
            f"{statistics.median(r_512):>12.3f}  {min(r_512):.3f}-{max(r_512):.3f}  {same}"
        )


if __name__ == "__main__":
    main()
