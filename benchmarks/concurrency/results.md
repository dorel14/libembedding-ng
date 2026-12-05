# T32 A/B campaign: queue vs router vs asyncio (2026-11-29)

This campaign compares three ways to share N ONNX sessions between concurrent requests: a `queue.Queue` of sessions, `TextEmbeddingRouter`, and the router's asyncio API (`aembed`). The protocol and the RFC criteria are described in [README.md](README.md).

## Conditions

| Item | Value |
|---|---|
| Machine | Intel Core i7-1065G7 (4 physical cores, 8 logical), 16 GB, Windows 11 (10.0.26300), on mains power |
| Software | ONNX Runtime 1.31.0, libembedding 1.17.4 (`lembed_version()` of `build/Release/libembedding.dll`, commit 4df8835), Python 3.12.10 |
| Load | No build, IDE indexing or VM during the run. Only the Docker service was running |
| Campaign | 3 rounds, 60 processes, 2 h 20 min. Every process exited with code 0 |
| Data | Raw files: `results/2026-11-29/` (one JSON per process). Aggregate: `results_2026-11-29.json` (`agg.py --json`) |

`libembedding_version` in the machine metadata reads 1.13.0. That is the stale package metadata of the virtual environment. The library under test is `native_version`, 1.17.4.

The token counts that the raw files record for all-MiniLM-L6-v2 (128.0) are wrong. Qdrant's `tokenizer.json` pads to a fixed 128 tokens, and the harness counted the padding. libembedding ignores that setting and pads a batch to its longest text. The real means are 12.5 tokens per query and 87.3 per document, the same as bge-small, which shares the vocabulary. `bench_concurrency.py` now disables padding before counting.

## Results

Throughput is in texts/s, the median over 3 rounds. Latencies are p50 / p95 / p99 in ms. The full tables, with min-max per cell, are produced by `agg.py results/2026-11-29 --md`.

### Batch 1 (queries), bge-small-en-v1.5

| Config | Mode | C=1 | C=4 | C=8 | C=16 |
|---|---|---|---|---|---|
| 1x4 (latency) | bare | 154, 5.9 / 9.0 / 11.0 | | | |
| 1x4 (latency) | queue | 147, 6.1 / 9.6 / 14.3 | 159, 5.8 / 8.8 / 10.5 | 144, 6.5 / 9.4 / 14.9 | 153, 5.9 / 8.9 / **8024** |
| 1x4 (latency) | router | 149, 6.1 / 9.2 / 11.3 | 135, 28.8 / 36.8 / 39.6 | 141, 54.2 / 72.6 / 82.0 | 144, 107.8 / 128.2 / 162.7 |
| 1x4 (latency) | async | 141, 6.6 / 9.7 / 11.0 | 139, 26.5 / 37.3 / 40.9 | 145, 52.8 / 70.4 / 80.0 | 137, 110.2 / 151.3 / 169.0 |
| 2x2 (balanced) | queue | 138, 7.0 / 9.3 / 11.9 | 200, 9.3 / 14.3 / 17.5 | 201, 9.3 / 13.8 / 16.1 | 204, 9.2 / 13.8 / 43.6 |
| 2x2 (balanced) | router | 134, 7.1 / 10.1 / 12.2 | 182, 21.4 / 28.0 / 35.4 | 190, 41.2 / 52.0 / 57.1 | 189, 82.6 / 99.7 / 118.3 |
| 2x2 (balanced) | async | 130, 7.4 / 10.1 / 11.9 | 192, 19.8 / 27.2 / 30.4 | 194, 39.8 / 51.2 / 57.9 | 193, 80.0 / 101.7 / 117.4 |
| 4x1 (indexing) | queue | 110, 8.6 / 12.3 / 15.1 | 232, 16.2 / 23.7 / 27.2 | 239, 15.9 / 23.0 / 28.2 | 240, 16.0 / 23.1 / 28.0 |
| 4x1 (indexing) | router | 109, 8.7 / 12.6 / 14.7 | 241, 15.7 / 22.4 / 28.0 | 232, 33.8 / 43.2 / 47.9 | 228, 69.0 / 84.3 / 90.3 |
| 4x1 (indexing) | async | 109, 8.9 / 11.7 / 14.4 | 234, 16.4 / 23.6 / 27.0 | 222, 34.2 / 47.7 / 53.6 | 219, 70.7 / 91.1 / 99.2 |

### Batch 1 (queries), all-MiniLM-L6-v2

| Config | Mode | C=1 | C=4 | C=8 | C=16 |
|---|---|---|---|---|---|
| 1x4 (latency) | bare | 315, 3.0 / 4.3 / 5.0 | | | |
| 1x4 (latency) | queue | 313, 3.0 / 4.4 / 5.2 | 305, 3.0 / 4.7 / 5.4 | 314, 3.0 / 4.4 / 5.1 | 309, 3.0 / 4.5 / 5.5 |
| 1x4 (latency) | router | 311, 3.0 / 4.5 / 5.3 | 273, 14.0 / 18.3 / 21.7 | 271, 28.3 / 36.8 / 41.0 | 278, 55.5 / 70.1 / 81.5 |
| 1x4 (latency) | async | 268, 3.4 / 5.2 / 6.3 | 263, 14.2 / 20.0 / 22.5 | 259, 29.0 / 39.8 / 47.2 | 264, 57.3 / 77.8 / 87.0 |
| 2x2 (balanced) | queue | 264, 3.6 / 5.2 / 6.4 | 385, 4.8 / 7.2 / 8.4 | 399, 4.7 / 6.8 / 8.1 | 391, 4.8 / 7.2 / 8.6 |
| 2x2 (balanced) | router | 263, 3.6 / 5.2 / 6.3 | 355, 10.9 / 14.6 / 18.6 | 369, 21.1 / 26.7 / 30.8 | 364, 42.9 / 53.2 / 59.0 |
| 2x2 (balanced) | async | 241, 4.0 / 5.6 / 6.5 | 355, 10.8 / 14.5 / 16.5 | 356, 21.7 / 28.2 / 32.8 | 344, 44.8 / 58.4 / 64.9 |
| 4x1 (indexing) | queue | 219, 4.3 / 6.3 / 7.3 | 472, 8.1 / 11.6 / 13.7 | 448, 8.3 / 12.9 / 15.3 | 459, 8.2 / 12.4 / 14.5 |
| 4x1 (indexing) | router | 217, 4.3 / 6.3 / 7.1 | 470, 8.1 / 11.8 / 13.9 | 441, 17.8 / 23.3 / 26.3 | 438, 35.7 / 44.1 / 48.0 |
| 4x1 (indexing) | async | 206, 4.7 / 6.3 / 7.7 | 426, 8.8 / 13.0 / 15.1 | 423, 18.0 / 25.4 / 29.8 | 427, 36.3 / 47.3 / 51.5 |

### Batch 8 (documents), throughput in texts/s

| Config | Mode | bge C=1 | bge C=4 | bge C=16 | MiniLM C=1 | MiniLM C=4 | MiniLM C=16 |
|---|---|---|---|---|---|---|---|
| 1x4 (latency) | bare | 33 | | | 63 | | |
| 1x4 (latency) | queue | 32 | 33 | 33 | 66 | 64 | 64 |
| 1x4 (latency) | router | 32 | 31 | 33 | 65 | 63 | 64 |
| 2x2 (balanced) | router | 24 | 34 | 34 | 47 | 66 | 67 |
| 4x1 (indexing) | router | 16 | 35 | 35 | 32 | 69 | 69 |

At B = 8, the `queue` mode's p99 reaches 20 to 24 s from C = 4 or 8 on, in every configuration. The router's p99 stays within 1.1 x its p95 (for example 1x4, bge, C = 16: 3.79 / 4.14 / 4.16 s).

### Memory and load time (bge-small, router)

| Config | Peak RSS | Load |
|---|---|---|
| 1x4 | 247 MB | 0.42 s |
| 2x2 | 399 MB | 0.84 s |
| 4x1 | 723 MB | 1.37 s |

Fidelity: the maximum |diff| against `queue` 1x4 is 0 for both models, over every mode and configuration.

## RFC criteria

| Criterion | Verdict | Figures |
|---|---|---|
| C1: router >= 0.97 x queue (restated to 0.90 on 2026-11-30, see below) | **Fails** | Lowest ratio 0.847 (bge, 1x4, B=1, C=4) and 0.865 (MiniLM, 1x4, B=1, C=8). 2x2: 0.91 to 0.95. 4x1 and B=8: 0.94 to 1.04 |
| C2: router p50 at C=1 <= bare + 0.3 ms | Passes at B=1 | +0.17 ms (bge), +0.007 ms (MiniLM). At B=8, +6.9 ms (bge) and -4.2 ms (MiniLM) on a 120-240 ms request: noise, the bare spread is as wide |
| C3: p99 at C>=8, B=1, bge <= 3 x p95 and <= 150 ms | Passes in 5 cells out of 6 | 1x4 at C=16: p99 162.7 ms. p99/p95 is 1.27 there, so the 3 x rule holds; the 150 ms bound fails |
| C4: async >= 0.95 x router (informational since 2026-11-30) | Passes for bge (0.951), fails for MiniLM | MiniLM: 0.864 at 1x4 C=1, 0.906 at 4x1 C=4, 0.92 at 2x2 C=1 |
| C5: balanced and indexing beat latency at C>=4, B=1 | **Passes** | balanced +30 to +36 %, indexing +58 to +79 %, for both models |

### Reading the failures

**C1.** The `queue` throughput is the throughput of an unfair schedule. With one session, the thread that returns it to `queue.Queue` usually takes it again, so the same client is served over and over. Its p50 stays at the single-request time (5.8 ms at C=16), while the others wait up to 8 s (B=1) or 24 s (B=8). No request ever changes thread. The router serves requests in FIFO order and hands each one to a session worker. When every session is busy, that hand-off costs 1.1 ms per request for bge (6.3 to 7.4 ms) and 0.4 to 0.5 ms for MiniLM (3.3 to 3.7 ms). The cost disappears at C=1 (C2) and with 4 sessions. The source of this cost was a hypothesis on 2026-11-29: the worker thread may wake up late while the intra-op threads of ONNX Runtime spin on the 4 cores. The 2026-11-30 measurement rejects it (see the update below).

**C3, 1x4 at C=16.** With one session, a FIFO and 16 clients, a request waits for the 15 before it. The p50 alone is then 16 x 6.7 ms = 108 ms, so no fair scheduler can keep p99 under 150 ms there. The bound fits 2x2 and 4x1, which pass. The 1x4 preset is not meant for 16 concurrent clients (C5).

**C4.** `aembed` adds 0.3 to 0.5 ms per call: the hop from the event loop to a worker and back. On a 3 ms MiniLM query that is 10 to 15 %. On bge (6 ms) it stays within 5 %. At B=8 the differences are within the spread between rounds.

## Findings

1. **Fairness.** A `queue.Queue` of sessions starves clients: p99 of 8 s at B=1 and 20 to 24 s at B=8. The router keeps p99 within 1.3 x p95 in every cell. This is the reason to use it, and it costs 5 to 15 % of throughput when there are fewer sessions than clients.
2. **Presets for queries.** At C>=4, `balanced` (2x2) and `indexing` (4x1) beat `latency` (1x4) by 30 to 79 %. At C=1, `latency` is fastest: 154 texts/s against 109 for `indexing` (bge).
3. **Presets for document batches.** At B=8, throughput is the same in every configuration from C=4 on: bge 33 to 35 texts/s, MiniLM 63 to 69. At C=1, `latency` is twice as fast as `indexing`. For batches of documents, extra sessions add memory (723 MB against 247 MB) and no throughput: intra-op threads already fill the 4 cores.
4. **Fidelity.** The three paths give bit-identical vectors.

## Update 2026-11-30: hand-off measured, C1 and C4 restated

The C1 and C4 failures above left one question open: where do the 0.4 to 1.1 ms come from? This run measured it on the same machine. The machine was noisier than on 2026-11-29: bge `bare` at C=1 ran at 137 texts/s against 154, and the ranges were 10 to 20 % per cell. The raw data of this afternoon run is not versioned; the figures below are medians. The quiet-machine campaign of the same evening is versioned (see below).

The run tested three things:

- **The hand-off itself.** A timestamped trace of 1x4, B=1, C=4 splits the time between two embeds on one session. The router adds about 0.10 ms per request against `queue`. Almost all of it is the thread wake-up between `Future.set_result` and the return of `fut.result()` (0.10 to 0.11 ms). That is 1.3 % of a bge request and 2.7 % of a MiniLM one. With a fake session that does native work and no ONNX Runtime, the hand-off cannot be told apart from noise.
- **The embed time.** It is the same through the router and through `queue`: 7.62 against 7.53 ms (bge), 3.80 against 3.68 ms (MiniLM). Running every embed on one pinned worker thread changes nothing.
- **ONNX Runtime spinning** (`session.intra_op.allow_spinning=0`, in a build that was never committed). Throughput drops by 12 to 20 % at every C, and by 10 to 23 % at C=1. The router/queue ratio rises by 3 to 5 points only because `queue` loses more. The vectors stay bit-identical. Spinning stays on.

In this run router/queue was 0.93 to 1.02 in the C1 cells (1x4, B=1, C=4 and 16), against 0.847 and 0.865 on 2026-11-29. The gap of 0.4 to 1.1 ms did not reproduce. Its source on 2026-11-29 is not known: the state of the machine that day is a hypothesis, not a measurement. `aembed`/router was still 0.89 to 0.93 at C=16, which is the hop from the event loop to a worker.

Decision (David, 2026-11-30): no code change. The criteria are restated:

| Criterion | Before | Now | Why |
|---|---|---|---|
| C1 | router >= 0.97 x queue | router >= 0.90 x queue | The measured hand-off costs 1 to 3 %. A per-cell spread of 10 to 20 % needs a margin. The rest is the price of FIFO fairness: `queue` has a p99 of 8 s |
| C4 | async >= 0.95 x router | reported, not judged | The ratio measures the event-loop-to-worker hop (0.3 to 0.5 ms per call). That cost is inherent to `aembed` and is now documented |

Under the new C1, the 2026-11-29 campaign still fails in two cells: bge 1x4 C=4 (0.847) and MiniLM 1x4 C=8 (0.865). The 2026-11-30 run did not reproduce them. A new campaign on a quiet machine, with 5 rounds or more, would settle it. The evening campaign below did that.

## Update 2026-11-30 evening: quiet-machine campaign

The campaign that the previous update asked for ran the same evening, from 20:00 to 20:49 on 2026-11-30, with nothing else running on the machine. It used the harness of this directory (`run_ab.py`) with 5 rounds, B=1, C=4, 8 and 16, the three presets and the two models, in 100 processes (each process runs one mode and one configuration, so one round is 20 processes). The `bare` mode ran at C=1. The B=8 cells were not part of it. The machine is the same i7-1065G7 as before (4 physical cores, ORT 1.31.0, native library 1.17.4).

| Item | Value |
|---|---|
| Raw data | `results/2026-11-30/` (one JSON per process, 100 files). The tables below come from `agg.py results/2026-11-30` |
| Key name | These files already use `count_source`, the name that replaced `token_source` in #150 (a GitGuardian false positive), so no key had to be renamed in this copy |
| Checkout | The harness ran from the working copy while documentation-only merges landed on it. The `git_commit` field therefore changes from `ea6b1e4` (rounds 0 to 2) to `ea8b5ff` (round 4), with one file at `31a4fd7`. None of these commits touches the library, `bench_concurrency.py` or `run_ab.py`. The values are kept as recorded |
| Not versioned | The `.npy` files of the 16-text fidelity set. Every JSON records `intra_maxdiff` 0.0, and the comparison against `queue` 1x4 over every mode and configuration gave a maximum difference of 0 (`0.00e+00`) for both models |

**C1 passes for both models.** The table gives router / queue as the ratio of the median throughput over the 5 rounds, which is what `agg.py` judges.

| Model | Preset | C=4 | C=8 | C=16 |
|---|---|---|---|---|
| bge-small | 1x4 | 0.944 | 0.985 | 0.964 |
| bge-small | 2x2 | 0.978 | 0.953 | 1.050 |
| bge-small | 4x1 | 0.978 | 0.938 | 0.955 |
| MiniLM | 1x4 | 0.912 | 0.929 | 0.936 |
| MiniLM | 2x2 | 0.930 | 0.947 | 0.978 |
| MiniLM | 4x1 | 0.980 | 0.956 | 0.976 |

The minimum is 0.912 (MiniLM, 1x4, C=4) and, for bge-small, 0.938 (4x1, C=8). The two cells that failed on 2026-11-29 do not reproduce: bge 1x4 C=4 is 0.944 (it was 0.847) and MiniLM 1x4 C=8 is 0.929 (it was 0.865). This closes the open C1 point. The 2026-11-29 values were most likely an effect of a noisier machine, but that remains an inference: nothing in the data proves it.

The margins are thin and single rounds are noisy. Taken one round at a time, 5 of the 45 router/queue ratios of bge-small and 6 of the 45 of MiniLM fall below 0.90. The lowest are 0.863 for bge-small (4x1, C=8, round 0) and 0.731 for MiniLM (1x4, C=4, round 3). The 0.731 round is an outlier: the router ran at 197 texts/s in that round against 270 for `queue`, while the other four rounds of that cell give 0.902 to 0.920. The criterion uses the median over rounds, so it passes, but a campaign of 3 rounds would have been exposed to such a round. The other criteria of this run:

| Criterion | Result | Figures |
|---|---|---|
| C3 (bge, B=1, C>=8) | 5 cells out of 6, as on 2026-11-29 | 1x4 at C=16: p99 187.2 ms against p95 161.3 ms, so the 3 x p95 rule holds and the 150 ms bound fails (one session, 16 clients, p50 113 ms). 2x2 and 4x1 pass |
| C4 (informational) | Minimum async/router 0.912 (bge, 2x2, C=8) and 0.892 (MiniLM, 2x2, C=16) | The event-loop hop stays in the range seen before |
| C5 | Passes | balanced +35 %, +37 %, +35 % (bge) and +29 %, +40 %, +30 % (MiniLM) at C=4, 8, 16. indexing +62 %, +58 %, +59 % (bge) and +66 %, +64 %, +57 % (MiniLM) |
| Fidelity | Maximum difference 0 | Bit-identical vectors in every mode and configuration, for both models |

The `queue` mode again shows the unfair schedule: its median p99 reaches 8.0 s for bge-small at 1x4, C=16, and 0.9 s at 2x2, C=16.

## Open points

- Only one machine was measured: 4 cores, Windows, x86-64.
- The quiet-machine campaign covered B=1 only. The B=8 cells and C=1 for the router still rest on the 2026-11-29 and afternoon 2026-11-30 runs.
