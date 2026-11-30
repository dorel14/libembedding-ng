# Concurrency benchmark (T32)

This benchmark measures throughput and latency of dense text embedding under concurrent requests. A typical case is a FastAPI server that receives single queries and small batches. It compares three ways to share N ONNX sessions of T intra-op threads:

- a hand-written `queue.Queue` of sessions;
- `TextEmbeddingRouter`;
- its asyncio API.

The measurements decide two things: the router presets, and whether a session pool needs a C API (it does not, see `results_2026-11-24_t32.json`).

| File | Role |
|---|---|
| `bench_concurrency.py` | Worker. Runs one configuration (model, mode, sessions x threads) per process and writes one JSON and one NPY file |
| `run_ab.py` | Campaign. Interleaves rounds, rotates the mode order, one subprocess per configuration, and resumes when re-run |
| `agg.py` | Report. Produces Markdown tables (median over rounds) and checks the session-router RFC criteria |
| `results_2026-11-24_t32.json` | Raw data of the first T32 run (prototype, `queue` mode only) |
| `results.md` | Conditions, tables and verdicts of the A/B campaign |

## Modes

| Mode | What one request does |
|---|---|
| `queue` | `pool.get()`, then `TextEmbedding.embed(texts)`, then `pool.put()` (the T32 prototype) |
| `router` | `TextEmbeddingRouter.embed(texts)`, called from C threads |
| `async` | `await TextEmbeddingRouter.aembed(texts)`, called from C asyncio tasks on one event loop |
| `bare` | One `TextEmbedding.embed(texts)` and nothing else, at C = 1. This is the reference for the router's overhead |

## Protocol

| Item | Value |
|---|---|
| Configurations | 1x4, 2x2 and 4x1 sessions x threads: the `latency`, `balanced` and `indexing` presets at 4 physical cores |
| Clients | C = 1, 4, 8, 16, closed loop. A request's latency includes the wait for a session |
| Batch | B = 1 (queries, 9 words) and B = 8 (documents of 4 to 7 corpus lines) |
| Duration | 1.5 s warm-up per cell, untimed. Then 8 s timed per B = 1 cell and 20 s per B = 8 cell |
| Rounds | 3. Rounds are interleaved, and the mode order rotates from one round to the next. The median over rounds is reported |
| Models | `BAAI/bge-small-en-v1.5` and `sentence-transformers/all-MiniLM-L6-v2`, FP32 ONNX |
| Tokens | Counted with each model's `tokenizer.json`, special tokens included |
| Fidelity | Max \|diff\| of a fixed set of 16 texts against `queue` 1x4, over every mode and configuration |
| Metadata | `benchmarks/_benchmeta.py`: CPU, cores, OS, ORT, git commit, peak RSS per process, and `native_version` (`lembed_version()` of the library under test) |

### RFC criteria checked by `agg.py`

| Criterion | Threshold |
|---|---|
| C1 | Router throughput is at least 0.90 x `queue` in every cell (0.97 until 2026-11-30) |
| C2 | Router p50 at C = 1 is at most 0.3 ms above `bare` |
| C3 | Router p99 at C >= 8, B = 1, bge-small, is at most 3 x the cell's p95 and at most 150 ms |
| C4 | Informational: `aembed` throughput against router (sync) at the same C. It shows the cost of the event-loop-to-worker hop (it was a 0.95 threshold until 2026-11-30) |

The thresholds of C1 and C4 were restated on 2026-11-30, after the hand-off cost was measured. The reasons are in `results.md`.
| C5 | `balanced` and `indexing` beat `latency` at C >= 4, B = 1 |

## Reproduce

Run this on a quiet machine (no build, no IDE indexing, no container). Every model must already be in the libembedding cache. The library is taken from the checkout: `build/Release/libembedding.dll` on Windows, or the path given with `--library`.

```powershell
cmake --build build --config Release --target libembedding
.\.venv\Scripts\python benchmarks\concurrency\run_ab.py --out benchmarks\concurrency\results\<date>
.\.venv\Scripts\python benchmarks\concurrency\agg.py benchmarks\concurrency\results\<date> --md results_tables.md --json results_<date>.json
```

A full campaign is 60 processes of about 140 s each, so about 2 h 20 min. For a quick end-to-end check, use `--rounds 1 --duration 1 --warmup 0.3`.

## Limits

- The figures depend on the machine, and the presets were calibrated at 4 physical cores. P != 4 and ARM are not measured.
- Only the ONNX backend is measured. The GGUF presets (1 thread per session) are a separate decision (D8 of the RFC).
