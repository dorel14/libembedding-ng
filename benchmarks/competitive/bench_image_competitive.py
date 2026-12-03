"""Competitive image throughput: libembedding vs FastEmbed.

Auteur: David Orel
Version: 1.18.0
SPDX-License-Identifier: MIT

Same protocol and code style as ``bench_reranker_competitive.py`` (one subprocess per
cell, warm-up apart from the timed passes, rounds interleaved with the library order
rotated, peak RSS per process, load time, fidelity between libraries).

Corpus: ``--images`` JPEG photos of mixed sizes (640x480 up to 2592x1944, landscape and
portrait), generated deterministically from the two photographs shipped with
scikit-learn (random crops, flips, resampling, mild sensor noise, JPEG quality 90).
It lives outside the repository, in ``~/.cache/libembedding/datasets/image-bench``;
nothing is committed. A second set of PNG files (lossless, same pixels for both
libraries) isolates the decoder from the preprocessing in the fidelity check.

Both libraries run from file paths (decode + preprocess + ORT run), and both load the
*same* ``model.onnx``: the libembedding cache copy is hard-linked into a scratch
directory next to the model's ``preprocessor_config.json`` (which FastEmbed requires
and the libembedding cache does not hold), then passed through ``specific_model_path``.
One call embeds ``batch`` images; throughput is images/s over the 32-image corpus.

Usage (the venv needs fastembed, scikit-learn, pillow, scipy, psutil, numpy)::

    python bench_image_competitive.py prepare                  # corpus + FastEmbed model dirs
    python bench_image_competitive.py full   [--out results_image.json] [options]
    python bench_image_competitive.py report [--json ...] [--md ...]
    python bench_image_competitive.py smoke  [--models ...]
    python bench_image_competitive.py worker --kind perf --lib L --model M --batch B --threads T

``full`` rewrites the JSON after each cell and skips the cells already present.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _benchmeta as bm

HERE = Path(__file__).resolve().parent
LE_CACHE = Path.home() / ".cache" / "libembedding"
BENCH_ROOT = LE_CACHE / "datasets" / "image-bench"
CORPUS = BENCH_ROOT / "corpus"
FE_MODELS = BENCH_ROOT / "fastembed-models"

SEED = 20261203
N_IMAGES = 32
N_PNG = 8
JPEG_QUALITY = 90
NOISE_SIGMA = 4.0
SIZES = [(640, 480), (800, 600), (1024, 768), (480, 640), (1280, 960), (1920, 1080),
         (1080, 1920), (2592, 1944)]
WARMUP_IMAGES = 4
RUNS = 3
HEADLINE_BATCH = 32
REFERENCE_LIB = "fastembed"

# model key -> label, registry name for libembedding, FastEmbed name, cache dir name.
MODELS: dict[str, dict] = {
    "clip-b32": {
        "label": "clip-ViT-B-32-vision", "libembedding": "Qdrant/clip-ViT-B-32-vision",
        "fastembed": "Qdrant/clip-ViT-B-32-vision", "dir": "models--Qdrant-clip-ViT-B-32-vision",
        "repo": "Qdrant/clip-ViT-B-32-vision",
    },
    "resnet50": {
        "label": "resnet50-onnx", "libembedding": "Qdrant/resnet50-onnx",
        "fastembed": "Qdrant/resnet50-onnx", "dir": "models--Qdrant-resnet50-onnx",
        "repo": "Qdrant/resnet50-onnx",
    },
    "unicom-b32": {
        "label": "Unicom-ViT-B-32", "libembedding": "Qdrant/Unicom-ViT-B-32",
        "fastembed": "Qdrant/Unicom-ViT-B-32", "dir": "models--Qdrant-Unicom-ViT-B-32",
        "repo": "Qdrant/Unicom-ViT-B-32",
    },
    "unicom-b16": {
        "label": "Unicom-ViT-B-16", "libembedding": "Qdrant/Unicom-ViT-B-16",
        "fastembed": "Qdrant/Unicom-ViT-B-16", "dir": "models--Qdrant-Unicom-ViT-B-16",
        "repo": "Qdrant/Unicom-ViT-B-16",
    },
}
LIB_ORDER = ["libembedding", "fastembed"]
LIB_LABEL = {"libembedding": "libembedding (ONNX FP32)", "fastembed": "FastEmbed (same file)"}
BATCHES = [1, 8, 32]
THREADS = [0, 4]


# --------------------------------------------------------------------------
# Corpus and model directories
# --------------------------------------------------------------------------


def build_corpus() -> None:
    """Write the JPEG and PNG corpus if it is missing (deterministic: fixed seed)."""
    import numpy as np
    from PIL import Image
    from sklearn.datasets import load_sample_images

    if len(list(CORPUS.glob("photo_*.jpg"))) >= N_IMAGES and len(list(CORPUS.glob("photo_*.png"))) >= N_PNG:
        return
    CORPUS.mkdir(parents=True, exist_ok=True)
    sources = [Image.fromarray(a) for a in load_sample_images().images]
    rng = np.random.RandomState(SEED)
    for i in range(N_IMAGES):
        w, h = SIZES[i % len(SIZES)]
        src = sources[i % len(sources)]
        sw, sh = src.size
        aspect = w / h
        max_w = min(sw, sh * aspect)
        cw = max_w * rng.uniform(0.55, 1.0)
        ch = cw / aspect
        x0 = rng.uniform(0, sw - cw)
        y0 = rng.uniform(0, sh - ch)
        crop = src.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch)))
        if rng.rand() < 0.5:
            crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
        crop = crop.resize((w, h), Image.LANCZOS)
        arr = np.asarray(crop, dtype=np.float32) + rng.normal(0.0, NOISE_SIGMA, (h, w, 3))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        img.save(CORPUS / f"photo_{i:03d}.jpg", quality=JPEG_QUALITY)
    for i in range(N_PNG):
        with Image.open(CORPUS / f"photo_{i:03d}.jpg") as im:
            png = im.convert("RGB")
            png.thumbnail((800, 800), Image.LANCZOS)
            png.save(CORPUS / f"photo_{i:03d}.png")


def corpus_paths(kind: str = "jpg") -> list[str]:
    n = N_IMAGES if kind == "jpg" else N_PNG
    return [str(CORPUS / f"photo_{i:03d}.{kind}") for i in range(n)]


def corpus_stats() -> dict:
    from PIL import Image

    pix, sizes = [], []
    for p in corpus_paths("jpg"):
        with Image.open(p) as im:
            pix.append(im.size[0] * im.size[1])
        sizes.append(os.path.getsize(p))
    return {
        "n_images": len(pix), "mpix_min": min(pix) / 1e6, "mpix_mean": statistics.fmean(pix) / 1e6,
        "mpix_max": max(pix) / 1e6, "jpeg_kb_mean": statistics.fmean(sizes) / 1024,
        "jpeg_mb_total": sum(sizes) / 1024 / 1024, "n_png": N_PNG, "jpeg_quality": JPEG_QUALITY,
        "noise_sigma": NOISE_SIGMA, "seed": SEED,
    }


def prepare_models() -> None:
    """FastEmbed model dirs: hard link of the libembedding model.onnx + preprocessor_config.json."""
    from huggingface_hub import hf_hub_download

    for m in MODELS.values():
        dest = FE_MODELS / m["dir"]
        dest.mkdir(parents=True, exist_ok=True)
        src = LE_CACHE / m["dir"] / "model.onnx"
        if not (dest / "model.onnx").exists():
            try:
                os.link(src, dest / "model.onnx")
            except OSError:
                shutil.copyfile(src, dest / "model.onnx")
        if not (dest / "preprocessor_config.json").exists():
            p = hf_hub_download(m["repo"], "preprocessor_config.json", cache_dir=str(BENCH_ROOT / "hf"))
            shutil.copyfile(p, dest / "preprocessor_config.json")


# --------------------------------------------------------------------------
# Loaders: one callable (paths, batch) -> ndarray (n, dim)
# --------------------------------------------------------------------------


def load_embedder(lib: str, model: str, batch: int, threads: int):
    import numpy as np

    spec = MODELS[model][lib]
    if lib == "libembedding":
        from libembedding import ImageEmbedding

        m = ImageEmbedding(spec, threads=threads, batch_size=batch, offline=True,
                           show_download_progress=False)
        return lambda paths, bs: m.embed_files(paths, batch_size=bs)
    if lib == "fastembed":
        from fastembed import ImageEmbedding as FastEmbedImage

        fe = FastEmbedImage(
            spec, threads=threads if threads > 0 else None,
            specific_model_path=str(FE_MODELS / MODELS[model]["dir"]),
        )
        return lambda paths, bs: np.asarray(list(fe.embed(paths, batch_size=bs)), dtype=np.float32)
    raise SystemExit(f"unknown library: {lib}")


def thread_facts() -> dict:
    facts: dict = {}
    with contextlib.suppress(Exception):
        import psutil

        facts["process_threads"] = psutil.Process().num_threads()
    return facts


# --------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------


def worker_perf(args) -> int:
    paths = corpus_paths("jpg")
    run, load_ms = bm.timed_load(lambda: load_embedder(args.lib, args.model, args.batch, args.threads))
    run(paths[: args.warmup], args.batch)
    samples, calls_ms = [], []
    for _ in range(args.runs):
        start = time.perf_counter()
        for i in range(0, len(paths), args.batch):
            t0 = time.perf_counter()
            run(paths[i: i + args.batch], args.batch)
            calls_ms.append((time.perf_counter() - t0) * 1000.0)
        samples.append(len(paths) / (time.perf_counter() - start))
    lat = bm.summarize_latencies(calls_ms)
    out = {
        "images_per_s": statistics.median(samples), "samples": samples, "load_ms": load_ms,
        "peak_rss_mb": bm.peak_rss_mb(), "n_images": len(paths),
        "call_p50_ms": lat.get("p50_ms"), "call_p95_ms": lat.get("p95_ms"), **thread_facts(),
    }
    print("RESULT " + json.dumps(out))
    return 0


def worker_quality(args) -> int:
    """Embed the JPEG and the PNG sets once; save them for the aggregator."""
    import numpy as np

    run = load_embedder(args.lib, args.model, 8, 0)
    jpg = run(corpus_paths("jpg"), 8)
    png = run(corpus_paths("png"), 8)
    np.savez(args.out, jpg=jpg, png=png)
    print("RESULT " + json.dumps({"shape": list(jpg.shape)}))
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
            libs = list(LIB_ORDER)
            shift = rnd % len(libs)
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
    for name in ("libembedding", "fastembed", "onnxruntime", "numpy", "PIL"):
        with contextlib.suppress(Exception):
            if name == "libembedding":
                import libembedding

                v[name] = getattr(libembedding, "__version__", "?")
            else:
                v[name] = __import__(name).__version__
    return v


def _cosines(a, b):
    import numpy as np

    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def fidelity(args, data: dict, out: Path, scratch: Path) -> None:
    """Per-image cosine between libembedding and FastEmbed, on the JPEG and PNG sets."""
    import numpy as np

    qual = data.setdefault("fidelity", {})
    for mname in args.models.split(",") if args.models else list(MODELS):
        vecs, result = {}, qual.setdefault(mname, {})
        for lib in LIB_ORDER:
            path = scratch / f"fid_{mname}_{lib}.npz"
            res = run_worker(["--kind", "quality", "--lib", lib, "--model", mname, "--out", str(path)],
                             args.timeout)
            if res["status"] == "ok":
                vecs[lib] = np.load(path)
            else:
                result[lib] = res
        if len(vecs) == len(LIB_ORDER):
            for kind in ("jpg", "png"):
                cos = _cosines(vecs["libembedding"][kind], vecs[REFERENCE_LIB][kind])
                result[kind] = {
                    "status": "ok", "n": len(cos), "cos_mean": float(cos.mean()),
                    "cos_min": float(cos.min()), "cos_below_0.999": int((cos < 0.999).sum()),
                    "cos_per_image": [float(x) for x in cos],
                }
        save_json(data, out)
        print(f"fidelity {mname}: " + json.dumps(
            {k: {kk: vv for kk, vv in v.items() if kk != "cos_per_image"} for k, v in result.items()}
        ), flush=True)


def cmd_prepare(args) -> int:
    build_corpus()
    prepare_models()
    print(json.dumps(corpus_stats()))
    return 0


def cmd_full(args) -> int:
    import tempfile

    build_corpus()
    prepare_models()
    out = Path(args.out)
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data.setdefault("cells", {})
    data["machine"] = bm.collect_machine_metadata()
    data["protocol"] = {
        "warmup_images": args.warmup, "runs": args.runs, "rounds": args.rounds,
        "grid_rounds": args.grid_rounds, "headline_batch": HEADLINE_BATCH,
    }
    data["versions"] = lib_versions()
    data["corpus"] = corpus_stats()
    cells = plan_cells(args)
    todo = [c for c in cells if cell_id(c) not in data["cells"]
            or (args.retry_errors and data["cells"][cell_id(c)]["status"] != "ok")]
    print(f"{len(cells)} cells planned, {len(todo)} to run", flush=True)
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        argv = ["--kind", "perf", "--lib", c["lib"], "--model", c["model"], "--batch", str(c["batch"]),
                "--threads", str(c["threads"]), "--warmup", str(args.warmup), "--runs", str(args.runs)]
        res = run_worker(argv, args.timeout)
        data["cells"][cell_id(c)] = {**c, **res}
        save_json(data, out)
        msg = f"{res['images_per_s']:.2f} img/s" if res["status"] == "ok" else res["error"][:80]
        print(f"[{i}/{len(todo)} {time.time() - t0:.0f}s] {cell_id(c)} -> {msg}", flush=True)
        time.sleep(args.pause)
    if not args.skip_fidelity:
        fidelity(args, data, out, Path(tempfile.mkdtemp(prefix="lembed_image_")))
    return 0


def cmd_smoke(args) -> int:
    """One run per library and model at batch 8, then the fidelity check."""
    import tempfile

    build_corpus()
    prepare_models()
    args.timeout = 1800
    scratch = Path(tempfile.mkdtemp(prefix="lembed_image_smoke_"))
    data: dict = {}
    for m in args.models.split(",") if args.models else list(MODELS):
        for lib in LIB_ORDER:
            res = run_worker(["--kind", "perf", "--lib", lib, "--model", m, "--batch", "8",
                              "--threads", "0", "--warmup", "2", "--runs", "1"], args.timeout)
            line = f"{res['images_per_s']:.2f} img/s, load {res['load_ms']:.0f} ms" if res["status"] == "ok" else res["error"]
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
        d = [c["images_per_s"] for c in cs]
        agg[key] = {
            "ips": statistics.median(d), "min": min(d), "max": max(d), "n": len(cs),
            "p50": statistics.median([c["call_p50_ms"] for c in cs]),
            "p95": statistics.median([c["call_p95_ms"] for c in cs]),
            "load_ms": statistics.median([c["load_ms"] for c in cs]),
            "rss": statistics.median([c["peak_rss_mb"] for c in cs]),
        }
    return agg


def cmd_report(args) -> int:
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    agg = aggregate(data)
    lines: list[str] = []
    w = lines.append
    w("<!-- generated by `bench_image_competitive.py report`; do not edit this block by hand -->\n")
    cs = data.get("corpus")
    if cs:
        w(f"Corpus: {cs['n_images']} JPEG photos (quality {cs['jpeg_quality']}), {cs['mpix_min']:.2f} / "
          f"{cs['mpix_mean']:.2f} / {cs['mpix_max']:.2f} Mpix (min / mean / max), "
          f"{cs['jpeg_kb_mean']:.0f} KB per file on average, {cs['jpeg_mb_total']:.1f} MB in total; "
          f"{cs['n_png']} PNG files for the decoder-free fidelity check.\n")
    for m in (m for m in MODELS if any(k[0] == m for k in agg)):
        libs = [lib for lib in LIB_ORDER if any(k[0] == m and k[1] == lib for k in agg)]
        w(f"### {MODELS[m]['label']}\n")
        keys = [k for k in agg if k[0] == m]
        batches = sorted({k[2] for k in keys})
        for t in sorted({k[3] for k in keys}):
            tl = "default" if t == 0 else str(t)
            w(f"Threads {tl}, images/s (median of rounds, min-max); call p50 / p95 ms in brackets:\n")
            w("| Library | " + " | ".join(f"b{b}" for b in batches) + " | Peak RSS (MB) | Load (ms) |")
            w("|---|" + "---|" * (len(batches) + 2))
            for lib in libs:
                row = []
                for b in batches:
                    a = agg.get((m, lib, b, t))
                    row.append(
                        f"{a['ips']:.2f} ({a['min']:.2f}-{a['max']:.2f}) [{a['p50']:.0f} / {a['p95']:.0f}] n={a['n']}"
                        if a else "-"
                    )
                ref = agg.get((m, lib, HEADLINE_BATCH, t)) or next(
                    (agg[(m, lib, b, t)] for b in batches if (m, lib, b, t) in agg), None)
                tail = f"{ref['rss']:.0f} | {ref['load_ms']:.0f}" if ref else "- | -"
                w(f"| {LIB_LABEL[lib]} | " + " | ".join(row) + f" | {tail} |")
            w("")
    fid = data.get("fidelity", {})
    if fid:
        w("### Fidelity: cosine per image, libembedding against FastEmbed (same ONNX file)\n")
        w("| Model | Set | Images | Mean cosine | Min cosine | Images < 0.999 |")
        w("|---|---|---|---|---|---|")
        for m, per in fid.items():
            for kind in ("jpg", "png"):
                e = per.get(kind)
                if not e or e.get("status") != "ok":
                    w(f"| {m} | {kind} | error | | | |")
                    continue
                w(f"| {m} | {kind.upper()} | {e['n']} | {e['cos_mean']:.6f} | {e['cos_min']:.6f} | {e['cos_below_0.999']} |")
        w("")
    errs = [c for c in data["cells"].values() if c["status"] != "ok"]
    if errs:
        w("### Failed cells\n")
        for c in errs:
            w(f"- {c['model']} / {c['lib']} / b{c['batch']} / t{c['threads']} / r{c['round']}: {c['error']}")
        w("")
    Path(args.md).write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.md}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare", help="build the corpus and the FastEmbed model directories")

    full = sub.add_parser("full", help="run the campaign (resumable)")
    full.add_argument("--models", help="comma list (default: all)")
    full.add_argument("--out", default=str(HERE / "results_image.json"))
    full.add_argument("--batches", type=lambda s: [int(x) for x in s.split(",")])
    full.add_argument("--threads", help="comma list, 0 = library default")
    full.add_argument("--rounds", type=int, default=5)
    full.add_argument("--grid-rounds", type=int, default=2, help="rounds for the non-headline cells")
    full.add_argument("--warmup", type=int, default=WARMUP_IMAGES, help="warmup images")
    full.add_argument("--runs", type=int, default=RUNS, help="timed passes per cell")
    full.add_argument("--pause", type=float, default=3.0)
    full.add_argument("--timeout", type=int, default=3600)
    full.add_argument("--retry-errors", action="store_true")
    full.add_argument("--skip-fidelity", action="store_true")

    smoke = sub.add_parser("smoke", help="one run per library and model, then fidelity")
    smoke.add_argument("--models")

    rep = sub.add_parser("report", help="render the JSON as markdown tables")
    rep.add_argument("--json", default=str(HERE / "results_image.json"))
    rep.add_argument("--md", default=str(HERE / "results_image_tables.md"))

    wk = sub.add_parser("worker", help="one measurement in this process (used by full)")
    wk.add_argument("--kind", choices=["perf", "quality"], required=True)
    wk.add_argument("--lib", required=True)
    wk.add_argument("--model", required=True)
    wk.add_argument("--batch", type=int, default=HEADLINE_BATCH)
    wk.add_argument("--threads", type=int, default=0)
    wk.add_argument("--warmup", type=int, default=WARMUP_IMAGES)
    wk.add_argument("--runs", type=int, default=RUNS)
    wk.add_argument("--out")

    args = ap.parse_args()
    if args.cmd == "prepare":
        return cmd_prepare(args)
    if args.cmd == "full":
        return cmd_full(args)
    if args.cmd == "smoke":
        return cmd_smoke(args)
    if args.cmd == "report":
        return cmd_report(args)
    return worker_quality(args) if args.kind == "quality" else worker_perf(args)


if __name__ == "__main__":
    sys.exit(main())
