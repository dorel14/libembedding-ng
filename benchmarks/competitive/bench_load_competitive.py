"""Cold load time sweep: create-to-first-vector, libembedding vs FastEmbed vs SentenceTransformers.

Auteur: David Orel
Version: 1.18.0
SPDX-License-Identifier: MIT

Why: a quadratic BPE-merges load (jina reranker, 5.0 s against 0.40 s once fixed) went
unnoticed until a throughput campaign printed the load column. This sweep looks for
the same kind of trap in every cached model family: WordPiece, Unigram (XLM-R) and BPE
tokenizers, dense, sparse, reranker, multivector and image models, ONNX and GGUF.

One fresh process per (model, library) run. The process imports the library, then times
``create`` (constructor) and ``first`` (the first vector of one short input, which
includes ORT's lazy initialisation) separately; the import is timed apart and left out
of the headline ``create + first``. Per entry the table also carries two floors measured
the same way in their own process:

* ``ort``: ``onnxruntime.InferenceSession`` alone on the same ``.onnx`` file (default
  options, CPU) - what any library pays just to open the graph;
* ``tok``: HF ``tokenizers.Tokenizer.from_file`` on the model's ``tokenizer.json``.

Each (model, library) pair first runs once, discarded: it warms the OS file cache and
lets FastEmbed / SentenceTransformers fetch what they miss (online). The timed rounds
then run offline (``HF_HUB_OFFLINE=1``), ``--rounds`` times (default 3, median), with
the library order rotated each round. FastEmbed loads the libembedding cache file
through ``specific_model_path`` whenever the layout allows it (same file).

Usage (the venv needs fastembed, sentence-transformers, tokenizers, onnxruntime, psutil)::

    python bench_load_competitive.py full   [--out results_load.json] [--entries a,b] [--offline-warm]
    python bench_load_competitive.py report [--json ...] [--md ...]
    python bench_load_competitive.py worker --entry E --lib L

``full`` rewrites the JSON after each run and skips the runs already present.
"""

from __future__ import annotations

import argparse
import contextlib
import json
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
PHOTO = LE_CACHE / "datasets" / "image-bench" / "corpus" / "photo_000.jpg"
FE_IMAGE_DIRS = LE_CACHE / "datasets" / "image-bench" / "fastembed-models"
TEXT = "A quick brown fox jumps over the lazy dog."
DOC = "Foxes are small omnivorous mammals of the family Canidae."
ROUNDS = 3
FLAG_RATIO = 1.5
COMPETITORS = ["fastembed", "sentence-transformers"]
LIB_ORDER = ["libembedding", "fastembed", "sentence-transformers", "ort", "tok"]
LIB_LABEL = {
    "libembedding": "libembedding", "fastembed": "FastEmbed",
    "sentence-transformers": "SentenceTransformers", "ort": "ORT session alone",
    "tok": "HF tokenizers alone",
}


def cdir(name: str) -> Path:
    return LE_CACHE / f"models--{name}"


def gguf(rel: str) -> str:
    return str(LE_CACHE / rel)


def entry(key, family, kind, label, *, le, fe=None, st=None, onnx=None, tok=None, main=None):
    """One model. ``le``/``fe``/``st`` are per-library recipes; ``onnx``/``tok`` feed the floors."""
    return {
        "key": key, "family": family, "kind": kind, "label": label, "le": le, "fe": fe, "st": st,
        "onnx": str(onnx) if onnx else None, "tok": str(tok) if tok else None,
        "main": str(main or onnx or ""),
    }


ENTRIES: list[dict] = [
    # ---- dense ONNX
    entry("minilm", "WordPiece", "dense", "all-MiniLM-L6-v2 (FP32)",
          le={"name": "sentence-transformers/all-MiniLM-L6-v2"},
          fe={"name": "sentence-transformers/all-MiniLM-L6-v2", "dir": cdir("Qdrant-all-MiniLM-L6-v2-onnx")},
          st={"name": "sentence-transformers/all-MiniLM-L6-v2"},
          onnx=cdir("Qdrant-all-MiniLM-L6-v2-onnx") / "model.onnx",
          tok=cdir("Qdrant-all-MiniLM-L6-v2-onnx") / "tokenizer.json"),
    entry("bge-small-fp16", "WordPiece", "dense", "bge-small-en-v1.5 (FP16 file)",
          le={"name": "BAAI/bge-small-en-v1.5", "quantization": "fp16"},
          fe={"name": "BAAI/bge-small-en-v1.5", "dir": cdir("Qdrant-bge-small-en-v1.5-onnx-Q")},
          st={"name": "BAAI/bge-small-en-v1.5"},
          onnx=cdir("Qdrant-bge-small-en-v1.5-onnx-Q") / "model_optimized.onnx",
          tok=cdir("Qdrant-bge-small-en-v1.5-onnx-Q") / "tokenizer.json"),
    entry("arctic-xs", "WordPiece", "dense", "snowflake-arctic-embed-xs (FP32)",
          le={"name": "snowflake/snowflake-arctic-embed-xs"},
          fe={"name": "snowflake/snowflake-arctic-embed-xs", "dir": cdir("Snowflake-snowflake-arctic-embed-xs")},
          st={"name": "Snowflake/snowflake-arctic-embed-xs"},
          onnx=cdir("Snowflake-snowflake-arctic-embed-xs") / "onnx" / "model.onnx",
          tok=cdir("Snowflake-snowflake-arctic-embed-xs") / "tokenizer.json"),
    entry("nomic-v1.5", "WordPiece", "dense", "nomic-embed-text-v1.5 (FP32, 547 MB)",
          le={"name": "nomic-ai/nomic-embed-text-v1.5"},
          fe={"name": "nomic-ai/nomic-embed-text-v1.5", "dir": cdir("nomic-ai-nomic-embed-text-v1.5")},
          onnx=cdir("nomic-ai-nomic-embed-text-v1.5") / "onnx" / "model.onnx",
          tok=cdir("nomic-ai-nomic-embed-text-v1.5") / "tokenizer.json"),
    entry("gte-base", "WordPiece", "dense", "gte-base-en-v1.5 (FP32, 556 MB)",
          le={"name": "Alibaba-NLP/gte-base-en-v1.5"},
          onnx=cdir("Alibaba-NLP-gte-base-en-v1.5") / "onnx" / "model.onnx",
          tok=cdir("Alibaba-NLP-gte-base-en-v1.5") / "tokenizer.json"),
    entry("mxbai-large", "WordPiece", "dense", "mxbai-embed-large-v1 (FP32, 1.3 GB)",
          le={"name": "mixedbread-ai/mxbai-embed-large-v1"},
          fe={"name": "mixedbread-ai/mxbai-embed-large-v1", "dir": cdir("mixedbread-ai-mxbai-embed-large-v1")},
          onnx=cdir("mixedbread-ai-mxbai-embed-large-v1") / "onnx" / "model.onnx",
          tok=cdir("mixedbread-ai-mxbai-embed-large-v1") / "tokenizer.json"),
    entry("e5-small-multi", "Unigram", "dense", "multilingual-e5-small (FP32, 470 MB)",
          le={"name": "intfloat/multilingual-e5-small"},
          st={"name": "intfloat/multilingual-e5-small"},
          onnx=cdir("intfloat-multilingual-e5-small") / "onnx" / "model.onnx",
          tok=cdir("intfloat-multilingual-e5-small") / "tokenizer.json"),
    entry("para-multi-fp16", "Unigram", "dense", "paraphrase-multilingual-MiniLM-L12-v2 (FP16 file)",
          le={"name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "quantization": "fp16"},
          fe={"name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
              "dir": cdir("Qdrant-paraphrase-multilingual-MiniLM-L12-v2-onnx-Q")},
          st={"name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"},
          onnx=cdir("Qdrant-paraphrase-multilingual-MiniLM-L12-v2-onnx-Q") / "model_optimized.onnx",
          tok=cdir("Qdrant-paraphrase-multilingual-MiniLM-L12-v2-onnx-Q") / "tokenizer.json"),
    entry("bge-m3", "Unigram", "dense", "bge-m3 (FP32, 2.3 GB, external data)",
          le={"name": "BAAI/bge-m3"},
          onnx=cdir("BAAI-bge-m3") / "onnx" / "model.onnx",
          tok=cdir("BAAI-bge-m3") / "tokenizer.json"),
    entry("clip-text", "BPE", "dense", "clip-ViT-B-32-text (FP32, 254 MB)",
          le={"name": "openai/clip-vit-base-patch32"},
          fe={"name": "Qdrant/clip-ViT-B-32-text", "dir": cdir("Qdrant-clip-ViT-B-32-text")},
          onnx=cdir("Qdrant-clip-ViT-B-32-text") / "model.onnx",
          tok=cdir("Qdrant-clip-ViT-B-32-text") / "tokenizer.json"),
    # ---- sparse
    entry("splade-pp", "WordPiece", "sparse", "SPLADE++ en v1 (FP32, 532 MB)",
          le={"name": "prithivida/Splade_PP_en_v1"},
          fe={"name": "prithivida/Splade_PP_en_v1", "dir": cdir("Qdrant-Splade_PP_en_v1")},
          onnx=cdir("Qdrant-Splade_PP_en_v1") / "model.onnx",
          tok=cdir("Qdrant-Splade_PP_en_v1") / "tokenizer.json"),
    # ---- reranker
    entry("jina-turbo", "BPE", "reranker", "jina-reranker-v1-turbo-en (FP32)",
          le={"name": "jinaai/jina-reranker-v1-turbo-en"},
          fe={"name": "jinaai/jina-reranker-v1-turbo-en", "dir": cdir("jinaai-jina-reranker-v1-turbo-en")},
          onnx=cdir("jinaai-jina-reranker-v1-turbo-en") / "onnx" / "model.onnx",
          tok=cdir("jinaai-jina-reranker-v1-turbo-en") / "tokenizer.json"),
    entry("bge-reranker", "Unigram", "reranker", "bge-reranker-base (FP32, 1.1 GB)",
          le={"name": "BAAI/bge-reranker-base"},
          fe={"name": "BAAI/bge-reranker-base", "dir": cdir("BAAI-bge-reranker-base")},
          st={"name": "BAAI/bge-reranker-base"},
          onnx=cdir("BAAI-bge-reranker-base") / "onnx" / "model.onnx",
          tok=cdir("BAAI-bge-reranker-base") / "tokenizer.json"),
    # ---- multivector
    entry("colbert", "WordPiece", "multivector", "answerai-colbert-small-v1 (FP32)",
          le={"name": str(cdir("answerdotai-answerai-colbert-small-v1"))},
          fe={"name": "answerdotai/answerai-colbert-small-v1"},
          onnx=cdir("answerdotai-answerai-colbert-small-v1") / "vespa_colbert.onnx",
          tok=cdir("answerdotai-answerai-colbert-small-v1") / "tokenizer.json"),
    # ---- image
    entry("img-clip-b32", "-", "image", "clip-ViT-B-32-vision (FP32, 352 MB)",
          le={"name": "Qdrant/clip-ViT-B-32-vision"},
          fe={"name": "Qdrant/clip-ViT-B-32-vision", "dir": FE_IMAGE_DIRS / "models--Qdrant-clip-ViT-B-32-vision"},
          onnx=cdir("Qdrant-clip-ViT-B-32-vision") / "model.onnx"),
    entry("img-resnet50", "-", "image", "resnet50-onnx (FP32, 94 MB)",
          le={"name": "Qdrant/resnet50-onnx"},
          fe={"name": "Qdrant/resnet50-onnx", "dir": FE_IMAGE_DIRS / "models--Qdrant-resnet50-onnx"},
          onnx=cdir("Qdrant-resnet50-onnx") / "model.onnx"),
    entry("img-unicom-b32", "-", "image", "Unicom-ViT-B-32 (FP32, 467 MB)",
          le={"name": "Qdrant/Unicom-ViT-B-32"},
          fe={"name": "Qdrant/Unicom-ViT-B-32", "dir": FE_IMAGE_DIRS / "models--Qdrant-Unicom-ViT-B-32"},
          onnx=cdir("Qdrant-Unicom-ViT-B-32") / "model.onnx"),
    entry("img-unicom-b16", "-", "image", "Unicom-ViT-B-16 (FP32, 808 MB)",
          le={"name": "Qdrant/Unicom-ViT-B-16"},
          fe={"name": "Qdrant/Unicom-ViT-B-16", "dir": FE_IMAGE_DIRS / "models--Qdrant-Unicom-ViT-B-16"},
          onnx=cdir("Qdrant-Unicom-ViT-B-16") / "model.onnx"),
    # ---- GGUF (libembedding only: the tokenizer is read from the GGUF file)
    entry("gguf-minilm-q8", "WordPiece (GGUF)", "dense", "all-MiniLM-L6-v2 Q8_0 GGUF",
          le={"name": gguf("gguf/all-MiniLM-L6-v2-Q8_0.gguf")}, main=gguf("gguf/all-MiniLM-L6-v2-Q8_0.gguf")),
    entry("gguf-splade", "WordPiece (GGUF)", "sparse", "SPLADE++ Q8_0 GGUF",
          le={"name": gguf("models--cstr-splade-pp-en-v1-GGUF/splade-pp-en-v1-q8_0.gguf")},
          main=gguf("models--cstr-splade-pp-en-v1-GGUF/splade-pp-en-v1-q8_0.gguf")),
    entry("gguf-jina", "BPE (GGUF)", "reranker", "jina-reranker-v1-turbo-en Q8_0 GGUF",
          le={"name": gguf("models--sinjab-jina-reranker-v1-turbo-en-Q8_0-GGUF/jina-reranker-v1-turbo-en-Q8_0.gguf")},
          main=gguf("models--sinjab-jina-reranker-v1-turbo-en-Q8_0-GGUF/jina-reranker-v1-turbo-en-Q8_0.gguf")),
    entry("gguf-bge-reranker", "Unigram (GGUF)", "reranker", "bge-reranker-base Q4_K_M GGUF",
          le={"name": gguf("models--sinjab-bge-reranker-base-Q4_K_M-GGUF/bge-reranker-base-Q4_K_M.gguf")},
          main=gguf("models--sinjab-bge-reranker-base-Q4_K_M-GGUF/bge-reranker-base-Q4_K_M.gguf")),
    # Qwen3 GGUF (embedding and reranker) is left out: decoder-only models are not supported yet.
]
BY_KEY = {e["key"]: e for e in ENTRIES}


def libs_of(e: dict) -> list[str]:
    libs = ["libembedding"]
    if e["fe"]:
        libs.append("fastembed")
    if e["st"]:
        libs.append("sentence-transformers")
    if e["onnx"]:
        libs.append("ort")
    if e["tok"]:
        libs.append("tok")
    return libs


# --------------------------------------------------------------------------
# Worker: one (entry, library) in this process. Each builder returns
# (create, first): two callables, timed apart.
# --------------------------------------------------------------------------


def build_libembedding(e: dict):
    kind, spec = e["kind"], e["le"]
    name = spec["name"]
    box: dict = {}
    if kind == "dense":
        import libembedding

        def create():
            kw = {"quantization": spec["quantization"]} if "quantization" in spec else {}
            box["m"] = libembedding.TextEmbedding(name, show_download_progress=False, offline=True, **kw)

        return create, lambda: box["m"].embed([TEXT])
    if kind == "sparse":
        import libembedding

        def create():
            box["m"] = libembedding.SparseTextEmbedding(name, show_download_progress=False, offline=True)

        return create, lambda: box["m"].embed([TEXT])
    if kind == "reranker":
        import libembedding

        def create():
            box["m"] = libembedding.Reranker(
                name, backend="llama" if name.endswith(".gguf") else "onnx",
                offline=True, show_download_progress=False,
            )

        return create, lambda: list(box["m"].rerank(TEXT, [DOC]))
    if kind == "multivector":
        import libembedding

        def create():
            box["m"] = libembedding.MultiVectorEmbedding(name)

        return create, lambda: box["m"].embed([DOC], mode="document")
    if kind == "image":
        import libembedding

        def create():
            box["m"] = libembedding.ImageEmbedding(name, offline=True, show_download_progress=False)

        return create, lambda: box["m"].embed_files([str(PHOTO)])
    raise SystemExit(f"unknown kind {kind}")


def build_fastembed(e: dict):
    kind, spec = e["kind"], e["fe"]
    kw = {"specific_model_path": str(spec["dir"])} if "dir" in spec else {}
    box: dict = {}
    if kind == "dense":
        from fastembed import TextEmbedding

        def create():
            box["m"] = TextEmbedding(spec["name"], **kw)

        return create, lambda: list(box["m"].embed([TEXT]))
    if kind == "sparse":
        from fastembed import SparseTextEmbedding

        def create():
            box["m"] = SparseTextEmbedding(spec["name"], **kw)

        return create, lambda: list(box["m"].embed([TEXT]))
    if kind == "reranker":
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        def create():
            box["m"] = TextCrossEncoder(spec["name"], **kw)

        return create, lambda: list(box["m"].rerank(TEXT, [DOC]))
    if kind == "multivector":
        from fastembed import LateInteractionTextEmbedding

        def create():
            box["m"] = LateInteractionTextEmbedding(spec["name"], **kw)

        return create, lambda: list(box["m"].embed([DOC]))
    if kind == "image":
        from fastembed import ImageEmbedding

        def create():
            box["m"] = ImageEmbedding(spec["name"], **kw)

        return create, lambda: list(box["m"].embed([str(PHOTO)]))
    raise SystemExit(f"unknown kind {kind}")


def build_st(e: dict):
    spec, box = e["st"], {}
    if e["kind"] == "reranker":
        from sentence_transformers import CrossEncoder

        def create():
            box["m"] = CrossEncoder(spec["name"], device="cpu")

        return create, lambda: box["m"].predict([(TEXT, DOC)], show_progress_bar=False)
    from sentence_transformers import SentenceTransformer

    def create():
        box["m"] = SentenceTransformer(spec["name"], device="cpu")

    return create, lambda: box["m"].encode([TEXT])


def build_ort(e: dict):
    import onnxruntime as ort

    def create():
        ort.InferenceSession(e["onnx"], providers=["CPUExecutionProvider"])

    return create, lambda: None


def build_tok(e: dict):
    from tokenizers import Tokenizer

    def create():
        Tokenizer.from_file(e["tok"])

    return create, lambda: None


BUILDERS = {
    "libembedding": build_libembedding, "fastembed": build_fastembed,
    "sentence-transformers": build_st, "ort": build_ort, "tok": build_tok,
}


def worker(args) -> int:
    e = BY_KEY[args.entry]
    t0 = time.perf_counter()
    create, first = BUILDERS[args.lib](e)  # imports happen here
    import_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    create()
    t2 = time.perf_counter()
    first()
    t3 = time.perf_counter()
    out = {
        "import_ms": import_ms, "create_ms": (t2 - t1) * 1000.0, "first_ms": (t3 - t2) * 1000.0,
        "total_ms": (t3 - t1) * 1000.0, "peak_rss_mb": bm.peak_rss_mb(),
    }
    print("RESULT " + json.dumps(out))
    return 0


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------


def save_json(data: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def run_worker(entry_key: str, lib: str, timeout: int, online: bool) -> dict:
    env = dict(os.environ)
    if online:
        env.pop("HF_HUB_OFFLINE", None)
    else:
        env["HF_HUB_OFFLINE"] = "1"
    cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--entry", entry_key, "--lib", lib]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, check=False, env=env)
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": f"timeout {timeout}s"}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT "):
            return {"status": "ok", **json.loads(line[7:])}
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
    return {"status": "error", "error": " / ".join(tail)[:400], "rc": proc.returncode}


def lib_versions() -> dict:
    v = {}
    for name in ("libembedding", "sentence_transformers", "fastembed", "torch", "onnxruntime", "tokenizers"):
        with contextlib.suppress(Exception):
            v[name] = getattr(__import__(name), "__version__", "?")
    return v


def run_id(key: str, lib: str, rnd: int) -> str:
    return f"{key}|{lib}|r{rnd}"


def cmd_full(args) -> int:
    out = Path(args.out)
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data.setdefault("runs", {})
    data["machine"] = bm.collect_machine_metadata()
    data["versions"] = lib_versions()
    data["protocol"] = {"rounds": args.rounds, "flag_ratio": FLAG_RATIO, "timed_runs_offline": True}
    data["entries"] = {
        e["key"]: {
            "family": e["family"], "kind": e["kind"], "label": e["label"], "libs": libs_of(e),
            "main_mb": (os.path.getsize(e["main"]) / 1048576.0) if e["main"] and os.path.exists(e["main"]) else None,
        } for e in ENTRIES
    }
    wanted = args.entries.split(",") if args.entries else [e["key"] for e in ENTRIES]
    t0 = time.time()
    for key in wanted:
        e = BY_KEY[key]
        libs = libs_of(e)
        for lib in libs:  # discarded run: file cache warm, downloads allowed
            if run_id(key, lib, -1) not in data["runs"]:
                res = run_worker(key, lib, args.timeout, online=not args.offline_warm)
                data["runs"][run_id(key, lib, -1)] = {"entry": key, "lib": lib, "round": -1, **res}
                save_json(data, out)
                print(f"[{time.time() - t0:.0f}s] warm {key}/{lib}: {res['status']}", flush=True)
        for rnd in range(args.rounds):
            shift = rnd % len(libs)
            for lib in libs[shift:] + libs[:shift]:
                rid = run_id(key, lib, rnd)
                done = data["runs"].get(rid)
                if done and (done["status"] == "ok" or not args.retry_errors):
                    continue
                res = run_worker(key, lib, args.timeout, online=False)
                data["runs"][rid] = {"entry": key, "lib": lib, "round": rnd, **res}
                save_json(data, out)
                msg = f"{res['create_ms']:.0f} + {res['first_ms']:.0f} ms" if res["status"] == "ok" else res["error"][:80]
                print(f"[{time.time() - t0:.0f}s] {rid}: {msg}", flush=True)
            time.sleep(args.pause)
    return 0


def aggregate(data: dict) -> dict:
    groups: dict = {}
    for r in data["runs"].values():
        if r["status"] == "ok" and r["round"] >= 0:
            groups.setdefault((r["entry"], r["lib"]), []).append(r)
    agg = {}
    for key, rs in groups.items():
        tot = [r["total_ms"] for r in rs]
        agg[key] = {
            "total": statistics.median(tot), "min": min(tot), "max": max(tot), "n": len(rs),
            "create": statistics.median([r["create_ms"] for r in rs]),
            "first": statistics.median([r["first_ms"] for r in rs]),
            "import": statistics.median([r["import_ms"] for r in rs]),
            "rss": statistics.median([r["peak_rss_mb"] for r in rs]),
        }
    return agg


def cmd_report(args) -> int:
    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    agg = aggregate(data)
    lines: list[str] = []
    w = lines.append
    w("<!-- generated by `bench_load_competitive.py report`; do not edit this block by hand -->\n")
    w("Create + first vector, median of the timed rounds (ms), min-max in brackets. "
      "`ORT` and `tok` are the floors: the ORT session alone on the same file, and the HF tokenizers load alone.\n")
    w("Ratio = libembedding / fastest competitor on create + first vector (the flag rule). "
      "Ratio with import adds each library's import time (median) to both sides: "
      "libembedding loads onnxruntime.dll lazily inside `create`, while FastEmbed and "
      "SentenceTransformers load it at `import`, so the plain ratio favours the competitors.\n")
    w("| Model | Family | Kind | libembedding | FastEmbed | SentenceTransformers | ORT | tok | Ratio | Ratio with import | Flag |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    flagged = []
    for e in ENTRIES:
        k = e["key"]
        cells = []
        for lib in ("libembedding", "fastembed", "sentence-transformers", "ort", "tok"):
            a = agg.get((k, lib))
            if lib == "ort" and a:
                cells.append(f"{a['create']:.0f} ({a['min']:.0f}-{a['max']:.0f})")
            elif a:
                cells.append(f"{a['total']:.0f} ({a['min']:.0f}-{a['max']:.0f})")
            else:
                cells.append("-")
        le = agg.get((k, "libembedding"))
        comp = [agg[(k, lib)]["total"] for lib in COMPETITORS if (k, lib) in agg]
        ratio, ratio_imp, flag = "-", "-", ""
        if le and comp:
            r = le["total"] / min(comp)
            ratio = f"{r:.2f}x"
            full = [agg[(k, lib)]["total"] + agg[(k, lib)]["import"] for lib in COMPETITORS if (k, lib) in agg]
            ratio_imp = f"{(le['total'] + le['import']) / min(full):.2f}x"
            if r > FLAG_RATIO:
                flag = "FLAG"
                flagged.append(k)
        w(f"| {e['label']} | {e['family']} | {e['kind']} | " + " | ".join(cells)
          + f" | {ratio} | {ratio_imp} | {flag} |")
    w("")
    w("Split of the libembedding time (create / first vector / import, ms) and of the fastest "
      "competitor, plus peak RSS (MB):\n")
    w("| Model | libembedding create | first | import | RSS | fastest competitor | create | first | import | RSS |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for e in ENTRIES:
        k = e["key"]
        le = agg.get((k, "libembedding"))
        if not le:
            continue
        comp = [(agg[(k, lib)]["total"], lib) for lib in COMPETITORS if (k, lib) in agg]
        if comp:
            _, lib = min(comp)
            c = agg[(k, lib)]
            tail = (f"{LIB_LABEL[lib]} | {c['create']:.0f} | {c['first']:.0f} | {c['import']:.0f} | {c['rss']:.0f}")
        else:
            tail = "- | - | - | - | -"
        w(f"| {e['label']} | {le['create']:.0f} | {le['first']:.0f} | {le['import']:.0f} | {le['rss']:.0f} | {tail} |")
    w("")
    w("Flagged (libembedding more than 1.5x slower than the fastest competitor): "
      + (", ".join(flagged) if flagged else "none") + "\n")
    errs = [r for r in data["runs"].values() if r["status"] != "ok" and r["round"] >= 0]
    if errs:
        w("### Failed runs\n")
        for r in errs:
            w(f"- {r['entry']} / {r['lib']} / r{r['round']}: {r['error']}")
        w("")
    Path(args.md).write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.md}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    full = sub.add_parser("full", help="run the sweep (resumable)")
    full.add_argument("--out", default=str(HERE / "results_load.json"))
    full.add_argument("--entries", help="comma list of entry keys (default: all)")
    full.add_argument("--rounds", type=int, default=ROUNDS)
    full.add_argument("--pause", type=float, default=1.0)
    full.add_argument("--timeout", type=int, default=900)
    full.add_argument("--retry-errors", action="store_true")
    full.add_argument("--offline-warm", action="store_true",
                      help="run the discarded warm-up offline too (every model must already be cached)")

    rep = sub.add_parser("report", help="render the JSON as markdown tables")
    rep.add_argument("--json", default=str(HERE / "results_load.json"))
    rep.add_argument("--md", default=str(HERE / "results_load_tables.md"))

    wk = sub.add_parser("worker", help="one run in this process (used by full)")
    wk.add_argument("--entry", required=True)
    wk.add_argument("--lib", required=True)

    args = ap.parse_args()
    if args.cmd == "full":
        return cmd_full(args)
    if args.cmd == "report":
        return cmd_report(args)
    return worker(args)


if __name__ == "__main__":
    sys.exit(main())
