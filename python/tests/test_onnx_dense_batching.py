# Auteur: David Orel
# SPDX-License-Identifier: MIT
"""ONNX dense batching from Python.

The binding used to build the C options with a zero-filled ffi.new() struct.
batch_strategy 0 is LEMBED_BATCH_SEQUENTIAL: one ORT call per text, with
batch_size silently ignored (measured: 1000 ORT calls for 1000 texts, 0.57x the
throughput of the batched path on all-MiniLM-L6-v2). The binding now starts
from lembed_text_options_default(), whose strategy is LEMBED_BATCH_LENGTH_BUCKET.

Dynamic int8 variants keep one text per run: their scales are computed over the
whole batch, so batching moves their vectors (cosine 0.95 to 0.98 against the
same text alone, measured with bare onnxruntime). The C core detects them (T46).
FP16 variants batch: batched and alone, their vectors match to float noise
(bit-identical on x86-64), like FP32.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

TEXTS = [
    "Hi.",
    "The quick brown fox jumps over the lazy dog.",
    "Embeddings map text to vectors.",
    " ".join(["performance"] * 40) + ".",
    "Short one",
    "A medium sentence about batching several sequences into a single run.",
] * 8  # 48 texts


def test_onnx_dense_runs_batches_not_one_call_per_text(bge_small):
    with bge_small(offline=True, batch_size=32) as m:
        before = m.stats().batches_run
        batch = np.asarray(m.embed(TEXTS, batch_size=32))
        runs = m.stats().batches_run - before
        # 48 short texts, batch 32: a handful of ORT runs, far from 48.
        assert 1 <= runs <= len(TEXTS) // 4, f"{runs} ORT runs for {len(TEXTS)} texts"

        single = np.vstack([np.asarray(m.embed([t])) for t in TEXTS])

    cos = np.sum(batch * single, axis=1) / (
        np.linalg.norm(batch, axis=1) * np.linalg.norm(single, axis=1)
    )
    # FP32, padding masked: batch composition does not move the vectors.
    assert cos.min() >= 0.99999


def test_quantized_variant_keeps_one_text_per_run():
    from libembedding import TextEmbedding, models
    from libembedding.exceptions import LembedError

    quantized = [
        m
        for m in models.list_text_models()
        if m.model_name == "BAAI/bge-small-en-v1.5"
        and m.quantization in ("static", "dynamic")
    ]
    if not quantized:
        pytest.skip("no quantized bge-small entry in the registry")
    try:
        m = TextEmbedding(
            quantized[0].model_name,
            quantization=quantized[0].quantization,
            offline=True,
            show_download_progress=False,
        )
    except LembedError:
        pytest.skip("quantized bge-small is not in the local cache")
    with m:
        before = m.stats().batches_run
        m.embed(TEXTS, batch_size=32)
        assert m.stats().batches_run - before == len(TEXTS)


def test_fp16_variant_batches_and_matches_single_text():
    """The Qdrant -Q (FP16) entries are batch-invariant, so they batch.

    Up to 1.17.1 the binding forced one text per run for every non-FP32 entry,
    which only dynamic int8 needs (and the C core already handles it).
    """
    from libembedding import TextEmbedding
    from libembedding.exceptions import LembedError

    try:
        m = TextEmbedding(
            "BAAI/bge-small-en-v1.5",
            quantization="fp16",
            offline=True,
            show_download_progress=False,
        )
    except LembedError:
        pytest.skip("FP16 bge-small is not in the local cache")
    with m:
        before = m.stats().batches_run
        batch = np.asarray(m.embed(TEXTS, batch_size=32))
        runs = m.stats().batches_run - before
        assert 1 <= runs <= len(TEXTS) // 4, f"{runs} ORT runs for {len(TEXTS)} texts"
        single = np.vstack([np.asarray(m.embed([t])) for t in TEXTS[:6]])
    cos = np.sum(batch[:6] * single, axis=1) / (
        np.linalg.norm(batch[:6], axis=1) * np.linalg.norm(single, axis=1)
    )
    # Same criterion as FP32 above. Bit-identical on x86-64; on macOS arm64
    # the FP16 kernels move the last digits with the batch (max |d| 2e-4),
    # which is float noise, not the int8 scale effect (cosine 0.95-0.98).
    assert cos.min() >= 0.99999


def _cache_root() -> Path:
    env = os.environ.get("LIBEMBEDDING_CACHE_DIR")
    return Path(env) if env else Path.home() / ".cache" / "libembedding"


def test_local_dynamic_int8_dir_keeps_one_text_per_run(tmp_path):
    """A local directory holding a DynamicQuantizeLinear graph (T46).

    The C core detects the operator in the model bytes; before that, a local
    directory always ran LENGTH_BUCKET whatever the caller's batch_strategy.
    """
    from libembedding import TextEmbedding

    src = _cache_root() / "models--Xenova-all-MiniLM-L6-v2"
    onnx = src / "onnx" / "model_quantized.onnx"
    if not onnx.is_file() or not (src / "tokenizer.json").is_file():
        pytest.skip("dynamic int8 all-MiniLM-L6-v2 is not in the local cache")
    shutil.copyfile(onnx, tmp_path / "model.onnx")
    for name in ("tokenizer.json", "config.json"):
        if (src / name).is_file():
            shutil.copyfile(src / name, tmp_path / name)

    with TextEmbedding(str(tmp_path), offline=True, show_download_progress=False) as m:
        before = m.stats().batches_run
        batch = np.asarray(m.embed(TEXTS, batch_size=32))
        assert m.stats().batches_run - before == len(TEXTS)
        single = np.vstack([np.asarray(m.embed([t])) for t in TEXTS[:6]])
    # One text per run: a text's vector does not depend on its batch.
    assert np.abs(batch[:6] - single).max() < 1e-6


def test_local_dynamic_int8_sparse_dir_keeps_one_text_per_run(tmp_path):
    """Same rule for sparse: it used to batch a dynamic int8 graph.

    Any [batch, tokens, n] output goes through the SPLADE pooling, so the small
    dense file above stands in for a 200 MB int8 SPLADE.
    """
    from libembedding import SparseTextEmbedding

    src = _cache_root() / "models--Xenova-all-MiniLM-L6-v2"
    onnx = src / "onnx" / "model_quantized.onnx"
    if not onnx.is_file() or not (src / "tokenizer.json").is_file():
        pytest.skip("dynamic int8 all-MiniLM-L6-v2 is not in the local cache")
    shutil.copyfile(onnx, tmp_path / "model.onnx")
    shutil.copyfile(src / "tokenizer.json", tmp_path / "tokenizer.json")

    with SparseTextEmbedding(str(tmp_path), offline=True) as m:
        before = m.stats().batches_run
        batch = m.embed(TEXTS, batch_size=32)
        assert m.stats().batches_run - before == len(TEXTS)
        for i in range(6):
            alone = m.embed([TEXTS[i]])[0]
            assert np.array_equal(batch[i].indices, alone.indices)
            assert np.allclose(batch[i].values, alone.values, atol=1e-6)
