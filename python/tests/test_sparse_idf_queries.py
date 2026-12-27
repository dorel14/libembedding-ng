"""Inference-free sparse queries (#220).

Auteur: David Orel
Version: 2.4.0

SPDX-License-Identifier: MIT

OpenSearch's asymmetric sparse models ship an idf.json: documents go through
the model, queries are their own distinct tokens weighted by IDF, with no model
run. The model tests use the registry entry from the local cache and skip when
it is absent; the pruning helper needs no model.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from libembedding.sparse_text_embedding import _prune
from libembedding.types import SparseEmbedding

OPENSEARCH = "dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8"
SPLADE_INT8 = "dorel14/Splade_PP_en_v1-int8"


def _vec(idx, val):
    return SparseEmbedding(indices=np.array(idx, np.int32), values=np.array(val, np.float32))


def test_prune_ratio_keeps_weights_near_the_max():
    [v] = _prune([_vec([3, 7, 9, 11], [2.0, 0.19, 0.2, 1.0])], 0.1)
    assert v.indices.tolist() == [3, 9, 11]
    assert _prune([_vec([], [])], 0.1)[0].indices.size == 0


def test_prune_ratio_none_or_zero_is_a_no_op():
    e = [_vec([1, 2], [1.0, 0.01])]
    assert _prune(e, None) is e
    assert _prune(e, 0.0) is e


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_prune_ratio_out_of_range(bad):
    with pytest.raises(ValueError):
        _prune([_vec([1], [1.0])], bad)


def _cached(name):
    from libembedding import LembedError, SparseTextEmbedding

    try:
        return SparseTextEmbedding(name, offline=True, show_download_progress=False)
    except LembedError as exc:  # not in the cache
        pytest.skip(f"{name} not cached: {exc}")


def _vocab(folder):
    """tokenizer.json read as data: token -> id, and the special ids."""
    cfg = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = dict(cfg["model"]["vocab"])
    special = {t["id"] for t in cfg.get("added_tokens", []) if t.get("special")}
    return vocab, special


@pytest.mark.network
def test_query_embed_is_idf_of_the_query_tokens():
    # The reference tokenization is HF's: skip where `tokenizers` is absent.
    Tokenizer = pytest.importorskip("tokenizers").Tokenizer

    m = _cached(OPENSEARCH)
    try:
        assert m.inference_free_queries
        folder = _model_dir(OPENSEARCH)
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        idf = json.loads((folder / "idf.json").read_text(encoding="utf-8"))
        query = "Quelle est la capitale de la France ?"
        [q] = m.query_embed([query])
        tokens = set(tok.encode(query, add_special_tokens=False).tokens)
        want = {tok.token_to_id(t): idf[t] for t in tokens if idf.get(t, 0) > 0}
        got = dict(zip(q.indices.tolist(), q.values.tolist()))
        assert got.keys() == want.keys()
        assert all(abs(got[k] - want[k]) < 1e-6 for k in want)
        # No model run: the stats count the text but no ONNX batch.
        assert m.stats().batches_run == 0
    finally:
        m.close()


@pytest.mark.network
def test_documents_have_no_special_tokens_and_prune():
    m = _cached(OPENSEARCH)
    try:
        vocab, special = _vocab(_model_dir(OPENSEARCH))
        id_to_token = {i: t for t, i in vocab.items()}
        assert special
        [d] = m.embed(["Paris est la capitale et la ville la plus peuplée de France."])
        assert d.indices.size > 0 and not special & set(d.indices.tolist())
        [p] = m.embed(["Paris est la capitale et la ville la plus peuplée de France."],
                      prune_ratio=0.1)
        assert 0 < p.indices.size < d.indices.size
        assert p.values.min() >= 0.1 * d.values.max() - 1e-6
        # Paris and France are among the document's heaviest terms.
        top = {id_to_token[int(i)] for i in d.indices[np.argsort(-d.values)[:10]]}
        assert {"paris", "france"} <= {t.lower() for t in top}
    finally:
        m.close()


@pytest.mark.network
def test_symmetric_model_query_embed_is_embed():
    m = _cached(SPLADE_INT8)
    try:
        assert not m.inference_free_queries
        [a] = m.query_embed(["What is the capital of France?"])
        [b] = m.embed(["What is the capital of France?"])
        assert a.indices.tolist() == b.indices.tolist()
        np.testing.assert_allclose(a.values, b.values)
    finally:
        m.close()


def _model_dir(name):
    from libembedding import _binding

    ffi, lib = _binding.ffi, _binding.lib
    idx = lib.lembed_find_sparse_model_by_code(name.encode())
    out = ffi.new("char **")
    status = lib.lembed_ensure_sparse_model(idx, ffi.NULL, 0, 1, out)
    if status != lib.LEMBED_OK:
        pytest.skip(f"{name} not cached")
    try:
        return Path(ffi.string(out[0]).decode())
    finally:
        lib.lembed_free_string(out[0])
