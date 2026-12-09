"""TextEmbeddingPool option forwarding, tested without a model.

``TextEmbedding`` is replaced in the pool module by a stub that records the
keyword arguments of every worker. The tests check that the pool accepts
``preferred_quantization`` and ``backend``, measures an "auto" preference only
once (first worker), and pins every other worker to the mode that won.

Auteur: David Orel
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import ClassVar

import pytest

import libembedding.pool as pool_mod


class _StubWorker:
    """Records its kwargs; resolves quantization like TextEmbedding."""

    created: ClassVar[list[dict]] = []
    auto_choice = "dynamic"

    def __init__(self, model_name, **kwargs):
        self.kwargs = kwargs
        type(self).created.append(kwargs)
        preferred = kwargs.get("preferred_quantization")
        if preferred == "auto":
            self.quantization = type(self).auto_choice
            self.quantization_reason = "dynamic is 1.4x faster than none"
        elif preferred is not None:
            self.quantization = preferred
            self.quantization_reason = ""
        else:
            self.quantization = kwargs.get("quantization") or "none"
            self.quantization_reason = ""
        self.dim = 384
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def stub(monkeypatch):
    _StubWorker.created = []
    _StubWorker.auto_choice = "dynamic"
    monkeypatch.setattr(pool_mod, "TextEmbedding", _StubWorker)
    return _StubWorker


def test_auto_measures_once_and_pins_the_rest(stub):
    with pool_mod.TextEmbeddingPool(
        "BAAI/bge-small-en-v1.5", workers=3, preferred_quantization="auto"
    ) as pool:
        assert pool.quantization == "dynamic"
        assert pool.quantization_reason == "dynamic is 1.4x faster than none"

    first, *rest = stub.created
    assert first["preferred_quantization"] == "auto"
    assert len(rest) == 2
    for kw in rest:
        assert kw["preferred_quantization"] is None
        assert kw["quantization"] == "dynamic"


def test_auto_keeps_fp32_when_it_wins(stub):
    stub.auto_choice = "none"
    with pool_mod.TextEmbeddingPool(
        "BAAI/bge-small-en-v1.5", workers=2, preferred_quantization="auto"
    ) as pool:
        assert pool.quantization == "none"
    assert stub.created[1]["quantization"] == "none"


def test_explicit_preference_is_forwarded(stub):
    with pool_mod.TextEmbeddingPool(
        "BAAI/bge-small-en-v1.5", workers=2, preferred_quantization="fp16"
    ) as pool:
        assert pool.quantization == "fp16"
        assert pool.quantization_reason == ""
    assert stub.created[0]["preferred_quantization"] == "fp16"
    assert stub.created[1]["quantization"] == "fp16"


def test_no_preference_leaves_workers_untouched(stub):
    with pool_mod.TextEmbeddingPool("BAAI/bge-small-en-v1.5", workers=2):
        pass
    for kw in stub.created:
        assert kw["preferred_quantization"] is None
        assert kw["quantization"] is None


def test_single_worker_with_auto(stub):
    with pool_mod.TextEmbeddingPool(
        "BAAI/bge-small-en-v1.5", workers=1, preferred_quantization="auto"
    ) as pool:
        assert pool.quantization == "dynamic"
    assert len(stub.created) == 1


def test_backend_is_forwarded_to_every_worker(stub):
    with pool_mod.TextEmbeddingPool(
        "BAAI/bge-small-en-v1.5", workers=2, backend="llama"
    ):
        pass
    assert [kw["backend"] for kw in stub.created] == ["llama", "llama"]


def test_close_closes_every_worker(stub):
    pool = pool_mod.TextEmbeddingPool("BAAI/bge-small-en-v1.5", workers=2)
    workers = list(pool._workers)
    pool.close()
    assert pool.closed
    assert all(w.closed for w in workers)
