"""auto_select_model() conversion of the v2 C result, tested without a model.

A proxy of the module's cffi ``lib`` replaces ``lembed_auto_select_model_v2``
with a fake that fills the struct as the C side would. The tests check that
the winner, the reason, the candidates, ``from_cache``, ``cache_path`` and
``force`` cross the binding intact. They need no model and no network.

Auteur: David Orel
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib

import pytest

from libembedding import ModelCandidate, ModelSelectionResult
from libembedding._binding import lib
from libembedding.exceptions import LembedError

# The package re-exports a function named ``autotune``, which shadows the
# submodule on attribute access: fetch the module itself.
at = importlib.import_module("libembedding.autotune")


class _FakeLib:
    def __init__(self, real, **overrides):
        self._real = real
        self._overrides = overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._real, name)


def _fill(result, *, from_cache: int):
    rows = [
        (b"Qdrant/all-MiniLM-L6-v2-onnx", b"all-MiniLM-L6-v2", 1, 7.0, 180.0, 5.0, 950.0),
        (b"Xenova/bge-small-en-v1.5", b"bge-small-en-v1.5", 1, 8.5, 120.0, 7.0, 680.0),
        (b"intfloat/multilingual-e5-small", b"multilingual-e5-small", 0, 8.0, 0.0, 0.0, 0.0),
    ]
    result.num_candidates = len(rows)
    result.winner = 0
    result.from_cache = from_cache
    result.use_case = b"balanced"
    result.reason = b"all-MiniLM-L6-v2 chosen for 'balanced', score 950.0"
    result.cache_path = b"C:/cache/selection/x.json"
    for i, (code, name, measured, quality, tput, lat, score) in enumerate(rows):
        c = result.candidates[i]
        c.model_code = code
        c.model_name = name
        c.dim = 384
        c.measured = measured
        c.quality_score = quality
        c.throughput_docs_sec = tput
        c.latency_ms = lat
        c.memory_mb = 200.0 if measured else 0.0
        c.score = score
        c.workers = 2 if measured else 0
        c.threads = 4 if measured else 0
        c.batch_size = 32 if measured else 0


@pytest.fixture
def calls(monkeypatch):
    seen: list[tuple[bytes, int]] = []

    def fake(use_case, force, result):
        # cffi hands a Python ``bytes`` argument straight to a Python fake.
        seen.append((use_case, force))
        _fill(result, from_cache=0 if force else 1)
        return lib.LEMBED_OK

    monkeypatch.setattr(at, "lib", _FakeLib(lib, lembed_auto_select_model_v2=fake))
    return seen


def test_result_carries_winner_reason_and_candidates(calls):
    r = at.auto_select_model("balanced")
    assert isinstance(r, ModelSelectionResult)
    assert r.model_code == "Qdrant/all-MiniLM-L6-v2-onnx"
    assert r.model_name == "all-MiniLM-L6-v2"
    assert (r.workers, r.threads, r.batch_size) == (2, 4, 32)
    assert r.score == 950.0
    assert r.reason.startswith("all-MiniLM-L6-v2 chosen for 'balanced'")
    assert r.use_case == "balanced"
    assert r.from_cache is True
    assert r.cache_path == "C:/cache/selection/x.json"
    assert len(r.candidates) == 3
    assert all(isinstance(c, ModelCandidate) for c in r.candidates)
    skipped = r.candidates[2]
    assert skipped.measured is False
    assert skipped.score == 0.0
    assert calls == [(b"balanced", 0)]


def test_force_is_passed_down(calls):
    r = at.auto_select_model("speed", force=True)
    assert r.from_cache is False
    assert calls == [(b"speed", 1)]


def test_error_status_raises(monkeypatch):
    def fake(use_case, force, result):
        return lib.LEMBED_ERROR_INVALID_ARGUMENT

    monkeypatch.setattr(at, "lib", _FakeLib(lib, lembed_auto_select_model_v2=fake))
    with pytest.raises(LembedError):
        at.auto_select_model("fastest")


def test_real_entry_point_rejects_bad_use_case():
    # Validation runs before any measurement: no model needed.
    with pytest.raises(LembedError):
        at.auto_select_model("fastest")


def test_v1_fields_keep_their_defaults():
    r = ModelSelectionResult(
        model_code="m", model_name="n", dim=1, workers=1, threads=1, batch_size=1,
        throughput_docs_sec=1.0, latency_ms=1.0, memory_mb=1.0, score=1.0,
    )
    assert r.reason == ""
    assert r.from_cache is False
    assert r.candidates == ()
