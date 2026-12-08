"""Reranker binding logic, tested without a model.

A proxy of the module's cffi ``lib`` replaces the C calls under test and
forwards every other name to the real library. The tests check what the
Python layer does around those calls: argument checks, registry name
resolution, enum mapping, constructor fallbacks, and the conversion of C
results into Python objects. They need no model and no network.

Auteur: David Orel
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import pytest

from libembedding import reranker as rr
from libembedding._binding import ffi, lib
from libembedding.exceptions import LembedError, ModelNotFoundError
from libembedding.types import RerankerTuningResult

FAKE_HANDLE = 0x1000
REGISTRY_NAME = "jinaai/jina-reranker-v1-turbo-en-quantized"


class _FakeLib:
    """Proxy of ``lib``: overridden names first, the real library otherwise."""

    def __init__(self, real, overrides: dict):
        self._real = real
        self._overrides = overrides

    def __getattr__(self, name: str):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._real, name)


@pytest.fixture
def fake_lib(monkeypatch):
    """Install a ``_FakeLib`` on the reranker module; returns an installer."""

    def install(**overrides) -> _FakeLib:
        proxy = _FakeLib(lib, overrides)
        monkeypatch.setattr(rr, "lib", proxy)
        return proxy

    return install


def _registry_code(name: str) -> str:
    models_ptr = ffi.new("lembed_model_info_t const **")
    count_ptr = ffi.new("int *")
    assert lib.lembed_list_reranker_models(models_ptr, count_ptr) == 0
    for i in range(count_ptr[0]):
        if ffi.string(models_ptr[0][i].model_name).decode() == name:
            return ffi.string(models_ptr[0][i].model_code).decode()
    raise AssertionError(f"{name} is not in the reranker registry")


def _fill_tuning(result) -> None:
    result.threads = 3
    result.batch_size = 16
    result.max_tokens = 256
    result.throughput_docs_sec = 42.5
    result.latency_ms = 12.0
    result.p95_latency_ms = 15.0
    result.memory_mb = 99.0


EXPECTED_TUNING = RerankerTuningResult(
    threads=3,
    batch_size=16,
    max_tokens=256,
    throughput_docs_sec=42.5,
    latency_ms=12.0,
    p95_latency_ms=15.0,
    memory_mb=99.0,
)


def _recorder(calls: list):
    """C stand-in: records its arguments, fills the result (last argument)."""

    def fake(*args):
        calls.append(args)
        _fill_tuning(args[-1])
        return 0

    return fake


# ------------------------------------------------------------ autotune ----


@pytest.mark.parametrize(
    ("objective", "enum_name"),
    [
        ("latency", "LEMBED_OBJECTIVE_LATENCY"),
        ("throughput", "LEMBED_OBJECTIVE_THROUGHPUT"),
        ("balanced", "LEMBED_OBJECTIVE_BALANCED"),
        ("memory", "LEMBED_OBJECTIVE_MEMORY"),
    ],
)
def test_autotune_maps_objective_and_resolves_registry_name(
    fake_lib, objective, enum_name
):
    calls: list = []
    fake_lib(lembed_reranker_autotune=_recorder(calls))
    result = rr.reranker_autotune(REGISTRY_NAME, objective=objective)
    assert result == EXPECTED_TUNING
    code, mode, obj, _ = calls[0]
    assert code == _registry_code(REGISTRY_NAME).encode()
    assert mode == lib.LEMBED_AUTOTUNE_QUICK
    assert obj == getattr(lib, enum_name)


def test_autotune_full_grid_and_unknown_name_passthrough(fake_lib):
    calls: list = []
    fake_lib(lembed_reranker_autotune=_recorder(calls))
    rr.reranker_autotune("my-org/custom-reranker", full=True)
    code, mode, _, _ = calls[0]
    assert code == b"my-org/custom-reranker"
    assert mode == lib.LEMBED_AUTOTUNE_FULL


def test_autotune_invalid_objective():
    with pytest.raises(ValueError, match="Unknown objective"):
        rr.reranker_autotune(REGISTRY_NAME, objective="fastest")


def test_autotune_constrained_passes_constraints(fake_lib):
    calls: list = []
    fake_lib(lembed_reranker_autotune_constrained=_recorder(calls))
    result = rr.reranker_autotune_constrained(
        REGISTRY_NAME,
        full=True,
        objective="latency",
        min_tokens=128,
        max_latency_ms=200.0,
    )
    assert result == EXPECTED_TUNING
    code, mode, obj, min_tokens, max_latency, _ = calls[0]
    assert code == _registry_code(REGISTRY_NAME).encode()
    assert mode == lib.LEMBED_AUTOTUNE_FULL
    assert obj == lib.LEMBED_OBJECTIVE_LATENCY
    assert min_tokens == 128
    assert max_latency == pytest.approx(200.0)


def test_auto_config_passes_budget(fake_lib):
    calls: list = []
    fake_lib(lembed_reranker_auto_config=_recorder(calls))
    result = rr.reranker_auto_config(
        REGISTRY_NAME, target_latency_ms=300.0, objective="throughput"
    )
    assert result == EXPECTED_TUNING
    code, budget, obj, _ = calls[0]
    assert code == _registry_code(REGISTRY_NAME).encode()
    assert budget == pytest.approx(300.0)
    assert obj == lib.LEMBED_OBJECTIVE_THROUGHPUT


@pytest.mark.parametrize(
    ("profile", "enum_name"),
    [
        ("fast", "LEMBED_PROFILE_INTERACTIVE"),
        ("interactive", "LEMBED_PROFILE_INTERACTIVE"),
        ("balanced", "LEMBED_PROFILE_BALANCED"),
        ("quality", "LEMBED_PROFILE_QUALITY"),
    ],
)
def test_auto_config_profile_maps_profile(fake_lib, profile, enum_name):
    calls: list = []
    fake_lib(lembed_reranker_auto_config_profile=_recorder(calls))
    result = rr.reranker_auto_config_profile(profile, REGISTRY_NAME)
    assert result == EXPECTED_TUNING
    name, prof, _ = calls[0]
    assert name == REGISTRY_NAME.encode()
    assert prof == getattr(lib, enum_name)


def test_autotune_custom_default_corpus(fake_lib):
    seen: list = []

    def fake(name, texts, n, mode, obj, result):
        seen.append((name, [ffi.string(texts[i]).decode() for i in range(n)], mode, obj))
        _fill_tuning(result)
        return 0

    fake_lib(lembed_reranker_autotune_custom=fake)
    result = rr.reranker_autotune_custom(REGISTRY_NAME)
    assert result == EXPECTED_TUNING
    name, texts, mode, obj = seen[0]
    assert name == REGISTRY_NAME.encode()
    assert len(texts) == 5
    assert mode == lib.LEMBED_AUTOTUNE_QUICK
    assert obj == lib.LEMBED_OBJECTIVE_BALANCED


def test_autotune_custom_corpus_and_objective(fake_lib):
    seen: list = []

    def fake(name, texts, n, mode, obj, result):
        seen.append(([ffi.string(texts[i]).decode() for i in range(n)], mode, obj))
        _fill_tuning(result)
        return 0

    fake_lib(lembed_reranker_autotune_custom=fake)
    rr.reranker_autotune_custom(
        REGISTRY_NAME, ["é premier", "second"], full=True, objective="MEMORY"
    )
    texts, mode, obj = seen[0]
    assert texts == ["é premier", "second"]
    assert mode == lib.LEMBED_AUTOTUNE_FULL
    assert obj == lib.LEMBED_OBJECTIVE_MEMORY

    # An unknown objective falls back to "balanced" instead of raising.
    rr.reranker_autotune_custom(REGISTRY_NAME, ["x"], objective="nope")
    assert seen[1][2] == lib.LEMBED_OBJECTIVE_BALANCED


def test_autotune_error_status_raises(fake_lib):
    fake_lib(lembed_reranker_autotune=lambda *a: lib.LEMBED_ERROR_INVALID_ARGUMENT)
    with pytest.raises(LembedError) as exc_info:
        rr.reranker_autotune(REGISTRY_NAME)
    assert exc_info.value.status_code == lib.LEMBED_ERROR_INVALID_ARGUMENT


# ------------------------------------------------------- Reranker_auto ----


class _RecordingReranker:
    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs


@pytest.mark.parametrize(
    ("profile", "model", "batch", "tokens"),
    [
        ("fast", "jinaai/jina-reranker-v1-turbo-en-quantized", 32, 512),
        ("balanced", "jinaai/jina-reranker-v1-turbo-en-quantized", 32, 512),
        ("quality", "jinaai/jina-reranker-v1-turbo-en", 16, 1024),
        ("unknown", "jinaai/jina-reranker-v1-turbo-en-quantized", 32, 512),
    ],
)
def test_reranker_auto_offline_defaults(monkeypatch, profile, model, batch, tokens):
    monkeypatch.setattr(rr, "Reranker", _RecordingReranker)
    made = rr.Reranker_auto(profile, offline=True)
    assert made.model_name == model
    assert made.kwargs == {
        "threads": 4,
        "batch_size": batch,
        "max_length": tokens,
        "offline": True,
    }


def test_reranker_auto_online_uses_profile_config(monkeypatch):
    asked: list = []

    def fake_profile(profile, model_name):
        asked.append((profile, model_name))
        return EXPECTED_TUNING

    monkeypatch.setattr(rr, "Reranker", _RecordingReranker)
    monkeypatch.setattr(rr, "reranker_auto_config_profile", fake_profile)
    made = rr.Reranker_auto("quality", cache_dir="/tmp/x")
    assert asked == [("quality", "jinaai/jina-reranker-v1-turbo-en")]
    assert made.kwargs == {
        "threads": 3,
        "batch_size": 16,
        "max_length": 256,
        "cache_dir": "/tmp/x",
    }


def test_reranker_static_auto_delegates(monkeypatch):
    monkeypatch.setattr(rr, "Reranker_auto", lambda profile, **kw: (profile, kw))
    assert rr.Reranker.auto("fast", offline=True) == ("fast", {"offline": True})


# ------------------------------------------------- constructor branches ----


def _fake_create(log: list, entry: str):
    def create(*args):
        log.append((entry, args))
        args[-1][0] = ffi.cast("lembed_reranker_t *", FAKE_HANDLE)
        return 0

    return create


@pytest.fixture
def fake_ctor(fake_lib):
    """Fake every create entry point; returns (log, freed)."""
    log: list = []
    freed: list = []
    fake_lib(
        lembed_reranker_create=_fake_create(log, "create"),
        lembed_reranker_create_v2=_fake_create(log, "create_v2"),
        lembed_reranker_create_from_path=_fake_create(log, "from_path"),
        lembed_reranker_create_from_gguf_path=_fake_create(log, "from_gguf"),
        lembed_reranker_free=lambda ctx: freed.append(int(ffi.cast("uintptr_t", ctx))),
    )
    return log, freed


def test_ctor_registry_model_keeps_registry_quantization(fake_ctor):
    log, freed = fake_ctor
    model = rr.Reranker(REGISTRY_NAME, threads=2, batch_size=8, cache_size=4)
    entry, (opts, _) = log[0]
    assert entry == "create"
    assert opts.num_threads == 2
    assert opts.batch_size == 8
    assert opts.cache_size == 4
    model.close()
    model.close()
    assert freed == [FAKE_HANDLE]


def test_ctor_quantization_override_uses_v2(fake_ctor):
    log, _ = fake_ctor
    rr.Reranker(REGISTRY_NAME, quantization="DYNAMIC").close()
    entry, (v2_opts, _) = log[0]
    assert entry == "create_v2"
    assert v2_opts.quantization == lib.LEMBED_QUANTIZATION_DYNAMIC


def test_ctor_unknown_quantization(fake_ctor):
    log, _ = fake_ctor
    with pytest.raises(ValueError, match="Unknown quantization"):
        rr.Reranker(REGISTRY_NAME, quantization="int3")
    assert log == []


def test_ctor_num_threads_is_deprecated(fake_ctor):
    log, _ = fake_ctor
    with pytest.warns(DeprecationWarning, match="num_threads"):
        rr.Reranker(REGISTRY_NAME, num_threads=6).close()
    assert log[0][1][0].num_threads == 6


def test_ctor_onnx_backend_does_not_fall_back(fake_ctor):
    log, _ = fake_ctor
    with pytest.raises(ModelNotFoundError):
        rr.Reranker("my-org/not-in-registry", backend="onnx")
    assert log == []


def test_ctor_auto_backend_gguf_file(fake_ctor):
    log, _ = fake_ctor
    rr.Reranker("models/reranker-q4.GGUF").close()
    entry, (path, _, _) = log[0]
    assert entry == "from_gguf"
    assert path == b"models/reranker-q4.GGUF"


def test_ctor_auto_backend_local_directory(fake_ctor, tmp_path):
    log, _ = fake_ctor
    rr.Reranker(str(tmp_path)).close()
    entry, (path, _, _) = log[0]
    assert entry == "from_path"
    assert path.decode("utf-8") == str(tmp_path)


def test_ctor_auto_backend_unknown_name_tries_gguf(fake_ctor):
    log, _ = fake_ctor
    rr.Reranker("my-org/not-in-registry").close()
    assert log[0][0] == "from_gguf"


# --------------------------------------------- methods on a fake handle ----


def test_methods_convert_c_results(fake_ctor, fake_lib):
    keep: list = []

    def c_str(text: bytes):
        buf = ffi.new("char[]", text)
        keep.append(buf)
        return buf

    calls: list = []

    def fake_rerank(ctx, query, docs, n, bs, result):
        calls.append((ffi.string(query), [ffi.string(docs[i]) for i in range(n)], bs))
        items = ffi.new("lembed_rerank_result_t[]", 2)
        keep.append(items)
        items[0].index, items[0].score = 1, 0.75
        items[1].index, items[1].score = 0, 0.25
        result.items = items
        result.count = 2
        return 0

    def fake_stats(ctx, s):
        s.base.texts_embedded = 10
        s.base.batches_run = 2
        s.base.avg_latency_ms = 1.5
        s.cache_hits = 3
        s.cache_misses = 7

    _, freed = fake_ctor
    proxy = rr.lib
    proxy._overrides.update(
        lembed_reranker_rerank=fake_rerank,
        lembed_rerank_results_free=lambda result: None,
        lembed_reranker_stats_v2=fake_stats,
        lembed_reranker_model_name=lambda ctx: c_str(b"my-reranker"),
        lembed_reranker_backend_name=lambda ctx: c_str(b"onnxruntime"),
        lembed_reranker_effective_provider=lambda ctx: c_str(b"CPU"),
    )

    with rr.Reranker(REGISTRY_NAME) as model:
        assert model.rerank("q", []) == []
        results = model.rerank("quéry", ["a", "b"], batch_size=4)
        assert [(r.index, r.score) for r in results] == [(1, 0.75), (0, 0.25)]
        assert calls == [("quéry".encode(), [b"a", b"b"], 4)]
        model.rerank("q", ["a"])
        assert calls[-1][2] == 0  # None means "constructor default"

        stats = model.stats()
        assert (stats.texts_embedded, stats.batches_run) == (10, 2)
        assert stats.avg_latency_ms == pytest.approx(1.5)
        assert (stats.cache_hits, stats.cache_misses) == (3, 7)

        assert model.name == "my-reranker"
        assert model.backend == "onnxruntime"
        assert model.provider == "cpu"
    assert freed == [FAKE_HANDLE]
