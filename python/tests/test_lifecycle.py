"""Lifecycle of the classes owning a native handle (issues #174 and #175).

* After ``close()``, every public method that needs the model raises
  ``LembedClosedError`` before any C call (#174).
* ``close()`` is idempotent and a ``weakref.finalize`` frees the handle of an
  object that is dropped without ``close()``, exactly once (#175).

The offline tests need no model: a closed object is built with ``__new__``, and
the finalizer is exercised with a fake handle and a counting free function. The
model tests count the real free calls through a proxy of the module's ``lib``;
they use the local cache only (``offline=True``) and skip when it is empty.

Auteur: David Orel
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import gc
import weakref

import pytest

import libembedding
from libembedding import (
    ImageEmbedding,
    LembedClosedError,
    LembedError,
    MultiVectorEmbedding,
    Reranker,
    SparseTextEmbedding,
    TextEmbedding,
    TextEmbeddingPool,
)
from libembedding import image_embedding as image_mod
from libembedding import multivector as multivector_mod
from libembedding import reranker as reranker_mod
from libembedding import sparse_text_embedding as sparse_mod
from libembedding import text_embedding as text_mod
from libembedding.exceptions import DownloadError

# --------------------------------------------------------------- exception ----


def test_closed_error_hierarchy_and_export() -> None:
    assert issubclass(LembedClosedError, LembedError)
    assert issubclass(LembedClosedError, RuntimeError)
    assert "LembedClosedError" in libembedding.__all__
    assert libembedding.exceptions.LembedClosedError is LembedClosedError
    err = LembedClosedError("TextEmbedding is closed")
    assert str(err) == "TextEmbedding is closed"
    assert err.status_code == -1


# ------------------------------------------- closed guard, no model needed ----

HANDLE_CLASSES = [
    TextEmbedding,
    SparseTextEmbedding,
    Reranker,
    ImageEmbedding,
    MultiVectorEmbedding,
]


def _noop_callback(*_args) -> None:
    pass


# (class, label, call). Every public method or property that reaches the
# native handle; ``list()`` drains the iterator-returning ones.
CLOSED_CALLS = [
    (TextEmbedding, "embed", lambda m: m.embed(["x"])),
    (TextEmbedding, "embed_empty", lambda m: m.embed([])),
    (TextEmbedding, "embed_bytes", lambda m: m.embed_bytes(["x"])),
    (TextEmbedding, "embed_iter", lambda m: m.embed_iter(["x"])),
    (TextEmbedding, "embed_stream", lambda m: m.embed_stream(["x"], _noop_callback)),
    (TextEmbedding, "embed_batched", lambda m: m.embed_batched(["x"])),
    (TextEmbedding, "stats", lambda m: m.stats()),
    (TextEmbedding, "info", lambda m: m.info()),
    (TextEmbedding, "backend", lambda m: m.backend),
    (TextEmbedding, "provider", lambda m: m.provider),
    (SparseTextEmbedding, "embed", lambda m: m.embed(["x"])),
    (SparseTextEmbedding, "embed_empty", lambda m: m.embed([])),
    (SparseTextEmbedding, "stats", lambda m: m.stats()),
    (SparseTextEmbedding, "info", lambda m: m.info()),
    (SparseTextEmbedding, "backend", lambda m: m.backend),
    (SparseTextEmbedding, "provider", lambda m: m.provider),
    (SparseTextEmbedding, "name", lambda m: m.name),
    (SparseTextEmbedding, "set_max_batch_tokens", lambda m: m.set_max_batch_tokens(0)),
    (Reranker, "rerank", lambda m: m.rerank("q", ["d"])),
    (Reranker, "rerank_empty", lambda m: m.rerank("q", [])),
    (Reranker, "stats", lambda m: m.stats()),
    (Reranker, "info", lambda m: m.info()),
    (Reranker, "backend", lambda m: m.backend),
    (Reranker, "provider", lambda m: m.provider),
    (Reranker, "name", lambda m: m.name),
    (ImageEmbedding, "embed_files", lambda m: m.embed_files(["a.png"])),
    (ImageEmbedding, "embed_bytes", lambda m: m.embed_bytes([b"x"])),
    (ImageEmbedding, "stats", lambda m: m.stats()),
    (ImageEmbedding, "info", lambda m: m.info()),
    (ImageEmbedding, "backend", lambda m: m.backend),
    (ImageEmbedding, "provider", lambda m: m.provider),
    (ImageEmbedding, "name", lambda m: m.name),
    (MultiVectorEmbedding, "embed", lambda m: m.embed(["x"])),
    (MultiVectorEmbedding, "embed_empty", lambda m: m.embed([])),
    (MultiVectorEmbedding, "embed_ragged", lambda m: m.embed_ragged(["x"])),
    (MultiVectorEmbedding, "query_embed", lambda m: m.query_embed("q")),
    (MultiVectorEmbedding, "passage_embed", lambda m: m.passage_embed(["x"])),
    (MultiVectorEmbedding, "stats", lambda m: m.stats()),
    (MultiVectorEmbedding, "info", lambda m: m.info()),
    (MultiVectorEmbedding, "dim", lambda m: m.dim),
    (MultiVectorEmbedding, "backend", lambda m: m.backend),
]


def _closed_instance(cls):
    """An instance with no handle, as after close(), built without a model."""
    return cls.__new__(cls)


@pytest.mark.parametrize(
    ("cls", "call"),
    [(c, f) for c, _, f in CLOSED_CALLS],
    ids=[f"{c.__name__}.{label}" for c, label, _ in CLOSED_CALLS],
)
def test_closed_method_raises(cls, call) -> None:
    obj = _closed_instance(cls)
    with pytest.raises(LembedClosedError, match=f"^{cls.__name__} is closed$"):
        call(obj)


def test_every_class_is_covered() -> None:
    assert {c for c, _, _ in CLOSED_CALLS} == set(HANDLE_CLASSES)


def test_multivector_closed_error_is_still_a_value_error() -> None:
    """Up to 2.0.0 a closed MultiVectorEmbedding raised ValueError."""
    obj = _closed_instance(MultiVectorEmbedding)
    with pytest.raises(ValueError):
        obj.embed(["x"])


@pytest.mark.parametrize("cls", HANDLE_CLASSES, ids=lambda c: c.__name__)
def test_closed_property_and_double_close(cls) -> None:
    obj = _closed_instance(cls)
    assert obj.closed
    obj.close()
    obj.close()
    assert obj.closed


def test_pool_closed_guard() -> None:
    pool = TextEmbeddingPool.__new__(TextEmbeddingPool)
    pool._workers = []
    pool._closed = False
    assert not pool.closed
    pool.close()
    pool.close()
    assert pool.closed
    with pytest.raises(LembedClosedError, match="^TextEmbeddingPool is closed$"):
        pool.embed(["x"])
    with pytest.raises(LembedClosedError):
        pool.embed([])


# ---------------------------------------- finalizer, fake handle, no model ----


class _FakeHandle:
    """Stands for a native pointer: only its identity matters."""


@pytest.mark.parametrize("cls", HANDLE_CLASSES, ids=lambda c: c.__name__)
def test_close_runs_the_free_function_once(cls) -> None:
    freed: list[object] = []
    handle = _FakeHandle()
    obj = cls.__new__(cls)
    obj._own(handle, freed.append)
    assert not obj.closed
    obj.close()
    obj.close()
    assert obj.closed
    assert freed == [handle]
    # Collecting the object afterwards frees nothing more.
    del obj
    gc.collect()
    assert freed == [handle]


@pytest.mark.parametrize("cls", HANDLE_CLASSES, ids=lambda c: c.__name__)
def test_finalizer_frees_a_dropped_instance(cls) -> None:
    freed: list[object] = []
    handle = _FakeHandle()
    obj = cls.__new__(cls)
    obj._own(handle, freed.append)
    ref = weakref.ref(obj)
    # The finalizer holds the handle and the free function, not the object.
    assert obj._finalizer is not None and obj._finalizer.atexit
    del obj
    gc.collect()
    assert ref() is None
    assert freed == [handle]


# -------------------------------------------------- real models, cache only ----


class _CountingLib:
    """Proxy of the cffi ``lib`` counting the calls to one free function.

    The call is forwarded to the real function, so the native handle really is
    released. Installed on the module the class looks ``lib`` up from.
    """

    def __init__(self, real, free_name: str):
        self._real = real
        self._free_name = free_name
        self.freed: list[object] = []

    def __getattr__(self, name: str):
        attr = getattr(self._real, name)
        if name != self._free_name:
            return attr

        def free(ctx):
            self.freed.append(ctx)
            attr(ctx)

        return free


def _build_or_skip(factory):
    try:
        return factory()
    except DownloadError:
        pytest.skip("model not in the local cache")


# (label, module, free function, factory, one real call on an open model)
REAL_MODELS = [
    (
        "TextEmbedding",
        text_mod,
        "lembed_text_embedding_free",
        lambda: TextEmbedding(
            "BAAI/bge-small-en-v1.5", offline=True, show_download_progress=False
        ),
        lambda m: m.embed(["hello"]),
    ),
    (
        "SparseTextEmbedding",
        sparse_mod,
        "lembed_sparse_text_embedding_free",
        lambda: SparseTextEmbedding(
            "prithivida/Splade_PP_en_v1", offline=True, show_download_progress=False
        ),
        lambda m: m.embed(["hello"]),
    ),
    (
        "Reranker",
        reranker_mod,
        "lembed_reranker_free",
        lambda: Reranker(
            "BAAI/bge-reranker-base", offline=True, show_download_progress=False
        ),
        lambda m: m.rerank("q", ["d"]),
    ),
    (
        "ImageEmbedding",
        image_mod,
        "lembed_image_embedding_free",
        lambda: ImageEmbedding(
            "Qdrant/clip-ViT-B-32-vision", offline=True, show_download_progress=False
        ),
        lambda m: m.info(),
    ),
    (
        "MultiVectorEmbedding",
        multivector_mod,
        "lembed_multivector_free",
        lambda: MultiVectorEmbedding(
            "answerdotai/answerai-colbert-small-v1", offline=True
        ),
        lambda m: m.embed(["hello"]),
    ),
]


@pytest.mark.network
@pytest.mark.parametrize(
    ("module", "free_name", "factory", "use"),
    [r[1:] for r in REAL_MODELS],
    ids=[r[0] for r in REAL_MODELS],
)
def test_real_model_lifecycle(monkeypatch, module, free_name, factory, use) -> None:
    counting = _CountingLib(module.lib, free_name)
    monkeypatch.setattr(module, "lib", counting)

    model = _build_or_skip(factory)
    assert not model.closed
    use(model)
    model.close()
    model.close()
    assert model.closed
    assert len(counting.freed) == 1
    with pytest.raises(LembedClosedError):
        use(model)
    del model
    gc.collect()
    assert len(counting.freed) == 1

    # Dropped without close(): the finalizer frees it.
    dropped = factory()
    ref = weakref.ref(dropped)
    del dropped
    gc.collect()
    assert ref() is None
    assert len(counting.freed) == 2


@pytest.mark.network
def test_text_constructor_failure_frees_once(monkeypatch) -> None:
    """truncate_dim above the model dimension closes inside __init__."""
    counting = _CountingLib(text_mod.lib, "lembed_text_embedding_free")
    monkeypatch.setattr(text_mod, "lib", counting)
    with pytest.raises(ValueError, match="truncate_dim"):
        _build_or_skip(
            lambda: TextEmbedding(
                "BAAI/bge-small-en-v1.5",
                offline=True,
                show_download_progress=False,
                truncate_dim=100_000,
            )
        )
    gc.collect()
    assert len(counting.freed) == 1


@pytest.mark.network
def test_pool_closes_each_worker_once(monkeypatch) -> None:
    counting = _CountingLib(text_mod.lib, "lembed_text_embedding_free")
    monkeypatch.setattr(text_mod, "lib", counting)

    pool = _build_or_skip(
        lambda: TextEmbeddingPool(
            "BAAI/bge-small-en-v1.5",
            workers=2,
            offline=True,
            show_download_progress=False,
        )
    )
    assert pool.embed(["a", "b", "c"]).shape[0] == 3
    workers = list(pool._workers)
    pool.close()
    pool.close()
    assert pool.closed
    assert all(w.closed for w in workers)
    assert len(counting.freed) == 2
    with pytest.raises(LembedClosedError):
        pool.embed(["x"])
    del pool, workers
    gc.collect()
    assert len(counting.freed) == 2
