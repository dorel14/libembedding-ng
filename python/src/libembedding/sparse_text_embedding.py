"""High-level sparse text embedding API.

Auteur: David Orel
Version: 2.4.0
"""

from __future__ import annotations

import warnings

import numpy as np

from ._binding import ffi, lib
from ._lifecycle import _NativeHandle
from ._progress import resolve_show_progress
from ._status import check_status
from .exceptions import ModelNotFoundError
from .models import (
    _PROVIDER_MAP,
    _c_string,
    _desc_from_c,
    _is_local_path,
    list_sparse_models,
    resolve_sparse_model,
)
from .types import ModelDesc, SparseEmbedding, SparseTuningResult, Stats

_STORAGE_FORMAT_MAP = {
    "dict": lib.LEMBED_SPARSE_FORMAT_DICT,
    "index_order": lib.LEMBED_SPARSE_FORMAT_INDEX_ORDER,
}


def _storage_format(value: str) -> int:
    """Map a storage_format name to its C constant, or raise."""
    fmt = _STORAGE_FORMAT_MAP.get(value.lower())
    if fmt is None:
        raise ValueError(
            f"Unknown storage_format '{value}'. Use: {list(_STORAGE_FORMAT_MAP.keys())}"
        )
    return fmt


def _prune(embeddings: list[SparseEmbedding], ratio: float | None) -> list[SparseEmbedding]:
    """Keep, in each vector, the weights >= ratio * its largest weight."""
    if not ratio:
        return embeddings
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"prune_ratio must be in (0, 1], got {ratio}")
    out = []
    for e in embeddings:
        if e.values.size == 0:
            out.append(e)
            continue
        keep = e.values >= ratio * float(e.values.max())
        out.append(SparseEmbedding(indices=e.indices[keep], values=e.values[keep]))
    return out


def _build_options(
    *,
    provider: str,
    device_id: int,
    cache_dir,
    max_length: int,
    threads: int,
    batch_size: int | None,
    offline: bool,
    show_download_progress: bool | None,
    top_terms: int,
    min_weight: float,
    storage_format: str,
    workers: int = 0,
):
    """Fill a C options struct, returning it together with the cache_dir buffer.

    The buffer has to outlive the call that stores the pointer into the struct,
    so it is returned and kept on the instance. Shared by every constructor of
    SparseTextEmbedding so the three entry points cannot drift apart.
    """
    opts = lib.lembed_sparse_options_default()
    opts.provider = _PROVIDER_MAP[provider.lower()]
    opts.device_id = device_id
    cache_buf = ffi.new("char[]", cache_dir.encode("utf-8")) if cache_dir else ffi.NULL
    opts.cache_dir = cache_buf
    opts.max_length = max_length
    opts.num_threads = threads
    opts.batch_size = 0 if batch_size is None else batch_size
    opts.offline = int(offline)
    opts.show_download_progress = int(resolve_show_progress(show_download_progress))
    opts.top_k = top_terms
    opts.min_weight = min_weight
    opts.storage_format = _storage_format(storage_format)
    opts.workers = workers
    return opts, cache_buf


def _split_hf_resolve_url(url: str) -> tuple[str, str]:
    """``https://huggingface.co/<repo>/resolve/main/<file>`` -> (repo, file)."""
    marker = "/resolve/main/"
    head, sep, filename = url.partition(marker)
    prefix = "https://huggingface.co/"
    if not sep or not head.startswith(prefix) or not filename:
        raise ValueError(f"Not a HuggingFace resolve URL: {url}")
    return head[len(prefix):], filename


class SparseTextEmbedding(_NativeHandle):
    """Generate sparse vector embeddings (term weights) from text.

    Release the model with :meth:`close` or a ``with`` block. Once closed,
    methods that need the model raise ``LembedClosedError``.

    Two backends behind one API: ONNX Runtime from the model registry, and this
    library's own ggml runtime from a GGUF file. See :meth:`from_gguf` for the
    latter -- a local path ending in ``.gguf`` is routed to it automatically,
    and so is a sparse GGUF registry name such as ``"SPLADE-PP-En-v1-GGUF"``
    (downloaded from HuggingFace, Q8_0).

    Args:
        model_name: HuggingFace model name, sparse GGUF registry name
            (``"SPLADE-PP-En-v1-GGUF"``) or local directory / ``.gguf`` path.
        provider: Execution provider.
        cache_dir: Model cache directory.
        max_length: Max token length (0 = model default).
        threads: Number of threads (0 = auto: the physical cores the process
            may run on with ONNX; every logical CPU with GGUF, split two per
            worker). Affinity masks are respected, CPU quotas are not.
        batch_size: Internal batch size (default is backend-specific: 256 for
            ONNX and 16 for GGUF).
        offline: If True, use cached models only (default False).
        show_download_progress: Show download progress bar. None (default)
            shows it only when stderr is a terminal and neither
            ``LIBEMBEDDING_NO_PROGRESS`` nor ``HF_HUB_DISABLE_PROGRESS_BARS``
            is set to a true value.
        top_terms: Max number of terms to keep per document (0 = all).
        min_weight: Minimum weight threshold for pruning (0.0 = no pruning).
        storage_format: Output format - "dict" (default, sorted by weight desc),
            "index_order" (sorted by index asc).
        workers: GGUF only -- independent graphs sharing ``threads``
            (0 = auto, half the threads). Ignored by ONNX Runtime.
        num_threads: Deprecated; use ``threads``.
    """

    def __init__(
        self,
        model_name: str = "prithivida/Splade_PP_en_v1",
        *,
        provider: str = "cpu",
        device_id: int = 0,
        cache_dir: str | None = None,
        max_length: int = 0,
        threads: int = 0,
        batch_size: int | None = None,
        offline: bool = False,
        show_download_progress: bool | None = None,
        top_terms: int = 0,
        min_weight: float = 0.0,
        storage_format: str = "dict",
        workers: int = 0,
        num_threads: int | None = None,
    ):
        if num_threads is not None:
            warnings.warn(
                "num_threads is deprecated, use threads",
                DeprecationWarning,
                stacklevel=2,
            )
            threads = num_threads

        opts, self._cache_dir_buf = _build_options(
            provider=provider,
            device_id=device_id,
            cache_dir=cache_dir,
            max_length=max_length,
            threads=threads,
            batch_size=batch_size,
            offline=offline,
            show_download_progress=show_download_progress,
            top_terms=top_terms,
            min_weight=min_weight,
            storage_format=storage_format,
            workers=workers,
        )

        ctx_ptr = ffi.new("lembed_sparse_embedding_ctx_t **")

        # A sparse GGUF registry name ("SPLADE-PP-En-v1-GGUF") is matched
        # exactly, before the ONNX registry, whose partial matching would
        # otherwise take it for the ONNX model of the same family.
        gguf = lib.lembed_find_sparse_gguf_model(model_name.encode("utf-8"))
        if gguf != ffi.NULL:
            repo, filename = _split_hf_resolve_url(ffi.string(gguf.gguf_url).decode("utf-8"))
            check_status(
                lib.lembed_sparse_text_embedding_create_from_gguf_model(
                    repo.encode("utf-8"),
                    filename.encode("utf-8"),
                    ffi.addressof(opts),
                    ctx_ptr,
                )
            )
            self._finish(ctx_ptr, opts)
            return

        try:
            model_idx = resolve_sparse_model(model_name)
            opts.model = model_idx
            check_status(
                lib.lembed_sparse_text_embedding_create(ffi.addressof(opts), ctx_ptr)
            )
        except ModelNotFoundError:
            if _is_local_path(model_name):
                # A .gguf path is routed to the GGUF runtime by the C layer.
                check_status(
                    lib.lembed_sparse_text_embedding_create_from_path(
                        model_name.encode("utf-8"), ffi.addressof(opts), ctx_ptr
                    )
                )
            else:
                raise

        self._finish(ctx_ptr, opts)

    @classmethod
    def from_gguf(
        cls,
        path: str,
        *,
        max_length: int = 0,
        threads: int = 0,
        batch_size: int | None = None,
        top_terms: int = 0,
        min_weight: float = 0.0,
        storage_format: str = "dict",
        workers: int = 0,
        **kwargs,
    ) -> SparseTextEmbedding:
        """Load a SPLADE model from a local ``.gguf`` file.

        Runs on this library's own ggml graph, not on ONNX Runtime and not on
        llama.cpp. The file must carry an MLM/SPLADE head over a declared
        vocabulary; a dense GGUF is refused with a reason rather than accepted.

        Args:
            path: Path to the GGUF file.
            max_length: Max token length (0 = the model's own context length).
            threads: Total thread budget (0 = every logical CPU).
            batch_size: Internal batch size (default 16 for GGUF).
            top_terms: Max number of terms to keep per document (0 = all).
            min_weight: Minimum weight threshold for pruning (0.0 = no pruning).
            storage_format: "dict" or "index_order".
            workers: Independent graphs sharing ``threads`` (0 = auto, half the
                threads: one per physical core on a hyper-threaded CPU).
            **kwargs: ``provider``, ``device_id``, ``cache_dir``, ``offline``,
                ``show_download_progress`` -- accepted for signature symmetry.

        Returns:
            A SparseTextEmbedding backed by the GGUF runtime.
        """
        opts, cache_buf = _build_options(
            provider=kwargs.pop("provider", "cpu"),
            device_id=kwargs.pop("device_id", 0),
            cache_dir=kwargs.pop("cache_dir", None),
            max_length=max_length,
            threads=threads,
            batch_size=batch_size,
            offline=kwargs.pop("offline", False),
            show_download_progress=kwargs.pop("show_download_progress", None),
            top_terms=top_terms,
            min_weight=min_weight,
            storage_format=storage_format,
            workers=workers,
        )
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {sorted(kwargs)}")

        ctx_ptr = ffi.new("lembed_sparse_embedding_ctx_t **")
        check_status(
            lib.lembed_sparse_text_embedding_create_from_gguf_path(
                path.encode("utf-8"), ffi.addressof(opts), ctx_ptr
            )
        )
        obj = cls.__new__(cls)
        obj._cache_dir_buf = cache_buf
        obj._finish(ctx_ptr, opts)
        return obj

    @classmethod
    def from_gguf_model(
        cls,
        repo: str,
        filename: str,
        *,
        max_length: int = 0,
        threads: int = 0,
        batch_size: int | None = None,
        top_terms: int = 0,
        min_weight: float = 0.0,
        storage_format: str = "dict",
        workers: int = 0,
        **kwargs,
    ) -> SparseTextEmbedding:
        """Download a GGUF sparse model from HuggingFace and load it.

        Args:
            repo: HuggingFace repository, e.g. "cstr/splade-pp-en-v1-GGUF".
            filename: File name inside the repository, e.g.
                "splade-pp-en-v1-q8_0.gguf".
            max_length: Max token length (0 = the model's own context length).
            threads: Total thread budget (0 = every logical CPU).
            batch_size: Internal batch size (default 16 for GGUF).
            top_terms: Max number of terms to keep per document (0 = all).
            min_weight: Minimum weight threshold for pruning (0.0 = no pruning).
            storage_format: "dict" or "index_order".
            workers: Independent graphs sharing ``threads`` (0 = auto, half the
                threads: one per physical core on a hyper-threaded CPU).
            **kwargs: ``provider``, ``device_id``, ``cache_dir``, ``offline``,
                ``show_download_progress``.

        Returns:
            A SparseTextEmbedding backed by the GGUF runtime.
        """
        opts, cache_buf = _build_options(
            provider=kwargs.pop("provider", "cpu"),
            device_id=kwargs.pop("device_id", 0),
            cache_dir=kwargs.pop("cache_dir", None),
            max_length=max_length,
            threads=threads,
            batch_size=batch_size,
            offline=kwargs.pop("offline", False),
            show_download_progress=kwargs.pop("show_download_progress", None),
            top_terms=top_terms,
            min_weight=min_weight,
            storage_format=storage_format,
            workers=workers,
        )
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments: {sorted(kwargs)}")

        ctx_ptr = ffi.new("lembed_sparse_embedding_ctx_t **")
        check_status(
            lib.lembed_sparse_text_embedding_create_from_gguf_model(
                repo.encode("utf-8"),
                filename.encode("utf-8"),
                ffi.addressof(opts),
                ctx_ptr,
            )
        )
        obj = cls.__new__(cls)
        obj._cache_dir_buf = cache_buf
        obj._finish(ctx_ptr, opts)
        return obj

    def _finish(self, ctx_ptr, opts) -> None:
        """Adopt a freshly created context. Shared by the three constructors."""
        self._own(ctx_ptr[0], lib.lembed_sparse_text_embedding_free)
        self._batch_size = lib.lembed_sparse_text_embedding_desc(
            self._ctx
        ).batch_size
        self._sparse_opts = opts

    @staticmethod
    def list_supported_models(include_restricted: bool | None = None):
        """Return the sparse embedding models of the registry that can be loaded.

        See :meth:`Reranker.list_supported_models` for ``include_restricted``.
        """
        return list_sparse_models(include_restricted)

    @property
    def batch_size(self) -> int:
        """Configured internal batch size."""
        return self._batch_size

    def embed(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
        top_terms: int | None = None,
        min_weight: float | None = None,
        storage_format: str | None = None,
        prune_ratio: float | None = None,
    ) -> list[SparseEmbedding]:
        """Embed texts into sparse vectors.

        For an asymmetric model (``inference_free_queries`` is True), this
        encodes documents; encode the queries with ``query_embed()``.

        Args:
            texts: List of strings to embed.
            batch_size: Batch size override (None = use constructor default).
            top_terms: Override max terms per document (None = use constructor value).
            min_weight: Override minimum weight threshold (None = use constructor value).
            storage_format: Override output format - "dict" or "index_order"
                (None = use constructor value).
            prune_ratio: Keep only the weights of at least this fraction of the
                vector's largest weight (None or 0 = keep all). The OpenSearch
                models use 0.1: on French Alloprof it halves the terms per
                document (209 -> 114) for -0.1 point of nDCG@10.

        Returns:
            List of SparseEmbedding with indices (int32) and values (float32).
        """
        ctx = self._check_open()
        n = len(texts)
        if n == 0:
            return []

        bs = self._batch_size if batch_size is None else batch_size
        _buffers, c_texts = self._c_texts(texts)  # the buffers live until the call returns
        sparse_opts_ptr = self._call_opts(top_terms, min_weight, storage_format)

        result = ffi.new("lembed_sparse_embeddings_t *")
        # cffi releases the GIL for the duration of the C call on its own.
        check_status(
            lib.lembed_sparse_text_embedding_embed(
                ctx, c_texts, n, bs, sparse_opts_ptr, result
            )
        )
        return _prune(self._take(result), prune_ratio)

    def query_embed(
        self,
        texts: list[str],
        *,
        top_terms: int | None = None,
        min_weight: float | None = None,
        storage_format: str | None = None,
    ) -> list[SparseEmbedding]:
        """Embed search queries.

        With an asymmetric model that ships IDF weights
        (``inference_free_queries`` is True, e.g.
        opensearch-neural-sparse-encoding-*), no model runs: a query is its
        own distinct tokens, special tokens excluded, each weighted by its
        IDF. That is how those models were trained, and it is much better
        than encoding queries with the model (French Alloprof: nDCG@10 0.549
        against 0.495). For every other model this is ``embed(texts)``.

        Args:
            texts: Queries.
            top_terms, min_weight, storage_format: As in ``embed()``.

        Returns:
            List of SparseEmbedding with indices (int32) and values (float32).
        """
        ctx = self._check_open()
        if not self.inference_free_queries:
            return self.embed(texts, top_terms=top_terms, min_weight=min_weight,
                              storage_format=storage_format)
        n = len(texts)
        if n == 0:
            return []
        _buffers, c_texts = self._c_texts(texts)  # the buffers live until the call returns
        sparse_opts_ptr = self._call_opts(top_terms, min_weight, storage_format)
        result = ffi.new("lembed_sparse_embeddings_t *")
        check_status(
            lib.lembed_sparse_text_embedding_embed_query(
                ctx, c_texts, n, sparse_opts_ptr, result
            )
        )
        return self._take(result)

    @property
    def inference_free_queries(self) -> bool:
        """True when the model has IDF weights for queries (``query_embed()``
        then runs no model), as the OpenSearch asymmetric models do."""
        return bool(lib.lembed_sparse_text_embedding_has_query_idf(self._check_open()))

    @staticmethod
    def _c_texts(texts: list[str]):
        # The char[] buffers must outlive the call: return them with the array.
        c_strs = [ffi.new("char[]", t.encode("utf-8")) for t in texts]
        return c_strs, ffi.new("char*[]", c_strs)

    def _call_opts(self, top_terms, min_weight, storage_format):
        """Per-call overrides, or NULL to use the context's values."""
        if top_terms is None and min_weight is None and storage_format is None:
            return ffi.NULL
        sparse_opts_ptr = ffi.new("lembed_sparse_options_t *")
        sparse_opts = sparse_opts_ptr[0]
        # Copy current context options as base
        sparse_opts.top_k = self._sparse_opts.top_k
        sparse_opts.min_weight = self._sparse_opts.min_weight
        sparse_opts.storage_format = self._sparse_opts.storage_format
        # Apply overrides
        if top_terms is not None:
            sparse_opts.top_k = top_terms
        if min_weight is not None:
            sparse_opts.min_weight = min_weight
        if storage_format is not None:
            sparse_opts.storage_format = _storage_format(storage_format)
        return sparse_opts_ptr

    @staticmethod
    def _take(result) -> list[SparseEmbedding]:
        """Copy a C result into numpy arrays, then free it."""
        try:
            embeddings = []
            for i in range(result.count):
                item = result.items[i]
                indices = np.frombuffer(
                    ffi.buffer(item.indices, item.length * 4), dtype=np.int32
                ).copy()
                values = np.frombuffer(
                    ffi.buffer(item.values, item.length * 4), dtype=np.float32
                ).copy()
                embeddings.append(SparseEmbedding(indices=indices, values=values))
            return embeddings
        finally:
            lib.lembed_sparse_embeddings_free(result)

    def info(self) -> ModelDesc:
        """Return runtime model descriptor."""
        desc_ptr = lib.lembed_sparse_text_embedding_desc(self._check_open())
        return _desc_from_c(
            desc_ptr, backend=self.backend, effective_provider=self.provider
        )

    @property
    def backend(self) -> str:
        """Runtime serving the model: ``"onnxruntime"`` or ``"ggml-sparse"``.

        ``"ggml-sparse"`` is the library's own ggml runtime for GGUF SPLADE
        models, not llama.cpp.
        """
        return _c_string(
            lib.lembed_sparse_text_embedding_backend_name(self._check_open())
        )

    @property
    def provider(self) -> str:
        """Execution provider in use, lowercase (``"cpu"``, ``"cuda"``...).

        A provider other than ``"cpu"`` that cannot be attached raises
        ``UnsupportedError`` at construction. ``"ggml-sparse"`` reports ``"cpu"``.
        """
        return _c_string(
            lib.lembed_sparse_text_embedding_effective_provider(self._check_open())
        ).lower()

    @property
    def name(self) -> str:
        """Model name or local path."""
        name_ptr = lib.lembed_sparse_text_embedding_model_name(self._check_open())
        return (
            ffi.string(name_ptr).decode("utf-8", errors="replace") if name_ptr else ""
        )

    def stats(self) -> Stats:
        """Return runtime usage statistics."""
        ctx = self._check_open()
        s = ffi.new("lembed_stats_v2_t *")
        lib.lembed_sparse_text_embedding_stats_v2(ctx, s)
        return Stats(
            texts_embedded=s.base.texts_embedded,
            batches_run=s.base.batches_run,
            avg_latency_ms=s.base.avg_latency_ms,
            cache_hits=s.cache_hits,
            cache_misses=s.cache_misses,
        )

    def set_max_batch_tokens(self, max_batch_tokens: int) -> None:
        """Set the token budget per batch of the GGUF runtime (0 = no cap).

        Apply the ``max_batch_tokens`` of :func:`sparse_autotune` with it.
        Raises for a model that is not run by the GGUF runtime.
        """
        check_status(
            lib.lembed_sparse_text_embedding_set_max_batch_tokens(
                self._check_open(), max_batch_tokens
            )
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def sparse_autotune(
    model_name: str = "prithivida/Splade_PP_en_v1",
    *,
    full: bool = False,
) -> SparseTuningResult:
    """Run auto-tuning to find optimal sparse embedding configuration.

    Args:
        model_name: Model name (e.g. "prithivida/Splade_PP_en_v1"), the sparse
            GGUF registry name ("SPLADE-PP-En-v1-GGUF", must be cached
            locally) or a local ``.gguf`` path. The backend follows the name,
            as in :class:`SparseTextEmbedding`.
        full: If True, run the FULL grid, else the QUICK one

    Returns:
        SparseTuningResult with the optimal threads and batch_size. For a GGUF
        model it also carries ``workers`` and ``max_batch_tokens``, and never
        describes a configuration slower than the default one. top_k,
        min_weight and storage_format change the output vectors, so they are
        not tuned: they report the model defaults. ``from_cache`` is True when
        the result came from the tune cache without running a benchmark.

    Example:
        >>> result = sparse_autotune("prithivida/Splade_PP_en_v1")
        >>> print(f"Optimal: threads={result.threads}, batch={result.batch_size}")
    """
    mode = lib.LEMBED_AUTOTUNE_FULL if full else lib.LEMBED_AUTOTUNE_QUICK
    result = ffi.new("lembed_sparse_tuning_result_v2_t *")

    # Resolve model code
    code = model_name
    models = list_sparse_models()
    for m in models:
        if model_name in (m.model_name, m.model_code):
            code = m.model_code
            break

    check_status(lib.lembed_sparse_autotune_v2(code.encode("utf-8"), mode, result))

    base = result.base
    return SparseTuningResult(
        top_k=base.top_k,
        min_weight=base.min_weight,
        storage_format=base.storage_format,
        threads=base.threads,
        batch_size=base.batch_size,
        throughput_docs_sec=base.throughput_docs_sec,
        latency_ms=base.latency_ms,
        memory_mb=base.memory_mb,
        workers=result.workers,
        max_batch_tokens=result.max_batch_tokens,
        from_cache=bool(result.from_cache),
    )


def sparse_best_config(
    model_name: str = "prithivida/Splade_PP_en_v1",
    texts: list[str] | None = None,
) -> SparseTuningResult:
    """Find optimal sparse configuration by benchmarking variants.

    .. deprecated::
        Prefer :func:`sparse_autotune`. This function picks ``top_k`` and
        ``min_weight`` by throughput, which changes which terms come out and so
        trades recall for speed. :func:`sparse_autotune` tunes threads and
        batch size only and leaves the vectors unchanged.

    Args:
        model_name: Model name or local path.
        texts: Optional list of sample texts for benchmarking.

    Returns:
        SparseTuningResult with optimal top_k, min_weight, storage_format.

    Example:
        >>> result = sparse_best_config("prithivida/Splade_PP_en_v1")
        >>> print(f"Optimal: top_k={result.top_k}, storage={result.storage_format}")
    """
    if texts is None:
        texts = [
            "Machine learning is a subset of artificial intelligence",
            "The quick brown fox jumps over the lazy dog",
            "Embeddings are dense vector representations of text",
            "Natural language processing understanding text semantics",
            "Deep learning models learn hierarchical representations",
        ]

    n = len(texts)
    encoded = [t.encode("utf-8") for t in texts]
    c_strs = [ffi.new("char[]", e) for e in encoded]
    c_texts = ffi.new("char*[]", c_strs)

    result = ffi.new("lembed_sparse_tuning_result_t *")
    check_status(
        lib.lembed_sparse_best_config(
            model_name.encode("utf-8"), c_texts, n, result
        )
    )

    return SparseTuningResult(
        top_k=result.top_k,
        min_weight=result.min_weight,
        storage_format=result.storage_format,
        threads=result.threads,
        batch_size=result.batch_size,
        throughput_docs_sec=result.throughput_docs_sec,
        latency_ms=result.latency_ms,
        memory_mb=result.memory_mb,
    )








