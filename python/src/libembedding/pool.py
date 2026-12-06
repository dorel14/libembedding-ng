"""Multi-worker text embedding pool for maximum throughput."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from ._progress import resolve_show_progress
from .autotune import _do_autotune
from .exceptions import LembedClosedError
from .text_embedding import TextEmbedding


class TextEmbeddingPool:
    """Multi-worker text embedding pool for maximum throughput.

    Creates multiple TextEmbedding instances and distributes work across
    them using threads. The pool owns no native handle itself: each worker is
    a ``TextEmbedding`` with its own finalizer. Release them with
    :meth:`close` or a ``with`` block; once closed, :meth:`embed` raises
    ``LembedClosedError``.

    Args:
        model_name: Same as TextEmbedding.
        workers: Number of worker sessions (0 = auto with autotune).
        threads_per_worker: Threads per worker (default 1).
        batch_size: Internal batch size per worker.
        provider: Same as TextEmbedding.
        offline: Same as TextEmbedding.
        show_download_progress: Same as TextEmbedding; only the first worker
            shows the bar.
        autotune: If True, auto-tune workers/threads/batch.
        autotune_texts: Optional list of texts for autotune benchmark.
        cache_size: Size of LRU embedding cache per worker (0 = disabled).
        quantization: Override quantization mode ("none", "static", "dynamic").
        truncate_dim: Matryoshka truncation, same as TextEmbedding.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        workers: int = 0,
        threads_per_worker: int = 1,
        batch_size: int = 256,
        provider: str = "cpu",
        offline: bool = False,
        show_download_progress: bool | None = None,
        cache_dir: str | None = None,
        max_length: int = 0,
        dim: int = 0,
        pooling: str = "mean",
        autotune: bool = False,
        autotune_texts: list[str] | None = None,
        autotune_max_samples: int = 100,
        cache_size: int = 0,
        quantization: str | None = None,
        truncate_dim: int | None = None,
    ):
        if autotune:
            tuned = _do_autotune(
                model_name,
                provider,
                texts=autotune_texts,
                max_sample_size=autotune_max_samples,
            )
            n_workers = tuned.workers
            threads_per_worker = tuned.threads
            batch_size = tuned.batch_size
            print(
                f"Autotune: {n_workers} workers x {threads_per_worker} threads, batch={batch_size}"
            )
        else:
            n_workers = workers
            if n_workers <= 0:
                n_workers = min(os.cpu_count() or 4, 8)

        self._n_workers = n_workers
        self._dim = 0
        self._closed = False

        # Resolve None once: `None and i == 0` would stay None for every
        # worker, and each would then show its own bar on a terminal.
        show_progress = resolve_show_progress(show_download_progress)
        self._workers: list[TextEmbedding] = []
        for i in range(n_workers):
            worker = TextEmbedding(
                model_name,
                provider=provider,
                threads=threads_per_worker,
                batch_size=batch_size,
                offline=offline,
                show_download_progress=(show_progress and i == 0),
                cache_dir=cache_dir,
                max_length=max_length,
                dim=dim,
                pooling=pooling,
                cache_size=cache_size,
                quantization=quantization,
                truncate_dim=truncate_dim,
            )
            self._workers.append(worker)

        self._dim = self._workers[0].dim

    @property
    def dim(self) -> int:
        """Embedding dimension."""
        return self._dim

    @property
    def num_workers(self) -> int:
        """Number of worker sessions."""
        return self._n_workers

    @property
    def closed(self) -> bool:
        """True once :meth:`close` has run."""
        return self._closed

    def _check_open(self) -> None:
        if self._closed:
            raise LembedClosedError(f"{type(self).__name__} is closed")

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts using all workers."""
        self._check_open()
        n = len(texts)
        if n == 0:
            return np.empty((0, self._dim), dtype=np.float32)

        per_worker = (n + self._n_workers - 1) // self._n_workers
        chunks = []
        for i in range(self._n_workers):
            start = i * per_worker
            end = min(start + per_worker, n)
            if start < end:
                chunks.append(texts[start:end])

        results: list[np.ndarray] = [
            np.empty((0, self._dim), dtype=np.float32) for _ in range(len(chunks))
        ]

        def embed_chunk(idx: int, chunk: list[str]) -> None:
            results[idx] = self._workers[idx].embed(chunk)

        with ThreadPoolExecutor(max_workers=self._n_workers) as executor:
            futures = {
                executor.submit(embed_chunk, i, chunk): i
                for i, chunk in enumerate(chunks)
            }
            for future in as_completed(futures):
                future.result()

        return np.concatenate(results, axis=0)

    def close(self) -> None:
        """Release all worker sessions. Idempotent.

        Each worker's ``close()`` runs its finalizer, which frees a handle at
        most once, so closing the pool twice, or a worker being collected
        later, never frees twice. The finalizers are a safety net for a pool
        that is never closed, not a replacement for ``close()`` or ``with``.
        """
        self._closed = True
        for worker in self._workers:
            worker.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self) -> str:
        return f"TextEmbeddingPool(workers={self._n_workers}, dim={self._dim})"
