"""Ownership of a native handle: closed guard and finalizer.

Every class that owns one C handle (``TextEmbedding``, ``SparseTextEmbedding``,
``Reranker``, ``ImageEmbedding``, ``MultiVectorEmbedding``) inherits this mixin.
The handle lives in ``self._ctx``; ``None`` means closed.

* A public method that hands the handle to C calls ``_check_open()`` first, so
  a closed object raises ``LembedClosedError`` instead of a cffi ``TypeError``
  (issue #174).
* ``_own()`` registers a ``weakref.finalize`` that frees the handle when the
  object is collected or at interpreter exit (issue #175). ``close()`` runs the
  same finalizer: a finalizer runs at most once, so the handle can never be
  freed twice.

Auteur: David Orel
Version: 2.0.5

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

from .exceptions import LembedClosedError


class _NativeHandle:
    """Mixin for a class owning one native handle in ``self._ctx``."""

    # Class-level defaults: an object whose constructor failed before the
    # handle was created, or one built with ``cls.__new__``, reads as closed.
    _ctx: Any = None
    _finalizer: weakref.finalize | None = None
    _closed_error: type[LembedClosedError] = LembedClosedError

    def _own(self, ctx: Any, free_fn: Callable[[Any], None]) -> None:
        """Adopt a freshly created handle and register its finalizer.

        ``free_fn`` is the C free function itself (e.g.
        ``lib.lembed_text_embedding_free``), not a lookup done later: the
        finalizer may run at interpreter shutdown, when module globals can
        already be gone. The finalizer holds ``ctx`` and ``free_fn`` only,
        never ``self``, so it does not keep the object alive.
        """
        self._ctx = ctx
        self._finalizer = weakref.finalize(self, free_fn, ctx)

    def _check_open(self) -> Any:
        """Return the handle, or raise ``LembedClosedError`` if closed."""
        ctx = self._ctx
        if ctx is None:
            raise self._closed_error(f"{type(self).__name__} is closed")
        return ctx

    @property
    def closed(self) -> bool:
        """True once :meth:`close` has run (or the handle was never created)."""
        return self._ctx is None

    def close(self) -> None:
        """Release the native resources. Idempotent.

        Calling ``close()`` again, or using the object after it, never touches
        the freed handle: further calls are no-ops, and methods that need the
        model raise ``LembedClosedError``. A finalizer frees the handle when
        an unclosed object is garbage-collected or at interpreter exit; it is
        a safety net, not a replacement for ``close()`` or a ``with`` block,
        since collection time is not guaranteed.
        """
        finalizer = self._finalizer
        if finalizer is not None:
            # weakref.finalize runs its callback at most once, even if two
            # threads call close() together.
            finalizer()
        self._ctx = None
        self._finalizer = None
