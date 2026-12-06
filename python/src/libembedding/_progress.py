"""Default for the ``show_download_progress`` option.

Auteur: David Orel
Version: 2.0.1

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import os
import sys

# Environment variables that silence the download progress bar when the
# caller left ``show_download_progress`` to its default (None).
_NO_PROGRESS_ENV = ("LIBEMBEDDING_NO_PROGRESS", "HF_HUB_DISABLE_PROGRESS_BARS")
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _env_true(name: str) -> bool:
    """True if the environment variable is set to a true value."""
    return os.environ.get(name, "").strip().lower() in _TRUE_VALUES


def _stderr_is_tty() -> bool:
    """True if ``sys.stderr`` is an interactive terminal.

    ``sys.stderr`` can be None (pythonw, some services) or a stream without
    ``isatty`` (a logging shim), and ``isatty`` itself can raise on a closed
    stream: all of these count as "not a terminal".
    """
    stream = sys.stderr
    isatty = getattr(stream, "isatty", None)
    if isatty is None:
        return False
    try:
        return bool(isatty())
    except (ValueError, OSError):
        return False


def resolve_show_progress(value: bool | None) -> bool:
    """Resolve ``show_download_progress`` to a bool.

    An explicit True or False is returned as is. None (the default) shows the
    bar only when stderr is a terminal and neither ``LIBEMBEDDING_NO_PROGRESS``
    nor ``HF_HUB_DISABLE_PROGRESS_BARS`` is set to a true value ("1", "true",
    "yes", "on", case-insensitive). A library or a service therefore stays
    quiet, while an interactive session keeps the bar.
    """
    if value is not None:
        return bool(value)
    if any(_env_true(name) for name in _NO_PROGRESS_ENV):
        return False
    return _stderr_is_tty()
