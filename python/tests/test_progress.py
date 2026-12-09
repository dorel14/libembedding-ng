"""Tests for the show_download_progress default (#177).

Auteur: David Orel
SPDX-License-Identifier: MIT
"""

import sys

import pytest

from libembedding._progress import resolve_show_progress

_ENV_VARS = ("LIBEMBEDDING_NO_PROGRESS", "HF_HUB_DISABLE_PROGRESS_BARS")


class _Stream:
    """Minimal stderr stand-in whose isatty() answer is fixed."""

    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        if isinstance(self._tty, BaseException):
            raise self._tty
        return self._tty


@pytest.fixture
def clean_env(monkeypatch):
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize("tty", [True, False])
@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("env", [None, "LIBEMBEDDING_NO_PROGRESS", "HF_HUB_DISABLE_PROGRESS_BARS"])
def test_explicit_value_wins(clean_env, tty, explicit, env):
    clean_env.setattr(sys, "stderr", _Stream(tty))
    if env is not None:
        clean_env.setenv(env, "1")
    assert resolve_show_progress(explicit) is explicit


@pytest.mark.parametrize(("tty", "expected"), [(True, True), (False, False)])
def test_default_follows_tty(clean_env, tty, expected):
    clean_env.setattr(sys, "stderr", _Stream(tty))
    assert resolve_show_progress(None) is expected


@pytest.mark.parametrize("name", _ENV_VARS)
@pytest.mark.parametrize("value", ["1", "true", "TRUE", "Yes", "on", " On "])
def test_true_env_value_silences_tty(clean_env, name, value):
    clean_env.setattr(sys, "stderr", _Stream(True))
    clean_env.setenv(name, value)
    assert resolve_show_progress(None) is False


@pytest.mark.parametrize("name", _ENV_VARS)
@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "maybe"])
def test_other_env_value_keeps_tty_default(clean_env, name, value):
    clean_env.setattr(sys, "stderr", _Stream(True))
    clean_env.setenv(name, value)
    assert resolve_show_progress(None) is True


def test_missing_stderr_is_not_a_tty(clean_env):
    clean_env.setattr(sys, "stderr", None)
    assert resolve_show_progress(None) is False


def test_stderr_without_isatty_is_not_a_tty(clean_env):
    clean_env.setattr(sys, "stderr", object())
    assert resolve_show_progress(None) is False


@pytest.mark.parametrize("exc", [ValueError("closed"), OSError("bad fd")])
def test_failing_isatty_is_not_a_tty(clean_env, exc):
    clean_env.setattr(sys, "stderr", _Stream(exc))
    assert resolve_show_progress(None) is False


def test_pool_shows_progress_on_first_worker_only(monkeypatch):
    """A None default resolved to True must still reach only worker 0."""
    from libembedding import pool as pool_mod

    seen = []

    class _FakeEmbedding:
        dim = 4
        # The pool reports the first worker's quantization outcome.
        quantization = "none"
        quantization_reason = ""

        def __init__(self, *args, **kwargs):
            seen.append(kwargs["show_download_progress"])

        def close(self):
            pass

    monkeypatch.setattr(pool_mod, "TextEmbedding", _FakeEmbedding)
    monkeypatch.setattr(pool_mod, "resolve_show_progress", lambda value: True)
    p = pool_mod.TextEmbeddingPool("x", workers=3)
    p.close()
    assert seen == [True, False, False]
