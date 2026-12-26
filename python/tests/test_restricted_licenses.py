# SPDX-License-Identifier: MIT
"""Registry models under a licence that is not MIT-compatible (decision D4).

jinaai/jina-reranker-v2-base-multilingual (CC-BY-NC-4.0) and
google/embeddinggemma-300m (Gemma Terms of Use) stay in the enums for ABI
reasons but are refused unless LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES=1.
No network: the refusal happens before any download, and the opt-in case runs
offline with an empty cache, so it fails later, on the download.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import libembedding
from libembedding._binding import ffi, lib
from libembedding.models import resolve_reranker_model, resolve_text_model

CASES = [
    ("reranker", "jinaai/jina-reranker-v2-base-multilingual", "CC-BY-NC-4.0"),
    ("text", "google/embeddinggemma-300m", "Gemma Terms of Use"),
]


def _ensure(kind, name, cache_dir):
    out = ffi.new("char **")
    if kind == "reranker":
        status = lib.lembed_ensure_reranker_model(
            resolve_reranker_model(name), str(cache_dir).encode(), 0, 1, out)
    else:
        status = lib.lembed_ensure_text_model(
            resolve_text_model(name), str(cache_dir).encode(), 0, 1, out)
    message = ffi.string(lib.lembed_last_error()).decode("utf-8", "replace")
    return status, message


@pytest.mark.parametrize("kind,name,licence", CASES)
def test_refused_by_default(kind, name, licence, tmp_path, monkeypatch):
    monkeypatch.delenv("LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES", raising=False)
    status, message = _ensure(kind, name, tmp_path)
    assert status == lib.LEMBED_ERROR_UNSUPPORTED
    assert licence in message
    assert "LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES=1" in message
    assert not any(tmp_path.iterdir())  # nothing downloaded


_CHILD = """
import json, sys
from libembedding._binding import ffi, lib
from libembedding.models import resolve_reranker_model
out = ffi.new("char **")
status = lib.lembed_ensure_reranker_model(
    resolve_reranker_model(sys.argv[1]), sys.argv[2].encode(), 0, 1, out)
print(json.dumps([status, ffi.string(lib.lembed_last_error()).decode("utf-8", "replace")]))
"""


# Registry code of each restricted entry (embeddinggemma is downloaded from the
# onnx-community repository, which is what model_code holds).
_LISTINGS = [
    (libembedding.list_reranker_models, "jinaai/jina-reranker-v2-base-multilingual",
     "CC-BY-NC-4.0"),
    (libembedding.list_text_models, "onnx-community/embeddinggemma-300m-ONNX",
     "Gemma Terms of Use"),
]


@pytest.mark.parametrize("list_fn,code,licence", _LISTINGS)
def test_listing_hides_restricted_by_default(list_fn, code, licence, monkeypatch):
    # #201: a model picker built on the registry must not offer a model that
    # create() refuses. The C library is checked too (not only os.environ),
    # since a Windows Debug DLL may not see a variable deleted after loading.
    monkeypatch.delenv("LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES", raising=False)
    if libembedding.restricted_licenses_allowed():
        pytest.skip("the library still sees LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES")
    listed = list_fn()
    assert code not in {m.model_code for m in listed}
    assert not any(m.restricted for m in listed)
    assert all(m.license == "" for m in listed)


def _size_limited():
    """On Android and iOS, list_*_models() also leaves out every model above the
    mobile download limit (150 MB), and both restricted models are above it: the
    listings cannot show them there, whatever include_restricted says."""
    return libembedding.mobile_model_limit_mb() > 0


@pytest.mark.parametrize("list_fn,code,licence", _LISTINGS)
def test_listing_include_restricted(list_fn, code, licence):
    by_code = {m.model_code: m for m in list_fn(include_restricted=True)}
    # Every unrestricted entry has no licence string, on every platform.
    others = [m for c, m in by_code.items() if c != code and not m.restricted]
    assert others and all(m.license == "" for m in others)
    if _size_limited():
        pytest.skip("above the mobile size limit, hidden on this platform")
    assert code in by_code
    assert by_code[code].restricted is True
    assert by_code[code].license == licence


def test_listing_exclude_overrides_env(monkeypatch):
    monkeypatch.setenv("LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES", "1")
    codes = {m.model_code for m in libembedding.list_reranker_models(include_restricted=False)}
    assert _LISTINGS[0][1] not in codes


def test_reranker_list_supported_models_follows():
    hidden = {m.model_code for m in libembedding.Reranker.list_supported_models(False)}
    shown = {m.model_code for m in libembedding.Reranker.list_supported_models(True)}
    assert _LISTINGS[0][1] not in hidden
    if _size_limited():
        pytest.skip("above the mobile size limit, hidden on this platform")
    assert _LISTINGS[0][1] in shown


def test_c_license_restriction():
    licence = ffi.new("const char **")
    detail = ffi.new("const char **")
    assert lib.lembed_model_license_restriction(
        b"jinaai/jina-reranker-v2-base-multilingual", licence, detail) == 1
    assert ffi.string(licence[0]).decode() == "CC-BY-NC-4.0"
    assert ffi.string(detail[0])
    assert lib.lembed_model_license_restriction(b"BAAI/bge-reranker-base", licence, detail) == 0
    assert lib.lembed_model_license_restriction(ffi.NULL, ffi.NULL, ffi.NULL) == 0


_CHILD_LIST = """
import json
import libembedding
print(json.dumps([libembedding.restricted_licenses_allowed(),
                  [m.model_code for m in libembedding.list_reranker_models()]]))
"""


@pytest.mark.skipif(not sys.executable, reason="needs a child Python process")
def test_listing_follows_opt_in_env():
    env = dict(os.environ, LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES="1")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(libembedding.__file__).resolve().parent.parent)] + [p for p in sys.path if p]
    )
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_LIST], env=env, capture_output=True,
        text=True, timeout=60, check=True,
    )
    allowed, codes = json.loads(proc.stdout.strip().splitlines()[-1])
    assert allowed is True
    if _size_limited():
        pytest.skip("above the mobile size limit, hidden on this platform")
    assert _LISTINGS[0][1] in codes


@pytest.mark.skipif(not sys.executable, reason="needs a child Python process")
def test_opt_in_lets_it_through(tmp_path):
    # Child process: a Windows Debug DLL does not see os.environ changes made
    # after it loaded. Offline with an empty cache, the opt-in turns the
    # licence refusal into the ordinary "not in cache" download error.
    env = dict(os.environ, LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES="1")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(libembedding.__file__).resolve().parent.parent)] + [p for p in sys.path if p]
    )
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, CASES[0][1], str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=60, check=True,
    )
    status, message = json.loads(proc.stdout.strip().splitlines()[-1])
    # The licence refusal is gone either way; on mobile, the size limit refuses
    # the model next, before any download.
    assert "CC-BY-NC" not in message
    if _size_limited():
        assert status == lib.LEMBED_ERROR_UNSUPPORTED
    else:
        assert status == lib.LEMBED_ERROR_DOWNLOAD
