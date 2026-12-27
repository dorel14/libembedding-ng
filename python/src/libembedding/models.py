"""Model name resolution and registry queries.

Auteur: Adib Mohsin (pacifio/libembedding), David Orel
Version: 2.4.0
"""

from __future__ import annotations

import os

from ._binding import ffi, lib
from ._status import check_status
from .exceptions import ModelNotFoundError
from .types import ModelDesc, ModelInfo

_PROVIDER_MAP = {
    "cpu": 0,
    "cuda": 1,
    "coreml": 2,
    "directml": 3,
    "tensorrt": 4,
    "llama": 5,
    "llamacpp": 5,
}

_PROVIDER_NAMES = {v: k for k, v in _PROVIDER_MAP.items()}
# Prefer "llama" for provider value 5
_PROVIDER_NAMES[5] = "llama"

_POOLING_NAMES = {0: "cls", 1: "mean", 2: "max"}
_POOLING_ENUM = {"cls": 0, "mean": 1}  # "max" is reported (sparse), not an option

_QUANTIZATION_NAMES = {
    0: "none",
    1: "static",
    2: "dynamic",
    3: "auto",
    4: "fp16",
}
_QUANTIZATION_ENUM = {
    "none": 0,
    "static": 1,
    "dynamic": 2,
    "auto": 3,
    "fp16": 4,
}


def _model_info_from_c(info) -> ModelInfo:
    licence_ptr = ffi.new("const char **")
    restricted = bool(
        lib.lembed_model_license_restriction(info.model_code, licence_ptr, ffi.NULL)
    )
    return ModelInfo(
        model_name=ffi.string(info.model_name).decode(),
        model_code=ffi.string(info.model_code).decode(),
        model_file=ffi.string(info.model_file).decode(),
        description=ffi.string(info.description).decode(),
        dim=info.dim,
        max_tokens=info.max_tokens,
        pooling=_POOLING_NAMES.get(info.pooling, "unknown"),
        quantization=_QUANTIZATION_NAMES.get(info.quantization, "unknown"),
        download_size_mb=lib.lembed_model_download_size_mb(
            info.model_code, info.model_file
        ),
        restricted=restricted,
        license=ffi.string(licence_ptr[0]).decode() if restricted else "",
    )


def restricted_licenses_allowed() -> bool:
    """True when ``LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES`` is set (not "" nor "0").

    Registry models under a licence that is not MIT-compatible load only then;
    otherwise ``create`` raises ``UnsupportedError`` and the ``list_*_models()``
    functions leave them out.
    """
    return bool(lib.lembed_restricted_licenses_allowed())


def mobile_model_limit_mb() -> int:
    """Largest registry model, in MB, loadable on this platform; 0 means no limit.

    150 on Android and iOS, where a larger registry model is refused by name
    (``UnsupportedError``) to protect the phone's memory. Setting
    ``LIBEMBEDDING_ALLOW_LARGE_MODELS=1`` lifts it; a local model path is never
    checked. ``LIBEMBEDDING_FORCE_MOBILE_MODEL_LIMIT=1`` applies it on a desktop.
    """
    return lib.lembed_mobile_model_limit_mb()


def _matches_model(model_name: str, name: str, code: str) -> bool:
    wanted = model_name.strip().lower().replace("\\", "/")
    wanted_key = wanted.replace("-", "").replace("_", "")
    candidates = (
        name.strip().lower().replace("\\", "/"),
        code.strip().lower().replace("\\", "/"),
    )
    if wanted in candidates:
        return True
    for candidate in candidates:
        candidate_key = candidate.replace("-", "").replace("_", "")
        if candidate.rsplit("/", 1)[-1] == wanted.rsplit("/", 1)[-1]:
            return True
        if wanted_key in candidate_key:
            return True
    return False


def resolve_text_model(model_name: str) -> int:
    idx = lib.lembed_find_text_model_by_code(model_name.encode("utf-8"))
    if idx >= 0:
        return idx
    models_ptr = ffi.new("lembed_model_info_t const **")
    count_ptr = ffi.new("int *")
    check_status(lib.lembed_list_text_models(models_ptr, count_ptr))
    for i in range(count_ptr[0]):
        name = ffi.string(models_ptr[0][i].model_name).decode()
        code = ffi.string(models_ptr[0][i].model_code).decode()
        if _matches_model(model_name, name, code):
            return i
    raise ModelNotFoundError(
        7, "Model not found", f"No text model matching '{model_name}'"
    )


def resolve_sparse_model(model_name: str) -> int:
    idx = lib.lembed_find_sparse_model_by_code(model_name.encode("utf-8"))
    if idx >= 0:
        return idx
    models_ptr = ffi.new("lembed_model_info_t const **")
    count_ptr = ffi.new("int *")
    check_status(lib.lembed_list_sparse_models(models_ptr, count_ptr))
    for i in range(count_ptr[0]):
        name = ffi.string(models_ptr[0][i].model_name).decode()
        code = ffi.string(models_ptr[0][i].model_code).decode()
        if _matches_model(model_name, name, code):
            return i
    raise ModelNotFoundError(
        7, "Model not found", f"No sparse model matching '{model_name}'"
    )


def resolve_image_model(model_name: str) -> int:
    models_ptr = ffi.new("lembed_model_info_t const **")
    count_ptr = ffi.new("int *")
    check_status(lib.lembed_list_image_models(models_ptr, count_ptr))
    for i in range(count_ptr[0]):
        name = ffi.string(models_ptr[0][i].model_name).decode()
        code = ffi.string(models_ptr[0][i].model_code).decode()
        if _matches_model(model_name, name, code):
            return i
    raise ModelNotFoundError(
        7, "Model not found", f"No image model matching '{model_name}'"
    )


def resolve_reranker_model(model_name: str) -> int:
    models_ptr = ffi.new("lembed_model_info_t const **")
    count_ptr = ffi.new("int *")
    check_status(lib.lembed_list_reranker_models(models_ptr, count_ptr))
    for i in range(count_ptr[0]):
        name = ffi.string(models_ptr[0][i].model_name).decode()
        code = ffi.string(models_ptr[0][i].model_code).decode()
        if _matches_model(model_name, name, code):
            return i
    raise ModelNotFoundError(
        7, "Model not found", f"No reranker model matching '{model_name}'"
    )


def _list_models(list_fn, include_restricted: bool | None = None) -> list[ModelInfo]:
    """Registry models of one kind that this process can load.

    On mobile, only those within the size limit. Models under a restricted
    licence only when ``include_restricted`` is True, or when it is None and
    ``LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES`` is set: a model picker built on
    this list then never offers a model that ``create`` would refuse (#201).
    """
    models_ptr = ffi.new("lembed_model_info_t const **")
    count_ptr = ffi.new("int *")
    check_status(list_fn(models_ptr, count_ptr))
    models = [_model_info_from_c(models_ptr[0][i]) for i in range(count_ptr[0])]
    limit = mobile_model_limit_mb()
    if limit > 0:
        models = [m for m in models if 0 <= m.download_size_mb <= limit]
    if include_restricted is None:
        include_restricted = restricted_licenses_allowed()
    if not include_restricted:
        models = [m for m in models if not m.restricted]
    return models


def list_text_models(include_restricted: bool | None = None) -> list[ModelInfo]:
    """Text embedding models of the registry.

    Args:
        include_restricted: Also list models under a licence that is not
            MIT-compatible (``ModelInfo.restricted``). None (default) follows
            ``LIBEMBEDDING_ALLOW_RESTRICTED_LICENSES``: they are listed only
            when it is set, the only case where they load.
    """
    return _list_models(lib.lembed_list_text_models, include_restricted)


def list_sparse_models(include_restricted: bool | None = None) -> list[ModelInfo]:
    """Sparse embedding models of the registry.

    Args:
        include_restricted: See :func:`list_text_models`.
    """
    return _list_models(lib.lembed_list_sparse_models, include_restricted)


def list_image_models(include_restricted: bool | None = None) -> list[ModelInfo]:
    """Image embedding models of the registry.

    Args:
        include_restricted: See :func:`list_text_models`.
    """
    return _list_models(lib.lembed_list_image_models, include_restricted)


def list_reranker_models(include_restricted: bool | None = None) -> list[ModelInfo]:
    """Reranker models of the registry.

    Args:
        include_restricted: See :func:`list_text_models`.
    """
    return _list_models(lib.lembed_list_reranker_models, include_restricted)


def list_multivector_models(
    include_restricted: bool | None = None,
) -> list[ModelInfo]:
    """Multi-vector (ColBERT) models of the registry.

    Args:
        include_restricted: See :func:`list_text_models`.
    """
    return _list_models(lib.lembed_list_multivector_models, include_restricted)


def _c_string(ptr) -> str:
    """Decode a C string owned by the library ("" for NULL)."""
    return ffi.string(ptr).decode("utf-8", errors="replace") if ptr else ""


def _desc_from_c(
    desc_ptr,
    desc_v2_ptr=None,
    *,
    backend: str = "",
    effective_provider: str = "",
) -> ModelDesc:
    """Convert a C descriptor pointer to ModelDesc.

    ``backend`` and ``effective_provider`` come from the
    ``lembed_*_backend_name`` / ``lembed_*_effective_provider`` accessors:
    the C descriptor struct has no room for them without an ABI change.
    """
    quantization = _QUANTIZATION_NAMES.get(0, "none")
    cache_size = 0
    if desc_v2_ptr is not None:
        quantization = _QUANTIZATION_NAMES.get(desc_v2_ptr.quantization, "none")
        cache_size = desc_v2_ptr.cache_size
        desc_ptr = desc_v2_ptr.base
    name = (
        ffi.string(desc_ptr.name).decode("utf-8", errors="replace")
        if desc_ptr.name
        else ""
    )
    return ModelDesc(
        name=name,
        dimension=desc_ptr.dimension,
        max_length=desc_ptr.max_length,
        pooling=_POOLING_NAMES.get(desc_ptr.pooling, "unknown"),
        num_threads=desc_ptr.num_threads,
        batch_size=desc_ptr.batch_size,
        provider=_PROVIDER_NAMES.get(desc_ptr.provider, "unknown"),
        device_id=desc_ptr.device_id,
        quantization=quantization,
        cache_size=cache_size,
        backend=backend,
        effective_provider=effective_provider.lower(),
    )


def _is_local_path(model_name: str) -> bool:
    """True if the given string looks like a local model path or file."""
    lowered = model_name.lower()
    if lowered.endswith((".gguf", ".onnx", ".json")):
        return True
    return os.path.exists(model_name)


def _is_gguf_model(model_name: str) -> bool:
    """True if the model name looks like a GGUF file path."""
    return model_name.lower().endswith(".gguf")
