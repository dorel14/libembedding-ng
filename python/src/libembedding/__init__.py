"""libembedding — Fast ONNX-based text, image, and sparse embeddings for Python."""

import logging
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("libembedding-ng")
except PackageNotFoundError:
    __version__ = "0.0.0"

from ._binding import ffi, lib
from .autotune import (
    auto_select_model,
    autotune,
    autotune_unified,
    cleanup_model_cache,
    cleanup_model_cache_except,
    clear_autotune_cache,
    clear_autotune_cache_unified,
)
from .backend import detect_backend
from .benchmark import (
    Benchmark,
    BenchmarkResult,
    ComparisonResult,
    CorpusType,
    HardwareInfo,
    Metrics,
    Objective,
    cache_path,
    clear_cache,
    detect_hardware,
)
from .cache import EmbeddingCache, cache_config_default
from .exceptions import (
    CacheMissError,
    GgufError,
    LembedClosedError,
    LembedError,
    LlamaError,
    RouterBusyError,
    RouterClosedError,
)
from .gguf_inspect import (
    SPARSE_FORMULA_SCALAR,
    SPARSE_FORMULA_SPLADE,
    SPARSE_FORMULA_UNKNOWN,
    GgufCapabilities,
    GgufDesc,
    inspect_gguf,
)
from .image_embedding import ImageEmbedding, image_autotune
from .models import (
    list_image_models,
    list_multivector_models,
    list_reranker_models,
    list_sparse_models,
    list_text_models,
    mobile_model_limit_mb,
    restricted_licenses_allowed,
)
from .multivector import LateInteractionTextEmbedding, MultiVectorEmbedding
from .reranker import (
    Reranker,
    clear_reranker_autotune_cache,
    reranker_auto_config,
    reranker_auto_config_profile,
    reranker_autotune,
    reranker_autotune_constrained,
    reranker_autotune_custom,
)
from .router import RouterStats, TextEmbeddingRouter
from .similarity import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
    maxsim,
    maxsim_batch,
)
from .sparse_text_embedding import (
    SparseTextEmbedding,
    sparse_autotune,
    sparse_best_config,
)
from .text_embedding import (  # pyright: ignore[reportPrivateImportUsage]
    TextEmbedding,
    TextEmbeddingPool,  # pyright: ignore[reportPrivateImportUsage]
)
from .types import (
    ImageTuningResult,
    ModelCandidate,
    ModelDesc,
    ModelInfo,
    ModelSelectionResult,
    RerankerTuningResult,
    RerankResult,
    SparseEmbedding,
    SparseTuningResult,
    Stats,
    TuningResult,
    UnifiedTuningResult,
)

_logger = logging.getLogger(__name__)

# Version from C API (runtime)
try:
    __version__ = lib.lembed_version().decode("utf-8", errors="replace")
except (AttributeError, OSError) as e:
    _logger.debug("Could not get version from C API: %s", e)


def ggml_cpu_features() -> list[str]:
    """Instruction sets of the ggml CPU backend that runs GGUF models.

    The wheel ships one ggml CPU library per instruction-set level and ggml
    loads the best match for this machine; this names the one it picked, e.g.
    ``["SSE3", ..., "AVX512", "AVX512_VNNI", "LLAMAFILE", "REPACK"]``. Record
    it with any GGUF benchmark: AVX2 and AVX-512 VNNI kernels are not
    comparable. Loads the backend on first call. Empty when no CPU backend
    could be loaded (a broken install).
    """
    return ffi.string(lib.lembed_ggml_cpu_features()).decode("ascii").split()


# Autotune modes (re-exported for convenience)
LEMBED_AUTOTUNE_QUICK = lib.LEMBED_AUTOTUNE_QUICK
LEMBED_AUTOTUNE_FULL = lib.LEMBED_AUTOTUNE_FULL

# Optimization objectives
LEMBED_OBJECTIVE_LATENCY = lib.LEMBED_OBJECTIVE_LATENCY
LEMBED_OBJECTIVE_THROUGHPUT = lib.LEMBED_OBJECTIVE_THROUGHPUT
LEMBED_OBJECTIVE_BALANCED = lib.LEMBED_OBJECTIVE_BALANCED
LEMBED_OBJECTIVE_MEMORY = lib.LEMBED_OBJECTIVE_MEMORY

# Task types for unified auto-tuner
LEMBED_TASK_EMBEDDING = lib.LEMBED_TASK_EMBEDDING
LEMBED_TASK_RERANKING = lib.LEMBED_TASK_RERANKING
LEMBED_TASK_IMAGE = lib.LEMBED_TASK_IMAGE
LEMBED_TASK_SPARSE = lib.LEMBED_TASK_SPARSE

# Reranker profiles
LEMBED_PROFILE_INTERACTIVE = lib.LEMBED_PROFILE_INTERACTIVE
LEMBED_PROFILE_BALANCED = lib.LEMBED_PROFILE_BALANCED
LEMBED_PROFILE_QUALITY = lib.LEMBED_PROFILE_QUALITY

# Sparse embedding storage formats
LEMBED_SPARSE_FORMAT_DICT = lib.LEMBED_SPARSE_FORMAT_DICT
LEMBED_SPARSE_FORMAT_INDEX_ORDER = lib.LEMBED_SPARSE_FORMAT_INDEX_ORDER
LEMBED_SPARSE_FORMAT_CSR = lib.LEMBED_SPARSE_FORMAT_CSR
LEMBED_SPARSE_FORMAT_NUMPY = lib.LEMBED_SPARSE_FORMAT_NUMPY

__all__ = [
    "LEMBED_AUTOTUNE_FULL",
    "LEMBED_AUTOTUNE_QUICK",
    "LEMBED_OBJECTIVE_BALANCED",
    "LEMBED_OBJECTIVE_LATENCY",
    "LEMBED_OBJECTIVE_MEMORY",
    "LEMBED_OBJECTIVE_THROUGHPUT",
    "LEMBED_PROFILE_BALANCED",
    "LEMBED_PROFILE_INTERACTIVE",
    "LEMBED_PROFILE_QUALITY",
    "LEMBED_SPARSE_FORMAT_CSR",
    "LEMBED_SPARSE_FORMAT_DICT",
    "LEMBED_SPARSE_FORMAT_INDEX_ORDER",
    "LEMBED_SPARSE_FORMAT_NUMPY",
    "LEMBED_TASK_EMBEDDING",
    "LEMBED_TASK_IMAGE",
    "LEMBED_TASK_RERANKING",
    "LEMBED_TASK_SPARSE",
    "SPARSE_FORMULA_SCALAR",
    "SPARSE_FORMULA_SPLADE",
    "SPARSE_FORMULA_UNKNOWN",
    "Benchmark",
    "BenchmarkResult",
    "CacheMissError",
    "ComparisonResult",
    "CorpusType",
    "EmbeddingCache",
    "GgufCapabilities",
    "GgufDesc",
    "GgufError",
    "HardwareInfo",
    "ImageEmbedding",
    "ImageTuningResult",
    "LateInteractionTextEmbedding",
    "LembedClosedError",
    "LembedError",
    "LlamaError",
    "Metrics",
    "ModelCandidate",
    "ModelDesc",
    "ModelInfo",
    "ModelSelectionResult",
    "MultiVectorEmbedding",
    "Objective",
    "RerankResult",
    "Reranker",
    "RerankerTuningResult",
    "RouterBusyError",
    "RouterClosedError",
    "RouterStats",
    "SparseEmbedding",
    "SparseTextEmbedding",
    "SparseTuningResult",
    "Stats",
    "TextEmbedding",
    "TextEmbeddingPool",
    "TextEmbeddingRouter",
    "TuningResult",
    "UnifiedTuningResult",
    "auto_select_model",
    "autotune",
    "autotune_unified",
    "cache_config_default",
    "cache_path",
    "cleanup_model_cache",
    "cleanup_model_cache_except",
    "clear_autotune_cache",
    "clear_autotune_cache_unified",
    "clear_cache",
    "clear_reranker_autotune_cache",
    "cosine_similarity",
    "detect_backend",
    "detect_hardware",
    "dot_product",
    "euclidean_distance",
    "ggml_cpu_features",
    "image_autotune",
    "inspect_gguf",
    "list_image_models",
    "list_multivector_models",
    "list_reranker_models",
    "list_sparse_models",
    "list_text_models",
    "maxsim",
    "maxsim_batch",
    "mobile_model_limit_mb",
    "reranker_auto_config",
    "reranker_auto_config_profile",
    "reranker_autotune",
    "reranker_autotune_constrained",
    "reranker_autotune_custom",
    "restricted_licenses_allowed",
    "sparse_autotune",
    "sparse_best_config",
]
