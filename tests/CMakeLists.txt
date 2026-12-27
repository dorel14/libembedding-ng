# Tests for libembedding
# Unit tests can run without model downloads
# Integration tests require network access

# =========================================================================
# Unit Tests (no downloads required)
# =========================================================================

# Every unit test executable (one with a non-integration add_test) MUST be
# listed here. CI builds the single `lembed_unit_tests` target defined below
# instead of an explicit --target list, so a test missing from this list is
# neither built by CI nor copied its runtime DLLs.
# test_repeated_calls (option-gated) is handled separately below.
set(LEMBED_UNIT_TEST_TARGETS
    test_model_registry test_pooling test_similarity test_maxsim
    test_multivector test_multivector_fidelity test_local_loading
    test_cache test_cache_cleanup test_offline_cache test_concurrency
    test_struct_sizes test_enum_validation test_cpp_wrappers
    test_quantization_auto test_autotune_core test_model_selection_record
    test_tokenizer test_tokenizer_unigram test_tokenizer_bytelevel
    test_tokenizer_wsbpe test_tokenizer_added test_tokenizer_fidelity
    test_tokenizer_bytelevel_heap test_tokenizer_wsbpe_heap
    test_tokenizer_fidelity_heap test_tokenizer_spbpe
    test_gguf_inspect test_sparse_gguf test_matryoshka
    test_lifecycle_memory test_backend_introspection test_text_max_length
    test_dynamic_quant_sequential test_cpu_count test_sparse_idf_queries)
add_custom_target(lembed_unit_tests)

# Test model registry
add_executable(test_model_registry test_model_registry.cpp)
target_link_libraries(test_model_registry PRIVATE libembedding)
add_test(NAME test_model_registry COMMAND test_model_registry)

# Test pooling and normalization
add_executable(test_pooling test_pooling.cpp)
target_link_libraries(test_pooling PRIVATE libembedding)
add_test(NAME test_pooling COMMAND test_pooling)

# Test the "0 = auto" thread count shared by the backends (#202)
add_executable(test_cpu_count test_cpu_count.cpp)
target_link_libraries(test_cpu_count PRIVATE libembedding)
add_test(NAME test_cpu_count COMMAND test_cpu_count)

# Test similarity functions (no download required)
add_executable(test_similarity test_similarity.cpp)
target_link_libraries(test_similarity PRIVATE libembedding)
add_test(NAME test_similarity COMMAND test_similarity)

# Test MaxSim scoring primitives (no download required)
add_executable(test_maxsim test_maxsim.cpp)
target_link_libraries(test_maxsim PRIVATE libembedding)
add_test(NAME test_maxsim COMMAND test_maxsim)
# Same test with the portable kernel forced (the AVX2 kernel is picked at run
# time on x86-64). Skipped when the library is itself built for AVX2/FMA: its
# compiler may then contract the portable kernel into FMA and the bit-exact
# comparison would not hold.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64" AND NOT LIBEMBEDDING_ARCH_AVX2)
    add_test(NAME test_maxsim_scalar COMMAND test_maxsim)
    set_tests_properties(test_maxsim_scalar PROPERTIES
        ENVIRONMENT "LIBEMBEDDING_MAXSIM_SCALAR=1")
    # One run per kernel level. LIBEMBEDDING_MAXSIM_ISA only caps the kernel, so
    # on a CPU without AVX-512 the avx512 run falls back to AVX2 and still passes.
    add_test(NAME test_maxsim_avx2 COMMAND test_maxsim)
    set_tests_properties(test_maxsim_avx2 PROPERTIES
        ENVIRONMENT "LIBEMBEDDING_MAXSIM_ISA=avx2")
    add_test(NAME test_maxsim_avx512 COMMAND test_maxsim)
    set_tests_properties(test_maxsim_avx512 PROPERTIES
        ENVIRONMENT "LIBEMBEDDING_MAXSIM_ISA=avx512")
endif()

# Multi-vector (ColBERT) handle: argument / layout / error-path tests, plus a
# run against the local answerai-colbert-small-v1 directory when it is present
# (skipped otherwise, no network). The fidelity test compares against golden
# vectors generated with pylate (tests/data/colbert/answerai_small_golden.json).
add_executable(test_multivector test_multivector.cpp)
target_link_libraries(test_multivector PRIVATE libembedding)
target_compile_definitions(test_multivector PRIVATE LIBEMBEDDING_NO_DOWNLOAD)
add_test(NAME test_multivector COMMAND test_multivector)

add_executable(test_multivector_fidelity test_multivector_fidelity.cpp)
target_link_libraries(test_multivector_fidelity PRIVATE libembedding)
target_compile_definitions(test_multivector_fidelity PRIVATE LIBEMBEDDING_NO_DOWNLOAD
    LEMBED_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
add_test(NAME test_multivector_fidelity COMMAND test_multivector_fidelity)

# Test local loading (no network required — tests error paths)
add_executable(test_local_loading test_local_loading.cpp)
target_link_libraries(test_local_loading PRIVATE libembedding)
# This test only exercises create_from_path error paths; no download code needed.
# Defining LIBEMBEDDING_NO_DOWNLOAD avoids pulling in libcurl.dll dependency.
target_compile_definitions(test_local_loading PRIVATE LIBEMBEDDING_NO_DOWNLOAD)
add_test(NAME test_local_loading COMMAND test_local_loading)

# Test the LRU embedding cache (no network)
add_executable(test_cache test_cache.cpp)
target_link_libraries(test_cache PRIVATE libembedding)
add_test(NAME test_cache COMMAND test_cache)

# Test the model cache cleanup on a fake cache directory (no network)
add_executable(test_cache_cleanup test_cache_cleanup.cpp)
target_link_libraries(test_cache_cleanup PRIVATE libembedding)
add_test(NAME test_cache_cleanup COMMAND test_cache_cleanup)

# Test that offline mode and auto model selection leave no model folder (no network)
add_executable(test_offline_cache test_offline_cache.cpp)
target_link_libraries(test_offline_cache PRIVATE libembedding)
add_test(NAME test_offline_cache COMMAND test_offline_cache)

# Thread-safety contract (docs "Thread safety"): shared contexts, pool, caches,
# last_error. Model tests load from the local cache and skip when a model is
# missing (LEMBED_TEST_ALLOW_DOWNLOAD allows downloads); the cache tests need
# no model. Also run under ThreadSanitizer by .github/workflows/tsan.yml.
add_executable(test_concurrency test_concurrency.cpp)
target_link_libraries(test_concurrency PRIVATE libembedding)
if(WIN32)
    target_link_libraries(test_concurrency PRIVATE ONNXRuntime::ONNXRuntime)
endif()
add_test(NAME test_concurrency COMMAND test_concurrency)

# Memory stability over 10 000 repeated calls (minutes): off by default.
option(LIBEMBEDDING_STABILITY_TESTS "Build the slow repeated-call RSS stability test" OFF)
if(LIBEMBEDDING_STABILITY_TESTS)
    add_executable(test_repeated_calls test_repeated_calls.cpp)
    target_link_libraries(test_repeated_calls PRIVATE libembedding)
    if(WIN32)
        target_link_libraries(test_repeated_calls PRIVATE Psapi)
    endif()
    add_test(NAME test_repeated_calls COMMAND test_repeated_calls)
    set_tests_properties(test_repeated_calls PROPERTIES TIMEOUT 3000)
endif()

# Test the ABI of the structs shared with the cffi bindings (no network)
add_executable(test_struct_sizes test_struct_sizes.cpp)
target_link_libraries(test_struct_sizes PRIVATE libembedding)
add_test(NAME test_struct_sizes COMMAND test_struct_sizes)

# Out-of-range enum values at the C API boundary must be rejected, not read
# (no network, no model).
add_executable(test_enum_validation test_enum_validation.cpp)
target_link_libraries(test_enum_validation PRIVATE libembedding)
if(NOT WIN32)
    # The autotune entry points live only in the shared-library source; the
    # header-only target does not provide them. It defines
    # LIBEMBEDDING_IMPLEMENTATION, so the test file must not.
    target_sources(test_enum_validation PRIVATE
        ${PROJECT_SOURCE_DIR}/python/csrc/libembedding_shlib.cpp)
endif()
add_test(NAME test_enum_validation COMMAND test_enum_validation)

# Compile-and-resolve checks for the public C++ wrappers (no network).
# The C++ wrapper layer had no coverage at all, which is how a circular include,
# two missing include guards and a read through an opaque handle all survived:
# nothing ever included cpp/embedding.hpp, so ctest stayed green.
add_executable(test_cpp_wrappers test_cpp_wrappers.cpp)
target_link_libraries(test_cpp_wrappers PRIVATE libembedding)
add_test(NAME test_cpp_wrappers COMMAND test_cpp_wrappers)

# Decision rule for automatic quantization selection (no network).
# Tests the rule against synthetic tables, so it runs in milliseconds and does
# not depend on which quantized weights happen to be in the local cache.
add_executable(test_quantization_auto test_quantization_auto.cpp)
target_link_libraries(test_quantization_auto PRIVATE libembedding)
if(WIN32)
    target_link_libraries(test_quantization_auto PRIVATE ONNXRuntime::ONNXRuntime)
endif()
add_test(NAME test_quantization_auto COMMAND test_quantization_auto)

# Shared auto-tuning engine (measurement, objectives, grid search, cache
# entries). No model and no network: runs in well under a second.
add_executable(test_autotune_core test_autotune_core.cpp)
target_link_libraries(test_autotune_core PRIVATE libembedding)
if(WIN32)
    target_link_libraries(test_autotune_core PRIVATE ONNXRuntime::ONNXRuntime)
endif()
add_test(NAME test_autotune_core COMMAND test_autotune_core)

# Stored, explained model selection: scoring, reason, decision file round trip.
# No model and no network.
add_executable(test_model_selection_record test_model_selection_record.cpp)
target_link_libraries(test_model_selection_record PRIVATE libembedding)
if(WIN32)
    target_link_libraries(test_model_selection_record PRIVATE ONNXRuntime::ONNXRuntime)
endif()
add_test(NAME test_model_selection_record COMMAND test_model_selection_record)

# HuggingFace parity for the BERT normaliser (no network): the expectations are
# HF's, and the vocabulary is synthetic, so this runs in milliseconds.
add_executable(test_tokenizer test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE libembedding)
add_test(NAME test_tokenizer COMMAND test_tokenizer)

# Unigram (SentencePiece) on a synthetic tokenizer.json: Viterbi, unk fusion,
# byte fallback, Metaspace (no network).
add_executable(test_tokenizer_unigram test_tokenizer_unigram.cpp)
target_link_libraries(test_tokenizer_unigram PRIVATE libembedding)
add_test(NAME test_tokenizer_unigram COMMAND test_tokenizer_unigram)

# Byte-level BPE (CLIP style) on a synthetic tokenizer.json: byte mapping,
# </w> suffix, contractions, digits, truncation (no network).
add_executable(test_tokenizer_bytelevel test_tokenizer_bytelevel.cpp)
target_link_libraries(test_tokenizer_bytelevel PRIVATE libembedding)
add_test(NAME test_tokenizer_bytelevel COMMAND test_tokenizer_bytelevel)

# Added tokens cut out of the text, raw and normalised passes (#206)
add_executable(test_tokenizer_added test_tokenizer_added.cpp)
target_link_libraries(test_tokenizer_added PRIVATE libembedding)
add_test(NAME test_tokenizer_added COMMAND test_tokenizer_added)

# Non byte-level BPE with the Whitespace pre-tokenizer (jina-reranker-v1-turbo-en
# style) on a synthetic tokenizer.json: Cyrillic / CJK words, punctuation runs.
add_executable(test_tokenizer_wsbpe test_tokenizer_wsbpe.cpp)
target_link_libraries(test_tokenizer_wsbpe PRIVATE libembedding)
add_test(NAME test_tokenizer_wsbpe COMMAND test_tokenizer_wsbpe)

# SentencePiece-style BPE (mmBERT, Gemma) on a synthetic tokenizer.json (#206)
add_executable(test_tokenizer_spbpe test_tokenizer_spbpe.cpp)
target_link_libraries(test_tokenizer_spbpe PRIVATE libembedding)
add_test(NAME test_tokenizer_spbpe COMMAND test_tokenizer_spbpe)

# Fidelity against HF `tokenizers` on a multilingual corpus (no network): the
# references are JSON fixtures generated by scripts/gen_tokenizer_fixtures.py.
# The per-family id check runs only for tokenizer.json files already in the
# model cache, and skips the others.
add_executable(test_tokenizer_fidelity test_tokenizer_fidelity.cpp)
target_link_libraries(test_tokenizer_fidelity PRIVATE libembedding)
target_compile_definitions(test_tokenizer_fidelity PRIVATE
    LEMBED_TOKENIZER_FIXTURES_DEFAULT="${CMAKE_SOURCE_DIR}/tests/data/tokenizer")
add_test(NAME test_tokenizer_fidelity COMMAND test_tokenizer_fidelity)

# The same three BPE tests with the heap merge forced on every piece (it only
# runs above 64 symbols otherwise), so both merge paths meet the same
# expectations (#206).
foreach(_bpe_test test_tokenizer_bytelevel test_tokenizer_wsbpe test_tokenizer_fidelity)
    add_executable(${_bpe_test}_heap ${_bpe_test}.cpp)
    target_link_libraries(${_bpe_test}_heap PRIVATE libembedding)
    target_compile_definitions(${_bpe_test}_heap PRIVATE LIBEMBEDDING_BPE_HEAP_THRESHOLD=0)
    add_test(NAME ${_bpe_test}_heap COMMAND ${_bpe_test}_heap)
endforeach()
target_compile_definitions(test_tokenizer_fidelity_heap PRIVATE
    LEMBED_TOKENIZER_FIXTURES_DEFAULT="${CMAKE_SOURCE_DIR}/tests/data/tokenizer")

# The GGUF capability convention (no network): fixtures are synthesised in a
# temp directory, so the suite is hermetic and runs in milliseconds.
add_executable(test_gguf_inspect test_gguf_inspect.cpp)
target_link_libraries(test_gguf_inspect PRIVATE libembedding llama)
add_test(NAME test_gguf_inspect COMMAND test_gguf_inspect)

# The sparse GGUF runtime (no network): the GGUF writer in test_gguf_inspect.cpp
# is extended here to emit real tensor bytes, and the fixtures are miniature BERT
# models whose weights come from a fixed seed. Hermetic, and it runs in
# milliseconds.
add_executable(test_sparse_gguf test_sparse_gguf.cpp)
# ggml directly as well: the CPU backend test calls the registry helpers of
# detail/ggml_cpu_backend.hpp, which the DLL keeps private.
target_link_libraries(test_sparse_gguf PRIVATE libembedding ggml)
add_test(NAME test_sparse_gguf COMMAND test_sparse_gguf)

# Matryoshka truncation (lembed_embeddings_truncate) on synthetic vectors:
# no model, no network.
add_executable(test_matryoshka test_matryoshka.cpp)
target_link_libraries(test_matryoshka PRIVATE libembedding)
add_test(NAME test_matryoshka COMMAND test_matryoshka)

# Error-path cleanup of every create entry point (no network, no model: the
# session that loads is a hand-written ONNX graph). Leaks are only visible under
# a sanitizer build; here the test pins status codes and the NULL out pointer.
add_executable(test_lifecycle_memory test_lifecycle_memory.cpp)
target_link_libraries(test_lifecycle_memory PRIVATE libembedding)
if(WIN32)
    target_link_libraries(test_lifecycle_memory PRIVATE Psapi)
endif()
add_test(NAME test_lifecycle_memory COMMAND test_lifecycle_memory)

# 10 000 texts through the default text model and a bound on resident-set
# growth. Labelled "memory;slow" so a fast run can exclude it (ctest -LE slow);
# skips (exit 77) when the model is not in the local cache, and never downloads.
add_test(NAME test_lifecycle_large_batch COMMAND test_lifecycle_memory --large-batch)
set_tests_properties(test_lifecycle_large_batch PROPERTIES
    LABELS "memory;slow"
    SKIP_RETURN_CODE 77
    TIMEOUT 300)

# End-to-end GGUF profiler. It compiles the internal session with opt-in
# instrumentation so the public API and normal DLL builds stay unchanged.
# Invoke manually; this is a performance tool, not a pass/fail CTest.
add_executable(integration_sparse_gguf integration_sparse_gguf.cpp)
target_include_directories(integration_sparse_gguf PRIVATE
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/third_party"
)
target_link_libraries(integration_sparse_gguf PRIVATE ggml cjson)
if(WIN32)
    target_link_libraries(integration_sparse_gguf PRIVATE Psapi)
endif()
if(MSVC)
    target_compile_options(integration_sparse_gguf PRIVATE
        $<$<CONFIG:Release>:/O2>
        $<$<CONFIG:Release>:/arch:AVX2>
    )
endif()

# Effective backend and provider introspection, and the LEMBED_ERROR_UNSUPPORTED
# returned for an explicit provider that cannot be attached (no network: fake
# model files; the cached-model checks skip when the model is absent).
add_executable(test_backend_introspection test_backend_introspection.cpp)
target_link_libraries(test_backend_introspection PRIVATE libembedding)
add_test(NAME test_backend_introspection COMMAND test_backend_introspection)

# Default truncation length of ONNX dense models (registry max_tokens vs
# sentence_bert_config.json; cached-model checks skip when MiniLM is absent).
add_executable(test_text_max_length test_text_max_length.cpp)
target_link_libraries(test_text_max_length PRIVATE libembedding)
add_test(NAME test_text_max_length COMMAND test_text_max_length)

# Dynamic int8 text models run one text per ONNX call (T46): byte detector,
# then the cached dynamic all-MiniLM-L6-v2 variant (skipped when absent).
add_executable(test_dynamic_quant_sequential test_dynamic_quant_sequential.cpp)
target_link_libraries(test_dynamic_quant_sequential PRIVATE libembedding)
add_test(NAME test_dynamic_quant_sequential COMMAND test_dynamic_quant_sequential)

# Inference-free sparse queries (#220): the cached OpenSearch INT8 and SPLADE
# INT8 entries, skipped when absent.
add_executable(test_sparse_idf_queries test_sparse_idf_queries.cpp)
target_link_libraries(test_sparse_idf_queries PRIVATE libembedding)
add_test(NAME test_sparse_idf_queries COMMAND test_sparse_idf_queries)

# Image preprocessing recipes (no network, no model): per-model spec table,
# HF resize/crop arithmetic, preprocessor_config.json parsing, and the
# Pillow-exact resampler against pixels produced by Pillow. cjson is linked
# directly: the config parser is an internal header the DLL keeps private.
if(NOT LIBEMBEDDING_NO_IMAGE)
    add_executable(test_image_preprocess test_image_preprocess.cpp)
    target_link_libraries(test_image_preprocess PRIVATE libembedding cjson)
    add_test(NAME test_image_preprocess COMMAND test_image_preprocess)
    list(APPEND LEMBED_UNIT_TEST_TARGETS test_image_preprocess)
endif()

add_dependencies(lembed_unit_tests ${LEMBED_UNIT_TEST_TARGETS})

# On Windows, copy runtime DLLs (onnxruntime, libcurl) next to test executables
if(WIN32)
    foreach(_t ${LEMBED_UNIT_TEST_TARGETS} test_repeated_calls integration_sparse_gguf)
        if(TARGET ${_t})
            copy_runtime_dlls(${_t})
        endif()
    endforeach()
elseif(ONNXRuntime_LIBRARIES)
    foreach(_t ${LEMBED_UNIT_TEST_TARGETS} test_repeated_calls integration_sparse_gguf)
        if(TARGET ${_t})
            copy_runtime_libs(${_t})
        endif()
    endforeach()
endif()

# =========================================================================
# Integration Tests (require model downloads)
# =========================================================================
option(LIBEMBEDDING_INTEGRATION_TESTS "Enable integration tests (require network)" OFF)

if(LIBEMBEDDING_INTEGRATION_TESTS)
    add_executable(test_text_embedding test_text_embedding.cpp)
    target_link_libraries(test_text_embedding PRIVATE libembedding)
    add_test(NAME test_text_embedding COMMAND test_text_embedding)

    # Cross-platform parity against the x86_64 reference shared with pytest.
    add_executable(test_embedding_parity test_embedding_parity.cpp)
    target_link_libraries(test_embedding_parity PRIVATE libembedding cjson)
    target_compile_definitions(test_embedding_parity PRIVATE
        LEMBED_PARITY_REF_DEFAULT="${CMAKE_SOURCE_DIR}/python/tests/data/parity_bge_small_en_v15.json")
    add_test(NAME test_embedding_parity COMMAND test_embedding_parity)

    add_executable(test_introspection test_introspection.cpp)
    target_link_libraries(test_introspection PRIVATE libembedding)
    add_test(NAME test_introspection COMMAND test_introspection)

    add_executable(test_sparse_embedding test_sparse_embedding.cpp)
    target_link_libraries(test_sparse_embedding PRIVATE libembedding)
    add_test(NAME test_sparse_embedding COMMAND test_sparse_embedding)

    # The sparse GGUF runtime against the sparse ONNX model, on the same texts.
    # Requires network: the two models are separate downloads. The target is
    # not called integration_sparse_gguf: that name is the profiler above.
    add_executable(test_sparse_gguf_vs_onnx test_sparse_gguf_vs_onnx.cpp)
    target_link_libraries(test_sparse_gguf_vs_onnx PRIVATE libembedding)
    add_test(NAME test_sparse_gguf_vs_onnx COMMAND test_sparse_gguf_vs_onnx)

    add_executable(test_reranker test_reranker.cpp)
    target_link_libraries(test_reranker PRIVATE libembedding)
    add_test(NAME test_reranker COMMAND test_reranker)

    # llama.cpp backend tests.
    # Links libembedding like every other test here. It used to be built as a
    # standalone target with LIBEMBEDDING_IMPLEMENTATION defined and only
    # llama+ggml linked, but defining the macro in a test translation unit now
    # drags in the whole implementation (tokenizer needs cJSON, downloader needs
    # libcurl), and the file also duplicated declarations the public headers
    # already provided. The result was a target that never linked, so ctest
    # reported "Not Run" and the suite looked green at 11/12.
    add_executable(test_llama_embedding test_llama_embedding.cpp)
    target_link_libraries(test_llama_embedding PRIVATE libembedding)
    add_test(NAME test_llama_embedding COMMAND test_llama_embedding)

    if(NOT LIBEMBEDDING_NO_IMAGE)
        add_executable(test_image_embedding test_image_embedding.cpp)
        target_link_libraries(test_image_embedding PRIVATE libembedding)
        add_test(NAME test_image_embedding COMMAND test_image_embedding)
    endif()

    if(WIN32)
        foreach(_t test_text_embedding test_embedding_parity test_introspection test_sparse_embedding test_reranker test_sparse_gguf_vs_onnx)
            copy_runtime_dlls(${_t})
        endforeach()
        copy_runtime_dlls(test_llama_embedding)
        if(NOT LIBEMBEDDING_NO_IMAGE)
            copy_runtime_dlls(test_image_embedding)
        endif()
    elseif(ONNXRuntime_LIBRARIES)
        foreach(_t test_text_embedding test_embedding_parity test_introspection test_sparse_embedding test_reranker test_sparse_gguf_vs_onnx)
            copy_runtime_libs(${_t})
        endforeach()
        copy_runtime_libs(test_llama_embedding)
        if(NOT LIBEMBEDDING_NO_IMAGE)
            copy_runtime_libs(test_image_embedding)
        endif()
    endif()
endif()
