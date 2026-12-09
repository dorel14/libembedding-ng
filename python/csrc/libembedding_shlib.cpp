#define LIBEMBEDDING_IMPLEMENTATION
#include <libembedding/libembedding.h>

#ifdef _MSC_VER
/* These headers contain C++ inline helpers in namespace lembed::detail.
 * MSVC emits C4190 because they are included while the umbrella header
 * opens extern "C" — false positive, the functions are not C-linkage. */
#pragma warning(push)
#pragma warning(disable: 4190)
#endif

/* Autotuner C API implementation */
#include "libembedding/detail/autotuner_impl.hpp"
#include "libembedding/detail/autotune_bench_text.hpp"
#include "libembedding/detail/autotune_bench_text_custom.hpp"
#include "libembedding/detail/autotune_bench_reranker_custom.hpp"
#include "libembedding/detail/autotune_cache.hpp"

#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <cstdio>
#include <cstring>
#include <memory>

lembed_status_t lembed_autotune(
        const char* model_name,
        lembed_autotune_mode_t mode,
        lembed_tuning_result_t* result) {
    if (!model_name || !result) return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_autotune_mode(mode);
        if (es != LEMBED_OK) return es;
    }

    /* Accepts either the HuggingFace repo or the canonical registry name, so
     * a caller does not have to know which of the two this entry point wants. */
    int idx = lembed_resolve_text_model(model_name);
    if (idx < 0) return LEMBED_ERROR_MODEL_NOT_FOUND;

    return lembed::detail::autotune_text_impl(
        (lembed_text_model_t)idx,
        {},  /* use generated corpus */
        mode,
        result
    );
}

lembed_status_t lembed_autotune_custom(
        const char* model_name,
        const char* const* texts,
        int n_texts,
        lembed_autotune_mode_t mode,
        lembed_tuning_result_t* result) {
    if (!model_name || !texts || n_texts <= 0 || !result)
        return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_autotune_mode(mode);
        if (es != LEMBED_OK) return es;
    }

    return lembed::detail::lembed_autotune_custom_impl(
        model_name, texts, n_texts, mode, result);
}

lembed_status_t lembed_reranker_autotune_custom(
        const char* model_name,
        const char* const* texts,
        int n_texts,
        lembed_autotune_mode_t mode,
        lembed_objective_t objective,
        lembed_reranker_tuning_result_t* result) {
    if (!model_name || !texts || n_texts <= 0 || !result)
        return LEMBED_ERROR_INVALID_ARGUMENT;
    {
        lembed_status_t es = lembed::detail::check_autotune_mode(mode);
        if (es == LEMBED_OK) es = lembed::detail::check_objective(objective);
        if (es != LEMBED_OK) return es;
    }

    return lembed::detail::lembed_reranker_autotune_custom_impl(
        model_name, texts, n_texts, mode, objective, result);
}

#include "libembedding/detail/model_selector.hpp"
/* model_selector.h, not just the detail header: its LIBEMBEDDING_IMPLEMENTATION
 * block defines lembed_detect_hardware(), which is declared in that public
 * header and exported by libembedding.def. Including only the detail header
 * left the definition uncompiled and the DLL failed to link with LNK2001. */
#include "libembedding/model_selector.h"

lembed_status_t lembed_auto_select_model(
        const char* use_case,
        lembed_model_selection_t* result) {
    if (!result) return LEMBED_ERROR_INVALID_ARGUMENT;

    /* Same path as v2, so v1 callers also reuse the stored decision. The v2
     * result is about 5 KB: heap, not stack. */
    std::unique_ptr<lembed_model_selection_v2_t> sel(new lembed_model_selection_v2_t());
    lembed_status_t s = lembed::detail::auto_select_v2_impl(use_case, 0, *sel);
    if (s != LEMBED_OK) return s;

    const lembed_selection_candidate_t& w = sel->candidates[sel->winner];
    const lembed::detail::ModelCategory& cat = lembed::detail::selection_catalog_entry(sel->winner);
    result->model_code = cat.model_code;
    result->model_name = cat.name;
    result->dim = w.dim;
    result->workers = w.workers;
    result->threads = w.threads;
    result->batch_size = w.batch_size;
    result->throughput_docs_sec = w.throughput_docs_sec;
    result->latency_ms = w.latency_ms;
    result->memory_mb = w.memory_mb;
    result->score = w.score;

    return LEMBED_OK;
}

lembed_status_t lembed_auto_select_model_v2(
        const char* use_case,
        int force,
        lembed_model_selection_v2_t* result) {
    if (!result) return LEMBED_ERROR_INVALID_ARGUMENT;
    lembed_status_t s = lembed::detail::auto_select_v2_impl(use_case, force, *result);
    if (s != LEMBED_OK) std::memset(result, 0, sizeof(*result));
    return s;
}

/* Autotune cache management */
void lembed_autotune_clear_cache(const char* model_name) {
    /* Cache entries record the model_code, so a caller holding the canonical
     * name would otherwise purge nothing at all. Resolve to the stored string
     * first. An unknown model is a no-op rather than a reason to empty the
     * cache: a typo must not cost every other model its tuning. */
    const char* canonical = model_name;
    if (model_name) {
        int idx = lembed_resolve_text_model(model_name);
        if (idx < 0) return;
        canonical = lembed__text_models[idx].model_code;
    }
    lembed::detail::clear_autotune_cache(canonical);
    /* A stored model selection was ranked from these tunings: once one is
     * gone, the decision must be made again. Clearing everything (NULL)
     * already removed the selection directory. */
    if (model_name) {
        lembed::detail::clear_autotune_cache_in_dir(
            lembed::detail::autotune_cache_dir() + "/" +
                lembed::detail::selection_cache_subdir(),
            "auto_select");
    }
}

/* C-linkage wrappers for autotune unified API (exported from shared lib) */
extern "C" {

lembed_status_t lembed_autotune_unified(
        lembed_task_t task,
        const char* model_name,
        lembed_autotune_mode_t mode,
        lembed_unified_tuning_result_t* result) {
    /* The facade checks task and mode, but forwarding them by value would
     * already read the enums: check here on the raw values. */
    lembed_status_t es = lembed::detail::check_autotune_enums(task, mode, nullptr);
    if (es != LEMBED_OK) {
        if (result) std::memset(result, 0, sizeof(*result));
        return es;
    }
    return lembed::detail::lembed_autotune_unified(task, model_name, mode, result);
}

lembed_status_t lembed_autotune_unified_config(
        lembed_task_t task,
        const char* model_name,
        double target_latency_ms,
        lembed_unified_tuning_result_t* result) {
    lembed_status_t es = lembed::detail::check_enum(
        task, LEMBED_TASK_EMBEDDING, LEMBED_TASK_SPARSE, "autotune task");
    if (es != LEMBED_OK) {
        if (result) std::memset(result, 0, sizeof(*result));
        return es;
    }
    return lembed::detail::lembed_autotune_unified_config(task, model_name, target_latency_ms, result);
}

void lembed_autotune_unified_clear_cache(lembed_task_t task, const char* model_name) {
    /* void: an unknown task is a no-op, as in the facade. */
    if (lembed::detail::check_enum(task, LEMBED_TASK_EMBEDDING, LEMBED_TASK_SPARSE,
                                   "autotune task") != LEMBED_OK)
        return;
    lembed::detail::lembed_autotune_unified_clear_cache(task, model_name);
}

/* The implementation is an inline C++ function in lembed::detail. Without this
 * wrapper the .def export only resolved through MSVC's match on the decorated
 * name, which exists only while some call stays out of line: once the
 * optimiser inlined the last one, the link failed with LNK2001. */
void lembed_reranker_autotune_clear_cache(const char* model_name) {
    lembed::detail::lembed_reranker_autotune_clear_cache(model_name);
}

lembed_autotune_options_t lembed_autotune_options_default(lembed_task_t task) {
    /* An unknown task cannot be defaulted: fall back to EMBEDDING, whose
     * options validate; the caller's own task value would not. */
    if (lembed::detail::check_enum(task, LEMBED_TASK_EMBEDDING, LEMBED_TASK_SPARSE,
                                   "autotune task") != LEMBED_OK)
        return lembed::detail::autotune_options_default(LEMBED_TASK_EMBEDDING);
    return lembed::detail::autotune_options_default(task);
}

lembed_status_t lembed_autotune_ex(
        const char* model_name,
        const lembed_autotune_options_t* options,
        lembed_unified_tuning_result_t* result) {
    return lembed::detail::autotune_ex_impl(model_name, options, result);
}

} /* extern "C" */
