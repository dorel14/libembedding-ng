/*
 * libembedding - detail/onnx_session_impl.hpp
 * ONNX Runtime C API wrapper
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_DETAIL_ONNX_SESSION_IMPL_HPP
#define LIBEMBEDDING_DETAIL_ONNX_SESSION_IMPL_HPP

#include <onnxruntime_c_api.h>

/* widen_path() below calls MultiByteToWideChar/CP_UTF8 under _WIN32. This
 * header used to rely on another one having pulled <windows.h> in first, which
 * held for every build except a translation unit that reaches the ONNX backend
 * before the rest of the umbrella -- including tests/test_quantization_auto.cpp,
 * where autotuner.h sorts before libembedding.h. Declaring what you use is the
 * fix; NOMINMAX keeps the min/max macros out of the way, per the Windows
 * constraint in AGENTS.md. */
#if defined(_WIN32) || defined(WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "../error.h"
#include "cpu_count.hpp"

/* Implementation of the public lembed_onnxruntime_version() declared in
 * config.h. It lives here because this is the first header that includes
 * onnxruntime_c_api.h, and config.h is deliberately dependency-free so that a
 * C consumer can read the library version without pulling in ORT.
 *
 * Benchmarks must record it: quantized throughput depends on the runtime as much
 * as on the weights, since the QDQ fusion that turns DequantizeLinear +
 * MatMulInteger into QLinearMatMul is a runtime feature. */
extern "C" const char* lembed_onnxruntime_version(void) {
    const OrtApiBase* base = OrtGetApiBase();
    return (base && base->GetVersionString) ? base->GetVersionString() : "unknown";
}

namespace lembed { namespace detail {

/* RAII helper to release ORT objects */

/* ONNX Runtime telemetry is turned off unless the user asks for it.
 *
 * Since 1.31 the official Linux and macOS builds of ORT (the ones bundled in
 * the wheels) report to Microsoft by default: a hashed device id, the model
 * file name, graph and weight hashes and run durations, sent to
 * mobile.events.data.microsoft.com, plus a device id stored under
 * ~/.cache/Microsoft/DeveloperTools/.onnxruntime. A library embedded in other
 * people's applications must not do that silently.
 *
 * On POSIX the only full opt-out is ORT_DISABLE_TELEMETRY, read once when
 * ORT's default Env is built, i.e. on the first ORT call that needs it, which
 * can be CreateSessionOptions as well as CreateEnv. So the variable is set
 * from ort_api(), the entry point of every ORT call in this library, before
 * anything else runs. DisableTelemetryEvents() after CreateEnv also covers
 * Windows, where ORT's ETW provider ignores the variable.
 *
 * A user who sets ORT_DISABLE_TELEMETRY themselves keeps their choice: a falsy
 * value (0, false, ...) leaves ORT's telemetry on. */
inline bool ort_telemetry_disabled() {
    static const bool disabled = []() {
        const char* value = std::getenv("ORT_DISABLE_TELEMETRY");
        if (!value) {
#if !defined(_WIN32)
            setenv("ORT_DISABLE_TELEMETRY", "1", 0);
#endif
            return true;
        }
        std::string v(value);
        for (char& c : v) c = (char)std::tolower((unsigned char)c);
        return v == "1" || v == "true" || v == "yes" || v == "on" || v == "y";
    }();
    return disabled;
}

/* Singleton ORT environment */
inline const OrtApi* ort_api() {
    static const OrtApi* api = []() {
        (void)ort_telemetry_disabled();
        const OrtApiBase* base = OrtGetApiBase();
        const OrtApi* a = base ? base->GetApi(ORT_API_VERSION) : nullptr;
        if (!a) {
            /* GetApi() returns NULL when the onnxruntime library that was
             * actually loaded is older than the headers we were built with
             * (e.g. the Windows System32 copy shadowing ours). Dereferencing
             * it would crash on the first ORT call, so fail with the versions. */
            const char* loaded = base && base->GetVersionString
                                     ? base->GetVersionString() : "unknown";
            throw std::runtime_error(
                std::string("ONNX Runtime API version ") +
                std::to_string(ORT_API_VERSION) +
                " is not supported by the loaded onnxruntime library (version " +
                (loaded ? loaded : "unknown") + ")");
        }
        return a;
    }();
    return api;
}
inline OrtEnv* ort_env() {
    static OrtEnv* env = nullptr;
    static std::once_flag flag;
    std::call_once(flag, []() {
        const OrtApi* api = ort_api();
        OrtStatus* status = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "libembedding", &env);
        if (status) {
            const char* msg = api->GetErrorMessage(status);
            std::string err = std::string("Failed to create ORT env: ") + msg;
            api->ReleaseStatus(status);
            throw std::runtime_error(err);
        }
        if (ort_telemetry_disabled()) {
            /* Best effort: a build without telemetry may refuse the call. */
            OrtStatus* st = api->DisableTelemetryEvents(env);
            if (st) api->ReleaseStatus(st);
        }
    });
    return env;
}

/* Check ORT status and throw on error */
inline void ort_check(OrtStatus* status) {
    if (status) {
        const OrtApi* api = ort_api();
        const char* msg = api->GetErrorMessage(status);
        std::string err(msg);
        api->ReleaseStatus(status);
        throw std::runtime_error(err);
    }
}

/* Thrown when an execution provider other than CPU was requested and cannot be
 * attached to the session (decision D3).
 *
 * LEMBED_PROVIDER_CPU is the default of every options struct and there is no
 * "auto" provider value, so any other value is an explicit request. It used to
 * fall back to CPU without a word, which made a CPU run look like a GPU one.
 * The create functions map this type to LEMBED_ERROR_UNSUPPORTED through
 * onnx_create_status(); every other exception keeps its historical status. */
class provider_unavailable_error : public std::runtime_error {
public:
    explicit provider_unavailable_error(const std::string& what)
        : std::runtime_error(what) {}
};

/* Status a create function returns for an exception caught while building an
 * ONNX context: LEMBED_ERROR_UNSUPPORTED for an unavailable provider,
 * `fallback` (the code that path has always returned) for anything else. */
inline lembed_status_t onnx_create_status(const std::exception& e,
                                          lembed_status_t fallback) {
    return dynamic_cast<const provider_unavailable_error*>(&e)
        ? LEMBED_ERROR_UNSUPPORTED : fallback;
}

/* Non-throwing check for the providers this build can never attach (no
 * USE_CUDA / USE_DML / USE_TENSORRT, CoreML off Apple, llama.cpp, unknown
 * value). Returns true and fills *message when `provider` is one of them.
 *
 * The create functions call it first through onnx_provider_precheck(), so the
 * common "explicit provider unavailable" failure is a plain status return and
 * never an exception crossing the extern "C" boundary: MSVC /EHsc treats
 * extern "C" functions as nothrow and, under /O2, may drop the handlers
 * around code it inlined into them. A provider that is compiled in but fails to
 * attach at runtime still throws from apply_provider_config(). */
inline bool provider_never_available(int provider, std::string* message) {
    const char* name = nullptr;
    const char* why = nullptr;
    std::string unknown;
    switch (provider) {
        case 0: /* CPU */
            return false;
        case 1: /* CUDA */
#ifdef USE_CUDA
            return false;
#else
            name = "CUDA";
            why = "this build has no CUDA support (USE_CUDA)";
            break;
#endif
        case 2: /* CoreML */
#if defined(__APPLE__)
            return false;
#else
            name = "CoreML";
            why = "CoreML exists on Apple platforms only";
            break;
#endif
        case 3: /* DirectML (Windows only, requires onnxruntime-dml) */
#if (defined(_WIN32) || defined(WIN32)) && defined(USE_DML)
            return false;
#else
            name = "DirectML";
            why = "this build has no DirectML support (USE_DML)";
            break;
#endif
        case 4: /* TensorRT */
#ifdef USE_TENSORRT
            return false;
#else
            name = "TensorRT";
            why = "this build has no TensorRT support (USE_TENSORRT)";
            break;
#endif
        case 5: /* LEMBED_PROVIDER_LLAMACPP */
            name = "llama.cpp";
            why = "it is not an ONNX Runtime execution provider; load a .gguf "
                  "model to use the llama.cpp backend";
            break;
        default:
            unknown = std::to_string(provider);
            name = unknown.c_str();
            why = "unknown lembed_execution_provider_t value";
            break;
    }
    if (message) {
        *message = std::string("Execution provider ") + name +
                   " was requested but is not available: " + why +
                   ". Use LEMBED_PROVIDER_CPU (provider=\"cpu\") to run on the CPU.";
    }
    return true;
}

/* LEMBED_OK when `provider` may be attempted, else LEMBED_ERROR_UNSUPPORTED
 * with the thread-local error set. Never throws for those cases. */
inline lembed_status_t onnx_provider_precheck(int provider) {
    std::string message;
    if (!provider_never_available(provider, &message)) return LEMBED_OK;
    set_error(message);
    return LEMBED_ERROR_UNSUPPORTED;
}

/* Releases an OrtSessionOptions when the scope ends, exception or not. */
struct SessionOptionsGuard {
    OrtSessionOptions* opts;
    explicit SessionOptionsGuard(OrtSessionOptions* o) : opts(o) {}
    ~SessionOptionsGuard() { if (opts) ort_api()->ReleaseSessionOptions(opts); }
    SessionOptionsGuard(const SessionOptionsGuard&) = delete;
    SessionOptionsGuard& operator=(const SessionOptionsGuard&) = delete;
};

/* Wrapper around an ORT session */
class OnnxSession {
public:
    OnnxSession() : session_(nullptr), allocator_(nullptr) {}
    ~OnnxSession() {
        if (session_) ort_api()->ReleaseSession(session_);
    }

    OnnxSession(const OnnxSession&) = delete;
    OnnxSession& operator=(const OnnxSession&) = delete;
    OnnxSession(OnnxSession&& other) noexcept
        : session_(other.session_), allocator_(other.allocator_),
          input_names_(std::move(other.input_names_)),
          output_names_(std::move(other.output_names_)) {
        other.session_ = nullptr;
    }

    /* Create session from file path */
    void load_from_file(const char* model_path,
                        int num_threads = 0,
                        int provider = 0 /* CPU */,
                        int quantization = 0) {
        const OrtApi* api = ort_api();
        OrtSessionOptions* opts = nullptr;

        ort_check(api->CreateSessionOptions(&opts));
        /* Released on every exit: apply_provider_config() and ort_check() throw,
         * and the options used to leak on those paths. */
        SessionOptionsGuard opts_guard(opts);
        ort_check(api->EnableMemPattern(opts));
        ort_check(api->EnableCpuMemArena(opts));

        /* Graph optimization level 3 (all optimizations) */
        ort_check(api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));

        /* Thread configuration. 0 = auto is resolved here rather than left to
         * ONNX Runtime, whose own default behaved like a single thread on a
         * 2-core Linux VM (#202): every backend now reads "auto" the same way. */
        ort_check(api->SetIntraOpNumThreads(opts, resolve_thread_count(num_threads)));
        ort_check(api->SetInterOpNumThreads(opts, 1));

        /* Execution provider */
        apply_provider_config(api, opts, provider);
        apply_quantization_config(api, opts, quantization);

        #if defined(_WIN32) || defined(WIN32)
            std::wstring path_w;
            int n = MultiByteToWideChar(CP_UTF8, 0, model_path, -1, NULL, 0);
            if (n > 0) {
                path_w.resize(n);
                MultiByteToWideChar(CP_UTF8, 0, model_path, -1, path_w.data(), n);
            }
            ort_check(api->CreateSession(ort_env(), path_w.c_str(), opts, &session_));
        #else
            ort_check(api->CreateSession(ort_env(), model_path, opts, &session_));
        #endif

        ort_check(api->GetAllocatorWithDefaultOptions(&allocator_));
        query_io_names();
    }

    /* Create session from memory buffer */
    void load_from_memory(const void* data, size_t size,
                          int num_threads = 0,
                          int provider = 0,
                          int quantization = 0) {
        const OrtApi* api = ort_api();
        OrtSessionOptions* opts = nullptr;

        ort_check(api->CreateSessionOptions(&opts));
        SessionOptionsGuard opts_guard(opts);
        ort_check(api->EnableMemPattern(opts));
        ort_check(api->EnableCpuMemArena(opts));
        ort_check(api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL));

        /* 0 = auto, resolved as in load_from_file() (#202). */
        ort_check(api->SetIntraOpNumThreads(opts, resolve_thread_count(num_threads)));
        ort_check(api->SetInterOpNumThreads(opts, 1));

        apply_provider_config(api, opts, provider);
        apply_quantization_config(api, opts, quantization);

        ort_check(api->CreateSessionFromArray(ort_env(), data, size, opts, &session_));

        ort_check(api->GetAllocatorWithDefaultOptions(&allocator_));
        query_io_names();
    }

    /* Check if a specific input name exists */
    bool has_input(const char* name) const {
        for (const auto& n : input_names_) {
            if (n == name) return true;
        }
        return false;
    }

    /* Get output names */
    const std::vector<std::string>& output_names() const { return output_names_; }
    const std::vector<std::string>& input_names() const { return input_names_; }

    /* Run inference with named inputs
     * Returns output tensor data and shape info
     */
    struct TensorResult {
        std::vector<float> data;
        std::vector<int64_t> shape;
    };

    /* Run with input_ids and attention_mask (and optionally token_type_ids).
     * If preferred_output >= 0, only that output tensor is requested from ORT,
     * and the result vector will contain exactly one element at index 0. */
    std::vector<TensorResult> run(
            const int64_t* input_ids, const int64_t* attention_mask,
            const int64_t* token_type_ids, /* may be NULL */
            int batch_size, int seq_length,
            int preferred_output = -1) {

        const OrtApi* api = ort_api();

        /* Build input tensors */
        OrtMemoryInfo* mem_info = nullptr;
        ort_check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info));

        int64_t input_shape[2] = { batch_size, seq_length };
        size_t input_size = (size_t)batch_size * seq_length;

        std::vector<OrtValue*> input_values;
        std::vector<const char*> input_name_ptrs;

        /* input_ids */
        OrtValue* ids_val = nullptr;
        ort_check(api->CreateTensorWithDataAsOrtValue(
            mem_info, (void*)input_ids, input_size * sizeof(int64_t),
            input_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &ids_val));
        input_values.push_back(ids_val);
        input_name_ptrs.push_back("input_ids");

        /* attention_mask (if model accepts it) */
        OrtValue* mask_val = nullptr;
        if (has_input("attention_mask")) {
            ort_check(api->CreateTensorWithDataAsOrtValue(
                mem_info, (void*)attention_mask, input_size * sizeof(int64_t),
                input_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &mask_val));
            input_values.push_back(mask_val);
            input_name_ptrs.push_back("attention_mask");
        }

        /* token_type_ids (if model accepts it) */
        OrtValue* type_val = nullptr;
        if (token_type_ids && has_input("token_type_ids")) {
            ort_check(api->CreateTensorWithDataAsOrtValue(
                mem_info, (void*)token_type_ids, input_size * sizeof(int64_t),
                input_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &type_val));
            input_values.push_back(type_val);
            input_name_ptrs.push_back("token_type_ids");
        }

        /* Output names (request only the needed output if specified) */
        std::vector<const char*> output_name_ptrs;
        size_t num_outputs;
        if (preferred_output >= 0 && preferred_output < (int)output_names_.size()) {
            output_name_ptrs.push_back(output_names_[preferred_output].c_str());
            num_outputs = 1;
        } else {
            for (const auto& n : output_names_)
                output_name_ptrs.push_back(n.c_str());
            num_outputs = output_names_.size();
        }
        std::vector<OrtValue*> output_values(num_outputs, nullptr);

        /* Run inference */
        ort_check(api->Run(session_, nullptr,
                          input_name_ptrs.data(), input_values.data(),
                          input_name_ptrs.size(),
                          output_name_ptrs.data(), num_outputs,
                          output_values.data()));

        /* Extract results */
        std::vector<TensorResult> results;
        for (size_t i = 0; i < num_outputs; i++) {
            TensorResult tr;

            OrtTensorTypeAndShapeInfo* info = nullptr;
            ort_check(api->GetTensorTypeAndShape(output_values[i], &info));

            size_t ndim = 0;
            ort_check(api->GetDimensionsCount(info, &ndim));
            tr.shape.resize(ndim);
            ort_check(api->GetDimensions(info, tr.shape.data(), ndim));

            size_t total = 1;
            for (auto d : tr.shape) total *= (size_t)d;
            tr.data.resize(total);

            float* out_data = nullptr;
            ort_check(api->GetTensorMutableData(output_values[i], (void**)&out_data));
            std::memcpy(tr.data.data(), out_data, total * sizeof(float));

            api->ReleaseTensorTypeAndShapeInfo(info);
            api->ReleaseValue(output_values[i]);
            results.push_back(std::move(tr));
        }

        /* Cleanup inputs */
        for (auto v : input_values) api->ReleaseValue(v);
        api->ReleaseMemoryInfo(mem_info);

        return results;
    }

    /* Run with a single float input (for image models) */
    std::vector<TensorResult> run_float(
            const char* input_name,
            const float* data, const int64_t* shape, int ndim) {

        const OrtApi* api = ort_api();

        OrtMemoryInfo* mem_info = nullptr;
        ort_check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem_info));

        size_t total = 1;
        for (int i = 0; i < ndim; i++) total *= (size_t)shape[i];

        OrtValue* input_val = nullptr;
        ort_check(api->CreateTensorWithDataAsOrtValue(
            mem_info, (void*)data, total * sizeof(float),
            shape, ndim, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_val));

        const char* input_names[] = { input_name };
        std::vector<const char*> output_name_ptrs;
        for (const auto& n : output_names_) {
            output_name_ptrs.push_back(n.c_str());
        }

        size_t num_outputs = output_names_.size();
        std::vector<OrtValue*> output_values(num_outputs, nullptr);

        ort_check(api->Run(session_, nullptr,
                          input_names, &input_val, 1,
                          output_name_ptrs.data(), num_outputs,
                          output_values.data()));

        std::vector<TensorResult> results;
        for (size_t i = 0; i < num_outputs; i++) {
            TensorResult tr;
            OrtTensorTypeAndShapeInfo* info = nullptr;
            ort_check(api->GetTensorTypeAndShape(output_values[i], &info));

            size_t od = 0;
            ort_check(api->GetDimensionsCount(info, &od));
            tr.shape.resize(od);
            ort_check(api->GetDimensions(info, tr.shape.data(), od));

            size_t ot = 1;
            for (auto d : tr.shape) ot *= (size_t)d;
            tr.data.resize(ot);

            float* out = nullptr;
            ort_check(api->GetTensorMutableData(output_values[i], (void**)&out));
            std::memcpy(tr.data.data(), out, ot * sizeof(float));

            api->ReleaseTensorTypeAndShapeInfo(info);
            api->ReleaseValue(output_values[i]);
            results.push_back(std::move(tr));
        }

        api->ReleaseValue(input_val);
        api->ReleaseMemoryInfo(mem_info);

        return results;
    }

    /* Select the best output tensor by key precedence */
    int select_output(const char* preferred_name = nullptr) const {
        /* If only one output, use it */
        if (output_names_.size() == 1) return 0;

        /* If preferred name given, look for it */
        if (preferred_name) {
            for (size_t i = 0; i < output_names_.size(); i++) {
                if (output_names_[i] == preferred_name) return (int)i;
            }
        }

        /* Output key precedence (matching fastembed-rs) */
        static const char* precedence[] = {
            "text_embeds",
            "last_hidden_state",
            "sentence_embedding",
            nullptr
        };

        for (int p = 0; precedence[p]; p++) {
            for (size_t i = 0; i < output_names_.size(); i++) {
                if (output_names_[i] == precedence[p]) return (int)i;
            }
        }

        /* Fallback to first output */
        return 0;
    }

private:
    OrtSession* session_;
    OrtAllocator* allocator_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;

    void query_io_names() {
        const OrtApi* api = ort_api();

        /* Input names */
        size_t num_inputs = 0;
        ort_check(api->SessionGetInputCount(session_, &num_inputs));
        for (size_t i = 0; i < num_inputs; i++) {
            char* name = nullptr;
            ort_check(api->SessionGetInputName(session_, i, allocator_, &name));
            input_names_.push_back(name);
            allocator_->Free(allocator_, name);
        }

        /* Output names */
        size_t num_outputs = 0;
        ort_check(api->SessionGetOutputCount(session_, &num_outputs));
        for (size_t i = 0; i < num_outputs; i++) {
            char* name = nullptr;
            ort_check(api->SessionGetOutputName(session_, i, allocator_, &name));
            output_names_.push_back(name);
            allocator_->Free(allocator_, name);
        }
    }

/* =========================================================================
 * Quantization configuration for quantized ONNX models.
 * Uses ORT session config entries (compatible with ORT >= 1.16).
 * For ORT >= 1.22+, consider migrating to OrtQuantizationConfig API.
 * ========================================================================= */
    void apply_quantization_config(const OrtApi* api, OrtSessionOptions* opts, int quantization) {
        switch (quantization) {
            case 1: /* LEMBED_QUANTIZATION_STATIC */
                ort_check(api->AddSessionConfigEntry(opts, "session.disable_quant_qdq", "0"));
                ort_check(api->AddSessionConfigEntry(opts, "session.enable_quant_qdq_cleanup", "1"));
                break;

            case 2: /* LEMBED_QUANTIZATION_DYNAMIC */
                ort_check(api->AddSessionConfigEntry(opts, "session.disable_prepacking", "0"));
                break;

            default: /* LEMBED_QUANTIZATION_NONE */
                break;
        }
    }

    /* =========================================================================
     * Provider configuration
     * 0 = CPU (default, no extra setup needed)
     * 1 = CUDA
     * 2 = CoreML
     * 3 = DirectML
     * 4 = TensorRT
     *
     * 5 = llama.cpp (not an ONNX Runtime provider)
     *
     * CPU needs nothing. Every other value is an explicit request (CPU is the
     * default and there is no "auto" provider), so a provider this build or
     * this machine cannot attach throws provider_unavailable_error, which the
     * create functions return as LEMBED_ERROR_UNSUPPORTED (decision D3). It
     * used to fall back to CPU silently. Checked before the model is parsed,
     * so the failure is cheap.
     * ========================================================================= */
    [[noreturn]] static void provider_unavailable(const char* name, const char* why) {
        throw provider_unavailable_error(
            std::string("Execution provider ") + name +
            " was requested but is not available: " + why +
            ". Use LEMBED_PROVIDER_CPU (provider=\"cpu\") to run on the CPU.");
    }

    /* Appends a provider whose OrtStatus says whether it worked. */
    static void append_or_throw(const OrtApi* api, OrtStatus* status, const char* name) {
        if (!status) return;
        std::string why = api->GetErrorMessage(status);
        api->ReleaseStatus(status);
        provider_unavailable(name, why.c_str());
    }

    void apply_provider_config(const OrtApi* api, OrtSessionOptions* opts, int provider) {
        (void)api;
        (void)opts;
        /* Providers this build can never attach: same check the create
         * functions run first (onnx_provider_precheck), kept here for direct
         * callers of load_from_*. */
        std::string message;
        if (provider_never_available(provider, &message))
            throw provider_unavailable_error(message);

        switch (provider) {
#ifdef USE_CUDA
            case 1: { /* CUDA */
                OrtCUDAProviderOptions cuda_opts;
                memset(&cuda_opts, 0, sizeof(cuda_opts));
                append_or_throw(api,
                    api->SessionOptionsAppendExecutionProvider_CUDA(opts, &cuda_opts),
                    "CUDA");
                return;
            }
#endif
#if defined(__APPLE__)
            case 2: /* CoreML */
                /* Generic, string-keyed entry point (CoreML since ORT 1.20):
                 * unlike OrtSessionOptionsAppendExecutionProvider_CoreML it
                 * needs no coreml_provider_factory.h, which only the GitHub
                 * osx archive ships (the NuGet package does not). */
                append_or_throw(api,
                    api->SessionOptionsAppendExecutionProvider(
                        opts, "CoreML", nullptr, nullptr, 0),
                    "CoreML");
                return;
#endif
#if (defined(_WIN32) || defined(WIN32)) && defined(USE_DML)
            case 3: /* DirectML (Windows only, requires onnxruntime-dml) */
                append_or_throw(api,
                    OrtSessionOptionsAppendExecutionProvider_Dml(opts, 0), "DirectML");
                return;
#endif
#ifdef USE_TENSORRT
            case 4: { /* TensorRT */
                OrtTensorRTProviderOptions trt_opts;
                memset(&trt_opts, 0, sizeof(trt_opts));
                append_or_throw(api,
                    api->SessionOptionsAppendExecutionProvider_TensorRT(opts, &trt_opts),
                    "TensorRT");
                return;
            }
#endif
            default: /* CPU */
                return;
        }
    }
};

}} /* namespace lembed::detail */

#endif /* LIBEMBEDDING_DETAIL_ONNX_SESSION_IMPL_HPP */
