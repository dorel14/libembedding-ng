/*
 * libembedding - C Header-Only Embedding Library
 * error.h - Error codes and error reporting
 *
 * Auteur: Adib Mohsin (pacifio/libembedding), David Orel
 * Version: 2.0.5
 *
 * SPDX-License-Identifier: MIT
 */
#if defined(_WIN32) || defined(WIN32)
#include <BaseTsd.h>
typedef SSIZE_T ssize_t;
#endif

#if defined(__cplusplus)
#define LEMBED_TLS thread_local
#else
#define LEMBED_TLS _Thread_local
#endif

#ifndef LIBEMBEDDING_ERROR_H
#define LIBEMBEDDING_ERROR_H

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LEMBED_OK = 0,
    LEMBED_ERROR_INVALID_ARGUMENT,
    LEMBED_ERROR_OUT_OF_MEMORY,
    LEMBED_ERROR_ONNX_RUNTIME,
    LEMBED_ERROR_TOKENIZER,
    LEMBED_ERROR_DOWNLOAD,
    LEMBED_ERROR_IO,
LEMBED_ERROR_MODEL_NOT_FOUND,
    LEMBED_ERROR_UNSUPPORTED,
    /* Reserved: never returned by the current implementation. Dynamic
     * quantization used to force batch_size = num_texts and reject a smaller
     * explicit batch; that guard was removed, and nothing raised this code
     * since. It is kept so the values after it do not shift -- removing an
     * entry from a public enum is an ABI break, and a C consumer compiled
     * against the old header would silently compare against the wrong code.
     * Do not reintroduce a return path on it: report the argument as
     * LEMBED_ERROR_INVALID_ARGUMENT instead. */
    LEMBED_ERROR_BATCH_SIZE,
    LEMBED_ERROR_LLAMA,
    LEMBED_ERROR_CACHE_MISS,
    /* The GGUF runtime (this library's own ggml graph, used by the sparse
     * backend). Appended rather than inserted: removing or reordering an entry
     * of a public enum is an ABI break, and a C consumer compiled against the
     * old header would silently compare against the wrong code.
     * LEMBED_ERROR_LLAMA would have been the wrong code -- llama.cpp is not
     * involved. */
    LEMBED_ERROR_GGUF,
} lembed_status_t;

/* Return a static string for the given status code */
const char* lembed_status_message(lembed_status_t status);

/* Return thread-local detailed error string (set by the last failing call) */
const char* lembed_last_error(void);

#ifdef __cplusplus
}
#endif

/* ---- Implementation ---- */
#ifdef LIBEMBEDDING_IMPLEMENTATION
#ifndef LIBEMBEDDING_ERROR_IMPL
#define LIBEMBEDDING_ERROR_IMPL

#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static LEMBED_TLS char lembed__error_buf[1024] = {0};

const char* lembed_status_message(lembed_status_t status) {
    switch (status) {
        case LEMBED_OK:                     return "Success";
        case LEMBED_ERROR_INVALID_ARGUMENT: return "Invalid argument";
        case LEMBED_ERROR_OUT_OF_MEMORY:    return "Out of memory";
        case LEMBED_ERROR_ONNX_RUNTIME:     return "ONNX Runtime error";
        case LEMBED_ERROR_TOKENIZER:        return "Tokenizer error";
        case LEMBED_ERROR_DOWNLOAD:         return "Download error";
        case LEMBED_ERROR_IO:               return "I/O error";
        case LEMBED_ERROR_MODEL_NOT_FOUND:  return "Model not found";
        case LEMBED_ERROR_UNSUPPORTED:      return "Unsupported operation";
        case LEMBED_ERROR_BATCH_SIZE:       return "Invalid batch size for quantization mode";
        case LEMBED_ERROR_LLAMA:            return "llama.cpp error";
        case LEMBED_ERROR_CACHE_MISS:       return "Cache miss";
        case LEMBED_ERROR_GGUF:             return "GGUF runtime error";
        default:                            return "Unknown error";
    }
}

const char* lembed_last_error(void) {
    return lembed__error_buf;
}

#ifdef __cplusplus
} /* extern "C" */
#endif

/* Internal helper to set the error message (C++ linkage for detail headers) */
#ifdef __cplusplus
#include <string>
namespace lembed { namespace detail {
    inline void set_error(const char* msg) {
        strncpy(lembed__error_buf, msg, sizeof(lembed__error_buf) - 1);
        lembed__error_buf[sizeof(lembed__error_buf) - 1] = '\0';
    }
    inline void set_error(const std::string& msg) {
        set_error(msg.c_str());
    }
}} /* namespace lembed::detail */
#else
static inline void lembed__set_error(const char* msg) {
    strncpy(lembed__error_buf, msg, sizeof(lembed__error_buf) - 1);
    lembed__error_buf[sizeof(lembed__error_buf) - 1] = '\0';
}
#endif

#endif /* LIBEMBEDDING_ERROR_IMPL */
#endif /* LIBEMBEDDING_IMPLEMENTATION */

#endif /* LIBEMBEDDING_ERROR_H*/

