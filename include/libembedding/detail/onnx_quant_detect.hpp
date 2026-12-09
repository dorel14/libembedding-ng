/*
 * libembedding - detail/onnx_quant_detect.hpp
 * Detects ONNX graphs that quantize their activations at run time
 *
 * Auteur: David Orel
 * Version: 2.0.5
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_DETAIL_ONNX_QUANT_DETECT_HPP
#define LIBEMBEDDING_DETAIL_ONNX_QUANT_DETECT_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <istream>
#include <string>
#include <vector>

namespace lembed { namespace detail {

/* Why this exists (T46). DynamicQuantizeLinear, and ORT's fused
 * DynamicQuantizeMatMul, compute their int8 scale over the whole input tensor.
 * In a padded batch that tensor holds every text of the batch, so a text's
 * vector depends on its neighbours and on the padding: measured on gte-base,
 * cosine 0.970 min against the same text run alone (FP32: 1.00000). Batching
 * such a model makes embeddings non-reproducible (the LRU cache and reference
 * vectors disagree with a fresh run) for a throughput gain that only exists on
 * short texts. Those models therefore run one text per ORT call.
 *
 * Op types are stored as plain strings in the ONNX protobuf, so a byte search
 * is exact enough: the marker cannot appear inside a tensor name by accident
 * in any exporter we know of, and a false positive only costs throughput. */
static const char kDynamicQuantMarker[] = "DynamicQuantize";

/* Boyer-Moore-Horspool: weight bytes rarely match the marker's last byte, so
 * the search mostly skips the marker's full length per step. A plain
 * std::search on a 540 MB FP32 file added ~1.3 s to model creation. This is
 * the fallback for buffers that do not parse as an ONNX model; see
 * OnnxQuantWalker below for the normal path. */
inline bool onnx_bytes_contain_dynamic_quant_marker(const void* data, size_t size) {
    if (!data || size == 0) return false;
    const char* begin = static_cast<const char*>(data);
    const char* end = begin + size;
    const char* m = kDynamicQuantMarker;
    const std::boyer_moore_horspool_searcher<const char*> searcher(
        m, m + (sizeof(kDynamicQuantMarker) - 1));
    return std::search(begin, end, searcher) != end;
}

/* Reads the file in chunks (no full copy in memory); a chunk keeps the tail of
 * the previous one so a marker split across two reads is still found. An
 * unreadable file counts as quantized: one text per run is the safe choice,
 * and the ORT load that follows reports the real error anyway. */
inline bool onnx_file_bytes_use_dynamic_quantization(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return true;
    const size_t overlap = sizeof(kDynamicQuantMarker) - 2;
    const size_t chunk = (size_t)1 << 20;
    std::vector<char> buf(chunk + overlap);
    size_t kept = 0;
    for (;;) {
        in.read(buf.data() + kept, (std::streamsize)chunk);
        const size_t got = (size_t)in.gcount();
        if (got == 0) break;
        const size_t len = kept + got;
        if (onnx_bytes_contain_dynamic_quant_marker(buf.data(), len)) return true;
        kept = std::min(overlap, len);
        std::memmove(buf.data(), buf.data() + len - kept, kept);
    }
    return in.bad();
}

enum class OnnxGraphScan { found, not_found, unparsable };

/* Why a protobuf walk. The byte search reads the whole file, and on an FP32
 * model the marker is never found, so every weight byte goes through it:
 * measured warm in Release, 105 ms for all-MiniLM-L6-v2 (90 MB) and 1.3 s for
 * bge-reranker-base (1.1 GB), against 3 and 7 ms for the walk. The weights live in GraphProto.initializer, so walking the message
 * structure and seeking over every field except the nodes reads a few hundred
 * KB instead. It is also exact: it looks at NodeProto.op_type only, in the
 * main graph, in subgraphs held by node attributes (If, Loop, Scan) and in
 * model-local functions.
 *
 * Field numbers are those of onnx.proto: ModelProto.graph = 7,
 * ModelProto.functions = 25, GraphProto.node = 1, NodeProto.op_type = 4,
 * NodeProto.attribute = 5, AttributeProto.g = 6, AttributeProto.graphs = 11,
 * FunctionProto.node = 7. Any malformed length, unknown wire type or missing
 * graph makes the walk give up (unparsable), and the caller falls back to the
 * byte search: a non-ONNX file can never be reported as unquantized by the
 * walk alone.
 *
 * The walker reads either a file (through a 64 KB window) or a buffer already
 * in memory: create_from_path reads the whole file and then scans that
 * buffer, so FP32 models loaded by path paid the full byte search on every
 * create. */
class OnnxQuantWalker {
public:
    OnnxQuantWalker(std::istream& in, uint64_t size)
        : in_(&in), size_(size), buf_(kBufSize), window_(buf_.data()) {}
    OnnxQuantWalker(const char* data, uint64_t size)
        : size_(size), window_(data), buf_len_((size_t)size) {}

    OnnxGraphScan run() {
        bool saw_graph = false;
        while (pos_ < size_) {
            uint64_t field = 0;
            int wire = 0;
            if (!tag(size_, field, wire)) return OnnxGraphScan::unparsable;
            if (wire != 2) {
                if (!skip_scalar(wire, size_)) return OnnxGraphScan::unparsable;
                continue;
            }
            uint64_t end = 0;
            if (!sub_end(size_, end)) return OnnxGraphScan::unparsable;
            bool ok = true;
            if (field == 7) {
                saw_graph = true;
                ok = graph(end, 0);
            } else if (field == 25) {
                ok = function(end);
            } else {
                ok = skip_to(end);
            }
            if (!ok) return OnnxGraphScan::unparsable;
            if (found_) return OnnxGraphScan::found;
        }
        /* Strict on purpose: trailing bytes mean this is not a plain ONNX
         * file, and the byte search then decides (same answer, slower). */
        if (!saw_graph || pos_ != size_) return OnnxGraphScan::unparsable;
        return OnnxGraphScan::not_found;
    }

private:
    static constexpr int kMaxDepth = 32;
    static constexpr size_t kBufSize = 64 * 1024;

    /* Own 64 KB window over the file: per-byte istream::get() costs several
     * ms per MB with MSVC, and a skip only moves pos_, so the bytes of a
     * skipped field are never read unless the next field lives in them. */
    bool fill() {
        if (pos_ >= buf_start_ && pos_ - buf_start_ < buf_len_) return true;
        if (pos_ >= size_ || !in_) return false; /* memory mode: whole buffer */
        in_->clear();
        in_->seekg((std::streamoff)pos_, std::ios::beg);
        in_->read(buf_.data(), (std::streamsize)buf_.size());
        buf_start_ = pos_;
        buf_len_ = (size_t)in_->gcount();
        return buf_len_ > 0;
    }

    int get_byte() {
        if (!fill()) return -1;
        return (unsigned char)window_[(size_t)(pos_++ - buf_start_)];
    }

    bool varint(uint64_t limit, uint64_t& v) {
        v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            if (pos_ >= limit) return false;
            const int c = get_byte();
            if (c < 0) return false;
            v |= (uint64_t)(c & 0x7F) << shift;
            if ((c & 0x80) == 0) return true;
        }
        return false;
    }

    /* limit is the end of the enclosing message: a tag may not straddle it. */
    bool tag(uint64_t limit, uint64_t& field, int& wire) {
        uint64_t v = 0;
        if (!varint(limit, v)) return false;
        field = v >> 3;
        wire = (int)(v & 7);
        return field != 0;
    }

    /* Reads a length prefix and returns where that sub-message ends; it must
     * fit inside its parent. */
    bool sub_end(uint64_t limit, uint64_t& end) {
        uint64_t len = 0;
        if (!varint(limit, len)) return false;
        if (len > limit - pos_) return false;
        end = pos_ + len;
        return true;
    }

    /* end was bounds-checked against the file size by sub_end. */
    bool skip_to(uint64_t end) {
        if (end < pos_ || end > size_) return false;
        pos_ = end;
        return true;
    }

    bool skip_scalar(int wire, uint64_t limit) {
        uint64_t v = 0;
        switch (wire) {
        case 0: return varint(limit, v);
        case 1: return limit - pos_ >= 8 && skip_to(pos_ + 8);
        case 5: return limit - pos_ >= 4 && skip_to(pos_ + 4);
        default: return false; /* groups (3, 4) are not used by onnx.proto */
        }
    }

    /* Walks the fields of one message; on_field handles length-delimited
     * fields it cares about and returns false only on a parse error. */
    template <typename F>
    bool message(uint64_t end, F on_field) {
        while (pos_ < end && !found_) {
            uint64_t field = 0;
            int wire = 0;
            if (!tag(end, field, wire)) return false;
            if (wire != 2) {
                if (!skip_scalar(wire, end)) return false;
                continue;
            }
            uint64_t sub = 0;
            if (!sub_end(end, sub)) return false;
            if (!on_field(field, sub)) return false;
        }
        return found_ || pos_ == end;
    }

    bool graph(uint64_t end, int depth) {
        if (depth > kMaxDepth) return false;
        return message(end, [&](uint64_t field, uint64_t sub) {
            return field == 1 ? node(sub, depth) : skip_to(sub);
        });
    }

    bool function(uint64_t end) {
        return message(end, [&](uint64_t field, uint64_t sub) {
            return field == 7 ? node(sub, 0) : skip_to(sub);
        });
    }

    bool node(uint64_t end, int depth) {
        return message(end, [&](uint64_t field, uint64_t sub) {
            if (field == 4) return op_type(sub);
            if (field == 5) return attribute(sub, depth);
            return skip_to(sub);
        });
    }

    bool attribute(uint64_t end, int depth) {
        return message(end, [&](uint64_t field, uint64_t sub) {
            if (field == 6 || field == 11) return graph(sub, depth + 1);
            return skip_to(sub);
        });
    }

    /* Prefix match on the op type: DynamicQuantizeLinear,
     * DynamicQuantizeMatMul and DynamicQuantizeLSTM all count. The byte
     * search matches the marker anywhere, but every ONNX and ORT op that
     * contains it starts with it, so both agree on real graphs (checked on
     * the 41 cached models). */
    bool op_type(uint64_t end) {
        const size_t n = sizeof(kDynamicQuantMarker) - 1;
        if (end - pos_ >= n) {
            size_t i = 0;
            for (; i < n; i++) {
                const int c = get_byte();
                if (c < 0) return false;
                if ((char)c != kDynamicQuantMarker[i]) break;
            }
            if (i == n) found_ = true;
        }
        return skip_to(end);
    }

    std::istream* in_ = nullptr; /* null in memory mode */
    uint64_t size_;
    uint64_t pos_ = 0;
    bool found_ = false;
    std::vector<char> buf_;
    const char* window_;   /* buf_.data() for a file, the caller's buffer otherwise */
    uint64_t buf_start_ = 0;
    size_t buf_len_ = 0;
};

/* Protobuf walk first; byte search only when the buffer does not parse as an
 * ONNX model. */
inline bool onnx_bytes_use_dynamic_quantization(const void* data, size_t size) {
    if (!data || size == 0) return false;
    OnnxQuantWalker walker(static_cast<const char*>(data), (uint64_t)size);
    switch (walker.run()) {
    case OnnxGraphScan::found: return true;
    case OnnxGraphScan::not_found: return false;
    case OnnxGraphScan::unparsable: break;
    }
    return onnx_bytes_contain_dynamic_quant_marker(data, size);
}

inline OnnxGraphScan onnx_graph_scan_dynamic_quantization(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return OnnxGraphScan::unparsable;
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    if (size <= 0) return OnnxGraphScan::unparsable;
    in.seekg(0, std::ios::beg);
    OnnxQuantWalker walker(in, (uint64_t)size);
    return walker.run();
}

/* Protobuf walk first; byte search only when the file does not parse as an
 * ONNX model (and for unreadable or empty files, which keep their old
 * answers: quantized and unquantized). */
inline bool onnx_file_uses_dynamic_quantization(const std::string& path) {
    switch (onnx_graph_scan_dynamic_quantization(path)) {
    case OnnxGraphScan::found: return true;
    case OnnxGraphScan::not_found: return false;
    case OnnxGraphScan::unparsable: break;
    }
    return onnx_file_bytes_use_dynamic_quantization(path);
}

}} // namespace lembed::detail

#endif /* LIBEMBEDDING_DETAIL_ONNX_QUANT_DETECT_HPP */
