/*
 * libembedding - detail/image_preprocess_spec.hpp
 * Per-model image preprocessing recipe (HuggingFace preprocessor_config.json)
 *
 * Every registry image model has a recipe taken from the
 * preprocessor_config.json of its repository: normalisation, resize (shortest
 * edge kept in ratio, or an exact square), centre crop and resampling filter.
 * A local model folder reads the same fields from its own
 * preprocessor_config.json; without that file it keeps the historical
 * recipe (ImageNet mean/std, shortest edge 224, stb linear filter).
 *
 * The output size and crop arithmetic follow transformers'
 * get_resize_output_image_size() and center_crop() to the pixel.
 * python/tests/model_reference.py mirrors this table for its PIL reference.
 *
 * Auteur: David Orel
 * Version: 1.18.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_DETAIL_IMAGE_PREPROCESS_SPEC_HPP
#define LIBEMBEDDING_DETAIL_IMAGE_PREPROCESS_SPEC_HPP

#ifndef LIBEMBEDDING_NO_IMAGE

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "cJSON.h"
#include "libembedding/types.h"

namespace lembed { namespace detail {

/* How the decoded image is resized before the centre crop. */
enum image_resize_mode {
    IMAGE_RESIZE_SHORTEST_EDGE = 0, /* shortest edge -> resize_size, ratio kept */
    IMAGE_RESIZE_EXACT = 1          /* resize_size x resize_size, ratio not kept */
};

/* Resampling filter. PIL numbering is not used on purpose: LEGACY is not a
 * PIL filter, it is the stb linear filter libembedding used before 1.18. */
enum image_resample {
    IMAGE_RESAMPLE_LEGACY_LINEAR = 0, /* stb linear, historical rounding of the size */
    IMAGE_RESAMPLE_BILINEAR = 1,      /* PIL BILINEAR (resample 2) */
    IMAGE_RESAMPLE_BICUBIC = 2        /* PIL BICUBIC (resample 3) */
};

struct image_preprocess_spec {
    const char* repo;   /* repository the recipe comes from (registry model_code) */
    float mean[3];
    float std_dev[3];
    int resize_mode;    /* image_resize_mode */
    int resize_size;    /* shortest edge, or side of the exact square */
    int crop_size;      /* side of the square centre crop = model input side */
    int resample;       /* image_resample */
};

#define LEMBED_CLIP_MEAN { 0.48145466f, 0.4578275f, 0.40821073f }
#define LEMBED_CLIP_STD  { 0.26862954f, 0.26130258f, 0.27577711f }
#define LEMBED_IMAGENET_MEAN { 0.485f, 0.456f, 0.406f }
#define LEMBED_IMAGENET_STD  { 0.229f, 0.224f, 0.225f }

/* Indexed by lembed_image_model_t: keep the order of lembed__image_models.
 * Read from each repository's preprocessor_config.json on 2026-12-02; all six
 * use resample 3 (PIL bicubic). */
static const image_preprocess_spec image_preprocess_specs[] = {
    /* LEMBED_IMAGE_CLIP_VIT_B32 */
    { "Qdrant/clip-ViT-B-32-vision", LEMBED_CLIP_MEAN, LEMBED_CLIP_STD,
      IMAGE_RESIZE_SHORTEST_EDGE, 224, 224, IMAGE_RESAMPLE_BICUBIC },
    /* LEMBED_IMAGE_RESNET50: ConvNext processor, shortest_edge 224 and
     * crop_pct 0.875, so the resize is int(224 / 0.875) = 256, crop 224 */
    { "Qdrant/resnet50-onnx", LEMBED_IMAGENET_MEAN, LEMBED_IMAGENET_STD,
      IMAGE_RESIZE_SHORTEST_EDGE, 256, 224, IMAGE_RESAMPLE_BICUBIC },
    /* LEMBED_IMAGE_UNICOM_VIT_B16 */
    { "Qdrant/Unicom-ViT-B-16", LEMBED_CLIP_MEAN, LEMBED_CLIP_STD,
      IMAGE_RESIZE_SHORTEST_EDGE, 224, 224, IMAGE_RESAMPLE_BICUBIC },
    /* LEMBED_IMAGE_UNICOM_VIT_B32 */
    { "Qdrant/Unicom-ViT-B-32", LEMBED_CLIP_MEAN, LEMBED_CLIP_STD,
      IMAGE_RESIZE_SHORTEST_EDGE, 224, 224, IMAGE_RESAMPLE_BICUBIC },
    /* LEMBED_IMAGE_NOMIC_EMBED_VISION_V15: size {height 224, width 224} */
    { "nomic-ai/nomic-embed-vision-v1.5", LEMBED_CLIP_MEAN, LEMBED_CLIP_STD,
      IMAGE_RESIZE_EXACT, 224, 224, IMAGE_RESAMPLE_BICUBIC },
    /* LEMBED_IMAGE_CLIP_VIT_B32_QUANTIZED */
    { "Xenova/clip-vit-base-patch32", LEMBED_CLIP_MEAN, LEMBED_CLIP_STD,
      IMAGE_RESIZE_SHORTEST_EDGE, 224, 224, IMAGE_RESAMPLE_BICUBIC },
};

static_assert(sizeof(image_preprocess_specs) / sizeof(image_preprocess_specs[0]) ==
                  (size_t)LEMBED_IMAGE_MODEL_COUNT,
              "image_preprocess_specs needs one entry per lembed_image_model_t");

/* Recipe of a registry model (the caller has validated the enum). */
inline const image_preprocess_spec& registry_image_spec(lembed_image_model_t model) {
    return image_preprocess_specs[(int)model];
}

/* Recipe of a local folder without preprocessor_config.json: the one every
 * model used before 1.18, so such folders keep their vectors. */
inline image_preprocess_spec legacy_image_spec(int target_size = 224) {
    image_preprocess_spec s = { nullptr, LEMBED_IMAGENET_MEAN, LEMBED_IMAGENET_STD,
                                IMAGE_RESIZE_SHORTEST_EDGE, target_size, target_size,
                                IMAGE_RESAMPLE_LEGACY_LINEAR };
    return s;
}

/* Largest side of a resized image (before the crop). A very elongated input
 * (e.g. 16777216 x 1) would otherwise give a long side outside int range,
 * and the double -> int conversion is then undefined. */
static const double IMAGE_MAX_RESIZED_SIDE = (double)(1 << 20);

/* Checked conversion of a computed long side: throws instead of casting a
 * value that is not finite or lies outside [1, IMAGE_MAX_RESIZED_SIDE]. */
inline int image_checked_side(double v) {
    if (!std::isfinite(v) || v < 1.0 || v > IMAGE_MAX_RESIZED_SIDE)
        throw std::runtime_error("Image aspect ratio too extreme to resize");
    return (int)v;
}

/* Size of the resized image, before the crop.
 * HF (shortest edge s): short side -> s, long side -> int(s * long / short),
 * computed in double like Python. The legacy recipe keeps its float formula.
 * Throws std::runtime_error when the long side would exceed
 * IMAGE_MAX_RESIZED_SIDE or w / h is not positive. */
inline void image_resize_dims(int w, int h, const image_preprocess_spec& spec,
                              int* out_w, int* out_h) {
    if (w <= 0 || h <= 0) throw std::runtime_error("Invalid image size");
    const int s = spec.resize_size;
    if (spec.resize_mode == IMAGE_RESIZE_EXACT) {
        *out_w = s;
        *out_h = s;
        return;
    }
    if (spec.resample == IMAGE_RESAMPLE_LEGACY_LINEAR) {
        /* float arithmetic kept as before 1.18; only the range is checked */
        if (w < h) { *out_w = s; *out_h = image_checked_side((double)((float)h / w * s)); }
        else { *out_h = s; *out_w = image_checked_side((double)((float)w / h * s)); }
        return;
    }
    if (w <= h) {
        *out_w = s;
        *out_h = image_checked_side((double)s * (double)h / (double)w);
    } else {
        *out_h = s;
        *out_w = image_checked_side((double)s * (double)w / (double)h);
    }
}

/* Top-left corner of the centre crop: top = (h - c) // 2, left = (w - c) // 2.
 * Callers guarantee w >= c and h >= c (resize_size >= crop_size). */
inline void image_crop_origin(int w, int h, int crop, int* x, int* y) {
    *x = (w - crop) / 2;
    *y = (h - crop) / 2;
}

/* Largest resize / crop side a preprocessor_config.json may ask for: one
 * 1024 x 1024 input is 12 MB of floats, and a batch multiplies that. */
static const int IMAGE_MAX_CONFIG_SIDE = 1024;

namespace image_spec_json {

/* A JSON number usable as a pixel count: finite and within [1, 1e6], else 0
 * (invalid). Checked before the cast, which is undefined out of range. */
inline int to_dim(const cJSON* x) {
    if (!cJSON_IsNumber(x)) return 0;
    const double v = x->valuedouble;
    if (!std::isfinite(v) || v < 1.0 || v > 1e6) return 0;
    return (int)v;
}

/* 1 when the key is absent, 0 when present but not three finite numbers,
 * 2 when read into out. */
inline int read_triplet(const cJSON* root, const char* key, float out[3]) {
    const cJSON* a = cJSON_GetObjectItemCaseSensitive(root, key);
    if (!a) return 1;
    if (!cJSON_IsArray(a) || cJSON_GetArraySize(a) != 3) return 0;
    float v[3];
    for (int i = 0; i < 3; i++) {
        const cJSON* x = cJSON_GetArrayItem(a, i);
        if (!cJSON_IsNumber(x) || !std::isfinite(x->valuedouble)) return 0;
        v[i] = (float)x->valuedouble;
        if (!std::isfinite(v[i])) return 0;
    }
    for (int i = 0; i < 3; i++) out[i] = v[i];
    return 2;
}

inline int read_int(const cJSON* obj, const char* key) {
    return to_dim(cJSON_GetObjectItemCaseSensitive(obj, key));
}

/* A size given as a number, or as {height, width} with height == width. */
inline int read_square(const cJSON* x) {
    if (cJSON_IsNumber(x)) return to_dim(x);
    if (!cJSON_IsObject(x)) return 0;
    int hh = read_int(x, "height"), ww = read_int(x, "width");
    return (hh > 0 && hh == ww) ? hh : 0;
}

} /* namespace image_spec_json */

/*
 * Fill *out from a preprocessor_config.json blob. Returns false (and leaves
 * *out untouched) when the blob is not JSON or asks for something this
 * pipeline cannot reproduce or bound: a non-square crop or resize, no centre
 * crop, a crop larger than the resize, a side above IMAGE_MAX_CONFIG_SIDE,
 * do_resize or do_rescale false, a rescale_factor other than 1/255, an
 * unreadable image_mean / image_std, a non-finite mean, a std below 1e-6.
 * Supported fields: image_mean, image_std, do_normalize, size (number,
 * shortest_edge, or square height/width), crop_size, crop_pct (ConvNext,
 * in (0, 1]), resample (2 bilinear, else bicubic).
 */
inline bool parse_preprocessor_config(const std::string& blob, image_preprocess_spec* out) {
    using namespace image_spec_json;
    cJSON* root = cJSON_Parse(blob.c_str());
    if (!root) return false;

    image_preprocess_spec s = legacy_image_spec();
    s.resample = IMAGE_RESAMPLE_BICUBIC; /* CLIP, ConvNext and most ViT configs */
    bool ok = true;

    /* Steps this pipeline always performs: a config that disables them, or
     * rescales by another factor, cannot be honoured. */
    if (cJSON_IsFalse(cJSON_GetObjectItemCaseSensitive(root, "do_resize"))) ok = false;
    if (cJSON_IsFalse(cJSON_GetObjectItemCaseSensitive(root, "do_rescale"))) ok = false;
    const cJSON* rescale = cJSON_GetObjectItemCaseSensitive(root, "rescale_factor");
    if (rescale && (!cJSON_IsNumber(rescale) ||
                    !(std::fabs(rescale->valuedouble - 1.0 / 255.0) <= 1e-9)))
        ok = false;

    if (read_triplet(root, "image_mean", s.mean) == 0) ok = false;
    if (read_triplet(root, "image_std", s.std_dev) == 0) ok = false;
    const cJSON* norm = cJSON_GetObjectItemCaseSensitive(root, "do_normalize");
    if (cJSON_IsFalse(norm)) {
        for (int i = 0; i < 3; i++) { s.mean[i] = 0.0f; s.std_dev[i] = 1.0f; }
    }
    for (int i = 0; i < 3; i++)
        if (!std::isfinite(s.mean[i]) || !(s.std_dev[i] >= 1e-6f) ||
            !std::isfinite(s.std_dev[i]))
            ok = false;

    const cJSON* resample = cJSON_GetObjectItemCaseSensitive(root, "resample");
    if (cJSON_IsNumber(resample) && resample->valuedouble == 2.0)
        s.resample = IMAGE_RESAMPLE_BILINEAR;

    const cJSON* size = cJSON_GetObjectItemCaseSensitive(root, "size");
    if (cJSON_IsNumber(size)) {
        s.resize_mode = IMAGE_RESIZE_SHORTEST_EDGE;
        s.resize_size = to_dim(size);
        if (s.resize_size <= 0) ok = false;
    } else if (cJSON_IsObject(size)) {
        int se = read_int(size, "shortest_edge");
        if (se > 0) {
            s.resize_mode = IMAGE_RESIZE_SHORTEST_EDGE;
            s.resize_size = se;
        } else {
            int sq = read_square(size);
            if (sq > 0) {
                s.resize_mode = IMAGE_RESIZE_EXACT;
                s.resize_size = sq;
            } else {
                ok = false;
            }
        }
    } else if (size) {
        ok = false; /* present but neither a number nor an object */
    }

    const cJSON* crop =cJSON_GetObjectItemCaseSensitive(root, "crop_size");
    if (crop) {
        int c = read_square(crop);
        if (c > 0) s.crop_size = c; else ok = false;
    } else {
        s.crop_size = s.resize_size;
    }

    /* ConvNext: below 384 resize the shortest edge to int(edge / crop_pct)
     * and crop to the edge; from 384 up, warp to a square without crop. */
    const cJSON* crop_pct = cJSON_GetObjectItemCaseSensitive(root, "crop_pct");
    if (crop_pct && s.resize_mode == IMAGE_RESIZE_SHORTEST_EDGE) {
        const double pct = cJSON_IsNumber(crop_pct) ? crop_pct->valuedouble : 0.0;
        const int edge = s.resize_size;
        if (!std::isfinite(pct) || !(pct > 0.0) || pct > 1.0) {
            ok = false;
        } else if (edge < 384) {
            /* edge <= 1e6 and pct in (0, 1]: bounded before the cast */
            const double r = (double)edge / pct;
            if (r > (double)IMAGE_MAX_CONFIG_SIDE) ok = false;
            else s.resize_size = (int)r;
            s.crop_size = edge;
        } else {
            s.resize_mode = IMAGE_RESIZE_EXACT;
            s.crop_size = edge;
        }
    }

    const cJSON* do_crop = cJSON_GetObjectItemCaseSensitive(root, "do_center_crop");
    if (cJSON_IsFalse(do_crop)) {
        if (s.resize_mode == IMAGE_RESIZE_EXACT) s.crop_size = s.resize_size;
        else ok = false; /* variable output size: cannot batch */
    }

    if (s.resize_size <= 0 || s.resize_size > IMAGE_MAX_CONFIG_SIDE ||
        s.crop_size <= 0 || s.crop_size > IMAGE_MAX_CONFIG_SIDE ||
        s.crop_size > s.resize_size)
        ok = false;

    cJSON_Delete(root);
    if (ok) *out = s;
    return ok;
}

}} /* namespace lembed::detail */

#endif /* LIBEMBEDDING_NO_IMAGE */
#endif /* LIBEMBEDDING_DETAIL_IMAGE_PREPROCESS_SPEC_HPP */
