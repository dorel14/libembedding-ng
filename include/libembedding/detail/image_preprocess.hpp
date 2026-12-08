/*
 * libembedding - detail/image_preprocess.hpp
 * Image preprocessing pipeline (decode, RGB, resize, crop, normalize, HWC->CHW)
 *
 * The recipe (normalisation, resize, crop, filter) comes from an
 * image_preprocess_spec (detail/image_preprocess_spec.hpp). For the HF
 * recipes the steps match transformers' image processors: alpha composited
 * on white, PIL-style resize, centre crop, x / 255, (x - mean) / std.
 *
 * The resampler and the alpha compositing follow Pillow's
 * src/libImaging/Resample.c and AlphaComposite.c (MIT-CMU licence,
 * Copyright 1997-2011 Secret Labs AB, 1995-2011 Fredrik Lundh and
 * contributors, 2010 Jeffrey 'Alex' Clark and contributors). The full notice
 * is in python/licenses/Pillow.LICENSE, shipped in every wheel.
 *
 * Auteur: David Orel
 * Version: 2.0.4
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef LIBEMBEDDING_DETAIL_IMAGE_PREPROCESS_HPP
#define LIBEMBEDDING_DETAIL_IMAGE_PREPROCESS_HPP

#ifndef LIBEMBEDDING_NO_IMAGE

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

/* stb_image and stb_image_resize are expected to be available */
#include "stb/stb_image.h"
#include "stb/stb_image_resize2.h"

#include "image_preprocess_spec.hpp"

namespace lembed { namespace detail {

/* Image data in CHW float format */
struct ImageTensor {
    std::vector<float> data; /* CHW layout */
    int channels;
    int height;
    int width;
};

/* Default ImageNet normalization constants */
static const float IMAGE_NET_MEAN[3] = { 0.485f, 0.456f, 0.406f };
static const float IMAGE_NET_STD[3]  = { 0.229f, 0.224f, 0.225f };

/* Convert RGB byte buffer to normalized CHW float format.
 * Output is CHW (planar) which requires stride jumps between channels.
 * This is the standard format expected by most vision models (ONNX).
 * The loop processes one pixel at a time (R,G,B) which is natural for RGB input. */
inline void rgb_to_chw_float(
        const unsigned char* rgb_data,
        int src_w,
        int crop_x, int crop_y,
        int target_size,
        float* out,
        const float mean[3],
        const float std_dev[3])
{
    const int stride = target_size * target_size;
    for (int y = 0; y < target_size; y++) {
        const unsigned char* src_row = rgb_data + ((crop_y + y) * src_w + crop_x) * 3;
        for (int x = 0; x < target_size; x++) {
            const unsigned char* src_px = src_row + x * 3;
            out[0 * stride + y * target_size + x] = ((float)src_px[0] / 255.0f - mean[0]) / std_dev[0];
            out[1 * stride + y * target_size + x] = ((float)src_px[1] / 255.0f - mean[1]) / std_dev[1];
            out[2 * stride + y * target_size + x] = ((float)src_px[2] / 255.0f - mean[2]) / std_dev[2];
        }
    }
}

/* Normalised value of every byte, per channel, with the float32 arithmetic of
 * transformers: x = float32(byte * (1/255 in double)), then (x - mean) / std
 * in float32. An INT8 model with DynamicQuantizeLinear turns a one-ulp input
 * difference into a visible vector change, so this must be bit-exact; the
 * table is computed in double (exact for these float operations, then one
 * rounding to float) under precise floating point, since the Release MSVC
 * build uses /fp:fast (MSVC and clang-cl both honour the pragma).
 * GCC/Clang need no pragma: there is no a*b+c pattern to contract (the casts
 * separate the multiply, subtract and divide), and CMakeLists.txt forbids
 * -ffast-math. */
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#endif
inline void make_norm_lut(const float mean[3], const float std_dev[3], float lut[3][256]) {
    for (int c = 0; c < 3; c++) {
        const double m = (double)mean[c];
        const double s = (double)std_dev[c];
        for (int v = 0; v < 256; v++) {
            const float x = (float)((double)v * (1.0 / 255.0));
            const float d = (float)((double)x - m);
            lut[c][v] = (float)((double)d / s);
        }
    }
}
#if defined(_MSC_VER)
#pragma float_control(pop)
#endif

/* Crop-sized RGB (side x side) -> normalised CHW through the table. */
inline void rgb_to_chw_lut(const unsigned char* rgb, int side, const float lut[3][256],
                           float* out) {
    const size_t stride = (size_t)side * (size_t)side;
    for (size_t i = 0; i < stride; i++) {
        out[i] = lut[0][rgb[i * 3 + 0]];
        out[stride + i] = lut[1][rgb[i * 3 + 1]];
        out[2 * stride + i] = lut[2][rgb[i * 3 + 2]];
    }
}

/* RGBA (stb_image, 4 requested channels) -> RGB.
 * composite = true blends the pixel over opaque white with PIL's
 * Image.alpha_composite integer arithmetic (what transformers' convert_to_rgb
 * does for images with alpha); false drops alpha (the pre-1.18 behaviour). */
inline void rgba_to_rgb(const unsigned char* rgba, size_t n_pixels, bool composite,
                        unsigned char* rgb) {
    for (size_t i = 0; i < n_pixels; i++) {
        const unsigned char* s = rgba + i * 4;
        unsigned char* d = rgb + i * 3;
        const uint32_t a = s[3];
        if (!composite || a == 255) {
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
        } else if (a == 0) {
            d[0] = d[1] = d[2] = 255;
        } else {
            /* PIL AlphaComposite.c, dst = (255,255,255,255), 7 bits of precision:
             * coef1 = a * 128, coef2 = (255 - a) * 128. */
            const uint32_t coef1 = a << 7;
            const uint32_t coef2 = (255u - a) << 7;
            for (int c = 0; c < 3; c++) {
                uint32_t t = (uint32_t)s[c] * coef1 + 255u * coef2 + (0x80u << 7);
                d[c] = (unsigned char)(((((t >> 8) + t) >> 8)) >> 7);
            }
        }
    }
}

/*
 * Separable resampler following Pillow's Image.resize (src/libImaging/
 * Resample.c, 8 bits per channel), so that the HF recipes are reproduced to
 * the pixel. stb_image_resize2's Catmull-Rom was measured first: same filter,
 * but float intermediates and edge clamping instead of Pillow's truncated,
 * renormalised window, which left the INT8 CLIP model at a 0.98 cosine.
 *
 * Pillow's algorithm: per output index, a window of source pixels centred on
 * (x + 0.5) * scale, the filter stretched by the scale when downsampling
 * (antialias), weights normalised over the in-image part of the window, then
 * rounded to 22-bit fixed point. Horizontal pass first, uint8 intermediate,
 * then vertical pass. Only the output pixels inside the centre crop are
 * computed: each output pixel depends on its own window only, so the result
 * is identical to resizing the whole image and cropping it.
 */
static const int PIL_PRECISION_BITS = 32 - 8 - 2;

inline double pil_bicubic_filter(double x) {
    const double a = -0.5; /* Pillow's bicubic: Keys cubic, a = -0.5 */
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

inline double pil_bilinear_filter(double x) {
    if (x < 0.0) x = -x;
    return x < 1.0 ? 1.0 - x : 0.0;
}

/* Fixed-point weights of output indices [first, first + count) of a resize
 * from in_size to out_size: bounds[2i] = first source index, bounds[2i+1] =
 * number of taps, kk[i * ksize + t] = weight of tap t. */
struct pil_coeffs {
    int ksize = 0;
    std::vector<int> bounds;
    std::vector<int32_t> kk;
};

inline pil_coeffs pil_precompute_coeffs(int in_size, int out_size, int first, int count,
                                        int resample) {
    const bool bicubic = resample != IMAGE_RESAMPLE_BILINEAR;
    const double scale = (double)in_size / (double)out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = (bicubic ? 2.0 : 1.0) * filterscale;
    pil_coeffs c;
    c.ksize = (int)std::ceil(support) * 2 + 1;
    c.bounds.assign((size_t)count * 2, 0);
    c.kk.assign((size_t)count * (size_t)c.ksize, 0);
    std::vector<double> w((size_t)c.ksize);
    const double ss = 1.0 / filterscale;
    for (int i = 0; i < count; i++) {
        const double center = ((double)(first + i) + 0.5) * scale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; x++) {
            const double t = ((double)(x + xmin) - center + 0.5) * ss;
            w[(size_t)x] = bicubic ? pil_bicubic_filter(t) : pil_bilinear_filter(t);
            ww += w[(size_t)x];
        }
        int32_t* k = &c.kk[(size_t)i * (size_t)c.ksize];
        for (int x = 0; x < xmax; x++) {
            const double v = (ww != 0.0 ? w[(size_t)x] / ww : w[(size_t)x]) *
                             (double)(1 << PIL_PRECISION_BITS);
            k[x] = (int32_t)(v < 0.0 ? v - 0.5 : v + 0.5);
        }
        c.bounds[(size_t)i * 2] = xmin;
        c.bounds[(size_t)i * 2 + 1] = xmax;
    }
    return c;
}

inline unsigned char pil_clip8(int32_t v) {
    if (v < 0) return 0;
    v >>= PIL_PRECISION_BITS;
    return (unsigned char)(v > 255 ? 255 : v);
}

/* Resize RGB (w x h) to (new_w x new_h) and keep only the crop x crop square
 * at (crop_x, crop_y) of the result, written to out (crop * crop * 3). */
inline void pil_resize_crop_rgb(const unsigned char* rgb, int w, int h, int new_w, int new_h,
                                int crop_x, int crop_y, int crop, int resample,
                                unsigned char* out) {
    const pil_coeffs ch = pil_precompute_coeffs(w, new_w, crop_x, crop, resample);
    const pil_coeffs cv = pil_precompute_coeffs(h, new_h, crop_y, crop, resample);
    const bool need_h = new_w != w;
    const bool need_v = new_h != h;

    /* Source rows the vertical pass reads. */
    const int row0 = need_v ? cv.bounds[0] : crop_y;
    const int row1 = need_v ? cv.bounds[(size_t)(crop - 1) * 2] +
                                  cv.bounds[(size_t)(crop - 1) * 2 + 1]
                            : crop_y + crop;
    const int rows = row1 - row0;
    const size_t row_bytes = (size_t)crop * 3;

    /* Horizontal pass: rows [row0, row1), output columns of the crop. */
    std::vector<unsigned char> tmp((size_t)rows * row_bytes);
    for (int r = 0; r < rows; r++) {
        const unsigned char* src = rgb + (size_t)(row0 + r) * (size_t)w * 3;
        unsigned char* dst = tmp.data() + (size_t)r * row_bytes;
        if (!need_h) {
            std::memcpy(dst, src + (size_t)crop_x * 3, row_bytes);
            continue;
        }
        for (int j = 0; j < crop; j++) {
            const int xmin = ch.bounds[(size_t)j * 2];
            const int xn = ch.bounds[(size_t)j * 2 + 1];
            const int32_t* k = &ch.kk[(size_t)j * (size_t)ch.ksize];
            const unsigned char* p = src + (size_t)xmin * 3;
            int32_t s0 = 1 << (PIL_PRECISION_BITS - 1), s1 = s0, s2 = s0;
            for (int x = 0; x < xn; x++) {
                s0 += (int32_t)p[x * 3 + 0] * k[x];
                s1 += (int32_t)p[x * 3 + 1] * k[x];
                s2 += (int32_t)p[x * 3 + 2] * k[x];
            }
            dst[j * 3 + 0] = pil_clip8(s0);
            dst[j * 3 + 1] = pil_clip8(s1);
            dst[j * 3 + 2] = pil_clip8(s2);
        }
    }

    /* Vertical pass. */
    if (!need_v) {
        std::memcpy(out, tmp.data(), (size_t)crop * row_bytes);
        return;
    }
    for (int i = 0; i < crop; i++) {
        unsigned char* dst = out + (size_t)i * row_bytes;
        const int ymin = cv.bounds[(size_t)i * 2] - row0;
        const int yn = cv.bounds[(size_t)i * 2 + 1];
        const int32_t* k = &cv.kk[(size_t)i * (size_t)cv.ksize];
        for (size_t b = 0; b < row_bytes; b++) {
            int32_t s = 1 << (PIL_PRECISION_BITS - 1);
            const unsigned char* p = tmp.data() + (size_t)ymin * row_bytes + b;
            for (int y = 0; y < yn; y++) s += (int32_t)p[(size_t)y * row_bytes] * k[y];
            dst[b] = pil_clip8(s);
        }
    }
}

/* Resize, crop and normalise one decoded RGBA image into out (3 x crop x crop).
 * channels_in_file is stb_image's channel count of the source (2 and 4 have
 * alpha). */
inline void preprocess_rgba_to_buffer(const unsigned char* rgba, int w, int h,
                                      int channels_in_file,
                                      const image_preprocess_spec& spec, float* out) {
    if (w <= 0 || h <= 0) throw std::runtime_error("Invalid image size");
    const bool legacy = spec.resample == IMAGE_RESAMPLE_LEGACY_LINEAR;
    const bool has_alpha = channels_in_file == 2 || channels_in_file == 4;

    std::vector<unsigned char> rgb((size_t)w * (size_t)h * 3);
    rgba_to_rgb(rgba, (size_t)w * (size_t)h, has_alpha && !legacy, rgb.data());

    int new_w = 0, new_h = 0;
    image_resize_dims(w, h, spec, &new_w, &new_h);
    if (new_w < spec.crop_size || new_h < spec.crop_size)
        throw std::runtime_error("Image too small for the model input after resize");

    int crop_x = 0, crop_y = 0;
    image_crop_origin(new_w, new_h, spec.crop_size, &crop_x, &crop_y);

    if (legacy) {
        std::vector<unsigned char> resized((size_t)new_w * (size_t)new_h * 3);
        if (!stbir_resize_uint8_linear(rgb.data(), w, h, 0, resized.data(), new_w, new_h, 0,
                                       STBIR_RGB))
            throw std::runtime_error("Image resize failed");
        rgb_to_chw_float(resized.data(), new_w, crop_x, crop_y, spec.crop_size,
                         out, spec.mean, spec.std_dev);
        return;
    }

    const int c = spec.crop_size;
    std::vector<unsigned char> cropped((size_t)c * (size_t)c * 3);
    pil_resize_crop_rgb(rgb.data(), w, h, new_w, new_h, crop_x, crop_y, c, spec.resample,
                        cropped.data());
    float lut[3][256];
    make_norm_lut(spec.mean, spec.std_dev, lut);
    rgb_to_chw_lut(cropped.data(), c, lut, out);
}

/* Write preprocessed image from file directly into output buffer (zero-copy) */
inline void preprocess_image_to_buffer(const std::string& path, float* out,
                                       const image_preprocess_spec& spec) {
    int w, h, c;
    unsigned char* img = stbi_load(path.c_str(), &w, &h, &c, 4);
    if (!img) throw std::runtime_error("Failed to load image: " + path);
    try {
        preprocess_rgba_to_buffer(img, w, h, c, spec, out);
    } catch (...) {
        stbi_image_free(img);
        throw;
    }
    stbi_image_free(img);
}

/* Write preprocessed image from memory directly into output buffer (zero-copy) */
inline void preprocess_image_bytes_to_buffer(const unsigned char* data, int data_size,
                                             float* out, const image_preprocess_spec& spec) {
    int w, h, c;
    unsigned char* img = stbi_load_from_memory(data, data_size, &w, &h, &c, 4);
    if (!img) throw std::runtime_error("Failed to decode image from memory");
    try {
        preprocess_rgba_to_buffer(img, w, h, c, spec, out);
    } catch (...) {
        stbi_image_free(img);
        throw;
    }
    stbi_image_free(img);
}

/* Historical recipe with an explicit size and optional mean/std. */
inline image_preprocess_spec legacy_spec_with(int target_size, const float mean[3],
                                              const float std_dev[3]) {
    image_preprocess_spec s = legacy_image_spec(target_size);
    if (mean) std::memcpy(s.mean, mean, sizeof(s.mean));
    if (std_dev) std::memcpy(s.std_dev, std_dev, sizeof(s.std_dev));
    return s;
}

/* Load image from file, resize to target_size, center crop, normalize, convert to CHW */
inline ImageTensor load_and_preprocess_image(
        const std::string& path,
        int target_size = 224,
        const float mean[3] = nullptr,
        const float std_dev[3] = nullptr) {
    ImageTensor result;
    result.channels = 3;
    result.height = target_size;
    result.width = target_size;
    result.data.resize((size_t)3 * target_size * target_size);
    preprocess_image_to_buffer(path, result.data.data(),
                               legacy_spec_with(target_size, mean, std_dev));
    return result;
}

/* Load image from memory buffer */
inline ImageTensor load_and_preprocess_image_bytes(
        const unsigned char* data, int data_size,
        int target_size = 224,
        const float mean[3] = nullptr,
        const float std_dev[3] = nullptr) {
    ImageTensor result;
    result.channels = 3;
    result.height = target_size;
    result.width = target_size;
    result.data.resize((size_t)3 * target_size * target_size);
    preprocess_image_bytes_to_buffer(data, data_size, result.data.data(),
                                     legacy_spec_with(target_size, mean, std_dev));
    return result;
}

}} /* namespace lembed::detail */

#endif /* LIBEMBEDDING_NO_IMAGE */
#endif /* LIBEMBEDDING_DETAIL_IMAGE_PREPROCESS_HPP */
