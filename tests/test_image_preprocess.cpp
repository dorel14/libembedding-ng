/*
 * libembedding - tests/test_image_preprocess.cpp
 * Image preprocessing recipes: spec table, HF resize/crop arithmetic,
 * preprocessor_config.json parsing, Pillow-exact resampling and alpha
 * compositing. No model, no network.
 *
 * The expected pixels were produced by Pillow 13 (Image.resize with BICUBIC /
 * BILINEAR, Image.alpha_composite on white) on the same synthetic inputs.
 *
 * Auteur: David Orel
 * Version: 1.18.0
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef _WIN32
#define LIBEMBEDDING_IMPLEMENTATION
#endif
#include <libembedding/libembedding.h>
#include <libembedding/detail/image_preprocess.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lembed::detail;

static int passes = 0, failures = 0;

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        failures++; \
    } else { \
        passes++; \
    } \
} while (0)

static bool same3(const float a[3], float x, float y, float z) {
    return a[0] == x && a[1] == y && a[2] == z;
}

static void test_spec_table() {
    const float clip_mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
    const float clip_std[3] = { 0.26862954f, 0.26130258f, 0.27577711f };
    struct expect { const char* repo; bool clip; int mode; int resize; int crop; };
    /* Values of each repository's preprocessor_config.json (2026-12-02). */
    const expect want[] = {
        { "Qdrant/clip-ViT-B-32-vision", true, IMAGE_RESIZE_SHORTEST_EDGE, 224, 224 },
        { "Qdrant/resnet50-onnx", false, IMAGE_RESIZE_SHORTEST_EDGE, 256, 224 },
        { "Qdrant/Unicom-ViT-B-16", true, IMAGE_RESIZE_SHORTEST_EDGE, 224, 224 },
        { "Qdrant/Unicom-ViT-B-32", true, IMAGE_RESIZE_SHORTEST_EDGE, 224, 224 },
        { "nomic-ai/nomic-embed-vision-v1.5", true, IMAGE_RESIZE_EXACT, 224, 224 },
        { "Xenova/clip-vit-base-patch32", true, IMAGE_RESIZE_SHORTEST_EDGE, 224, 224 },
    };
    static_assert(sizeof(want) / sizeof(want[0]) == LEMBED_IMAGE_MODEL_COUNT,
                  "one expectation per image model");

    const lembed_model_info_t* models = nullptr;
    int count = 0;
    ASSERT(lembed_list_image_models(&models, &count) == LEMBED_OK, "list image models");
    ASSERT(count == LEMBED_IMAGE_MODEL_COUNT, "image model count");
    for (int i = 0; i < count && i < LEMBED_IMAGE_MODEL_COUNT; i++) {
        const image_preprocess_spec& s = registry_image_spec((lembed_image_model_t)i);
        ASSERT(std::strcmp(s.repo, models[i].model_code) == 0, "spec follows registry order");
        ASSERT(std::strcmp(s.repo, want[i].repo) == 0, "spec repo");
        if (want[i].clip) {
            ASSERT(same3(s.mean, clip_mean[0], clip_mean[1], clip_mean[2]), "CLIP mean");
            ASSERT(same3(s.std_dev, clip_std[0], clip_std[1], clip_std[2]), "CLIP std");
        } else {
            ASSERT(same3(s.mean, 0.485f, 0.456f, 0.406f), "ImageNet mean");
            ASSERT(same3(s.std_dev, 0.229f, 0.224f, 0.225f), "ImageNet std");
        }
        ASSERT(s.resize_mode == want[i].mode, "resize mode");
        ASSERT(s.resize_size == want[i].resize, "resize size");
        ASSERT(s.crop_size == want[i].crop, "crop size");
        ASSERT(s.resample == IMAGE_RESAMPLE_BICUBIC, "bicubic");
    }

    const image_preprocess_spec legacy = legacy_image_spec();
    ASSERT(legacy.resample == IMAGE_RESAMPLE_LEGACY_LINEAR, "legacy filter");
    ASSERT(legacy.resize_size == 224 && legacy.crop_size == 224, "legacy size");
    ASSERT(same3(legacy.mean, 0.485f, 0.456f, 0.406f), "legacy ImageNet mean");
}

static void test_resize_arithmetic() {
    const image_preprocess_spec& clip = registry_image_spec(LEMBED_IMAGE_CLIP_VIT_B32);
    const image_preprocess_spec& resnet = registry_image_spec(LEMBED_IMAGE_RESNET50);
    const image_preprocess_spec& nomic = registry_image_spec(LEMBED_IMAGE_NOMIC_EMBED_VISION_V15);
    int w = 0, h = 0, x = 0, y = 0;

    image_resize_dims(640, 480, clip, &w, &h);          /* int(224 * 640 / 480) = 298 */
    ASSERT(w == 298 && h == 224, "clip landscape size");
    image_crop_origin(w, h, clip.crop_size, &x, &y);
    ASSERT(x == 37 && y == 0, "clip landscape crop");   /* (298 - 224) // 2 */

    image_resize_dims(480, 640, resnet, &w, &h);        /* int(256 * 640 / 480) = 341 */
    ASSERT(w == 256 && h == 341, "resnet portrait size");
    image_crop_origin(w, h, resnet.crop_size, &x, &y);
    ASSERT(x == 16 && y == 58, "resnet portrait crop"); /* 32 // 2, 117 // 2 */

    image_resize_dims(1000, 333, clip, &w, &h);         /* int(224 * 1000 / 333) = 672 */
    ASSERT(w == 672 && h == 224, "clip wide size");

    image_resize_dims(640, 480, nomic, &w, &h);
    ASSERT(w == 224 && h == 224, "nomic exact size");

    image_resize_dims(100, 100, clip, &w, &h);
    ASSERT(w == 224 && h == 224, "square upsample size");

    image_resize_dims(640, 480, legacy_image_spec(), &w, &h);
    ASSERT(w == 298 && h == 224, "legacy size");

    /* Extreme aspect ratios: the long side (224 * 16777216) is outside int
     * range; the size computation must throw, not convert out of range. */
    auto throws = [](int iw, int ih, const image_preprocess_spec& sp) {
        int ow = 0, oh = 0;
        try {
            image_resize_dims(iw, ih, sp, &ow, &oh);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    ASSERT(throws(16777216, 1, clip), "16777216x1 rejected (HF)");
    ASSERT(throws(1, 16777216, clip), "1x16777216 rejected (HF)");
    ASSERT(throws(16777216, 1, legacy_image_spec()), "16777216x1 rejected (legacy)");
    ASSERT(throws(1, 16777216, legacy_image_spec()), "1x16777216 rejected (legacy)");
    ASSERT(throws(0, 10, clip), "zero width rejected");
    ASSERT(!throws(16777216, 1, nomic), "exact resize has no long side to bound");
    ASSERT(!throws(4096, 1, clip), "4096x1 still accepted (917504 <= 1 << 20)");
}

static void test_parse_config() {
    image_preprocess_spec s = legacy_image_spec();
    const char* clip_json =
        "{\"crop_size\": {\"height\": 224, \"width\": 224}, \"do_center_crop\": true,"
        " \"image_mean\": [0.48145466, 0.4578275, 0.40821073],"
        " \"image_std\": [0.26862954, 0.26130258, 0.27577711],"
        " \"resample\": 3, \"size\": {\"shortest_edge\": 224}}";
    ASSERT(parse_preprocessor_config(clip_json, &s), "parse CLIP config");
    const image_preprocess_spec& clip = registry_image_spec(LEMBED_IMAGE_CLIP_VIT_B32);
    ASSERT(std::memcmp(s.mean, clip.mean, sizeof(s.mean)) == 0, "CLIP mean parsed");
    ASSERT(std::memcmp(s.std_dev, clip.std_dev, sizeof(s.std_dev)) == 0, "CLIP std parsed");
    ASSERT(s.resize_mode == IMAGE_RESIZE_SHORTEST_EDGE && s.resize_size == 224 &&
           s.crop_size == 224 && s.resample == IMAGE_RESAMPLE_BICUBIC, "CLIP geometry");

    const char* convnext_json =
        "{\"size\": {\"shortest_edge\": 224}, \"crop_pct\": 0.875, \"resample\": 3,"
        " \"image_mean\": [0.485, 0.456, 0.406], \"image_std\": [0.229, 0.224, 0.225],"
        " \"crop_size\": {\"height\": 224, \"width\": 224}}";
    ASSERT(parse_preprocessor_config(convnext_json, &s), "parse ConvNext config");
    ASSERT(s.resize_size == 256 && s.crop_size == 224, "ConvNext crop_pct");

    const char* exact_json =
        "{\"size\": {\"height\": 224, \"width\": 224}, \"crop_size\": 224, \"resample\": 2}";
    ASSERT(parse_preprocessor_config(exact_json, &s), "parse exact config");
    ASSERT(s.resize_mode == IMAGE_RESIZE_EXACT && s.resample == IMAGE_RESAMPLE_BILINEAR,
           "exact + bilinear");
    ASSERT(same3(s.mean, 0.485f, 0.456f, 0.406f), "missing mean keeps ImageNet");

    image_preprocess_spec before = s;
    ASSERT(!parse_preprocessor_config("{\"size\": {\"height\": 224, \"width\": 160}}", &s),
           "non-square resize rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": 224, \"crop_size\": 256}", &s),
           "crop larger than resize rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": 224, \"do_center_crop\": false}", &s),
           "no crop rejected");
    ASSERT(!parse_preprocessor_config("not json", &s), "garbage rejected");

    /* Bounds: sides above 1024, out-of-range numbers, bad crop_pct. */
    ASSERT(!parse_preprocessor_config("{\"size\": 4096, \"crop_size\": 4096}", &s),
           "4096 crop rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": 2048, \"crop_size\": 224}", &s),
           "2048 resize rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": 1e300, \"crop_size\": 224}", &s),
           "huge size rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": -224}", &s), "negative size rejected");
    ASSERT(!parse_preprocessor_config(
               "{\"size\": {\"shortest_edge\": 224}, \"crop_pct\": 1e-12}", &s),
           "tiny crop_pct rejected");
    ASSERT(!parse_preprocessor_config(
               "{\"size\": {\"shortest_edge\": 224}, \"crop_pct\": 1.5}", &s),
           "crop_pct above 1 rejected");

    /* Present but unusable normalisation. */
    ASSERT(!parse_preprocessor_config("{\"size\": 224, \"image_mean\": [0.5, 0.5]}", &s),
           "two-value mean rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": 224, \"image_std\": \"0.5\"}", &s),
           "string std rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": 224, \"image_std\": [0.5, 0, 0.5]}", &s),
           "zero std rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": 224, \"image_std\": [0.5, 1e-9, 0.5]}", &s),
           "std below 1e-6 rejected");

    /* Steps the pipeline always performs. */
    ASSERT(!parse_preprocessor_config("{\"size\": 224, \"do_rescale\": false}", &s),
           "do_rescale false rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": 224, \"rescale_factor\": 1.0}", &s),
           "rescale_factor 1 rejected");
    ASSERT(!parse_preprocessor_config("{\"size\": 224, \"do_resize\": false}", &s),
           "do_resize false rejected");
    ASSERT(std::memcmp(&before, &s, sizeof(s)) == 0, "rejected config leaves spec untouched");

    ASSERT(parse_preprocessor_config(
               "{\"size\": 224, \"rescale_factor\": 0.00392156862745098,"
               " \"do_rescale\": true, \"do_resize\": true}", &s),
           "explicit 1/255 rescale accepted");
    ASSERT(parse_preprocessor_config("{\"size\": 1024, \"crop_size\": 1024}", &s),
           "1024 accepted");
}

static std::vector<unsigned char> pattern(int w, int h) {
    std::vector<unsigned char> a((size_t)w * h * 3);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int c = 0; c < 3; c++)
                a[((size_t)y * w + x) * 3 + c] =
                    (unsigned char)((x * 37 + y * 91 + c * 53 + (x * y) % 7 * 29) % 256);
    return a;
}

static void check_resize(int w, int h, int nw, int nh, int crop, int resample,
                         const std::vector<unsigned char>& want, const char* what) {
    std::vector<unsigned char> src = pattern(w, h);
    std::vector<unsigned char> out((size_t)crop * crop * 3, 0);
    int x = 0, y = 0;
    image_crop_origin(nw, nh, crop, &x, &y);
    pil_resize_crop_rgb(src.data(), w, h, nw, nh, x, y, crop, resample, out.data());
    ASSERT(out == want, what);
}

static void test_pillow_resize() {
    check_resize(9, 7, 5, 4, 4, IMAGE_RESAMPLE_BICUBIC, {
        69, 117, 111, 114, 101, 144, 126, 188, 176, 185, 103, 67, 100, 156, 116, 122,
        101, 127, 141, 139, 124, 129, 141, 111, 81, 132, 166, 113, 110, 137, 113, 97,
        136, 179, 110, 84, 154, 135, 125, 142, 93, 154, 35, 66, 124, 119, 74, 102 },
        "bicubic downsample = Pillow");
    check_resize(4, 3, 8, 6, 6, IMAGE_RESAMPLE_BICUBIC, {
        0, 50, 108, 16, 68, 140, 34, 92, 165, 51, 123, 182, 76, 148, 200, 108, 166, 218,
        23, 77, 123, 49, 106, 114, 75, 115, 121, 98, 104, 145, 105, 113, 170, 96, 142, 196,
        78, 136, 156, 119, 187, 61, 161, 164, 28, 199, 63, 66, 166, 40, 107, 70, 91, 149,
        119, 177, 138, 126, 194, 51, 155, 161, 29, 205, 74, 79, 183, 40, 108, 96, 57, 115,
        142, 196, 70, 69, 126, 87, 59, 105, 125, 116, 136, 182, 154, 115, 172, 171, 44, 99,
        153, 206, 38, 42, 94, 104, 13, 78, 170, 74, 166, 231, 140, 150, 202, 206, 39, 91 },
        "bicubic upsample = Pillow");
    check_resize(9, 7, 6, 5, 5, IMAGE_RESAMPLE_BILINEAR, {
        48, 101, 122, 104, 110, 134, 105, 148, 201, 168, 192, 103, 156, 67, 91, 119, 172,
        94, 133, 107, 121, 125, 87, 140, 149, 189, 100, 137, 127, 104, 75, 128, 152, 88,
        109, 144, 126, 148, 111, 155, 92, 114, 102, 131, 138, 114, 167, 149, 121, 95, 148,
        84, 121, 174, 158, 57, 94, 180, 142, 77, 132, 121, 121, 185, 86, 139, 44, 78, 131,
        67, 63, 116, 93, 90, 114 },
        "bilinear downsample = Pillow");
    check_resize(23, 5, 11, 5, 5, IMAGE_RESAMPLE_BICUBIC, {
        84, 51, 92, 64, 126, 188, 160, 210, 68, 151, 82, 70, 40, 95, 166, 159, 128, 111,
        155, 95, 78, 103, 150, 139, 180, 120, 100, 166, 135, 76, 102, 164, 85, 115, 103,
        158, 163, 143, 133, 118, 180, 88, 95, 138, 140, 77, 119, 181, 88, 150, 137, 143,
        123, 104, 112, 100, 162, 77, 139, 180, 110, 154, 120, 123, 63, 125, 122, 99, 149,
        157, 154, 85, 98, 74, 129 },
        "horizontal-only resize = Pillow");
}

static void test_alpha_composite() {
    /* (r, g, b, a) over opaque white -> Pillow's result */
    const unsigned char rgba[] = {
        0, 255, 0, 0,      200, 55, 100, 1,   13, 242, 6, 77,    250, 5, 125, 128,
        99, 156, 49, 254,  255, 0, 127, 255,  0, 255, 0, 128,    128, 127, 64, 200 };
    const unsigned char want[] = {
        255, 255, 255,  255, 254, 254,  182, 251, 180,  252, 130, 190,
        100, 156, 50,   255, 0, 127,    127, 255, 127,  155, 155, 105 };
    unsigned char got[sizeof(want)];
    rgba_to_rgb(rgba, 8, true, got);
    ASSERT(std::memcmp(got, want, sizeof(want)) == 0, "alpha composite = Pillow");
    rgba_to_rgb(rgba, 8, false, got);
    ASSERT(got[0] == 0 && got[1] == 255 && got[2] == 0, "legacy drops alpha");
}

static void test_norm_lut() {
    float lut[3][256];
    const image_preprocess_spec& clip = registry_image_spec(LEMBED_IMAGE_CLIP_VIT_B32);
    make_norm_lut(clip.mean, clip.std_dev, lut);
    /* float32 transformers arithmetic, checked against numpy for these bytes */
    for (int v : { 0, 1, 77, 128, 254, 255 }) {
        const float x = (float)((double)v * (1.0 / 255.0));
        volatile float d = x - clip.mean[0];
        volatile float r = d / clip.std_dev[0];
        ASSERT(lut[0][v] == r, "LUT = float32 (x - mean) / std");
    }
    /* Hard-coded values computed the transformers way with numpy:
     * ((byte * (1/255)).astype(float32) - mean_f32) / std_f32, printed with 9
     * significant digits (exact round trip for float32). */
    const int bytes[3] = { 0, 128, 255 };
    const float want[3][3] = {
        { -1.79226255f, -1.75209713f, -1.48021984f },
        { 0.0763361454f, 0.168897316f, 0.339948773f },
        { 1.93033612f, 2.0748837f, 2.14589691f },
    };
    for (int i = 0; i < 3; i++)
        for (int c = 0; c < 3; c++)
            ASSERT(lut[c][bytes[i]] == want[i][c], "LUT = numpy float32 reference");
}

int main() {
    test_spec_table();
    test_resize_arithmetic();
    test_parse_config();
    test_pillow_resize();
    test_alpha_composite();
    test_norm_lut();
    std::printf("test_image_preprocess: %d passed, %d failed\n", passes, failures);
    return failures == 0 ? 0 : 1;
}
