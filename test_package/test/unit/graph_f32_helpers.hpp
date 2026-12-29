// Shared tensor and NHWC fixture helpers for the f32 graph operator tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

inline infr_tensor make_tensor(float* data, uint32_t rank, const uint32_t* dims) {
    infr_tensor t{};
    t.data = data;
    t.dtype = INFR_DTYPE_F32;
    t.quant.kind = INFR_QUANT_NONE;
    t.shape.rank = static_cast<uint8_t>(rank);
    t.shape.elem_count = 1U;
    for (uint32_t a = 0U; a < rank; ++a) {
        t.shape.dims[a] = dims[a];
        t.shape.elem_count *= dims[a];
    }
    return t;
}

inline float nhwc_value(uint32_t h, uint32_t w, uint32_t c) {
    return 100.0F * static_cast<float>(h) + 10.0F * static_cast<float>(w) + static_cast<float>(c);
}

inline std::vector<float> make_nhwc(uint32_t h, uint32_t w, uint32_t c) {
    std::vector<float> v(static_cast<size_t>(h) * w * c);
    size_t p = 0U;
    for (uint32_t y = 0U; y < h; ++y) {
        for (uint32_t x = 0U; x < w; ++x) {
            for (uint32_t ch = 0U; ch < c; ++ch) {
                v[p++] = nhwc_value(y, x, ch);
            }
        }
    }
    return v;
}

inline std::vector<float> make_nhwc(uint32_t n, uint32_t h, uint32_t w, uint32_t c) {
    std::vector<float> v(static_cast<size_t>(n) * h * w * c);
    size_t p = 0U;
    for (uint32_t i = 0; i < n; ++i) {
        (void)i;
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                for (uint32_t ch = 0; ch < c; ++ch) {
                    v[p++] = nhwc_value(y, x, ch);
                }
            }
        }
    }
    return v;
}
