// Shared parity cases for the vector tiers (x86 SSE2 and RISC-V RVV).
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <infinfer/infinfer.h>

#include "parity_harness.hpp"

namespace infr_parity {

constexpr std::uint32_t kMaxLength = 257U;

inline void fill_corpus(std::vector<float>& a, std::vector<float>& b) {
    a.resize(kMaxLength);
    b.resize(kMaxLength);
    for (std::size_t i = 0; i < a.size(); ++i) {
        const std::uint32_t state = (static_cast<std::uint32_t>(i) * 1664525U) + 1013904223U;
        a[i] = static_cast<float>(static_cast<std::int32_t>((state >> 8) % 20001U) - 10000) / 100.0F;
        b[i] = -a[i] / 3.0F;
    }
}

inline const infr_kernel_desc* tier_row(const char* name, infr_tier tier) {
    return infr_kernel_find(name, INFR_DTYPE_F32, INFR_QUANT_NONE, tier);
}

struct Pair {
    const infr_kernel_desc* scalar;
    const infr_kernel_desc* vector;
    const infr_kernel_desc* rvv;
};

struct TierOps {
    infr_status (*register_vector)();
    infr_tier tier;
    const char* no_vector;
};

inline const std::uint32_t kLengths[] = {0U, 1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U, 257U};

inline bool resolve_pair(const char* name, const TierOps& ops, Pair* out) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, ops.register_vector());
    out->scalar = tier_row(name, INFR_TIER_SCALAR);
    out->vector = tier_row(name, ops.tier);
    out->rvv = out->vector;
    EXPECT_NE(nullptr, out->scalar) << name << "/fp32/none/scalar is not registered";
    return out->vector != nullptr;
}

inline void add_fp32(const TierOps& ops) {
    Pair pair = {};
    if (!resolve_pair("add", ops, &pair)) {
        GTEST_SKIP() << ops.no_vector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::infinity();
    b[0] = -1.0F;
    a[1] = -0.0F;
    b[1] = 0.0F;

    for (std::uint32_t n : kLengths) {
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.vector->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

inline void mul_fp32(const TierOps& ops) {
    Pair pair = {};
    if (!resolve_pair("mul", ops, &pair)) {
        GTEST_SKIP() << ops.no_vector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::infinity();
    b[0] = 2.0F;
    a[1] = -0.0F;
    b[1] = 3.0F;

    for (std::uint32_t n : kLengths) {
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.vector->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

inline void scale_fp32(const TierOps& ops) {
    Pair pair = {};
    if (!resolve_pair("scale", ops, &pair)) {
        GTEST_SKIP() << ops.no_vector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::infinity();
    a[1] = -0.0F;

    const float factors[] = {2.5F, 0.0F, -1.0F};
    for (float factor : factors) {
        for (std::uint32_t n : kLengths) {
            std::vector<float> want(n == 0U ? 1U : n, 0.0F);
            std::vector<float> got(n == 0U ? 1U : n, 0.0F);
            const void* inputs[2] = {a.data(), &factor};
            void* want_out[1] = {want.data()};
            void* got_out[1] = {got.data()};
            ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
            ASSERT_EQ(INFR_OK, pair.vector->fn(inputs, got_out, n, nullptr));
            for (std::uint32_t i = 0; i < n; ++i) {
                EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i]))
                    << "element " << i << " of " << n << " with factor " << factor;
            }
        }
    }

    std::vector<float> out(4, 0.0F);
    const void* no_factor[2] = {a.data(), nullptr};
    void* out_ptr[1] = {out.data()};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, pair.vector->fn(no_factor, out_ptr, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, pair.scalar->fn(no_factor, out_ptr, 4U, nullptr));
}

inline void relu_fp32(const TierOps& ops) {
    Pair pair = {};
    if (!resolve_pair("relu", ops, &pair)) {
        GTEST_SKIP() << ops.no_vector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::quiet_NaN();
    a[1] = -0.0F;
    a[2] = std::numeric_limits<float>::infinity();

    for (std::uint32_t n : kLengths) {
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[1] = {a.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.vector->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

inline void max_fp32(const TierOps& ops) {
    Pair pair = {};
    if (!resolve_pair("max", ops, &pair)) {
        GTEST_SKIP() << ops.no_vector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::quiet_NaN();

    for (std::uint32_t n : kLengths) {
        if (n == 0U) {
            continue;
        }
        float want = 0.0F;
        float got = 0.0F;
        const void* inputs[1] = {a.data()};
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.vector->fn(inputs, got_out, n, nullptr));
        EXPECT_EQ(infr_test::float_bits(want), infr_test::float_bits(got)) << "length " << n;
    }

    float out = 0.0F;
    const void* inputs[1] = {a.data()};
    void* out_ptr[1] = {&out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, pair.vector->fn(inputs, out_ptr, 0U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, pair.scalar->fn(inputs, out_ptr, 0U, nullptr));
}

inline void fc_fp32(const TierOps& ops) {
    Pair pair = {};
    if (!resolve_pair("fc", ops, &pair)) {
        GTEST_SKIP() << ops.no_vector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);

    for (std::uint32_t n : kLengths) {
        float want = 1234.0F;
        float got = 1234.0F;
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.vector->fn(inputs, got_out, n, nullptr));
        if (n == 0U) {
            EXPECT_EQ(infr_test::float_bits(0.0F), infr_test::float_bits(got));
        }
        infr_test::expect_float_buffers_near(&want, &got, 1U, "fc");
    }
}

inline void sum_fp32(const TierOps& ops) {
    Pair pair = {};
    if (!resolve_pair("sum", ops, &pair)) {
        GTEST_SKIP() << ops.no_vector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);

    for (std::uint32_t n : kLengths) {
        float want = 1234.0F;
        float got = 1234.0F;
        const void* inputs[1] = {a.data()};
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.vector->fn(inputs, got_out, n, nullptr));
        if (n == 0U) {
            EXPECT_EQ(infr_test::float_bits(0.0F), infr_test::float_bits(got));
        }
        infr_test::expect_float_buffers_near(&want, &got, 1U, "sum");
    }
}

inline void relu_int8(const TierOps& ops) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, ops.register_vector());
    const infr_kernel_desc* scalar = infr_kernel_find("relu", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    const infr_kernel_desc* row = infr_kernel_find("relu", INFR_DTYPE_I8, INFR_QUANT_NONE, ops.tier);
    ASSERT_NE(nullptr, scalar) << "relu/int8/none/scalar is not registered";
    if (row == nullptr) {
        GTEST_SKIP() << ops.no_vector;
    }

    const std::uint32_t lengths[] = {0U, 1U, 3U, 15U, 16U, 17U, 32U, 33U, 64U};
    std::vector<std::int8_t> in(64);
    for (std::size_t i = 0; i < in.size(); ++i) {
        in[i] = static_cast<std::int8_t>(static_cast<int>((i * 37U) % 255U) - 127);
    }
    in[0] = INT8_MIN;
    in[1] = -1;
    in[2] = 0;
    in[3] = INT8_MAX;

    for (std::uint32_t n : lengths) {
        std::vector<std::int8_t> want(n == 0U ? 1U : n, 0);
        std::vector<std::int8_t> got(n == 0U ? 1U : n, 0);
        const void* inputs[1] = {in.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, row->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(static_cast<int>(want[i]), static_cast<int>(got[i])) << "element " << i << " of " << n;
        }
    }

    std::int8_t out = 0;
    const void* no_input[1] = {nullptr};
    void* out_ptr[1] = {&out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(no_input, out_ptr, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(no_input, out_ptr, 4U, nullptr));
}

} // namespace infr_parity
