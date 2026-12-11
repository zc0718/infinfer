// Conan::ImportStart
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] Parity for the whole RISC-V Vector tier, one case per census cell.
 * @brief [zh] RISC-V Vector 整档的 parity，一个 census 格一个用例。
 * @note [en] One file for the tier rather than one per kernel, because the six cells were
 *            filled as one increment and they share one question: does the vector body agree
 *            with the reference on the same target? The per-kernel criterion still differs
 *            inside the file, and it is stated per case: four cells are bitwise (one IEEE
 *            operation per element, nothing accumulates across elements) and two are judged
 *            with the float window (a reduction carries one running sum in the reference and
 *            one partial sum per lane here).
 * @note [zh] 整档一个文件而不是一内核一个文件：六格是一次增量填的，且共享同一个问题——向量体与
 *            参考实现在同一目标上是否一致。判据在文件内部仍按格分别写明：四格逐位相等（每元素一次
 *            IEEE 运算、没有跨元素的累加），两格用浮点窗口（归约在参考里只有一条流水和，这里每
 *            车道一条部分和）。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kMaxLength = 257U;

// Deterministic fill: an integer LCG keeps the values identical on every target.
void fill_corpus(std::vector<float>& a, std::vector<float>& b) {
    a.resize(kMaxLength);
    b.resize(kMaxLength);
    for (std::size_t i = 0; i < a.size(); ++i) {
        const std::uint32_t state = (static_cast<std::uint32_t>(i) * 1664525U) + 1013904223U;
        a[i] = static_cast<float>(static_cast<std::int32_t>((state >> 8) % 20001U) - 10000) / 100.0F;
        b[i] = -a[i] / 3.0F;
    }
}

const infr_kernel_desc* tier_row(const char* name, infr_tier tier) {
    return infr_kernel_find(name, INFR_DTYPE_F32, INFR_QUANT_NONE, tier);
}

// Registers both tiers and returns the pair, or nullptr with a skip when this build has no
// vector extension -- the RVV row is a capability of the build, so its absence is a skip
// and not a failure.
struct Pair {
    const infr_kernel_desc* scalar;
    const infr_kernel_desc* rvv;
};

// Reports whether this build has the tier, and fills both rows. The skip itself has to be
// issued by the caller: `GTEST_SKIP()` expands to a `return`, so it only compiles inside a
// void function -- a value-returning helper cannot carry it.
bool resolve_pair(const char* name, Pair* out) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_rvv());
    out->scalar = tier_row(name, INFR_TIER_SCALAR);
    out->rvv = tier_row(name, INFR_TIER_RVV);
    EXPECT_NE(nullptr, out->scalar) << name << "/fp32/none/scalar is not registered";
    return out->rvv != nullptr;
}

constexpr const char* kNoVector = "no RISC-V Vector in this build: the rvv row is absent by design";

const std::uint32_t kLengths[] = {0U, 1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U, 257U};

} // namespace

TEST(KernelParityRvv, AddFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("add", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::infinity(); /* infinity absorbs a finite addend */
    b[0] = -1.0F;
    a[1] = -0.0F; /* -0.0 + +0.0 must be +0.0 */
    b[1] = 0.0F;

    for (std::uint32_t n : kLengths) {
        // At least one slot: `std::vector<float>(0).data()` is nullptr, the kernel then
        // refuses the call by contract, and the assertion would fail for a reason that has
        // nothing to do with the tier under test. The length passed stays n.
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

TEST(KernelParityRvv, MulFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("mul", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::infinity(); /* an infinity scaled by 2 stays infinite */
    b[0] = 2.0F;
    a[1] = -0.0F; /* -0.0 times a positive stays -0.0, sign included */
    b[1] = 3.0F;

    for (std::uint32_t n : kLengths) {
        // At least one slot: `std::vector<float>(0).data()` is nullptr, the kernel then
        // refuses the call by contract, and the assertion would fail for a reason that has
        // nothing to do with the tier under test. The length passed stays n.
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

TEST(KernelParityRvv, ScaleFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("scale", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::infinity(); /* zero factor must give NaN, not 0 */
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
            ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
            for (std::uint32_t i = 0; i < n; ++i) {
                EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i]))
                    << "element " << i << " of " << n << " with factor " << factor;
            }
        }
    }

    // Both bodies owe the caller the same refusal for a missing factor.
    std::vector<float> out(4, 0.0F);
    const void* no_factor[2] = {a.data(), nullptr};
    void* out_ptr[1] = {out.data()};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, pair.rvv->fn(no_factor, out_ptr, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, pair.scalar->fn(no_factor, out_ptr, 4U, nullptr));
}

TEST(KernelParityRvv, ReluFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("relu", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    // The one input class a "maximum" spelling cannot express: NaN and -0.0 must both
    // become +0.0, exactly as the reference's `x > 0 ? x : 0` does.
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
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

TEST(KernelParityRvv, MaxFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("max", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::quiet_NaN(); /* a NaN never wins */

    for (std::uint32_t n : kLengths) {
        if (n == 0U) {
            continue; /* the empty case is the refusal below, not a value */
        }
        float want = 0.0F;
        float got = 0.0F;
        const void* inputs[1] = {a.data()};
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        EXPECT_EQ(infr_test::float_bits(want), infr_test::float_bits(got)) << "length " << n;
    }

    float out = 0.0F;
    const void* inputs[1] = {a.data()};
    void* out_ptr[1] = {&out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, pair.rvv->fn(inputs, out_ptr, 0U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, pair.scalar->fn(inputs, out_ptr, 0U, nullptr));
}

TEST(KernelParityRvv, FcFp32MatchesScalarWithinAFloatWindow) {
    Pair pair = {};
    if (!resolve_pair("fc", &pair)) {
        GTEST_SKIP() << kNoVector;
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
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        if (n == 0U) {
            EXPECT_EQ(infr_test::float_bits(0.0F), infr_test::float_bits(got));
        }
        infr_test::expect_float_buffers_near(&want, &got, 1U, "fc");
    }
}

TEST(KernelParityRvv, SumFp32WithinTheFloatWindow) {
    Pair pair = {};
    if (!resolve_pair("sum", &pair)) {
        GTEST_SKIP() << kNoVector;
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
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        if (n == 0U) {
            EXPECT_EQ(infr_test::float_bits(0.0F), infr_test::float_bits(got));
        }
        infr_test::expect_float_buffers_near(&want, &got, 1U, "sum");
    }
}

TEST(KernelParityRvv, ReluInt8MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_rvv());
    const infr_kernel_desc* scalar = infr_kernel_find("relu", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    const infr_kernel_desc* row = infr_kernel_find("relu", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_RVV);
    ASSERT_NE(nullptr, scalar) << "relu/int8/none/scalar is not registered";
    if (row == nullptr) {
        GTEST_SKIP() << kNoVector;
    }

    // int8 relu is a pure integer maximum: no NaN, no negative zero, so this is judged
    // bitwise. The edges worth pinning are the ones a signed-byte comparison can get
    // wrong: INT8_MIN (the value that overflows if a body widens to int and negates),
    // -1 (must become 0, not stay), 0 (stays 0) and INT8_MAX.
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

// Census cells: quantize/fp32/tensor/rvv and dequantize/int8/tensor/rvv.
//
// Both directions share the criterion of their scalar counterparts: `quantize`
// ends in an integer produced by rounding, `dequantize` is an integer subtract
// followed by one IEEE multiply, so neither has a window to argue about and both
// are compared bit for bit. `quantize` divides rather than multiplying by a
// reciprocal; that is the whole reason this tier claims the cell and arm_neon
// does not (gaps G-77).
TEST(KernelParityRvv, QuantizeFp32MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_rvv());
    const infr_kernel_desc* scalar =
        infr_kernel_find("quantize", INFR_DTYPE_F32, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    const infr_kernel_desc* row = infr_kernel_find("quantize", INFR_DTYPE_F32, INFR_QUANT_PER_TENSOR, INFR_TIER_RVV);
    ASSERT_NE(nullptr, scalar) << "quantize/fp32/tensor/scalar is not registered";
    if (row == nullptr) {
        GTEST_SKIP() << kNoVector;
    }

    const std::uint32_t lengths[] = {0U, 1U, 3U, 4U, 5U, 7U, 8U, 9U, 16U, 17U, 64U};
    std::vector<float> x(64);
    for (std::size_t i = 0; i < x.size(); ++i) {
        const std::uint32_t state = (static_cast<std::uint32_t>(i) * 1103515245U) + 12345U;
        x[i] = static_cast<float>(static_cast<std::int32_t>((state >> 8) % 4001U) - 2000) / 100.0F;
    }
    /* Exactly on a rounding boundary: `scaled + 0.5` lands on an integer, which is where a body
     * that rounds with a different rule (nearest-even, or a truncating conversion) separates. */
    x[0] = 0.5F;
    x[1] = -0.5F;
    x[2] = 1.5F;
    x[3] = 254.0F; /* beyond the int8 range after scaling: the clamp must agree too */

    const float scales[] = {1.0F, 0.5F, 0.0078125F};
    const void* inputs[1] = {x.data()};
    for (std::uint32_t n : lengths) {
        for (float scale : scales) {
            infr_quant quant = {};
            quant.kind = INFR_QUANT_PER_TENSOR;
            quant.scale = scale;
            quant.zero_point = 5;
            std::vector<std::int8_t> want(n == 0U ? 1U : n, 0);
            std::vector<std::int8_t> got(n == 0U ? 1U : n, 0);
            void* want_out[1] = {want.data()};
            void* got_out[1] = {got.data()};
            ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, &quant));
            ASSERT_EQ(INFR_OK, row->fn(inputs, got_out, n, &quant));
            for (std::uint32_t i = 0; i < n; ++i) {
                EXPECT_EQ(static_cast<int>(want[i]), static_cast<int>(got[i]))
                    << "length " << n << " element " << i << " scale " << scale;
            }
        }
    }

    std::int8_t out = 0;
    void* out_ptr[1] = {&out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, out_ptr, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(inputs, out_ptr, 4U, nullptr));
}

TEST(KernelParityRvv, DequantizeInt8MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_rvv());
    const infr_kernel_desc* scalar =
        infr_kernel_find("dequantize", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    const infr_kernel_desc* row = infr_kernel_find("dequantize", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_RVV);
    ASSERT_NE(nullptr, scalar) << "dequantize/int8/tensor/scalar is not registered";
    if (row == nullptr) {
        GTEST_SKIP() << kNoVector;
    }

    const std::uint32_t lengths[] = {0U, 1U, 3U, 7U, 8U, 9U, 16U, 17U, 64U};
    std::vector<std::int8_t> q(64);
    for (std::size_t i = 0; i < q.size(); ++i) {
        q[i] = static_cast<std::int8_t>(static_cast<int>((i * 61U) % 256U) - 128);
    }
    q[0] = INT8_MIN;
    q[1] = INT8_MAX;

    const void* inputs[1] = {q.data()};
    const struct {
        float scale;
        std::int32_t zero_point;
    } params[] = {{0.5F, 0}, {0.125F, 3}, {2.0F, 70000}};
    for (std::uint32_t n : lengths) {
        for (const auto& p : params) {
            infr_quant quant = {};
            quant.kind = INFR_QUANT_PER_TENSOR;
            quant.scale = p.scale;
            quant.zero_point = p.zero_point;
            std::vector<float> want(n == 0U ? 1U : n, 0.0F);
            std::vector<float> got(n == 0U ? 1U : n, 0.0F);
            void* want_out[1] = {want.data()};
            void* got_out[1] = {got.data()};
            ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, &quant));
            ASSERT_EQ(INFR_OK, row->fn(inputs, got_out, n, &quant));
            for (std::uint32_t i = 0; i < n; ++i) {
                EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i]))
                    << "length " << n << " element " << i << " zero_point " << p.zero_point;
            }
        }
    }

    float out = 0.0F;
    void* out_ptr[1] = {&out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, out_ptr, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(inputs, out_ptr, 4U, nullptr));
}

// Census cell: fc/int16/tensor/rvv.
//
// Same criterion and same corpus as the arm_neon case: integer addition is
// associative, so the tier must reproduce the reference's int64 total exactly.
// The 2^34 corpus is what separates an int64 accumulator from an int32 one --
// and RVV's `vwmacc` is the obvious instruction that would accumulate in int32.
TEST(KernelParityRvv, FcInt16MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_rvv());
    const infr_kernel_desc* scalar = infr_kernel_find("fc", INFR_DTYPE_I16, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    const infr_kernel_desc* row = infr_kernel_find("fc", INFR_DTYPE_I16, INFR_QUANT_PER_TENSOR, INFR_TIER_RVV);
    ASSERT_NE(nullptr, scalar) << "fc/int16/tensor/scalar is not registered";
    if (row == nullptr) {
        GTEST_SKIP() << kNoVector;
    }

    const std::uint32_t lengths[] = {0U, 1U, 3U, 7U, 8U, 9U, 15U, 16U, 17U, 64U};
    std::vector<std::int16_t> x(64);
    std::vector<std::int16_t> w(64);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<std::int16_t>(static_cast<int>((i * 733U) % 65533U) - 32766);
        w[i] = static_cast<std::int16_t>(static_cast<int>((i * 911U + 7U) % 65533U) - 32766);
    }
    for (int i = 0; i < 64; ++i) {
        x[i] = 16384;
        w[i] = 16384;
    }
    x[0] = INT16_MIN;
    w[0] = INT16_MIN;

    infr_quant quant = {};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 1.0F;
    quant.zero_point = 0;
    quant.requant_multiplier = 1.0F / 2097152.0F;
    const void* inputs[2] = {x.data(), w.data()};
    for (std::uint32_t n : lengths) {
        std::int16_t want = 0;
        std::int16_t got = 0;
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, &quant));
        ASSERT_EQ(INFR_OK, row->fn(inputs, got_out, n, &quant));
        EXPECT_EQ(static_cast<int>(want), static_cast<int>(got)) << "length " << n;
    }

    std::int16_t out = 0;
    void* out_ptr[1] = {&out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, out_ptr, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(inputs, out_ptr, 4U, nullptr));
}

// Census cell: fc/int8/tensor/rvv.
//
// `vmacc.vv` on int8 lanes is the instruction that looks right and wraps
// immediately, so the body widens to int16 first: the product of two int8 values
// is exact there, and `vwmacc` then accumulates into the reference's int32.
TEST(KernelParityRvv, FcInt8MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_rvv());
    const infr_kernel_desc* scalar = infr_kernel_find("fc", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    const infr_kernel_desc* row = infr_kernel_find("fc", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_RVV);
    ASSERT_NE(nullptr, scalar) << "fc/int8/tensor/scalar is not registered";
    if (row == nullptr) {
        GTEST_SKIP() << kNoVector;
    }

    const std::uint32_t lengths[] = {0U, 1U, 3U, 7U, 8U, 9U, 15U, 16U, 17U, 64U, 257U};
    std::vector<std::int8_t> x(257);
    std::vector<std::int8_t> w(257);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<std::int8_t>(static_cast<int>((i * 37U) % 255U) - 127);
        w[i] = static_cast<std::int8_t>(static_cast<int>((i * 91U + 7U) % 255U) - 127);
    }
    x[0] = INT8_MIN;
    w[0] = INT8_MIN;
    x[1] = INT8_MAX;
    w[1] = INT8_MIN;
    x[2] = -1;
    w[2] = INT8_MIN;

    infr_quant quant = {};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 1.0F;
    quant.zero_point = 3;
    quant.requant_multiplier =
        1.0e-3F; /* the corpus accumulates to ~1e5, so 1e-3 keeps the result in range while staying sensitive */
    const void* inputs[2] = {x.data(), w.data()};
    for (std::uint32_t n : lengths) {
        std::int8_t want = 0;
        std::int8_t got = 0;
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, &quant));
        ASSERT_EQ(INFR_OK, row->fn(inputs, got_out, n, &quant));
        EXPECT_EQ(static_cast<int>(want), static_cast<int>(got)) << "length " << n;
    }

    std::int8_t out = 0;
    void* out_ptr[1] = {&out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, out_ptr, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, scalar->fn(inputs, out_ptr, 4U, nullptr));
}

/*!
 * @ingroup group_rvv
 * @brief [en] The 2026-12-11 G7a batch on the RVV tier: `sub`, `maximum`, `minimum`, `div` are one
 *        IEEE operation per element (bitwise), and `shift`/`leaky_relu` take one broadcast scalar
 *        (also exact per lane).
 * @brief [zh] 2026-12-11 的 G7a 批次在 RVV 档上：`sub`、`maximum`、`minimum`、`div` 每元素一次
 *        IEEE 运算（逐位），`shift` 与 `leaky_relu` 带一个广播标量（同样逐车道精确）。
 */
TEST(KernelParityRvv, SubFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("sub", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::infinity(); /* inf - inf must be NaN */
    b[0] = std::numeric_limits<float>::infinity();
    a[1] = -0.0F; /* -0.0 - 0.0 must be -0.0, sign included */
    b[1] = 0.0F;

    for (std::uint32_t n : kLengths) {
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

TEST(KernelParityRvv, MaximumFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("maximum", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::infinity();
    b[0] = -std::numeric_limits<float>::infinity();
    a[1] = -0.0F; /* max(-0.0, +0.0) is +0.0 in the reference; the sign is visible in the bits */
    b[1] = 0.0F;

    for (std::uint32_t n : kLengths) {
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

TEST(KernelParityRvv, MinimumFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("minimum", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = std::numeric_limits<float>::infinity();
    b[0] = -std::numeric_limits<float>::infinity();
    a[1] = 0.0F; /* min(+0.0, -0.0) is -0.0 in the reference */
    b[1] = -0.0F;

    for (std::uint32_t n : kLengths) {
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

/*!
 * @brief [en] NaN propagation is its own case: `vfmax`/`vfmin` answer the non-NaN operand by
 *        design, so a body that forgot the masks would pass every finite case above.
 * @brief [zh] NaN 传播单独一条：`vfmax`/`vfmin` 按定义返回非 NaN 的操作数，忘了掩码的体会通过
 *        上面所有有限值的用例。
 */
TEST(KernelParityRvv, MaximumAndMinimumPropagateNaN) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float a[5] = {nan, 1.0F, 2.0F, nan, -3.0F};
    const float b[5] = {1.0F, nan, 2.0F, nan, -4.0F};

    for (const char* name : {"maximum", "minimum"}) {
        Pair pair = {};
        if (!resolve_pair(name, &pair)) {
            GTEST_SKIP() << kNoVector;
        }
        float got[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        float want[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        const void* inputs[2] = {a, b};
        void* got_out[1] = {got};
        void* want_out[1] = {want};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, 5U, nullptr));
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, 5U, nullptr));
        for (std::uint32_t i = 0; i < 5U; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << name << " element " << i;
        }
        EXPECT_TRUE(std::isnan(got[0]));
        EXPECT_TRUE(std::isnan(got[1]));
        EXPECT_TRUE(std::isnan(got[3]));
    }
}

TEST(KernelParityRvv, DivFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("div", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = 1.0F; /* 1/0 is +inf, and the sign of the zero decides its sign */
    b[0] = 0.0F;
    a[1] = 1.0F;
    b[1] = -0.0F; /* 1/-0 is -inf */
    a[2] = 0.0F;
    b[2] = 0.0F; /* 0/0 is NaN */

    for (std::uint32_t n : kLengths) {
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

TEST(KernelParityRvv, ShiftFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("shift", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);

    const float offsets[] = {2.5F, 0.0F, -1.0F};
    for (float offset : offsets) {
        for (std::uint32_t n : kLengths) {
            std::vector<float> want(n == 0U ? 1U : n, 0.0F);
            std::vector<float> got(n == 0U ? 1U : n, 0.0F);
            const void* inputs[2] = {a.data(), &offset};
            void* want_out[1] = {want.data()};
            void* got_out[1] = {got.data()};
            ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
            ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
            for (std::uint32_t i = 0; i < n; ++i) {
                EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i]))
                    << "element " << i << " of " << n << " with offset " << offset;
            }
        }
    }
}

TEST(KernelParityRvv, LeakyReluFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("leaky_relu", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = -0.0F; /* -0.0 >= 0 is true, so the row must keep -0.0 rather than alpha * -0.0 */
    const float alphas[] = {0.125F, 0.0F, -2.0F};
    for (float alpha : alphas) {
        for (std::uint32_t n : kLengths) {
            std::vector<float> want(n == 0U ? 1U : n, 0.0F);
            std::vector<float> got(n == 0U ? 1U : n, 0.0F);
            const void* inputs[2] = {a.data(), &alpha};
            void* want_out[1] = {want.data()};
            void* got_out[1] = {got.data()};
            ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
            ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
            for (std::uint32_t i = 0; i < n; ++i) {
                EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i]))
                    << "element " << i << " of " << n << " with alpha " << alpha;
            }
        }
    }
}

/*!
 * @ingroup group_rvv
 * @brief [en] The three transcendental rows plus int8 max: `exp` and `tanh` are approximations
 *        (they carry the ARM row's degree-nine polynomial), `rsqrt` is exact because `vfsqrt` and
 *        `vfrdiv` are both correctly rounded, and `max` is an integer reduction.
 * @brief [zh] 三条超越函数行加 int8 的最大值：`exp` 与 `tanh` 是近似（用的是 ARM 行的九次
 *        多项式），`rsqrt` 是精确的（`vfsqrt` 与 `vfrdiv` 都正确舍入），`max` 是整数归约。
 */
TEST(KernelParityRvv, ExpFp32MatchesScalarWithinWindow) {
    Pair pair = {};
    if (!resolve_pair("exp", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);

    std::vector<float> want(kMaxLength, 0.0F);
    std::vector<float> got(kMaxLength, 0.0F);
    const void* inputs[1] = {a.data()};
    void* want_out[1] = {want.data()};
    void* got_out[1] = {got.data()};
    ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, kMaxLength, nullptr));
    ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, kMaxLength, nullptr));
    for (std::uint32_t i = 0; i < kMaxLength; ++i) {
        /* Relative window, 2e-7: the same gate the ARM cell declares, and both sides are float
         * `exp` implementations that differ in how the reduced argument is formed.
         * 相对窗口 2e-7：与 ARM 格声明的门限一致，两边都是 float 的 `exp`，差别在归约参数的
         * 形成方式。 */
        EXPECT_NEAR(want[i], got[i], 2e-7F * std::max(1.0F, std::fabs(want[i]))) << "element " << i;
    }
}

TEST(KernelParityRvv, TanhFp32MatchesScalarWithinWindow) {
    Pair pair = {};
    if (!resolve_pair("tanh", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    a[0] = 30.0F; /* saturated tail: the row answers 1 where the scalar answers 1 - 2e-26 */
    a[1] = -30.0F;

    std::vector<float> want(kMaxLength, 0.0F);
    std::vector<float> got(kMaxLength, 0.0F);
    const void* inputs[1] = {a.data()};
    void* want_out[1] = {want.data()};
    void* got_out[1] = {got.data()};
    ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, kMaxLength, nullptr));
    ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, kMaxLength, nullptr));
    for (std::uint32_t i = 0; i < kMaxLength; ++i) {
        /* Absolute window, 2e-7: one ulp of 1.0 is 1.19e-7, so a saturated row and `tanhf`
         * differ by exactly that much and no window below it can pass.
         * 绝对窗口 2e-7：1.0 的一个 ulp 是 1.19e-7，饱和行与 `tanhf` 的差正是这个量，比它更
         * 小的窗口过不了。 */
        EXPECT_NEAR(want[i], got[i], 2e-7F) << "element " << i;
    }
}

TEST(KernelParityRvv, RsqrtFp32MatchesScalarBitwise) {
    Pair pair = {};
    if (!resolve_pair("rsqrt", &pair)) {
        GTEST_SKIP() << kNoVector;
    }
    std::vector<float> a;
    std::vector<float> b;
    fill_corpus(a, b);
    for (float& v : a) {
        v = std::fabs(v) + 0.125F; /* positive domain, zero excluded: 1/0 is inf on both sides */
    }
    a[0] = 1.0e-30F;

    for (std::uint32_t n : kLengths) {
        std::vector<float> want(n == 0U ? 1U : n, 0.0F);
        std::vector<float> got(n == 0U ? 1U : n, 0.0F);
        const void* inputs[1] = {a.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, pair.scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, pair.rvv->fn(inputs, got_out, n, nullptr));
        for (std::uint32_t i = 0; i < n; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i])) << "element " << i << " of " << n;
        }
    }
}

TEST(KernelParityRvv, MaxInt8MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_rvv());
    const infr_kernel_desc* scalar = infr_kernel_find("max", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    const infr_kernel_desc* rvv = infr_kernel_find("max", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_RVV);
    ASSERT_NE(nullptr, scalar);
    if (rvv == nullptr) {
        GTEST_SKIP() << kNoVector;
    }
    const std::uint32_t lengths[] = {1U, 2U, 31U, 32U, 33U, 63U, 257U};
    std::vector<std::int8_t> in(kMaxLength);
    for (std::size_t i = 0; i < in.size(); ++i) {
        in[i] = static_cast<std::int8_t>(static_cast<int>((i * 37U) % 251U) - 125);
    }
    in[3] = INT8_MIN;
    in[40] = INT8_MAX;
    for (std::uint32_t n : lengths) {
        std::int8_t want = 0;
        std::int8_t got = 0;
        const void* inputs[1] = {in.data()};
        void* want_out[1] = {&want};
        void* got_out[1] = {&got};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, n, nullptr));
        ASSERT_EQ(INFR_OK, rvv->fn(inputs, got_out, n, nullptr));
        EXPECT_EQ(want, got) << "length " << n;
    }
}
