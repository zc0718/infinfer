// Conan::ImportStart
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @brief [en] `softmax_row/int8/tensor/scalar`: the restricted row-wise int8 softmax from G-328.
 * @brief [zh] `softmax_row/int8/tensor/scalar`：G-328 的受限逐行 int8 softmax。
 * @note [en] Acceptance is **bitwise**, and the reference is an independent spelling of the same
 *            documented algorithm: the two table constants are the specification, so the test
 *            rebuilds `exp(-i/256)` and `exp(-k)` from them and compares every output byte. A
 *            table that gets "tuned" -- towards TFLite's numbers or away from them -- changes this
 *            test's result, which is the point: the disagreement would be reported, not absorbed.
 * @note [zh] 验收是**逐位**的，参考实现是同一套已写明算法的独立写法：两个表常数就是规格，测试
 *            用它们重算 `exp(-i/256)` 与 `exp(-k)`，然后逐字节比较。被「调」过的表——无论是朝
 *            TFLite 的数字还是反方向——都会改变这条测试的结果，这正是目的：不一致要被报告，
 *            而不是被吸收。
 * @since 0.1.0
 */

namespace {

/* The table's definition, restated here on purpose: `kSoftmaxFracStep` and `kSoftmaxUnitStep`
 * are the two constants `softmax_row.c` uses. If the kernel's pasted table drifts from them,
 * these tests fail. */
constexpr uint32_t kSoftmaxFracStep = 0xFF00U;
constexpr uint32_t kSoftmaxUnitStep = 0x5E2DU;
constexpr uint32_t kSoftmaxOne = 1U << 31;

struct softmax_tables {
    uint32_t frac[256];
    uint32_t unit[33];
};

softmax_tables build_tables() {
    softmax_tables t{};
    t.frac[0] = kSoftmaxOne;
    for (uint32_t i = 1U; i < 256U; ++i) {
        t.frac[i] = static_cast<uint32_t>((static_cast<uint64_t>(t.frac[i - 1U]) * kSoftmaxFracStep) >> 16);
    }
    t.unit[0] = kSoftmaxOne;
    for (uint32_t k = 1U; k <= 32U; ++k) {
        t.unit[k] = static_cast<uint32_t>((static_cast<uint64_t>(t.unit[k - 1U]) * kSoftmaxUnitStep) >> 16);
    }
    return t;
}

std::vector<int8_t> reference_softmax_row(const std::vector<int8_t>& row, float scale) {
    if (row.empty()) {
        return {};
    }
    const softmax_tables tables = build_tables();
    const int8_t peak = *std::max_element(row.begin(), row.end());
    const int64_t scale_q16 = static_cast<int64_t>(static_cast<float>(scale * 65536.0F) + 0.5F);

    const auto term = [&](int8_t value) -> uint64_t {
        const int64_t diff = static_cast<int64_t>(value) - static_cast<int64_t>(peak);
        const int64_t t = (-diff) * scale_q16;
        const uint32_t k = static_cast<uint32_t>(t >> 16);
        if (k >= 32U) {
            return 0U;
        }
        return (static_cast<uint64_t>(tables.frac[static_cast<uint32_t>((t >> 8) & 0xFF)]) * tables.unit[k]) >> 31;
    };

    uint64_t sum = 0U;
    for (const int8_t value : row) {
        sum += term(value);
    }
    if (sum == 0U) {
        return std::vector<int8_t>(row.size(), 0);
    }

    std::vector<int8_t> out(row.size());
    for (size_t i = 0; i < row.size(); ++i) {
        const uint32_t scaled = static_cast<uint32_t>(((term(row[i]) * 255U) + (sum / 2U)) / sum);
        out[i] = static_cast<int8_t>(static_cast<int32_t>(scaled) - 128);
    }
    return out;
}

const infr_kernel_desc* softmax_row_row() {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    return infr_kernel_find("softmax_row", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
}

void run_row(const std::vector<int8_t>& in, float scale, std::vector<int8_t>* out) {
    const infr_kernel_desc* row = softmax_row_row();
    ASSERT_NE(nullptr, row);
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = scale;
    quant.zero_point = -7; /* must not matter: subtracting the peak cancels it */
    const void* inputs[1] = {in.data()};
    void* outputs[1] = {out->data()};
    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, static_cast<uint32_t>(in.size()), &quant));
}

}  // namespace

TEST(KernelParitySoftmaxRow, Int8MatchesReferenceBitwise) {
    const std::vector<std::vector<int8_t>> rows = {
        {-12, -5, 0, 3, -1},  /* a logit spread of 15 steps */
        {7, 7, 7, 7},         /* a flat row: every output must be the same byte */
        {-128, 127},          /* the full int8 range, so the `unit` table is exercised */
        {0},                  /* one element: the whole mass on itself */
        {-100, -90, -80, -70, -60, -50, -40, -30, -20, -10},
    };
    const float scales[] = {0.125F, 0.02F, 0.5F};

    for (const auto& row_values : rows) {
        for (const float scale : scales) {
            std::vector<int8_t> got(row_values.size(), 42);
            run_row(row_values, scale, &got);
            const std::vector<int8_t> want = reference_softmax_row(row_values, scale);
            for (size_t i = 0; i < want.size(); ++i) {
                EXPECT_EQ(want[i], got[i]) << "row of " << row_values.size() << " at scale " << scale
                                           << ", element " << i;
            }
        }
    }
}

TEST(KernelParitySoftmaxRow, Int8PutsTheMassOnTheMaximum) {
    /* Consequences of the convention, asserted separately from the reference: the maximum maps to
     * 127 (255 - 128) and the outputs never exceed it, which is what "Q0.8 biased by -128" means
     * for a row whose largest term is 1.0. */
    const std::vector<int8_t> in = {-128, -128, 5, -128};
    std::vector<int8_t> got(in.size(), 0);
    run_row(in, 0.125F, &got);

    EXPECT_EQ(127, static_cast<int>(got[2]));
    for (const int8_t value : got) {
        EXPECT_LE(static_cast<int>(value), 127);
        EXPECT_GE(static_cast<int>(value), -128);
    }

    /* A row with a large spread sends the far tail to the floor, not to a small positive number:
     * one `e` unit is 1/scale = 8 steps, and the tail here is 17 units away. */
    const std::vector<int8_t> spread = {-128, 127};
    std::vector<int8_t> tail(spread.size(), 0);
    run_row(spread, 0.125F, &tail);
    EXPECT_EQ(-128, static_cast<int>(tail[0]));
    EXPECT_EQ(127, static_cast<int>(tail[1]));
}

TEST(KernelParitySoftmaxRow, RejectsWhatItCannotHonour) {
    const infr_kernel_desc* row = softmax_row_row();
    ASSERT_NE(nullptr, row);

    int8_t in[2] = {-3, 4};
    int8_t out[2] = {0, 0};
    const void* inputs[1] = {in};
    void* outputs[1] = {out};

    infr_quant per_tensor{};
    per_tensor.kind = INFR_QUANT_PER_TENSOR;
    per_tensor.scale = 0.5F;

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, outputs, 0U, &per_tensor));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, outputs, 2U, nullptr));

    infr_quant no_quant = per_tensor;
    no_quant.kind = INFR_QUANT_NONE;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, outputs, 2U, &no_quant));

    /* A zero or negative scale has no meaning here: the exponent would not depend on the data. */
    infr_quant zero_scale = per_tensor;
    zero_scale.scale = 0.0F;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, outputs, 2U, &zero_scale));
}
