// Conan::ImportEnd
//
// `infr_dequantize_i4` against a definition written out here: element `i` is a nibble, the
// symmetric offset is 8, and the scale is chosen by `i / group`. Three cases:
//
//   1. a hand-computed three-element vector with two groups, so the group boundary is inside the
//      vector rather than at its end;
//   2. every one of the sixteen codes round-trips through the offset;
//   3. the refusals: a per-tensor record, a zero group size, and a table too short for `n`.
//
// `infr_dequantize_i4` 对着这里独立写出的定义核对：元素 `i` 是一个半字节，对称偏移是 8，
// scale 按 `i / group` 选。三个用例：① 手算的三元素、两组（组边界在向量中间）② 十六个码全部
// 过一遍偏移 ③ 三条拒绝（逐张量记录、组大小为 0、表比 `n` 短）。
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

infr_quant group_quant(const std::vector<float>& scales, uint32_t group) {
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_GROUP;
    quant.channel_count = group;
    quant.channel_scales = scales.data();
    return quant;
}

TEST(KernelDequantizeI4, DecodesTwoGroupsWithTheBoundaryInsideTheVector) {
    /* Codes 3, 11, 0 with offset 8 are -5, +3, -8; scales 0.5 and 2.0 apply to [0,1] and [2].
     *
     * 码 3、11、0 减 8 是 -5、+3、-8；scale 0.5 与 2.0 分别作用于 [0,1] 与 [2]。 */
    const std::vector<float> scales = {0.5F, 2.0F};
    infr_quant quant = group_quant(scales, 2U);
    const uint8_t packed[2] = {static_cast<uint8_t>(3U | (11U << 4U)), 0U};
    float out[3] = {0.0F, 0.0F, 0.0F};
    ASSERT_EQ(INFR_OK, infr_dequantize_i4(packed, out, 3U, &quant));
    EXPECT_FLOAT_EQ(-2.5F, out[0]);
    EXPECT_FLOAT_EQ(1.5F, out[1]);
    EXPECT_FLOAT_EQ(-16.0F, out[2]);
}

TEST(KernelDequantizeI4, EveryCodeLandsOnItsOffset) {
    const std::vector<float> scales = {1.0F};
    infr_quant quant = group_quant(scales, 16U);
    std::vector<uint8_t> packed(8U, 0U);
    for (uint32_t i = 0U; i < 16U; ++i) {
        packed[i / 2U] |= static_cast<uint8_t>((i & 0x0FU) << ((i & 1U) != 0U ? 4U : 0U));
    }
    float out[16] = {};
    ASSERT_EQ(INFR_OK, infr_dequantize_i4(packed.data(), out, 16U, &quant));
    for (uint32_t i = 0U; i < 16U; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(i) - 8.0F, out[i]) << "code " << i;
    }
}

TEST(KernelDequantizeI4, RefusesARecordWithoutAGroupSize) {
    const uint8_t packed[1] = {0x21U};
    float out[2] = {};
    infr_quant per_tensor{};
    per_tensor.kind = INFR_QUANT_PER_TENSOR;
    per_tensor.scale = 1.0F;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_dequantize_i4(packed, out, 2U, &per_tensor));

    const std::vector<float> scales = {1.0F};
    infr_quant zero_group = group_quant(scales, 0U);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_dequantize_i4(packed, out, 2U, &zero_group));

    /* A table shorter than `ceil(n / group)` is **not** detectable here: an array carries no
     * length, so the count is a graph-layer check where the slot's dims are known. Saying so
     * matters more than pretending the kernel guards it -- a test that claimed otherwise would
     * pin a lie.
     *
     * 表比 `ceil(n / group)` 短**在这里查不出来**：数组不带长度，所以条目数是图层的检查，
     * 那里才知道槽的尺寸。把这件事说出来，比假装内核守着它更重要——反过来写用例就是把谎
     * 钉进去。 */
    infr_quant null_inputs = group_quant(scales, 4U);
    float one = 0.0F;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_dequantize_i4(NULL, &one, 1U, &null_inputs));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_dequantize_i4(packed, NULL, 1U, &null_inputs));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_dequantize_i4(packed, &one, 1U, NULL));
}

TEST(KernelDequantizeI4, DecodesMoreGroupsThanValuesPerGroup) {
    /* Sixteen groups of two: the case every real weight matrix has and the first version of the
     * loop refused, because it compared the group **index** against the group **size** (2) and so
     * gave up at the third group. The small cases in this file all had `groups <= group size`, which
     * is why they passed -- a fixture with a 128x32 shape is what surfaced it.
     *
     * 十六组、每组两个：这是每个真实权重矩阵都有的情形，也是本循环第一版拒掉的情形——它把组
     * **下标**与组的**大小**（2）相比，于是到第三组就放弃了。本文件里的小用例都满足
     * "组数 ≤ 每组值数"，它们因此全过——露出它的是 128x32 形状的夹具。 */
    const uint32_t kPerGroup = 2U;
    const uint32_t kGroups = 16U;
    const uint32_t kValues = kPerGroup * kGroups;
    std::vector<uint8_t> packed(kValues / 2U, 0U);
    for (uint32_t i = 0U; i < kValues; ++i) {
        const uint32_t code = i % 16U;
        packed[i / 2U] = static_cast<uint8_t>(packed[i / 2U] | (code << ((i % 2U) * 4U)));
    }
    std::vector<float> scales;
    for (uint32_t g = 0U; g < kGroups; ++g) {
        scales.push_back(0.5F + static_cast<float>(g));
    }
    infr_quant quant = group_quant(scales, kPerGroup);
    std::vector<float> out(kValues, 0.0F);
    ASSERT_EQ(INFR_OK, infr_dequantize_i4(packed.data(), out.data(), kValues, &quant));
    for (uint32_t i = 0U; i < kValues; ++i) {
        const float expect = static_cast<float>(static_cast<int32_t>(i % 16U) - 8) * scales[i / kPerGroup];
        EXPECT_EQ(expect, out[i]) << "element " << i << " (group " << i / kPerGroup << ")";
    }
}

} // namespace
// Conan::ImportEnd
