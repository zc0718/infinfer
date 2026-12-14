// Conan::ImportStart
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_dequantize_i4.cpp
 *
 * @brief [en] The `dequantize_i4` node: a packed payload plus one float per
 * group, decoded into f32.
 * @brief [zh] `dequantize_i4` 节点：打包载荷加每组一个 float，解成 f32。
 * @note [en] The expectation is computed here from the code and the group index,
 * not asked of the kernel: a decode that read the high nibble first, or that
 * used the wrong group's scale, still produces plausible numbers, so the test has
 * to own the arithmetic to be able to disagree with it. The scales are powers of
 * two so that `(code - 8) * scale` is exact in binary32 and the comparison can be
 * an equality rather than a tolerance nobody measured.
 * @note [zh] 期望值在这里由码与组号算出，而不是去问内核：把高半字节读在前、或用错
 * 组的 scale，都仍会产出看起来合理的数字，所以测试必须自己持有这份算术，才可能与
 * 它不一致。scale 取 2 的幂，于是 `(code - 8) * scale` 在 binary32 里是精确的，比较
 * 可以用等号而不是一个没人量过的容差。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kGroups = 2U;
constexpr std::uint32_t kPerGroup = 4U;
constexpr std::uint32_t kValues = kGroups * kPerGroup; /* 8 decoded f32 */
constexpr std::uint32_t kPacked = kValues / 2U;        /* 4 bytes */

/* One node, three slots: the packed payload, the group scales, the answer. The
 * group size is not a parameter -- it is `n / groups`, which is what makes a
 * record and a table that disagree about the group count a shape error.
 *
 * 一个节点、三个槽：打包载荷、逐组 scale、答案。组大小不是参数——它是 `n / groups`，
 * 这正是"记录与表对组数各说各话"成为形状错误的原因。
 */
struct Decode {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(4096U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[3]{};
    std::uint32_t inputs[2] = {0U, 1U};
    std::uint32_t outputs[1] = {2U};
    infr_graph_node node{};
    infr_graph graph{};

    bool build(std::uint32_t operand_count = 2U, infr_dtype payload_dtype = INFR_DTYPE_I8,
               std::uint32_t table_entries = kGroups, std::uint32_t packed_bytes = kPacked) {
        const std::uint32_t packed_dims[1] = {packed_bytes};
        infr_shape packed_shape{};
        if (infr_shape_init(&packed_shape, 1U, packed_dims) != INFR_OK) {
            return false;
        }
        const std::uint32_t table_dims[1] = {table_entries};
        infr_shape table_shape{};
        if (infr_shape_init(&table_shape, 1U, table_dims) != INFR_OK) {
            return false;
        }
        const std::uint32_t out_dims[1] = {kValues};
        infr_shape out_shape{};
        if (infr_shape_init(&out_shape, 1U, out_dims) != INFR_OK) {
            return false;
        }
        /* The payload is an integer slot, so it carries a quantisation record --
         * the graph refuses an integer slot without one, because every body that
         * reads one needs to know where its scale came from. `dequantize_i4` reads
         * its scales from the **second operand**, so the record here is the slot's
         * declaration rather than something the body consults; saying so is the
         * slot's job all the same.
         *
         * 载荷是整数槽，所以它带一条量化记录——图会拒绝没有记录的整数槽，因为每个读它
         * 的体都需要知道 scale 从哪来。`dequantize_i4` 的 scale 来自**第二个操作数**，
         * 所以这里的记录是槽的声明、不是体会去查的东西；但说明这件事仍然是槽的责任。
         */
        slots[0].dtype = payload_dtype;
        slots[0].elem_count = packed_bytes;
        slots[0].shape = packed_shape;
        slots[0].quant.kind = INFR_QUANT_PER_GROUP;
        slots[0].quant.channel_count = kPerGroup;
        slots[0].quant.zero_point = 0;

        slots[1].dtype = INFR_DTYPE_F32;
        slots[1].elem_count = table_entries;
        slots[1].shape = table_shape;

        slots[2].dtype = INFR_DTYPE_F32;
        slots[2].elem_count = kValues;
        slots[2].shape = out_shape;

        node.op = "dequantize_i4";
        node.inputs = inputs;
        node.input_count = operand_count;
        node.outputs = outputs;
        node.output_count = 1U;
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return false;
        }
        return infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr, nullptr) == INFR_OK;
    }
};

} // namespace

TEST(DequantizeI4Node, MatchesTheDecodeComputedHere) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    const float scale[kGroups] = {0.5F, 0.25F};

    Decode harness;
    ASSERT_TRUE(harness.build());
    auto* payload = static_cast<std::uint8_t*>(infr_graph_slot_data(&harness.graph, 0U));
    float* table = static_cast<float*>(infr_graph_slot_data(&harness.graph, 1U));
    for (std::uint32_t g = 0U; g < kGroups; ++g) {
        table[g] = scale[g];
    }

    /* The codes are spread so that the two nibbles of one byte differ, which is
     * what makes the ordering visible: a decode that reads the high nibble first
     * swaps every neighbouring pair and fails on the first one.
     *
     * 码值铺开，使得同一个字节的两个半字节不同——这正是让顺序可见的东西：把高半字节
     * 读在前的解码会把每对相邻元素换位，并在第一个上就不符。
     */
    float expect[kValues] = {};
    for (std::uint32_t i = 0U; i < kValues; ++i) {
        const std::uint32_t code = (i * 3U + 1U) % 16U;
        const std::uint32_t shift = (i % 2U) * 4U;
        payload[i / 2U] = static_cast<std::uint8_t>(payload[i / 2U] | static_cast<std::uint8_t>(code << shift));
        expect[i] = (static_cast<float>(code) - 8.0F) * scale[i / kPerGroup];
    }

    ASSERT_EQ(INFR_OK, infr_graph_forward(&harness.graph));

    const auto* produced = static_cast<const float*>(infr_graph_slot_data(&harness.graph, 2U));
    for (std::uint32_t i = 0U; i < kValues; ++i) {
        EXPECT_EQ(expect[i], produced[i]) << "element " << i << " (group " << i / kPerGroup << ")";
    }
    /* The two elements of the first byte, asserted on their own, name the two
     * mistakes separately: element 0 shows that the low nibble comes first, and
     * the pair shows that the offset is 8 rather than a zero point of 0.
     *
     * 第一个字节的两个元素单独断言，把两个错法分开点名：元素 0 说明低半字节在前，而
     * 这一对说明偏移是 8 而不是零点 0。
     */
    EXPECT_EQ(-3.5F, produced[0]);
    EXPECT_EQ(-2.0F, produced[1]);
}

TEST(DequantizeI4Node, TheGraphRefusesWhatItCannotDecode) {
    /* Each of these is a graph the caller could hand in and each has to be
     * answered, not tolerated: the length rule lives here because an array
     * carries no length, so the body cannot make it.
     *
     * 下面每一条都是调用方可能递进来的图，每一条都必须被回答而不是被容忍：长度规则
     * 在这里，因为数组不带长度，体做不了这件事。
     */
    Decode wrong_operands;
    EXPECT_FALSE(wrong_operands.build(/*operand_count=*/1U)) << "one operand: no scales";

    Decode wrong_payload;
    EXPECT_FALSE(wrong_payload.build(/*operand_count=*/2U, INFR_DTYPE_F32)) << "an f32 payload is not packed weights";

    Decode wrong_table;
    EXPECT_FALSE(wrong_table.build(/*operand_count=*/2U, INFR_DTYPE_I8, /*table_entries=*/3U))
        << "8 values do not divide into 3 groups";

    Decode wrong_packing;
    EXPECT_FALSE(wrong_packing.build(/*operand_count=*/2U, INFR_DTYPE_I8, kGroups,
                                     /*packed_bytes=*/3U))
        << "6 bytes of nibbles are not 8 values";
}
