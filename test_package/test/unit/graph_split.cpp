// Conan::ImportStart
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_split.cpp
 *
 * @brief [en] `split` produces two equal halves along one axis, and the second row in the op table
 * that writes more than one slot.
 *
 * The shape it exists for is YOLOv8's C2f block: half the channel axis, concatenate the halves back
 * with a conv in between. Two outputs and not N because `outputs` is a cell in the op table, so an
 * operator's answer width is fixed there -- a variable count would be a different data structure,
 * not a different row.
 *
 * What this file holds down: that the halves are the halves (split on the channel axis, where the
 * runs are interleaved, and on a spatial axis, where they are contiguous), and that a graph whose
 * halves do not match the record is refused before it runs rather than copying out of bounds.
 *
 * @brief [zh] `split` 沿一条轴切成两个相等的半，也是算子表里第二个写多个槽的行。
 *
 * 它存在的形状是 YOLOv8 的 C2f 块：通道轴减半，两半之间夹一层卷积再拼回去。两个输出而不是 N 个，
 * 因为 `outputs` 是算子表里的一格，一个算子的答案宽度钉在那里——可变的个数是另一种数据结构，
 * 而不是另一行。
 *
 * 本文件按住的是：两半确实是那两半（按通道轴切时段是交错的，按空间轴切时是连续的），以及两半与
 * 记录不符的图会在运行**之前**被拒，而不是越界拷贝。
 */

namespace {

/*!
 * @brief [en] One graph: `y0, y1 = split(x)` along `axis`, with everything sized by the caller.
 * @brief [zh] 一张图：`y0, y1 = split(x)`，沿 `axis` 切，尺寸由调用方给。
 */
struct Harness {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(8192U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[3]{};
    infr_split_params params{};
    std::uint32_t inputs[1] = {0U};
    std::uint32_t outputs[2] = {1U, 2U};
    infr_graph_node node{};
    infr_graph graph{};

    bool build(std::uint32_t axis, bool honest_halves = true) {
        for (auto& slot : slots) {
            slot.dtype = INFR_DTYPE_F32;
            slot.shape.rank = 4;
        }
        const std::uint32_t dims[4] = {1U, 2U, 2U, 4U};
        std::uint32_t elements = 1U;
        for (std::uint32_t a = 0U; a < 4U; ++a) {
            slots[0].shape.dims[a] = dims[a];
            elements *= dims[a];
        }
        slots[0].shape.elem_count = elements;
        slots[0].elem_count = elements;
        for (std::uint32_t half = 0U; half < 2U; ++half) {
            std::uint32_t part = 1U;
            for (std::uint32_t a = 0U; a < 4U; ++a) {
                const std::uint32_t want = a == axis ? dims[a] / 2U : dims[a];
                /* The dishonest variant gives one half the wrong extent, which is what the init
                 * check has to refuse.
                 *
                 * 不诚实的变体给其中一半一个错误的长度，那正是 init 检查必须拒绝的。 */
                slots[1U + half].shape.dims[a] = (a == axis && !honest_halves) ? dims[a] : want;
                part *= slots[1U + half].shape.dims[a];
            }
            slots[1U + half].shape.elem_count = part;
            slots[1U + half].elem_count = part;
        }
        params.axis = axis;
        node.op = "split";
        node.params = &params;
        node.inputs = inputs;
        node.input_count = 1U;
        node.outputs = outputs;
        node.output_count = 2U;
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return false;
        }
        return infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace, nullptr,
                               nullptr) == INFR_OK;
    }

    float* whole() const { return static_cast<float*>(infr_graph_slot_data(&graph, 0U)); }
    float* half(std::uint32_t which) const {
        return static_cast<float*>(infr_graph_slot_data(&graph, 1U + which));
    }
};

} // namespace

TEST(GraphSplit, HalvingTheChannelAxisGivesTheEvenAndOddChannels) {
    Harness h;
    ASSERT_TRUE(h.build(3U));
    /* The source is `[1][2][2][4]`, value = channel index, so half 0 must read 0,1 and half 1 must
     * read 2,3 -- interleaved runs of one element, which is the case a "copy each half once" would
     * get wrong.
     *
     * 源是 `[1][2][2][4]`、值取通道下标，于是半 0 必须读到 0、1，半 1 必须读到 2、3——长度为一的
     * 交错段，正是"每半拷一次"会写错的那种情形。 */
    for (std::uint32_t pixel = 0U; pixel < 4U; ++pixel) {
        for (std::uint32_t c = 0U; c < 4U; ++c) {
            h.whole()[pixel * 4U + c] = static_cast<float>(c);
        }
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&h.graph));
    for (std::uint32_t pixel = 0U; pixel < 4U; ++pixel) {
        EXPECT_FLOAT_EQ(0.0F, h.half(0U)[pixel * 2U + 0U]);
        EXPECT_FLOAT_EQ(1.0F, h.half(0U)[pixel * 2U + 1U]);
        EXPECT_FLOAT_EQ(2.0F, h.half(1U)[pixel * 2U + 0U]);
        EXPECT_FLOAT_EQ(3.0F, h.half(1U)[pixel * 2U + 1U]);
    }
}

TEST(GraphSplit, HalvingASpatialAxisGivesTwoContiguousRuns) {
    Harness h;
    ASSERT_TRUE(h.build(1U));
    for (std::uint32_t i = 0U; i < 16U; ++i) {
        h.whole()[i] = static_cast<float>(i);
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&h.graph));
    /* Height 2 halved is two rows of eight elements: 0..7 and 8..15.
     * 高度 2 减半就是两行八元素：0..7 与 8..15。 */
    for (std::uint32_t i = 0U; i < 8U; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(i), h.half(0U)[i]);
        EXPECT_FLOAT_EQ(static_cast<float>(8U + i), h.half(1U)[i]);
    }
}

TEST(GraphSplit, ANodeWhoseHalvesDoNotMatchTheRecordIsRefusedBeforeItRuns) {
    Harness h;
    /* The init check exists so that a blob whose two output slots disagree with the record is a
     * build-time refusal rather than a copy that walks off the end of a buffer.
     *
     * init 检查存在的理由：两个输出槽与记录不符的 blob 应该在建图时被拒，而不是变成一次走出缓冲
     * 末尾的拷贝。 */
    EXPECT_FALSE(h.build(1U, /*honest_halves=*/false));
}
