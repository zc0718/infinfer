// Conan::ImportStart
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_lut.cpp
 *
 * @brief [en] The `lut` node: `y[i] = table[x[i]]`, with the table arriving as
 * an ordinary int8 slot.
 * @brief [zh] `lut` 节点：`y[i] = table[x[i]]`，而表就是一个普通的 int8 槽。
 * @note [en] The table and the expectation both come from
 * `.github/project/qa/prep/emit_lut_table.py`, which quantises `tanh` over the
 * int8 domain the way a calibator would. The fixture covers **every** byte of
 * the domain, so the two mistakes this operator invites cannot survive it: a
 * table off by one entry, and an index read as signed (which agrees on the
 * upper half and disagrees on the lower one). The expectation is computed in the
 * generator by indexing with the **unsigned** byte, i.e. the convention the
 * kernel documents, rather than by asking the kernel what it thinks.
 * @note [zh] 表与期望值都来自 `.github/project/qa/prep/emit_lut_table.py`，它按标定的做法把
 * `tanh` 在 int8 定义域上量化。夹具覆盖定义域的**每一个**字节，于是这个算子最容易犯的两个错都活
 * 不下来：表错开一项，以及把下标按有符号读（那样上半段相符、下半段不符）。期望值由生成器按
 * **无符号**字节索引算出，也就是内核写下的约定，而不是去问内核它怎么想的。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kTableEntries = 256U;
constexpr std::uint32_t kElements = 256U;

std::vector<std::int8_t> load(const char* name) {
    const std::string path = std::string(RESOURCES_PATH) + "/kat/lut/" + name;
    std::ifstream in(path, std::ios::binary);
    EXPECT_TRUE(in.good()) << path;
    std::vector<std::int8_t> bytes(kElements, 0);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    EXPECT_EQ(static_cast<std::streamsize>(bytes.size()), in.gcount()) << path;
    return bytes;
}

/* One node, three slots: the activation, the table, the answer. Nothing else is
 * declared, because nothing else is involved -- the count comes from the slot.
 *
 * 一个节点、三个槽：激活、表、答案。别的什么也不声明，因为没有别的东西参与——数目来自槽。 */
struct Lut {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(4096U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[3]{};
    std::uint32_t inputs[2] = {0U, 1U};
    std::uint32_t outputs[1] = {2U};
    infr_graph_node node{};
    infr_graph graph{};

    bool build(std::uint32_t table_entries = kTableEntries, infr_dtype table_dtype = INFR_DTYPE_I8,
               std::uint32_t operand_count = 2U, std::uint32_t output_elements = kElements) {
        const std::uint32_t element_dims[1] = {kElements};
        infr_shape element_shape{};
        if (infr_shape_init(&element_shape, 1U, element_dims) != INFR_OK) {
            return false;
        }
        const std::uint32_t table_dims[1] = {table_entries};
        infr_shape table_shape{};
        if (infr_shape_init(&table_shape, 1U, table_dims) != INFR_OK) {
            return false;
        }
        for (std::uint32_t s = 0U; s < 3U; ++s) {
            slots[s].dtype = INFR_DTYPE_I8;
            slots[s].elem_count = kElements;
            slots[s].shape = element_shape;
            /* An integer slot without a quantisation record is refused by init, because every
             * kernel that reads one needs a scale. The table's record is not used by `lut` -- the
             * bytes it holds are already quantised -- but saying so is the slot's job, not the
             * body's.
             *
             * 没有量化记录的整数槽会被 init 拒绝，因为每个读它的内核都需要 scale。`lut` 不用表的
             * 那条记录——表里的字节已经是量化过的——但说明这件事是槽的责任，不是体的。 */
            slots[s].quant.kind = INFR_QUANT_PER_TENSOR;
            slots[s].quant.scale = 1.0F / 127.0F;
            slots[s].quant.zero_point = 0;
        }
        slots[1].elem_count = table_entries;
        slots[1].shape = table_shape;
        slots[1].dtype = table_dtype;
        slots[2].elem_count = output_elements;
        node.op = "lut";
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

TEST(LutKernel, MatchesTheGeneratedTable) {
    const std::vector<std::int8_t> table = load("table.i8");
    const std::vector<std::int8_t> input = load("input.i8");
    const std::vector<std::int8_t> expect = load("expect.i8");

    /* The scalar bodies are what the graph dispatches to; a graph whose registry is empty answers
     * UNSUPPORTED for every node, which is a property of the test and not of the operator.
     *
     * 图派发到的就是标量体；注册表为空的图对每个节点都答 UNSUPPORTED，而那是测试的性质、不是算子的。 */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    Lut harness;
    ASSERT_TRUE(harness.build());
    std::memcpy(infr_graph_slot_data(&harness.graph, 1U), table.data(), table.size());
    std::memcpy(infr_graph_slot_data(&harness.graph, 0U), input.data(), input.size());
    ASSERT_EQ(INFR_OK, infr_graph_forward(&harness.graph));

    /* Bitwise over all 256 elements: a byte either is the table's answer or it
     * is not, so there is no tolerance to choose.
     *
     * 全部 256 个元素逐位比较：一个字节要么是表给的答案、要么不是，没有容差可选。 */
    const auto* produced = static_cast<const std::int8_t*>(infr_graph_slot_data(&harness.graph, 2U));
    EXPECT_EQ(0, std::memcmp(produced, expect.data(), expect.size()));

    /* And the table itself is untouched: a lookup reads, it does not calibrate.
     *
     * 而表本身没被碰过：查表是读，不是标定。 */
    const auto* carried = static_cast<const std::int8_t*>(infr_graph_slot_data(&harness.graph, 1U));
    EXPECT_EQ(0, std::memcmp(carried, table.data(), table.size()));
}

TEST(LutKernel, TheIndexIsUnsigned) {
    /* The mistake this pins: reading the index as `int8_t`. The fixture's first
     * byte is -128, which as a signed index is outside every table and as an
     * unsigned one is entry 128 -- so the two spellings disagree at the very
     * first element, and a table indexed backwards shows it there.
     *
     * 这里钉住的错法：把下标按 `int8_t` 读。夹具的第一个字节是 -128，作为有符号下标在任何表之外、
     * 作为无符号下标是第 128 项——于是两种写法在第一个元素上就不一致，反向索引的表在那里就露出来。 */
    const std::vector<std::int8_t> table = load("table.i8");
    const std::vector<std::int8_t> expect = load("expect.i8");

    /* The scalar bodies are what the graph dispatches to; a graph whose registry is empty answers
     * UNSUPPORTED for every node, which is a property of the test and not of the operator.
     *
     * 图派发到的就是标量体；注册表为空的图对每个节点都答 UNSUPPORTED，而那是测试的性质、不是算子的。 */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    Lut harness;
    ASSERT_TRUE(harness.build());
    std::memcpy(infr_graph_slot_data(&harness.graph, 1U), table.data(), table.size());
    auto* input = static_cast<std::int8_t*>(infr_graph_slot_data(&harness.graph, 0U));
    for (std::uint32_t i = 0U; i < kElements; ++i) {
        input[i] = static_cast<std::int8_t>(static_cast<int>(i) - 128);
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&harness.graph));

    const auto* produced = static_cast<const std::int8_t*>(infr_graph_slot_data(&harness.graph, 2U));
    for (std::uint32_t i = 0U; i < kElements; ++i) {
        EXPECT_EQ(expect[i], produced[i]) << "unsigned byte " << i;
    }
    /* The first element is the one that names the difference, so it is asserted
     * separately: -128 must reach entry 128, not entry 0.
     *
     * 第一个元素就是点名差别的那一个，所以单独断言：-128 必须到第 128 项，而不是第 0 项。 */
    EXPECT_EQ(table[128], produced[0]);
}

TEST(LutKernel, TheBodyRefusesWhatItCannotRead) {
    /* Called through the registry, the way the graph calls it: the body's own guard is the last
     * line of defence for a caller that reaches a kernel directly, so it is exercised rather than
     * assumed.
     *
     * 按图调用它的方式经注册表调用：体自己的守卫是直接够到内核的调用方的最后一道防线，所以它被
     * 走一遍，而不是被假定。
     */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
    const infr_kernel_desc* row = infr_kernel_find("lut", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row);

    std::int8_t input[4] = {0, 1, -1, 127};
    std::int8_t table[256] = {};
    std::int8_t out[4] = {};
    const void* no_table[2] = {input, nullptr};
    const void* no_input[2] = {nullptr, table};
    void* outputs[1] = {out};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(no_table, outputs, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(no_input, outputs, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(nullptr, outputs, 4U, nullptr));
}

TEST(LutKernel, ATablesSizeIsTheDtypes) {
    /* 512 entries is not "a bigger table", it is something else in a slot: the
     * kernel would use the first 256 and never mention the rest.
     *
     * 512 项不是"更大的表"，而是槽里装了别的东西：内核只会用前 256 项，剩下的永远不会被提到。 */
    Lut too_long;
    EXPECT_FALSE(too_long.build(512U));
    Lut too_short;
    EXPECT_FALSE(too_short.build(255U));

    /* And a fp32 table is a different operator, not a table the body can read.
     *
     * 而 fp32 的表是另一个算子，不是这个体能读的表。 */
    Lut wrong_dtype;
    EXPECT_FALSE(wrong_dtype.build(kTableEntries, INFR_DTYPE_F32));

    /* One operand means there is no table at all.
     *
     * 一个操作数意味着根本没有表。 */
    Lut one_operand;
    EXPECT_FALSE(one_operand.build(kTableEntries, INFR_DTYPE_I8, 1U));

    /* And a lookup cannot change how many elements it produces: the answer is one byte per input
     * byte, so an output slot of another size is a graph that disagrees with itself.
     *
     * 而查表不能改变它产出的元素个数：答案是每个输入字节一个字节，所以尺寸不同的输出槽就是一张
     * 自相矛盾的图。 */
    Lut short_output;
    EXPECT_FALSE(short_output.build(kTableEntries, INFR_DTYPE_I8, 2U, kElements / 2U));
}
