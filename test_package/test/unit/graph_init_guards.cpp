// Conan::ImportStart
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_init_guards.cpp
 *
 * @brief [en] The refusals `infr_graph_init` makes **before** it allocates, each one asked for on
 * purpose.
 *
 * Every one of these is a `return INFR_ERR_*` on a condition a caller can trip by mistake: an empty
 * slot table, an empty node table, a mode nobody defined, EVAL without a workspace, a slot with no
 * elements, a node reading a slot that is not there, and an operator the table does not have. They
 * were unreachable from the tests -- the coverage report counted every one of them as unexecuted --
 * and a guard nothing executes is a guard nobody knows the answer of: the code says
 * `INVALID_ARGUMENT` and the next person changes it to `UNSUPPORTED` without a red line anywhere.
 *
 * @brief [zh] `infr_graph_init` 在**分配之前**做的那些拒绝，每一条都是被点名要求的。
 *
 * 每一条都是一个调用方能踩到的 `return INFR_ERR_*`：空槽表、空节点表、一个没人定义过的模式、没有
 * workspace 的 EVAL、没有元素的槽、读一个不存在的槽的节点，以及算子表里没有的算子。它们此前从测试
 * 里**不可达**——覆盖率报告把每一条都记成未执行——而一条没人执行过的守卫，是没人知道答案的守卫：
 * 代码写着 `INVALID_ARGUMENT`，下一个人把它改成 `UNSUPPORTED` 也不会在任何地方亮红灯。
 *
 * @note [en] The i16 case is not a refusal: it exists because `element_bytes` has an arm for it and
 *            no test ever asked for one, so the two-byte slot width was a claim with no reading. It
 *            asserts the number rather than "it worked" -- a slot of four i16 elements must take
 *            eight bytes of workspace, which is the only thing that can tell 2 apart from 4.
 * @note [zh] i16 那一条不是拒绝：它存在是因为 `element_bytes` 有一支专门处理它、而从来没有测试要过
 *           一个 i16 槽，于是"两字节宽"是一个没有读数的声明。它断言的是**那个数**而不是"跑通了"
 *           ——四个 i16 元素的槽必须吃掉八字节工作区，这是唯一能把 2 和 4 分开的东西。
 * @since 0.1.0
 */

namespace {

/* A workspace big enough for every fixture here, so a refusal cannot come from running out of room.
 *
 * 一个足够所有夹具使用的工作区，于是拒绝不可能来自空间不足。 */
constexpr std::size_t kStorageBytes = 4096U;

/* One slot holding `elements` floats, shaped `[1, elements]`, which is what a declaration node
 * needs to name.
 *
 * 一个装 `elements` 个 float 的槽，形状 `[1, elements]`——声明节点点名它需要的就是这个。 */
infr_graph_slot make_slot(std::uint32_t elements, infr_dtype dtype) {
    infr_graph_slot slot{};
    slot.elem_count = elements;
    slot.dtype = dtype;
    slot.shape.rank = 2U;
    slot.shape.dims[0] = 1U;
    slot.shape.dims[1] = elements;
    return slot;
}

/* The declaration pair every graph needs: `input` names slot 0, `output` names the last one. They
 * are records rather than kernels, so they are exempt from the operator checks the guards below
 * make -- which is exactly why the fixtures need them.
 *
 * 每张图都要的声明对：`input` 点 0 号槽、`output` 点最后一个。它们是记录而不是内核，所以下面那些
 * 守卫的算子检查对它们免检——正因为如此，夹具才需要它们。 */
struct Declaration {
    infr_graph_node input{};
    infr_graph_node output{};
    std::uint32_t input_slots[1] = {0U};
    std::uint32_t output_slots[1] = {1U};

    Declaration() {
        input.op = "input";
        input.inputs = input_slots;
        input.input_count = 0U;
        input.outputs = input_slots;
        input.output_count = 1U;
        output.op = "output";
        output.inputs = output_slots;
        output.input_count = 1U;
        output.outputs = output_slots;
        output.output_count = 0U;
    }
};

TEST(GraphInitGuards, RefusesAnEmptySlotTable) {
    std::vector<std::uint8_t> storage(kStorageBytes, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(infr_workspace_init(&workspace, storage.data(), storage.size()), INFR_OK);
    infr_graph_slot slots[2] = {};
    Declaration declaration;
    infr_graph_node nodes[2] = {declaration.input, declaration.output};
    infr_graph graph{};
    EXPECT_EQ(infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 0U, nodes, 2U, &workspace, nullptr, nullptr),
              INFR_ERR_INVALID_ARGUMENT);
}

TEST(GraphInitGuards, RefusesAnEmptyNodeTable) {
    std::vector<std::uint8_t> storage(kStorageBytes, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(infr_workspace_init(&workspace, storage.data(), storage.size()), INFR_OK);
    infr_graph_slot slots[2] = {make_slot(4U, INFR_DTYPE_F32), make_slot(4U, INFR_DTYPE_F32)};
    infr_graph_node nodes[1] = {};
    infr_graph graph{};
    EXPECT_EQ(infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 0U, &workspace, nullptr, nullptr),
              INFR_ERR_INVALID_ARGUMENT);
}

TEST(GraphInitGuards, RefusesAModeItDoesNotDefine) {
    std::vector<std::uint8_t> storage(kStorageBytes, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(infr_workspace_init(&workspace, storage.data(), storage.size()), INFR_OK);
    infr_graph_slot slots[2] = {make_slot(4U, INFR_DTYPE_F32), make_slot(4U, INFR_DTYPE_F32)};
    Declaration declaration;
    infr_graph_node nodes[2] = {declaration.input, declaration.output};
    infr_graph graph{};
    const auto unknown = static_cast<infr_graph_mode>(7);
    EXPECT_EQ(infr_graph_init(&graph, unknown, slots, 2U, nodes, 2U, &workspace, nullptr, nullptr),
              INFR_ERR_INVALID_ARGUMENT);
}

TEST(GraphInitGuards, RefusesEvalWithoutAWorkspace) {
    infr_graph_slot slots[2] = {make_slot(4U, INFR_DTYPE_F32), make_slot(4U, INFR_DTYPE_F32)};
    Declaration declaration;
    infr_graph_node nodes[2] = {declaration.input, declaration.output};
    infr_graph graph{};
    EXPECT_EQ(infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, nullptr, nullptr, nullptr),
              INFR_ERR_INVALID_ARGUMENT);
}

TEST(GraphInitGuards, RefusesASlotWithNoElements) {
    std::vector<std::uint8_t> storage(kStorageBytes, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(infr_workspace_init(&workspace, storage.data(), storage.size()), INFR_OK);
    infr_graph_slot empty = make_slot(4U, INFR_DTYPE_F32);
    empty.elem_count = 0U;
    empty.shape.dims[1] = 0U;
    infr_graph_slot slots[2] = {empty, make_slot(4U, INFR_DTYPE_F32)};
    Declaration declaration;
    infr_graph_node nodes[2] = {declaration.input, declaration.output};
    infr_graph graph{};
    EXPECT_EQ(infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace, nullptr, nullptr),
              INFR_ERR_INVALID_ARGUMENT);
}

TEST(GraphInitGuards, SizesAnI16SlotWithTwoBytes) {
    std::vector<std::uint8_t> storage(kStorageBytes, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(infr_workspace_init(&workspace, storage.data(), storage.size()), INFR_OK);
    infr_graph_slot slots[2] = {make_slot(4U, INFR_DTYPE_I16), make_slot(4U, INFR_DTYPE_I16)};
    Declaration declaration;
    infr_graph_node nodes[2] = {declaration.input, declaration.output};
    infr_graph graph{};
    const infr_status status =
        infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace, nullptr, nullptr);
    ASSERT_EQ(status, INFR_OK);
    /* Two slots of four elements, two bytes each: `element_bytes` has to answer 2 and not 4, and a
     * workspace that took 32 bytes here would be the same graph wearing float widths.
     *
     * 两个四元素的槽、每元素两字节：`element_bytes` 必须答 2 而不是 4，而这里吃掉 32 字节的工作区
     * 就是同一个图穿着 float 的宽度。 */
    EXPECT_EQ(infr_workspace_used(&workspace), 16U);
}

TEST(GraphInitGuards, RefusesANodeReadingASlotThatIsNotThere) {
    std::vector<std::uint8_t> storage(kStorageBytes, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(infr_workspace_init(&workspace, storage.data(), storage.size()), INFR_OK);
    infr_graph_slot slots[2] = {make_slot(4U, INFR_DTYPE_F32), make_slot(4U, INFR_DTYPE_F32)};
    Declaration declaration;
    std::uint32_t add_inputs[2] = {0U, 99U};
    std::uint32_t add_outputs[1] = {1U};
    infr_graph_node add{};
    add.op = "add";
    add.inputs = add_inputs;
    add.input_count = 2U;
    add.outputs = add_outputs;
    add.output_count = 1U;
    infr_graph_node nodes[3] = {declaration.input, add, declaration.output};
    infr_graph graph{};
    EXPECT_EQ(infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 3U, &workspace, nullptr, nullptr),
              INFR_ERR_INVALID_ARGUMENT);
}

TEST(GraphInitGuards, RefusesAnOperatorTheTableDoesNotHave) {
    std::vector<std::uint8_t> storage(kStorageBytes, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(infr_workspace_init(&workspace, storage.data(), storage.size()), INFR_OK);
    infr_graph_slot slots[2] = {make_slot(4U, INFR_DTYPE_F32), make_slot(4U, INFR_DTYPE_F32)};
    Declaration declaration;
    std::uint32_t mystery_inputs[1] = {0U};
    std::uint32_t mystery_outputs[1] = {1U};
    infr_graph_node mystery{};
    mystery.op = "no_such_operator";
    mystery.inputs = mystery_inputs;
    mystery.input_count = 1U;
    mystery.outputs = mystery_outputs;
    mystery.output_count = 1U;
    infr_graph_node nodes[3] = {declaration.input, mystery, declaration.output};
    infr_graph graph{};
    EXPECT_EQ(infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 3U, &workspace, nullptr, nullptr),
              INFR_ERR_UNSUPPORTED);
}

TEST(GraphInitRollback, AllocationFailureLeavesLegsAndGraphUntouched) {
    Declaration declaration;
    infr_graph_slot slots[2] = {make_slot(4U, INFR_DTYPE_F32), make_slot(4U, INFR_DTYPE_F32)};
    infr_graph_node nodes[2] = {declaration.input, declaration.output};

    std::vector<std::uint8_t> workspace_storage(16U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()), INFR_OK);
    infr_graph graph{};
    EXPECT_EQ(infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace, nullptr, nullptr),
              INFR_ERR_BUFFER_TOO_SMALL);
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
    EXPECT_EQ(0U, graph.slot_count);
    EXPECT_EQ(nullptr, graph.slots);
    EXPECT_EQ(nullptr, graph.workspace);

    std::vector<std::uint8_t> state_storage(16U, 0U);
    std::vector<std::uint8_t> activation_storage(64U, 0U);
    infr_state_region state{};
    infr_activation_region activation{};
    ASSERT_EQ(infr_state_init(&state, state_storage.data(), state_storage.size()), INFR_OK);
    ASSERT_EQ(infr_activation_init(&activation, activation_storage.data(), activation_storage.size()), INFR_OK);
    infr_graph_slot parameters[2] = {make_slot(4U, INFR_DTYPE_F32), make_slot(4U, INFR_DTYPE_F32)};
    parameters[0].is_parameter = 1U;
    parameters[1].is_parameter = 1U;
    infr_graph graph_grad{};
    EXPECT_EQ(infr_graph_init(&graph_grad, INFR_GRAPH_GRAD, parameters, 2U, nodes, 2U, nullptr, &activation,
                              &state),
              INFR_ERR_BUFFER_TOO_SMALL);
    EXPECT_EQ(0U, infr_state_used(&state));
    EXPECT_EQ(0U, infr_activation_used(&activation));
    EXPECT_EQ(0U, graph_grad.slot_count);
    EXPECT_EQ(nullptr, graph_grad.activation);
}

TEST(GraphInitGuards, RefusesUnsupportedDtypeForSevenFp32FacingOpsAtInit) {
    /* A4: these seven nodes had geometry checks without a dtype gate, so a graph with an
     * unsupported dtype reached `infr_graph_forward` before failing. The gate now belongs to
     * init, and the BF16 slot is floating so it passes the generic integer-scale rule and
     * reaches the op-specific dtype gate.
     *
     * A4：这七个节点只有几何校验、没有 dtype 门，于是不支持的 dtype 会一直走到前向才失败。
     * dtype 门现在属于 init；BF16 是浮点，能通过通用的整数 scale 规则，从而真正落到算子
     * dtype 门上。 */
    struct DtypeCase {
        const char* op;
        std::uint32_t input_count;
        std::uint32_t output_count;
    };
    const DtypeCase cases[] = {
        {"mean", 1U, 1U}, {"pad", 1U, 1U},     {"matmul", 2U, 1U}, {"rope", 3U, 1U},
        {"embedding", 2U, 1U}, {"svdf", 4U, 2U}, {"lstm_fused", 15U, 1U},
    };
    for (const DtypeCase& item : cases) {
        infr_graph_slot slots[20];
        for (auto& slot : slots) {
            slot = make_slot(1U, INFR_DTYPE_BF16);
        }
        std::uint32_t inputs[16] = {};
        std::uint32_t outputs[2] = {};
        infr_graph_node node{};
        node.op = item.op;
        node.inputs = inputs;
        node.input_count = item.input_count;
        node.outputs = outputs;
        node.output_count = item.output_count;
        unsigned char params[64] = {};
        node.params = params;
        std::uint32_t slot_count = item.input_count + item.output_count;
        for (std::uint32_t i = 0U; i < item.input_count; ++i) {
            inputs[i] = i;
        }
        for (std::uint32_t o = 0U; o < item.output_count; ++o) {
            outputs[o] = item.input_count + o;
        }
        if (item.output_count == 2U) {
            /* svdf's second output is the in-out state slot `inputs[3]`. */
            outputs[0] = 4U;
            outputs[1] = 3U;
            slot_count = 5U;
        }
        std::vector<std::uint8_t> storage(kStorageBytes, 0U);
        infr_workspace workspace{};
        ASSERT_EQ(infr_workspace_init(&workspace, storage.data(), storage.size()), INFR_OK);
        infr_graph graph{};
        EXPECT_EQ(infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, slot_count, &node, 1U, &workspace, nullptr,
                                  nullptr),
                  INFR_ERR_UNSUPPORTED)
            << item.op;
        EXPECT_EQ(0U, graph.slot_count) << item.op;
    }
}

} // namespace
