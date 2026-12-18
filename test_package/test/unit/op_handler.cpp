// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file op_handler.cpp
 * @brief [en] H-02.2 registered operator handlers: hooks, scratch and lifecycle.
 * @brief [zh] H-02.2 已注册算子处理器：钩子、scratch 与生命周期。
 * @note [en] These cases pin the public handler contract independently of the
 *            built-in executor branches: a registered op is validated/planned
 *            before allocation, receives per-call workspace scratch, executes
 *            without a new hand-written dispatch arm, and returns a named
 *            refusal once its registration is removed.
 * @note [zh] 这些用例独立于内置执行分支钉住公开处理器契约：已注册算子在分配前校验/规划、
 *            获得每次调用工作区 scratch、无需新写手写分发分支即可执行，并在注销后返回具名拒绝。
 * @since 0.1.0
 */

namespace {

struct probe_params {
    float addend;
};

int g_validate_calls = 0;
int g_deduce_calls = 0;
int g_plan_calls = 0;
int g_scratch_calls = 0;
int g_execute_calls = 0;
bool g_scratch_was_non_null = false;
infr_status g_validate_result = INFR_OK;
std::uint32_t g_scratch_bytes = 8U;

void reset_probe() {
    g_validate_calls = 0;
    g_deduce_calls = 0;
    g_plan_calls = 0;
    g_scratch_calls = 0;
    g_execute_calls = 0;
    g_scratch_was_non_null = false;
    g_validate_result = INFR_OK;
    g_scratch_bytes = 8U;
}

infr_status probe_validate(const infr_graph_slot* slots, std::uint32_t slot_count, const infr_graph_node* node,
                           const char** why) {
    ++g_validate_calls;
    if (node == nullptr || node->inputs == nullptr || node->outputs == nullptr) {
        if (why != nullptr) {
            *why = "probe node is missing slot lists";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (node->params == nullptr) {
        if (why != nullptr) {
            *why = "probe params are missing";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (slot_count < 2U || node->inputs[0] >= slot_count || node->outputs[0] >= slot_count) {
        if (why != nullptr) {
            *why = "probe slot index is out of range";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (slots[node->inputs[0]].elem_count != slots[node->outputs[0]].elem_count) {
        if (why != nullptr) {
            *why = "probe input/output extents differ";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return g_validate_result;
}

infr_status probe_deduce(const infr_graph_slot* slots, std::uint32_t slot_count, const infr_graph_node* node,
                         const char** why) {
    (void)slots;
    (void)slot_count;
    (void)node;
    (void)why;
    ++g_deduce_calls;
    return INFR_OK;
}

infr_status probe_plan(const infr_graph_slot* slots, std::uint32_t slot_count, const infr_graph_node* node,
                       const char** why) {
    (void)slots;
    (void)slot_count;
    (void)node;
    (void)why;
    ++g_plan_calls;
    return INFR_OK;
}

infr_status probe_scratch(const infr_graph_slot* slots, std::uint32_t slot_count, const infr_graph_node* node,
                          std::uint32_t* bytes, const char** why) {
    (void)slots;
    (void)slot_count;
    (void)node;
    (void)why;
    ++g_scratch_calls;
    *bytes = g_scratch_bytes;
    return INFR_OK;
}

infr_status probe_execute(infr_graph* graph, const infr_graph_node* node, void* scratch, std::uint32_t scratch_bytes,
                          const char** why) {
    ++g_execute_calls;
    if (node == nullptr || node->params == nullptr) {
        if (why != nullptr) {
            *why = "probe params are missing at execute";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (scratch_bytes > 0U && scratch == nullptr) {
        if (why != nullptr) {
            *why = "probe scratch is null";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    g_scratch_was_non_null = scratch != nullptr && scratch_bytes >= 4U;
    const auto* params = static_cast<const probe_params*>(node->params);
    const auto* input = static_cast<const float*>(infr_graph_slot_data(graph, node->inputs[0]));
    auto* output = static_cast<float*>(infr_graph_slot_data(graph, node->outputs[0]));
    if (input == nullptr || output == nullptr) {
        if (why != nullptr) {
            *why = "probe slot data is null";
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::uint32_t count = graph->slots[node->inputs[0]].elem_count;
    for (std::uint32_t i = 0U; i < count; ++i) {
        output[i] = input[i] + params->addend;
    }
    return INFR_OK;
}

infr_status probe_execute_alt(infr_graph* graph, const infr_graph_node* node, void* scratch, std::uint32_t scratch_bytes,
                              const char** why) {
    return probe_execute(graph, node, scratch, scratch_bytes, why);
}

infr_op_handler probe_handler() {
    infr_op_handler handler{};
    handler.struct_size = sizeof(infr_op_handler);
    handler.version = INFR_OP_HANDLER_VERSION;
    handler.name = "probe_op";
    handler.arity_min = 1U;
    handler.arity = 1U;
    handler.outputs = 1U;
    handler.validate = probe_validate;
    handler.deduce = probe_deduce;
    handler.scratch = probe_scratch;
    handler.plan = probe_plan;
    handler.execute = probe_execute;
    return handler;
}

struct probe_graph {
    infr_graph_slot slots[2]{};
    std::uint32_t inputs[1] = {0U};
    std::uint32_t outputs[1] = {1U};
    infr_graph_node node{};
    alignas(std::max_align_t) unsigned char storage[4096]{};
    infr_workspace workspace{};
    infr_graph graph{};
};

void init_probe_graph(probe_graph *fixture, probe_params *params) {
    const std::uint32_t dims[1] = {2U};
    for (infr_graph_slot &slot : fixture->slots) {
        (void)infr_shape_init(&slot.shape, 1U, dims);
        slot.elem_count = 2U;
        slot.dtype = INFR_DTYPE_F32;
    }
    fixture->node.op = "probe_op";
    fixture->node.inputs = fixture->inputs;
    fixture->node.input_count = 1U;
    fixture->node.outputs = fixture->outputs;
    fixture->node.output_count = 1U;
    fixture->node.params = params;
    (void)infr_workspace_init(&fixture->workspace, fixture->storage, sizeof(fixture->storage));
}

} // namespace

TEST(OpHandler, RegisteredHandlerRunsHooksAndUsesScratch) {
    reset_probe();
    infr_op_handler handler = probe_handler();
    const char *why = nullptr;
    ASSERT_EQ(INFR_OK, infr_op_handler_register(&handler, &why));
    EXPECT_EQ(nullptr, why);

    probe_graph fixture;
    probe_params params{1.5F};
    init_probe_graph(&fixture, &params);
    ASSERT_EQ(INFR_OK, infr_graph_init(&fixture.graph, INFR_GRAPH_EVAL, fixture.slots, 2U, &fixture.node, 1U,
                                       &fixture.workspace, nullptr, nullptr));
    EXPECT_EQ(1, g_validate_calls);
    EXPECT_EQ(1, g_deduce_calls);
    EXPECT_EQ(1, g_plan_calls);
    EXPECT_EQ(0, g_scratch_calls);
    EXPECT_EQ(0, g_execute_calls);

    auto* input = static_cast<float*>(infr_graph_slot_data(&fixture.graph, 0U));
    ASSERT_NE(nullptr, input);
    input[0] = 2.0F;
    input[1] = 4.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&fixture.graph));
    EXPECT_EQ(1, g_scratch_calls);
    EXPECT_EQ(1, g_execute_calls);
    EXPECT_TRUE(g_scratch_was_non_null);
    const auto* output = static_cast<const float*>(infr_graph_slot_data(&fixture.graph, 1U));
    ASSERT_NE(nullptr, output);
    EXPECT_FLOAT_EQ(3.5F, output[0]);
    EXPECT_FLOAT_EQ(5.5F, output[1]);

    EXPECT_EQ(INFR_OK, infr_op_handler_unregister("probe_op"));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&fixture.graph, INFR_GRAPH_EVAL, fixture.slots, 2U, &fixture.node, 1U,
                              &fixture.workspace, nullptr, nullptr));
}

TEST(OpHandler, ConflictingRegistrationAndBadDescriptorsAreRefused) {
    reset_probe();
    infr_op_handler handler = probe_handler();
    const char *why = nullptr;
    ASSERT_EQ(INFR_OK, infr_op_handler_register(&handler, &why));
    ASSERT_EQ(INFR_OK, infr_op_handler_register(&handler, &why));

    infr_op_handler conflict = handler;
    conflict.execute = probe_execute_alt;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_handler_register(&conflict, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_NE(nullptr, std::strstr(why, "conflicting"));

    infr_op_handler bad = handler;
    bad.struct_size = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_handler_register(&bad, &why));
    bad = handler;
    bad.version = INFR_OP_HANDLER_VERSION + 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_handler_register(&bad, &why));
    bad = handler;
    bad.execute = nullptr;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_handler_register(&bad, &why));
    bad = handler;
    bad.outputs = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_handler_register(&bad, &why));
    bad = handler;
    bad.arity_min = 2U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_handler_register(&bad, &why));
    bad = handler;
    const std::string long_name(48U, 'x');
    bad.name = long_name.c_str();
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_handler_register(&bad, &why));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_handler_register(nullptr, &why));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_handler_unregister(nullptr));
    EXPECT_EQ(INFR_OK, infr_op_handler_unregister("probe_op"));
    EXPECT_EQ(INFR_OK, infr_op_handler_unregister("probe_op"));
}

TEST(OpHandler, ValidateRejectsBeforeAllocationAndBadArityIsUnsupported) {
    reset_probe();
    infr_op_handler handler = probe_handler();
    const char *why = nullptr;
    ASSERT_EQ(INFR_OK, infr_op_handler_register(&handler, &why));

    probe_graph fixture;
    probe_params params{1.0F};
    init_probe_graph(&fixture, &params);
    fixture.node.params = nullptr;
    ASSERT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&fixture.graph, INFR_GRAPH_EVAL, fixture.slots, 2U, &fixture.node, 1U,
                              &fixture.workspace, nullptr, nullptr));
    EXPECT_EQ(1, g_validate_calls);
    EXPECT_EQ(0, g_deduce_calls);
    EXPECT_EQ(0, g_plan_calls);
    EXPECT_EQ(0U, infr_workspace_used(&fixture.workspace));

    probe_graph bad_arity;
    init_probe_graph(&bad_arity, &params);
    std::uint32_t two_inputs[2] = {0U, 1U};
    bad_arity.node.inputs = two_inputs;
    bad_arity.node.input_count = 2U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&bad_arity.graph, INFR_GRAPH_EVAL, bad_arity.slots, 2U, &bad_arity.node, 1U,
                              &bad_arity.workspace, nullptr, nullptr));
    EXPECT_EQ(INFR_OK, infr_op_handler_unregister("probe_op"));
}

TEST(OpHandler, ScratchAllocationFailureAndUnregisterAfterInitAreRefused) {
    reset_probe();
    infr_op_handler handler = probe_handler();
    const char *why = nullptr;
    ASSERT_EQ(INFR_OK, infr_op_handler_register(&handler, &why));

    probe_graph fixture;
    probe_params params{0.0F};
    init_probe_graph(&fixture, &params);
    ASSERT_EQ(INFR_OK, infr_graph_init(&fixture.graph, INFR_GRAPH_EVAL, fixture.slots, 2U, &fixture.node, 1U,
                                       &fixture.workspace, nullptr, nullptr));
    g_scratch_bytes = 8192U;
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_graph_forward(&fixture.graph));
    EXPECT_EQ(1, g_scratch_calls);
    EXPECT_EQ(0, g_execute_calls);

    g_scratch_bytes = 8U;
    ASSERT_EQ(INFR_OK, infr_op_handler_unregister("probe_op"));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_forward(&fixture.graph));
}
