// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_builtin_refusals.cpp
 *
 * @brief [en] Invalid-geometry and invalid-configuration refusals of the
 * table-driven built-in handlers, exercised through `infr_graph_init` and
 * `infr_graph_forward`.
 * @brief [zh] 表驱动内置处理器的非法几何与非法配置拒绝，通过 `infr_graph_init`
 * 与 `infr_graph_forward` 验证。
 *
 * @note [en] The built-in handler table moved every operator out of
 * `graph_exec.cpp`; these cases keep the operator-specific refusal branches
 * reachable through the public graph contract rather than calling internal
 * callbacks. Each branch has a distinct malformed graph: dimensions of equal
 * element count, wrong dtypes, out-of-range axes and an exhausted scratch
 * workspace.
 * @note [zh] 内置处理器表把每个算子移出了
 * `graph_exec.cpp`；这些用例通过公开图契约让算子特有的拒绝
 * 分支可达，而不是直接调用内部回调。每条分支都有一张不同的畸形图：元素数相同但形状不同、错误
 * dtype、越界轴以及耗尽临时工作区。
 * @since 0.1.0
 */

namespace {

constexpr std::size_t kStorageBytes = 4096U;

infr_graph_slot make_slot(infr_dtype dtype, std::initializer_list<std::uint32_t> dims) {
    infr_graph_slot slot{};
    slot.dtype = dtype;
    slot.shape.rank = static_cast<std::uint32_t>(dims.size());
    std::uint32_t count = 1U;
    std::uint32_t index = 0U;
    std::uint32_t first = 0U;
    std::uint32_t second = 0U;
    for (const std::uint32_t dim : dims) {
        slot.shape.dims[index] = dim;
        if (index == 0U) {
            first = dim;
        } else if (index == 1U) {
            second = dim;
        }
        count *= dim;
        ++index;
    }
    slot.elem_count = count;
    slot.shape.elem_count = count;
    if (slot.shape.rank == 2U) {
        slot.rows = first;
        slot.cols = second;
    }
    return slot;
}

infr_graph_slot quantized(infr_graph_slot slot, float scale = 1.0F) {
    slot.quant.kind = INFR_QUANT_PER_TENSOR;
    slot.quant.scale = scale;
    return slot;
}

struct GraphRig {
    std::vector<std::uint8_t> storage;
    infr_workspace workspace{};
    infr_graph graph{};

    explicit GraphRig(std::size_t bytes = kStorageBytes) : storage(bytes, 0U) {}

    infr_status init(const infr_graph_slot* slots, std::uint32_t slot_count, const infr_graph_node* nodes,
                     std::uint32_t node_count, infr_state_region* state = nullptr) {
        graph = infr_graph{};
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return INFR_ERR_BUFFER_TOO_SMALL;
        }
        return infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, slot_count, nodes, node_count, &workspace, nullptr,
                               state);
    }
};

infr_graph_node make_node(const char* op, const std::uint32_t* inputs, std::uint32_t input_count,
                          const std::uint32_t* outputs, std::uint32_t output_count, const void* params = nullptr) {
    infr_graph_node node{};
    node.op = op;
    node.inputs = inputs;
    node.input_count = input_count;
    node.outputs = outputs;
    node.output_count = output_count;
    node.params = params;
    return node;
}

TEST(BuiltinHandlerRefusals, MaxPoolAndSliceRefuseMalformedGeometry) {
    {
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_F32, {1U, 4U, 4U, 1U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 2U, 2U, 1U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        infr_pool_params params{};
        params.kernel_h = 3U;
        params.kernel_w = 3U;
        params.stride_h = 0U; /* zero stride makes the window geometry invalid */
        params.stride_w = 1U;
        const infr_graph_node node = make_node("max_pool2d", inputs, 1U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 2U, &node, 1U));
    }
    {
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_F32, {2U, 3U}), make_slot(INFR_DTYPE_F32, {2U, 2U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        infr_slice_params params{};
        params.axis_count = 1U;
        params.axis[0] = 5U; /* axis is outside the rank */
        params.step[0] = 1;
        const infr_graph_node node = make_node("slice", inputs, 1U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 2U, &node, 1U));
    }
}

TEST(BuiltinHandlerRefusals, PackRefusesCountInputShapeAndOutputDimensionMismatches) {
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {2U, 2U}),
                                    make_slot(INFR_DTYPE_F32, {2U, 2U, 2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_pack_params params{};
        params.axis = 0U;
        params.values_count = 3U; /* disagrees with the two input slots */
        const infr_graph_node node = make_node("pack", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {2U, 3U}),
                                    make_slot(INFR_DTYPE_F32, {2U, 2U, 2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_pack_params params{};
        params.axis = 0U;
        params.values_count = 2U;
        const infr_graph_node node = make_node("pack", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {2U, 2U}),
                                    make_slot(INFR_DTYPE_F32, {2U, 3U, 2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_pack_params params{};
        params.axis = 0U;
        params.values_count = 2U;
        const infr_graph_node node = make_node("pack", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {2U, 2U}),
                                    make_slot(INFR_DTYPE_F32, {2U, 2U, 2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_pack_params params{};
        params.axis = 4U; /* axis is outside the part rank */
        params.values_count = 2U;
        const infr_graph_node node = make_node("pack", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
}

TEST(BuiltinHandlerRefusals, PadSplitAndReshapeRefuseTheirGeometryErrors) {
    {
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {2U, 2U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        infr_pad_params params{};
        params.rank = 3U; /* input rank is two */
        const infr_graph_node node = make_node("pad", inputs, 1U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 2U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {1U, 2U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 2U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[2] = {1U, 2U};
        infr_split_params params{};
        params.axis = 4U; /* axis is outside the rank */
        const infr_graph_node node = make_node("split", inputs, 1U, outputs, 2U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {1U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 2U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[2] = {1U, 2U};
        infr_split_params params{};
        params.axis = 0U;
        const infr_graph_node node = make_node("split", inputs, 1U, outputs, 2U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        /* This valid view has an intermediate edge (6) in the input and the output:
     * it is the case that takes the matching-edge branch of `boundaries_align`.
     */
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_F32, {2U, 3U, 4U}), make_slot(INFR_DTYPE_F32, {6U, 4U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        const infr_graph_node node = make_node("reshape", inputs, 1U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_OK, rig.init(slots, 2U, &node, 1U));
    }
    {
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_F32, {2U, 3U}), make_slot(INFR_DTYPE_F32, {6U})};
        slots[1].is_parameter = 1U;
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        const infr_graph_node node = make_node("reshape", inputs, 1U, outputs, 1U);
        std::vector<std::uint8_t> state_storage(64U, 0U);
        infr_state_region state{};
        ASSERT_EQ(INFR_OK, infr_state_init(&state, state_storage.data(), state_storage.size()));
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 2U, &node, 1U, &state));
    }
}

TEST(BuiltinHandlerRefusals, HeavyComposedOpsRefuseMismatchedShapesAndDtypes) {
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {2U, 3U}),
                                    make_slot(INFR_DTYPE_F32, {4U, 2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_concat_params params{};
        params.axis = 0U;
        params.input_count = 2U;
        const infr_graph_node node = make_node("concat", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {4U}), quantized(make_slot(INFR_DTYPE_I32, {1U})),
                                    make_slot(INFR_DTYPE_F32, {1U, 4U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_embedding_params params{};
        params.tokens = 1U;
        const infr_graph_node node = make_node("embedding", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 3U}), make_slot(INFR_DTYPE_F32, {4U, 5U}),
                                    make_slot(INFR_DTYPE_F32, {2U, 5U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_matmul_params params{};
        const infr_graph_node node = make_node("matmul", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {make_slot(INFR_DTYPE_F32, {2U, 3U}), make_slot(INFR_DTYPE_F32, {2U, 3U}),
                                    make_slot(INFR_DTYPE_F32, {3U, 2U}), make_slot(INFR_DTYPE_F32, {3U, 2U})};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        infr_rope_params params{};
        params.positions = 2U;
        const infr_graph_node node = make_node("rope", inputs, 3U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 4U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 3U}), make_slot(INFR_DTYPE_F32, {3U}),
                                    make_slot(INFR_DTYPE_F32, {6U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_rms_norm_params params{};
        params.epsilon = 1.0e-5F;
        const infr_graph_node node = make_node("rms_norm", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 3U}), make_slot(INFR_DTYPE_F32, {3U}),
                                    make_slot(INFR_DTYPE_F32, {3U, 2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_rms_norm_params params{};
        params.epsilon = 1.0e-5F;
        const infr_graph_node node = make_node("rms_norm", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 3U}), make_slot(INFR_DTYPE_F32, {3U}),
                                    make_slot(INFR_DTYPE_F32, {6U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_layer_norm_params params{};
        params.axis = 0U;
        params.epsilon = 1.0e-5F;
        const infr_graph_node node = make_node("layer_norm", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {2U, 3U}), make_slot(INFR_DTYPE_F32, {3U}),
                                    make_slot(INFR_DTYPE_F32, {3U, 2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_layer_norm_params params{};
        params.axis = 0U;
        params.epsilon = 1.0e-5F;
        const infr_graph_node node = make_node("layer_norm", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {1U, 2U, 2U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 2U, 2U}), make_slot(INFR_DTYPE_F32, {1U, 2U, 2U})};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        infr_attention_params params{};
        params.heads = 1U;
        params.scale = 1.0F;
        const infr_graph_node node = make_node("attention", inputs, 3U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 4U, &node, 1U));
    }
    {
        infr_graph_slot slots[6] = {make_slot(INFR_DTYPE_F32, {2U, 2U}),     make_slot(INFR_DTYPE_F32, {1U, 2U, 2U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 2U, 2U}), make_slot(INFR_DTYPE_F32, {1U, 2U, 2U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 2U, 2U}), make_slot(INFR_DTYPE_F32, {1U, 2U, 2U})};
        const std::uint32_t inputs[5] = {0U, 1U, 2U, 3U, 4U};
        const std::uint32_t outputs[1] = {5U};
        infr_attention_cache_params params{};
        params.heads = 1U;
        params.scale = 1.0F;
        const infr_graph_node node = make_node("attention_cache", inputs, 5U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 6U, &node, 1U));
    }
}

TEST(BuiltinHandlerRefusals, HeavyComposedOpsRefuseUnsupportedDtypes) {
    {
        infr_graph_slot slots[3] = {quantized(make_slot(INFR_DTYPE_I32, {2U, 2U})),
                                    quantized(make_slot(INFR_DTYPE_I32, {2U})),
                                    quantized(make_slot(INFR_DTYPE_I32, {2U, 2U}))};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_rms_norm_params params{};
        params.epsilon = 1.0e-5F;
        const infr_graph_node node = make_node("rms_norm", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {quantized(make_slot(INFR_DTYPE_I32, {2U, 2U})),
                                    quantized(make_slot(INFR_DTYPE_I32, {2U})),
                                    quantized(make_slot(INFR_DTYPE_I32, {2U, 2U}))};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_layer_norm_params params{};
        params.axis = 0U;
        params.epsilon = 1.0e-5F;
        const infr_graph_node node = make_node("layer_norm", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {
            quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U})), quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U})),
            quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U})), quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U}))};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        infr_attention_params params{};
        params.heads = 1U;
        params.scale = 1.0F;
        const infr_graph_node node = make_node("attention", inputs, 3U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, rig.init(slots, 4U, &node, 1U));
    }
    {
        infr_graph_slot slots[6] = {
            quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U})), quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U})),
            quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U})), quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U})),
            quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U})), quantized(make_slot(INFR_DTYPE_I32, {1U, 2U, 2U}))};
        const std::uint32_t inputs[5] = {0U, 1U, 2U, 3U, 4U};
        const std::uint32_t outputs[1] = {5U};
        infr_attention_cache_params params{};
        params.heads = 1U;
        params.scale = 1.0F;
        const infr_graph_node node = make_node("attention_cache", inputs, 5U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, rig.init(slots, 6U, &node, 1U));
    }
}

TEST(BuiltinHandlerRefusals, FourBitAndFusedFourBitValidateTheirOperands) {
    {
        infr_graph_slot slots[3] = {quantized(make_slot(INFR_DTYPE_I8, {4U})), make_slot(INFR_DTYPE_I8, {4U}),
                                    make_slot(INFR_DTYPE_F32, {8U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("dequantize_i4", inputs, 2U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {quantized(make_slot(INFR_DTYPE_I8, {4U})), make_slot(INFR_DTYPE_F32, {8U}),
                                    make_slot(INFR_DTYPE_F32, {4U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("dequantize_i4", inputs, 2U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {quantized(make_slot(INFR_DTYPE_I8, {1U})), make_slot(INFR_DTYPE_F32, {1U}),
                                    make_slot(INFR_DTYPE_I8, {1U}), make_slot(INFR_DTYPE_F32, {1U})};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        const infr_graph_node node = make_node("fc_i4", inputs, 3U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 4U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {quantized(make_slot(INFR_DTYPE_I8, {1U})), make_slot(INFR_DTYPE_F32, {1U}),
                                    make_slot(INFR_DTYPE_F32, {1U}), make_slot(INFR_DTYPE_F32, {1U})};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        const infr_graph_node node = make_node("fc_i4", inputs, 3U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 4U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {quantized(make_slot(INFR_DTYPE_I8, {1U})), make_slot(INFR_DTYPE_F32, {1U}),
                                    make_slot(INFR_DTYPE_F32, {1U}), make_slot(INFR_DTYPE_F32, {1U})};
        slots[1].rows = 1U;
        slots[1].cols = 65536U;
        slots[3].rows = 1U;
        slots[3].cols = 65536U;
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        const infr_graph_node node = make_node("fc_i4", inputs, 3U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 4U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {quantized(make_slot(INFR_DTYPE_I8, {1U})), make_slot(INFR_DTYPE_F32, {1U, 2U}),
                                    make_slot(INFR_DTYPE_F32, {1U}), make_slot(INFR_DTYPE_F32, {1U, 2U})};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        const infr_graph_node node = make_node("fc_i4", inputs, 3U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 4U, &node, 1U));
    }
}

TEST(BuiltinHandlerRefusals, KernelHandlersRefuseBadGeometryAndConfigurations) {
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {4U}), make_slot(INFR_DTYPE_F32, {4U}),
                                    make_slot(INFR_DTYPE_F32, {2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("add", inputs, 2U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {4U}), make_slot(INFR_DTYPE_F32, {256U}),
                                    make_slot(INFR_DTYPE_F32, {4U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("lut", inputs, 2U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_I32, {4U}), quantized(make_slot(INFR_DTYPE_I32, {4U}))};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        const infr_graph_node node = make_node("relu6", inputs, 1U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, rig.init(slots, 2U, &node, 1U));
    }
    {
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {4U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        const infr_graph_node node = make_node("relu6", inputs, 1U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 2U, &node, 1U));
    }
    {
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_F32, {2U, 2U}), make_slot(INFR_DTYPE_F32, {1U, 4U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        const infr_graph_node node = make_node("relu6", inputs, 1U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 2U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {4U}), make_slot(INFR_DTYPE_F32, {4U}),
                                    make_slot(INFR_DTYPE_F32, {4U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("fc", inputs, 2U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {1U, 4U}), make_slot(INFR_DTYPE_F32, {2U, 3U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("fc", inputs, 2U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {make_slot(INFR_DTYPE_F32, {1U, 2U}), make_slot(INFR_DTYPE_F32, {2U, 2U}),
                                    make_slot(INFR_DTYPE_F16, {2U}), make_slot(INFR_DTYPE_F32, {1U, 2U})};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        const infr_graph_node node = make_node("fc", inputs, 3U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, rig.init(slots, 4U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {
            quantized(make_slot(INFR_DTYPE_I8, {1U, 2U})), quantized(make_slot(INFR_DTYPE_I8, {2U, 2U})),
            quantized(make_slot(INFR_DTYPE_F32, {2U})), quantized(make_slot(INFR_DTYPE_I8, {1U, 2U}))};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        const infr_graph_node node = make_node("fc", inputs, 3U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 4U, &node, 1U));
    }
    {
        infr_graph_slot slots[4] = {
            quantized(make_slot(INFR_DTYPE_I32, {1U, 2U})), quantized(make_slot(INFR_DTYPE_I32, {2U, 2U})),
            quantized(make_slot(INFR_DTYPE_I32, {2U})), quantized(make_slot(INFR_DTYPE_I32, {1U, 2U}))};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        const infr_graph_node node = make_node("fc", inputs, 3U, outputs, 1U);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, rig.init(slots, 4U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {1U, 2U, 2U, 1U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 2U, 2U, 1U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 1U, 1U, 1U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_conv2d_params params{};
        params.kernel_h = 2U;
        params.kernel_w = 2U;
        params.stride_w = 1U;
        params.in_channels = 1U;
        params.out_channels = 1U;
        params.groups = 1U;
        /* stride_h stays zero: the window has no valid vertical step */
        const infr_graph_node node = make_node("conv2d", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_F32, {1U, 2U, 2U, 1U}),
                                    make_slot(INFR_DTYPE_F32, {2U, 2U, 2U, 1U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 1U, 2U, 1U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        infr_conv2d_params params{};
        params.kernel_h = 2U;
        params.kernel_w = 2U;
        params.stride_h = 1U;
        params.stride_w = 1U;
        params.in_channels = 1U;
        params.out_channels = 2U;
        params.groups = 1U;
        const infr_graph_node node = make_node("conv2d", inputs, 2U, outputs, 1U, &params);
        GraphRig rig;
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, rig.init(slots, 3U, &node, 1U));
    }
}

TEST(BuiltinHandlerRefusals, ExecuteAndQuantisationMismatchesReturnStatuses) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    {
        infr_graph_slot slots[2] = {quantized(make_slot(INFR_DTYPE_I8, {4U}), 1.0F),
                                    quantized(make_slot(INFR_DTYPE_I8, {4U}), 2.0F)};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        const infr_graph_node node = make_node("relu6", inputs, 1U, outputs, 1U);
        GraphRig rig;
        ASSERT_EQ(INFR_OK, rig.init(slots, 2U, &node, 1U));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_forward(&rig.graph));
    }
    {
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_F32, {4U}), make_slot(INFR_DTYPE_F32, {4U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        const infr_graph_node node = make_node("relu6", inputs, 1U, outputs, 1U);
        GraphRig rig(32U);
        ASSERT_EQ(INFR_OK, rig.init(slots, 2U, &node, 1U));
        EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_graph_forward(&rig.graph));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_I8, {4U}), make_slot(INFR_DTYPE_I8, {4U}),
                                    quantized(make_slot(INFR_DTYPE_I8, {4U}))};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("add", inputs, 2U, outputs, 1U);
        GraphRig rig;
        ASSERT_EQ(INFR_OK, rig.init(slots, 3U, &node, 1U));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_forward(&rig.graph));
    }
    {
        infr_graph_slot slots[2] = {quantized(make_slot(INFR_DTYPE_I8, {4U})), make_slot(INFR_DTYPE_F32, {4U})};
        const float scales[2] = {1.0F, 2.0F};
        const std::int32_t zero_points[2] = {0, 1};
        slots[0].quant.kind = INFR_QUANT_PER_CHANNEL;
        slots[0].quant.channel_count = 2U;
        slots[0].quant.channel_scales = scales;
        slots[0].quant.channel_zero_points = zero_points;
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        const infr_graph_node node = make_node("dequantize", inputs, 1U, outputs, 1U);
        GraphRig rig;
        ASSERT_EQ(INFR_OK, rig.init(slots, 2U, &node, 1U));
        EXPECT_EQ(INFR_OK, infr_graph_forward(&rig.graph));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_BF16, {1U, 2U}), make_slot(INFR_DTYPE_BF16, {2U, 2U}),
                                    make_slot(INFR_DTYPE_BF16, {1U, 2U})};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("fc", inputs, 2U, outputs, 1U);
        GraphRig rig;
        ASSERT_EQ(INFR_OK, rig.init(slots, 3U, &node, 1U));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_forward(&rig.graph));
    }
    {
        infr_graph_slot slots[3] = {quantized(make_slot(INFR_DTYPE_I8, {1U, 2U}), 1.0e-30F),
                                    quantized(make_slot(INFR_DTYPE_I8, {2U, 2U}), 1.0e-30F),
                                    quantized(make_slot(INFR_DTYPE_I8, {1U, 2U}), 1.0F)};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("fc", inputs, 2U, outputs, 1U);
        GraphRig rig;
        ASSERT_EQ(INFR_OK, rig.init(slots, 3U, &node, 1U));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_forward(&rig.graph));
    }
    {
        infr_graph_slot slots[2] = {make_slot(INFR_DTYPE_F32, {1U, 2U, 2U, 1U}),
                                    make_slot(INFR_DTYPE_F32, {1U, 1U, 1U, 1U})};
        const std::uint32_t inputs[1] = {0U};
        const std::uint32_t outputs[1] = {1U};
        infr_pool_params params{};
        params.kernel_h = 2U;
        params.kernel_w = 2U;
        params.stride_h = 1U;
        params.stride_w = 1U;
        params.channels = 1U;
        const infr_graph_node node = make_node("max_pool2d", inputs, 1U, outputs, 1U, &params);
        GraphRig rig(24U);
        ASSERT_EQ(INFR_OK, rig.init(slots, 2U, &node, 1U));
        EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_graph_forward(&rig.graph));
        std::vector<std::uint8_t> activation_storage(256U, 0U);
        infr_activation_region activation{};
        ASSERT_EQ(INFR_OK, infr_activation_init(&activation, activation_storage.data(), activation_storage.size()));
        infr_graph graph{};
        EXPECT_EQ(INFR_ERR_UNSUPPORTED,
                  infr_graph_init(&graph, INFR_GRAPH_GRAD, slots, 2U, &node, 1U, nullptr, &activation, nullptr));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_I8, {4U}), make_slot(INFR_DTYPE_I8, {2U}),
                                    quantized(make_slot(INFR_DTYPE_I8, {4U}))};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("scale", inputs, 2U, outputs, 1U);
        GraphRig rig;
        ASSERT_EQ(INFR_OK, rig.init(slots, 3U, &node, 1U));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_forward(&rig.graph));
    }
    {
        infr_graph_slot slots[3] = {make_slot(INFR_DTYPE_I8, {1U, 4U}), make_slot(INFR_DTYPE_I8, {2U, 4U}),
                                    quantized(make_slot(INFR_DTYPE_I8, {1U, 2U}))};
        const std::uint32_t inputs[2] = {0U, 1U};
        const std::uint32_t outputs[1] = {2U};
        const infr_graph_node node = make_node("fc", inputs, 2U, outputs, 1U);
        GraphRig rig;
        ASSERT_EQ(INFR_OK, rig.init(slots, 3U, &node, 1U));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_forward(&rig.graph));
    }
    {
        infr_graph_slot slots[4] = {make_slot(INFR_DTYPE_F16, {1U, 2U}), make_slot(INFR_DTYPE_F16, {2U, 2U}),
                                    make_slot(INFR_DTYPE_F16, {2U}), make_slot(INFR_DTYPE_F16, {1U, 2U})};
        const std::uint32_t inputs[3] = {0U, 1U, 2U};
        const std::uint32_t outputs[1] = {3U};
        const infr_graph_node node = make_node("fc", inputs, 3U, outputs, 1U);
        GraphRig rig;
        ASSERT_EQ(INFR_OK, rig.init(slots, 4U, &node, 1U));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_forward(&rig.graph));
    }
}

} // namespace
