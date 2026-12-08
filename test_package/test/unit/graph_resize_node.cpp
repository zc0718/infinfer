// `resize` as a graph node. Every other piece of this operator existed and had for months: a
// runtime body that already handles fp32 **and** int8, a blob op code, an ONNX translation
// restricted to the one arithmetic the body implements, a KAT fixture, and a `dtype_quant` naming
// both pairs. What was missing was the branch -- so a graph could not say the word, and every
// detection model that upsamples (all of them) was blocked on an operator the library serves.
//
// `resize` 作为图节点。这个算子的其它每一块都早已存在：一个已经同时支持 fp32 **与** int8 的运行期
// 实现、一个 blob 操作码、一份被限定在实现真正执行的那一种算术上的 ONNX 翻译、一个 KAT 夹具，以及
// 一个点名了两种配对的 `dtype_quant`。缺的只是那个分支——于是图说不出这个词，而每一个会上采样的
// 检测模型（也就是全部）都被这个库已经服务的算子挡着。
//
// The expectations here are **literal**, not a comparison against the direct call: comparing the node
// with `infr_resize_f32` proves the wiring, but if the addressing were wrong both sides would be
// wrong the same way and the comparison would pass. The nearest mapping is an exact copy, so the
// expected values can be written out in full -- and for int8 they are *bytes*, because a quantised
// tensor has no floating-point value to compare.
//
// 这里的期望是**字面量**，不是与直接调用比对：拿节点跟 `infr_resize_f32` 比只能证明接线，假如寻址
// 就是错的，两边会以同样的方式错，比较照样通过。最近邻映射是一次精确拷贝，所以期望值可以整张写
// 出来——而 int8 那组是**字节**，因为量化张量没有可比较的浮点值。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

constexpr uint32_t kInElems = 4U;
constexpr uint32_t kOutElems = 16U;

infr_shape shape_of(const uint32_t *dims, uint8_t rank) {
    infr_shape shape{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&shape, rank, dims));
    return shape;
}

/* [1,2,2,1] -> [1,4,4,1]: a 2x nearest upscale of a 2x2 map, so every input pixel becomes a 2x2
 * block and the whole output fits in a table written by hand.
 *
 * 2x2 图的 2 倍最近邻上采样，于是每个输入像素变成一个 2x2 块，整个输出可以用手写的表覆盖。 */
infr_resize_params upscale_params() {
    infr_resize_params params{};
    params.rank = 4U;
    params.out_dims[0] = 1;
    params.out_dims[1] = 4;
    params.out_dims[2] = 4;
    params.out_dims[3] = 1;
    params.mode = INFR_RESIZE_NEAREST;
    return params;
}

void fill_slots(infr_graph_slot *slots, infr_dtype dtype) {
    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    const uint32_t out_dims[4] = {1U, 4U, 4U, 1U};
    slots[0].elem_count = kInElems;
    slots[0].shape = shape_of(in_dims, 4U);
    slots[0].dtype = dtype;
    slots[1].elem_count = kOutElems;
    slots[1].shape = shape_of(out_dims, 4U);
    slots[1].dtype = dtype;
    /* An integer slot needs a quantisation record or `infr_graph_init` refuses it -- an integer
     * slot with no scale is one every kernel reading it would reject at run time, so the refuser
     * is init. The values here are the identity scale, because `resize` never reads them: it moves
     * bytes, and that is what the int8 case below asserts.
     *
     * 整数槽必须有量化记录，否则 `infr_graph_init` 就拒掉它——没有 scale 的整数槽是每个读它的
     * 内核都会在运行期拒绝的槽，所以拒绝的人是 init。这里的值是恒等 scale，因为 `resize` 从不
     * 读它：它搬字节，而那正是下面那个 int8 用例所断言的。 */
    const infr_quant identity = [] {
        infr_quant quant{};
        quant.kind = INFR_QUANT_PER_TENSOR;
        quant.scale = 1.0F;
        quant.zero_point = 0;
        return quant;
    }();
    if (dtype != INFR_DTYPE_F32) {
        slots[0].quant = identity;
        slots[1].quant = identity;
    } else {
        slots[0].quant.kind = INFR_QUANT_NONE;
        slots[1].quant.kind = INFR_QUANT_NONE;
    }
}

} // namespace

TEST(GraphResizeNode, Fp32UpscalesByTheNearestMapping) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infr_graph_slot slots[2] = {};
    fill_slots(slots, INFR_DTYPE_F32);

    const infr_resize_params params = upscale_params();
    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "resize";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));

    const float input[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    std::memcpy(infr_graph_slot_data(&graph, 0U), input, sizeof(input));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    /* `src = (dst * in) / out`, which for a 2x upscale repeats each pixel across a 2x2 block. The
     * rows are written out rather than generated, because a generator here would be a second
     * implementation of the mapping this test is checking.
     *
     * `src = (dst * in) / out`，在 2 倍上采样下就是每个像素铺满一个 2x2 块。各行是写出来的而不是
     * 生成出来的，因为在这里写一个生成器，就成了"本测试要检查的那套映射"的第二份实现。 */
    const float expected[kOutElems] = {
        1.0F, 1.0F, 2.0F, 2.0F, /* row 0 */
        1.0F, 1.0F, 2.0F, 2.0F, /* row 1 */
        3.0F, 3.0F, 4.0F, 4.0F, /* row 2 */
        3.0F, 3.0F, 4.0F, 4.0F, /* row 3 */
    };
    const auto *from_graph = static_cast<const float *>(infr_graph_slot_data(&graph, 1U));
    for (uint32_t i = 0U; i < kOutElems; ++i) {
        EXPECT_EQ(expected[i], from_graph[i]) << "element " << i;
    }
}

TEST(GraphResizeNode, Int8MovesBytesAndDoesNotTouchThem) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infr_graph_slot slots[2] = {};
    fill_slots(slots, INFR_DTYPE_I8);

    const infr_resize_params params = upscale_params();
    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "resize";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));

    /* Values that are asymmetric on purpose: a body that requantised, clamped at zero, or treated
     * the byte as an unsigned index would move at least one of them, and a symmetric set would hide
     * the first two.
     *
     * 刻意取不对称的值：一个会重新量化、会在零处截断、或把字节当成无符号下标的实现，至少会移动
     * 其中一个；而对称的一组会把前两种藏起来。 */
    const int8_t input[4] = {static_cast<int8_t>(-128), static_cast<int8_t>(-5), 7, 100};
    std::memcpy(infr_graph_slot_data(&graph, 0U), input, sizeof(input));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const int8_t expected[kOutElems] = {
        static_cast<int8_t>(-128), static_cast<int8_t>(-128), static_cast<int8_t>(-5), static_cast<int8_t>(-5),
        static_cast<int8_t>(-128), static_cast<int8_t>(-128), static_cast<int8_t>(-5), static_cast<int8_t>(-5),
        7,                         7,                         100,                        100,
        7,                         7,                         100,                        100,
    };
    const auto *from_graph = static_cast<const int8_t *>(infr_graph_slot_data(&graph, 1U));
    EXPECT_EQ(0, std::memcmp(expected, from_graph, kOutElems)) << "int8 bytes must be copied verbatim";
}

TEST(GraphResizeNode, AnOutputShapeTheParamsDoNotProduceIsRefused) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infr_graph_slot slots[2] = {};
    fill_slots(slots, INFR_DTYPE_F32);
    /* The input's own shape in the output slot: it looks like a graph and it is not the one the
     * parameters describe, so accepting it would write 16 elements into a 4-element slot.
     *
     * 把输入自己的形状放进输出槽：看着像一张图，却不是参数所描述的那张，接受它会把 16 个元素写
     * 进一个 4 元素的槽。 */
    slots[1].shape = slots[0].shape;
    slots[1].elem_count = kInElems;

    const infr_resize_params params = upscale_params();
    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "resize";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
}

TEST(GraphResizeNode, AMixedDtypePairIsRefused) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infr_graph_slot slots[2] = {};
    fill_slots(slots, INFR_DTYPE_F32);
    /* A one-byte output fed by four-byte elements. The refusal comes from the op table's "one
     * dtype per node" rule rather than from this operator's own check, so the status is
     * `UNSUPPORTED` -- this version cannot express a mixed node outside the boundary rows --
     * and the assertion names that rather than pretending the two agree.
     *
     * 一字节的输出、四字节的元素。拒绝来自算子表里的"一节点一 dtype"规则，而不是本算子自己的检查，
     * 所以状态是 `UNSUPPORTED`——这个版本表达不了边界行以外的混合节点——断言就照实说，不假装两者一致。 */
    slots[1].dtype = INFR_DTYPE_I8;
    slots[1].quant.kind = INFR_QUANT_PER_TENSOR;
    slots[1].quant.scale = 1.0F;

    const infr_resize_params params = upscale_params();
    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "resize";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
}

TEST(GraphResizeNode, ADtypeOutsideFp32AndInt8IsUnsupported) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infr_graph_slot slots[2] = {};
    fill_slots(slots, INFR_DTYPE_F32);
    /* int16 on both sides: well formed as a graph -- same dtype everywhere, a scale to point at --
     * and still not something this operator implements. `UNSUPPORTED` is the truthful status here
     * because it is what `infr_resize_f32` returns for the same tensor: nothing the caller did is
     * wrong, this version just cannot express it.
     *
     * 两侧都是 int16：作为一张图它是合法的——处处同 dtype、有 scale 可指——但仍然不是本算子实现的
     * 东西。`UNSUPPORTED` 在这里是诚实的那个状态，因为 `infr_resize_f32` 对同样的张量返回的就是它：
     * 调用方没有做错什么，只是这个版本表达不了。 */
    for (auto &slot : slots) {
        slot.dtype = INFR_DTYPE_I16;
        slot.quant.kind = INFR_QUANT_PER_TENSOR;
        slot.quant.scale = 1.0F;
    }

    const infr_resize_params params = upscale_params();
    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "resize";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
}

TEST(GraphResizeNode, AnOutputWithTheRightElementCountButTheWrongExtentsIsRefused) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infr_graph_slot slots[2] = {};
    fill_slots(slots, INFR_DTYPE_F32);
    /* Sixteen elements laid out as 2x8 instead of 4x4. The count agrees, so a check that only
     * compared element counts would accept this graph and fill the output with the right number of
     * values in the wrong places -- a mask that looks like a mask.
     *
     * 十六个元素排成 2x8 而不是 4x4。元素数一致，所以只比元素数的检查会接受这张图，并把正确数量的
     * 值填到错误的位置上——一张看起来像掩码的掩码。 */
    const uint32_t wrong_dims[4] = {1U, 2U, 8U, 1U};
    slots[1].shape = shape_of(wrong_dims, 4U);
    slots[1].elem_count = kOutElems;

    const infr_resize_params params = upscale_params();
    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "resize";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
}

TEST(GraphResizeNode, ParamsTheShapeHelperRefusesAreRefusedAtInit) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infr_graph_slot slots[2] = {};
    fill_slots(slots, INFR_DTYPE_F32);

    /* Rank zero: `infr_resize_output_shape` refuses it, and init has to turn that into its own
     * refusal instead of allocating a graph it never validated. The line is one `return`; a `return`
     * no test reaches is a line the coverage gate is right to complain about.
     *
     * 秩为零：`infr_resize_output_shape` 拒绝它，而 init 必须把它变成自己的一次拒绝，而不是分配一张
     * 从没校验过的图。这只是**一行** `return`；没有测试走到的一行 `return`，正是覆盖率门有理由抱怨
     * 的那一行。 */
    infr_resize_params params = upscale_params();
    params.rank = 0U;

    infr_graph_node node{};
    const uint32_t inputs[1] = {0U};
    const uint32_t outputs[1] = {1U};
    node.op = "resize";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    std::vector<uint8_t> storage(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage.data(), storage.size()));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
}
