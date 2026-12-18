// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @brief [en] `pad` as a composed operator: constant fill around a real tensor.
 * @brief [zh] 作为组合算子的 `pad`：在真实张量四周填常量。
 * @note [en] The reference is written here from the definition -- for every output coordinate,
 *            either the input element at `coord - before` or the fill value -- and not by
 *            running the operator twice. A pad that only ever pads the **end** of an axis is a
 *            pad that never takes the "the whole row is fill" branch, so the cases below pad the
 *            near side too, and one of them pads an axis on both sides at once. The last two
 *            cases are the one-byte side, where `params.value` is a real value that has to come
 *            back as a quantised byte rather than as the zero point or as zero.
 * @note [zh] 参考实现是按定义在这里另写的——每个输出坐标要么取 `coord - before` 处的输入元素、
 *            要么取填充值——而不是把算子跑两遍。只在轴的**末尾**填充的 pad 永远走不到"整行都是
 *            填充"那条分支，所以下面的用例近端也填，其中一条一条轴两端同时填。最后两条是单字节
 *            那一侧：`params.value` 是真实值，必须量化成字节返回，而不是回零点、也不是回 0。
 * @since 0.1.0
 */

namespace {

void expect_pad(const std::uint32_t* in_dims, const float* in_data, std::uint32_t rank, const std::uint32_t* before,
                const std::uint32_t* after, float value, const char* label) {
    infr_shape in_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, rank, in_dims));
    std::vector<float> input(
        in_data, in_data + [&] {
            std::uint32_t count = 1U;
            for (std::uint32_t a = 0U; a < rank; ++a) {
                count *= in_dims[a];
            }
            return count;
        }());
    infr_tensor in_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_t, input.data(), INFR_DTYPE_F32, &in_shape));

    infr_pad_params params{};
    params.rank = rank;
    for (std::uint32_t a = 0U; a < rank; ++a) {
        params.before[a] = before[a];
        params.after[a] = after[a];
    }
    params.value = value;

    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_pad_output_shape(&in_t, &params, &out_shape));

    std::uint32_t out_count = 1U;
    for (std::uint32_t a = 0U; a < rank; ++a) {
        out_count *= out_shape.dims[a];
    }
    std::vector<float> got(out_count, -12345.0F);
    infr_tensor out_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_t, got.data(), INFR_DTYPE_F32, &out_shape));

    ASSERT_EQ(INFR_OK, infr_pad_f32(&in_t, &params, &out_t));

    /* The reference: walk the output in row-major order and ask, per coordinate, whether it came
     * from the input.
     *
     * 参考实现：按行主序遍历输出，逐个坐标判断它是否来自输入。 */
    std::vector<float> want(out_count, value);
    for (std::uint32_t index = 0U; index < out_count; ++index) {
        std::uint32_t rest = index;
        std::uint32_t in_index = 0U;
        bool inside = true;
        std::uint32_t coord[INFR_TENSOR_MAX_RANK] = {0U};
        for (std::uint32_t a = rank; a > 0U; --a) {
            coord[a - 1U] = rest % out_shape.dims[a - 1U];
            rest /= out_shape.dims[a - 1U];
        }
        for (std::uint32_t a = 0U; a < rank; ++a) {
            if (coord[a] < before[a] || coord[a] >= before[a] + in_dims[a]) {
                inside = false;
                break;
            }
        }
        if (!inside) {
            continue;
        }
        for (std::uint32_t a = 0U; a < rank; ++a) {
            in_index = (in_index * in_dims[a]) + (coord[a] - before[a]);
        }
        want[index] = input[in_index];
    }
    infr_test::expect_float_buffers_near(want.data(), got.data(), out_count, label);
}

} // namespace

TEST(GraphPad, MatchesAnIndependentReference) {
    /* 2x3 padded by (1,2) before and (2,1) after: an odd shape on both axes, unequal pads on
     * both sides, and a total shape that is not a multiple of anything.
     *
     * 2×3，近端填 (1,2)、远端填 (2,1)：两条轴都是奇数形状、两端不等、总形状不是任何数的整数倍。 */
    const std::uint32_t dims[2] = {2U, 3U};
    const float data[6] = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const std::uint32_t before[2] = {1U, 2U};
    const std::uint32_t after[2] = {2U, 1U};
    expect_pad(dims, data, 2U, before, after, -1.0F, "pad 2d, both sides");
}

TEST(GraphPad, APaddedRowIsEntirelyFill) {
    /* The branch a trailing-only pad never reaches: the near pad of the second axis is larger
     * than the axis itself at the first row, so whole output rows have no input at all.
     *
     * 只在末尾填充的 pad 走不到的分支：第二轴的近端填充比该轴还长，于是前几整行完全没有输入。 */
    const std::uint32_t dims[2] = {1U, 2U};
    const float data[2] = {7.0F, 8.0F};
    const std::uint32_t before[2] = {3U, 0U};
    const std::uint32_t after[2] = {0U, 0U};
    expect_pad(dims, data, 2U, before, after, 0.5F, "pad leading rows");
}

TEST(GraphPad, RankFourPadsOnlyTheChannelAxis) {
    /* The shape a real model pads: an NHWC map whose channel count is odd and has to become
     * even for a stride-2 convolution. Rank 4 exercises the odometer for the outer axes, and
     * padding only the last axis is the case where every copied run is the whole row.
     *
     * 真实模型会填的形状：NHWC 特征图的通道数是奇数，为了让 stride-2 卷积对齐要凑成偶数。4 维
     * 走的是外层各轴的里程计，而只填末轴正是"每个拷贝段就是整行"的那一档。 */
    const std::uint32_t dims[4] = {1U, 2U, 2U, 3U};
    const float data[12] = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F, 1.5F, 2.5F, 3.5F};
    const std::uint32_t before[4] = {0U, 0U, 0U, 1U};
    const std::uint32_t after[4] = {0U, 0U, 0U, 1U};
    expect_pad(dims, data, 4U, before, after, 0.0F, "pad channels of an NHWC map");
}

TEST(GraphPad, RefusesAParamsRankThatIsNotTheTensorRank) {
    const std::uint32_t dims[2] = {2U, 2U};
    const float data[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    infr_shape shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&shape, 2U, dims));
    infr_tensor in_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_t, const_cast<float*>(data), INFR_DTYPE_F32, &shape));

    infr_pad_params params{};
    params.rank = 3U; /* one more axis than the tensor has */
    infr_shape out_shape{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_pad_output_shape(&in_t, &params, &out_shape));
}

TEST(GraphPad, RefusesAnOutputShapeThatIsNotThePaddedOne) {
    const std::uint32_t dims[2] = {2U, 2U};
    const float data[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    infr_shape shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&shape, 2U, dims));
    infr_tensor in_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_t, const_cast<float*>(data), INFR_DTYPE_F32, &shape));

    infr_pad_params params{};
    params.rank = 2U;
    params.before[0] = 1U;
    const std::uint32_t wrong[2] = {2U, 2U}; /* unchanged, so one row short */
    infr_shape wrong_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&wrong_shape, 2U, wrong));
    float got[4] = {};
    infr_tensor out_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_t, got, INFR_DTYPE_F32, &wrong_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_pad_f32(&in_t, &params, &out_t))
        << "an output that is not the padded shape must be refused, not overwritten";
}

namespace {

/* The one-byte side. `params.value` is a **real** value, so the byte that fills the border is
 * `zero_point + value / scale` -- quantised, not copied, and not simply zero. Two things can go
 * wrong here and both look plausible in a diff: filling with the zero point (which is the real
 * value 0, so it is right only when `value == 0`), and filling with 0 (which is a different real
 * value on every tensor whose zero point is not 0). The cases below separate all three numbers
 * -- fill byte, zero point, and raw zero -- by choosing a scale that does not hide them.
 *
 * 单字节那一侧。`params.value` 是**真实值**，于是填充边界的字节是 `zero_point + value / scale`
 * ——量化出来的，不是抄来的，也不是想当然的 0。这里有两种都"看起来像对的"写错法：用零点填
 * （零点对应真实值 0，只有 `value == 0` 时才对），以及用 0 填（在零点非 0 的张量上是另一个
 * 真实值）。下面的用例把三个数——填充字节、零点、裸 0——用一组不会互相伪装的比例分开。
 */
struct Int8PadCase {
    const std::int8_t* in_data;
    std::uint32_t in_count;
    float value;
    float scale;
    std::int32_t zero_point;
};

void expect_pad_i8_square(const Int8PadCase& item, const std::int8_t* want, std::uint32_t want_count,
                          const char* label) {
    /* A 2x2 source padded by one on every side: the output is 4x4 and every border position is
     * fill, which is the case where "fill" and "copy" are unambiguous and can be written out by
     * hand rather than recomputed here.
     *
     * 2×2 的源四周各填一圈：输出 4×4，边界每一个位置都是填充——这是"填"和"抄"最不含糊的一档，
     * 期望值可以手写出来，而不是在这里再算一遍。 */
    const std::uint32_t dims[2] = {2U, 2U};
    infr_shape in_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 2U, dims)) << label;

    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = item.scale;
    quant.zero_point = item.zero_point;

    infr_tensor in_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_t, const_cast<std::int8_t*>(item.in_data), INFR_DTYPE_I8, &in_shape))
        << label;
    in_t.quant = quant;

    infr_pad_params params{};
    params.rank = 2U;
    params.before[0] = 1U;
    params.before[1] = 1U;
    params.after[0] = 1U;
    params.after[1] = 1U;
    params.value = item.value;

    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_pad_output_shape(&in_t, &params, &out_shape)) << label;
    ASSERT_EQ(4U, out_shape.dims[0]) << label;
    ASSERT_EQ(4U, out_shape.dims[1]) << label;

    std::int8_t got[16] = {};
    infr_tensor out_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_t, got, INFR_DTYPE_I8, &out_shape)) << label;
    out_t.quant = quant;
    ASSERT_EQ(INFR_OK, infr_pad_i8(&in_t, &params, &out_t)) << label;
    infr_test::expect_i8_buffers_equal(want, got, want_count, label);
}

} // namespace

TEST(GraphPad, Int8FillIsTheQuantisedValueNotTheZeroPointOrZero) {
    /* scale 0.5, zero point -7, value 1.0: one unit of real value is two bytes, so the border
     * byte is -7 + 2 = -5. The three candidate answers are -5 (correct), -7 (the zero point,
     * i.e. treating the fill as real 0) and 0 (treating the fill as a raw byte) -- all three
     * differ, so this assertion cannot be satisfied by accident.
     *
     * scale 0.5、零点 -7、value 1.0：一个真实单位是两格，于是边界字节是 -7 + 2 = -5。三个候选
     * 答案分别是 -5（对）、-7（把填充当成真实 0）、0（把填充当成裸字节）——两两不同，所以这条
     * 断言不可能碰巧成立。 */
    const std::int8_t data[4] = {10, -20, 30, -40};
    /* Written out by hand from the definition: the border is fill, the four source bytes land
     * at [1][1], [1][2], [2][1], [2][2].
     *
     * 按定义手写：边界全是填充，四个源字节落在 [1][1]、[1][2]、[2][1]、[2][2]。 */
    const std::int8_t want[16] = {-5, -5, -5, -5, -5, 10, -20, -5, -5, 30, -40, -5, -5, -5, -5, -5};
    expect_pad_i8_square(Int8PadCase{data, 4U, 1.0F, 0.5F, -7}, want, 16U, "int8 pad, value 1.0 at scale 0.5");
}

TEST(GraphPad, Int8ZeroFillIsTheZeroPointAndBytesAreCopiedVerbatim) {
    /* The same geometry with value 0.0: now the correct border byte *is* the zero point (-7),
     * which is what makes the previous case meaningful -- together they pin the whole rule
     * rather than one point of it. The source bytes must come through unchanged: a pad that
     * re-quantised its interior would be a rescale wearing a copy's name.
     *
     * 同一形状、value 0.0：这时正确的边界字节**就是**零点（-7），这也正是上一条有意义的原因
     * ——两条合起来钉住整条规则，而不是一个点。源字节必须原样通过：一个把内部重新量化的 pad
     * 是披着拷贝外衣的重标定。 */
    const std::int8_t data[4] = {10, -20, 30, -40};
    const std::int8_t want[16] = {-7, -7, -7, -7, -7, 10, -20, -7, -7, 30, -40, -7, -7, -7, -7, -7};
    expect_pad_i8_square(Int8PadCase{data, 4U, 0.0F, 0.5F, -7}, want, 16U,
                         "int8 pad, value 0.0 at scale 0.5");
}

TEST(GraphPad, Int8GraphNodeDispatchesTheInt8PadBody) {
    /* The graph-level branch must not call `infr_pad_f32` for an int8 slot: before this case the
     * node reached the f32 body and returned UNSUPPORTED at forward even though init accepted the
     * dtype. The expected border is the zero point, not raw zero, and the interior is copied
     * byte-for-byte.
     *
     * 图节点不能对 int8 槽调用 `infr_pad_f32`：这条用例之前，节点会走到 f32 体并在前向返回
     * UNSUPPORTED，而 init 已经放行了这个 dtype。期望边界是零点而不是裸 0，内部字节逐字节拷贝。 */
    alignas(std::max_align_t) unsigned char storage[4096] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage, sizeof(storage)));

    const std::uint32_t in_dims[2] = {2U, 2U};
    const std::uint32_t out_dims[2] = {4U, 4U};
    infr_graph_slot slots[2]{};
    for (auto& slot : slots) {
        slot.dtype = INFR_DTYPE_I8;
        slot.elem_count = 4U;
        slot.quant.kind = INFR_QUANT_PER_TENSOR;
        slot.quant.scale = 0.5F;
        slot.quant.zero_point = -7;
    }
    slots[0].elem_count = 4U;
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 2U, in_dims));
    slots[1].elem_count = 16U;
    ASSERT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 2U, out_dims));

    infr_pad_params params{};
    params.rank = 2U;
    params.before[0] = 1U;
    params.before[1] = 1U;
    params.after[0] = 1U;
    params.after[1] = 1U;
    params.value = 0.0F;

    std::uint32_t inputs[1] = {0U};
    std::uint32_t outputs[1] = {1U};
    infr_graph_node node{};
    node.op = "pad";
    node.inputs = inputs;
    node.input_count = 1U;
    node.outputs = outputs;
    node.output_count = 1U;
    node.params = &params;

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace, nullptr, nullptr));
    auto* input = static_cast<std::int8_t*>(infr_graph_slot_data(&graph, 0U));
    ASSERT_NE(nullptr, input);
    const std::int8_t source[4] = {10, -20, 30, -40};
    for (std::uint32_t i = 0U; i < 4U; ++i) {
        input[i] = source[i];
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* output = static_cast<const std::int8_t*>(infr_graph_slot_data(&graph, 1U));
    ASSERT_NE(nullptr, output);
    const std::int8_t want[16] = {-7, -7, -7, -7, -7, 10, -20, -7, -7, 30, -40, -7, -7, -7, -7, -7};
    infr_test::expect_i8_buffers_equal(want, output, 16U, "int8 pad graph node");
}
