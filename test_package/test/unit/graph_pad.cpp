// Conan::ImportStart
#include <gtest/gtest.h>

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
 *            near side too, and one of them pads an axis on both sides at once.
 * @note [zh] 参考实现是按定义在这里另写的——每个输出坐标要么取 `coord - before` 处的输入元素、
 *            要么取填充值——而不是把算子跑两遍。只在轴的**末尾**填充的 pad 永远走不到"整行都是
 *            填充"那条分支，所以下面的用例近端也填，其中一条一条轴两端同时填。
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
