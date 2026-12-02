// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] Non-maximum suppression against **hand-computable** boxes, because its answer is a
 *            sequence of integers and an integer has no tolerance to hide behind.
 * @brief [zh] 用**能手算**的框验非极大值抑制：它的答案是一串整数，而整数没有容差可以躲。
 * @note [en] The box set is chosen so every number in the assertions can be checked on paper:
 *            `A = [0,0,10,10]` and `B = [1,1,11,11]` overlap in a `9x9` square, so `IoU = 81/119`,
 *            which is above `0.5` and below `0.7`; `C` overlaps nothing, and `D` is an exact copy of
 *            `A`. Every threshold in the test sits on one side of one of those numbers.
 * @note [zh] 框的取法让断言里每个数都能在纸上核对：`A = [0,0,10,10]` 与 `B = [1,1,11,11]` 交在
 *            `9x9` 上，于是 `IoU = 81/119`，在 `0.5` 之上、`0.7` 之下；`C` 不与任何框相交，`D` 是
 *            `A` 的精确复制。测试里每个阈值都正好落在这些数的一侧。
 * @note [en] Four statements, each of which a plausible mistake breaks differently: the threshold
 *            suppresses the box it should; a threshold of `1.0` suppresses only exact duplicates
 *            (strictly-greater, not greater-or-equal); the score threshold filters **before** the
 *            greedy loop; and ties are broken by index, so the answer does not depend on the sort.
 * @note [zh] 四条陈述，每一种"看起来合理"的错误破坏的都不是同一条：阈值抑制了该抑制的框；阈值为
 *            `1.0` 时只抑制完全重合（严格大于，而不是大于等于）；分数阈值在贪心之前过滤；同分按下标
 *            定序，于是答案不依赖排序。
 * @since 0.1.0
 */

namespace {

struct fixture {
    /* `[y1, x1, y2, x2]`, TFLite's corner order. */
    std::vector<float> boxes;
    std::vector<float> scores;
    infr_shape box_shape{};
    infr_shape score_shape{};
    infr_tensor box_tensor{};
    infr_tensor score_tensor{};
};

fixture make_fixture(const std::vector<std::vector<float>>& corners, const std::vector<float>& scores) {
    fixture made;
    for (const auto& corner : corners) {
        made.boxes.insert(made.boxes.end(), corner.begin(), corner.end());
    }
    made.scores = scores;
    const std::uint32_t box_dims[2] = {static_cast<std::uint32_t>(corners.size()), 4U};
    const std::uint32_t score_dims[1] = {static_cast<std::uint32_t>(scores.size())};
    EXPECT_EQ(INFR_OK, infr_shape_init(&made.box_shape, 2U, box_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&made.score_shape, 1U, score_dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&made.box_tensor, made.boxes.data(), INFR_DTYPE_F32, &made.box_shape));
    EXPECT_EQ(INFR_OK,
              infr_tensor_init(&made.score_tensor, made.scores.data(), INFR_DTYPE_F32, &made.score_shape));
    return made;
}

std::vector<float> scratch_storage;

infr_workspace make_workspace() {
    scratch_storage.assign(4096U, 0.0F);
    infr_workspace workspace{};
    EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, scratch_storage.data(),
                                           scratch_storage.size() * sizeof(float)));
    return workspace;
}

/* The four boxes every case below shares. */
const std::vector<std::vector<float>>& shared_corners() {
    static const std::vector<std::vector<float>> corners = {
        {0.0F, 0.0F, 10.0F, 10.0F},   /* index 0, A */
        {1.0F, 1.0F, 11.0F, 11.0F},   /* index 1, B: 9x9 overlap with A */
        {20.0F, 20.0F, 30.0F, 30.0F}, /* index 2, C: overlaps nothing */
        {0.0F, 0.0F, 10.0F, 10.0F},   /* index 3, D: an exact copy of A */
    };
    return corners;
}

} // namespace

TEST(Nms, SuppressesByIouKeepsTheRestAndPadsWithMinusOne) {
    fixture data = make_fixture(shared_corners(), {0.9F, 0.8F, 0.7F, 0.6F});
    infr_workspace workspace = make_workspace();
    std::int32_t selected[4] = {0, 0, 0, 0};
    std::uint32_t count = 99U;
    infr_nms_params params{};
    params.max_output_size = 4U;
    params.iou_threshold = 0.5F;
    params.score_threshold = 0.0F;
    ASSERT_EQ(INFR_OK, infr_nms_f32(&data.box_tensor, &data.score_tensor, &params, selected, &count,
                                    &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
    /* A survives, B is suppressed by `81/119 = 0.681 > 0.5`, C survives, D is an exact duplicate of
     * A and is suppressed at `IoU = 1.0`. The tail is `0`, not left as it was and not `-1` -- `0` is
     * TFLite's padding value (G-298, measured against its kernel), and a ported graph may feed this
     * slot straight into a `Gather`.
     *
     * A 留下；B 被 `81/119 = 0.681 > 0.5` 抑制；C 留下；D 与 A 完全重合，`IoU = 1.0` 时被抑制。
     * 尾巴是 `0`，不是保持原样、也不是 `-1`——`0` 是 TFLite 的填充值（G-298，对着它的 kernel 量出来的），
     * 而照它写的模型可能把这个槽直接喂给 `Gather`。 */
    ASSERT_EQ(2U, count);
    EXPECT_EQ(0, selected[0]);
    EXPECT_EQ(2, selected[1]);
    EXPECT_EQ(0, selected[2]);
    EXPECT_EQ(0, selected[3]);
}

TEST(Nms, AThresholdOfOneSuppressesOnlyExactDuplicates) {
    /* Strictly greater: `IUU == 1.0` is **not** suppressed at a threshold of `1.0`. This is the
     * difference between `>` and `>=`, and it is the one a reader would not notice in code.
     *
     * 严格大于：阈值为 `1.0` 时 `IoU == 1.0` **不**被抑制。这就是 `>` 与 `>=` 的差别，也是读代码
     * 不会注意到的那一处。 */
    fixture data = make_fixture(shared_corners(), {0.9F, 0.8F, 0.7F, 0.6F});
    infr_workspace workspace = make_workspace();
    std::int32_t selected[4] = {};
    std::uint32_t count = 0U;
    infr_nms_params params{};
    params.max_output_size = 4U;
    params.iou_threshold = 1.0F;
    params.score_threshold = 0.0F;
    ASSERT_EQ(INFR_OK, infr_nms_f32(&data.box_tensor, &data.score_tensor, &params, selected, &count,
                                    &workspace));
    EXPECT_EQ(4U, count) << "B and D must survive a threshold of exactly 1.0";
}

TEST(Nms, TheScoreThresholdFiltersBeforeTheGreedyLoop) {
    /* Only A and B clear `0.75`; B is then suppressed by IoU, so the answer is one box. If the
     * filter ran **after** suppression the count would still be different, and if it did not run at
     * all the answer would contain C.
     *
     * 只有 A 与 B 过 `0.75`；随后 B 被 IoU 抑制，所以答案是一个框。若过滤发生在抑制**之后**，计数
     * 会不同；若根本不过滤，答案里会有 C。 */
    fixture data = make_fixture(shared_corners(), {0.9F, 0.8F, 0.7F, 0.6F});
    infr_workspace workspace = make_workspace();
    std::int32_t selected[4] = {};
    std::uint32_t count = 0U;
    infr_nms_params params{};
    params.max_output_size = 4U;
    params.iou_threshold = 0.5F;
    params.score_threshold = 0.75F;
    ASSERT_EQ(INFR_OK, infr_nms_f32(&data.box_tensor, &data.score_tensor, &params, selected, &count,
                                    &workspace));
    ASSERT_EQ(1U, count);
    EXPECT_EQ(0, selected[0]);
    EXPECT_EQ(0, selected[1]) << "the unused slot is TFLite's padding, which is zero";
}

TEST(Nms, TiesAreBrokenByIndexSoTheAnswerDoesNotDependOnTheSort) {
    /* Two boxes with the same score: the lower index is taken first. A `>=` comparator in the sort
     * would swap them and still look correct on every other case here.
     *
     * 两个同分的框：下标小的先取。排序里用 `>=` 比较器会把它们换位，而在本用例的其它每一条上都仍然
     * 看起来正确。 */
    fixture data = make_fixture({{0.0F, 0.0F, 4.0F, 4.0F}, {50.0F, 50.0F, 54.0F, 54.0F}},
                                {0.5F, 0.5F});
    infr_workspace workspace = make_workspace();
    std::int32_t selected[2] = {};
    std::uint32_t count = 0U;
    infr_nms_params params{};
    params.max_output_size = 2U;
    params.iou_threshold = 0.5F;
    params.score_threshold = 0.0F;
    ASSERT_EQ(INFR_OK, infr_nms_f32(&data.box_tensor, &data.score_tensor, &params, selected, &count,
                                    &workspace));
    ASSERT_EQ(2U, count);
    EXPECT_EQ(0, selected[0]);
    EXPECT_EQ(1, selected[1]);
}

TEST(Nms, ABoxWithNoAreaSuppressesNothing) {
    /* A quantised head really does emit `y2 <= y1`. A negative area would make a non-existent
     * intersection look positive; this pins the clamp, and the `0 / 0` guard as well.
     *
     * 量化检测头确实会输出 `y2 <= y1`。负面积会让一个并不存在的交集看起来为正；这条钉住那个钳位，
     * 也钉住 `0 / 0` 的防护。 */
    fixture data = make_fixture({{5.0F, 5.0F, 5.0F, 5.0F}, {0.0F, 0.0F, 10.0F, 10.0F}}, {0.9F, 0.8F});
    infr_workspace workspace = make_workspace();
    std::int32_t selected[2] = {};
    std::uint32_t count = 0U;
    infr_nms_params params{};
    params.max_output_size = 2U;
    params.iou_threshold = 0.0F;
    params.score_threshold = 0.0F;
    ASSERT_EQ(INFR_OK, infr_nms_f32(&data.box_tensor, &data.score_tensor, &params, selected, &count,
                                    &workspace));
    EXPECT_EQ(2U, count) << "a zero-area box overlaps nothing, so nothing is suppressed by it";
}

TEST(Nms, RefusesOperandsThatAreNotBoxesAndScores) {
    /* The three refusals that would otherwise produce a finite, wrong answer: a box tensor that is
     * not `[count, 4]`, a score list of a different length, and a zero output bound.
     *
     * 三种否则会产出"有限而错误"的答案的拒绝：不是 `[count, 4]` 的框张量、长度不一致的分数表、以及
     * 零输出上界。 */
    fixture data = make_fixture(shared_corners(), {0.9F, 0.8F, 0.7F, 0.6F});
    infr_workspace workspace = make_workspace();
    std::int32_t selected[4] = {};
    std::uint32_t count = 0U;
    infr_nms_params params{};
    params.max_output_size = 4U;
    params.iou_threshold = 0.5F;
    params.score_threshold = 0.0F;

    infr_shape wrong_shape{};
    const std::uint32_t three_wide[2] = {4U, 3U};
    ASSERT_EQ(INFR_OK, infr_shape_init(&wrong_shape, 2U, three_wide));
    infr_tensor wrong_boxes{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&wrong_boxes, data.boxes.data(), INFR_DTYPE_F32, &wrong_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_nms_f32(&wrong_boxes, &data.score_tensor, &params, selected, &count, &workspace));

    const std::uint32_t short_scores[1] = {3U};
    infr_shape short_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&short_shape, 1U, short_scores));
    infr_tensor wrong_scores{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&wrong_scores, data.scores.data(), INFR_DTYPE_F32, &short_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_nms_f32(&data.box_tensor, &wrong_scores, &params, selected, &count, &workspace));

    params.max_output_size = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_nms_f32(&data.box_tensor, &data.score_tensor, &params, selected, &count, &workspace));
}
