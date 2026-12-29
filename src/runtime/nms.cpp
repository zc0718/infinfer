// Conan::ImportStart
#include <infinfer/infinfer.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Greedy non-maximum suppression: the operator a detection head needs and a static-shape
 *            graph can only express with an upper bound.
 * @brief [zh] 贪心非极大值抑制：检测头需要、而静态形状的图只能用上界来表达的那个算子。
 * @note [en] **Why this is not a kernel.** The kernel ABI is `(pointers, element count, dtype,
 *            quant)`, which is a stream; NMS reads two structured operands and produces an integer
 *            list whose length depends on the data. It belongs where `attention` and `rms_norm`
 *            belong -- the graph layer -- and its per-pair arithmetic is six flops, so the honest
 *            spelling is a loop, not a vectorised stream.
 * @note [zh] **为什么它不是内核。**内核 ABI 是 `(指针, 元素数, dtype, quant)`，那是一条流；而 NMS 读
 *            两个结构化操作数、产出长度依数据而变的整数表。它属于 `attention` 与 `rms_norm` 所在的那
 *            一层——图层——而它每对框的算术是六次浮点运算，所以诚实的写法是循环，不是向量化的流。
 * @note [en] **Ties and the threshold are part of the contract, not of the implementation.** Equal
 *            scores are taken in index order, so the answer is a function of the input rather than of
 *            the sort's stability; suppression is "IoU strictly greater than the threshold", so a
 *            pair that sits exactly on it survives. Both are written in the header and both are
 *            pinned by the fixture, because an integer answer has no tolerance to hide behind.
 * @note [zh] **同分与阈值是契约的一部分，不是实现的自由度。**同分按下标顺序取，于是答案是输入的函数、
 *            而不是排序是否稳定的函数；抑制条件是「IoU 严格大于阈值」，所以恰好落在阈值上的一对都会
 *            留下。两条都写在头文件里、都被夹具钉住，因为整数答案没有容差可以躲。
 * @since 0.1.0
 */

namespace {

/* A box in TFLite's corner order. Keeping the four scalars in a struct rather than reading them out
 * of the tensor at every comparison is what makes the loop read like the definition:
 * `y1, x1, y2, x2`.
 *
 * 按 TFLite 的角点顺序的一个框。把四个标量放进结构体、而不是每次比较都去张量里取，是让循环读起来
 * 像定义的原因：`y1, x1, y2, x2`。 */
struct corner_box {
    float y1;
    float x1;
    float y2;
    float x2;
};

float area_of(const corner_box& box) {
    /* A degenerate box has zero area rather than a negative one. `y2 < y1` happens in real output
     * from a quantised head, and a negative area would make an intersection that is not there look
     * like one -- which suppresses a box that should have survived.
     *
     * 退化的框面积按零算而不是负数。量化检测头的真实输出里会出现 `y2 < y1`，而负面积会让一个并不存在
     * 的交集看起来存在——于是本该留下的框被抑制掉。 */
    const float height = box.y2 - box.y1;
    const float width = box.x2 - box.x1;
    if (height <= 0.0F || width <= 0.0F) {
        return 0.0F;
    }
    return height * width;
}

/* Intersection over union, computed from the definition. `union` is guarded because two degenerate
 * boxes both have zero area and `0 / 0` would be a NaN, which compares false against every threshold
 * -- a NaN here silently *keeps* duplicates, which is the failure mode that is hardest to see.
 *
 * 按定义算交并比。`union` 要防零：两个退化框面积都是零，`0 / 0` 会是 NaN，而 NaN 与任何阈值的比较
 * 都为假——这里的 NaN 会静默地**保留**重复框，正是最难看见的失败模式。 */
float iou_of(const corner_box& first, const corner_box& second) {
    const float inter_y1 = std::max(first.y1, second.y1);
    const float inter_x1 = std::max(first.x1, second.x1);
    const float inter_y2 = std::min(first.y2, second.y2);
    const float inter_x2 = std::min(first.x2, second.x2);
    const corner_box intersection{inter_y1, inter_x1, inter_y2, inter_x2};
    const float intersection_area = area_of(intersection);
    if (intersection_area <= 0.0F) {
        return 0.0F;
    }
    const float total = area_of(first) + area_of(second) - intersection_area;
    if (total <= 0.0F) {
        return 0.0F;
    }
    return intersection_area / total;
}

} // namespace

/**
 * @brief [en] Implements the public `infr_nms_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_nms_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_nms_f32(const infr_tensor* boxes, const infr_tensor* scores, const infr_nms_params* params,
                         std::int32_t* selected, std::uint32_t* selected_count, infr_workspace* workspace) {
    if (boxes == nullptr || scores == nullptr || params == nullptr || selected == nullptr ||
        selected_count == nullptr || workspace == nullptr || boxes->data == nullptr || scores->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!infr_detail::is_f32(boxes) || !infr_detail::is_f32(scores)) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (boxes->shape.rank != 2U || boxes->shape.dims[1] != 4U || scores->shape.rank != 1U ||
        scores->shape.dims[0] != boxes->shape.dims[0]) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::uint32_t count = boxes->shape.dims[0];
    if (count == 0U || params->max_output_size == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    /* The whole output is written on every success, so a caller that reuses the slot across frames
     * never reads the previous frame's tail. `-1` is the padding, which is also why the count is a
     * separate output: the list is fixed-length and the count is what says where it ends.
     *
     * 成功时整块输出都会写，于是跨帧复用同一个槽的调用方不会读到上一帧的尾巴。
     *
     * 填充值是 **`0`**，不是 `-1`：这是 TFLite 的填充值（G-298，量出来的）。带
     * `pad_to_max_output_size` 的 `NON_MAX_SUPPRESSION_V4` 把尾巴填零，而照它写的模型可能把这个
     * 槽直接喂给 `Gather`——`-1` 在这里是个更漂亮的哨兵值和一个错误的移植。计数是**另一个**输出，
     * 也只有它说明真下标到哪儿为止。 */
    for (std::uint32_t i = 0U; i < params->max_output_size; ++i) {
        selected[i] = 0;
    }
    *selected_count = 0U;

    /* The order lives in the workspace: `count` floats for the scores being sorted and `count`
     * floats for their indices, plus `count` more for the scratch of the insertion sort. No heap,
     * because this runs on targets where there is none.
     *
     * 顺序放在工作区里：`count` 个 float 放被排序的分数、`count` 个放它们的下标，再加 `count` 个给
     * 插入排序的临时区。不用堆，因为它跑在没有堆的目标上。 */
    const std::size_t mark = infr_workspace_mark(workspace);
    void* raw = nullptr;
    if (infr_workspace_alloc(workspace, static_cast<std::size_t>(count) * 3U * sizeof(float), alignof(float), &raw) !=
        INFR_OK) {
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    auto* order_scores = static_cast<float*>(raw);
    auto* order_indices = reinterpret_cast<std::int32_t*>(order_scores + count);
    std::uint32_t live = 0U;
    const auto* score_values = static_cast<const float*>(scores->data);
    /* The scores are gathered through the registered `copy` cell rather than a hand loop. It is the
     * one kernel this operator genuinely uses: the block move is exactly what `copy` is for, a
     * faster tier for `copy` makes this faster for free, and the matrix row can then say `uses:
     * [copy]` **truthfully** -- a row that named `mul`/`div` would be describing arithmetic this
     * operator does inline on scalars, which is not a composition.
     *
     * 分数经由已注册的 `copy` 格搬过去，而不是手写循环。这是本算子**真的**用到的唯一一个内核：整块
     * 搬移正是 `copy` 的用途，`copy` 换快档本算子就免费变快，而矩阵行也就可以**如实**写 `uses:
     * [copy]`——写 `mul`/`div` 的行描述的是本算子在标量上内联做的算术，那不叫组合。
     */
    /* The registry is initialised here rather than assumed initialised: this is a public entry
     * point, and a caller who has never run a graph gets `NOT_IMPLEMENTED` from an operator that is
     * in fact implemented. `concat` makes the same call for the same reason.
     *
     * 注册表在这里初始化，而不是假定已初始化：这是公开入口，一个从没跑过图的调用方会从一个**确实
     * 实现了的**算子上收到 `NOT_IMPLEMENTED`。`concat` 出于同一个理由做同一个调用。 */
    if (infr_kernel_init() != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const infr_kernel_desc* gather = infr_kernel_find_best("copy", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (gather == nullptr) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    {
        const void* copy_in[1] = {scores->data};
        void* copy_out[1] = {order_scores};
        if (gather->fn(copy_in, copy_out, count, nullptr) != INFR_OK) {
            (void)infr_workspace_release(workspace, mark);
            return INFR_ERR_NOT_IMPLEMENTED;
        }
    }
    for (std::uint32_t i = 0U; i < count; ++i) {
        /* The score threshold is applied before the sort, so the greedy loop never sees a candidate
         * it would have to skip -- and the fixture can pin the filtering and the suppression
         * separately.
         *
         * 分数阈值在排序之前生效，于是贪心循环永远见不到一个"还得跳过"的候选——夹具也就能把过滤与
         * 抑制分别钉住。 */
        if (score_values[i] < params->score_threshold) {
            continue;
        }
        order_scores[live] = score_values[i];
        order_indices[live] = static_cast<std::int32_t>(i);
        ++live;
    }
    /* Insertion sort, descending, **ties keep the lower index**: the comparison is `>` on the score
     * only, so equal scores never swap and the input order (ascending index) survives. A
     * `std::sort` with a `>=` comparator would make the answer depend on the sort's internals.
     *
     * 插入排序、降序，**同分保持下标小的在前**：比较只看分数且用 `>`，于是同分不交换、输入顺序（下标
     * 升序）得以保留。用 `>=` 比较器的 `std::sort` 会让答案依赖排序的内部实现。 */
    for (std::uint32_t i = 1U; i < live; ++i) {
        const float key_score = order_scores[i];
        const std::int32_t key_index = order_indices[i];
        std::uint32_t hole = i;
        while (hole > 0U && order_scores[hole - 1U] < key_score) {
            order_scores[hole] = order_scores[hole - 1U];
            order_indices[hole] = order_indices[hole - 1U];
            --hole;
        }
        order_scores[hole] = key_score;
        order_indices[hole] = key_index;
    }

    const auto* box_values = static_cast<const float*>(boxes->data);
    std::uint32_t kept = 0U;
    for (std::uint32_t a = 0U; a < live && kept < params->max_output_size; ++a) {
        const std::int32_t candidate = order_indices[a];
        bool suppressed = false;
        const corner_box box{box_values[(static_cast<std::size_t>(candidate) * 4U) + 0U],
                             box_values[(static_cast<std::size_t>(candidate) * 4U) + 1U],
                             box_values[(static_cast<std::size_t>(candidate) * 4U) + 2U],
                             box_values[(static_cast<std::size_t>(candidate) * 4U) + 3U]};
        for (std::uint32_t k = 0U; k < kept; ++k) {
            const std::int32_t chosen = selected[k];
            const corner_box other{box_values[(static_cast<std::size_t>(chosen) * 4U) + 0U],
                                   box_values[(static_cast<std::size_t>(chosen) * 4U) + 1U],
                                   box_values[(static_cast<std::size_t>(chosen) * 4U) + 2U],
                                   box_values[(static_cast<std::size_t>(chosen) * 4U) + 3U]};
            if (iou_of(box, other) > params->iou_threshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            selected[kept] = candidate;
            ++kept;
        }
    }
    *selected_count = kept;
    (void)infr_workspace_release(workspace, mark);
    return INFR_OK;
}
