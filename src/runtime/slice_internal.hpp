// Conan::ImportStart
#pragma once

#include <cstddef>
#include <stdint.h>

#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/tensor.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file slice_internal.hpp
 *
 * @brief [en] The window a `slice` resolves to; not part of the public API.
 * @brief [zh] 一次 `slice` 解析出的窗口；不属于公开 API。
 * @note [en] It lives in a header because the **reverse** needs the same window the forward
 *            walks: `graph_train` writes `dy` back through `base` and `in_delta` exactly as the
 *            forward reads through them. The clamping rules in `resolve_slice_plan` (negative
 *            indices counted from the end, `INT64_MAX` meaning "to the end", out-of-range clamped
 *            rather than refused) are the reason this is shared instead of re-derived -- a second
 *            copy of those three lines would disagree with the first on exactly the exported graphs
 *            that use them.
 * @note [zh] 它放在头里，是因为**反向**需要前向走过的同一个窗口：`graph_train` 沿 `base` 与
 *            `in_delta` 把 `dy` 写回去，与前向沿它们读进来是同一对数字。`resolve_slice_plan`
 *            里的夹取规则（负下标从末尾数、`INT64_MAX` 表示"到末尾"、越界夹进轴内而不是拒绝）
 *            正是"共享而不是重推"的理由——那三行的第二份拷贝会恰好在使用它们的那些导出图上与
 *            第一份不一致。
 * @since 0.1.0
 */

namespace infr_detail {

/**
 * @brief [en] A slice resolved against a concrete input shape.
 * @brief [zh] 针对具体输入形状解析后的切片。
 * @since 0.1.0
 */
struct slice_plan {
    /**
     * @brief [en] Number of axes in the input.
     * @brief [zh] 输入的轴数。
     */
    uint32_t rank;
    /**
     * @brief [en] Output extent of each axis.
     * @brief [zh] 每条轴的输出长度。
     */
    uint32_t out_dims[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] Input offset contributed by one step along each output axis.
     * @brief [zh] 沿每条输出轴走一步所贡献的输入偏移。
     */
    ptrdiff_t in_delta[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] Input offset of the first output element.
     * @brief [zh] 第一个输出元素的输入偏移。
     */
    ptrdiff_t base;
    /**
     * @brief [en] Total number of output elements.
     * @brief [zh] 输出元素总数。
     */
    size_t total;
};

/**
 * @brief [en] Resolve `params` against `in_shape` and derive the plan.
 * @brief [zh] 用 `in_shape` 解析 `params` 并推导 plan。
 * @param in_shape [en] Shape of the tensor being cut.
 * @param in_shape [zh] 被切的那个张量的形状。
 * @param params [en] Window; the axes it names must be distinct and inside the rank.
 * @param params [zh] 窗口；它点名的轴必须互不相同且落在秩内。
 * @param plan [en] Receives the window; untouched on failure.
 * @param plan [zh] 接收窗口；失败时不改动。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a rank or axis that cannot be cut;
 *         INFR_ERR_UNSUPPORTED for a step below 1.
 * @return INFR_OK；秩或轴不可切时 INFR_ERR_INVALID_ARGUMENT；步长小于 1 时
 *         INFR_ERR_UNSUPPORTED。
 * @note [en] Walking a plan is `advance_odometer` with `out_dims` and `in_delta`, which is what the
 *            forward does; a caller that reverses the operator uses the same pair in the same order.
 * @note [zh] 走一份 plan 就是拿 `out_dims` 与 `in_delta` 调 `advance_odometer`，前向正是这么做的；
 *            反向这个算子的调用方用的是同一对、同一个顺序。
 * @since 0.1.0
 */
infr_status resolve_slice_plan(const infr_shape& in_shape, const infr_slice_params* params, slice_plan* plan);

} // namespace infr_detail
