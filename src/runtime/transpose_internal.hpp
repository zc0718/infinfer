// Conan::ImportStart
#pragma once

#include <cstddef>
#include <stdint.h>

#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/tensor.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file transpose_internal.hpp
 *
 * @brief [en] The permutation a transpose resolves to; not part of the public API.
 * @brief [zh] 一次转置解析出的置换；不属于公开 API。
 * @note [en] In a header for the third time and the same reason: the **reverse** walks the same
 *            permutation the forward does. A duplicated or out-of-range `perm` entry is rejected
 *            rather than clamped, and that rule plus the "rank 0 means reverse the axes" default
 *            are what a second copy would get wrong.
 * @note [zh] 第三次放进头里，理由相同：**反向**走的是前向那份置换。重复或越界的 `perm` 项是被拒绝
 *            而不是夹取的，这条规则加上"`rank == 0` 表示各轴反转"的缺省，正是一份拷贝会搞错的地方。
 * @since 0.1.0
 */

namespace infr_detail {

/**
 * @brief [en] A permutation resolved against a concrete input rank.
 * @brief [zh] 针对具体输入秩解析后的置换。
 * @since 0.1.0
 */
struct transpose_plan {
    /**
     * @brief [en] Number of axes; 1..`INFR_TENSOR_MAX_RANK`.
     * @brief [zh] 轴数；1..`INFR_TENSOR_MAX_RANK`。
     */
    uint32_t rank;
    /**
     * @brief [en] Output extent of each axis.
     * @brief [zh] 每条轴的输出长度。
     */
    uint32_t out_dims[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] Input offset contributed by one step along output axis `a`.
     * @brief [zh] 沿输出轴 `a` 走一步所贡献的输入偏移。
     */
    ptrdiff_t in_delta[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] Total number of elements in the output.
     * @brief [zh] 输出元素总数。
     */
    size_t total;
};

/**
 * @brief [en] Resolve `params` against the input rank and check that it is a permutation.
 * @brief [zh] 用输入秩解析 `params`，并检查它确实是一个置换。
 * @param in_shape [en] Shape being transposed.
 * @param in_shape [zh] 被转置的形状。
 * @param params [en] Permutation; `rank == 0` means "reverse the axes".
 * @param params [zh] 置换；`rank == 0` 表示"各轴反转"。
 * @param plan [en] Receives the permutation; untouched on failure.
 * @param plan [zh] 接收置换；失败时不改动。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a rank that does not match, a duplicated entry or
 *         one outside the rank.
 * @return INFR_OK；秩不匹配、项重复或超出秩时 INFR_ERR_INVALID_ARGUMENT。
 * @since 0.1.0
 */
infr_status resolve_transpose_plan(const infr_shape& in_shape, const infr_transpose_params* params,
                                   transpose_plan* plan);

} // namespace infr_detail
