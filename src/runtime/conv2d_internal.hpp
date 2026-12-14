// Conan::ImportStart
#pragma once

#include <stdint.h>

#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/tensor.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file conv2d_internal.hpp
 *
 * @brief [en] The geometry a convolution resolves to; not part of the public API.
 * @brief [zh] 一次卷积解析出的几何；不属于公开 API。
 * @note [en] It lives in a header for the same reason `slice_internal.hpp` does: the **reverse**
 *            needs the geometry the forward used. `pad_bottom`/`pad_right` defaulting to
 *            `pad_h`/`pad_w`, and the `out_extent_asym` floor, are the two rules that decide which
 *            input element a given output tap reads -- a second copy in the training unit would
 *            disagree with the first exactly on the asymmetric-padding case those fields exist for.
 * @note [zh] 它放在头里的理由与 `slice_internal.hpp` 相同：**反向**需要前向用过的同一份几何。
 *            `pad_bottom`/`pad_right` 缺省等于 `pad_h`/`pad_w`，以及 `out_extent_asym` 的向下取整，
 *            是两条决定"某个输出抽头读哪个输入元素"的规则——训练单元里的第二份拷贝会恰好在这些
 *            字段存在的非对称填充情形上与第一份不一致。
 * @since 0.1.0
 */

namespace infr_detail {

/**
 * @brief [en] A convolution resolved against concrete tensors.
 * @brief [zh] 针对具体张量解析后的卷积几何。
 * @note [en] The filter layout is `[out_c, kh, kw, in_per_group]`, not the `[kh, kw, in, out]` an
 *            exporter writes: the importer transposes one into the other, and every loop here is
 *            written against this one.
 * @note [zh] 滤波器布局是 `[out_c, kh, kw, in_per_group]`，不是导出器写下的 `[kh, kw, in, out]`：
 *            转换由导入器完成，而这里每个循环都是按前者写的。
 * @since 0.1.0
 */
struct conv_plan {
    uint32_t in_h;
    uint32_t in_w;
    uint32_t in_c;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t out_c;
    uint32_t kh;
    uint32_t kw;
    uint32_t stride_h;
    uint32_t stride_w;
    uint32_t pad_h;
    uint32_t pad_w;
    uint32_t pad_bottom;
    uint32_t pad_right;
    /* The spacing between taps. 1 is a dense window; anything larger is a dilated one, and the
     * geometry has to use the **effective** kernel `(k - 1) * d + 1` rather than `k`.
     *
     * 抽头之间的间隔。1 是稠密窗口，更大的值就是扩张窗口，几何必须用**有效核**
     * `(k - 1) * d + 1` 而不是 `k`。 */
    uint32_t dilation_h;
    uint32_t dilation_w;
    /* 1 when both dilations are 1: every bulk-move path is exact only at unit spacing.
     *
     * 两个 dilation 都为 1 时是 1：所有批量移动的路径只在单位间隔下精确。 */
    uint32_t dense_window;
    uint32_t groups;
    uint32_t in_per_group;
    uint32_t out_per_group;
    uint32_t window_len;      /* kh * kw * in_per_group: the dot-product length */
    int32_t input_zero_point; /* the quantised zero the padding has to mean */
};

/**
 * @brief [en] Resolve `params` against the three tensors and derive the geometry.
 * @brief [zh] 用 `params` 与三个张量推导几何。
 * @param input [en] Rank-4 NHWC input; batch must be 1.
 * @param input [zh] 4 维 NHWC 输入；批必须为 1。
 * @param filter [en] Rank-4 `[out_c, kh, kw, in_per_group]` filter.
 * @param filter [zh] 4 维 `[out_c, kh, kw, in_per_group]` 滤波器。
 * @param params [en] Geometry; cross-checked against the tensors, never trusted.
 * @param params [zh] 几何参数；与张量核对，绝不直接相信。
 * @param output [en] Rank-4 NHWC output; its extents must match what the geometry implies.
 * @param output [zh] 4 维 NHWC 输出；其尺寸必须与几何推出的结果一致。
 * @param plan [en] Receives the geometry; untouched on failure.
 * @param plan [zh] 接收几何；失败时不改动。
 * @return INFR_OK; INFR_ERR_UNSUPPORTED for a rank, batch or grouping outside the declared
 *         subset; INFR_ERR_INVALID_ARGUMENT when the tensors and the parameters disagree.
 * @return INFR_OK；秩、批或分组超出声明子集时 INFR_ERR_UNSUPPORTED；张量与参数不一致时
 *         INFR_ERR_INVALID_ARGUMENT。
 * @since 0.1.0
 */
infr_status build_conv_plan(const infr_tensor* input, const infr_tensor* filter, const infr_conv2d_params* params,
                            const infr_tensor* output, conv_plan* plan);

} // namespace infr_detail
