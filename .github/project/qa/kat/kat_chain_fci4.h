// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `fc_i4group` chain: a blob whose weights are **packed four bits wide**, decoded by the
 * test-side reader's own arithmetic and multiplied by the same `fc` every other chain uses.
 * @brief [zh] `fc_i4group` 链：权重**四比特打包**的 blob，由测试侧读取器自己的算术解出，再由其它
 * 链同样用的 `fc` 相乘。
 * @note [en] The verdict is counters rather than bytes, for the reason the detector chain gives: the
 * answer is a float dot product, and a driver-side `memcmp` would hold a target's rounding to the
 * host's. The chain applies the fixture's own `1e-4` rule instead -- and that rule cannot hide a
 * wrong code, because the smallest step an int4 code can move a weight is one whole scale
 * (`0.02` here), twenty times the tolerance.
 * @brief [zh] 判定是计数而不是字节，理由与检测器链相同：答案是浮点点积，驱动侧的 `memcmp` 会把目标
 * 端的舍入绑到宿主上。链改用夹具自己那条 `1e-4` 规则——而它藏不住解错的码，因为一个 int4 码最小
 * 只能把权重挪动一个整 scale（此处 `0.02`），是容差的二十倍。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] What the chain checked: how many elements it compared and which one first disagreed.
 * @brief [zh] 链检查了什么：比了多少个元素，以及第一个不相等的是哪个。
 * @since 0.1.0
 */
typedef struct kat_fci4_result {
    /**
     * @brief [en] Elements compared -- zero means the graph produced nothing to check.
     * @brief [zh] 参与比较的元素个数——为零表示图什么都没产出可查的。
     */
    unsigned compared;
    /**
     * @brief [en] Set when the graph named an output the chain could not find.
     * @brief [zh] 图点名的输出链找不到时置位。
     */
    unsigned missing;
    /**
     * @brief [en] Index of the first element outside the tolerance, or `~0u`.
     * @brief [zh] 第一个超出容差的元素下标，或 `~0u`。
     */
    unsigned mismatched;
    /**
     * @brief [en] Output elements the graph actually produced; the driver requires it non-zero, so
     * an image that compared nothing cannot look green.
     * @brief [zh] 图真正产出的输出元素数；驱动要求它非零，于是"什么都没比"的镜像不可能显绿。
     */
    unsigned long elements;
} kat_fci4_result;

/**
 * @brief [en] Run the graph; the blob executor's status, not a boolean.
 * @brief [zh] 运行整张图；返回 blob 执行器的状态码而不是布尔值。
 * @since 0.1.0
 */
int kat_fci4_run(kat_fci4_result *out);

#ifdef __cplusplus
}
#endif
