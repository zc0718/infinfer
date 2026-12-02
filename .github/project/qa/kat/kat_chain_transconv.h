// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `transconv` chain: a transpose convolution through the C executor, on the target.
 * @brief [zh] `transconv` 链：转置卷积经 C 执行器在目标端跑通。
 * @note [en] The graph is one operator plus its input: a 3x4x2 map grown to 5x7x3 by a 3x3 filter
 *            with stride two and one pixel of padding on every side. It is the first on-target
 *            evidence that the packed geometry in a node decodes into the convolution it was packed
 *            from -- the four words are taken apart here by the executor, not by the generator that
 *            wrote them.
 * @note [zh] 图是一个算子加它的输入：3×4×2 的图用 3×3 滤波器、步长 2、四周各一像素填充长到 5×7×3。
 *            这是"节点里打包的几何能解码回它被打包时那个卷积"在目标端的第一份证据——四个字是在执行器里
 *            拆开的，不是在写下它们的生成器里。
 * @note [en] Every weight is a small integer, so the arithmetic is exact and the comparison is
 *            **equality**: the chain compares its own bytes against the generator's reference, not
 *            against a host run of itself.
 * @note [zh] 每个权重都是小整数，所以算术精确、比较是**相等**：链把自己的字节对着生成器那份参考比，
 *            而不是对着自己的宿主运行。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] Buffers the chain fills; the checked tensor is the 5x7x3 output.
 * @brief [zh] 链填写的缓冲区；被校验的张量是 5×7×3 的输出。
 * @since 0.1.0
 */
typedef struct kat_transconv_result {
    /**
     * @brief [en] One output element per position of the grown map.
     * @brief [zh] 放大后那张图的每个位置一个输出元素。
     */
    float out[105];
} kat_transconv_result;

/**
 * @brief [en] Run the graph once; the blob executor's status, not a boolean.
 * @brief [zh] 跑一遍图；返回 blob 执行器的状态码而不是布尔值。
 * @since 0.1.0
 */
int kat_transconv_run(kat_transconv_result *result);

/**
 * @brief [en] Length in bytes of the checked tensor.
 * @brief [zh] 被校验张量的字节数。
 * @since 0.1.0
 */
unsigned kat_transconv_expect_len(void);

/**
 * @brief [en] Copy the checked tensor as raw bytes, for a memcmp downstream.
 * @brief [zh] 把被校验张量按裸字节拷出，供下游 memcmp。
 * @since 0.1.0
 */
void kat_transconv_expect(const kat_transconv_result *result, unsigned char *out);

#ifdef __cplusplus
}
#endif
