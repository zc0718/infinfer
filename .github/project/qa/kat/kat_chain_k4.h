// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `k4_slice` chain: the first **composed** operator driven by the blob's own node table.
 * @brief [zh] `k4_slice` 链：第一个由 blob 自己的节点表驱动的**组合**算子。
 * @note [en] Every chain before this one exercised a kernel or a convolution; `slice` is the first
 *            operator whose work is a loop of `copy` calls, so the target run also proves that the
 *            runtime's run-coalescing survives a hand-built node table.
 * @note [zh] 此前的链跑的都是内核或卷积；`slice` 是第一个"工作就是若干次 `copy`"的算子，所以目标
 *            端的这次运行还顺带证明：运行时的段合并在一张手工搭出来的节点表上依然成立。
 * @note [en] The expectation is produced by the generator's own list slicing, not by this chain and
 *            not by the host executor -- a target that agreed with a host run of the same code
 *            would only prove the two agree.
 * @note [zh] 期望值由生成器自己的列表切片产生，既不是本链、也不是宿主执行器——与"同一份代码的宿主
 *            运行"相符只能证明两者一致。
 * @since 0.2.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] Buffers the chain fills; the checked tensor is the whole output.
 * @brief [zh] 链填写的缓冲区；被校验的张量就是整个输出。
 * @since 0.2.0
 */
typedef struct kat_k4_result {
    /**
     * @brief [en] The sliced tensor: `[2,2,4]` floats, copied out of the arena.
     * @brief [zh] 切片后的张量：`[2,2,4]` 个 float，从 arena 里拷出。
     */
    float out[16];
} kat_k4_result;

/**
 * @brief [en] Run the graph; the blob executor's status, not a boolean.
 * @brief [zh] 运行整张图；返回 blob 执行器的状态码而不是布尔值。
 * @since 0.2.0
 */
int kat_k4_run(kat_k4_result *result);

/**
 * @brief [en] Length in bytes of the checked tensor.
 * @brief [zh] 被校验张量的字节数。
 * @since 0.2.0
 */
unsigned kat_k4_expect_len(void);

/**
 * @brief [en] Copy the checked tensor as raw bytes, for a memcmp downstream.
 * @brief [zh] 把被校验张量按裸字节拷出，供下游 memcmp。
 * @since 0.2.0
 */
void kat_k4_expect(const kat_k4_result *result, unsigned char *out);

#ifdef __cplusplus
}
#endif
