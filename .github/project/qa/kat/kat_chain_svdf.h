// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `svdf` chain: a singular-value filter through the C executor, twice, on the target.
 * @brief [zh] `svdf` 链：奇异值滤波器经 C 执行器，在目标端跑**两次**。
 * @note [en] The two calls share one arena, and that sharing is the evidence: the second expectation
 *            is only reachable if the first call advanced the state the blob declared as an operand.
 *            A target that cleared its arena between calls would pass the first and fail the second.
 * @note [zh] 两次调用共用同一块 arena，而这种共用就是证据本身：只有第一次调用推进了 blob 声明为操作数的
 *            状态，第二个期望值才可能达到。在调用之间清空 arena 的目标端会过第一次、挂第二次。
 * @note [en] Every value is a small integer or half-integer, so the arithmetic is exact and the
 *            comparison is byte equality against the generator's reference.
 * @note [zh] 每个值都是小整数或半整数，所以算术精确，比较是对着生成器那份参考的逐字节相等。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] Buffers the chain fills; both calls' outputs are checked.
 * @brief [zh] 链填写的缓冲区；两次调用的输出都会被校验。
 * @since 0.1.0
 */
typedef struct kat_svdf_result {
    /**
     * @brief [en] The first call's units, then the second call's.
     * @brief [zh] 先第一次调用的单元，再第二次的。
     */
    float out[4];
} kat_svdf_result;

/**
 * @brief [en] Run the graph twice over the same arena; the blob executor's status, not a boolean.
 * @brief [zh] 在同一块 arena 上跑两遍图；返回 blob 执行器的状态码而不是布尔值。
 * @since 0.1.0
 */
int kat_svdf_run(kat_svdf_result *result);

/**
 * @brief [en] Length in bytes of the checked tensor.
 * @brief [zh] 被校验张量的字节数。
 * @since 0.1.0
 */
unsigned kat_svdf_expect_len(void);

/**
 * @brief [en] Copy the checked tensor as raw bytes, for a memcmp downstream.
 * @brief [zh] 把被校验张量按裸字节拷出，供下游 memcmp。
 * @since 0.1.0
 */
void kat_svdf_expect(const kat_svdf_result *result, unsigned char *out);

#ifdef __cplusplus
}
#endif
