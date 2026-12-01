// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] What the compiled-in backend can do, asked at run time.
 * @brief [zh] 运行期询问"编进来的后端能做什么"。
 * @note [en] Why a capability API instead of a tier. A vendor library such as CMSIS-NN is
 *            shape-driven (`n, h, w, c`), while this library's kernel contract is deliberately
 *            shape-free (`inputs, outputs, element_count, quant`). A vendor body therefore cannot be
 *            a drop-in kernel for most operators, and registering one anyway would be a claim the
 *            matrix has not declared. So the vendor side is reached through these two questions --
 *            "is a backend there" and "run this one operation" -- and the composed layers decide
 *            when to ask. The functions exist in both configurations; the vendor library only
 *            changes what they answer.
 * @note [zh] 为什么是能力接口而不是档位。CMSIS-NN 这类厂商库是**带形状**的（`n, h, w, c`），
 *            而本库的 kernel 契约刻意**无形状**（`inputs, outputs, element_count, quant`）。因此
 *            厂商实现体对大多数算子做不到"直接当内核"，硬登记一条还会声称矩阵并未声明的格子。
 *            所以厂商侧通过这两个问题到达——"有没有后端""跑这一个操作"——由组合层决定何时询问。
 *            两个函数在两种配置下都存在，厂商库改变的只是它们回答什么。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] 1 when this build carries a vendor backend, 0 otherwise.
 * @brief [zh] 本次构建带有厂商后端时返回 1，否则 0。
 * @since 0.1.0
 */
int infr_backend_present(void);

/**
 * @brief [en] One fully connected output: `out[0] = sum(x[i] * w[i])`, run on the vendor backend.
 * @brief [zh] 一个全连接输出：`out[0] = sum(x[i] * w[i])`，跑在厂商后端上。
 * @param x [en] Input row, `count` floats.
 * @param x [zh] 输入行，`count` 个 float。
 * @param w [en] Weight row, `count` floats.
 * @param w [zh] 权重行，`count` 个 float。
 * @param count [en] Inner dimension; 0 yields `out[0] = 0`.
 * @param count [zh] 内维长度；为 0 时 `out[0] = 0`。
 * @param out [en] Receives the single result.
 * @param out [zh] 接收唯一的结果。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments; INFR_ERR_NOT_IMPLEMENTED when no
 *         backend is compiled in, or when the vendor call would need a scratch buffer this layer
 *         cannot provide yet.
 * @note [en] This is the smallest honest use of a shape-driven library: one output neuron is
 *            `M = 1`, which needs no packing and no scratch. It exists to prove the link and the
 *            numbers, not to be faster than the scalar body -- the composed layer still calls the
 *            per-row kernel, and the vendor path only pays off once a whole batch crosses the
 *            boundary at once.
 * @note [zh] 这是对带形状的库最小而诚实的用法：一个输出神经元就是 `M = 1`，不需要打包、也不需要
 *            临时缓冲。它的存在是为了证明链接与数值，而不是比标量体更快——组合层仍然逐行调用
 *            内核，厂商路径只有在整批一起过边界时才有收益。
 * @since 0.1.0
 */
infr_status infr_backend_fc_dot_f32(const float *x, const float *w, uint32_t count, float *out);

#ifdef __cplusplus
}
#endif
