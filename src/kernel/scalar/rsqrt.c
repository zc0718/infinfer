// Conan::ImportStart
#include <math.h>

#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Scalar rsqrt body: the reference definition of correctness for the `rsqrt` cell.
 * @brief [zh] 标量 rsqrt 体：`rsqrt` 格的正确性定义。
 * @since 0.2.0
 */

/* Scalar-only for the same reason `exp` is: the body is a libm call, so a hand-written vector body
 * would either repeat that call in a loop or carry a reciprocal-sqrt approximation with its own
 * accuracy contract. The second belongs to a vendor backend (ADR-007), not to a reference cell.
 *
 * `x == 0` is not special-cased: it yields +inf, which is the correct IEEE result and which the
 * caller avoids by adding epsilon before the call -- layer normalisation always does.
 *
 * 只声明 scalar 档，理由与 `exp` 相同：体是一次 libm 调用，手写向量体要么把同一个调用套进循环，
 * 要么自带一份倒数平方根近似的精度契约。后者属于厂商后端（ADR-007），不是参考格该做的事。
 *
 * `x == 0` 不做特殊处理：它给出 +inf，这是 IEEE 的正确结果，而调用方在调用前加 epsilon 就避开了它
 * —— layer normalization 总是会加。
 */

/**
 * @brief [en] Unquantized fp32 reciprocal square root over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 做非量化 fp32 倒数平方根。
 * @note [en] In-place is safe: element `i` is read before it is written and no element depends on
 *            another.
 * @note [zh] 就地安全：第 `i` 个元素先读后写，且元素之间没有依赖。
 * @since 0.2.0
 */
infr_status infr_scalar_rsqrt_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant) {
    const float *in;
    float *out;
    uint32_t i;

    (void)quant; /* Unquantized instance: parameters carry no meaning here. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    in = (const float *)inputs[0];
    out = (float *)outputs[0];
    for (i = 0; i < element_count; ++i) {
        out[i] = 1.0F / sqrtf(in[i]);
    }
    return INFR_OK;
}
