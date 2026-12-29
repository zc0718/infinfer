// Conan::ImportStart
#include <stdint.h>

#include <infinfer/kernel/kernel.h>

#include "../binary_args_internal.h"
// Conan::ImportEnd

/* Pointer checks plus the legal zero-length early exit shared by the m8
 * elementwise bodies. */
static inline infr_status infr_rvv_binary_f32_args(const void *const *inputs, void *const *outputs,
                                                   uint32_t element_count, const float **a, const float **b, float **y,
                                                   int *empty) {
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    *a = (const float *)inputs[0];
    *b = (const float *)inputs[1];
    *y = (float *)outputs[0];
    *empty = element_count == 0U ? 1 : 0;
    return INFR_OK;
}

/* The fp32 order is part of the contract, so it is pinned in the source rather
 * than in the build: every kernel and every composition accumulates in the
 * order written, never as a fused multiply-add. Clang honours the standard
 * pragma, GCC needs its own spelling, and MSVC does not contract unless asked.
 * Without the pin, Apple clang on arm64 fuses the tail of a dot product and the
 * bitwise comparison against the training reference fails by one ulp (gaps
 * G-231); the build files are the template's surface, which is why this cannot
 * be a compile flag here.
 *
 * fp32
 * 的求和顺序是契约的一部分，所以钉子下在源码里而不是构建里：每个内核与每个组合都按写下的顺序
 * 累加，绝不融成乘加。Clang 认标准 pragma，GCC 要它自己的写法，MSVC
 * 不主动融合。没有这个钉子， Apple clang 在 arm64 上会把点积尾部融成
 * FMA，与训练参考的逐位比较就差一个 ulp（gaps G-231）；
 * 构建文件属于模板的表面，这正是它不能在这里做成编译选项的原因。
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] Internal declarations of the RISC-V Vector tier bodies.
 * @brief [zh] RISC-V Vector 档位实现体的内部声明。
 * @note [en] Every declaration here is defined only when `__riscv_vector` is
 * set; the registration entry point exists in every build and registers nothing
 * without it.
 * @note [zh] 这里的每个声明都只在 `__riscv_vector`
 * 存在时才被定义；注册入口在所有构建里都存在， 但没有该扩展时它什么都不登记。
 * @since 0.1.0
 */

#ifndef INFR_SRC_KERNEL_RVV_INTERNAL_H
#define INFR_SRC_KERNEL_RVV_INTERNAL_H

#if defined(__riscv_vector)
#include <riscv_vector.h>

static inline vfloat32m8_t exp2_core(vfloat32m8_t x, float k_hi, float k_lo, size_t vl) {
    const vfloat32m8_t one = __riscv_vfmv_v_f_f32m8(1.0F, vl);
    const vfloat32m8_t y = __riscv_vfmul_vf_f32m8(x, k_hi, vl);
    const vfloat32m8_t err =
        __riscv_vfmacc_vf_f32m8(__riscv_vfneg_v_f32m8(__riscv_vfnmsac_vf_f32m8(y, k_hi, x, vl), vl), k_lo, x, vl);
    const vfloat32m8_t n = __riscv_vfcvt_f_x_v_f32m8(__riscv_vfcvt_x_f_v_i32m8(y, vl), vl);
    const vfloat32m8_t r = __riscv_vfadd_vv_f32m8(__riscv_vfsub_vv_f32m8(y, n, vl), err, vl);
    vfloat32m8_t p = __riscv_vfmv_v_f_f32m8(9.106921646765584e-07F, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(1.3215486790144309e-06F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(1.5252733804059841e-05F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.00015403530393381606F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.0013333558146428443F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.009618129107628477F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.05550410866482158F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.2402265069591007F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(__riscv_vfmv_v_f_f32m8(0.6931471805599453F, vl), r, p, vl);
    p = __riscv_vfmacc_vv_f32m8(one, p, r, vl);
    const vint32m8_t biased = __riscv_vadd_vx_i32m8(__riscv_vfcvt_x_f_v_i32m8(n, vl), 127, vl);
    const vfloat32m8_t scale = __riscv_vreinterpret_v_i32m8_f32m8(__riscv_vsll_vx_i32m8(biased, 23, vl));
    return __riscv_vfmul_vv_f32m8(p, scale, vl);
}

static inline vfloat32m8_t rvv_maxmin_f32m8(vfloat32m8_t va, vfloat32m8_t vb, size_t vl, int maximum) {
    const vbool4_t a_nan = __riscv_vmfne_vv_f32m8_b4(va, va, vl);
    const vbool4_t b_nan = __riscv_vmfne_vv_f32m8_b4(vb, vb, vl);
    vfloat32m8_t r = maximum ? __riscv_vfmax_vv_f32m8(va, vb, vl) : __riscv_vfmin_vv_f32m8(va, vb, vl);
    r = __riscv_vmerge_vvm_f32m8(r, va, a_nan, vl);
    r = __riscv_vmerge_vvm_f32m8(r, vb, b_nan, vl);
    return r;
}
#endif

/**
 * @brief [en] fp32 dot product: vector partial sums, one ordered fold, scalar
 * tail.
 * @brief [zh] fp32 点积：向量部分和、一次有序折叠、标量尾。
 * @note [en] Not bitwise: the reference accumulates in one float, so the
 * grouping differs.
 * @note [zh] 非逐位：参考实现用一个 float 累加，分组不同。
 * @since 0.1.0
 */
infr_status infr_rvv_fc_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);

/**
 * @brief [en] fp32 relu as `maximum_number(x, 0)`, which is the reference's `x
 * > 0 ? x : 0`.
 * @brief [zh] fp32 relu，写成 `maximum_number(x, 0)`，正是参考实现的 `x > 0 ? x
 * : 0`。
 * @since 0.1.0
 */
infr_status infr_rvv_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);

/**
 * @brief [en] fp32 maximum reduction: lane-wise maximum, then one ordered fold.
 * @brief [zh] fp32 最大值归约：逐车道取最大，再一次有序折叠。
 * @since 0.1.0
 */
infr_status infr_rvv_max_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] fp32 elementwise add, bitwise identical to the reference.
 * @brief [zh] fp32 逐元素加法，与参考实现逐位相同。
 * @since 0.1.0
 */
infr_status infr_rvv_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] fp32 elementwise multiply, bitwise identical to the reference.
 * @brief [zh] fp32 逐元素乘法，与参考实现逐位相同。
 * @since 0.1.0
 */
infr_status infr_rvv_mul_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] fp32 broadcast multiply by `inputs[1][0]`, bitwise identical.
 * @brief [zh] 按 `inputs[1][0]` 的 fp32 广播乘法，逐位相同。
 * @since 0.1.0
 */
infr_status infr_rvv_exp_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_rvv_tanh_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);
infr_status infr_rvv_rsqrt_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);
infr_status infr_rvv_max_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);

infr_status infr_rvv_sub_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_rvv_maximum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_rvv_minimum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_rvv_div_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_rvv_shift_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);
infr_status infr_rvv_leaky_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);

infr_status infr_rvv_scale_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] fp32 sum into one value: vector partial sums, one ordered fold,
 * scalar tail.
 * @brief [zh] fp32 求和到单值：向量部分和、一次有序折叠、标量尾。
 * @note [en] Not bitwise: same reason as the dot product.
 * @note [zh] 非逐位：与点积同一原因。
 * @since 0.1.0
 */
infr_status infr_rvv_sum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] int8 relu: `v > 0 ? v : 0` over one vector block, bitwise
 * identical.
 * @brief [zh] int8 relu：一个向量块上的 `v > 0 ? v : 0`，逐位相同。
 * @note [en] Integer maximum, unlike the fp32 row in this tier (see `relu.c`).
 * @note [zh] 整数取大，与本档位的 fp32 行不同（见 `relu.c`）。
 * @since 0.1.0
 */
infr_status infr_rvv_relu_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] fp32 to int8 quantize: IEEE divide, add zero point, round half
 * away from zero, clamp.
 * @brief [zh] fp32 到 int8 量化：IEEE 除法、加零点、半远离零舍入、钳位。
 * @note [en] The division is a real division: IEEE divide and
 * multiply-by-reciprocal differ in the last bit, and this kernel's answer is an
 * integer produced by rounding.
 * @note [zh] 这里用真除法：IEEE
 * 除法与"乘倒数"在末位上并不相等，而本内核的答案是舍入后的整数。
 * @since 0.1.0
 */
infr_status infr_rvv_quantize_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

/**
 * @brief [en] int8 to fp32 dequantize, bitwise equal to the reference.
 * @brief [zh] int8 到 fp32 反量化，与参考实现逐位相等。
 * @since 0.1.0
 */
infr_status infr_rvv_dequantize_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                   const infr_quant *quant);

/**
 * @brief [en] int16 dot product with an int64 accumulator, bitwise identical to
 * the reference.
 * @brief [zh] int64 累加的 int16 点积，与参考实现逐位相同。
 * @note [en] i16 -> i32 (multiply) -> i64 (accumulate): `vwmacc` would
 * accumulate in int32, the width this kernel exists to avoid (gaps G-52).
 * @note [zh] i16 -> i32（乘）-> i64（累加）：`vwmacc` 会累加进
 * int32，而那正是本内核要避开的宽度 （gaps G-52）。
 * @since 0.1.0
 */
infr_status infr_rvv_fc_i16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);

/**
 * @brief [en] int8 dot product with an int32 accumulator (widen to int16, then
 * `vwmacc`).
 * @brief [zh] int32 累加的 int8 点积（先加宽到 int16，再 `vwmacc`）。
 * @note [en] `vmacc.vv` on int8 lanes would wrap immediately; the product of
 * two int8 values is exact in int16, which is what makes the widening form both
 * correct and cheap.
 * @note [zh] 在 int8 车道上 `vmacc.vv` 会立刻回绕；两个 int8 的乘积在 int16
 * 里是精确的，这正是 加宽写法既正确又便宜的原因。
 * @since 0.1.0
 */
infr_status infr_rvv_fc_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                           const infr_quant *quant);

#endif /* INFR_SRC_KERNEL_RVV_INTERNAL_H */

/**
 * @brief [en] int8 dot product into an int32 accumulator; `quant` is ignored
 * (NULL is legal).
 * @brief [zh] int8 点积写进 int32 累加器；`quant` 被忽略（NULL 合法）。
 * @since 0.1.0
 */
infr_status infr_rvv_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);

infr_status infr_rvv_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);
infr_status infr_rvv_add_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_rvv_mul_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_rvv_scale_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);
infr_status infr_rvv_max_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_rvv_sum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_rvv_fc_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);
infr_status infr_rvv_add_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);
infr_status infr_rvv_sub_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);
