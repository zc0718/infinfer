// Conan::ImportStart
#include <stdint.h>

#include <infinfer/kernel/kernel.h>

#include "../binary_args_internal.h"
// Conan::ImportEnd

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
 * @ingroup group_x86
 * @file
 * @brief [en] Internal declarations of the x86 (SSE2) tier bodies.
 * @brief [zh] x86（SSE2）档位实现体的内部声明。
 * @note [en] Four lanes of `__m128`, the baseline every x86-64 machine has: no
 * ISA flag has to be negotiated for this tier to exist, which is why it is the
 * only vector tier that can be exercised by the host test run itself instead of
 * by a probe on another machine.
 * @note [zh] `__m128` 的四车道，是每台 x86-64
 * 都具备的基线：本档位不需要协商任何 ISA 开关就能存在，
 *            因此它是**唯一能在宿主测试里被真正执行**的向量档位，而不是靠另一台机器上的探针。
 * @since 0.1.0
 */

#ifndef INFR_SRC_KERNEL_X86_INTERNAL_H
#define INFR_SRC_KERNEL_X86_INTERNAL_H

/**
 * @brief [en] fp32 dot product: four-lane partial sums, horizontal fold, scalar
 * tail.
 * @brief [zh] fp32 点积：四车道部分和、水平折叠、标量尾。
 * @note [en] Not bitwise: the reference carries one running float, this carries
 * four.
 * @note [zh] 非逐位：参考只有一条流水和，这里有四条。
 * @since 0.1.0
 */
infr_status infr_x86_fc_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);

/**
 * @brief [en] fp32 relu as a comparison plus a select, bitwise identical to the
 * reference.
 * @brief [zh] fp32 relu 写成比较加选择，与参考实现逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);

/**
 * @brief [en] fp32 maximum reduction, first occurrence wins, bitwise identical.
 * @brief [zh] fp32 最大值归约，首次出现者胜，逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_max_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] fp32 elementwise add, bitwise identical to the reference.
 * @brief [zh] fp32 逐元素加法，与参考实现逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] int8 elementwise add against the row's shared zero point,
 * saturating.
 * @brief [zh] int8 逐元素加法，对着该行共用的零点，两端饱和。
 * @note [en] The sum is formed in int16 so `clamp(a + b - z)` sees the whole
 * integer sum.
 * @note [zh] 和在 int16 里算，好让 `clamp(a + b - z)` 看到完整整数和。
 * @since 0.1.0
 */
infr_status infr_x86_add_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);

/**
 * @brief [en] fp32 elementwise multiply, bitwise identical to the reference.
 * @brief [zh] fp32 逐元素乘法，与参考实现逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_mul_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] fp32 broadcast multiply by `inputs[1][0]`, bitwise identical.
 * @brief [zh] 按 `inputs[1][0]` 的 fp32 广播乘法，逐位相同。
 * @since 0.1.0
 */
infr_status infr_x86_scale_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] fp32 sum into one value: four-lane partial sums, horizontal fold,
 * scalar tail.
 * @brief [zh] fp32 求和到单值：四车道部分和、水平折叠、标量尾。
 * @note [en] Not bitwise: same reason as the dot product.
 * @note [zh] 非逐位：与点积同一原因。
 * @since 0.1.0
 */
infr_status infr_x86_sum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] int8 relu: `v > 0 ? v : 0` over one vector block, bitwise
 * identical.
 * @brief [zh] int8 relu：一个向量块上的 `v > 0 ? v : 0`，逐位相同。
 * @note [en] Integer maximum, unlike the fp32 row in this tier (see `relu.c`).
 * @note [zh] 整数取大，与本档位的 fp32 行不同（见 `relu.c`）。
 * @since 0.1.0
 */
infr_status infr_x86_relu_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] int8 dot product: SSE2 has no 8-bit multiply-add, so bytes are
 * widened to int16.
 * @brief [zh] int8 点积：SSE2 没有 8 位乘加，因此把字节扩宽成 int16。
 * @note [en] Requires a resolved `quant` (non-NONE kind and a positive requant
 * multiplier), exactly like the reference; an unresolved one is an argument
 * error, not a no-op.
 * @note [zh] 需要一个已解析的 `quant`（kind 非 NONE、requant
 * 乘数为正），与参考实现完全一致； 未解析的参数是参数错误，不是空操作。
 * @since 0.1.0
 */
infr_status infr_x86_fc_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                           const infr_quant *quant);

/**
 * @brief [en] int16 dot product with an int64 accumulator (the paired SSE2 form
 * would wrap).
 * @brief [zh] int64 累加的 int16 点积（SSE2 的成对形式会回绕）。
 * @note [en] See `fc_i16.c`: the obvious `_mm_madd_epi16` pairing overflows on
 * `-32768^2 + -32768^2` = 2^31, so each product is isolated with a zero lane
 * and widened to int64.
 * @note [zh] 见 `fc_i16.c`：显而易见的 `_mm_madd_epi16` 成对形式在 `-32768² +
 * -32768² = 2^31` 上回绕，所以每个乘积用零车道隔开、再扩成 int64。
 * @since 0.1.0
 */
infr_status infr_x86_fc_i16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);

#endif /* INFR_SRC_KERNEL_X86_INTERNAL_H */

/**
 * @brief [en] int8 dot product into an int32 accumulator; `quant` is ignored
 * (NULL is legal).
 * @brief [zh] int8 点积写进 int32 累加器；`quant` 被忽略（NULL 合法）。
 * @since 0.1.0
 */
infr_status infr_x86_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);

infr_status infr_x86_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);
infr_status infr_x86_add_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_x86_mul_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_x86_scale_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);
infr_status infr_x86_max_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_x86_sum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_x86_fc_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);
infr_status infr_x86_sub_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_x86_sub_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);
infr_status infr_x86_maximum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_x86_maximum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_x86_minimum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_x86_minimum_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);
infr_status infr_x86_minimum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_x86_div_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_x86_div_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);
infr_status infr_x86_leaky_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);
infr_status infr_x86_leaky_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);
infr_status infr_x86_max_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                            const infr_quant *quant);
