// Conan::ImportStart
#pragma once
#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/* The fp32 order is part of the contract, so it is pinned in the source rather than in the build:
 * every kernel and every composition accumulates in the order written, never as a fused
 * multiply-add. Clang honours the standard pragma, GCC needs its own spelling, and MSVC does not
 * contract unless asked. Without the pin, Apple clang on arm64 fuses the tail of a dot product and
 * the bitwise comparison against the training reference fails by one ulp (gaps G-231); the build
 * files are the template's surface, which is why this cannot be a compile flag here.
 *
 * fp32 的求和顺序是契约的一部分，所以钉子下在源码里而不是构建里：每个内核与每个组合都按写下的顺序
 * 累加，绝不融成乘加。Clang 认标准 pragma，GCC 要它自己的写法，MSVC 不主动融合。没有这个钉子，
 * Apple clang 在 arm64 上会把点积尾部融成 FMA，与训练参考的逐位比较就差一个 ulp（gaps G-231）；
 * 构建文件属于模板的表面，这正是它不能在这里做成编译选项的原因。
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

/*!
 * @ingroup group_arm_m
 * @file
 * @brief [en] Internal contract of the Cortex-M DSP tier: not public API.
 * @brief [zh] Cortex-M DSP 档位的内部契约，不是公开 API。
 * @since 0.1.0
 */

/**
 * @brief [en] int8 dot product using the DSP extension's paired multiply-accumulate.
 * @brief [zh] 用 DSP 扩展的成对乘加指令完成 int8 点积。
 * @note [en] Only declared when the translation unit is compiled for a core with
 *            `__ARM_FEATURE_DSP`; `infr_kernel_register_arm_m()` is what decides
 *            whether the registry ever sees this row.
 * @note [zh] 只在编译目标带 `__ARM_FEATURE_DSP` 时存在；是否进入注册表由
 *            `infr_kernel_register_arm_m()` 决定。
 * @since 0.1.0
 */
infr_status infr_arm_m_fc_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] int16 dot product using the DSP extension's dual multiply-accumulate into 64 bits.
 * @brief [zh] 用 DSP 扩展的成对乘加（64 位累加）完成 int16 点积。
 * @note [en] Declared under the same `__ARM_FEATURE_DSP` condition as the int8 row; the registry
 *            decides whether it is ever visible.
 * @note [zh] 与 int8 行同一个 `__ARM_FEATURE_DSP` 条件；是否可见由注册表决定。
 * @since 0.1.0
 */
infr_status infr_arm_m_fc_i16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);

/**
 * @brief [en] int8 ReLU using the SIMD32 half of the DSP extension (`SADD8` + `SEL`).
 * @brief [zh] 用 DSP 扩展的 SIMD32 部分（`SADD8` + `SEL`）完成 int8 的 ReLU。
 * @note [en] A different feature macro from the dot-product rows: byte-parallel arithmetic needs
 *            `__ARM_FEATURE_SIMD32`, and the registry row is conditional on it exactly as the
 *            other two are conditional on `__ARM_FEATURE_DSP`.
 * @note [zh] 与点积行的特性宏不同：按字节并行运算需要 `__ARM_FEATURE_SIMD32`，注册行以它为条件，
 *            就像另两行以 `__ARM_FEATURE_DSP` 为条件一样。
 * @since 0.1.0
 */
infr_status infr_arm_m_relu_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] int8 dot product into an int32 accumulator; `quant` is ignored (NULL is legal).
 * @brief [zh] int8 点积写进 int32 累加器；`quant` 被忽略（NULL 合法）。
 * @since 0.1.0
 */
infr_status infr_arm_m_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);
