// Conan::ImportStart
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
 * @ingroup group_vendor
 * @file
 * @brief [en] Internal entry points of the vendor tier.
 * @brief [zh] 厂商档的内部入口。
 * @since 0.1.0
 */

#ifndef INFR_SRC_KERNEL_VENDOR_INTERNAL_H
#define INFR_SRC_KERNEL_VENDOR_INTERNAL_H

/* The bodies are compiled only where the vendor library was built with its float path. The rows in
 * `register.c` are guarded by the same two conditions, so "the declaration exists" and "the row
 * exists" cannot disagree.
 *
 * 主体只在厂商库带着 float 路径构建时才编译。`register.c` 里的行由同样两个条件守卫，于是"声明
 * 存在"与"行存在"不会互相矛盾。 */
#if defined(INFR_WITH_CMSIS_NN) && defined(ARM_NN_ENABLE_F32) && ARM_NN_ENABLE_F32

/**
 * @brief [en] fp32 elementwise add through CMSIS-NN, identity clamp.
 * @brief [zh] 通过 CMSIS-NN 的 fp32 逐元素加法，钳位取恒等。
 * @since 0.1.0
 */
infr_status infr_vendor_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] fp32 elementwise multiply through CMSIS-NN, identity clamp.
 * @brief [zh] 通过 CMSIS-NN 的 fp32 逐元素乘法，钳位取恒等。
 * @since 0.1.0
 */
infr_status infr_vendor_mul_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

#endif

#endif /* INFR_SRC_KERNEL_VENDOR_INTERNAL_H */
