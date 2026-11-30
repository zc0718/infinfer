// Conan::ImportStart
#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] Internal entry points of the vendor tier.
 * @brief [zh] 厂商档的内部入口。
 * @since 0.2.0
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
 * @since 0.2.0
 */
infr_status infr_vendor_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] fp32 elementwise multiply through CMSIS-NN, identity clamp.
 * @brief [zh] 通过 CMSIS-NN 的 fp32 逐元素乘法，钳位取恒等。
 * @since 0.2.0
 */
infr_status infr_vendor_mul_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

#endif

#endif /* INFR_SRC_KERNEL_VENDOR_INTERNAL_H */
