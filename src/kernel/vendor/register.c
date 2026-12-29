// Conan::ImportStart
#include <infinfer/kernel/kernel.h>

#include "vendor_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] The vendor tier's registration entry: rows exist only when a vendor library is on.
 * @brief [zh] 厂商档的注册入口：只有启用了厂商库，行才存在。
 * @since 0.1.0
 */

/* The tier is a fixed member of `infr_tier`, but the *rows* are not: they exist only when a
 * vendor library was configured **and** that library was built with the path the body needs.
 * Both conditions are compile-time, so "the option is off" removes the rows from the binary
 * rather than leaving them to fail at call time.
 *
 * 档位是 `infr_tier` 的固定成员，但**行**不是：只有当配置了厂商库、**并且**那个库带上了主体
 * 需要的那条路径时，行才存在。两个条件都是编译期的，所以"选项关掉"是把行从二进制里去掉，而不
 * 是留到调用时才失败。
 */

/**
 * @brief [en] Register the vendor rows; a no-op returning INFR_OK when no vendor library is on.
 * @brief [zh] 注册厂商行；没有启用任何厂商库时是返回 INFR_OK 的空操作。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_register_vendor(void) {
#if defined(INFR_WITH_CMSIS_NN) && defined(ARM_NN_ENABLE_F32) && ARM_NN_ENABLE_F32
    /* The rows live here, next to every other tier's, because "which cells does this tier carry"
     * is a fact about the tier and not about one vendor library's file layout.
     *
     * 行写在这里，与其它每一档的行放在一起，因为"这一档覆盖哪些格"是关于档位的事实，而不是关于
     * 某个厂商库的文件布局。
     */
    static const infr_kernel_desc builtins[] = {
        {.name = "add",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_VENDOR,
         .fn = infr_vendor_add_f32},
        {.name = "mul",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_VENDOR,
         .fn = infr_vendor_mul_f32},
    };
    uint32_t i;
    infr_status status;

    for (i = 0; i < (uint32_t)(sizeof(builtins) / sizeof(builtins[0])); ++i) {
        status = infr_kernel_register(&builtins[i]);
        if (status != INFR_OK) {
            return status;
        }
    }
#endif
    return INFR_OK;
}
