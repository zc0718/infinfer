// Conan::ImportStart
#include <stdint.h>

#include "arm_neon_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] Registration of the NEON tier, empty on targets that do not select it.
 * @brief [zh] NEON 档位的注册；未选择该指令集的目标上为空。
 * @since 0.1.0
 */

/**
 * @brief [en] Register every NEON-tier row this build contains (none without `__ARM_NEON`).
 * @brief [zh] 注册本次构建包含的全部 NEON 档位行（无 `__ARM_NEON` 时为空）。
 * @return [en] INFR_OK, including the empty case; a registration error otherwise.
 * @return [zh] INFR_OK（空集也算），或注册过程中的错误。
 * @note [en] AArch64 always defines `__ARM_NEON`; AArch32 defines it only when the chosen FPU has NEON
 *            (the `armv7hf-linux` board's `neon-vfpv4` variant is the case that exercises this). The
 *            guard is the compiler's answer, so a build that cannot run the code also cannot
 *            advertise it.
 * @note [zh] AArch64 总是定义 `__ARM_NEON`；AArch32 只在所选 FPU 带 NEON 时定义（`armv7hf-linux`
 *            的 `neon-vfpv4` 变体正是覆盖这一点的用例）。守卫由编译器回答，因此跑不了的构建也登记不了。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_register_arm_neon(void) {
#if defined(__ARM_NEON)
    /* Which cells this tier carries is the matrix's answer; the one thing a row cannot say
   * for itself is that `dot` is the accumulator half of a quantized convolution -- see
   * `scalar/dot.c` for why `fc` cannot serve.
   *
   * 这一档覆盖哪些格由矩阵回答；行本身说不出的一件事是：`dot` 是量化卷积的累加器那一
   * 半，`fc` 顶不上的理由见 `scalar/dot.c`。 */
    static const infr_kernel_desc builtins[] = {
        /* INFR-REGISTRY:GENERATED-BEGIN (from src/kernel/matrix.yml; generated, do not edit) */
        {.name = "add",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_add_f16},
        {.name = "add",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_add_f32},
        {.name = "add",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_add_i8},
        {.name = "dequantize",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_dequantize_i8},
        {.name = "div",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_div_f32},
        {.name = "dot",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_dot_i8},
        {.name = "exp",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_exp_f32},
        {.name = "fc",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_fc_f16},
        {.name = "fc",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_fc_f32},
        {.name = "fc",
         .dtype = INFR_DTYPE_I16,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_fc_i16},
        {.name = "fc",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_fc_i8},
        {.name = "leaky_relu",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_leaky_relu_f32},
        {.name = "max",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_max_f16},
        {.name = "max",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_max_f32},
        {.name = "max",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_max_i8},
        {.name = "maximum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_maximum_f32},
        {.name = "minimum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_minimum_f32},
        {.name = "mul",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_mul_f16},
        {.name = "mul",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_mul_f32},
        {.name = "relu",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_relu_f16},
        {.name = "relu",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_relu_f32},
        {.name = "relu",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_relu_i8},
        {.name = "requant",
         .dtype = INFR_DTYPE_I32,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_requant_i32},
        {.name = "rsqrt",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_rsqrt_f32},
        {.name = "scale",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_scale_f16},
        {.name = "scale",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_scale_f32},
        {.name = "shift",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_shift_f32},
        {.name = "sigmoid",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_sigmoid_f32},
        {.name = "sub",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_sub_f32},
        {.name = "sub",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_sub_i8},
        {.name = "sum",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_sum_f16},
        {.name = "sum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_sum_f32},
        {.name = "tanh",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_ARM_NEON,
         .fn = infr_arm_neon_tanh_f32},
        /* INFR-REGISTRY:GENERATED-END */
    };
    uint32_t i;

    for (i = 0U; i < (uint32_t)(sizeof(builtins) / sizeof(builtins[0])); ++i) {
        infr_status status = infr_kernel_register(&builtins[i]);
        if (status != INFR_OK) {
            return status;
        }
    }
#endif
    return INFR_OK;
}
