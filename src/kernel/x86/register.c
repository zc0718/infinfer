// Conan::ImportStart
#include <stdint.h>

#include "x86_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_x86
 * @file
 * @brief [en] Registration of the x86 tier, empty on targets that do not select it.
 * @brief [zh] x86 档位的注册；未选择该指令集的目标上为空。
 * @since 0.1.0
 */

/**
 * @brief [en] Register every x86-tier row this build contains (none without `__SSE2__`).
 * @brief [zh] 注册本次构建包含的全部 x86 档位行（无 `__SSE2__` 时为空）。
 * @return [en] INFR_OK, including the empty case; a registration error otherwise.
 * @return [zh] INFR_OK（空集也算），或注册过程中的错误。
 * @note [en] Same posture as the other tiers: the tier is a capability of the build. SSE2 is
 *            baseline on x86-64 but not on 32-bit x86, so the guard is still the compiler's
 *            answer rather than an assumption about the host.
 * @note [zh] 与其他档位同一姿态：档位是构建能力。SSE2 在 x86-64 上是基线、在 32 位 x86 上不是，
 *            所以守卫仍由编译器回答，而不是对宿主作假设。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_register_x86(void) {
#if defined(__SSE2__)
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
         .tier = INFR_TIER_X86,
         .fn = infr_x86_add_f16},
        {.name = "add",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_add_f32},
        {.name = "add",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_add_i8},
        {.name = "div",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_div_f16},
        {.name = "div",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_div_f32},
        {.name = "dot",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_dot_i8},
        {.name = "fc", .dtype = INFR_DTYPE_F16, .quant = INFR_QUANT_NONE, .tier = INFR_TIER_X86, .fn = infr_x86_fc_f16},
        {.name = "fc", .dtype = INFR_DTYPE_F32, .quant = INFR_QUANT_NONE, .tier = INFR_TIER_X86, .fn = infr_x86_fc_f32},
        {.name = "fc",
         .dtype = INFR_DTYPE_I16,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_fc_i16},
        {.name = "fc",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_fc_i8},
        {.name = "leaky_relu",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_leaky_relu_f16},
        {.name = "leaky_relu",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_leaky_relu_f32},
        {.name = "max",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_max_f16},
        {.name = "max",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_max_f32},
        {.name = "max", .dtype = INFR_DTYPE_I8, .quant = INFR_QUANT_NONE, .tier = INFR_TIER_X86, .fn = infr_x86_max_i8},
        {.name = "maximum",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_maximum_f16},
        {.name = "maximum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_maximum_f32},
        {.name = "minimum",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_minimum_f16},
        {.name = "minimum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_minimum_f32},
        {.name = "minimum",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_minimum_i8},
        {.name = "mul",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_mul_f16},
        {.name = "mul",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_mul_f32},
        {.name = "relu",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_relu_f16},
        {.name = "relu",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_relu_f32},
        {.name = "relu",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_relu_i8},
        {.name = "scale",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_scale_f16},
        {.name = "scale",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_scale_f32},
        {.name = "sub",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_sub_f32},
        {.name = "sub",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_sub_i8},
        {.name = "sum",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_sum_f16},
        {.name = "sum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_X86,
         .fn = infr_x86_sum_f32},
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
