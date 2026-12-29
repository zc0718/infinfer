// Conan::ImportStart
#include <stdint.h>

#include "rvv_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_rvv
 * @file
 * @brief [en] Registration of the RVV tier, empty on targets that do not select it.
 * @brief [zh] RVV 档位的注册；未选择该指令集的目标上为空。
 * @since 0.1.0
 */

/**
 * @brief [en] Register every RVV-tier row this build contains (none without `__riscv_vector`).
 * @brief [zh] 注册本次构建包含的全部 RVV 档位行（无 `__riscv_vector` 时为空）。
 * @return [en] INFR_OK, including the empty case; a registration error otherwise.
 * @return [zh] INFR_OK（空集也算），或注册过程中的错误。
 * @note [en] Same posture as the other tiers: the tier is a capability of the build. GCC
 *            defines `__riscv_vector` only for `-march=...v...`, so a build that cannot run
 *            the code cannot advertise it either, and `infr_kernel_find` reports the absence.
 * @note [zh] 与其他档位同一姿态：档位是构建能力。GCC 只在 `-march=...v...` 时定义
 *            `__riscv_vector`，因此跑不了这段代码的构建也登记不了，缺席由
 *            `infr_kernel_find` 如实报出。
 * @note [en] fp32 rows here are **not** bit-identical to the reference in the two reductions
 *            (the dot product and the sum) and **are** bit-identical in the four elementwise
 *            kernels. Judge them with the parity harness, which already draws that line.
 * @note [zh] 这里的 fp32 行在两个归约（点积与求和）上**不是**逐位相同，在四个逐元素内核上
 *            **是**逐位相同。判定用 parity 骨架——它本来就把这条界线画好了。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_register_rvv(void) {
#if defined(__riscv_vector)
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
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_add_f16},
        {.name = "add",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_add_f32},
        {.name = "add",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_add_i8},
        {.name = "dequantize",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_dequantize_i8},
        {.name = "div",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_div_f32},
        {.name = "dot",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_dot_i8},
        {.name = "exp",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_exp_f32},
        {.name = "fc", .dtype = INFR_DTYPE_F16, .quant = INFR_QUANT_NONE, .tier = INFR_TIER_RVV, .fn = infr_rvv_fc_f16},
        {.name = "fc", .dtype = INFR_DTYPE_F32, .quant = INFR_QUANT_NONE, .tier = INFR_TIER_RVV, .fn = infr_rvv_fc_f32},
        {.name = "fc",
         .dtype = INFR_DTYPE_I16,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_fc_i16},
        {.name = "fc",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_fc_i8},
        {.name = "leaky_relu",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_leaky_relu_f32},
        {.name = "max",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_max_f16},
        {.name = "max",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_max_f32},
        {.name = "max", .dtype = INFR_DTYPE_I8, .quant = INFR_QUANT_NONE, .tier = INFR_TIER_RVV, .fn = infr_rvv_max_i8},
        {.name = "maximum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_maximum_f32},
        {.name = "minimum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_minimum_f32},
        {.name = "mul",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_mul_f16},
        {.name = "mul",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_mul_f32},
        {.name = "quantize",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_quantize_f32},
        {.name = "relu",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_relu_f16},
        {.name = "relu",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_relu_f32},
        {.name = "relu",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_relu_i8},
        {.name = "rsqrt",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_rsqrt_f32},
        {.name = "scale",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_scale_f16},
        {.name = "scale",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_scale_f32},
        {.name = "shift",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_shift_f32},
        {.name = "sub",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_sub_f32},
        {.name = "sub",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_sub_i8},
        {.name = "sum",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_sum_f16},
        {.name = "sum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_sum_f32},
        {.name = "tanh",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_RVV,
         .fn = infr_rvv_tanh_f32},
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
