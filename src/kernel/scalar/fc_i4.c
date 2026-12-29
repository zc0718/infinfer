// Conan::ImportStart
#include <stddef.h>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_kernel
 * @file fc_i4.c
 *
 * @brief [en] The **fused** four-bit dot: an f32 activation multiplied by a weight row that is
 * unpacked inside the loop, with one scale per group of the reduction axis.
 * @brief [zh] **融合**的四比特点积：f32 激活乘以一行权重，而那行权重在循环内部解包，归约轴上每组
 * 一个 scale。
 * @note [en] Why this exists next to `dequantize_i4`: that node materialises the matrix, and the
 * measurement says what that costs. Decoding first and multiplying afterwards is `14/B + 1.52`
 * instructions per MAC on cortex-a55, whose floor is the f32 dot itself (1.52) -- above the int8 row
 * it would replace (0.7658), at every batch. Unpacking inside the dot is the shape that was measured
 * at **+24.5%** over int8, and this is that shape as a body.
 * @note [zh] 为什么它与 `dequantize_i4` 并列存在：那个节点把矩阵**物化**，而读数说明了代价——先解码
 * 再相乘在 cortex-a55 上是 `14/B + 1.52` 条/MAC，下确界就是 f32 点积本身（1.52），在**任何** batch
 * 上都高于它要替代的 int8 行（0.7658）。把解包放进点积里，才是量到 **+24.5%** 的那个形状，而这个体
 * 就是那个形状。
 * @since 0.1.0
 */

static infr_status scalar_fc_i4_group(const int8_t *packed, const float *x, float *out, uint32_t n, const float *scales,
                                      uint32_t group_size) {
    float acc = 0.0F;
    uint32_t i;

    if (packed == NULL || x == NULL || out == NULL || scales == NULL || group_size == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (i = 0U; i < n; ++i) {
        const uint32_t shift = (i & 1U) != 0U ? 4U : 0U;
        const int32_t code = (int32_t)((((const uint8_t *)packed)[i / 2U] >> shift) & 0x0FU) - 8;
        acc += x[i] * (float)code * scales[i / group_size];
    }
    *out = acc;
    return INFR_OK;
}

infr_status infr_scalar_fc_i4_i8(const void *const *inputs, void *const *outputs, uint32_t n, const infr_quant *quant) {
    const int8_t *packed;
    const float *x;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The operand order is `(packed, activation)`: the row's dtype is the **packed weight**, exactly
     * the way an int8 `fc` is keyed by its int8 filter, and the activation is the float that makes
     * this a boundary operator.
     *
     * 操作数顺序是 `(打包权重, 激活)`：这一行的 dtype 属于**打包后的权重**，与 int8 的 `fc` 按 int8
     * 滤波器建键同一个道理；而激活是让它成为边界算子的那个浮点。
     */
    if (quant == NULL || quant->kind != INFR_QUANT_PER_GROUP || quant->channel_count == 0U ||
        quant->channel_scales == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    packed = (const int8_t *)inputs[0];
    x = (const float *)inputs[1];
    return scalar_fc_i4_group(packed, x, (float *)outputs[0], n, quant->channel_scales, quant->channel_count);
}

infr_status scalar_fc_i4_v2(const infr_kernel_params *params, const void *const *inputs, void *const *outputs,
                            uint32_t element_count, const infr_quant *quant) {
    if (params == NULL || params->bytes == NULL || params->size < sizeof(infr_group_size_params) ||
        params->abi_version != INFR_KERNEL_PARAMS_ABI_VERSION || inputs == NULL || outputs == NULL ||
        inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL || quant == NULL ||
        quant->kind != INFR_QUANT_PER_GROUP || quant->channel_scales == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const infr_group_size_params *group = (const infr_group_size_params *)params->bytes;
    return scalar_fc_i4_group((const int8_t *)inputs[0], (const float *)inputs[1], (float *)outputs[0], element_count,
                              quant->channel_scales, group->group_size);
}

/**
 * @brief [en] Implements the public `infr_fc_i4group_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_fc_i4group_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_fc_i4group_f32(const float *x, const uint8_t *packed, const float *scales, uint32_t k, uint32_t group,
                                float *y) {
    infr_quant quant;
    const void *inputs[2];
    void *outputs[1];

    if (x == NULL || packed == NULL || scales == NULL || y == NULL || k == 0U || group == 0U || (k % group) != 0U) {
        /* `k % group` is the one check only the caller's side can make: the table's length is not an
         * argument, so "there is a scale for every group" is a promise this routine has to state
         * rather than discover by reading past the end.
         *
         * `k % group` 是只有调用方那一侧能做的检查：表的长度不是参数，所以"每组都有一个 scale"是这个
         * 例程必须**声明**、而不是靠读过末尾去发现的前提。 */
        return INFR_ERR_INVALID_ARGUMENT;
    }
    quant.kind = INFR_QUANT_PER_GROUP;
    quant.scale = 0.0F;
    quant.zero_point = 0;
    quant.requant_multiplier = 0.0F;
    quant.requant_multiplier_q31 = 0;
    quant.requant_shift = 0;
    quant.channel_scales = scales;
    quant.channel_zero_points = NULL;
    quant.channel_count = group;
    quant.axis = 0U;
    inputs[0] = packed;
    inputs[1] = x;
    outputs[0] = y;
    return infr_scalar_fc_i4_i8(inputs, outputs, k, &quant);
}
