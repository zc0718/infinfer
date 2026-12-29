// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_kernel
 * @file binary_args_internal.h
 * @brief [en] Argument validation shared by the vector elementwise binary
 * kernels.
 * @brief [zh] 向量逐元素二元内核共用的参数校验。
 * @since 0.1.0
 */

static inline infr_status infr_tier_binary_f32_args(const void *const *inputs, void *const *outputs, const float **a,
                                                    const float **b, float **y) {
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    *a = (const float *)inputs[0];
    *b = (const float *)inputs[1];
    *y = (float *)outputs[0];
    return INFR_OK;
}

static inline infr_status infr_tier_binary_f16_args(const void *const *inputs, void *const *outputs, const uint16_t **a,
                                                    const uint16_t **b, uint16_t **y) {
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    *a = (const uint16_t *)inputs[0];
    *b = (const uint16_t *)inputs[1];
    *y = (uint16_t *)outputs[0];
    return INFR_OK;
}

static inline infr_status infr_tier_binary_i8_args(const void *const *inputs, void *const *outputs,
                                                   const infr_quant *quant, const int8_t **a, const int8_t **b,
                                                   int8_t **y, int32_t *zero_point) {
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    *a = (const int8_t *)inputs[0];
    *b = (const int8_t *)inputs[1];
    *y = (int8_t *)outputs[0];
    *zero_point = quant->zero_point;
    return INFR_OK;
}

static inline infr_status infr_tier_binary_i8_plain_args(const void *const *inputs, void *const *outputs,
                                                         const int8_t **a, const int8_t **b, int8_t **y) {
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    *a = (const int8_t *)inputs[0];
    *b = (const int8_t *)inputs[1];
    *y = (int8_t *)outputs[0];
    return INFR_OK;
}
