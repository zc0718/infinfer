// Conan::ImportStart
#pragma once
#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file lstm_internal.hpp
 * @brief [en] Kernel lookup shared by the two LSTM compositions; not part of
 * the public API.
 * @brief [zh] 两个 LSTM 组合共用的内核查找；不属于公开 API。
 * @since 0.1.0
 */

namespace infr_detail {

struct lstm_kernels {
    const infr_kernel_desc* dot;
    const infr_kernel_desc* plus;
    const infr_kernel_desc* times;
    const infr_kernel_desc* logistic;
    const infr_kernel_desc* squash;
};

inline infr_status find_lstm_kernels(lstm_kernels* kernels) {
    const infr_status init = infr_kernel_init();
    if (init != INFR_OK) {
        return init;
    }
    kernels->dot = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    kernels->plus = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    kernels->times = infr_kernel_find_best("mul", INFR_DTYPE_F32, INFR_QUANT_NONE);
    kernels->logistic = infr_kernel_find_best("sigmoid", INFR_DTYPE_F32, INFR_QUANT_NONE);
    kernels->squash = infr_kernel_find_best("tanh", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (kernels->dot == nullptr || kernels->plus == nullptr || kernels->times == nullptr ||
        kernels->logistic == nullptr || kernels->squash == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    return INFR_OK;
}

} // namespace infr_detail
