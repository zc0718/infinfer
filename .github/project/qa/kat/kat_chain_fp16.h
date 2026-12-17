// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_qa
 * @file
 * @brief [en] `k9_fp16_blocks`: FP16 model-family blocks run on the target and compared
 *            against the same decoded inputs through the f32 reference chain.
 * @brief [zh] 目标端的 `k9_fp16_blocks`：FP16 模型族块，对照同一批已解码输入的 f32 参考链。
 * @since 0.1.0
 */

/** Self-comparing verdict shape read by the driver's `KAT_SELFCOMPARING` arm.
 *
 *  驱动 `KAT_SELFCOMPARING` 分支读取的自比对判定形状。 */
typedef struct kat_fp16_result {
    uint32_t missing;
    uint32_t mismatched;
    uint32_t compared;
    uint32_t elements;
    uint32_t length_index;
} kat_fp16_result;

int kat_fp16_run(kat_fp16_result *result);
