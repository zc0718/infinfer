// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

#ifndef KAT_PROFILE_EXPECT_ARENA_BYTES
#define KAT_PROFILE_EXPECT_ARENA_BYTES 0U
#endif
#ifndef KAT_PROFILE_EXPECT_STACK_BYTES
#define KAT_PROFILE_EXPECT_STACK_BYTES 0U
#endif
#ifndef KAT_PROFILE_EXPECT_FLASH_BYTES
#define KAT_PROFILE_EXPECT_FLASH_BYTES 0U
#endif
#ifndef KAT_PROFILE_EXPECT_TIER
#define KAT_PROFILE_EXPECT_TIER "scalar"
#endif
#ifndef KAT_PROFILE_EXPECT_BACKENDS
#define KAT_PROFILE_EXPECT_BACKENDS "scalar"
#endif
#ifndef KAT_PROFILE_EXPECT_ISA
#define KAT_PROFILE_EXPECT_ISA ""
#endif
#ifndef KAT_PROFILE_EXPECT_VLEN_BITS
#define KAT_PROFILE_EXPECT_VLEN_BITS 0U
#endif

/*!
 * @ingroup group_qa
 * @file
 * @brief [en] `profile_limits`: target check that the compiled runtime limits and
 *            checked-init guard agree with the selected profile.
 * @brief [zh] 目标端的 `profile_limits` 检查：编入的运行时上限与 checked-init 守卫
 *            必须与所选 profile 一致。
 * @since 0.1.0
 */

/** Self-comparing verdict shape read by the driver's `KAT_SELFCOMPARING` arm.
 *
 *  驱动 `KAT_SELFCOMPARING` 分支读取的自比对判定形状。 */
typedef struct kat_profile_result {
    uint32_t missing;
    uint32_t mismatched;
    uint32_t compared;
    uint32_t elements;
    uint32_t graph_max_slots;
    uint32_t graph_max_nodes;
} kat_profile_result;

/**
 * @brief [en] Verify runtime limits, profile identity and over-capacity rejection
 *            on the target.
 * @brief [zh] 在目标上校验运行时上限、profile 身份与超容量拒绝。
 * @param result [en] Verdict record written for the KAT driver.
 * @param result [zh] 写给 KAT 驱动的判定记录。
 * @return [en] `INFR_OK` on success, otherwise a status naming the failed check.
 * @return [zh] 成功返回 `INFR_OK`，否则返回指出失败检查的状态码。
 * @since 0.1.0
 */
infr_status kat_profile_run(kat_profile_result *result);
