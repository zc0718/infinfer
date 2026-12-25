// Conan::ImportStart
#pragma once

#include <stdint.h>

#include <infinfer/format/blob_graph.h>
#include <infinfer/runtime/graph.h>
// Conan::ImportEnd

/*!
 * @ingroup group_format
 * @file plan_metadata_internal.hpp
 *
 * @brief [en] Internal container-metadata helpers shared by the `.infr` reader's
 *            translation units.
 * @brief [zh] `.infr` 读取器各编译单元共用的容器元数据辅助函数。
 * @since 0.1.0
 *
 * @note [en] Both helpers carry container and record locals that are only
 *            needed on the planning entry points, so they live outside
 *            `blob_graph.cpp` to keep that translation unit's static-stack
 *            total within the per-TU gate on every compiler version.
 * @note [zh] 两个辅助函数带有容器与记录局部量，且只在计划入口上需要，因此放在
 *            `blob_graph.cpp` 之外，让该编译单元的静态栈总量在各编译器版本上都
 *            落在每编译单元门禁之内。
 */

namespace infr_detail {

/* One container pass for the declared external-weight summary and, when `graph`
 * is non-null, the requirement that every declared slot is bound. Keeping both
 * in one helper avoids a second copy of the container/record locals on every
 * caller's stack.
 *
 * 一次容器遍历同时给出声明摘要，并在 `graph` 非空时要求每个声明槽已绑定。放在同一个
 * 助手里，避免每个调用方的栈上再摆一套容器/记录局部量。 */
infr_status inspect_external_records(const infr_blob_graph* blob, uint32_t* count, uint64_t* bytes,
                                     const infr_graph* graph);

/* Fill the report's external-weight and plan-hint metadata by reading the image's
 * container section. Bare graphs leave the report fields at their defaults.
 *
 * 通过读取映像的容器段填写报告的外部权重与计划提示元数据。裸图保持报告字段默认值。 */
infr_status read_plan_container_metadata(const infr_blob_graph* blob, const infr_blob_plan& plan,
                                         infr_plan_report* out);

} // namespace infr_detail
