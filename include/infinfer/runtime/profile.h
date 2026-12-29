// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/graph_exec.h>
#include <infinfer/runtime/tensor.h>
// Conan::ImportEnd

/* The template recipe carries the selected profile identity through these compile
 * definitions; a bare build without Conan keeps the default identity. */
#ifndef HET_PROFILE_ID
#define HET_PROFILE_ID "default" /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */
#endif
#ifndef HET_PROFILE_HASH
#define HET_PROFILE_HASH "" /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */
#endif

// C linkage, because this header is included from C and from the C++ core.
// 见 kernel.h 的说明：头文件自带保护，树内与装机两种消费方式一致。
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * @ingroup group_runtime
 * @file profile.h
 *
 * @brief [en] Effective build-profile facts compiled into this library: graph and
 *            kernel-table capacities, the tensor rank limit, and the profile
 *            identity shared with `metadata.json:build_profiles`.
 * @brief [zh] 编入本库的生效构建 profile 事实：图与内核表容量、张量秩上限，
 *            以及与 `metadata.json:build_profiles` 共享的 profile 身份。
 * @note [en] The profile identity is derived from the same metadata merge the
 *            Conan recipe uses; `profile_hash` is the recipe's profile hash, not
 *            a second hash over this struct. A caller can compare it with the
 *            `HET_PROFILE_HASH` compile definition it was built with to detect a
 *            header/library profile mismatch.
 * @note [zh] profile 身份来自与 Conan 配方相同的 metadata 合并；`profile_hash`
 *            就是配方的 profile 哈希，而不是对这个结构体再算一次。调用方可以把它
 *            与编译时拿到的 `HET_PROFILE_HASH` 宏比较，以发现头文件/库的 profile
 *            不一致。
 * @note [en] Claim `kat-cross-target` (L2), pinned by `k2_conv_micro` (KAT chain `k2`).
 * @note [zh] 主张 `kat-cross-target`（L2），由 `k2_conv_micro`（KAT 链 `k2`）钉住。
 * @since 0.1.0
 */

/**
 * @brief [en] Version stamped into the public runtime profile record. Version 2
 *            adds the effective profile's budget and feature snapshot.
 * @brief [zh] 写入公开运行时 profile 记录的版本号。版本 2 增加生效 profile 的预算与特性快照。
 * @since 0.1.0
 */
#define INFR_RUNTIME_PROFILE_VERSION 2U /* NOLINT(cppcoreguidelines-macro-usage): C11 header, see the note above */

/**
 * @brief [en] Read-only snapshot of the build-profile limits compiled into this
 *            library.
 * @brief [zh] 编入本库的构建 profile 上限的只读快照。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_runtime_profile {
    /**
     * @brief [en] Size of this record in bytes; set by the query.
     * @brief [zh] 本记录的字节数；由查询写入。
     */
    uint32_t struct_size;
    /**
     * @brief [en] Record contract version (`INFR_RUNTIME_PROFILE_VERSION`).
     * @brief [zh] 记录契约版本（`INFR_RUNTIME_PROFILE_VERSION`）。
     */
    uint32_t version;
    /**
     * @brief [en] Maximum slots in one graph (`INFR_GRAPH_MAX_SLOTS`).
     * @brief [zh] 单张图的最大槽数（`INFR_GRAPH_MAX_SLOTS`）。
     */
    uint32_t graph_max_slots;
    /**
     * @brief [en] Maximum nodes in one graph (`INFR_GRAPH_MAX_NODES`).
     * @brief [zh] 单张图的最大节点数（`INFR_GRAPH_MAX_NODES`）。
     */
    uint32_t graph_max_nodes;
    /**
     * @brief [en] Static kernel-registry table capacity in this build.
     * @brief [zh] 本次构建的静态内核注册表容量。
     */
    uint32_t kernel_table_capacity;
    /**
     * @brief [en] Optional extra registry rows declared by the profile.
     * @brief [zh] profile 声明的可选注册表余量行数。
     */
    uint32_t kernel_registry_extra_rows;
    /**
     * @brief [en] Maximum tensor rank (`INFR_TENSOR_MAX_RANK`).
     * @brief [zh] 张量秩上限（`INFR_TENSOR_MAX_RANK`）。
     */
    uint32_t tensor_max_rank;
    /**
     * @brief [en] Effective profile id; borrowed static string.
     * @brief [zh] 生效 profile 的 id；借用的静态字符串。
     */
    const char *profile_id;
    /**
     * @brief [en] Effective profile hash shared with the recipe; borrowed static
     *            string (empty when this build selected no profile).
     * @brief [zh] 与配方共享的生效 profile 哈希；借用的静态字符串（未选择 profile
     *            的构建为空串）。
     */
    const char *profile_hash;
    /**
     * @brief [en] Arena budget in bytes declared by the effective profile; 0 means unset.
     * @brief [zh] 生效 profile 声明的 arena 预算字节数；0 表示未设置。
     */
    uint32_t arena_budget_bytes;
    /**
     * @brief [en] Stack budget in bytes declared by the effective profile; 0 means unset.
     * @brief [zh] 生效 profile 声明的 stack 预算字节数；0 表示未设置。
     */
    uint32_t stack_budget_bytes;
    /**
     * @brief [en] Flash budget in bytes declared by the effective profile; 0 means unset.
     * @brief [zh] 生效 profile 声明的 flash 预算字节数；0 表示未设置。
     */
    uint32_t flash_budget_bytes;
    /**
     * @brief [en] Effective profile tier name; borrowed static string.
     * @brief [zh] 生效 profile 的档位名；借用的静态字符串。
     */
    const char *feature_tier;
    /**
     * @brief [en] Canonical comma-separated backend names enabled by the profile;
     *            borrowed static string.
     * @brief [zh] profile 启用的规范逗号分隔后端名；借用的静态字符串。
     */
    const char *feature_backends;
    /**
     * @brief [en] Canonical comma-separated ISA names declared by the profile; empty
     *            when unset; borrowed static string.
     * @brief [zh] profile 声明的规范逗号分隔 ISA 名；未设置时为空串；借用的静态字符串。
     */
    const char *feature_isa;
    /**
     * @brief [en] RISC-V VLEN in bits declared by the profile; 0 when unset.
     * @brief [zh] profile 声明的 RISC-V VLEN 位宽；未设置时为 0。
     */
    uint32_t feature_vlen_bits;
} infr_runtime_profile;

/**
 * @brief [en] Read this build's effective profile and runtime limits.
 * @brief [zh] 读取本次构建的生效 profile 与运行时上限。
 * @param out [en] Destination; `struct_size` may be zero or at least
 *            `sizeof(infr_runtime_profile)`.
 * @param out [zh] 输出；`struct_size` 可以为 0，或者不小于
 *            `sizeof(infr_runtime_profile)`。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a NULL destination or a
 *         non-zero `struct_size` smaller than this record.
 * @return [zh] 成功返回 `INFR_OK`；输出为空或非零 `struct_size` 小于本记录时返回
 *         `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_runtime_limits(infr_runtime_profile *out);

/**
 * @brief [en] Initialise a graph after verifying that the caller's compile-time
 *            profile id and hash match the profile compiled into this library.
 * @brief [zh] 在确认调用方编译时的 profile id 与哈希和本库编入的 profile 一致后，
 *            初始化一张图。
 * @param graph [en] Graph object to fill.
 * @param graph [zh] 要填充的图对象。
 * @param mode [en] Execution mode.
 * @param mode [zh] 执行模式。
 * @param slots [en] Slot table.
 * @param slots [zh] 槽表。
 * @param slot_count [en] Number of slots.
 * @param slot_count [zh] 槽数。
 * @param nodes [en] Node table.
 * @param nodes [zh] 节点表。
 * @param node_count [en] Number of nodes.
 * @param node_count [zh] 节点数。
 * @param workspace [en] Reusable leg for `EVAL`.
 * @param workspace [zh] `EVAL` 使用的复用腿。
 * @param activation [en] Retain leg for `GRAD`/`STEP`.
 * @param activation [zh] `GRAD`/`STEP` 使用的保留腿。
 * @param state [en] Persist leg when parameters or persistent slots exist.
 * @param state [zh] 存在参数或持久槽时使用的持久腿。
 * @param profile_id [en] Caller's `HET_PROFILE_ID` compile definition.
 * @param profile_id [zh] 调用方的 `HET_PROFILE_ID` 编译定义。
 * @param profile_hash [en] Caller's `HET_PROFILE_HASH` compile definition.
 * @param profile_hash [zh] 调用方的 `HET_PROFILE_HASH` 编译定义。
 * @return [en] `INFR_OK`; `INFR_ERR_UNSUPPORTED` when the caller's profile id/hash
 *         does not match this library; `INFR_ERR_INVALID_ARGUMENT` for NULL
 *         profile strings or arguments refused by `infr_graph_init`;
 *         `INFR_ERR_BUFFER_TOO_SMALL` for insufficient legs, with every leg and the
 *         graph left unmodified on failure.
 * @return [zh] 成功返回 `INFR_OK`；调用方 profile id/哈希与本库不匹配时返回
 *         `INFR_ERR_UNSUPPORTED`；profile 字符串为空或参数被 `infr_graph_init`
 *         拒绝时返回 `INFR_ERR_INVALID_ARGUMENT`；腿不足时返回
 *         `INFR_ERR_BUFFER_TOO_SMALL`，失败时腿与图保持未修改。
 * @note [en] The check happens before any graph or leg mutation, so a header/library
 *            profile mismatch cannot produce a partially initialised graph.
 * @note [zh] 校验发生在任何图/腿修改之前，所以头文件与库的 profile 不一致不会留下
 *            半初始化的图。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_graph_init_profile(infr_graph *graph, infr_graph_mode mode, const infr_graph_slot *slots,
                                    uint32_t slot_count, const infr_graph_node *nodes, uint32_t node_count,
                                    infr_workspace *workspace, infr_activation_region *activation,
                                    infr_state_region *state, const char *profile_id, const char *profile_hash);

#ifdef __cplusplus
}
#endif
