// Conan::ImportStart
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

// C linkage, because this header is included from C and from the C++ core.
// 见 kernel.h 的说明：头文件自带保护，树内与装机两种消费方式一致。
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * @ingroup group_runtime
 * @file workspace.h
 *
 * @brief [en] The reusable tensor region (`EVAL` mode): one caller-owned buffer,
 *            byte-granular bump allocation, no heap.
 * @brief [zh] 可复用张量区（`EVAL` 模式）：调用方持有的单块缓冲区、按字节的
 *            指针式分配、不碰堆。
 * @note [en] The three tensor legs are kept apart: `workspace` (reuse),
 *            `activation` (retain for backward) and `state` (persist). This header
 *            defines the reusable leg only.
 * @note [zh] 三类张量是分开的：`workspace`（复用）、`activation`（为反向
 *            保留）、`state`（持久）。本头只定义"复用"这条腿。
 * @note [en] Offsets are bytes, never words. The reference defect this contract
 *            exists to make testable is an offset table that mixed the two units.
 * @note [zh] 偏移一律按字节、不按字。本契约要让其可测的参考缺陷，正是一张把两种
 *            单位混算的偏移表。
 * @note [en] Claim `kat-cross-target` (L2), pinned by `k2_conv_micro` (KAT chain `k2`).
 * @note [zh] 主张 `kat-cross-target`（L2），由 `k2_conv_micro`（KAT 链 `k2`）钉住。
 * @since 0.1.0
 */

/**
 * @brief [en] One reusable region bound to a caller-owned buffer.
 * @brief [zh] 绑定到调用方缓冲区的可复用区域。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_workspace {
    /**
     * @brief [en] Buffer start.
     * @brief [zh] 缓冲区起点。
     */
    uint8_t *base;
    /**
     * @brief [en] Total size in bytes.
     * @brief [zh] 缓冲区总字节数。
     */
    size_t capacity_bytes;
    /**
     * @brief [en] Bytes handed out so far.
     * @brief [zh] 已分配字节数。
     */
    size_t used_bytes;
} infr_workspace;

/**
 * @brief [en] Bind a workspace to a buffer and reset its cursor.
 * @brief [zh] 把工作区绑定到缓冲区并重置游标。
 * @param ws [en] Workspace to initialise; must not be NULL.
 * @param ws [zh] 要初始化的工作区；不得为 NULL。
 * @param buffer [en] Caller-owned storage; NULL is allowed only with size_bytes == 0.
 * @param buffer [zh] 调用方持有的存储；仅当 size_bytes == 0 时允许 NULL。
 * @param size_bytes [en] Capacity in bytes.
 * @param size_bytes [zh] 容量，字节。
 * @return INFR_OK, or INFR_ERR_INVALID_ARGUMENT for a NULL workspace or a NULL
 *         buffer with a non-zero size.
 * @since 0.1.0
 * @exporter
 */
infr_status infr_workspace_init(infr_workspace *ws, void *buffer, size_t size_bytes);

/**
 * @brief [en] Reserve size_bytes from the workspace, aligned to `alignment`.
 * @brief [zh] 从工作区预留 size_bytes 字节，按 `alignment` 对齐。
 * @param ws [en] Workspace to allocate from.
 * @param ws [zh] 从中分配的工作区。
 * @param size_bytes [en] Requested size in bytes.
 * @param size_bytes [zh] 请求的字节数。
 * @param alignment [en] Power-of-two alignment in bytes (1, 2, 4, 8, ...).
 * @param alignment [zh] 对齐字节数，必须是 2 的幂（1, 2, 4, 8, ...）。
 * @param out [en] Receives the reservation; untouched on failure.
 * @param out [zh] 接收预留区；失败时不改动。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments or a non-power-of-two
 *         alignment; INFR_ERR_BUFFER_TOO_SMALL when the capacity cannot hold the
 *         request (including alignment padding).
 * @note [en] Alignment applies to the absolute address of the returned pointer, not
 *            to the offset inside the buffer: a misaligned base is padded to the next
 *            multiple of `alignment`.
 * @note [zh] 对齐针对返回指针的**绝对地址**，不是缓冲区内的偏移：基址不对齐时先补齐
 *            到 `alignment` 的下一个倍数。
 * @note [en] Consecutive allocations are placed back to back in bytes: the second
 *            8-byte reservation from a 16-byte buffer starts at offset 8, not offset 32.
 * @note [zh] 连续分配按字节紧排：16 字节缓冲区里第二次 8 字节预留从偏移 8 开始，
 *            而不是偏移 32。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_workspace_alloc(infr_workspace *ws, size_t size_bytes, size_t alignment, void **out);

/**
 * @brief [en] Bytes handed out so far, including alignment padding.
 * @brief [zh] 已分配字节数（含对齐填充）。
 * @param ws [en] Workspace; NULL yields 0.
 * @param ws [zh] 工作区；NULL 返回 0。
 * @return Bytes used, or 0 for a NULL workspace.
 * @since 0.1.0
 * @exporter
 */
size_t infr_workspace_used(const infr_workspace *ws);

/**
 * @brief [en] Snapshot of the cursor, for a later `infr_workspace_release`.
 * @brief [zh] 游标快照，供之后的 `infr_workspace_release` 使用。
 * @param ws [en] Workspace; NULL yields 0.
 * @param ws [zh] 工作区；NULL 返回 0。
 * @return The current `used_bytes`, or 0 for a NULL workspace.
 * @note [en] A mark is only meaningful for the same workspace it came from: it is a
 *            byte offset, not a reservation handle.
 * @note [zh] mark 只对产生它的那个工作区有意义：它是一个字节偏移，不是保留区句柄。
 * @since 0.1.0
 * @exporter
 */
size_t infr_workspace_mark(const infr_workspace *ws);

/**
 * @brief [en] Give back everything allocated since `mark`, so scratch can be reused.
 * @brief [zh] 归还 `mark` 之后分配的全部空间，以便临时缓冲被复用。
 * @param ws [en] Workspace to rewind.
 * @param ws [zh] 要回退的工作区。
 * @param mark [en] Value previously returned by `infr_workspace_mark` on `ws`.
 * @param mark [zh] 此前由 `infr_workspace_mark` 在 `ws` 上返回的值。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL workspace or a mark larger
 *         than the current `used_bytes` (which would move the cursor forwards and
 *         hand out memory that was already handed out).
 * @note [en] This is what lets an L2 operator borrow scratch for a gather buffer and
 *            return it before the next node runs: `EVAL` must not grow the workspace
 *            as the graph executes.
 * @note [zh] 有了它，L2 算子可以借一块临时缓冲做 gather，并在下一个节点前还回去：
 *            `EVAL` 不许随图的执行而长胖。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_workspace_release(infr_workspace *ws, size_t mark);

/**
 * @brief [en] A comparable number for one reusable-layout decision: FNV-1a 32 over the reservation
 *            sizes and alignments in the order they were made.
 * @brief [zh] 一次复用布局决策的可比对数字：按作出顺序对保留区大小与对齐做 FNV-1a 32。
 * @param sizes_bytes [en] Reservation sizes in bytes, in decision order; NULL allowed only with a
 *            zero count.
 * @param sizes_bytes [zh] 按决策顺序排列的保留区字节数；仅当 count 为零时允许为空。
 * @param alignments [en] Their alignments, same order and length.
 * @param alignments [zh] 对应的对齐，顺序与长度相同。
 * @param count [en] Number of reservations; 0 yields the FNV offset basis.
 * @param count [zh] 保留区个数；0 返回 FNV 偏移基值。
 * @return [en] The hash; **0** when a pointer is NULL with a non-zero count (an invalid layout has
 *         no number rather than a plausible one). The bytes of each `uint32_t` are fed
 *         little-endian explicitly, so the same layout hashes the same on any target and the value
 *         can be compared across machines.
 * @return [zh] 哈希值；非零 count 配空指针时返回 **0**（非法布局没有数字，而不是一个看似合理的
 *         数字）。每个 `uint32_t` 的字节按小端显式喂入，所以同一布局在任何目标上哈希相同、值可
 *         跨机比对。
 * @note [en] Why a hash and not a byte count: two layouts of the same total can differ in structure
 *           (a reordered slot, a different alignment), and a budget test comparing totals cannot see
 *           it. The order is part of the input on purpose -- swapping two slots changes the layout
 *           even when every size is identical.
 * @note [zh] 为什么是哈希而不是字节数：总数相同的两份布局可以结构不同（槽换了顺序、对齐变了），
 *           只比总数的预算测试看不见。顺序是**刻意的**输入——即使每个大小都一样，交换两个槽也算
 *           布局改变。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_workspace_layout_hash(const uint32_t *sizes_bytes, const uint32_t *alignments, uint32_t count);

#ifdef __cplusplus
}
#endif
