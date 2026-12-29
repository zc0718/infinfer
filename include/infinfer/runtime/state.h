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
 * @file state.h
 *
 * @brief [en] The persist tensor leg (`STEP`, and the `state` half of C2): bytes whose addresses
 *            must survive every pass. RNN/LSTM state, a PID integral term and an optimiser's
 *            momentum all live here.
 * @brief [zh] 持久张量腿（`STEP`，以及 C2 里的 `state` 一半）：地址必须在每次 pass 之后仍然
 *            有效的字节。RNN/LSTM 状态、PID 的积分项、优化器的动量都在这里。
 * @note [en] Two phases, and it does not slide back: allocation is legal before
 *            `infr_state_seal`, and after it every allocation is an error. A state buffer that
 *            moves between passes is not a state buffer -- it is one the caller has to re-find every
 *            time, and re-finding it silently is exactly the failure this leg prevents.
 * @note [zh] 两个阶段，而且不许往回滑：`infr_state_seal` 之前可以分配，之后每次分配都是错误。
 *            会在两次 pass 之间挪动的缓冲不是状态缓冲——那是调用方每次都要重新找一遍的缓冲，而
 *            静默地重找，正是这条腿要防的失败。
 * @note [en] The bytes here are **not** counted against `workspace` or `activation`: the budget
 *            reports three numbers, and this is the one that keeps growing when a program leaks.
 * @note [zh] 这里的字节**不**计入 `workspace` 或 `activation`：预算报三个数，而程序漏的时候一直
 *            在涨的就是这一个。
 * @note [en] Claim `on-device-adaptation` (L2), pinned by `k7_adapt` (KAT chain `k7`).
 * @note [zh] 主张 `on-device-adaptation`（L2），由 `k7_adapt`（KAT 链 `k7`）钉住。
 * @since 0.1.0
 */

/**
 * @brief [en] One persist region bound to a caller-owned buffer.
 * @brief [zh] 绑定到调用方缓冲区的持久区域。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_state_region {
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
     * @brief [en] Bytes handed out so far, padding included.
     * @brief [zh] 已发出的字节数（含补齐）。
     */
    size_t used_bytes;
    /**
     * @brief [en] Nonzero once `infr_state_seal` has been called.
     * @brief [zh] 调用过 `infr_state_seal` 之后非零。
     */
    uint8_t sealed;
} infr_state_region;

/**
 * @brief [en] Bind the region to a buffer and reset it to the unsealed phase.
 * @brief [zh] 把区域绑定到缓冲区，并重置到"未封存"阶段。
 * @param region [en] Region to bind; must not be null.
 * @param region [zh] 要绑定的区域；不得为空。
 * @param buffer [en] Buffer whose addresses must outlive every pass; null is legal only with
 *        `size_bytes == 0`.
 * @param buffer [zh] 地址必须活过每次 pass 的缓冲区；只有 `size_bytes == 0` 时才允许为空。
 * @param size_bytes [en] Capacity in bytes.
 * @param size_bytes [zh] 容量（字节）。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null region or a null buffer with a
 *         nonzero size.
 * @return [zh] `INFR_OK`；区域为空、或缓冲为空而大小非零时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_state_init(infr_state_region *region, void *buffer, size_t size_bytes);

/**
 * @brief [en] Reserve `size_bytes` at `alignment`; legal only before the region is sealed.
 * @brief [zh] 按 `alignment` 保留 `size_bytes`；只有在区域封存之前合法。
 * @param region [en] Region to reserve from; must not be null.
 * @param region [zh] 要从中保留的区域；不得为空。
 * @param size_bytes [en] Bytes to reserve.
 * @param size_bytes [zh] 要保留的字节数。
 * @param alignment [en] Power-of-two byte alignment of the returned address.
 * @param alignment [zh] 返回地址的字节对齐，必须是 2 的幂。
 * @param out [en] Receives the reservation; must not be null.
 * @param out [zh] 接收保留区地址；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null/misaligned argument or a sealed
 *         region; `INFR_ERR_BUFFER_TOO_SMALL` when the region cannot hold the request.
 * @return [zh] `INFR_OK`；参数为空、对齐非法、或区域已封存时 `INFR_ERR_INVALID_ARGUMENT`；区域
 *         装不下时 `INFR_ERR_BUFFER_TOO_SMALL`。
 * @note [en] A sealed region is reported as an invalid argument because the status set is closed
 *            and none of its members means "wrong phase"; a new member would be a contract change
 *            for a caller mistake.
 * @note [zh] 已封存的区域按参数非法报告：状态集是封闭的，其中没有一个表示"阶段不对"；为调用方的
 *            错误新增一个值等于改契约。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_state_alloc(infr_state_region *region, size_t size_bytes, size_t alignment, void **out);

/**
 * @brief [en] Bytes handed out so far, padding included; zero for a null region.
 * @brief [zh] 至今发出的字节数（含补齐）；空区域返回 0。
 * @param region [en] Region to read; null yields zero.
 * @param region [zh] 要读取的区域；为空时返回 0。
 * @return [en] Used bytes -- the persist budget for this region.
 * @return [zh] 已用字节数——本区域的持久预算。
 * @since 0.1.0
 * @exporter
 */
size_t infr_state_used(const infr_state_region *region);

/**
 * @brief [en] Freeze the region: from here on every address it handed out is permanent.
 * @brief [zh] 封存区域：此后它发出的每个地址都是永久的。
 * @param region [en] Region to seal; must not be null.
 * @param region [zh] 要封存的区域；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null region.
 * @return [zh] `INFR_OK`；区域为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Sealing twice is not an error: the invariant it states is already true, and failing
 *            would give two ways to say the same thing.
 * @note [zh] 重复封存不是错误：它声明的不变量已经成立，让它失败等于给同一件事两种说法。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_state_seal(infr_state_region *region);

#ifdef __cplusplus
}
#endif
