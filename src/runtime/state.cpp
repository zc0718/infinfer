// Conan::ImportStart
#include <infinfer/runtime/state.h>
// Conan::ImportEnd

#include "arena_internal.hpp"

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The persist leg (`STEP`, `C2`): bytes whose addresses must survive every pass.
 * @brief [zh] 持久腿（`STEP`、`C2`）：地址必须在每次 pass 之后仍然有效的字节。
 * @since 0.3.0
 */

/* The rule this leg exists to make checkable: after `infr_state_seal`, every address it handed out
 * stays valid forever, because a state buffer that moves between passes is not a state buffer --
 * it is a buffer the caller has to re-find and re-point every time. RNN state, a PID integral term,
 * and an optimiser's momentum are all in that category.
 *
 * 这条腿要让其可检的规则：`infr_state_seal` 之后，它发出的每个地址永久有效。因为"会在两次 pass
 * 之间挪动的缓冲"不是状态缓冲——那是调用方每次都要重新找、重新指一遍的缓冲。RNN 状态、PID 的积分
 * 项、优化器的动量都属于这一类。
 *
 * So the region has two phases and refuses to slide back: allocation is legal before the seal,
 * and after it every allocation and every reset is an argument error. A silent realloc after the
 * first pass would be exactly the failure this rule prevents, and it would look like progress.
 *
 * 所以这个区域有两个阶段且不许往回滑：封存之前可以分配；封存之后每次分配、每次重置都是参数错误。
 * 第一次 pass 之后的静默重用，正是这条规则要防的失败，而它看起来会像"能跑"。
 */

/**
 * @brief [en] Bind the region to a caller-owned buffer; zero state is valid only after this call.
 * @brief [zh] 把区域绑定到调用方提供的缓冲区；只有调过它之后状态才算有效。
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
 * @since 0.3.0
 */
infr_status infr_state_init(infr_state_region* region, void* buffer, size_t size_bytes) {
    if (region == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (buffer == nullptr && size_bytes != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    region->base = static_cast<uint8_t*>(buffer);
    region->capacity_bytes = size_bytes;
    region->used_bytes = 0;
    region->sealed = 0;
    return INFR_OK;
}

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
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null/misaligned argument **or a sealed
 *         region**; `INFR_ERR_BUFFER_TOO_SMALL` when the region cannot hold the request.
 * @return [zh] `INFR_OK`；参数为空、对齐非法**或区域已封存**时 `INFR_ERR_INVALID_ARGUMENT`；
 *         区域装不下时 `INFR_ERR_BUFFER_TOO_SMALL`。
 * @note [en] A sealed region is reported as an invalid *argument* because the status set is closed
 *            and none of its members means "wrong phase"; adding one for this alone would be a
 *            contract change for a caller mistake. The message is the documentation, not the code.
 * @note [zh] 已封存的区域按**参数**非法报告：状态集是封闭的，其中没有一个表示"阶段不对"；为这一
 *            件事新增一个值等于为调用方的错误改契约。说明在文档里，不在返回码里。
 * @since 0.3.0
 */
infr_status infr_state_alloc(infr_state_region* region, size_t size_bytes, size_t alignment, void** out) {
    if (region == nullptr || region->sealed != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return infr_detail::bump_alloc(region->base, region->capacity_bytes, &region->used_bytes, size_bytes, alignment,
                                   out);
}

/**
 * @brief [en] Bytes handed out so far, padding included; zero for a null region.
 * @brief [zh] 至今发出的字节数（含补齐）；空区域返回 0。
 * @param region [en] Region to read; null yields zero.
 * @param region [zh] 要读取的区域；为空时返回 0。
 * @return [en] Used bytes -- the persist budget for this region.
 * @return [zh] 已用字节数——本区域的持久预算。
 * @since 0.3.0
 */
size_t infr_state_used(const infr_state_region* region) { return region == nullptr ? 0 : region->used_bytes; }

/**
 * @brief [en] Freeze the region: from here on every address it handed out is permanent.
 * @brief [zh] 封存区域：此后它发出的每个地址都是永久的。
 * @param region [en] Region to seal; must not be null.
 * @param region [zh] 要封存的区域；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null region.
 * @return [zh] `INFR_OK`；区域为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Sealing twice is not an error -- the invariant it states is already true, and making
 *            it fail would give two ways to say the same thing.
 * @note [zh] 重复封存不是错误——它声明的不变量已经成立，让它失败等于给同一件事两种说法。
 * @since 0.3.0
 */
infr_status infr_state_seal(infr_state_region* region) {
    if (region == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    region->sealed = 1;
    return INFR_OK;
}
