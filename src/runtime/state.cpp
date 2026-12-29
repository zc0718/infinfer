// Conan::ImportStart
#include <infinfer/runtime/state.h>
// Conan::ImportEnd

#include "arena.hpp"

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The persist leg (`STEP`, `C2`): bytes whose addresses must survive every pass.
 * @brief [zh] 持久腿（`STEP`、`C2`）：地址必须在每次 pass 之后仍然有效的字节。
 * @since 0.1.0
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
 * @brief [en] Implements the public `infr_state_init` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_state_init` API。
 * @since 0.1.0
 * @attacher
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
 * @brief [en] Implements the public `infr_state_alloc` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_state_alloc` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_state_alloc(infr_state_region* region, size_t size_bytes, size_t alignment, void** out) {
    if (region == nullptr || region->sealed != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return infr_detail::bump_alloc(region->base, region->capacity_bytes, &region->used_bytes, size_bytes, alignment,
                                   out);
}

/**
 * @brief [en] Implements the public `infr_state_used` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_state_used` API。
 * @since 0.1.0
 * @attacher
 */
size_t infr_state_used(const infr_state_region* region) { return region == nullptr ? 0 : region->used_bytes; }

/**
 * @brief [en] Implements the public `infr_state_seal` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_state_seal` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_state_seal(infr_state_region* region) {
    if (region == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    region->sealed = 1;
    return INFR_OK;
}
