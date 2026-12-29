// Conan::ImportStart
#include <infinfer/runtime/activation.h>
// Conan::ImportEnd

#include "arena.hpp"

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The retain leg (`GRAD`): activations kept alive until the backward pass has read them.
 * @brief [zh] 保留腿（`GRAD`）：激活保留到反向读过之后才归还。
 * @since 0.1.0
 */

/* The difference between this leg and `workspace` is one sentence: a workspace reservation may be
 * given back as soon as the operator that borrowed it returns, while an activation reservation must
 * outlive the operator -- the reverse body reads it later. Everything else is the same allocator,
 * which is why the arithmetic lives in `arena_internal.hpp`.
 *
 * 这条腿与 `workspace` 的差别只有一句：工作区的保留在借用它的算子返回后就可以还回去，而激活的
 * 保留必须活过算子——反向体稍后才来读它。其余都是同一个分配器，所以算术放在
 * `arena_internal.hpp`。
 *
 * **What this leg does not do**: it does not decide *which* buffers to keep. That is the graph's
 * job, because only something that knows the backward order can answer it -- and keeping more than
 * the longest backward path needs is how a GRAD program turns into an out-of-memory on a device.
 *
 * **这条腿不做什么**：它不决定**保留哪些**缓冲。那是图层的事，因为只有知道反向序的东西才能回答；
 * 而保留超过"最长反向路径"所需，正是在设备上把 GRAD 变成 OOM 的方式。
 */

/**
 * @brief [en] Implements the public `infr_activation_init` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_activation_init` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_activation_init(infr_activation_region* region, void* buffer, size_t size_bytes) {
    if (region == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (buffer == nullptr && size_bytes != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    region->base = static_cast<uint8_t*>(buffer);
    region->capacity_bytes = size_bytes;
    region->used_bytes = 0;
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_activation_alloc` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_activation_alloc` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_activation_alloc(infr_activation_region* region, size_t size_bytes, size_t alignment, void** out) {
    if (region == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return infr_detail::bump_alloc(region->base, region->capacity_bytes, &region->used_bytes, size_bytes, alignment,
                                   out);
}

/**
 * @brief [en] Implements the public `infr_activation_used` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_activation_used` API。
 * @since 0.1.0
 * @attacher
 */
size_t infr_activation_used(const infr_activation_region* region) { return region == nullptr ? 0 : region->used_bytes; }

/**
 * @brief [en] Implements the public `infr_activation_reset` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_activation_reset` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_activation_reset(infr_activation_region* region) {
    if (region == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    region->used_bytes = 0;
    return INFR_OK;
}
