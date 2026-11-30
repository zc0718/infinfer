// Conan::ImportStart
#include <infinfer/runtime/activation.h>
// Conan::ImportEnd

#include "arena_internal.hpp"

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The retain leg (`GRAD`): activations kept alive until the backward pass has read them.
 * @brief [zh] 保留腿（`GRAD`）：激活保留到反向读过之后才归还。
 * @since 0.3.0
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
 * @brief [en] Bind the region to a caller-owned buffer; zero state is valid only after this call.
 * @brief [zh] 把区域绑定到调用方提供的缓冲区；只有调过它之后状态才算有效。
 * @param region [en] Region to bind; must not be null.
 * @param region [zh] 要绑定的区域；不得为空。
 * @param buffer [en] Buffer to hand out from; null is legal only with `size_bytes == 0`.
 * @param buffer [zh] 用于分配的缓冲区；只有在 `size_bytes == 0` 时才允许为空。
 * @param size_bytes [en] Capacity in bytes.
 * @param size_bytes [zh] 容量（字节）。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null region or a null buffer with a
 *         nonzero size.
 * @return [zh] `INFR_OK`；区域为空、或缓冲为空而大小非零时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.3.0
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
 * @brief [en] Reserve `size_bytes` at `alignment`; never reuses an earlier reservation.
 * @brief [zh] 按 `alignment` 保留 `size_bytes`；永不复用先前的保留区。
 * @param region [en] Region to reserve from; must not be null.
 * @param region [zh] 要从中保留的区域；不得为空。
 * @param size_bytes [en] Bytes to reserve; a zero-byte request yields a null pointer on an empty
 *        region.
 * @param size_bytes [zh] 要保留的字节数；空区域上的零字节请求返回空指针。
 * @param alignment [en] Power-of-two byte alignment of the returned address.
 * @param alignment [zh] 返回地址的字节对齐，必须是 2 的幂。
 * @param out [en] Receives the reservation; must not be null.
 * @param out [zh] 接收保留区地址；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null/zero-misaligned argument;
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the region cannot hold the request.
 * @return [zh] `INFR_OK`；参数为空或对齐非 2 的幂时 `INFR_ERR_INVALID_ARGUMENT`；区域装不下时
 *         `INFR_ERR_BUFFER_TOO_SMALL`。
 * @since 0.3.0
 */
infr_status infr_activation_alloc(infr_activation_region* region, size_t size_bytes, size_t alignment, void** out) {
    if (region == nullptr) {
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
 * @return [en] Used bytes.
 * @return [zh] 已用字节数。
 * @since 0.3.0
 */
size_t infr_activation_used(const infr_activation_region* region) { return region == nullptr ? 0 : region->used_bytes; }

/**
 * @brief [en] Return the whole region to the start; call it between passes, never inside one.
 * @brief [zh] 把整个区域退回到起点；在两次 pass 之间调用，绝不在一次 pass 之内。
 * @param region [en] Region to reset; must not be null.
 * @param region [zh] 要重置的区域；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null region.
 * @return [zh] `INFR_OK`；区域为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Calling it between a forward pass and the backward pass that reads the same buffers
 *            does not fail -- it silently hands those bytes out again, and the reverse body then
 *            reads whatever was written second. The API cannot detect that, which is why the rule
 *            is stated here rather than enforced: the caller owns the pass boundary.
 * @note [zh] 在"前向 pass"与"读同一批缓冲的反向 pass"之间调用它不会失败——它会把那些字节再次
 *            发出去，反向体随后读到的就是后来写进去的东西。API 检测不到这件事，所以这条规则写在
 *            这里而不是强加：pass 的边界由调用方拥有。
 * @since 0.3.0
 */
infr_status infr_activation_reset(infr_activation_region* region) {
    if (region == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    region->used_bytes = 0;
    return INFR_OK;
}
