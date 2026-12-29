// Conan::ImportStart
#include <infinfer/runtime/workspace.h>
// Conan::ImportEnd

#include "arena.hpp"

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Workspace contract: byte-granular bump allocator behind a C ABI, C++17 implementation.
 * @brief [zh] 工作区契约：C ABI 背后的按字节 bump 分配器，C++17 实现。
 * @since 0.1.0
 */

/* Alignment is applied to the ABSOLUTE address of the reservation (a misaligned
 * base is padded), and the padding is counted in `used_bytes`. Offsets are bytes,
 * never words -- that is the defect `contract_workspace_bounds.cpp` pins.
 *
 * 对齐作用于保留区的**绝对地址**（基址不对齐就补齐），补齐字节计入
 * `used_bytes`。偏移一律按字节、绝不按字——这正是 `contract_workspace_bounds.cpp`
 * 钉住的缺陷。 */

/**
 * @brief [en] Bind a workspace to a caller-owned buffer; zero state is valid only after this call.
 * @brief [zh] 把工作区绑定到调用方提供的缓冲；只有调用过它之后状态才算有效。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_workspace_init(infr_workspace* ws, void* buffer, size_t size_bytes) {
    if (ws == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (buffer == nullptr && size_bytes != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    ws->base = static_cast<uint8_t*>(buffer);
    ws->capacity_bytes = size_bytes;
    ws->used_bytes = 0;
    return INFR_OK;
}

/**
 * @brief [en] Reserve `size_bytes` with the requested alignment; never reuses a previous reservation.
 * @brief [zh] 按请求的对齐保留 `size_bytes`；永不复用之前的保留区。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_workspace_alloc(infr_workspace* ws, size_t size_bytes, size_t alignment, void** out) {
    if (ws == nullptr || out == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The arithmetic is shared with the other two legs; see `arena_internal.hpp` for why. */
    return infr_detail::bump_alloc(ws->base, ws->capacity_bytes, &ws->used_bytes, size_bytes, alignment, out);
}

/**
 * @brief [en] Bytes handed out so far, padding included; zero for a null workspace.
 * @brief [zh] 至今已分配的字节数（含补齐）；空工作区返回 0。
 * @since 0.1.0
 * @attacher
 */
size_t infr_workspace_used(const infr_workspace* ws) { return ws == nullptr ? 0 : ws->used_bytes; }

/**
 * @brief [en] Cursor snapshot for a later release; zero for a null workspace.
 * @brief [zh] 供之后 release 使用的游标快照；空工作区返回 0。
 * @since 0.1.0
 * @attacher
 */
size_t infr_workspace_mark(const infr_workspace* ws) { return ws == nullptr ? 0 : ws->used_bytes; }

/**
 * @brief [en] Rewind the cursor to `mark`, giving back scratch borrowed since then.
 * @brief [zh] 把游标退回到 `mark`，归还此后借出的临时空间。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_workspace_release(infr_workspace* ws, size_t mark) {
    if (ws == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* A mark past the cursor would move it forwards: that hands out bytes which are
     * already handed out, so it is refused instead of clamped. */
    if (mark > ws->used_bytes) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    ws->used_bytes = mark;
    return INFR_OK;
}

/**
 * @brief [en] FNV-1a 32 over the layout's (size, alignment) pairs in decision order.
 * @brief [zh] 按决策顺序对布局的（大小，对齐）对做 FNV-1a 32。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_workspace_layout_hash(const uint32_t* sizes_bytes, const uint32_t* alignments, uint32_t count) {
    /* One algorithm, spelled once: FNV-1a with the FNV-32 constants. The bytes of each value are
     * fed little-endian by hand rather than by hashing the `uint32_t` in place, because the
     * in-place form hashes the host's byte order and the number would stop being comparable across
     * machines -- which is the only thing a layout hash is for (gaps G-681).
     *
     * 一条算法、一处拼写：用 FNV-32 常数的 FNV-1a。每个值的字节按小端手工喂入，而不是就地哈希
     * `uint32_t`——就地形式哈希的是宿主的字节序，数字就不再可跨机比对，而布局哈希的全部意义正是
     * 跨机比对（gaps G-681）。 */
    constexpr uint32_t kOffsetBasis = 2166136261U;
    constexpr uint32_t kPrime = 16777619U;
    if (count != 0U && (sizes_bytes == nullptr || alignments == nullptr)) {
        return 0U;
    }
    uint32_t hash = kOffsetBasis;
    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t values[2] = {sizes_bytes[i], alignments[i]};
        for (const uint32_t value : values) {
            for (uint32_t byte = 0U; byte < 4U; ++byte) {
                hash ^= (value >> (byte * 8U)) & 0xFFU;
                hash *= kPrime;
            }
        }
    }
    return hash;
}
