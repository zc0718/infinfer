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
 * @file activation.h
 *
 * @brief [en] The retain tensor leg (`GRAD` mode): activations that must stay alive until the
 *            backward pass has read them. Same byte-granular bump allocator as `workspace`, a
 *            different lifetime.
 * @brief [zh] 保留张量腿（`GRAD` 模式）：激活必须活到反向读过之后。分配器与 `workspace` 相同
 *            （按字节的 bump），生命周期不同。
 * @note [en] Why a separate type instead of a flag on `workspace`: the budget has to report the
 *            reuse and the retain bytes separately, and one allocator with a mode collapses them
 *            into a number nobody can attribute. Three legs, three types, one implementation.
 * @note [zh] 为什么单独一个类型、而不是给 `workspace` 加个标志：预算必须分别报"复用"与"保留"
 *            的字节，一个带 mode 的分配器会把它们并成一个无法归因的数。三条腿、三个类型、
 *            一份实现。
 * @note [en] What this leg does **not** answer: which buffers to keep. Only something that knows
 *            the backward order can answer that, and keeping more than the longest backward path
 *            needs is how a `GRAD` program runs out of memory.
 * @note [zh] 这条腿**不**回答"保留哪些"：只有知道反向序的东西才能回答；而保留超过最长反向路径
 *            所需，正是 `GRAD` 程序耗尽内存的方式。
 * @note [en] Claim `on-device-adaptation` (L2), pinned by `k7_adapt` (KAT chain `k7`).
 * @note [zh] 主张 `on-device-adaptation`（L2），由 `k7_adapt`（KAT 链 `k7`）钉住。
 * @since 0.1.0
 */

/**
 * @brief [en] One retain region bound to a caller-owned buffer.
 * @brief [zh] 绑定到调用方缓冲区的保留区域。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_activation_region {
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
} infr_activation_region;

/**
 * @brief [en] Bind the region to a buffer and reset its cursor.
 * @brief [zh] 把区域绑定到缓冲区并重置游标。
 * @param region [en] Region to bind; must not be null.
 * @param region [zh] 要绑定的区域；不得为空。
 * @param buffer [en] Buffer to hand out from; null is legal only with `size_bytes == 0`.
 * @param buffer [zh] 用于分配的缓冲区；只有 `size_bytes == 0` 时才允许为空。
 * @param size_bytes [en] Capacity in bytes.
 * @param size_bytes [zh] 容量（字节）。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null region or a null buffer with a
 *         nonzero size.
 * @return [zh] `INFR_OK`；区域为空、或缓冲为空而大小非零时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_activation_init(infr_activation_region *region, void *buffer, size_t size_bytes);

/**
 * @brief [en] Reserve `size_bytes` at `alignment`; never reuses a previous reservation.
 * @brief [zh] 按 `alignment` 保留 `size_bytes`；永不复用之前的保留区。
 * @param region [en] Region to reserve from; must not be null.
 * @param region [zh] 要从中保留的区域；不得为空。
 * @param size_bytes [en] Bytes to reserve; a zero-byte request on an empty region yields null.
 * @param size_bytes [zh] 要保留的字节数；空区域上的零字节请求返回空指针。
 * @param alignment [en] Power-of-two byte alignment of the returned address.
 * @param alignment [zh] 返回地址的字节对齐，必须是 2 的幂。
 * @param out [en] Receives the reservation; must not be null.
 * @param out [zh] 接收保留区地址；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null/misaligned argument;
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the region cannot hold the request.
 * @return [zh] `INFR_OK`；参数为空或对齐非法时 `INFR_ERR_INVALID_ARGUMENT`；区域装不下时
 *         `INFR_ERR_BUFFER_TOO_SMALL`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_activation_alloc(infr_activation_region *region, size_t size_bytes, size_t alignment, void **out);

/**
 * @brief [en] Bytes handed out so far, padding included; zero for a null region.
 * @brief [zh] 至今发出的字节数（含补齐）；空区域返回 0。
 * @param region [en] Region to read; null yields zero.
 * @param region [zh] 要读取的区域；为空时返回 0。
 * @return [en] Used bytes -- the retain budget for this region.
 * @return [zh] 已用字节数——本区域的保留预算。
 * @since 0.1.0
 * @exporter
 */
size_t infr_activation_used(const infr_activation_region *region);

/**
 * @brief [en] Return the whole region to the start; call it between passes, never inside one.
 * @brief [zh] 把整个区域退回到起点；在两次 pass 之间调用，绝不在一次 pass 之内。
 * @param region [en] Region to reset; must not be null.
 * @param region [zh] 要重置的区域；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null region.
 * @return [zh] `INFR_OK`；区域为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Resetting between a forward pass and the backward pass that reads the same buffers
 *            does not fail: those bytes are simply handed out again, and the reverse body then
 *            reads whatever was written second. No return code can detect that -- the pass boundary
 *            belongs to the caller -- so the rule is stated rather than enforced.
 * @note [zh] 在"前向 pass"与"读同一批缓冲的反向 pass"之间重置不会失败：那些字节被再次发出去，
 *            反向体随后读到的就是后来写进去的东西。没有返回码能检测这件事——pass 的边界属于调用方
 *            ——所以这是写下来的规则，不是强制。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_activation_reset(infr_activation_region *region);

#ifdef __cplusplus
}
#endif
