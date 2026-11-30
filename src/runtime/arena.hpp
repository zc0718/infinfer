// Conan::ImportStart
#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The one bump allocator behind all three tensor legs (internal, not installed).
 * @brief [zh] 三条张量腿共用的一份 bump 分配器（内部头，不安装）。
 * @since 0.3.0
 */

/* Why the three legs share this body instead of each owning a copy: `workspace` (reuse),
 * `activation` (retain) and `state` (persist) differ in **when** their bytes go back, never in how
 * a byte is handed out. Three copies of the arithmetic would be three places for the padding rule
 * to drift, and the padding rule is exactly what the reference defect got wrong (`workspace.h`'s
 * note: an offset table that mixed bytes and words).
 *
 * 为什么三条腿共用这个体、而不是各存一份：`workspace`（复用）、`activation`（保留）、
 * `state`（持久）的差别在**字节什么时候还回去**，不在一个字节怎么发出去。抄三份算术等于给
 * "补齐规则"准备三个漂移点，而补齐规则正是那个参考缺陷搞错的地方（`workspace.h` 的 @note：
 * 一张混算字节与字的偏移表）。
 *
 * The legs stay three **types** in the public API anyway: the budget gate has to report three
 * numbers, and one arena with a `mode` field would collapse them into one.
 *
 * 对外它们仍然是三个**类型**：预算门禁要报三个数，而一个带 `mode` 字段的 arena 会把它们并成
 * 一个。
 */
#ifndef INFR_RUNTIME_ARENA_HPP
#define INFR_RUNTIME_ARENA_HPP

#include <cstddef>
#include <cstdint>

namespace infr_detail {

/**
 * @brief [en] Reserve `size_bytes` at `alignment` from a byte-granular bump cursor.
 * @brief [zh] 从一个按字节的 bump 游标里按 `alignment` 保留 `size_bytes`。
 * @note [en] Alignment applies to the **absolute address** of the reservation, so a misaligned base
 *            is padded and the padding is counted in `*used_bytes`. A zero-byte request onto a null
 *            base yields a null pointer and success: an empty arena can satisfy "no space", and
 *            refusing it would make every empty tensor a special case.
 * @note [zh] 对齐作用于保留区的**绝对地址**，所以基址不对齐会被补齐，补齐字节计入 `*used_bytes`。
 *            基址为空时的零字节请求返回空指针并成功：空 arena 能满足"不要空间"，拒绝它会让每个
 *            空张量都变成特例。
 * @param base [en] Buffer start, or null for an empty arena.
 * @param base [zh] 缓冲区起点，或空指针表示空 arena。
 * @param capacity [en] Capacity in bytes.
 * @param capacity [zh] 容量（字节）。
 * @param used [en] Cursor, updated in place; must not be null.
 * @param used [zh] 游标，就地更新；不得为空。
 * @param size_bytes [en] Bytes to reserve.
 * @param size_bytes [zh] 要保留的字节数。
 * @param alignment [en] Power-of-two byte alignment of the returned address.
 * @param alignment [zh] 返回地址的字节对齐，必须是 2 的幂。
 * @param out [en] Receives the reservation; must not be null.
 * @param out [zh] 接收保留区地址；不得为空。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null/misaligned argument;
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the arena cannot hold the request.
 * @return [zh] `INFR_OK`；参数为空或对齐非法时 `INFR_ERR_INVALID_ARGUMENT`；arena 装不下时
 *         `INFR_ERR_BUFFER_TOO_SMALL`。
 * @since 0.3.0
 */
infr_status bump_alloc(std::uint8_t* base, std::size_t capacity, std::size_t* used, std::size_t size_bytes,
                       std::size_t alignment, void** out);

} // namespace infr_detail

#endif // INFR_RUNTIME_ARENA_HPP
