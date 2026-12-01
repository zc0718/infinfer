// Conan::ImportStart
#include "arena.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] The one bump allocator behind all three tensor legs.
 * @brief [zh] 三条张量腿共用的一份 bump 分配器。
 * @since 0.1.0
 */

/**
 * @brief [en] Reserve `size_bytes` at `alignment` from a byte-granular bump cursor.
 * @brief [zh] 从一个按字节的 bump 游标里按 `alignment` 保留 `size_bytes`。
 * @note [en] Alignment applies to the **absolute address** of the reservation, so a misaligned base
 *            is padded and the padding is counted in `*used`. A zero-byte request onto a null base
 *            yields a null pointer and success: an empty arena can satisfy "no space", and refusing
 *            it would make every empty tensor a special case.
 * @note [zh] 对齐作用于保留区的**绝对地址**，所以基址不对齐会被补齐，补齐字节计入 `*used`。基址为
 *            空时的零字节请求返回空指针并成功：空 arena 能满足"不要空间"，拒绝它会让每个空张量都
 *            变成特例。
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
 * @since 0.1.0
 */
infr_status infr_detail::bump_alloc(std::uint8_t* base, std::size_t capacity, std::size_t* used, std::size_t size_bytes,
                                    std::size_t alignment, void** out) {
    if (used == nullptr || out == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (alignment == 0U || (alignment & (alignment - 1U)) != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (base == nullptr) {
        if (size_bytes == 0U) {
            *out = nullptr;
            return INFR_OK;
        }
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    if (*used > capacity) {
        /* A cursor past the end cannot happen through this API; refusing it here keeps a corrupt
         * struct from turning into an out-of-bounds write one subtraction later.
         *
         * 游标越过末尾不可能通过本 API 发生；在这里拒绝它，免得一个损坏的结构体在下一步减法里
         * 变成越界写。 */
        return INFR_ERR_BUFFER_TOO_SMALL;
    }

    const auto base_address = reinterpret_cast<std::uintptr_t>(base);
    const std::uintptr_t current = base_address + *used;
    const std::uintptr_t aligned = (current + alignment - 1U) & ~static_cast<std::uintptr_t>(alignment - 1U);
    const std::size_t padding = static_cast<std::size_t>(aligned - current);
    if (padding > capacity - *used) {
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    const std::size_t consumed = *used + padding;
    if (size_bytes > capacity - consumed) {
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    /* Pointer arithmetic from the original pointer: no integer-to-pointer cast. */
    *out = base + consumed;
    *used = consumed + size_bytes;
    return INFR_OK;
}
