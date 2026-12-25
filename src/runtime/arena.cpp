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
