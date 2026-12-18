// Conan::ImportStart
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file dtype_internal.h
 *
 * @brief [en] Internal dtype facts and conversion helpers; not part of the
 * public API.
 * @brief [zh] 内部 dtype 事实与转换辅助函数；不属于公开 API。
 * @note [en] One table is the single answer for an element's byte width and
 * float/int class. Runtime byte arithmetic and the shared narrow-float
 * conversions read this table instead of growing another dtype switch.
 * @note [zh] 一张表是元素字节宽度与浮点/整数类别的唯一答案。运行时的字节
 *            算术与共享的窄浮点转换都读这张表，而不是再长出第二个 dtype
 *            switch。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/* `infr_dtype_info` lives in the public `kernel.h` now: the same record is the
 * public query answer and the internal facts table, so there is no second
 * struct to keep in step.
 *
 * `infr_dtype_info` 现在住在公开的 `kernel.h` 里：同一份记录既是公开查询的
 * 答案，也是内部事实表，不再有第二份结构体需要保持同步。 */

/**
 * @brief [en] Look up the facts for a dtype; NULL when unknown.
 * @brief [zh] 查找一个 dtype 的事实；未知时返回 NULL。
 * @param dtype [en] Dtype value.
 * @param dtype [zh] dtype 值。
 * @return [en] Pointer to the static record, or NULL.
 * @return [zh] 指向静态记录的指针，或 NULL。
 * @since 0.1.0
 */
const infr_dtype_info *infr_detail_dtype_info(infr_dtype dtype);

/**
 * @brief [en] Bytes per element; 0 for an unknown dtype.
 * @brief [zh] 每元素字节数；未知 dtype 返回 0。
 * @param dtype [en] Dtype value.
 * @param dtype [zh] dtype 值。
 * @return [en] 1, 2 or 4, or 0 for an unknown value.
 * @return [zh] 1、2 或 4；未知值返回 0。
 * @since 0.1.0
 */
size_t infr_detail_dtype_size(infr_dtype dtype);

/**
 * @brief [en] 1 for a float dtype (f32/f16/bf16), 0 for an integer or unknown
 * dtype.
 * @brief [zh] 浮点 dtype（f32/f16/bf16）为 1，整数或未知 dtype 为 0。
 * @param dtype [en] Dtype value.
 * @param dtype [zh] dtype 值。
 * @return [en] 1 when the dtype is a float class, 0 otherwise.
 * @return [zh] 是浮点类别时为 1，否则为 0。
 * @since 0.1.0
 */
int infr_detail_dtype_is_float(infr_dtype dtype);

/**
 * @brief [en] Storage-policy binary16 store used by the KV cache: denormals
 * flush to zero.
 * @brief [zh] KV cache 使用的存储策略 binary16 写入：次正规数刷零。
 * @param value [en] Value to store.
 * @param value [zh] 要存储的值。
 * @return [en] binary16 bit pattern.
 * @return [zh] binary16 位模式。
 * @since 0.1.0
 */
uint16_t infr_detail_f16_from_f32_flush(float value);

#ifdef __cplusplus
}
#endif
