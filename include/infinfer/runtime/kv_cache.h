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
 * @file kv_cache.h
 *
 * @brief [en] The key/value cache a decoder appends to: `[layers][2][kv_heads][max_seq][head_dim]`
 *            floats or int8s inside a buffer the **caller** owns.
 * @brief [zh] 解码器追加写入的键值缓存：`[layers][2][kv_heads][max_seq][head_dim]` 的 float 或
 * int8，装在**调用方**自己的缓冲区里。
 * @note [en] Three rules, borrowed from IE's `ie_kv_cache` because they are what makes a cache a
 * cache (ledger G-687):
 *          1. **No allocation and no free.** `base`/`bytes` come from the caller; this module only
 *             adds and multiplies. A KV region that allocates is a region whose failure mode is
 *             "worked on the dev box".
 *          2. **Layout only.** Quantising and dequantising is the attention kernel's job, so the
 *             bytes here are whatever the kernel expects and this module never looks inside them.
 *          3. **`reset` keeps the capacity.** It zeroes the region and sets the length back to 0;
 *             it does not free, shrink or re-derive anything. A cache that shrinks on reset makes
 *             every following decode re-pay the allocation.
 * @note [zh] 三条规矩借自 IE 的 `ie_kv_cache`，因为正是它们让缓存成为缓存
 *           （gaps G-687）：
 *           1. **不分配、不释放。** `base`/`bytes` 来自调用方，本模块只做加法与乘法。会分配的 KV
 *              区，其失败模式是"在我机器上是好的"。
 *           2. **只做布局。** 量化与反量化是 attention 内核的事，所以这里的字节就是内核期望的
 *              字节，本模块从不看它们的内容。
 *           3. **`reset` 保留容量。** 它清零该区并把长度归零；不释放、不缩容、不重算任何东西。
 *              会在 reset 时缩容的缓存，让之后每一次解码都重新付一遍分配的账。
 * @note [en] Element sizes: `1` (int8) and `4` (fp32). `2` (fp16) is refused with
 *           `INFR_ERR_UNSUPPORTED` because the attention kernels do not carry a half-precision
 *           path yet -- P2-1 decides that, and accepting the size here would let a caller build a
 *           region nothing can read (ledger G-687).
 * @note [zh] 元素大小：`1`（int8）与 `4`（fp32）。`2`（fp16）返回 `INFR_ERR_UNSUPPORTED`，因为
 *           attention 内核还没有半精度通路——那件事由 P2-1 裁决，而在**这里**放行尺寸会让调用方
 *           造出一块谁也不能读的区域（gaps G-687）。
 * @since 0.1.0
 */

/**
 * @brief [en] One KV region bound to a caller-owned buffer.
 * @brief [zh] 绑定到调用方缓冲区的一块 KV 区。
 * @since 0.1.0
 */
typedef struct infr_kv_cache {
    /**
     * @brief [en] Buffer start; owned by the caller.
     * @brief [zh] 缓冲区起点；归调用方所有。
     */
    uint8_t *base;
    /**
     * @brief [en] Capacity in bytes, as `infr_kv_cache_bytes` computes it.
     * @brief [zh] 以字节计的容量，等于 `infr_kv_cache_bytes` 算出的值。
     */
    size_t bytes;
    /**
     * @brief [en] Transformer layers the region holds.
     * @brief [zh] 该区容纳的 transformer 层数。
     */
    uint32_t layers;
    /**
     * @brief [en] Key/value head count (the **KV** head count under GQA, not the query count).
     * @brief [zh] 键/值头数（GQA 下是 **KV** 头数，不是查询头数）。
     */
    uint32_t kv_heads;
    /**
     * @brief [en] Per-head dimension.
     * @brief [zh] 每个头的维度。
     */
    uint32_t head_dim;
    /**
     * @brief [en] Token slots per element block; the `S` axis.
     * @brief [zh] 每个元素块的 token 槽数，即 `S` 轴。
     */
    uint32_t max_seq;
    /**
     * @brief [en] Bytes per element: 1 (int8) or 4 (fp32).
     * @brief [zh] 每个元素的字节数：1（int8）或 4（fp32）。
     */
    uint32_t elem_size;
    /**
     * @brief [en] Tokens appended so far; `0` right after init or reset.
     * @brief [zh] 已追加的 token 数；init 或 reset 之后为 `0`。
     */
    uint32_t length;
} infr_kv_cache;

/**
 * @brief [en] Bytes a region of this shape needs.
 * @brief [zh] 这种形状的区域需要的字节数。
 * @param layers [en] Layer count.
 * @param layers [zh] 层数。
 * @param kv_heads [en] KV head count.
 * @param kv_heads [zh] KV 头数。
 * @param head_dim [en] Per-head dimension.
 * @param head_dim [zh] 每个头的维度。
 * @param max_seq [en] Token slots.
 * @param max_seq [zh] token 槽数。
 * @param elem_size [en] 1 (int8) or 4 (fp32).
 * @param elem_size [zh] 1（int8）或 4（fp32）。
 * @return [en] `layers * 2 * kv_heads * max_seq * head_dim * elem_size`, or `0` for a zero axis,
 *         an unsupported `elem_size`, or a product that does not fit in 32 bits.
 * @return [zh] `layers * 2 * kv_heads * max_seq * head_dim * elem_size`；任一轴为 0、`elem_size`
 *         不受支持、或者乘积放不进 32 位时返回 `0`。
 * @note [en] `0` is a single answer on purpose: a caller that checks `if (bytes == 0)` cannot
 *           proceed, and the alternative -- a distinct error code per cause -- is a code the caller
 *           would ignore anyway. `infr_kv_cache_init` is where the cause gets named.
 * @note [zh] 故意用单一的 `0` 作答：调用方看到 `if (bytes == 0)` 就走不下去，而另一种做法——给
 *           每个原因一个错误码——是调用方反正会忽略的码。原因由 `infr_kv_cache_init` 点名。
 * @since 0.1.0
 */
uint32_t infr_kv_cache_bytes(uint32_t layers, uint32_t kv_heads, uint32_t head_dim, uint32_t max_seq,
                             uint32_t elem_size);

/**
 * @brief [en] Bind a region to caller memory. Allocates nothing.
 * @brief [zh] 把一块区域绑到调用方的内存上。不分配任何东西。
 * @param cache [en] Receives the region.
 * @param cache [zh] 接收该区域。
 * @param base [en] Caller buffer; untouched.
 * @param base [zh] 调用方缓冲区；本函数不写它。
 * @param bytes [en] Buffer capacity in bytes.
 * @param bytes [zh] 缓冲区容量（字节）。
 * @param layers [en] Layer count.
 * @param layers [zh] 层数。
 * @param kv_heads [en] KV head count.
 * @param kv_heads [zh] KV 头数。
 * @param head_dim [en] Per-head dimension.
 * @param head_dim [zh] 每个头的维度。
 * @param max_seq [en] Token slots.
 * @param max_seq [zh] token 槽数。
 * @param elem_size [en] 1 (int8) or 4 (fp32).
 * @param elem_size [zh] 1（int8）或 4（fp32）。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null pointer or a zero axis;
 *         `INFR_ERR_UNSUPPORTED` for `elem_size` 2 (fp16 waits for P2-1); `INFR_ERR_BUFFER_TOO_SMALL`
 *         when `bytes` is under what the shape needs.
 * @return [zh] `INFR_OK`；空指针或零轴返回 `INFR_ERR_INVALID_ARGUMENT`；`elem_size` 为 2（fp16
 *         等 P2-1）返回 `INFR_ERR_UNSUPPORTED`；`bytes` 小于该形状所需时返回
 *         `INFR_ERR_BUFFER_TOO_SMALL`。
 * @note [en] The length starts at `0` and the buffer is **not** zeroed here: init answers "can this
 *           region exist", and a caller that wanted zeros says so by calling `infr_kv_cache_reset`.
 * @note [zh] 长度从 `0` 开始，而且这里**不**清零缓冲区：init 回答的是"这块区域能不能存在"，
 *           想要全零的调用方自己调 `infr_kv_cache_reset`。
 * @since 0.1.0
 */
infr_status infr_kv_cache_init(infr_kv_cache *cache, void *base, size_t bytes, uint32_t layers, uint32_t kv_heads,
                               uint32_t head_dim, uint32_t max_seq, uint32_t elem_size);

/**
 * @brief [en] Start of layer `layer`'s keys, head `head`; `NULL` when the arguments are out of range.
 * @brief [zh] 第 `layer` 层、第 `head` 个头的键起点；参数越界时返回 `NULL`。
 * @param cache [en] An initialised region.
 * @param cache [zh] 已初始化的区域。
 * @param layer [en] Layer index, `< layers`.
 * @param layer [zh] 层下标，`< layers`。
 * @param head [en] KV head index, `< kv_heads`.
 * @param head [zh] KV 头下标，`< kv_heads`。
 * @return [en] `base + ((layer * 2 * kv_heads + head) * max_seq * head_dim * elem_size)`.
 * @return [zh] `base + ((layer * 2 * kv_heads + head) * max_seq * head_dim * elem_size)`。
 * @since 0.1.0
 */
void *infr_kv_cache_k(const infr_kv_cache *cache, uint32_t layer, uint32_t head);

/**
 * @brief [en] Start of layer `layer`'s values, head `head`; `NULL` when the arguments are out of
 *            range.
 * @brief [zh] 第 `layer` 层、第 `head` 个头的值起点；参数越界时返回 `NULL`。
 * @param cache [en] An initialised region.
 * @param cache [zh] 已初始化的区域。
 * @param layer [en] Layer index, `< layers`.
 * @param layer [zh] 层下标，`< layers`。
 * @param head [en] KV head index, `< kv_heads`.
 * @param head [zh] KV 头下标，`< kv_heads`。
 * @return [en] The keys' start plus `kv_heads * max_seq * head_dim * elem_size` -- the value plane
 *         of a layer follows the layer's whole key plane, as in `[L][2][Hkv][S][D]`.
 * @return [zh] 键起点加上 `kv_heads * max_seq * head_dim * elem_size`——一层的值面紧随该层
 *         整块键面之后，即 `[L][2][Hkv][S][D]`。
 * @since 0.1.0
 */
void *infr_kv_cache_v(const infr_kv_cache *cache, uint32_t layer, uint32_t head);

/**
 * @brief [en] Zero the region and put the length back to `0`, keeping the capacity.
 * @brief [zh] 清零该区并把长度归零，容量不变。
 * @param cache [en] An initialised region.
 * @param cache [zh] 已初始化的区域。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null region.
 * @return [zh] `INFR_OK`；区域为空时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @note [en] Everything a decode writes lives inside `bytes`, so zeroing exactly `bytes` cannot
 *           miss a stale key and cannot touch the caller's neighbours either.
 * @note [zh] 解码写入的一切都在 `bytes` 之内，所以恰好清零 `bytes` 既不会漏下陈旧的键，也不会
 *           碰到调用方的邻居。
 * @since 0.1.0
 */
infr_status infr_kv_cache_reset(infr_kv_cache *cache);

#ifdef __cplusplus
} /* extern "C" */
#endif
