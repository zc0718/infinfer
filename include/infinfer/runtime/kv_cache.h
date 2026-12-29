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
 *            floats, fp16 halves or int8 bytes inside a buffer the **caller** owns.
 * @brief [zh] 解码器追加写入的键值缓存：`[layers][2][kv_heads][max_seq][head_dim]` 的 float、
 * fp16 半精度或 int8 字节，装在**调用方**自己的缓冲区里。
 * @note [en] Three rules, borrowed from IE's `ie_kv_cache` because they are what makes a cache a
 * cache:
 *          1. **No allocation and no free.** `base`/`bytes` come from the caller; this module only
 *             adds and multiplies. A KV region that allocates is a region whose failure mode is
 *             "worked on the dev box".
 *          2. **Layout only.** Quantising and dequantising is the attention kernel's job, so the
 *             bytes here are whatever the kernel expects and this module never looks inside them.
 *          3. **`reset` keeps the capacity.** It zeroes the region and sets the length back to 0;
 *             it does not free, shrink or re-derive anything. A cache that shrinks on reset makes
 *             every following decode re-pay the allocation.
 * @note [zh] 三条规矩借自 IE 的 `ie_kv_cache`，因为正是它们让缓存成为缓存：
 *           1. **不分配、不释放。** `base`/`bytes` 来自调用方，本模块只做加法与乘法。会分配的 KV
 *              区，其失败模式是"在我机器上是好的"。
 *           2. **只做布局。** 量化与反量化是 attention 内核的事，所以这里的字节就是内核期望的
 *              字节，本模块从不看它们的内容。
 *           3. **`reset` 保留容量。** 它清零该区并把长度归零；不释放、不缩容、不重算任何东西。
 *              会在 reset 时缩容的缓存，让之后每一次解码都重新付一遍分配的账。
 * @note [en] Element sizes: `1` (int8), `2` (fp16) and `4` (fp32). fp16 is **storage**, not
 *           arithmetic: stores round to nearest even and flush binary16 subnormals to zero, while
 *           reads decode every stored bit pattern exactly (including hand-filled subnormals).
 *           `infr_kv_cache_plane_store_f32`/`infr_kv_cache_plane_load_f32` convert through f32; an
 *           int8 region still has no scale here, so those converters refuse it.
 * @note [zh] 元素大小：`1`（int8）、`2`（fp16）与 `4`（fp32）。fp16 是**存储**不是算术：写入按
 *           就近偶数舍入并把 binary16 非规格化数刷成零，读取精确解码每一种存储位模式（包括调用方
 *           手填的非规格化数）。`infr_kv_cache_plane_store_f32`/`infr_kv_cache_plane_load_f32`
 *           经 f32 转换；int8 区在本模块仍没有 scale，所以那些转换例程拒绝它。
 * @note [en] Claim `decoder-executor-parity` (L1), pinned by
 *            `GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit`.
 * @note [zh] 主张 `decoder-executor-parity`（L1），由
 *            `GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit` 钉住。
 * @since 0.1.0
 */

/**
 * @brief [en] One KV region bound to a caller-owned buffer.
 * @brief [zh] 绑定到调用方缓冲区的一块 KV 区。
 * @since 0.1.0
 * @exporter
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
     * @brief [en] Bytes per element: 1 (int8), 2 (fp16) or 4 (fp32).
     * @brief [zh] 每个元素的字节数：1（int8）、2（fp16）或 4（fp32）。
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
 * @param elem_size [en] 1 (int8), 2 (fp16) or 4 (fp32).
 * @param elem_size [zh] 1（int8）、2（fp16）或 4（fp32）。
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
 * @exporter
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
 * @param elem_size [en] 1 (int8), 2 (fp16) or 4 (fp32).
 * @param elem_size [zh] 1（int8）、2（fp16）或 4（fp32）。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null pointer, a zero axis or an
 *         `elem_size` that is not 1, 2 or 4; `INFR_ERR_BUFFER_TOO_SMALL` when `bytes` is under
 *         what the shape needs.
 * @return [zh] `INFR_OK`；空指针、零轴、或 `elem_size` 不是 1/2/4 时返回 `INFR_ERR_INVALID_ARGUMENT`；
 *         `bytes` 小于该形状所需时返回 `INFR_ERR_BUFFER_TOO_SMALL`。
 * @since 0.1.0
 * @exporter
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
 * @exporter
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
 * @exporter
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
 * @exporter
 */
infr_status infr_kv_cache_reset(infr_kv_cache *cache);

/**
 * @brief [en] Write one plane (`infr_kv_cache_k` or `infr_kv_cache_v`) from floats, in the region's
 *        own element size.
 * @brief [zh] 按区域自己的元素尺寸，把一块平面（`infr_kv_cache_k` 或 `infr_kv_cache_v`）从 float 写入。
 * @param cache [en] An initialised region.
 * @param cache [zh] 已初始化的区域。
 * @param plane [en] A plane pointer from `infr_kv_cache_k`/`v`.
 * @param plane [zh] 来自 `infr_kv_cache_k`/`v` 的平面指针。
 * @param values [en] `max_seq * head_dim` floats, the plane's whole extent.
 * @param values [zh] `max_seq * head_dim` 个 float，即该平面的整个范围。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null argument;
 *         `INFR_ERR_UNSUPPORTED` for an int8 region -- those bytes are quantised against a scale the
 *         region does not carry, so writing floats into it would be a silently different number.
 * @return [zh] `INFR_OK`；空参数返回 `INFR_ERR_INVALID_ARGUMENT`；int8 区返回
 *         `INFR_ERR_UNSUPPORTED`——那些字节是按一个区域并不携带的 scale 量化的，把 float 写进去就是
 *         一个悄悄不同的数。
 * @note [en] fp16 is stored round-to-nearest-even with denormals flushed: a KV activation below
 *        `6.1e-5` is below the noise the model was trained in, and supporting denormals would put a
 *        branch in the decode's inner loop for an exponent range nothing reads.
 * @note [zh] fp16 按就近偶数舍入存储，非规格化数刷成零：低于 `6.1e-5` 的 KV 激活低于模型训练时的
 *        噪声，而支持非规格化数要在解码内层循环里为一个没人读的指数区间加分支。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kv_cache_plane_store_f32(const infr_kv_cache *cache, void *plane, const float *values);

/**
 * @brief [en] Read one plane back as floats, converting fp16 to fp32 exactly.
 * @brief [zh] 把一块平面按 float 读回，fp16 精确转成 fp32。
 * @param cache [en] An initialised region.
 * @param cache [zh] 已初始化的区域。
 * @param plane [en] A plane pointer from `infr_kv_cache_k`/`v`.
 * @param plane [zh] 来自 `infr_kv_cache_k`/`v` 的平面指针。
 * @param values [en] Receives `max_seq * head_dim` floats.
 * @param values [zh] 接收 `max_seq * head_dim` 个 float。
 * @return [en] `INFR_OK`; `INFR_ERR_INVALID_ARGUMENT` for a null argument;
 *         `INFR_ERR_UNSUPPORTED` for an int8 region (same reason as the store routine).
 * @return [zh] `INFR_OK`；空参数返回 `INFR_ERR_INVALID_ARGUMENT`；int8 区返回
 *         `INFR_ERR_UNSUPPORTED`（理由同写入例程）。
 * @note [en] This is what keeps attention in fp32: the routine is handed floats, so every accumulate
 *        it does is fp32 whatever the cache stores. Storage is a size decision; arithmetic is not.
 * @note [zh] 这就是 attention 保持在 fp32 的方式：例程拿到的是 float，于是它做的每次累加都是 fp32，
 *        无论缓存存的是什么。存储是尺寸决定，算术不是。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_kv_cache_plane_load_f32(const infr_kv_cache *cache, const void *plane, float *values);

#ifdef __cplusplus
} /* extern "C" */
#endif
