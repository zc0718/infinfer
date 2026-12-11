// Conan::ImportStart
#include <string.h>

#include <infinfer/runtime/kv_cache.h>
// Conan::ImportEnd

/* The arithmetic, in one place. Every size in this file is derived from it, so a shape either fits
 * in 32 bits or does not exist -- there is no path where the byte count and the pointer strides
 * disagree because they were computed twice.
 *
 * 算术只写一遍。本文件里每个尺寸都由它推出，于是形状要么放进 32 位、要么不存在——不存在
 * "字节数与指针步长各算一次、结果不相等"的路。 */
static uint32_t block_bytes_of(const infr_kv_cache *cache) {
    return cache->max_seq * cache->head_dim * cache->elem_size;
}


uint32_t infr_kv_cache_bytes(uint32_t layers, uint32_t kv_heads, uint32_t head_dim, uint32_t max_seq,
                             uint32_t elem_size) {
    uint64_t total;

    if ((layers == 0U) || (kv_heads == 0U) || (head_dim == 0U) || (max_seq == 0U)) {
        return 0U;
    }
    /* int8 and fp32 only: fp16 has no attention path yet, so accepting the size would manufacture a
     * region nothing can read (P2-1 decides it).
     *
     * 只认 int8 与 fp32：fp16 还没有 attention 通路，接受该尺寸只会造出一块谁也不能读的区域
     *（由 P2-1 裁决）。 */
    if ((elem_size != 1U) && (elem_size != 4U)) {
        return 0U;
    }
    total = (uint64_t)layers * 2U * (uint64_t)kv_heads * (uint64_t)max_seq * (uint64_t)head_dim * (uint64_t)elem_size;
    if (total > (uint64_t)UINT32_MAX) {
        return 0U;
    }
    return (uint32_t)total;
}

infr_status infr_kv_cache_init(infr_kv_cache *cache, void *base, size_t bytes, uint32_t layers, uint32_t kv_heads,
                               uint32_t head_dim, uint32_t max_seq, uint32_t elem_size) {
    uint32_t needed;

    if ((cache == NULL) || (base == NULL)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((layers == 0U) || (kv_heads == 0U) || (head_dim == 0U) || (max_seq == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((elem_size != 1U) && (elem_size != 4U)) {
        /* Name the one size that is a schedule question rather than a typo.
         *
         * 把"排期问题"的那一个尺寸点名，而不是当成拼写错误。 */
        if (elem_size == 2U) {
            return INFR_ERR_UNSUPPORTED;
        }
        return INFR_ERR_INVALID_ARGUMENT;
    }
    needed = infr_kv_cache_bytes(layers, kv_heads, head_dim, max_seq, elem_size);
    if (needed == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (bytes < (size_t)needed) {
        return INFR_ERR_BUFFER_TOO_SMALL;
    } /* The caller's bytes are left alone: init answers "can this region exist", and a caller that
     * wanted zeros asks for them with `infr_kv_cache_reset`.
     *
     * 调用方的字节原样不动：init 回答的是"这块区域能不能存在"，想要全零的调用方自己调
     * `infr_kv_cache_reset`。 */
    cache->base = (uint8_t *)base;
    cache->bytes = (size_t)needed;
    cache->layers = layers;
    cache->kv_heads = kv_heads;
    cache->head_dim = head_dim;
    cache->max_seq = max_seq;
    cache->elem_size = elem_size;
    cache->length = 0U;
    return INFR_OK;
}

void *infr_kv_cache_k(const infr_kv_cache *cache, uint32_t layer, uint32_t head) {
    if ((cache == NULL) || (cache->base == NULL)) {
        return NULL;
    }
    if ((layer >= cache->layers) || (head >= cache->kv_heads)) {
        return NULL;
    }
    /* `[L][2][Hkv]`: the key plane of a layer comes first and the value plane follows the whole
     * plane, so the head index is the innermost of the three.
     *
     * `[L][2][Hkv]`：一层的键面在前、值面紧随整面之后，所以头下标是三者里最内层的。 */
    return cache->base +
           (((size_t)layer * 2U * (size_t)cache->kv_heads) + (size_t)head) * (size_t)block_bytes_of(cache);
}

void *infr_kv_cache_v(const infr_kv_cache *cache, uint32_t layer, uint32_t head) {
    uint8_t *keys = (uint8_t *)infr_kv_cache_k(cache, layer, head);

    if (keys == NULL) {
        return NULL;
    }
    return keys + ((size_t)cache->kv_heads * (size_t)block_bytes_of(cache));
}

infr_status infr_kv_cache_reset(infr_kv_cache *cache) {
    if (cache == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (cache->base != NULL) {
        /* Exactly `bytes`: everything a decode wrote lives there, and touching a byte beyond it
         * would be writing into the caller's neighbours.
         *
         * 恰好 `bytes`：解码写入的一切都在其中，越过它一个字节就是在写调用方的邻居。 */
        (void)memset(cache->base, 0, cache->bytes);
    }
    /* Capacity, shape and element size stay: `reset` is "start over with what we already own".
     *
     * 容量、形状与元素大小都留着：`reset` 是"用已经拥有的东西重新开始"。 */
    cache->length = 0U;
    return INFR_OK;
}
