// Conan::ImportStart
#include <string.h>

#include <infinfer/runtime/kv_cache.h>
// Conan::ImportEnd

#include "dtype_internal.h"

/* The arithmetic, in one place. Every size in this file is derived from it, so a shape either fits
 * in 32 bits or does not exist -- there is no path where the byte count and the pointer strides
 * disagree because they were computed twice.
 *
 * 算术只写一遍。本文件里每个尺寸都由它推出，于是形状要么放进 32 位、要么不存在——不存在
 * "字节数与指针步长各算一次、结果不相等"的路。 */
static uint32_t block_bytes_of(const infr_kv_cache *cache) {
    return cache->max_seq * cache->head_dim * cache->elem_size;
}


/**
 * @brief [en] Implements the public `infr_kv_cache_bytes` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kv_cache_bytes` API。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_kv_cache_bytes(uint32_t layers, uint32_t kv_heads, uint32_t head_dim, uint32_t max_seq,
                             uint32_t elem_size) {
    uint64_t total;

    if ((layers == 0U) || (kv_heads == 0U) || (head_dim == 0U) || (max_seq == 0U)) {
        return 0U;
    }
    /* int8, fp16 and fp32: fp16 is storage, not arithmetic -- the cache hands back a pointer, and the
     * two conversion routines below are what a reader uses to get floats. Accepting the size without
     * them would manufacture a region nothing can read, which is exactly what this check used to
     * refuse.
     *
     * 只认 int8、fp16 与 fp32：fp16 是**存储**不是算术——缓存交回一个指针，而读它成 float 靠的是下面
     * 那两个转换例程。只接受尺寸而不给转换，正是这条检查当年拒绝的理由。 */
    if ((elem_size != 1U) && (elem_size != 2U) && (elem_size != 4U)) {
        return 0U;
    }
    total = (uint64_t)layers * 2U * (uint64_t)kv_heads * (uint64_t)max_seq * (uint64_t)head_dim * (uint64_t)elem_size;
    if (total > (uint64_t)UINT32_MAX) {
        return 0U;
    }
    return (uint32_t)total;
}

/**
 * @brief [en] Implements the public `infr_kv_cache_init` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kv_cache_init` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kv_cache_init(infr_kv_cache *cache, void *base, size_t bytes, uint32_t layers, uint32_t kv_heads,
                               uint32_t head_dim, uint32_t max_seq, uint32_t elem_size) {
    uint32_t needed;

    if ((cache == NULL) || (base == NULL)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((layers == 0U) || (kv_heads == 0U) || (head_dim == 0U) || (max_seq == 0U)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if ((elem_size != 1U) && (elem_size != 2U) && (elem_size != 4U)) {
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

/**
 * @brief [en] Implements the public `infr_kv_cache_k` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kv_cache_k` API。
 * @since 0.1.0
 * @attacher
 */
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

/**
 * @brief [en] Implements the public `infr_kv_cache_v` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kv_cache_v` API。
 * @since 0.1.0
 * @attacher
 */
void *infr_kv_cache_v(const infr_kv_cache *cache, uint32_t layer, uint32_t head) {
    uint8_t *keys = (uint8_t *)infr_kv_cache_k(cache, layer, head);

    if (keys == NULL) {
        return NULL;
    }
    return keys + ((size_t)cache->kv_heads * (size_t)block_bytes_of(cache));
}

/**
 * @brief [en] Implements the public `infr_kv_cache_reset` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kv_cache_reset` API。
 * @since 0.1.0
 * @attacher
 */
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

/* The conversion math lives in `dtype.c` so the graph kernels and this storage
 * path cannot drift apart. The KV policy is the one exception worth naming:
 * stores flush binary16 subnormals to zero (an activation below 6.1e-5 is below
 * the noise a model was trained in), while reads convert every stored bit
 * pattern exactly -- including subnormals a caller may have placed by hand.
 *
 * 转换算术住在 `dtype.c`，这样图内核与这条存储路径不会各自漂移。KV 唯一值得
 * 点名的策略例外是：写入把 binary16 次正规数刷成零（低于 6.1e-5 的激活低于模型
 * 训练时的噪声），而读取精确转换每一种存储位模式——包括调用方亲手填入的
 * 次正规数。 */

static uint32_t plane_elements_of(const infr_kv_cache *cache) {
    if ((cache == NULL) || (cache->max_seq == 0U) || (cache->head_dim == 0U)) {
        return 0U;
    }
    return cache->max_seq * cache->head_dim;
}

/**
 * @brief [en] Implements the public `infr_kv_cache_plane_store_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kv_cache_plane_store_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kv_cache_plane_store_f32(const infr_kv_cache *cache, void *plane, const float *values) {
    uint32_t count;
    uint32_t i;

    if ((cache == NULL) || (plane == NULL) || (values == NULL)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    count = plane_elements_of(cache);
    if (count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (cache->elem_size == 4U) {
        /* count comes from the validated cache geometry; plane and values are caller-owned.
         * count 来自已校验的 cache 几何；plane 和 values 由调用方提供。 */
        (void)memcpy(plane, values, (size_t)count * sizeof(float)); /* DevSkim: ignore DS121708 */
        return INFR_OK;
    }
    if (cache->elem_size == 2U) {
        uint16_t *out = (uint16_t *)plane;
        for (i = 0U; i < count; ++i) {
            out[i] = infr_detail_f16_from_f32_flush(values[i]);
        }
        return INFR_OK;
    }
    /* int8 bytes are quantised against a scale this region does not carry; writing floats into them
     * would be a number nobody can get back.
     *
     * int8 的字节是按一个本区域并不携带的 scale 量化的；把 float 写进去会变成一个谁也拿不回来的数。 */
    return INFR_ERR_UNSUPPORTED;
}

/**
 * @brief [en] Implements the public `infr_kv_cache_plane_load_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_kv_cache_plane_load_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kv_cache_plane_load_f32(const infr_kv_cache *cache, const void *plane, float *values) {
    uint32_t count;
    uint32_t i;

    if ((cache == NULL) || (plane == NULL) || (values == NULL)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    count = plane_elements_of(cache);
    if (count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (cache->elem_size == 4U) {
        /* count comes from the validated cache geometry; plane and values are caller-owned.
         * count 来自已校验的 cache 几何；plane 和 values 由调用方提供。 */
        (void)memcpy(values, plane, (size_t)count * sizeof(float)); /* DevSkim: ignore DS121708 */
        return INFR_OK;
    }
    if (cache->elem_size == 2U) {
        const uint16_t *in = (const uint16_t *)plane;
        for (i = 0U; i < count; ++i) {
            values[i] = infr_f16_to_f32(in[i]);
        }
        return INFR_OK;
    }
    return INFR_ERR_UNSUPPORTED;
}
