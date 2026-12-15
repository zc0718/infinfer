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

/* fp16 <-> fp32, written out rather than pulled from a library: this file links on a Cortex-M with no
 * libm, and the two conversions are the whole of what a storage format needs.
 *
 * Round-to-nearest-even, denormals flushed to zero. The flush is a decision, not an oversight: a KV
 * activation below 6.1e-5 is below the noise the model was trained in, and supporting denormals
 * would put a branch in the decode's inner loop for an exponent range nothing reads.
 *
 * 手写而不是从库里拿：这个文件要链到没有 libm 的 Cortex-M 上，而一个存储格式需要的全部就是这两个
 * 转换。就近偶数舍入，非规格化数刷成零。刷零是决定而不是疏漏：低于 6.1e-5 的 KV 激活低于模型训练
 * 时的噪声，而支持非规格化数要在解码内层循环里为一个没人读的指数区间加分支。
 */
static uint16_t f32_to_f16_bits(float value) {
    uint32_t bits;
    uint32_t sign;
    uint32_t exponent;
    uint32_t mantissa;
    /* Fixed-size bit copy (type punning), not a buffer move.
     * 固定长度的位拷贝（类型双关），不是缓冲区搬运。 */
    (void)memcpy(&bits, &value, sizeof bits); /* DevSkim: ignore DS121708 */
    sign = (bits >> 16) & 0x8000U;
    exponent = (bits >> 23) & 0xFFU;
    mantissa = bits & 0x7FFFFFU;
    if (exponent == 0xFFU) {
        /* Infinity keeps a zero mantissa; a NaN keeps one bit of it so it stays a NaN.
         *
         * 无穷保留零尾数；NaN 保留尾数的一位，好让它仍然是 NaN。 */
        return (uint16_t)(sign | 0x7C00U | (mantissa != 0U ? 0x0200U : 0U));
    }
    if (exponent == 0U) {
        return (uint16_t)sign; /* a float denormal: flushed */
    }
    {
        const int32_t rebiased = (int32_t)exponent - 127 + 15;
        uint32_t half_exponent;
        uint32_t rounded;
        if (rebiased <= 0) {
            return (uint16_t)sign; /* below the smallest normal half: flushed */
        }
        if (rebiased >= 0x1F) {
            return (uint16_t)(sign | 0x7C00U); /* saturates to infinity */
        }
        /* Round the mantissa from 23 bits to 10: add half an ulp plus the bit that makes it
         * nearest-even, then let the carry into the exponent happen by itself.
         *
         * 把尾数从 23 位舍到 10 位：加上半个 ulp 再加"就近偶数"的那一位，进位自己会走到指数上。 */
        rounded = mantissa + 0x1000U + ((mantissa >> 13) & 1U);
        half_exponent = (uint32_t)rebiased + ((rounded >> 23) & 1U);
        if (half_exponent >= 0x1FU) {
            return (uint16_t)(sign | 0x7C00U);
        }
        return (uint16_t)(sign | (half_exponent << 10) | ((rounded >> 13) & 0x3FFU));
    }
}

static float f16_bits_to_f32(uint16_t half) {
    const uint32_t sign = ((uint32_t)half & 0x8000U) << 16;
    const uint32_t exponent = ((uint32_t)half >> 10) & 0x1FU;
    const uint32_t mantissa = (uint32_t)half & 0x3FFU;
    uint32_t bits;
    float out;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            /* A denormal half is a normal float: shift its mantissa up until the implicit bit
             * appears, and the shift count is what the exponent loses. The writer flushes these,
             * but a caller may have filled the region by hand and this routine reads what is there.
             *
             * 半个非规格化数是规格化的 float：把尾数上移直到隐含位出现，移位次数就是指数要减掉的量。
             * 写入方会刷零，但调用方可能亲手填过这块区域，而这个例程读的是那里的东西。 */
            uint32_t shift = 0U;
            uint32_t m = mantissa;
            while ((m & 0x400U) == 0U) {
                m <<= 1;
                ++shift;
            }
            bits = sign | ((127U - 15U - shift) << 23) | ((m & 0x3FFU) << 13);
        }
    } else if (exponent == 0x1FU) {
        bits = sign | 0x7F800000U | (mantissa << 13);
    } else {
        bits = sign | ((exponent - 15U + 127U) << 23) | (mantissa << 13);
    }
    /* Same fixed-size type punning in the reverse direction.
     * 反方向的同类固定长度类型双关。 */
    (void)memcpy(&out, &bits, sizeof out); /* DevSkim: ignore DS121708 */
    return out;
}

static uint32_t plane_elements_of(const infr_kv_cache *cache) {
    if ((cache == NULL) || (cache->max_seq == 0U) || (cache->head_dim == 0U)) {
        return 0U;
    }
    return cache->max_seq * cache->head_dim;
}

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
            out[i] = f32_to_f16_bits(values[i]);
        }
        return INFR_OK;
    }
    /* int8 bytes are quantised against a scale this region does not carry; writing floats into them
     * would be a number nobody can get back.
     *
     * int8 的字节是按一个本区域并不携带的 scale 量化的；把 float 写进去会变成一个谁也拿不回来的数。 */
    return INFR_ERR_UNSUPPORTED;
}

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
            values[i] = f16_bits_to_f32(in[i]);
        }
        return INFR_OK;
    }
    return INFR_ERR_UNSUPPORTED;
}
