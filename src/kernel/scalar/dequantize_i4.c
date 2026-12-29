/* 4-bit weights, decoded one group of scales at a time.

 * Why the kernel exists at all: an int4 payload is half of int8's, but only if the decode is a
 * shift and a multiply. `measure_int4_decode.c` measured that increment on a55 at +24.5% over the
 * int8 dot, which is the number that decides whether a graph is worth it -- this body is the thing
 * being measured, written the way the measurement assumed.
 *
 * Two decisions are contracts rather than implementations:
 *
 *   1. **Nibble order**: element `i` is the low nibble of byte `i / 2` when `i` is even. That is
 *      the order `measure_int4_decode.c` measured and the order a little-endian packer produces,
 *      so a blob written by the Python side needs no permutation.
 *   2. **The offset is 8**, written here and not in the blob: a 4-bit code is unsigned, and the
 *      symmetric reading is `code - 8`. Storing the offset in the record would let two files
 *      disagree about what `3` means for no gain -- there is one sensible reading and it lives in
 *      the decoder.
 *
 * 4 位权重，按组解码 scale。

 * 实体为什么存在：int4 载荷是 int8 的一半，但只有在解码只是"移位 + 乘"时才成立。
 * `measure_int4_decode.c` 在 a55 上量到的增量是比 int8 点积 **+24.5%**，那张图值不值得做由这个
 * 数决定——本文件就是被度量的那个体，写法与度量时假设的一致。
 *
 * 两件事是契约而不是实现：
 *
 *   1. **半字节顺序**：元素 `i` 在 `i` 为偶数时是字节 `i / 2` 的低半字节。这正是
 *      `measure_int4_decode.c` 度量的顺序，也是小端打包器产出的顺序，于是 Python 侧写出的
 *      blob 不需要任何置换。
 *   2. **偏移是 8**，写在这里而不是写进 blob：4 位码是无符号的，对称的读法是 `code - 8`。
 *      把偏移放进记录会让两个文件对"3 是什么意思"各说各话，而一个合理的读法只该有一处。
 */
#include <stddef.h>

#include <infinfer/kernel/kernel.h>

infr_status scalar_dequantize_i4_group(const uint8_t *in, float *out, uint32_t n, const float *scales,
                                       uint32_t group_size) {
    if (in == NULL || out == NULL || scales == NULL || group_size == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < n; ++i) {
        /* The group **index**, and there is no bound to compare it with: an array carries no
         * length, so "the table has one entry per group" is a fact only the layer that owns both
         * the table and the decoded extent can check -- and that layer does (`init` refuses a table
         * whose extent does not divide `n`). A guard here would have to guess the group count from
         * `channel_count`, which is the group *size*: the first version of this loop compared the
         * index against that size and refused every decode with more groups than values per group,
         * i.e. every realistic weight matrix. The fixture `fc_i4group` (32 values per group, 128
         * groups) is what found it.
         *
         * 这里拿到的是组**下标**，而没有一个可以比较的界：数组不带长度，所以"表每组一项"只有同时
         * 拥有表和被解码范围的层能查——那一层确实在查（`init` 拒绝不整除 `n` 的表）。在这里设一个
         * 守卫，就得从 `channel_count` 猜组数，而那是组的**大小**：本循环第一版把下标与那个大小
         * 相比，于是拒掉了每一个"组数多于每组值数"的解码，也就是每一个真实的权重矩阵。发现它的是
         * 夹具 `fc_i4group`（每组 32 个值、128 组）。 */
        const uint32_t group = i / group_size;
        const uint32_t shift = (i & 1U) != 0U ? 4U : 0U;
        const int32_t code = (int32_t)((in[i / 2U] >> shift) & 0x0FU) - 8;
        out[i] = (float)code * scales[group];
    }
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_dequantize_i4` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_dequantize_i4` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_dequantize_i4(const uint8_t *in, float *out, uint32_t n, const infr_quant *quant) {
    if (in == NULL || out == NULL || quant == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* `PER_GROUP` is the only reading that has a group size; accepting `PER_TENSOR` here would
     * silently decode every value with `scale[0]`, which is a wrong number rather than a
     * missing feature.
     *
     * 只有 `PER_GROUP` 带组大小；在这里接受 `PER_TENSOR` 会悄悄用 `scale[0]` 解全部值，那是
     * 错数，不是少一个功能。 */
    if (quant->kind != INFR_QUANT_PER_GROUP || quant->channel_count == 0U || quant->channel_scales == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    return scalar_dequantize_i4_group(in, out, n, quant->channel_scales, quant->channel_count);
}
