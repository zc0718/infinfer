// Conan::ImportStart
#include <infinfer/runtime/graph.h>

#include <cstdint>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Embedding lookup as a row gather: one registered `copy` per token.
 * @brief [zh] 嵌入查表作为行收集：每个词一次已注册的 `copy`。
 * @since 0.1.0
 */

/* This operator exists because the alternative is worse, not because it is small.
 *
 * A decoder's embedding is a gather: one row of the table per token. The library could express it as
 * a matrix product against a one-hot row -- `fc` against a basis vector -- and the numbers would be
 * identical. It would also do `vocab` multiplies and `vocab` adds to produce a copy, on a part whose
 * whole cost is a `memcpy`, and it would turn a wrong index into a silently plausible zero row
 * instead of a refusal. So the gather is its own word in the vocabulary, and it is the only operator
 * that takes an index rather than a tensor as input.
 *
 * 这个算子存在是因为另一条路更糟，而不是因为它小。
 *
 * 解码器的嵌入就是收集：每个词取表里的一行。本库可以把它写成对着 one-hot 行的矩阵乘——用 `fc` 乘
 * 一个基向量——数字一模一样。但它会用 `vocab` 次乘法加 `vocab` 次加法去产生一次复制，而这个部件
 * 的全部代价本就是一次 `memcpy`；它还会把越界下标变成一行静悄悄的零，而不是一次拒绝。所以收集在
 * 词汇表里自成一词，而且它是唯一以**下标**而不是张量作输入的算子。 */

/**
 * @brief [en] Implements the public `infr_embedding_output_shape` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_embedding_output_shape` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_embedding_output_shape(const infr_shape* table, const infr_embedding_params* params,
                                        infr_shape* out_shape) {
    uint32_t dims[2] = {0U, 0U};

    if (table == nullptr || params == nullptr || out_shape == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (table->rank != 2U || params->tokens == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Neither extent is checked for being zero, and the reason is not optimism: `infr_shape_init`
     * refuses a zero extent, so a shape that exists always has positive ones. A check for a state
     * the library cannot produce would be a line no test can reach, and an unreachable refusal is
     * not a refusal. The vocabulary size does not enter the answer at all -- a lookup writes one row
     * per token whatever the table's height.
     *
     * 两个尺寸都不检查是否为零，理由不是乐观：`infr_shape_init` 拒绝零尺寸，所以存在的形状一定
     * 都是正的。为一个本库产生不出来的状态加检查，会是一行没有任何测试能到达的代码，而到不了的
     * 拒绝不是拒绝。词表大小根本不进答案——无论表有多高，一次查表都是每个 token 一行。 */
    dims[0] = params->tokens;
    dims[1] = table->dims[1];
    return infr_shape_init(out_shape, 2U, dims);
}

/**
 * @brief [en] Implements the public `infr_embedding_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_embedding_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_embedding_f32(const infr_tensor* table, const int32_t* indices, const infr_embedding_params* params,
                               infr_tensor* output) {
    if (table == nullptr || indices == nullptr || params == nullptr || output == nullptr || table->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool f32_pair = infr_detail::is_f32(table) && infr_detail::is_f32(output);
    const bool f16_pair = table->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16;
    const bool i8_pair = table->dtype == INFR_DTYPE_I8 && output->dtype == INFR_DTYPE_I8;
    if (!f32_pair && !f16_pair && !i8_pair) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (i8_pair && !infr_detail::same_quant_mapping(table->quant, output->quant)) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (table->shape.rank != 2U || output->shape.rank != 2U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::uint32_t vocabulary = table->shape.dims[0];
    const std::uint32_t dim = table->shape.dims[1];
    if (vocabulary == 0U || dim == 0U || params->tokens == 0U || output->shape.dims[0] != params->tokens ||
        output->shape.dims[1] != dim) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Every index is checked before the first row is copied, so a table cannot be left half-written
     * by an index that only the last token trips over.
     *
     * 每个下标都在第一行被复制之前检查过，所以不会出现「只有最后一个词越界」而导致表写了一半的
     * 情况。 */
    for (std::uint32_t token = 0U; token < params->tokens; ++token) {
        if (indices[token] < 0 || static_cast<std::uint32_t>(indices[token]) >= vocabulary) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    const infr_status init = infr_kernel_init();
    if (init != INFR_OK) {
        return init;
    }
    const infr_dtype element_dtype = i8_pair ? INFR_DTYPE_I8 : (f16_pair ? INFR_DTYPE_F16 : INFR_DTYPE_F32);
    const size_t element_bytes = i8_pair ? sizeof(int8_t) : (f16_pair ? sizeof(uint16_t) : sizeof(float));
    const infr_kernel_desc* copy = infr_kernel_find_best("copy", element_dtype, INFR_QUANT_NONE);
    if (copy == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const auto* rows = static_cast<const unsigned char*>(table->data);
    auto* out = static_cast<unsigned char*>(output->data);
    for (std::uint32_t token = 0U; token < params->tokens; ++token) {
        const void* copy_in[1] = {rows +
                                  ((std::size_t)(static_cast<std::uint32_t>(indices[token]) * dim) * element_bytes)};
        void* copy_out[1] = {out + ((std::size_t)token * dim * element_bytes)};
        const infr_status status = copy->fn(copy_in, copy_out, dim, nullptr);
        if (status != INFR_OK) {
            return status;
        }
    }
    return INFR_OK;
}
