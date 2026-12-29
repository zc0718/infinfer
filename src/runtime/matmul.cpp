// Conan::ImportStart
#include <cstdint>
#include <cstring>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Rank-2 matrix product as an L2 composition: transpose when the
 * caller's second operand is stored reduction-axis-first, then one `fc` call
 * per output element.
 * @brief [zh] 秩 2 矩阵乘作为 L2
 * 组合：调用方的第二操作数按"归约轴在前"存放时先转置，然后每个 输出元素一次
 * `fc` 调用。
 * @since 0.1.0
 */

/* Why the transpose is worth a buffer: `b` arrives as `[K, N]` from an exported
 * ONNX graph, and a column of that layout is strided by `N`. Gathering it per
 * output element would make the strided reads `M * N * K`; transposing once
 * makes them `N * K` and turns the inner loop into the contiguous dot that `fc`
 * already implements. The buffer is the whole reason `workspace` exists on this
 * operator, and the reason the header states its size as a formula rather than
 * a number.
 *
 * 为什么值得为转置开一块缓冲：`b` 从导出的 ONNX 图里来是 `[K,
 * N]`，那个布局的一列步长是 `N`。 逐输出元素去 gather 会让跨步读变成 `M * N *
 * K` 次；转置一次之后是 `N * K` 次，且内层循环 变成 `fc`
 * 已经实现的连续点积。这块缓冲正是本算子需要 `workspace`
 * 的全部理由，也是头文件把 它的尺寸写成公式而不是一个数字的理由。
 */

namespace {

/* Byte ranges of two buffers overlap. Written with `uintptr_t` because
 * comparing two unrelated pointers is unspecified in C++ and this check exists
 * precisely for the case where they are unrelated.
 *
 * 两块缓冲的字节范围是否重叠。用 `uintptr_t` 是因为在 C++
 * 里比较两个无关指针是未指定的， 而这条检查存在的理由正是"它们无关"这种情形。
 */
bool overlaps(const void* p, size_t p_bytes, const void* q, size_t q_bytes) {
    if (p == nullptr || q == nullptr || p_bytes == 0U || q_bytes == 0U) {
        return false;
    }
    const auto p_lo = reinterpret_cast<uintptr_t>(p);
    const auto q_lo = reinterpret_cast<uintptr_t>(q);
    const uintptr_t p_hi = p_lo + p_bytes;
    const uintptr_t q_hi = q_lo + q_bytes;
    return p_lo < q_hi && q_lo < p_hi;
}

} // namespace

/**
 * @brief [en] Output shape of a rank-2 matrix product.
 * @brief [zh] 秩 2 矩阵乘的输出形状。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_matmul_output_shape(const infr_shape* a_shape, const infr_shape* b_shape,
                                     const infr_matmul_params* params, infr_shape* out_shape) {
    if (a_shape == nullptr || b_shape == nullptr || params == nullptr || out_shape == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Two ways to say the geometry, and the choice is the caller's: from the operands' own shapes
     * (the ordinary case), or explicitly in the params (an operand that arrived through a
     * rank-changing `Reshape`, whose slot still carries the producer's rank). A mixture of the two
     * is refused, because "two of three extents given" has no reading that is not a guess.
     *
     * 两种说法，选择权在调用方：取自操作数自己的形状（常见情形），或显式写在参数里（操作数穿过了一个
     * 改秩的 `Reshape`，槽里仍是生产者的秩）。两者混填被拒，因为"三个尺寸给了两个"没有一种读法不是猜。 */
    const bool explicit_geometry = params->m != 0U || params->k != 0U || params->n != 0U;
    uint32_t m = 0U;
    uint32_t k = 0U;
    uint32_t n = 0U;
    if (explicit_geometry) {
        if (params->m == 0U || params->k == 0U || params->n == 0U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        m = params->m;
        k = params->k;
        n = params->n;
        /* The element counts are what make this check loud: an operand that does not hold `m * k`
         * values would be reinterpreted silently otherwise, which is the failure mode the whole
         * explicit form exists to prevent.
         *
         * 元素个数才是让这条检查响亮的那个东西：否则一个装不下 `m * k` 个值的操作数会被悄悄重新解释，
         * 而这正是"显式形式"本身要防的失败。 */
        if (a_shape->elem_count != m * k || b_shape->elem_count != n * k) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    } else {
        /* Rank is checked here and not in the product below: `dims[0]`/`dims[1]` of a rank-1 shape
         * are (extent, 0), and a "product" against a zero reduction would return OK with an empty
         * answer that reads like a correct one.
         *
         * 秩在这里查、而不是留到下面的乘积里：秩 1 的形状的 `dims[0]`/`dims[1]` 是 (长度, 0)，
         * 对着一个零长度的归约做"乘积"会返回 OK 并给出一个读起来像正确结果的空答案。 */
        if (a_shape->rank != 2U || b_shape->rank != 2U) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        m = a_shape->dims[0];
        k = a_shape->dims[1];
        const uint32_t b0 = b_shape->dims[0];
        const uint32_t b1 = b_shape->dims[1];
        const uint32_t reduction = params->transpose_b == 0U ? b0 : b1;
        n = params->transpose_b == 0U ? b1 : b0;
        if (k != reduction) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
    }
    out_shape->rank = 2U;
    out_shape->dims[0] = m;
    out_shape->dims[1] = n;
    out_shape->dims[2] = 0U;
    out_shape->dims[3] = 0U;
    out_shape->elem_count = m * n;
    return INFR_OK;
}

/**
 * @brief [en] Rank-2 matrix product over fp32, composed from the registered
 * `fc`.
 * @brief [zh] fp32 的秩 2 矩阵乘，由已注册的 `fc` 组合而成。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_matmul_f32(const infr_tensor* a, const infr_tensor* b, const infr_matmul_params* params,
                            infr_tensor* out, infr_workspace* workspace) {
    if (a == nullptr || b == nullptr || params == nullptr || out == nullptr || workspace == nullptr ||
        a->data == nullptr || b->data == nullptr || out->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool f32_pair = infr_detail::is_f32(a) && infr_detail::is_f32(b) && infr_detail::is_f32(out);
    const bool f16_pair = a->dtype == INFR_DTYPE_F16 && b->dtype == INFR_DTYPE_F16 && out->dtype == INFR_DTYPE_F16;
    const bool i8_triple = a->dtype == INFR_DTYPE_I8 && b->dtype == INFR_DTYPE_I8 && out->dtype == INFR_DTYPE_I8;
    if (!f32_pair && !f16_pair && !i8_triple) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (i8_triple) {
        if (a->quant.kind != INFR_QUANT_PER_TENSOR || b->quant.kind != INFR_QUANT_PER_TENSOR ||
            out->quant.kind != INFR_QUANT_PER_TENSOR || !(a->quant.scale > 0.0F) || !(b->quant.scale > 0.0F) ||
            !(out->quant.scale > 0.0F) || a->quant.zero_point != 0 || b->quant.zero_point != 0) {
            return INFR_ERR_UNSUPPORTED;
        }
    }
    const infr_dtype element_dtype = i8_triple ? INFR_DTYPE_I8 : (f16_pair ? INFR_DTYPE_F16 : INFR_DTYPE_F32);
    const size_t element_bytes = i8_triple ? sizeof(int8_t) : (f16_pair ? sizeof(uint16_t) : sizeof(float));
    infr_shape expected{};
    const infr_status shaped = infr_matmul_output_shape(&a->shape, &b->shape, params, &expected);
    if (shaped != INFR_OK) {
        return shaped;
    }
    if (out->shape.rank != 2U || out->shape.dims[0] != expected.dims[0] || out->shape.dims[1] != expected.dims[1]) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    const uint32_t m = expected.dims[0];
    /* The reduction extent comes from the params when they carried the geometry, because `a`'s own
     * shape may still be the producer's (rank 4 after a `Reshape`). Falling back to `dims[1]`
     * unconditionally would read four rows of a `[1, k, h, w]` operand as `k` and produce numbers
     * of the right magnitude and the wrong indices.
     *
     * 归约长度在参数带着几何时取自参数，因为 `a` 自己的形状可能还是生产者的（`Reshape` 之后的秩 4）。
     * 无条件回退到 `dims[1]`，会把一个 `[1, k, h, w]` 操作数的四「行」当成 `k`，产出量级对、下标错的数。 */
    const uint32_t k = params->k != 0U ? params->k : a->shape.dims[1];
    const uint32_t n = expected.dims[1];

    /* Each output element is read once and written once, but a row of `a` and a
   * column of `b` are read repeatedly while later outputs are still being
   * written -- so an `out` that overlaps either operand would produce numbers
   * that look like a product and are not one. Rejecting it is the loud failure;
   * the alternative is a caller debugging arithmetic that is fine.
   *
   * 每个输出元素读一次写一次，但 `a` 的一行与 `b`
   * 的一列在后继输出还在写的时候会被反复读—— 所以与被任一操作数重叠的 `out`
   * 会产出"看起来像乘积、实际不是"的数字。拒绝它是响亮的失败；
   * 另一条路是让调用方去调试一段其实没有错的算术。 */
    const size_t out_bytes = static_cast<size_t>(m) * n * element_bytes;
    if (overlaps(out->data, out_bytes, a->data, static_cast<size_t>(a->shape.elem_count) * element_bytes) ||
        overlaps(out->data, out_bytes, b->data, static_cast<size_t>(b->shape.elem_count) * element_bytes)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    const infr_status ready = infr_kernel_init();
    if (ready != INFR_OK) {
        return ready;
    }
    /* The composition is the point: the dot product comes from the registry, so
   * the tier that wins for `fc` is the tier this operator runs at.
   *
   * 组合才是重点：点积来自注册表，所以 `fc`
   * 赢下的那一档就是这个算子运行的那一档。 */
    infr_quant requant{};
    const infr_quant* dot_quant = nullptr;
    if (i8_triple) {
        requant.kind = INFR_QUANT_PER_TENSOR;
        requant.zero_point = out->quant.zero_point;
        infr_quant_set_requant(&requant, (static_cast<double>(a->quant.scale) * static_cast<double>(b->quant.scale)) /
                                             static_cast<double>(out->quant.scale));
        if (!(requant.requant_multiplier > 0.0F)) {
            return INFR_ERR_UNSUPPORTED;
        }
        dot_quant = &requant;
    }
    const infr_kernel_desc* dot =
        infr_kernel_find_best("fc", element_dtype, i8_triple ? INFR_QUANT_PER_TENSOR : INFR_QUANT_NONE);
    if (dot == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }

    const auto* a_data = static_cast<const unsigned char*>(a->data);
    const auto* b_data = static_cast<const unsigned char*>(b->data);
    auto* out_data = static_cast<unsigned char*>(out->data);

    /* Borrow scratch and hand it back on every path: `EVAL` must not grow with
   * the number of nodes executed.
   *
   * 借临时空间，并在每条返回路径上还回去：`EVAL` 不得随执行的节点数变胖。 */
    const size_t mark = infr_workspace_mark(workspace);
    const unsigned char* rows = b_data;
    void* transposed_raw = nullptr;
    if (params->transpose_b == 0U) {
        const size_t transposed_bytes = static_cast<size_t>(n) * k * element_bytes;
        const size_t alignment = i8_triple ? alignof(int8_t) : (f16_pair ? alignof(uint16_t) : alignof(float));
        const infr_status got = infr_workspace_alloc(workspace, transposed_bytes, alignment, &transposed_raw);
        if (got != INFR_OK) {
            (void)infr_workspace_release(workspace, mark);
            return got;
        }
        auto* transposed = static_cast<unsigned char*>(transposed_raw);
        /* `b` is `[K, N]` and the dot needs `[N, K]`, so this is the one
     * shape-dependent pass in the operator. It runs once per call, not once per
     * output element.
     *
     * `b` 是 `[K, N]`，而点积要 `[N, K]`，所以这是本算子里唯一依赖 shape
     * 的一趟。 它每次调用跑一遍，不是每个输出元素跑一遍。 */
        for (uint32_t kk = 0U; kk < k; ++kk) {
            const unsigned char* row = b_data + (static_cast<size_t>(kk) * n * element_bytes);
            for (uint32_t nn = 0U; nn < n; ++nn) {
                std::memcpy(/* DevSkim: ignore DS121708 */
                            transposed + ((static_cast<size_t>(nn) * k) + kk) * element_bytes,
                            row + (static_cast<size_t>(nn) * element_bytes), element_bytes);
            }
        }
        rows = transposed;
    }

    infr_status status = INFR_OK;
    for (uint32_t mm = 0U; mm < m && status == INFR_OK; ++mm) {
        const unsigned char* a_row = a_data + (static_cast<size_t>(mm) * k * element_bytes);
        for (uint32_t nn = 0U; nn < n; ++nn) {
            const void* dot_inputs[2] = {a_row, rows + (static_cast<size_t>(nn) * k * element_bytes)};
            void* dot_output[1] = {out_data + ((static_cast<size_t>(mm) * n) + nn) * element_bytes};
            status = dot->fn(dot_inputs, dot_output, k, dot_quant);
            if (status != INFR_OK) {
                break;
            }
        }
    }

    const infr_status released = infr_workspace_release(workspace, mark);
    return status == INFR_OK ? released : status;
}
