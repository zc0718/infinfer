// Conan::ImportStart
#include <infinfer/runtime/graph.h>

#include <cstdint>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Scaled dot-product attention as an L2 composition: `fc` for the scores, the five cells
 *            of softmax for the weights, `scale` and `add` for the weighted sum.
 * @brief [zh] 缩放点积注意力作为 L2 组合：分数用 `fc`，权重用 softmax 的五个格，加权求和用
 *            `scale` 与 `add`。
 * @since 0.1.0
 */

/* What this file decides, and what it deliberately does not.
 *
 * It decides **which elements are read**: per head, per query row, a prefix of the keys. The causal
 * offset (`tkv - tq`) is written out here because it is the one piece of this operator a decoder can
 * get backwards without the numbers looking wrong.
 *
 * It decides **which cell does what**, and nothing else: the score is the registered `fc` dot
 * product; the weights are `max`, `shift`, `exp`, `sum` and `div` -- the same steps `softmax.cpp`
 * takes, so a tier that speeds any of them up speeds this operator up; and the weighted sum is one
 * `scale` per key row plus one `add` into the row being written. There is no arithmetic in this
 * file.
 *
 * Grouped-query attention is a **mapping**, not a copy: query head `h` reads key head
 * `h / (heads / kv_heads)`. A decoder's `repeat_kv` materialises the repeated heads; here the repeat
 * is only a divisor, and a test checks the two agree.
 *
 * 这个文件决定什么、以及它刻意不决定什么。
 *
 * 它决定**读哪些元素**：逐头、逐查询行，读键的一段前缀。因果偏移（`tkv - tq`）写在这里，因为它是
 * 本算子唯一一件「弄反了也不会显得错」的事。
 *
 * 它决定**哪个格干什么**，别的什么都不决定：分数是已注册的 `fc` 点积；权重是 `max`、`shift`、
 * `exp`、`sum`、`div`——与 `softmax.cpp` 同样的步骤，所以其中任何一格变快，本算子就变快；加权求和
 * 是每键行一次 `scale` 加一次 `add` 进正在写的那一行。本文件没有任何算术。
 *
 * 分组查询注意力靠**映射**而不是复制：第 `h` 个查询头读第 `h / (heads / kv_heads)` 个键头。解码器
 * 的 `repeat_kv` 会把重复的头写出来；这里的重复只是一个除数，且测试钉住两者一致。 */

namespace {

struct attention_plan {
    std::uint32_t heads;
    std::uint32_t repeat;
    std::uint32_t queries;
    std::uint32_t keys;
    std::uint32_t dim;
};

infr_status build_plan(const infr_tensor* query, const infr_tensor* key, const infr_tensor* value,
                       const infr_attention_params* params, const infr_tensor* output, attention_plan* plan) {
    if (query->shape.rank != 3U || key->shape.rank != 3U || value->shape.rank != 3U || output->shape.rank != 3U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::uint32_t heads = query->shape.dims[0];
    const std::uint32_t queries = query->shape.dims[1];
    const std::uint32_t dim = query->shape.dims[2];
    const std::uint32_t kv_heads = key->shape.dims[0];
    const std::uint32_t keys = key->shape.dims[1];
    if (heads == 0U || queries == 0U || dim == 0U || kv_heads == 0U || keys == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* `heads % kv_heads == 0` is checked rather than assumed: a key with three heads under four
     * query heads has no mapping, and integer division would invent one.
     *
     * `heads % kv_heads == 0` 是检查过的而不是假设的：四个查询头配三个键头没有映射，而整数除法会
     * 凭空造一个出来。 */
    if (params->heads != heads || (heads % kv_heads) != 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (key->shape.dims[2] != dim || value->shape.dims[0] != kv_heads || value->shape.dims[1] != keys ||
        value->shape.dims[2] != dim) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (output->shape.dims[0] != heads || output->shape.dims[1] != queries || output->shape.dims[2] != dim) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    plan->heads = heads;
    plan->repeat = heads / kv_heads;
    plan->queries = queries;
    plan->keys = keys;
    plan->dim = dim;
    return INFR_OK;
}

} // namespace

infr_status infr_attention_f32(const infr_tensor* query, const infr_tensor* key, const infr_tensor* value,
                               const infr_attention_params* params, infr_tensor* output, infr_workspace* workspace) {
    if (query == nullptr || key == nullptr || value == nullptr || params == nullptr || output == nullptr ||
        workspace == nullptr || query->data == nullptr || key->data == nullptr || value->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!infr_detail::is_f32(query) || !infr_detail::is_f32(key) || !infr_detail::is_f32(value) ||
        !infr_detail::is_f32(output)) {
        return INFR_ERR_UNSUPPORTED;
    }
    attention_plan plan{};
    infr_status status = build_plan(query, key, value, params, output, &plan);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* product = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* peak = infr_kernel_find_best("max", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* shift = infr_kernel_find_best("shift", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* exponential = infr_kernel_find_best("exp", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* total = infr_kernel_find_best("sum", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* scaled = infr_kernel_find_best("scale", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* divided = infr_kernel_find_best("div", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* plus = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (product == nullptr || peak == nullptr || shift == nullptr || exponential == nullptr || total == nullptr ||
        scaled == nullptr || divided == nullptr || plus == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const std::size_t mark = infr_workspace_mark(workspace);
    void* scores_raw = nullptr;
    void* product_raw = nullptr;
    if (infr_workspace_alloc(workspace, (std::size_t)plan.keys * sizeof(float), alignof(float), &scores_raw) !=
            INFR_OK ||
        infr_workspace_alloc(workspace, (std::size_t)plan.dim * sizeof(float), alignof(float), &product_raw) !=
            INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    auto* scores = static_cast<float*>(scores_raw);
    auto* weighted = static_cast<float*>(product_raw);
    const auto* q = static_cast<const float*>(query->data);
    const auto* k = static_cast<const float*>(key->data);
    const auto* v = static_cast<const float*>(value->data);
    auto* out = static_cast<float*>(output->data);
    const float one = 1.0F;
    const float minus_one = -1.0F;
    /* `tq < tkv` means the query rows are the *last* `tq` positions of the key range -- the shape a
     * decoder has when it appends one position to a cache. The offset is computed once, outside the
     * loops, because every row shares it.
     *
     * `tq < tkv` 表示查询行是键范围里**最后** `tq` 个位置——解码器往缓存末尾追加一个位置时正是这个
     * 形状。偏移在循环外算一次，因为每一行都相同。 */
    const std::uint32_t offset = plan.keys > plan.queries ? plan.keys - plan.queries : 0U;

    for (std::uint32_t head = 0U; head < plan.heads && status == INFR_OK; ++head) {
        const float* keys_of_head = k + ((std::size_t)(head / plan.repeat) * plan.keys * plan.dim);
        const float* values_of_head = v + ((std::size_t)(head / plan.repeat) * plan.keys * plan.dim);
        for (std::uint32_t row = 0U; row < plan.queries && status == INFR_OK; ++row) {
            const float* query_row = q + ((((std::size_t)head * plan.queries) + row) * plan.dim);
            float* out_row = out + ((((std::size_t)head * plan.queries) + row) * plan.dim);
            /* Only the prefix this row is allowed to see is computed. A future score is not merely
             * masked away, it is never formed -- so no masking mistake can leak it back.
             *
             * 只计算这一行被允许看到的那段前缀。未来的分数不只是被掩掉，而是根本不会被算出来——于是
             * 任何掩码上的疏漏都漏不回来。 */
            const std::uint32_t limit = params->causal != 0U ? (offset + row + 1U) : plan.keys;
            for (std::uint32_t j = 0U; j < limit && status == INFR_OK; ++j) {
                const void* dot_in[2] = {query_row, keys_of_head + ((std::size_t)j * plan.dim)};
                void* dot_out[1] = {&scores[j]};
                status = product->fn(dot_in, dot_out, plan.dim, nullptr);
            }
            /* `scores * scale` once for the row rather than once per score, then the softmax the
             * five cells spell out. The row maximum is subtracted because that is what keeps
             * `exp` finite for logits above ~88.
             *
             * 整行一次性 `scores * scale`，而不是每个分数一次，然后是五个格拼出的 softmax。减去行
             * 最大值，是为了让超过约 88 的 logit 取 `exp` 后仍然有限。 */
            float reciprocal = 0.0F;
            if (status == INFR_OK) {
                const void* scaled_in[2] = {scores, &params->scale};
                void* scaled_out[1] = {scores};
                status = scaled->fn(scaled_in, scaled_out, limit, nullptr);
            }
            if (status == INFR_OK) {
                float maximum = 0.0F;
                const void* peak_in[1] = {scores};
                void* peak_out[1] = {&maximum};
                status = peak->fn(peak_in, peak_out, limit, nullptr);
                /* `shift` adds its offset, so the negation is a `scale` by -1 -- the same trick
                 * `softmax.cpp` uses, kept visible here because "shift" that subtracts is what the
                 * reader expects and this is why it does not.
                 *
                 * `shift` 是加上偏移，所以取负是一次乘 -1 的 `scale`——与 `softmax.cpp` 相同的手法，
                 * 在这里写明白，因为读者会以为 `shift` 就是减，而这里正是它为什么不是。 */
                const void* negate_in[2] = {&maximum, &minus_one};
                void* negate_out[1] = {&maximum};
                const void* shift_in[2] = {scores, &maximum};
                void* shift_out[1] = {scores};
                const void* exp_in[1] = {scores};
                void* exp_out[1] = {scores};
                if (status == INFR_OK) {
                    status = scaled->fn(negate_in, negate_out, 1U, nullptr);
                }
                if (status == INFR_OK) {
                    status = shift->fn(shift_in, shift_out, limit, nullptr);
                }
                if (status == INFR_OK) {
                    status = exponential->fn(exp_in, exp_out, limit, nullptr);
                }
                /* The sum cannot underflow to zero: one score in the row *is* the maximum, so its
                 * exponential is exactly 1 and the sum is at least 1. That is why the reciprocal
                 * below needs no guard, and it is a property of the max subtraction rather than of
                 * this loop.
                 *
                 * 和不可能下溢成零：行内必有一个分数正是最大值，它的指数精确为 1，所以和至少是 1。
                 * 这就是下面的倒数不需要兜底的原因，而这是减最大值带来的性质，不是这个循环的。 */
                float sum = 0.0F;
                const void* sum_in[1] = {scores};
                void* sum_out[1] = {&sum};
                if (status == INFR_OK) {
                    status = total->fn(sum_in, sum_out, limit, nullptr);
                }
                const void* div_in[2] = {&one, &sum};
                void* div_out[1] = {&reciprocal};
                if (status == INFR_OK) {
                    status = divided->fn(div_in, div_out, 1U, nullptr);
                }
                const void* norm_in[2] = {scores, &reciprocal};
                void* norm_out[1] = {scores};
                if (status == INFR_OK) {
                    status = scaled->fn(norm_in, norm_out, limit, nullptr);
                }
            }
            /* Weighted sum, one key row at a time: the first row is written straight into the output
             * row, every later one lands in scratch and is `add`ed. The alternative -- a transposed
             * copy of `v` plus one `fc` per output element -- needs a layout pass and more calls at
             * these sizes.
             *
             * 加权求和，逐个键行：第一行直接写进输出行，之后的每行先落到临时区再 `add`。另一条路——
             * 把 `v` 转置一份、每个输出元素一次 `fc`——在这个尺寸下要多一趟搬动和更多调用。 */
            for (std::uint32_t j = 0U; j < limit && status == INFR_OK; ++j) {
                const void* term_in[2] = {values_of_head + ((std::size_t)j * plan.dim), &scores[j]};
                void* term_out[1] = {j == 0U ? out_row : weighted};
                status = scaled->fn(term_in, term_out, plan.dim, nullptr);
                if (status == INFR_OK && j != 0U) {
                    const void* accumulate_in[2] = {out_row, weighted};
                    void* accumulate_out[1] = {out_row};
                    status = plus->fn(accumulate_in, accumulate_out, plan.dim, nullptr);
                }
            }
        }
    }

    /* Neither loop can leave early: both are guarded by `status == INFR_OK`, so reaching this line is
 * the only way out and the release does not need a label to jump to. The operators next to this one
 * use `goto cleanup` because they allocate per row; this one allocates once.
 *
 * 两个循环都不会提前退出：都以 `status == INFR_OK` 为条件，所以走到这一行是唯一的出口，释放不需要
 * 一个标签来跳。旁边的算子用 `goto cleanup`，因为它们逐行申请；本算子只申请一次。 */
    (void)infr_workspace_release(workspace, mark);
    return status;
}
