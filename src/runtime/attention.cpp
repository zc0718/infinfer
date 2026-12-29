// Conan::ImportStart
#include <infinfer/runtime/graph.h>

#include <cstdint>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] Scaled dot-product attention as an L2 composition, in two shapes:
 * over a whole prompt, and one decode step over a key/value cache.
 * @brief [zh] 缩放点积注意力作为 L2
 * 组合，两种形状：整段提示上的一次，以及在一份键/值缓存上的 一步解码。
 * @since 0.1.0
 */

/* What this file decides, and what it deliberately does not.
 *
 * It decides **which elements are read**: per head, a prefix of the keys. The
 * causal offset
 * (`tkv - tq`) and the cache slot are written out here because they are the
 * pieces a decoder can get backwards without the numbers looking wrong.
 *
 * It decides **which cell does what**, and nothing else: the score is the
 * registered `fc` dot product; the weights are `max`, `shift`, `exp`, `sum` and
 * `div` -- the same steps `softmax.cpp` takes, so a tier that speeds any of
 * them up speeds this operator up; the weighted sum is one `scale` per key row
 * plus one `add` into the row being written; and the cache append is `copy`.
 * There is no arithmetic in this file.
 *
 * Grouped-query attention is a **mapping**, not a copy: query head `h` reads
 * key head `h / (heads / kv_heads)`.
 *
 * 这个文件决定什么、以及它刻意不决定什么。
 *
 * 它决定**读哪些元素**：逐头、读键的一段前缀。因果偏移（`tkv -
 * tq`）与缓存槽位写在这里，因为它们
 * 正是解码器最容易弄反、而弄反了也不会显得错的东西。
 *
 * 它决定**哪个格干什么**，别的什么都不决定：分数是已注册的 `fc` 点积；权重是
 * `max`、`shift`、 `exp`、`sum`、`div`——与 `softmax.cpp`
 * 同样的步骤；加权求和是每键行一次 `scale` 加一次 `add`； 缓存的追加是
 * `copy`。本文件没有任何算术。
 *
 * 分组查询注意力靠**映射**而不是复制：第 `h` 个查询头读第 `h / (heads /
 * kv_heads)` 个键头。 */

namespace {

/* The eight cells one attention row needs, plus `copy` for the decode step.
 * Looked up once per call rather than per row: the registry is a lookup, and
 * doing it inside a loop over heads is the shape that makes an operator look
 * slow for no reason.
 *
 * 一行注意力需要的八个格，外加解码步用的
 * `copy`。每次调用查一次而不是每行查一次：注册表是一次查找，
 * 把它放进逐头的循环里，是让算子白白显得慢的形状。 */
struct attention_cells {
    const infr_kernel_desc* product;
    const infr_kernel_desc* peak;
    const infr_kernel_desc* shift;
    const infr_kernel_desc* exponential;
    const infr_kernel_desc* total;
    const infr_kernel_desc* scaled;
    const infr_kernel_desc* divided;
    const infr_kernel_desc* plus;
    const infr_kernel_desc* copy;
};

infr_status find_cells(attention_cells* cells) {
    const infr_status init = infr_kernel_init();
    if (init != INFR_OK) {
        return init;
    }
    cells->product = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    cells->peak = infr_kernel_find_best("max", INFR_DTYPE_F32, INFR_QUANT_NONE);
    cells->shift = infr_kernel_find_best("shift", INFR_DTYPE_F32, INFR_QUANT_NONE);
    cells->exponential = infr_kernel_find_best("exp", INFR_DTYPE_F32, INFR_QUANT_NONE);
    cells->total = infr_kernel_find_best("sum", INFR_DTYPE_F32, INFR_QUANT_NONE);
    cells->scaled = infr_kernel_find_best("scale", INFR_DTYPE_F32, INFR_QUANT_NONE);
    cells->divided = infr_kernel_find_best("div", INFR_DTYPE_F32, INFR_QUANT_NONE);
    cells->plus = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    cells->copy = infr_kernel_find_best("copy", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (cells->product == nullptr || cells->peak == nullptr || cells->shift == nullptr ||
        cells->exponential == nullptr || cells->total == nullptr || cells->scaled == nullptr ||
        cells->divided == nullptr || cells->plus == nullptr || cells->copy == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    return INFR_OK;
}

/* Turn one row of scores into softmax weights in place: scale, subtract the row
 * maximum, exponentiate, divide by the sum. Kept separate from the dot-product
 * loop because both the f32 and the f16 row readers feed the same f32 score
 * buffer into this chain.
 *
 * 把一行分数就地变成 softmax
 * 权重：乘系数、减去行最大值、取指数、除以总和。它与点积循环分开， 因为 f32 与
 * f16 两种行读取器都把这同一块 f32 分数缓冲区喂进这条链。 */
infr_status normalize_scores(const attention_cells& cells, float* scores, std::uint32_t limit, float scale) {
    const void* scale_in[2] = {scores, &scale};
    void* scale_out[1] = {scores};
    const void* peak_in[1] = {scores};
    float maximum = 0.0F;
    void* peak_out[1] = {&maximum};
    const float minus_one = -1.0F;
    /* `shift` adds its offset, so the negation is a `scale` by -1 -- the same
   * trick `softmax.cpp` uses, kept visible here because a reader expects
   * "shift" that subtracts.
   *
   * `shift` 是加上偏移，所以取负是一次乘 -1 的 `scale`——与 `softmax.cpp`
   * 相同的手法，在这里写明白， 因为读者会以为 `shift` 就是减。 */
    const void* negate_in[2] = {&maximum, &minus_one};
    void* negate_out[1] = {&maximum};
    const void* shift_in[2] = {scores, &maximum};
    void* shift_out[1] = {scores};
    const void* exp_in[1] = {scores};
    void* exp_out[1] = {scores};
    float sum = 0.0F;
    const void* sum_in[1] = {scores};
    void* sum_out[1] = {&sum};
    const float one = 1.0F;
    float reciprocal = 0.0F;
    const void* div_in[2] = {&one, &sum};
    void* div_out[1] = {&reciprocal};
    const void* norm_in[2] = {scores, &reciprocal};
    void* norm_out[1] = {scores};
    infr_status status = cells.scaled->fn(scale_in, scale_out, limit, nullptr);
    if (status == INFR_OK) {
        status = cells.peak->fn(peak_in, peak_out, limit, nullptr);
    }
    if (status == INFR_OK) {
        status = cells.scaled->fn(negate_in, negate_out, 1U, nullptr);
    }
    if (status == INFR_OK) {
        status = cells.shift->fn(shift_in, shift_out, limit, nullptr);
    }
    if (status == INFR_OK) {
        status = cells.exponential->fn(exp_in, exp_out, limit, nullptr);
    }
    if (status == INFR_OK) {
        status = cells.total->fn(sum_in, sum_out, limit, nullptr);
    }
    if (status == INFR_OK) {
        status = cells.divided->fn(div_in, div_out, 1U, nullptr);
    }
    if (status == INFR_OK) {
        status = cells.scaled->fn(norm_in, norm_out, limit, nullptr);
    }
    return status;
}

/* One query row against `limit` key rows: score, scale, softmax, weighted sum.
 *
 * The weights come from the same five steps `softmax.cpp` takes, including the
 * subtraction of the row maximum -- which is also why the reciprocal below
 * needs no guard: one score in the row *is* the maximum, so its exponential is
 * exactly 1 and the sum is at least 1.
 *
 * 一条查询行对 `limit` 条键行：分数、缩放、softmax、加权求和。
 *
 * 权重走的是与 `softmax.cpp`
 * 相同的五步，包括减去行最大值——这也是下面的倒数不需要兜底的原因：行内
 * 必有一个分数正是最大值，它的指数精确为 1，所以和至少是 1。 */
infr_status attend_row(const attention_cells& cells, const float* query_row, const float* keys, const float* values,
                       std::uint32_t limit, std::uint32_t dim, float scale, float* scores, float* weighted,
                       float* out_row) {
    for (std::uint32_t j = 0U; j < limit; ++j) {
        const void* dot_in[2] = {query_row, keys + ((std::size_t)j * dim)};
        void* dot_out[1] = {&scores[j]};
        const infr_status status = cells.product->fn(dot_in, dot_out, dim, nullptr);
        if (status != INFR_OK) {
            return status;
        }
    }
    infr_status status = normalize_scores(cells, scores, limit, scale);
    /* Weighted sum, one key row at a time: the first row is written straight into
   * the output row, every later one lands in scratch and is `add`ed. The
   * alternative -- a transposed copy of the values plus one `fc` per output
   * element -- needs a layout pass and more calls at these sizes.
   *
   * 加权求和，逐个键行：第一行直接写进输出行，之后的每行先落到临时区再
   * `add`。另一条路——把值转置 一份、每个输出元素一次
   * `fc`——在这个尺寸下要多一趟搬动和更多调用。 */
    for (std::uint32_t j = 0U; j < limit && status == INFR_OK; ++j) {
        const void* term_in[2] = {values + ((std::size_t)j * dim), &scores[j]};
        void* term_out[1] = {j == 0U ? out_row : weighted};
        status = cells.scaled->fn(term_in, term_out, dim, nullptr);
        if (status == INFR_OK && j != 0U) {
            const void* accumulate_in[2] = {out_row, weighted};
            void* accumulate_out[1] = {out_row};
            status = cells.plus->fn(accumulate_in, accumulate_out, dim, nullptr);
        }
    }
    return status;
}

/* Narrow row reader: every operand is widened to f32 into scratch rows for the
 * registered cells, and the caller stores the weighted result once. `row_buf`
 * is reused for key and value rows because the two loops never overlap.
 *
 * 窄类型行读取器：每个操作数都扩成 f32
 * 放进临时行再交给已注册的格，调用方一次写回加权结果。 `row_buf`
 * 在键行与值行之间复用，因为两段循环不重叠。 */
template <typename T, typename QueryConvert, typename KeyConvert, typename ValueConvert>
infr_status attend_row_converted(const attention_cells& cells, const T* query_row, QueryConvert query_convert,
                                 const T* keys, KeyConvert key_convert, const T* values, ValueConvert value_convert,
                                 std::uint32_t limit, std::uint32_t dim, float scale, float* scores, float* weighted,
                                 float* query_buf, float* row_buf, float* out_buf) {
    for (std::uint32_t i = 0U; i < dim; ++i) {
        query_buf[i] = query_convert(query_row[i]);
    }
    for (std::uint32_t j = 0U; j < limit; ++j) {
        const T* key_row = keys + ((std::size_t)j * dim);
        for (std::uint32_t i = 0U; i < dim; ++i) {
            row_buf[i] = key_convert(key_row[i]);
        }
        const void* dot_in[2] = {query_buf, row_buf};
        void* dot_out[1] = {&scores[j]};
        const infr_status status = cells.product->fn(dot_in, dot_out, dim, nullptr);
        if (status != INFR_OK) {
            return status;
        }
    }
    infr_status status = normalize_scores(cells, scores, limit, scale);
    for (std::uint32_t j = 0U; j < limit && status == INFR_OK; ++j) {
        const T* value_row = values + ((std::size_t)j * dim);
        for (std::uint32_t i = 0U; i < dim; ++i) {
            row_buf[i] = value_convert(value_row[i]);
        }
        const void* term_in[2] = {row_buf, &scores[j]};
        void* term_out[1] = {j == 0U ? out_buf : weighted};
        status = cells.scaled->fn(term_in, term_out, dim, nullptr);
        if (status == INFR_OK && j != 0U) {
            const void* accumulate_in[2] = {out_buf, weighted};
            void* accumulate_out[1] = {out_buf};
            status = cells.plus->fn(accumulate_in, accumulate_out, dim, nullptr);
        }
    }
    return status;
}

/* FP16 row reader: binary16 is storage/IO only, so every operand is widened to
 * f32 for the registered cells and the weighted result is rounded once by the
 * caller at the final store.
 *
 * FP16 行读取器：binary16 只作存储/IO，因此每个操作数都扩成 f32
 * 再交给已注册的格，加权结果由调用方 在最终写回时只舍入一次。 */
infr_status attend_row_f16(const attention_cells& cells, const std::uint16_t* query_row, const std::uint16_t* keys,
                           const std::uint16_t* values, std::uint32_t limit, std::uint32_t dim, float scale,
                           float* scores, float* weighted, float* query_buf, float* row_buf, float* out_buf) {
    return attend_row_converted(cells, query_row, infr_f16_to_f32, keys, infr_f16_to_f32, values, infr_f16_to_f32,
                                limit, dim, scale, scores, weighted, query_buf, row_buf, out_buf);
}

/* INT8 row reader: bytes are dequantised with their own per-tensor records into
 * the same f32 row buffers the registered cells operate on, and the caller
 * quantises the weighted result once.
 *
 * INT8 行读取器：字节按各自的逐张量记录解到已注册格操作的那些 f32
 * 行缓冲，调用方在加权结果 处量化一次。 */
infr_status attend_row_i8(const attention_cells& cells, const std::int8_t* query_row, const infr_quant& query_quant,
                          const std::int8_t* keys, const infr_quant& key_quant, const std::int8_t* values,
                          const infr_quant& value_quant, std::uint32_t limit, std::uint32_t dim, float scale,
                          float* scores, float* weighted, float* query_buf, float* row_buf, float* out_buf) {
    return attend_row_converted(
        cells, query_row, [&](std::int8_t value) { return infr_detail::dequantize_i8(value, query_quant); }, keys,
        [&](std::int8_t value) { return infr_detail::dequantize_i8(value, key_quant); }, values,
        [&](std::int8_t value) { return infr_detail::dequantize_i8(value, value_quant); }, limit, dim, scale, scores,
        weighted, query_buf, row_buf, out_buf);
}

struct attention_plan {
    std::uint32_t heads;
    std::uint32_t repeat;
    std::uint32_t keys;
    std::uint32_t dim;
};

/* Allocate the three f32 scratch rows used by the narrow readers. */
infr_status alloc_row_scratch(infr_workspace* workspace, std::size_t mark, std::uint32_t dim, float** query_buf,
                              float** row_buf, float** out_buf) {
    void* extra_raw = nullptr;
    if (infr_workspace_alloc(workspace, static_cast<std::size_t>(dim) * 3U * sizeof(float), alignof(float),
                             &extra_raw) != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    *query_buf = static_cast<float*>(extra_raw);
    *row_buf = *query_buf + dim;
    *out_buf = *row_buf + dim;
    return INFR_OK;
}

/* Drive the registered row reader over heads (and prompt rows), then store each
 * result. */
template <typename T, typename RowFn, typename StoreFn>
infr_status attend_rows(const attention_plan& plan, const T* query, std::uint32_t query_head_stride, const T* key,
                        const T* value, std::uint32_t key_head_stride, T* output, std::uint32_t rows,
                        std::uint32_t keys, bool causal, std::uint32_t causal_offset, RowFn row_fn, StoreFn store_fn) {
    infr_status status = INFR_OK;
    for (std::uint32_t head = 0U; head < plan.heads && status == INFR_OK; ++head) {
        const std::size_t kv_base = static_cast<std::size_t>(head / plan.repeat) * key_head_stride;
        for (std::uint32_t row = 0U; row < rows && status == INFR_OK; ++row) {
            const std::size_t q_base = (static_cast<std::size_t>(head) * query_head_stride) + (row * plan.dim);
            const std::uint32_t limit = causal ? (causal_offset + row + 1U) : keys;
            status = row_fn(query + q_base, key + kv_base, value + kv_base, limit);
            if (status == INFR_OK) {
                store_fn(output + q_base);
            }
        }
    }
    return status;
}

/* The shared part of both entry points: rank, the key/value shapes, and the
 * head mapping. The query row count differs -- a prompt has many, a decode step
 * has one -- and it is returned rather than assumed, so the two callers cannot
 * disagree about it.
 *
 * 两个入口共用的部分：秩、键/值的形状、以及头的映射。查询行数不同——整段提示有很多行，一步解码只有
 * 一行——它作为结果返回而不是被假定，于是两个调用方不可能对它有分歧。 */
infr_status plan_common(const infr_tensor* query, const infr_tensor* key, const infr_tensor* value, std::uint32_t heads,
                        const infr_tensor* output, std::uint32_t keys, attention_plan* plan, std::uint32_t* queries) {
    if (query->shape.rank != 3U || key->shape.rank != 3U || value->shape.rank != 3U || output->shape.rank != 3U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::uint32_t kv_heads = key->shape.dims[0];
    const std::uint32_t dim = query->shape.dims[2];
    if (heads == 0U || dim == 0U || kv_heads == 0U || keys == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* `heads % kv_heads == 0` is checked rather than assumed: a key with three
   * heads under four query heads has no mapping, and integer division would
   * invent one.
   *
   * `heads % kv_heads == 0`
   * 是检查过的而不是假设的：四个查询头配三个键头没有映射，而整数除法会
   * 凭空造一个出来。 */
    if (query->shape.dims[0] != heads || (heads % kv_heads) != 0U || key->shape.dims[2] != dim ||
        value->shape.dims[0] != kv_heads || value->shape.dims[1] != keys || value->shape.dims[2] != dim ||
        output->shape.dims[0] != heads || output->shape.dims[1] != query->shape.dims[1] ||
        output->shape.dims[2] != dim) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    plan->heads = heads;
    plan->repeat = heads / kv_heads;
    plan->keys = keys;
    plan->dim = dim;
    *queries = query->shape.dims[1];
    return INFR_OK;
}

} // namespace

/**
 * @brief [en] Implements the public `infr_attention_f32` API declared in the
 * header.
 * @brief [zh] 实现公共头中声明的 `infr_attention_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_attention_f32(const infr_tensor* query, const infr_tensor* key, const infr_tensor* value,
                               const infr_attention_params* params, infr_tensor* output, infr_workspace* workspace) {
    if (query == nullptr || key == nullptr || value == nullptr || params == nullptr || output == nullptr ||
        workspace == nullptr || query->data == nullptr || key->data == nullptr || value->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool f32_all = infr_detail::is_f32(query) && infr_detail::is_f32(key) && infr_detail::is_f32(value) &&
                         infr_detail::is_f32(output);
    const bool f16_all = query->dtype == INFR_DTYPE_F16 && key->dtype == INFR_DTYPE_F16 &&
                         value->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16;
    const bool i8_all = query->dtype == INFR_DTYPE_I8 && key->dtype == INFR_DTYPE_I8 && value->dtype == INFR_DTYPE_I8 &&
                        output->dtype == INFR_DTYPE_I8;
    if (!f32_all && !f16_all && !i8_all) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (i8_all && (!infr_detail::per_tensor_i8_ok(query->quant) || !infr_detail::per_tensor_i8_ok(key->quant) ||
                   !infr_detail::per_tensor_i8_ok(value->quant) || !infr_detail::per_tensor_i8_ok(output->quant))) {
        return INFR_ERR_UNSUPPORTED;
    }
    attention_plan plan{};
    std::uint32_t queries = 0U;
    infr_status status = plan_common(query, key, value, params->heads, output, key->shape.dims[1], &plan, &queries);
    if (status != INFR_OK) {
        return status;
    }
    attention_cells cells{};
    status = find_cells(&cells);
    if (status != INFR_OK) {
        return status;
    }
    const std::size_t mark = infr_workspace_mark(workspace);
    void* scores_raw = nullptr;
    void* weighted_raw = nullptr;
    if (infr_workspace_alloc(workspace, (std::size_t)plan.keys * sizeof(float), alignof(float), &scores_raw) !=
            INFR_OK ||
        infr_workspace_alloc(workspace, (std::size_t)plan.dim * sizeof(float), alignof(float), &weighted_raw) !=
            INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    auto* scores = static_cast<float*>(scores_raw);
    auto* weighted = static_cast<float*>(weighted_raw);
    if (f16_all) {
        float* query_buf = nullptr;
        float* row_buf = nullptr;
        float* out_buf = nullptr;
        status = alloc_row_scratch(workspace, mark, plan.dim, &query_buf, &row_buf, &out_buf);
        if (status != INFR_OK) {
            return status;
        }
        const auto* q16 = static_cast<const std::uint16_t*>(query->data);
        const auto* k16 = static_cast<const std::uint16_t*>(key->data);
        const auto* v16 = static_cast<const std::uint16_t*>(value->data);
        auto* out16 = static_cast<std::uint16_t*>(output->data);
        const std::uint32_t offset = plan.keys > queries ? plan.keys - queries : 0U;
        const auto row_fn = [&](const std::uint16_t* q_row, const std::uint16_t* k_row, const std::uint16_t* v_row,
                                std::uint32_t limit) {
            return attend_row_f16(cells, q_row, k_row, v_row, limit, plan.dim, params->scale, scores, weighted,
                                  query_buf, row_buf, out_buf);
        };
        const auto store_fn = [&](std::uint16_t* dst) {
            for (std::uint32_t i = 0U; i < plan.dim; ++i) {
                dst[i] = infr_f16_from_f32(out_buf[i]);
            }
        };
        status = attend_rows(plan, q16, queries * plan.dim, k16, v16, plan.keys * plan.dim, out16, queries, plan.keys,
                             params->causal != 0U, offset, row_fn, store_fn);
        (void)infr_workspace_release(workspace, mark);
        return status;
    }
    if (i8_all) {
        float* query_buf = nullptr;
        float* row_buf = nullptr;
        float* out_buf = nullptr;
        status = alloc_row_scratch(workspace, mark, plan.dim, &query_buf, &row_buf, &out_buf);
        if (status != INFR_OK) {
            return status;
        }
        const auto* q8 = static_cast<const int8_t*>(query->data);
        const auto* k8 = static_cast<const int8_t*>(key->data);
        const auto* v8 = static_cast<const int8_t*>(value->data);
        auto* out8 = static_cast<int8_t*>(output->data);
        const std::uint32_t offset = plan.keys > queries ? plan.keys - queries : 0U;
        const auto row_fn = [&](const std::int8_t* q_row, const std::int8_t* k_row, const std::int8_t* v_row,
                                std::uint32_t limit) {
            return attend_row_i8(cells, q_row, query->quant, k_row, key->quant, v_row, value->quant, limit, plan.dim,
                                 params->scale, scores, weighted, query_buf, row_buf, out_buf);
        };
        const auto store_fn = [&](std::int8_t* dst) {
            for (std::uint32_t i = 0U; i < plan.dim; ++i) {
                dst[i] = infr_detail::quantize_i8(out_buf[i], output->quant);
            }
        };
        status = attend_rows(plan, q8, queries * plan.dim, k8, v8, plan.keys * plan.dim, out8, queries, plan.keys,
                             params->causal != 0U, offset, row_fn, store_fn);
        (void)infr_workspace_release(workspace, mark);
        return status;
    }
    const auto* q = static_cast<const float*>(query->data);
    const auto* k = static_cast<const float*>(key->data);
    const auto* v = static_cast<const float*>(value->data);
    auto* out = static_cast<float*>(output->data);
    /* `tq < tkv` means the query rows are the *last* `tq` positions of the key
   * range -- the shape a decoder has when it appends one position to a cache.
   * The offset is computed once, outside the loops, because every row shares
   * it.
   *
   * `tq < tkv` 表示查询行是键范围里**最后** `tq`
   * 个位置——解码器往缓存末尾追加一个位置时正是这个
   * 形状。偏移在循环外算一次，因为每一行都相同。 */
    const std::uint32_t offset = plan.keys > queries ? plan.keys - queries : 0U;

    for (std::uint32_t head = 0U; head < plan.heads && status == INFR_OK; ++head) {
        const std::size_t kv_base = (std::size_t)(head / plan.repeat) * plan.keys * plan.dim;
        for (std::uint32_t row = 0U; row < queries && status == INFR_OK; ++row) {
            const std::size_t q_base = (((std::size_t)head * queries) + row) * plan.dim;
            /* Only the prefix this row is allowed to see is computed. A future score
       * is not merely masked away, it is never formed -- so no masking mistake
       * can leak it back.
       *
       * 只计算这一行被允许看到的那段前缀。未来的分数不只是被掩掉，而是根本不会被算出来——于是
       * 任何掩码上的疏漏都漏不回来。 */
            const std::uint32_t limit = params->causal != 0U ? (offset + row + 1U) : plan.keys;
            status = attend_row(cells, q + q_base, k + kv_base, v + kv_base, limit, plan.dim, params->scale, scores,
                                weighted, out + q_base);
        }
    }

    /* Neither loop can leave early: both are guarded by `status == INFR_OK`, so
   * reaching this line is the only way out and the release does not need a
   * label to jump to.
   *
   * 两个循环都不会提前退出：都以 `status == INFR_OK`
   * 为条件，所以走到这一行是唯一的出口，释放不需要 一个标签来跳。 */
    (void)infr_workspace_release(workspace, mark);
    return status;
}

/**
 * @brief [en] Implements the public `infr_attention_cache_f32` API declared in
 * the header.
 * @brief [zh] 实现公共头中声明的 `infr_attention_cache_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_attention_cache_f32(const infr_tensor* query, const infr_tensor* key, const infr_tensor* value,
                                     infr_tensor* key_cache, infr_tensor* value_cache,
                                     const infr_attention_cache_params* params, infr_tensor* output,
                                     infr_workspace* workspace) {
    if (query == nullptr || key == nullptr || value == nullptr || key_cache == nullptr || value_cache == nullptr ||
        params == nullptr || output == nullptr || workspace == nullptr || query->data == nullptr ||
        key->data == nullptr || value->data == nullptr || key_cache->data == nullptr || value_cache->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const bool f32_all = infr_detail::is_f32(query) && infr_detail::is_f32(key) && infr_detail::is_f32(value) &&
                         infr_detail::is_f32(key_cache) && infr_detail::is_f32(value_cache) &&
                         infr_detail::is_f32(output);
    const bool f16_all = query->dtype == INFR_DTYPE_F16 && key->dtype == INFR_DTYPE_F16 &&
                         value->dtype == INFR_DTYPE_F16 && key_cache->dtype == INFR_DTYPE_F16 &&
                         value_cache->dtype == INFR_DTYPE_F16 && output->dtype == INFR_DTYPE_F16;
    const bool i8_all = query->dtype == INFR_DTYPE_I8 && key->dtype == INFR_DTYPE_I8 && value->dtype == INFR_DTYPE_I8 &&
                        key_cache->dtype == INFR_DTYPE_I8 && value_cache->dtype == INFR_DTYPE_I8 &&
                        output->dtype == INFR_DTYPE_I8;
    if (!f32_all && !f16_all && !i8_all) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (i8_all &&
        (!infr_detail::per_tensor_i8_ok(query->quant) || !infr_detail::per_tensor_i8_ok(key->quant) ||
         !infr_detail::per_tensor_i8_ok(value->quant) || !infr_detail::per_tensor_i8_ok(key_cache->quant) ||
         !infr_detail::per_tensor_i8_ok(value_cache->quant) || !infr_detail::per_tensor_i8_ok(output->quant) ||
         !infr_detail::same_quant_mapping(key->quant, key_cache->quant) ||
         !infr_detail::same_quant_mapping(value->quant, value_cache->quant))) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (key_cache->shape.rank != 3U || value_cache->shape.rank != 3U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const std::uint32_t capacity = key_cache->shape.dims[1];
    if (params->position >= capacity || value_cache->shape.dims[0] != key_cache->shape.dims[0] ||
        value_cache->shape.dims[1] != capacity || value_cache->shape.dims[2] != key_cache->shape.dims[2]) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    attention_plan plan{};
    std::uint32_t queries = 0U;
    infr_status status = plan_common(query, key, value, params->heads, output, 1U, &plan, &queries);
    if (status != INFR_OK) {
        return status;
    }
    /* The new key and value are `[kv_heads, 1, dim]` like a prompt's, so the same
   * plan check applies; what the caches add is the slot, and that the caches
   * hold what the new pair holds.
   *
   * 新的键与值和整段提示一样是 `[kv_heads, 1, dim]`，所以同一条 plan
   * 检查适用；缓存多出来的是槽位， 以及缓存必须装得下与新键/值同一形状的东西。
   */
    if (queries != 1U || key_cache->shape.dims[0] != key->shape.dims[0] || key_cache->shape.dims[2] != plan.dim) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    attention_cells cells{};
    status = find_cells(&cells);
    if (status != INFR_OK) {
        return status;
    }
    const std::size_t mark = infr_workspace_mark(workspace);
    void* scores_raw = nullptr;
    void* weighted_raw = nullptr;
    if (infr_workspace_alloc(workspace, (std::size_t)capacity * sizeof(float), alignof(float), &scores_raw) !=
            INFR_OK ||
        infr_workspace_alloc(workspace, (std::size_t)plan.dim * sizeof(float), alignof(float), &weighted_raw) !=
            INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    auto* scores = static_cast<float*>(scores_raw);
    auto* weighted = static_cast<float*>(weighted_raw);
    const std::uint32_t kv_heads = key->shape.dims[0];
    if (f16_all) {
        float* query_buf = nullptr;
        float* row_buf = nullptr;
        float* out_buf = nullptr;
        status = alloc_row_scratch(workspace, mark, plan.dim, &query_buf, &row_buf, &out_buf);
        if (status != INFR_OK) {
            return status;
        }
        const auto* q16 = static_cast<const std::uint16_t*>(query->data);
        const auto* k_new16 = static_cast<const std::uint16_t*>(key->data);
        const auto* v_new16 = static_cast<const std::uint16_t*>(value->data);
        auto* k_cache16 = static_cast<std::uint16_t*>(key_cache->data);
        auto* v_cache16 = static_cast<std::uint16_t*>(value_cache->data);
        auto* out16 = static_cast<std::uint16_t*>(output->data);
        for (std::uint32_t head = 0U; head < kv_heads; ++head) {
            const std::size_t slot = ((static_cast<std::size_t>(head) * capacity) + params->position) * plan.dim;
            const std::size_t fresh = static_cast<std::size_t>(head) * plan.dim;
            for (std::uint32_t i = 0U; i < plan.dim; ++i) {
                k_cache16[slot + i] = k_new16[fresh + i];
                v_cache16[slot + i] = v_new16[fresh + i];
            }
        }
        const auto row_fn = [&](const std::uint16_t* q_row, const std::uint16_t* k_row, const std::uint16_t* v_row,
                                std::uint32_t limit) {
            return attend_row_f16(cells, q_row, k_row, v_row, limit, plan.dim, params->scale, scores, weighted,
                                  query_buf, row_buf, out_buf);
        };
        const auto store_fn = [&](std::uint16_t* dst) {
            for (std::uint32_t i = 0U; i < plan.dim; ++i) {
                dst[i] = infr_f16_from_f32(out_buf[i]);
            }
        };
        status = attend_rows(plan, q16, plan.dim, k_cache16, v_cache16, capacity * plan.dim, out16, 1U,
                             params->position + 1U, false, 0U, row_fn, store_fn);
        (void)infr_workspace_release(workspace, mark);
        return status;
    }
    if (i8_all) {
        float* query_buf = nullptr;
        float* row_buf = nullptr;
        float* out_buf = nullptr;
        status = alloc_row_scratch(workspace, mark, plan.dim, &query_buf, &row_buf, &out_buf);
        if (status != INFR_OK) {
            return status;
        }
        const auto* q8 = static_cast<const int8_t*>(query->data);
        const auto* k_new8 = static_cast<const int8_t*>(key->data);
        const auto* v_new8 = static_cast<const int8_t*>(value->data);
        auto* k_cache8 = static_cast<int8_t*>(key_cache->data);
        auto* v_cache8 = static_cast<int8_t*>(value_cache->data);
        auto* out8 = static_cast<int8_t*>(output->data);
        for (std::uint32_t head = 0U; head < kv_heads; ++head) {
            const std::size_t slot = ((static_cast<std::size_t>(head) * capacity) + params->position) * plan.dim;
            const std::size_t fresh = static_cast<std::size_t>(head) * plan.dim;
            for (std::uint32_t i = 0U; i < plan.dim; ++i) {
                k_cache8[slot + i] = k_new8[fresh + i];
                v_cache8[slot + i] = v_new8[fresh + i];
            }
        }
        const auto row_fn = [&](const std::int8_t* q_row, const std::int8_t* k_row, const std::int8_t* v_row,
                                std::uint32_t limit) {
            return attend_row_i8(cells, q_row, query->quant, k_row, key_cache->quant, v_row, value_cache->quant, limit,
                                 plan.dim, params->scale, scores, weighted, query_buf, row_buf, out_buf);
        };
        const auto store_fn = [&](std::int8_t* dst) {
            for (std::uint32_t i = 0U; i < plan.dim; ++i) {
                dst[i] = infr_detail::quantize_i8(out_buf[i], output->quant);
            }
        };
        status = attend_rows(plan, q8, plan.dim, k_cache8, v_cache8, capacity * plan.dim, out8, 1U,
                             params->position + 1U, false, 0U, row_fn, store_fn);
        (void)infr_workspace_release(workspace, mark);
        return status;
    }
    const auto* q = static_cast<const float*>(query->data);
    const auto* k_new = static_cast<const float*>(key->data);
    const auto* v_new = static_cast<const float*>(value->data);
    auto* k_cache = static_cast<float*>(key_cache->data);
    auto* v_cache = static_cast<float*>(value_cache->data);
    auto* out = static_cast<float*>(output->data);

    /* The append happens first, for every key head, before any attention: a
   * half-appended cache that attention had already read would be a state nobody
   * asked for, and one `copy` per head makes the order impossible to get wrong.
   *
   * 追加先做，对所有键头都做完，再开始注意力：被注意力读到一半的缓存是一个没人要的状态，而每个键头
   * 一次 `copy` 让这个顺序不可能弄错。 */
    for (std::uint32_t head = 0U; head < kv_heads && status == INFR_OK; ++head) {
        const std::size_t slot = (((std::size_t)head * capacity) + params->position) * plan.dim;
        const std::size_t fresh = (std::size_t)head * plan.dim;
        const void* key_in[1] = {k_new + fresh};
        void* key_out[1] = {k_cache + slot};
        const void* value_in[1] = {v_new + fresh};
        void* value_out[1] = {v_cache + slot};
        status = cells.copy->fn(key_in, key_out, plan.dim, nullptr);
        if (status == INFR_OK) {
            status = cells.copy->fn(value_in, value_out, plan.dim, nullptr);
        }
    }
    /* The read range is `0..position`, so the token sees itself and nothing
   * later. It is `queries + position` rows into the cache, which for a decode
   * step is exactly `position + 1`.
   *
   * 读取范围是
   * `0..position`，于是本词看得到自己、看不到更晚的东西。它是缓存里的 `position
   * + 1` 行。
   */
    for (std::uint32_t head = 0U; head < plan.heads && status == INFR_OK; ++head) {
        const std::size_t kv_base = (std::size_t)(head / plan.repeat) * capacity * plan.dim;
        const std::size_t q_base = (std::size_t)head * plan.dim;
        status = attend_row(cells, q + q_base, k_cache + kv_base, v_cache + kv_base, params->position + 1U, plan.dim,
                            params->scale, scores, weighted, out + q_base);
    }

    (void)infr_workspace_release(workspace, mark);
    return status;
}
