// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] Scaled dot-product attention, against the definition written out in `double`.
 * @brief [zh] 缩放点积注意力，对着用 `double` 写出的定义比。
 * @note [en] Three things are pinned beyond "the numbers match a reference": the causal alignment with
 *            `tq < tkv`, that grouped-query attention equals an explicit `repeat_kv`, and that the
 *            future is never read. The first two are compared for **equality** rather than nearness,
 *            because in both cases the winning implementation performs the very same operations in the
 *            very same order -- a near-comparison would hide a change of path.
 * @note [zh] 除了"数字对得上参考"之外还钉三件事：`tq < tkv` 时的因果对齐、分组查询注意力等价于
 *            显式的 `repeat_kv`、以及未来从未被读取。前两条按**相等**而非近似比较，因为两种情形下
 *            实现执行的运算与顺序完全相同——近似比较会掩盖路径的改变。
 * @since 0.1.0
 */

namespace {

struct geometry {
    std::uint32_t heads;
    std::uint32_t kv_heads;
    std::uint32_t queries;
    std::uint32_t keys;
    std::uint32_t dim;
};

std::vector<double> attention_reference(const geometry& g, const std::vector<double>& q, const std::vector<double>& k,
                                        const std::vector<double>& v, double scale, bool causal) {
    const std::uint32_t repeat = g.heads / g.kv_heads;
    const std::uint32_t offset = g.keys > g.queries ? g.keys - g.queries : 0U;
    std::vector<double> out(static_cast<std::size_t>(g.heads) * g.queries * g.dim, 0.0);
    for (std::uint32_t h = 0; h < g.heads; ++h) {
        const std::size_t kbase = static_cast<std::size_t>(h / repeat) * g.keys * g.dim;
        for (std::uint32_t i = 0; i < g.queries; ++i) {
            const std::size_t qbase = ((static_cast<std::size_t>(h) * g.queries) + i) * g.dim;
            const std::uint32_t limit = causal ? (offset + i + 1U) : g.keys;
            std::vector<double> weight(limit, 0.0);
            double maximum = -1e300;
            for (std::uint32_t j = 0; j < limit; ++j) {
                double dot = 0.0;
                for (std::uint32_t d = 0; d < g.dim; ++d) {
                    dot += q[qbase + d] * k[kbase + (static_cast<std::size_t>(j) * g.dim) + d];
                }
                weight[j] = dot * scale;
                maximum = std::max(maximum, weight[j]);
            }
            double total = 0.0;
            for (std::uint32_t j = 0; j < limit; ++j) {
                weight[j] = std::exp(weight[j] - maximum);
                total += weight[j];
            }
            for (std::uint32_t j = 0; j < limit; ++j) {
                weight[j] /= total;
            }
            for (std::uint32_t d = 0; d < g.dim; ++d) {
                double acc = 0.0;
                for (std::uint32_t j = 0; j < limit; ++j) {
                    acc += weight[j] * v[kbase + (static_cast<std::size_t>(j) * g.dim) + d];
                }
                out[qbase + d] = acc;
            }
        }
    }
    return out;
}

struct tensors {
    infr_shape q_shape{};
    infr_shape k_shape{};
    infr_tensor q{};
    infr_tensor k{};
    infr_tensor v{};
    infr_tensor out{};
};

void make_tensors(const geometry& g, const std::vector<float>& q, const std::vector<float>& k,
                  const std::vector<float>& v, std::vector<float>& out, tensors& made) {
    const std::uint32_t q_dims[3] = {g.heads, g.queries, g.dim};
    const std::uint32_t kv_dims[3] = {g.kv_heads, g.keys, g.dim};
    EXPECT_EQ(INFR_OK, infr_shape_init(&made.q_shape, 3U, q_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&made.k_shape, 3U, kv_dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&made.q, const_cast<float*>(q.data()), INFR_DTYPE_F32, &made.q_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&made.k, const_cast<float*>(k.data()), INFR_DTYPE_F32, &made.k_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&made.v, const_cast<float*>(v.data()), INFR_DTYPE_F32, &made.k_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&made.out, out.data(), INFR_DTYPE_F32, &made.q_shape));
}

} // namespace

TEST(Attention, MatchesTheDefinitionOverAGroupedCausalCase) {
    /* Two query heads over one key head with three positions: the repeat factor, the causal prefix and
     * a group of two queries are all exercised at once, on numbers small enough that a `double`
     * reference and the fp32 path agree to well under a part per million.
     *
     * 两个查询头配一个键头、三个位置：重复因子、因果前缀、以及两个同组查询同时被覆盖到；数值小到
     * `double` 参考与 fp32 路径的差异远小于百万分之一。 */
    const geometry g{2U, 1U, 3U, 3U, 2U};
    std::vector<float> q{1.0F, 0.0F, 0.5F, -1.0F, 2.0F, 1.0F, -0.5F, 0.25F, 1.5F, -2.0F, 0.0F, 1.0F};
    std::vector<float> k{0.5F, 1.0F, -1.0F, 0.5F, 2.0F, -0.5F};
    std::vector<float> v{1.0F, -1.0F, 0.25F, 2.0F, -3.0F, 0.5F};
    ASSERT_EQ(static_cast<std::size_t>(g.heads) * g.queries * g.dim, q.size());
    ASSERT_EQ(static_cast<std::size_t>(g.kv_heads) * g.keys * g.dim, k.size());

    std::vector<float> out(static_cast<std::size_t>(g.heads) * g.queries * g.dim, 0.0F);
    tensors made{};
    make_tensors(g, q, k, v, out, made);

    infr_attention_params params{};
    params.heads = g.heads;
    params.scale = 0.5F;
    params.causal = 1U;
    alignas(8) std::uint8_t workspace_bytes[128] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_attention_f32(&made.q, &made.k, &made.v, &params, &made.out, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));

    std::vector<double> qd(q.begin(), q.end());
    std::vector<double> kd(k.begin(), k.end());
    std::vector<double> vd(v.begin(), v.end());
    const auto reference = attention_reference(g, qd, kd, vd, 0.5, true);
    for (std::size_t i = 0; i < reference.size(); ++i) {
        EXPECT_NEAR(reference[i], static_cast<double>(out[i]), 1e-6) << "element " << i;
    }

    /* The first query row of the first head sees only key 0, so its output must be exactly that value
     * row -- the cheapest proof that the prefix is a prefix and not a mask applied afterwards.
     *
     * 第一个头的第一条查询行只看得到键 0，所以它的输出必须精确等于那一行值——这是"前缀就是前缀、
     * 不是事后加掩码"最便宜的证明。 */
    const std::size_t first = 0U;
    for (std::uint32_t d = 0; d < g.dim; ++d) {
        EXPECT_NEAR(v[d], out[first + d], 1e-6) << "value element " << d;
    }

    /* Grouped-query attention is a mapping, so it must agree **exactly** with materialising the repeat:
     * both paths perform the same operations in the same order, and a near-comparison would hide a
     * change of path rather than a change of value.
     *
     * 分组查询注意力是映射，所以它必须与把重复写出来**精确**一致：两条路径执行的运算与顺序相同，
     * 近似比较会掩盖路径的改变而不是数值的改变。 */
    std::vector<float> k_repeated(static_cast<std::size_t>(g.heads) * g.keys * g.dim, 0.0F);
    std::vector<float> v_repeated(k_repeated.size(), 0.0F);
    const std::uint32_t repeat = g.heads / g.kv_heads;
    for (std::uint32_t h = 0; h < g.heads; ++h) {
        for (std::uint32_t i = 0; i < g.keys * g.dim; ++i) {
            const std::size_t from = static_cast<std::size_t>(h / repeat) * g.keys * g.dim + i;
            const std::size_t to = (static_cast<std::size_t>(h) * g.keys * g.dim) + i;
            k_repeated[to] = k[from];
            v_repeated[to] = v[from];
        }
    }
    const geometry materialised{g.heads, g.heads, g.queries, g.keys, g.dim};
    std::vector<float> out_repeated(q.size(), 0.0F);
    tensors repeated{};
    make_tensors(materialised, q, k_repeated, v_repeated, out_repeated, repeated);
    ASSERT_EQ(INFR_OK, infr_attention_f32(&repeated.q, &repeated.k, &repeated.v, &params, &repeated.out, &workspace));
    for (std::size_t i = 0; i < out.size(); ++i) {
        EXPECT_EQ(out[i], out_repeated[i]) << "element " << i;
    }
}

TEST(Attention, ADecodeRowEqualsTheLastRowOfTheFullPrefix) {
    /* One query against three keys: with `tq < tkv` the query is the *last* position, so its output must
     * be bit-identical to row 2 of the full causal run. If the offset were ignored, the decode row would
     * see only key 0 and quietly return that value row instead.
     *
     * 一个查询对三个键：`tq < tkv` 时查询是**最后**一个位置，所以它的输出必须与整段因果运行的第 2 行
     * 逐位相同。若偏移被忽略，解码行就只看得到键 0，静悄悄地返回那一行值。 */
    const geometry full{1U, 1U, 3U, 3U, 2U};
    std::vector<float> q{1.0F, -0.5F, 0.25F, 1.5F, -1.0F, 0.75F};
    std::vector<float> k{0.5F, 1.0F, -1.0F, 0.5F, 2.0F, -0.5F};
    std::vector<float> v{1.0F, -1.0F, 0.25F, 2.0F, -3.0F, 0.5F};
    std::vector<float> out_full(static_cast<std::size_t>(full.heads) * full.queries * full.dim, 0.0F);
    tensors all{};
    make_tensors(full, q, k, v, out_full, all);
    infr_attention_params params{};
    params.heads = full.heads;
    params.scale = 0.5F;
    params.causal = 1U;
    alignas(8) std::uint8_t workspace_bytes[128] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK, infr_attention_f32(&all.q, &all.k, &all.v, &params, &all.out, &workspace));

    /* The decode query is copied out of the full query rather than retyped: the first version retyped
     * the wrong row and the test failed for the test's own reason.
     *
     * 解码用的查询是从完整查询里**取**出来的，而不是重打一遍：第一版重打错了行，于是测试因为测试
     * 自己的原因失败。 */
    const std::size_t last_row = 2U * full.dim;
    const geometry decode{1U, 1U, 1U, 3U, 2U};
    std::vector<float> q_last(q.begin() + static_cast<std::ptrdiff_t>(last_row),
                              q.begin() + static_cast<std::ptrdiff_t>(last_row + full.dim));
    std::vector<float> out_last(2U, 0.0F);
    tensors one{};
    make_tensors(decode, q_last, k, v, out_last, one);
    ASSERT_EQ(INFR_OK, infr_attention_f32(&one.q, &one.k, &one.v, &params, &one.out, &workspace));
    for (std::uint32_t d = 0; d < full.dim; ++d) {
        EXPECT_EQ(out_last[d], out_full[last_row + d]) << "element " << d;
    }
    /* And the decode row is *not* key 0 alone, which is what the wrong alignment would produce. */
    /* 而且解码行**不**等于键 0 那一路，那正是对齐弄反时会得到的结果。 */
    const std::size_t first_row = 0U;
    bool differs = false;
    for (std::uint32_t d = 0; d < full.dim; ++d) {
        differs = differs || (out_last[d] != out_full[first_row + d]);
    }
    EXPECT_TRUE(differs);
}

TEST(Attention, RefusesGeometryItCannotServe) {
    const geometry g{2U, 1U, 2U, 2U, 2U};
    std::vector<float> q(static_cast<std::size_t>(g.heads) * g.queries * g.dim, 1.0F);
    std::vector<float> k(static_cast<std::size_t>(g.kv_heads) * g.keys * g.dim, 0.5F);
    std::vector<float> v(static_cast<std::size_t>(g.kv_heads) * g.keys * g.dim, 0.25F);
    std::vector<float> out(q.size(), 0.0F);
    tensors made{};
    make_tensors(g, q, k, v, out, made);
    infr_attention_params params{};
    params.heads = g.heads;
    params.scale = 0.5F;
    params.causal = 1U;
    alignas(8) std::uint8_t workspace_bytes[128] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    /* Three key heads under two query heads has no mapping; integer division would invent one. */
    /* 两个查询头配三个键头没有映射；整数除法会凭空造一个出来。 */
    const std::uint32_t three_dims[3] = {3U, g.keys, g.dim};
    infr_shape three_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&three_shape, 3U, three_dims));
    std::vector<float> k_three(static_cast<std::size_t>(3U) * g.keys * g.dim, 0.5F);
    infr_tensor k_bad{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&k_bad, k_three.data(), INFR_DTYPE_F32, &three_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_attention_f32(&made.q, &k_bad, &k_bad, &params, &made.out, &workspace));

    infr_attention_params wrong_heads = params;
    wrong_heads.heads = g.heads + 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_attention_f32(&made.q, &made.k, &made.v, &wrong_heads, &made.out, &workspace));

    /* A workspace that cannot hold the score row nor the weighted row is refused before any write. */
    /* 放不下分数行与加权行的临时区在任何写入之前被拒绝。 */
    alignas(8) std::uint8_t tiny_bytes[12] = {};
    infr_workspace tiny{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&tiny, tiny_bytes, sizeof(tiny_bytes)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_attention_f32(&made.q, &made.k, &made.v, &params, &made.out, &tiny));
    EXPECT_EQ(0U, infr_workspace_used(&tiny));

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_attention_f32(nullptr, &made.k, &made.v, &params, &made.out, &workspace));

    std::vector<std::int8_t> quantised(q.size(), 0);
    infr_tensor quantised_query{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&quantised_query, quantised.data(), INFR_DTYPE_I8, &made.q_shape));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_attention_f32(&quantised_query, &made.k, &made.v, &params, &made.out, &workspace));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}
