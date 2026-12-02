// Conan::ImportStart
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] One forward of a **real** minimind, composed out of this library's operators, against
 *            the activations the model itself produced.
 * @brief [zh] 用本库算子拼出**真实** minimind 的一次前向，对着模型自己产出的中间激活比。
 * @note [en] The reference is not a reimplementation: `emit_minimind_fixture.py` instantiates
 *            `MiniMindForCausalLM` from the upstream repository, runs it, and dumps the weights, the
 *            RoPE tables, and what every block produced. The manifest records the hash of the model
 *            file the numbers came from, so an upstream change is visible rather than silent.
 * @note [zh] 参考不是另写一遍：`emit_minimind_fixture.py` 用上游仓库的 `MiniMindForCausalLM` 实例化、
 *            跑一次、把权重、RoPE 表以及每个块产出的东西全导出来。清单里记着这些数字来自哪个版本的
 *            模型文件，于是上游改动是看得见的而不是无声的。
 * @note [en] **What this harness is.** The projections are not an operator here: a decoder's blob has
 *            an `fc` node and its executor loops rows around the `fc` cell, and this file does the
 *            same. Everything with shape decisions in it -- embedding, RMSNorm, RoPE, attention -- is
 *            a call into `src/runtime/`, and that is where the comparison would fail.
 * @note [zh] **这个台架是什么。** 投影在这里不是算子：解码器的 blob 里 `fc` 是节点、执行器围着 `fc`
 *            格逐行循环，本文件做同样的事。凡是有形状决策的东西——嵌入、RMSNorm、RoPE、注意力——都是
 *            对 `src/runtime/` 的一次调用，而比较失败会发生在那里。
 * @note [en] **What it is not.** A quantised model, a KV cache, or a speed measurement. The weights are
 *            the ones a freshly initialised model has, which is all a cross-check of arithmetic needs:
 *            they are the numbers torch turned into activations, and no amount of training would make
 *            a disagreement smaller.
 * @note [zh] **它不是什么。** 量化模型、KV cache、速度测量。权重是刚初始化模型的权重，这对算术对拍
 *            已经够了：它们就是 torch 变成激活的那些数，再怎么训练也不会让分歧变小。
 * @since 0.1.0
 */

namespace {

/* One array in the fixture: where it lives, and what shape it claims. */
struct fixture_entry {
    std::string kind;
    std::uint32_t rows = 0U;
    std::uint32_t cols = 0U;
    std::size_t offset = 0U;
    std::string dtype;
};

class fixture {
  public:
    bool load(const std::string& directory) {
        std::ifstream manifest(directory + "/manifest.tsv");
        if (!manifest) {
            return fail(directory + "/manifest.tsv");
        }
        std::ifstream config(directory + "/config.txt");
        if (!config) {
            return fail(directory + "/config.txt");
        }
        std::string line;
        while (std::getline(config, line)) {
            const std::size_t at = line.find('=');
            if (at != std::string::npos) {
                settings_[line.substr(0U, at)] = line.substr(at + 1U);
            }
        }
        while (std::getline(manifest, line)) {
            std::istringstream row(line);
            std::string name;
            fixture_entry entry;
            row >> name >> entry.kind >> entry.rows >> entry.cols >> entry.offset >> entry.dtype;
            if (!row) {
                return fail("a malformed manifest row: " + line);
            }
            arrays_[name] = entry;
        }
        std::ifstream blob(directory + "/fixture.bin", std::ios::binary);
        if (!blob) {
            return fail(directory + "/fixture.bin");
        }
        bytes_.assign(std::istreambuf_iterator<char>(blob), std::istreambuf_iterator<char>());
        return true;
    }

    [[nodiscard]] std::uint32_t integer(const std::string& key) const {
        const auto found = settings_.find(key);
        return found == settings_.end() ? 0U : static_cast<std::uint32_t>(std::stoul(found->second));
    }
    [[nodiscard]] float real(const std::string& key) const {
        const auto found = settings_.find(key);
        return found == settings_.end() ? 0.0F : std::stof(found->second);
    }
    [[nodiscard]] std::string text(const std::string& key) const {
        const auto found = settings_.find(key);
        return found == settings_.end() ? std::string() : found->second;
    }

    [[nodiscard]] const fixture_entry* find(const std::string& name) const {
        const auto found = arrays_.find(name);
        return found == arrays_.end() ? nullptr : &found->second;
    }
    [[nodiscard]] const float* floats(const std::string& name) const {
        const fixture_entry* entry = find(name);
        return entry == nullptr ? nullptr : reinterpret_cast<const float*>(bytes_.data() + entry->offset);
    }
    [[nodiscard]] const std::int32_t* integers(const std::string& name) const {
        const fixture_entry* entry = find(name);
        return entry == nullptr ? nullptr : reinterpret_cast<const std::int32_t*>(bytes_.data() + entry->offset);
    }

    static bool fail(const std::string& what) {
        ADD_FAILURE() << "the fixture is missing or malformed: " << what;
        return false;
    }

  private:
    std::map<std::string, fixture_entry> arrays_;
    std::map<std::string, std::string> settings_;
    std::vector<char> bytes_;
};

/* Shapes are built through `infr_shape_init` everywhere: a hand-filled struct leaves `elem_count` at
 * zero and makes `infr_tensor_init` refuse a shape the caller just computed. That mistake has already
 * cost this project one debugging session, and it is why this helper exists instead of a cast.
 *
 * 形状一律经 `infr_shape_init` 构造：手填的结构体把 `elem_count` 留成零，于是 `infr_tensor_init`
 * 会拒绝调用方刚算出来的形状。这个错误已经让本项目付出过一次调试时间，所以这里有这个助手而不是
 * 一次强制转换。 */
bool make_tensor(infr_tensor* tensor, void* data, std::uint32_t rank, const std::uint32_t* dims, infr_shape* shape) {
    if (infr_shape_init(shape, rank, dims) != INFR_OK) {
        return false;
    }
    return infr_tensor_init(tensor, data, INFR_DTYPE_F32, shape) == INFR_OK;
}

class decoder {
  public:
    explicit decoder(const fixture& source) : fixture_(source) {}

    bool prepare() {
        if (infr_kernel_init() != INFR_OK) {
            return false;
        }
        /* The scalar tier, as the blob readers ask for: `fc` is the one cell whose reference order is
         * part of its contract, and this harness wants the same numbers a reference run would get.
         *
         * 要 scalar 档，与 blob 读取器一致：`fc` 是唯一把累加顺序写进契约的格，而本台架要的是参考
         * 运行会得到的那些数字。 */
        product_ = infr_kernel_find("fc", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
        sigmoid_ = infr_kernel_find_best("sigmoid", INFR_DTYPE_F32, INFR_QUANT_NONE);
        multiply_ = infr_kernel_find_best("mul", INFR_DTYPE_F32, INFR_QUANT_NONE);
        plus_ = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
        scratch_.assign(1U << 20U, 0U);
        return product_ != nullptr && sigmoid_ != nullptr && multiply_ != nullptr && plus_ != nullptr &&
               infr_workspace_init(&workspace_, scratch_.data(), scratch_.size()) == INFR_OK;
    }

    /* `y = W · x` row by row, which is what a decoder's `fc` node expands to. */
    bool linear(const float* x, std::uint32_t rows, const float* w, std::uint32_t outputs, std::uint32_t inputs,
                float* y) {
        for (std::uint32_t r = 0U; r < rows; ++r) {
            for (std::uint32_t n = 0U; n < outputs; ++n) {
                const void* arguments[2] = {x + ((std::size_t)r * inputs), w + ((std::size_t)n * inputs)};
                void* destination[1] = {y + ((std::size_t)r * outputs) + n};
                if (product_->fn(arguments, destination, inputs, nullptr) != INFR_OK) {
                    return false;
                }
            }
        }
        return true;
    }

    /* `silu(gate) * up`, spelled with the two cells that own it: `sigmoid` then two multiplies. */
    bool silu_mul(const float* gate, const float* up, std::uint32_t count, float* y) {
        const void* sigmoid_in[1] = {gate};
        void* sigmoid_out[1] = {y};
        if (sigmoid_->fn(sigmoid_in, sigmoid_out, count, nullptr) != INFR_OK) {
            return false;
        }
        const void* gated_in[2] = {gate, y};
        void* gated_out[1] = {y};
        if (multiply_->fn(gated_in, gated_out, count, nullptr) != INFR_OK) {
            return false;
        }
        const void* scaled_in[2] = {y, up};
        void* scaled_out[1] = {y};
        return multiply_->fn(scaled_in, scaled_out, count, nullptr) == INFR_OK;
    }

    bool add_into(float* accumulator, const float* term, std::uint32_t count) {
        const void* arguments[2] = {accumulator, term};
        void* destination[1] = {accumulator};
        return plus_->fn(arguments, destination, count, nullptr) == INFR_OK;
    }

    bool rms_norm(const float* x, std::uint32_t rows, std::uint32_t last, const float* weight, float* y) {
        const std::uint32_t dims[2] = {rows, last};
        infr_tensor input{};
        infr_tensor gain{};
        infr_tensor output{};
        infr_shape input_shape{};
        infr_shape gain_shape{};
        const std::uint32_t gain_dims[1] = {last};
        if (!make_tensor(&input, const_cast<float*>(x), 2U, dims, &input_shape) ||
            !make_tensor(&gain, const_cast<float*>(weight), 1U, gain_dims, &gain_shape) ||
            !make_tensor(&output, y, 2U, dims, &input_shape)) {
            return false;
        }
        infr_rms_norm_params params{};
        params.epsilon = fixture_.real("rms_norm_eps");
        return infr_rms_norm_f32(&input, &gain, &params, &output, &workspace_) == INFR_OK;
    }

    bool rotate(const std::vector<float>& x, std::uint32_t heads, float* y) {
        return rotate_rows(x, heads, fixture_.integer("positions"), 0U, y);
    }

    /* `rows` positions starting at table row `start`: a prompt rotates all of them from row 0, a decode
     * step rotates one from row `position`. Sharing one helper means the two paths cannot drift apart
     * in the table convention -- which is the part of RoPE that fails quietly.
     *
     * `rows` 个位置，从表的第 `start` 行开始：整段提示从第 0 行转全部，解码一步只转一个、从第
     * `position` 行开始。共用一个助手，两条路径就不可能在表的约定上漂移——而那正是 RoPE 里出错也不
     * 声张的部分。 */
    bool rotate_rows(const std::vector<float>& x, std::uint32_t heads, std::uint32_t rows, std::uint32_t start,
                     float* y) {
        const std::uint32_t positions = fixture_.integer("positions");
        const std::uint32_t dim = fixture_.integer("head_dim");
        const std::uint32_t dims[3] = {rows, heads, dim};
        const std::uint32_t table_dims[2] = {positions, dim};
        infr_tensor input{};
        infr_tensor cosine{};
        infr_tensor sine{};
        infr_tensor output{};
        infr_shape input_shape{};
        infr_shape table_shape{};
        if (!make_tensor(&input, const_cast<float*>(x.data()), 3U, dims, &input_shape) ||
            !make_tensor(&cosine, const_cast<float*>(fixture_.floats("freqs_cos")), 2U, table_dims, &table_shape) ||
            !make_tensor(&sine, const_cast<float*>(fixture_.floats("freqs_sin")), 2U, table_dims, &table_shape) ||
            !make_tensor(&output, y, 3U, dims, &input_shape)) {
            return false;
        }
        infr_rope_params params{};
        params.positions = rows;
        params.start = start;
        return infr_rope_f32(&input, &cosine, &sine, &params, &output, &workspace_) == INFR_OK;
    }

    /* One decode step over a key/value cache: append this token, then attend the single query row. */
    /* 在键/值缓存上走一步解码：把这个词追加上去，然后对那一条查询行做注意力。 */
    bool attend_cached(const float* q, const float* k, const float* v, float* key_cache, float* value_cache,
                       std::uint32_t kv_heads, std::uint32_t capacity, std::uint32_t position, float* y) {
        const std::uint32_t heads = fixture_.integer("num_attention_heads");
        const std::uint32_t dim = fixture_.integer("head_dim");
        const std::uint32_t q_dims[3] = {heads, 1U, dim};
        const std::uint32_t kv_dims[3] = {kv_heads, 1U, dim};
        const std::uint32_t cache_dims[3] = {kv_heads, capacity, dim};
        infr_tensor query{};
        infr_tensor key{};
        infr_tensor value{};
        infr_tensor output{};
        infr_tensor cache_key{};
        infr_tensor cache_value{};
        infr_shape q_shape{};
        infr_shape kv_shape{};
        infr_shape cache_shape{};
        if (!make_tensor(&query, const_cast<float*>(q), 3U, q_dims, &q_shape) ||
            !make_tensor(&key, const_cast<float*>(k), 3U, kv_dims, &kv_shape) ||
            !make_tensor(&value, const_cast<float*>(v), 3U, kv_dims, &kv_shape) ||
            !make_tensor(&output, y, 3U, q_dims, &q_shape) ||
            !make_tensor(&cache_key, key_cache, 3U, cache_dims, &cache_shape) ||
            !make_tensor(&cache_value, value_cache, 3U, cache_dims, &cache_shape)) {
            return false;
        }
        infr_attention_cache_params params{};
        params.heads = heads;
        params.position = position;
        params.scale = 1.0F / std::sqrt(static_cast<float>(dim));
        return infr_attention_cache_f32(&query, &key, &value, &cache_key, &cache_value, &params, &output,
                                        &workspace_) == INFR_OK;
    }

    /* `[positions, heads, dim]` to `[heads, positions, dim]`, which is the orientation attention
     * reads. Done with `transpose` rather than by hand so the permutation is a parameter and not a
     * pair of nested loops a reader has to check.
     *
     * `[positions, heads, dim]` 转成 `[heads, positions, dim]`，即注意力读取的朝向。用 `transpose`
     * 而不是手写，置换就成了参数，而不是读者必须核对的一对嵌套循环。 */
    bool transpose_heads(const float* x, const std::uint32_t* from, const std::uint32_t* to, float* y) {
        infr_tensor input{};
        infr_tensor output{};
        infr_shape input_shape{};
        infr_shape output_shape{};
        if (!make_tensor(&input, const_cast<float*>(x), 3U, from, &input_shape) ||
            !make_tensor(&output, y, 3U, to, &output_shape)) {
            return false;
        }
        infr_transpose_params params{};
        params.rank = 3U;
        params.perm[0] = 1U;
        params.perm[1] = 0U;
        params.perm[2] = 2U;
        return infr_transpose_f32(&input, &params, &output, &workspace_) == INFR_OK;
    }

    bool attend(const float* q, const float* k, const float* v, std::uint32_t heads, std::uint32_t kv_heads, float* y) {
        const std::uint32_t positions = fixture_.integer("positions");
        const std::uint32_t dim = fixture_.integer("head_dim");
        const std::uint32_t q_dims[3] = {heads, positions, dim};
        const std::uint32_t kv_dims[3] = {kv_heads, positions, dim};
        infr_tensor query{};
        infr_tensor key{};
        infr_tensor value{};
        infr_tensor output{};
        infr_shape q_shape{};
        infr_shape kv_shape{};
        if (!make_tensor(&query, const_cast<float*>(q), 3U, q_dims, &q_shape) ||
            !make_tensor(&key, const_cast<float*>(k), 3U, kv_dims, &kv_shape) ||
            !make_tensor(&value, const_cast<float*>(v), 3U, kv_dims, &kv_shape) ||
            !make_tensor(&output, y, 3U, q_dims, &q_shape)) {
            return false;
        }
        infr_attention_params params{};
        params.heads = heads;
        params.scale = 1.0F / std::sqrt(static_cast<float>(dim));
        params.causal = 1U;
        return infr_attention_f32(&query, &key, &value, &params, &output, &workspace_) == INFR_OK;
    }

    bool embed(const float* table, std::uint32_t vocabulary, std::uint32_t dim, const std::int32_t* tokens,
               std::uint32_t count, float* y) {
        const std::uint32_t table_dims[2] = {vocabulary, dim};
        const std::uint32_t out_dims[2] = {count, dim};
        infr_tensor rows{};
        infr_tensor output{};
        infr_shape table_shape{};
        infr_shape out_shape{};
        if (!make_tensor(&rows, const_cast<float*>(table), 2U, table_dims, &table_shape) ||
            !make_tensor(&output, y, 2U, out_dims, &out_shape)) {
            return false;
        }
        infr_embedding_params params{};
        params.tokens = count;
        return infr_embedding_f32(&rows, tokens, &params, &output) == INFR_OK;
    }

  private:
    const fixture& fixture_;
    const infr_kernel_desc* product_ = nullptr;
    const infr_kernel_desc* sigmoid_ = nullptr;
    const infr_kernel_desc* multiply_ = nullptr;
    const infr_kernel_desc* plus_ = nullptr;
    std::vector<std::uint8_t> scratch_;
    infr_workspace workspace_{};
};

/* The tolerance is a measured number, not a wish. With this fixture the worst difference against
 * the model is 6e-8 on the logits and around 1e-9 on the intermediates -- fp32 rounding while summing
 * 32 and 64 products in a different order than torch's kernels do. 1e-6 leaves a little over ten
 * times that headroom, which is enough for a different summation order and far too little for a
 * wrong operator: every mistake this file could make moves a number by something visible.
 *
 * 容差是量出来的数，不是愿望。在这个夹具上，与模型的最坏差异是 logits 上 6e-8、中间量上约 1e-9
 * ——都是把 32 与 64 个乘积累加进不同顺序时的 fp32 舍入。1e-6 留下十倍出头的余量，足够容纳另一种
 * 累加顺序，又远小于任何真错误会造成的偏移。
 */
constexpr double kTolerance = 1e-6;

namespace helper {

/* Six decimals is not enough to say how close the fp32 paths actually are: `std::to_string` prints
 * 0.000000 for anything under half a micro-unit, which reads like "exact" and hides whether the
 * margin is two times or forty.
 *
 * 六位小数不足以说明两条 fp32 路径到底有多接近：`std::to_string` 会把半个微单位以下的量打印成
 * 0.000000，读起来像"精确相等"，而看不出余量是两倍还是四十倍。 */
std::string brief(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.3g", value);
    return std::string(buffer);
}

/* One number per tensor: the worst absolute difference, named. A per-element expectation would report
 * hundreds of lines and hide the one that matters, which is "this tensor is where the disagreement
 * starts".
 *
 * 每个张量只报一个数：最坏绝对差，并带上名字。逐元素断言会刷出几百行，把真正要紧的那条——
 * "分歧从这个张量开始"——埋掉。 */
void compare_against(const fixture& source, const std::string& name, const std::vector<float>& produced,
                     double tolerance) {
    const fixture_entry* entry = source.find(name);
    ASSERT_NE(nullptr, entry) << "the fixture has no array named " << name;
    const float* expected = source.floats(name);
    ASSERT_NE(nullptr, expected) << name;
    const std::size_t count = static_cast<std::size_t>(entry->rows) * entry->cols;
    ASSERT_EQ(count, produced.size()) << name << ": fixture and buffer disagree on size";
    double worst = 0.0;
    for (std::size_t i = 0U; i < count; ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(expected[i]) - produced[i]));
    }
    EXPECT_LE(worst, tolerance) << name << ": worst absolute difference " << worst;
}

} // namespace helper

std::string fixture_directory() { return std::string(RESOURCES_PATH) + "/kat/minimind_tiny"; }

} // namespace

TEST(Minimind, OneForwardMatchesTheModelThatProducedIt) {
    fixture source;
    ASSERT_TRUE(source.load(fixture_directory()));
    /* The fixture records which upstream model file produced its numbers; a mismatch here means the
     * test and the reference were built from different code, which is worth more than a tolerance.
     *
     * 夹具记录了它的数字由哪一版上游模型文件产生；这里不一致，说明测试与参考来自不同的代码，这比
     * 一条容差更值得报出来。 */
    EXPECT_FALSE(source.text("model_minimind_sha256_16").empty());

    const std::uint32_t positions = source.integer("positions");
    const std::uint32_t hidden = source.integer("hidden_size");
    const std::uint32_t layers = source.integer("num_hidden_layers");
    const std::uint32_t heads = source.integer("num_attention_heads");
    const std::uint32_t kv_heads = source.integer("num_key_value_heads");
    const std::uint32_t head_dim = source.integer("head_dim");
    const std::uint32_t intermediate = source.integer("intermediate_size");
    const std::uint32_t vocabulary = source.integer("vocab_size");
    const fixture_entry* q_weight = source.find("model.layers.0.self_attn.q_proj.weight");
    const fixture_entry* k_weight = source.find("model.layers.0.self_attn.k_proj.weight");
    ASSERT_NE(nullptr, q_weight);
    ASSERT_NE(nullptr, k_weight);
    ASSERT_EQ(heads * head_dim, q_weight->rows);
    ASSERT_EQ(kv_heads * head_dim, k_weight->rows);

    /* Tied embeddings: the two names must point at the same numbers, and the fixture carries both so
     * that this is checkable rather than assumed.
     *
     * 绑定嵌入：两个名字必须指向同一批数字，而夹具把两份都带上，于是这件事是可检的而不是假设的。 */
    const float* embedding = source.floats("model.embed_tokens.weight");
    const float* head = source.floats("lm_head.weight");
    ASSERT_NE(nullptr, embedding);
    ASSERT_NE(nullptr, head);
    EXPECT_EQ(0, std::memcmp(embedding, head, (std::size_t)vocabulary * hidden * sizeof(float)));

    decoder runner(source);
    ASSERT_TRUE(runner.prepare());

    std::vector<float> hidden_state((std::size_t)positions * hidden, 0.0F);
    std::vector<float> normed((std::size_t)positions * hidden, 0.0F);
    std::vector<float> q((std::size_t)positions * heads * head_dim, 0.0F);
    std::vector<float> k((std::size_t)positions * kv_heads * head_dim, 0.0F);
    std::vector<float> v((std::size_t)positions * kv_heads * head_dim, 0.0F);
    std::vector<float> q_rotated(q.size(), 0.0F);
    std::vector<float> k_rotated(k.size(), 0.0F);
    std::vector<float> q_heads(q.size(), 0.0F);
    std::vector<float> k_heads(k.size(), 0.0F);
    std::vector<float> v_heads(v.size(), 0.0F);
    std::vector<float> attended(q.size(), 0.0F);
    std::vector<float> context(q.size(), 0.0F);
    std::vector<float> projected((std::size_t)positions * hidden, 0.0F);
    std::vector<float> gate((std::size_t)positions * intermediate, 0.0F);
    std::vector<float> up((std::size_t)positions * intermediate, 0.0F);
    std::vector<float> activated((std::size_t)positions * intermediate, 0.0F);
    std::vector<float> logits((std::size_t)positions * vocabulary, 0.0F);

    ASSERT_TRUE(runner.embed(embedding, vocabulary, hidden, source.integers("tokens"), positions, hidden_state.data()));
    helper::compare_against(source, "embedded", hidden_state, 0.0);

    for (std::uint32_t layer = 0U; layer < layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer) + ".";
        /* RMSNorm, then the three projections -- exactly the order the block runs them in. The
         * order is the whole reason a wrong-but-plausible model is possible, so it is written out
         * here rather than folded into a helper.
         *
         * RMSNorm，然后三个投影——正是块内的执行顺序。这个顺序正是"错了也显得合理"的来源，所以它
         * 写在这里，而不是折进一个助手。 */
        ASSERT_TRUE(runner.rms_norm(hidden_state.data(), positions, hidden,
                                    source.floats(prefix + "input_layernorm.weight"), normed.data()));
        helper::compare_against(source, "layer" + std::to_string(layer) + "_normed", normed, kTolerance);
        ASSERT_TRUE(runner.linear(normed.data(), positions, source.floats(prefix + "self_attn.q_proj.weight"),
                                  heads * head_dim, hidden, q.data()));
        ASSERT_TRUE(runner.linear(normed.data(), positions, source.floats(prefix + "self_attn.k_proj.weight"),
                                  kv_heads * head_dim, hidden, k.data()));
        ASSERT_TRUE(runner.linear(normed.data(), positions, source.floats(prefix + "self_attn.v_proj.weight"),
                                  kv_heads * head_dim, hidden, v.data()));
        /* The head-dimension RMSNorm sits **before** RoPE in this model, and its weight is per
         * head-dimension element: applying it after the rotation, or with the whole hidden vector as
         * one row, both produce finite and wrong numbers.
         *
         * 本模型的头维 RMSNorm 在 RoPE **之前**，其权重按头维元素给：放到旋转之后，或把整个隐藏
         * 向量当成一行，都会给出有限而错误的数字。 */
        /* The raw projections are compared **before** the head norms, because the head norms are
         * applied in place: the first version of this file compared `_q_raw` after `q` had already
         * been overwritten, and the failure looked like a per-head scaling bug in the library.
         *
         * 原始投影在头维归一化**之前**比较，因为头维归一化是原地做的：本文件的第一版在 `q` 已被覆盖
         * 之后才比较 `_q_raw`，于是失败看起来像库里按头缩放错了。 */
        helper::compare_against(source, "layer" + std::to_string(layer) + "_q_raw", q, kTolerance);
        helper::compare_against(source, "layer" + std::to_string(layer) + "_k_raw", k, kTolerance);
        helper::compare_against(source, "layer" + std::to_string(layer) + "_v_raw", v, kTolerance);
        ASSERT_TRUE(runner.rms_norm(q.data(), positions * heads, head_dim,
                                    source.floats(prefix + "self_attn.q_norm.weight"), q.data()));
        ASSERT_TRUE(runner.rms_norm(k.data(), positions * kv_heads, head_dim,
                                    source.floats(prefix + "self_attn.k_norm.weight"), k.data()));
        helper::compare_against(source, "layer" + std::to_string(layer) + "_q_normed", q, kTolerance);
        helper::compare_against(source, "layer" + std::to_string(layer) + "_k_normed", k, kTolerance);
        /* Every intermediate on the way in is compared against what the model itself produced, so a
         * disagreement names the tensor it started at instead of only showing up as a wrong answer at
         * the end.
         *
         * 入口路径上的每个中间量都对着模型自己产出的东西比，于是分歧会指出它从哪个张量开始，而不是
         * 只在最后表现为一个错答案。 */
        ASSERT_TRUE(runner.rotate(q, heads, q_rotated.data()));
        ASSERT_TRUE(runner.rotate(k, kv_heads, k_rotated.data()));
        const std::uint32_t position_major_q[3] = {positions, heads, head_dim};
        const std::uint32_t position_major_kv[3] = {positions, kv_heads, head_dim};
        const std::uint32_t head_major_q[3] = {heads, positions, head_dim};
        const std::uint32_t head_major_kv[3] = {kv_heads, positions, head_dim};
        ASSERT_TRUE(runner.transpose_heads(q_rotated.data(), position_major_q, head_major_q, q_heads.data()));
        ASSERT_TRUE(runner.transpose_heads(k_rotated.data(), position_major_kv, head_major_kv, k_heads.data()));
        ASSERT_TRUE(runner.transpose_heads(v.data(), position_major_kv, head_major_kv, v_heads.data()));
        helper::compare_against(source, "layer" + std::to_string(layer) + "_sdpa_q", q_heads, kTolerance);
        ASSERT_TRUE(runner.attend(q_heads.data(), k_heads.data(), v_heads.data(), heads, kv_heads, attended.data()));
        helper::compare_against(source, "layer" + std::to_string(layer) + "_sdpa_out", attended, kTolerance);
        ASSERT_TRUE(runner.transpose_heads(attended.data(), head_major_q, position_major_q, context.data()));
        helper::compare_against(source, "layer" + std::to_string(layer) + "_o_in", context, kTolerance);
        ASSERT_TRUE(runner.linear(context.data(), positions, source.floats(prefix + "self_attn.o_proj.weight"), hidden,
                                  heads * head_dim, projected.data()));

        const fixture_entry* expected_attention = source.find("layer" + std::to_string(layer) + "_attn");
        ASSERT_NE(nullptr, expected_attention);
        double worst = 0.0;
        for (std::size_t i = 0U; i < projected.size(); ++i) {
            const double want = source.floats("layer" + std::to_string(layer) + "_attn")[i];
            worst = std::max(worst, std::fabs(want - projected[i]));
            ASSERT_NEAR(want, projected[i], kTolerance) << "attention output, layer " << layer << ", element " << i;
        }
        RecordProperty("layer" + std::to_string(layer) + "_attn_max_abs_diff", helper::brief(worst));

        ASSERT_TRUE(runner.add_into(hidden_state.data(), projected.data(), positions * hidden));
        ASSERT_TRUE(runner.rms_norm(hidden_state.data(), positions, hidden,
                                    source.floats(prefix + "post_attention_layernorm.weight"), normed.data()));
        ASSERT_TRUE(runner.linear(normed.data(), positions, source.floats(prefix + "mlp.gate_proj.weight"),
                                  intermediate, hidden, gate.data()));
        ASSERT_TRUE(runner.linear(normed.data(), positions, source.floats(prefix + "mlp.up_proj.weight"), intermediate,
                                  hidden, up.data()));
        ASSERT_TRUE(runner.silu_mul(gate.data(), up.data(), positions * intermediate, activated.data()));
        ASSERT_TRUE(runner.linear(activated.data(), positions, source.floats(prefix + "mlp.down_proj.weight"), hidden,
                                  intermediate, projected.data()));
        double worst_mlp = 0.0;
        for (std::size_t i = 0U; i < projected.size(); ++i) {
            const double want = source.floats("layer" + std::to_string(layer) + "_mlp")[i];
            worst_mlp = std::max(worst_mlp, std::fabs(want - projected[i]));
            ASSERT_NEAR(want, projected[i], kTolerance) << "mlp output, layer " << layer << ", element " << i;
        }
        RecordProperty("layer" + std::to_string(layer) + "_mlp_max_abs_diff", helper::brief(worst_mlp));
        ASSERT_TRUE(runner.add_into(hidden_state.data(), projected.data(), positions * hidden));

        double worst_block = 0.0;
        for (std::size_t i = 0U; i < hidden_state.size(); ++i) {
            const double want = source.floats("layer" + std::to_string(layer) + "_out")[i];
            worst_block = std::max(worst_block, std::fabs(want - hidden_state[i]));
            ASSERT_NEAR(want, hidden_state[i], kTolerance) << "block output, layer " << layer << ", element " << i;
        }
        RecordProperty("layer" + std::to_string(layer) + "_out_max_abs_diff", helper::brief(worst_block));
    }

    ASSERT_TRUE(
        runner.rms_norm(hidden_state.data(), positions, hidden, source.floats("model.norm.weight"), normed.data()));
    for (std::size_t i = 0U; i < normed.size(); ++i) {
        const double want = source.floats("final_norm")[i];
        ASSERT_NEAR(want, normed[i], kTolerance) << "final norm, element " << i;
    }

    ASSERT_TRUE(runner.linear(normed.data(), positions, head, vocabulary, hidden, logits.data()));
    double worst_logits = 0.0;
    for (std::size_t i = 0U; i < logits.size(); ++i) {
        const double want = source.floats("logits")[i];
        worst_logits = std::max(worst_logits, std::fabs(want - logits[i]));
        ASSERT_NEAR(want, logits[i], kTolerance) << "logits, element " << i;
    }
    RecordProperty("logits_max_abs_diff", helper::brief(worst_logits));
}

TEST(Minimind, DecodingTokenByTokenReproducesTheFullPass) {
    /* The same model, the same weights, but the forward is done as **one decode step per token**: each
     * layer keeps a key/value cache, every step appends the new pair and attends over the prefix, and
     * the RoPE tables are entered at that token's row. Every step's logits must equal the full pass's
     * logits for the same position.
     *
     * 同一个模型、同一份权重，但前向被拆成**每个词一步解码**：每层保留一份键/值缓存，每步追加新的
     * 一对、在前缀上做注意力，RoPE 表从那个词所在的行进入。每一步的 logits 必须等于整段前向在同一
     * 位置上的 logits。
     *
     * This is the shape a decoder actually runs in, and it is where four things can go wrong at once:
     * the cache slot, the RoPE row, the causal range (a step must see itself), and the per-layer state
     * ordering. Comparing against the full pass pins all four without a second reference: the full pass
     * is already checked against torch.
     *
     * 这正是解码器实际的运行形状，也是四件事可以同时出错的地方：缓存槽位、RoPE 行号、因果范围（一步
     * 必须看得到自己）、以及逐层状态的顺序。对着整段前向比较就把四件都钉住了，而且不需要第二份参考：
     * 整段前向已经对着 torch 验过了。 */
    fixture source;
    ASSERT_TRUE(source.load(fixture_directory()));
    const std::uint32_t positions = source.integer("positions");
    const std::uint32_t hidden = source.integer("hidden_size");
    const std::uint32_t layers = source.integer("num_hidden_layers");
    const std::uint32_t heads = source.integer("num_attention_heads");
    const std::uint32_t kv_heads = source.integer("num_key_value_heads");
    const std::uint32_t head_dim = source.integer("head_dim");
    const std::uint32_t intermediate = source.integer("intermediate_size");
    const std::uint32_t vocabulary = source.integer("vocab_size");
    const float* embedding = source.floats("model.embed_tokens.weight");
    const float* head = source.floats("lm_head.weight");
    const std::int32_t* tokens = source.integers("tokens");
    ASSERT_NE(nullptr, embedding);
    ASSERT_NE(nullptr, head);
    ASSERT_NE(nullptr, tokens);

    decoder runner(source);
    ASSERT_TRUE(runner.prepare());

    /* One cache per layer, sized to the whole prompt: the decode path does not know how many tokens it
     * will see, and a cache that is too large is a bound rather than a cost.
     *
     * 每层一份缓存，按整段提示的大小分配：解码路径不知道会见到多少词，而缓存大一点是一个上界，不是
     * 一份开销。 */
    std::vector<std::vector<float>> key_caches(layers);
    std::vector<std::vector<float>> value_caches(layers);
    for (std::uint32_t layer = 0U; layer < layers; ++layer) {
        key_caches[layer].assign(static_cast<std::size_t>(kv_heads) * positions * head_dim, 0.0F);
        value_caches[layer].assign(key_caches[layer].size(), 0.0F);
    }

    std::vector<float> hidden_state(hidden, 0.0F);
    std::vector<float> normed(hidden, 0.0F);
    std::vector<float> q(static_cast<std::size_t>(heads) * head_dim, 0.0F);
    std::vector<float> k(static_cast<std::size_t>(kv_heads) * head_dim, 0.0F);
    std::vector<float> v(static_cast<std::size_t>(kv_heads) * head_dim, 0.0F);
    std::vector<float> q_rotated(q.size(), 0.0F);
    std::vector<float> k_rotated(k.size(), 0.0F);
    std::vector<float> q_heads(q.size(), 0.0F);
    std::vector<float> k_heads(k.size(), 0.0F);
    std::vector<float> v_heads(k.size(), 0.0F);
    std::vector<float> attended(q.size(), 0.0F);
    std::vector<float> context(q.size(), 0.0F);
    std::vector<float> projected(hidden, 0.0F);
    std::vector<float> gate(intermediate, 0.0F);
    std::vector<float> up(intermediate, 0.0F);
    std::vector<float> activated(intermediate, 0.0F);
    std::vector<float> logits(vocabulary, 0.0F);

    const std::uint32_t one_row_q[3] = {1U, heads, head_dim};
    const std::uint32_t one_row_kv[3] = {1U, kv_heads, head_dim};
    const std::uint32_t head_major_q[3] = {heads, 1U, head_dim};
    const std::uint32_t head_major_kv[3] = {kv_heads, 1U, head_dim};
    double worst = 0.0;
    for (std::uint32_t position = 0U; position < positions; ++position) {
        ASSERT_TRUE(runner.embed(embedding, vocabulary, hidden, tokens + position, 1U, hidden_state.data()));
        for (std::uint32_t layer = 0U; layer < layers; ++layer) {
            const std::string prefix = "model.layers." + std::to_string(layer) + ".";
            ASSERT_TRUE(runner.rms_norm(hidden_state.data(), 1U, hidden,
                                        source.floats(prefix + "input_layernorm.weight"), normed.data()));
            ASSERT_TRUE(runner.linear(normed.data(), 1U, source.floats(prefix + "self_attn.q_proj.weight"),
                                      heads * head_dim, hidden, q.data()));
            ASSERT_TRUE(runner.linear(normed.data(), 1U, source.floats(prefix + "self_attn.k_proj.weight"),
                                      kv_heads * head_dim, hidden, k.data()));
            ASSERT_TRUE(runner.linear(normed.data(), 1U, source.floats(prefix + "self_attn.v_proj.weight"),
                                      kv_heads * head_dim, hidden, v.data()));
            ASSERT_TRUE(runner.rms_norm(q.data(), heads, head_dim, source.floats(prefix + "self_attn.q_norm.weight"),
                                        q.data()));
            ASSERT_TRUE(runner.rms_norm(k.data(), kv_heads, head_dim, source.floats(prefix + "self_attn.k_norm.weight"),
                                        k.data()));
            ASSERT_TRUE(runner.rotate_rows(q, heads, 1U, position, q_rotated.data()));
            ASSERT_TRUE(runner.rotate_rows(k, kv_heads, 1U, position, k_rotated.data()));
            ASSERT_TRUE(runner.transpose_heads(q_rotated.data(), one_row_q, head_major_q, q_heads.data()));
            ASSERT_TRUE(runner.transpose_heads(k_rotated.data(), one_row_kv, head_major_kv, k_heads.data()));
            ASSERT_TRUE(runner.transpose_heads(v.data(), one_row_kv, head_major_kv, v_heads.data()));
            ASSERT_TRUE(runner.attend_cached(q_heads.data(), k_heads.data(), v_heads.data(), key_caches[layer].data(),
                                             value_caches[layer].data(), kv_heads, positions, position,
                                             attended.data()));
            ASSERT_TRUE(runner.transpose_heads(attended.data(), head_major_q, one_row_q, context.data()));
            ASSERT_TRUE(runner.linear(context.data(), 1U, source.floats(prefix + "self_attn.o_proj.weight"), hidden,
                                      heads * head_dim, projected.data()));
            ASSERT_TRUE(runner.add_into(hidden_state.data(), projected.data(), hidden));
            ASSERT_TRUE(runner.rms_norm(hidden_state.data(), 1U, hidden,
                                        source.floats(prefix + "post_attention_layernorm.weight"), normed.data()));
            ASSERT_TRUE(runner.linear(normed.data(), 1U, source.floats(prefix + "mlp.gate_proj.weight"), intermediate,
                                      hidden, gate.data()));
            ASSERT_TRUE(runner.linear(normed.data(), 1U, source.floats(prefix + "mlp.up_proj.weight"), intermediate,
                                      hidden, up.data()));
            ASSERT_TRUE(runner.silu_mul(gate.data(), up.data(), intermediate, activated.data()));
            ASSERT_TRUE(runner.linear(activated.data(), 1U, source.floats(prefix + "mlp.down_proj.weight"), hidden,
                                      intermediate, projected.data()));
            ASSERT_TRUE(runner.add_into(hidden_state.data(), projected.data(), hidden));
        }
        ASSERT_TRUE(
            runner.rms_norm(hidden_state.data(), 1U, hidden, source.floats("model.norm.weight"), normed.data()));
        ASSERT_TRUE(runner.linear(normed.data(), 1U, head, vocabulary, hidden, logits.data()));
        const float* expected = source.floats("logits");
        double step_worst = 0.0;
        for (std::uint32_t entry = 0U; entry < vocabulary; ++entry) {
            const double want = expected[(static_cast<std::size_t>(position) * vocabulary) + entry];
            step_worst = std::max(step_worst, std::fabs(want - logits[entry]));
            ASSERT_NEAR(want, logits[entry], kTolerance)
                << "decoded logits at position " << position << ", entry " << entry;
        }
        worst = std::max(worst, step_worst);
    }
    RecordProperty("decode_max_abs_diff", helper::brief(worst));
}
