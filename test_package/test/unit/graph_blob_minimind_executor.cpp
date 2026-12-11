// Conan::ImportStart
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "blob_graph.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_blob_minimind_executor.cpp
 *
 * @brief [en] Whole decoder blobs run twice -- once through the test-side interpreter (`infrb`),
 *            once through the **library** decoder plus the graph executor -- and the two answers
 *            must be bit-identical.
 * @brief [zh] 整张解码器 blob 跑两遍——一遍过测试侧解释器（`infrb`），一遍过**库**解码器加图执行器
 *            ——两份答案必须逐位相同。
 * @note [en] This is P1-7's acceptance. §3.5 of `PLAN-IE-ABSORB-2026-12-11` found that
 *            `attention`, `attention_cache` and `rms_norm` were C APIs with matrix rows and no
 *            node, so a decoder could only run through the interpreter the customer does not
 *            have. The interpreter stays one of the two referees on purpose: if both paths went
 *            through the library there would be one implementation and nothing to compare.
 * @note [zh] 这是 P1-7 的验收。`PLAN-IE-ABSORB-2026-12-11` §3.5 发现 `attention`、
 *            `attention_cache`、`rms_norm` 一直是带矩阵行的 C API、却没有节点，于是解码器只能靠
 *            客户手里没有的解释器跑。解释器刻意留作两个裁判之一：两条路若都走库，就只剩一份实现、
 *            没有东西可比。
 * @note [en] Three lowerings are performed here because they are **format-level**, not
 *            library-level: node `act` attributes become explicit `sigmoid` + `mul` nodes (the
 *            activation body is the same arithmetic written out, which is what makes the bitwise
 *            comparison possible), the four `u32` parameters become the typed structs
 *            `infr_graph_node.params` expects, and `fc` slots gain the `(rows, cols)` matrix view
 *            the runtime asks for (the record stores trailing-axis shapes like `[6, 4, 8]`). All
 *            three are the reader's job in the product.
 * @note [zh] 三处降级由本用例完成，因为它们是**格式级**而不是库级的事：节点的 `act` 属性变成显式
 *            的 `sigmoid` + `mul` 节点（激活体就是同一段算术的展开，这才让逐位比较成立）、四个
 *            `u32` 参数变成 `infr_graph_node.params` 期望的定型结构体、`fc` 的槽获得运行期要的
 *            `(rows, cols)` 矩阵视图（记录存的是 `[6, 4, 8]` 这样的尾轴形状）。三者在产品里都是
 *            读取器的活。
 * @note [en] Both paths are pinned to the scalar tier **before either runs**: `infrb` looks its own
 *            elementwise rows up at the scalar tier explicitly, but the composed routines it calls
 *            (`infr_attention_f32`, `infr_rms_norm_f32`) dispatch through the tier policy -- a
 *            policy left at the platform default made the interpreter use the x86 rows, and the
 *            first run of this test differed by at most 1.19e-07 on 309 of 384 logits.
 * @note [zh] 两条路在**任何一方运行之前**都钉到 scalar 档：`infrb` 自己的逐元素行本来就显式按
 *            scalar 查，但它调用的组合例程（`infr_attention_f32`、`infr_rms_norm_f32`）按档位策略
 *            分派——策略留在平台默认会让解释器走 x86 行，而本用例第一次运行就有 384 个 logit 里的
 *            309 个相差至多 1.19e-07。
 * @since 0.1.0
 */

namespace {

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

float bits_to_float(std::uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

/* Typed parameter storage, indexed rather than pushed: `infr_graph_node.params` holds a pointer, so
 * a reallocating container would dangle every pointer already handed out.
 *
 * 定型参数存储，按数组下标而不是 push：`infr_graph_node.params` 持有指针，会重新分配的容器会让
 * 已经交出去的每个指针悬空。 */
struct ParamStore {
    std::array<infr_rms_norm_params, 16> rms{};
    std::array<infr_embedding_params, 8> embed{};
    std::array<infr_rope_params, 16> rope{};
    std::array<infr_transpose_params, 16> transpose{};
    std::array<infr_attention_params, 8> attention{};
    std::array<infr_attention_cache_params, 8> attention_cache{};
    std::array<infr_concat_params, 8> concat{};
    std::uint32_t rms_n = 0U;
    std::uint32_t embed_n = 0U;
    std::uint32_t rope_n = 0U;
    std::uint32_t transpose_n = 0U;
    std::uint32_t attention_n = 0U;
    std::uint32_t attention_cache_n = 0U;
    std::uint32_t concat_n = 0U;

    const void* attach(const infr_blob_node& record) {
        const std::uint32_t* p = record.params;
        if (std::strcmp(record.op, "rms_norm") == 0) {
            infr_rms_norm_params value{};
            value.epsilon = bits_to_float(p[0]);
            rms[rms_n] = value;
            return &rms[rms_n++];
        }
        if (std::strcmp(record.op, "embedding") == 0) {
            infr_embedding_params value{};
            value.tokens = p[0];
            embed[embed_n] = value;
            return &embed[embed_n++];
        }
        if (std::strcmp(record.op, "rope") == 0) {
            infr_rope_params value{};
            value.positions = p[0];
            value.start = p[1];
            rope[rope_n] = value;
            return &rope[rope_n++];
        }
        if (std::strcmp(record.op, "transpose") == 0) {
            infr_transpose_params value{};
            value.rank = p[0];
            for (std::uint32_t axis = 0U; axis < INFR_TENSOR_MAX_RANK; ++axis) {
                value.perm[axis] = (p[1] >> (3U * axis)) & 0x7U;
            }
            transpose[transpose_n] = value;
            return &transpose[transpose_n++];
        }
        if (std::strcmp(record.op, "attention") == 0) {
            infr_attention_params value{};
            value.heads = p[0];
            value.scale = bits_to_float(p[1]);
            value.causal = static_cast<std::uint8_t>(p[2]);
            attention[attention_n] = value;
            return &attention[attention_n++];
        }
        if (std::strcmp(record.op, "attention_cache") == 0) {
            infr_attention_cache_params value{};
            value.heads = p[0];
            value.position = p[1];
            value.scale = bits_to_float(p[2]);
            attention_cache[attention_cache_n] = value;
            return &attention_cache[attention_cache_n++];
        }
        if (std::strcmp(record.op, "concat") == 0) {
            infr_concat_params value{};
            value.axis = p[0];
            value.input_count = record.input_count;
            concat[concat_n] = value;
            return &concat[concat_n++];
        }
        return nullptr;
    }
};

/* The interpreter path: parse, plan, run, and read the declared leaf out of the arena. */
bool run_interpreter(const std::vector<std::uint8_t>& bytes, std::vector<float>* leaf_values, std::string* why) {
    infrb::Blob interpreted;
    if (!infrb::parse(bytes, &interpreted, why)) {
        return false;
    }
    std::vector<float> arena(interpreted.arena_floats, 0.0F);
    std::vector<std::uint8_t> scratch(1U << 20U, 0U);
    infr_workspace workspace{};
    if (infr_workspace_init(&workspace, scratch.data(), scratch.size()) != INFR_OK) {
        *why = "interpreter workspace init failed";
        return false;
    }
    if (!infrb::run(interpreted, arena.data(), arena.size(), &workspace, why)) {
        return false;
    }
    const std::vector<std::uint32_t> leaves = infrb::output_slots(interpreted);
    if (leaves.size() != 1U) {
        *why = "the fixture must declare exactly one leaf";
        return false;
    }
    const infrb::Slot& slot = interpreted.slots[leaves.front()];
    const std::uint32_t count = static_cast<std::uint32_t>(infrb::detail::slot_floats(slot));
    leaf_values->assign(arena.begin() + static_cast<std::ptrdiff_t>(slot.arena),
                        arena.begin() + static_cast<std::ptrdiff_t>(slot.arena + count));
    return true;
}

/* The library path: decode, translate the format-level parts, fill the constants, run. */
bool run_executor(const std::vector<std::uint8_t>& bytes, std::vector<float>* leaf_values, std::string* why) {
    infr_blob_graph blob{};
    if (infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob) != INFR_OK) {
        *why = "infr_blob_graph_open refused the fixture";
        return false;
    }
    const std::uint32_t refs_needed = infr_blob_graph_ref_capacity(&blob);
    if (refs_needed == 0U) {
        *why = "the fixture declares no references";
        return false;
    }
    std::vector<std::uint32_t> refs(refs_needed + 32U);
    std::vector<infr_graph_slot> slots(blob.slot_count + 8U);
    std::vector<infr_graph_node> raw(blob.node_count);
    if (infr_blob_graph_to_runtime(&blob, slots.data(), raw.data(), refs.data(),
                                   static_cast<std::uint32_t>(refs.size())) != INFR_OK) {
        *why = "infr_blob_graph_to_runtime refused the fixture";
        return false;
    }

    ParamStore params;
    /* Identity to start with; an activation lowering replaces its slot with the product's slot.
     * 开始时是恒等映射；激活降级把它的槽替换成乘积的槽。 */
    std::vector<std::uint32_t> alias(slots.size());
    for (std::uint32_t slot = 0U; slot < alias.size(); ++slot) {
        alias[slot] = slot;
    }
    std::vector<infr_graph_node> nodes;
    nodes.reserve(blob.node_count + 8U);
    std::uint32_t extra_slot = blob.slot_count;
    std::uint32_t* extra_ref = refs.data() + refs_needed;
    for (std::uint32_t i = 0U; i < blob.node_count; ++i) {
        infr_blob_node record{};
        if (infr_blob_graph_node(&blob, i, &record) != INFR_OK) {
            *why = "a node record did not decode";
            return false;
        }
        infr_graph_node node = raw[i];
        /* Rewrite the operands through any activation lowering already done: a slot whose value
         * was replaced by a `sigmoid`+`mul` chain is read at its final slot from now on.
         *
         * 把操作数穿过此前做过的激活降级改写：值被 `sigmoid`+`mul` 链替换掉的槽，从此刻起读它
         * 的最终槽。 */
        auto* mutable_inputs = const_cast<std::uint32_t*>(node.inputs);
        for (std::uint32_t k = 0U; k < node.input_count; ++k) {
            mutable_inputs[k] = alias[mutable_inputs[k]];
        }
        node.params = params.attach(record);
        /* `fc` is the one row whose operands must carry an explicit (rows, cols) view: the slot
         * record stores trailing-axis shapes like `[6, 4, 8]`, and the runtime spells the same
         * tensor as `(6, 32)` for the product. The output is `(x.rows, w.rows)`.
         *
         * `fc` 是唯一要求操作数带显式 (rows, cols) 视图的行：槽记录存的是 `[6, 4, 8]` 这样的尾轴
         * 形状，而运行期把同一个张量写成乘积需要的 `(6, 32)`。输出是 `(x.rows, w.rows)`。 */
        if (std::strcmp(record.op, "fc") == 0) {
            infr_graph_slot& xs = slots[record.inputs[0]];
            infr_graph_slot& ws = slots[record.inputs[1]];
            infr_graph_slot& ys = slots[record.outputs[0]];
            if (xs.shape.rank >= 1U && xs.shape.dims[0] != 0U) {
                xs.rows = xs.shape.dims[0];
                xs.cols = xs.elem_count / xs.rows;
            }
            if (ws.shape.rank >= 1U && ws.shape.dims[0] != 0U) {
                ws.rows = ws.shape.dims[0];
                ws.cols = ws.elem_count / ws.rows;
            }
            ys.rows = xs.rows;
            ys.cols = ws.rows;
        }
        nodes.push_back(node);
        if (std::strcmp(record.act, "none") == 0) {
            continue;
        }
        /* `silu` is the only activation the fixtures use, and it is lowered the way the importer
         * lowers it: `sigmoid` into a temporary, then `mul`. The product cannot write back into
         * the producer's slot -- `infr_graph_init` refuses two nodes producing one slot (that
         * cell is `svdf`'s alone) -- so later readers are redirected to the product's slot.
         *
         * 夹具只用 `silu`，降级方式与导入器一致：`sigmoid` 写进临时槽，再 `mul`。乘积不能写回
         * 生产者的槽——`infr_graph_init` 拒绝两个节点产出同一个槽（那一格是 `svdf` 专属的）——
         * 所以后续读者被改指到乘积的槽。 */
        if (std::strcmp(record.act, "silu") != 0) {
            *why = std::string("unsupported activation in fixture: ") + record.act;
            return false;
        }
        if (record.output_count != 1U || extra_slot + 2U > slots.size()) {
            *why = "activation lowering ran out of fresh slots";
            return false;
        }
        const std::uint32_t out = record.outputs[0];
        const std::uint32_t sigmoid_slot = extra_slot++;
        const std::uint32_t product_slot = extra_slot++;
        slots[sigmoid_slot] = slots[out];
        slots[sigmoid_slot].is_parameter = 0U;
        slots[product_slot] = slots[out];
        slots[product_slot].is_parameter = 0U;

        extra_ref[0] = out;
        extra_ref[1] = sigmoid_slot;
        infr_graph_node sigmoid{};
        sigmoid.op = "sigmoid";
        sigmoid.inputs = &extra_ref[0];
        sigmoid.input_count = 1U;
        sigmoid.outputs = &extra_ref[1];
        sigmoid.output_count = 1U;
        nodes.push_back(sigmoid);
        extra_ref += 2U;

        extra_ref[0] = out;
        extra_ref[1] = sigmoid_slot;
        extra_ref[2] = product_slot;
        infr_graph_node product{};
        product.op = "mul";
        product.inputs = &extra_ref[0];
        product.input_count = 2U;
        product.outputs = &extra_ref[2];
        product.output_count = 1U;
        nodes.push_back(product);
        extra_ref += 3U;
        alias[out] = product_slot;
    }
    /* Trim the over-provisioned slot array: `infr_graph_init` refuses a slot with a zero element
     * count, and the unfilled reserve entries are exactly that.
     *
     * 裁掉多预留的槽：`infr_graph_init` 拒绝元素数为零的槽，而未使用的预留项正是那种槽。 */
    slots.resize(extra_slot);

    std::vector<std::uint8_t> workspace_bytes(2U << 20U, 0U);
    std::vector<std::uint8_t> state_bytes(1U << 20U, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    if (infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()) != INFR_OK ||
        infr_state_init(&state, state_bytes.data(), state_bytes.size()) != INFR_OK) {
        *why = "legs failed to initialise";
        return false;
    }
    infr_graph graph{};
    const infr_status initialised =
        infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), static_cast<std::uint32_t>(slots.size()), nodes.data(),
                        static_cast<std::uint32_t>(nodes.size()), &workspace, nullptr, &state);
    if (initialised != INFR_OK) {
        *why = "infr_graph_init refused the translated graph, status " + std::to_string(static_cast<int>(initialised));
        return false;
    }
    if (infr_state_seal(&state) != INFR_OK || infr_blob_graph_constants(&blob, &graph) <= 0) {
        *why = "constant slots were not copied";
        return false;
    }
    const infr_status forwarded = infr_graph_forward(&graph);
    if (forwarded != INFR_OK) {
        *why = "infr_graph_forward failed, status " + std::to_string(static_cast<int>(forwarded));
        return false;
    }

    infr_blob_node last{};
    if (infr_blob_graph_node(&blob, blob.node_count - 1U, &last) != INFR_OK || last.output_count != 1U) {
        *why = "the last node does not produce a leaf";
        return false;
    }
    const auto* leaf = static_cast<const float*>(infr_graph_slot_data(&graph, last.outputs[0]));
    infr_blob_slot leaf_slot{};
    if (leaf == nullptr || infr_blob_graph_slot(&blob, last.outputs[0], &leaf_slot) != INFR_OK) {
        *why = "the leaf slot did not decode";
        return false;
    }
    std::uint32_t count = 1U;
    for (std::uint32_t axis = 0U; axis < leaf_slot.rank; ++axis) {
        count *= leaf_slot.dims[axis];
    }
    leaf_values->assign(leaf, leaf + count);
    return true;
}

void expect_both_paths_agree(const std::string& fixture) {
    const std::vector<std::uint8_t> bytes = read_bytes(fixture + "/model.blob");
    ASSERT_FALSE(bytes.empty());

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));

    std::string why;
    std::vector<float> interpreted;
    ASSERT_TRUE(run_interpreter(bytes, &interpreted, &why)) << why;
    std::vector<float> executed;
    ASSERT_TRUE(run_executor(bytes, &executed, &why)) << why;
    ASSERT_EQ(interpreted.size(), executed.size());
    ASSERT_FALSE(interpreted.empty());

    std::size_t mismatches = 0U;
    for (std::size_t i = 0; i < interpreted.size(); ++i) {
        if (std::memcmp(&interpreted[i], &executed[i], sizeof(float)) != 0) {
            ++mismatches;
            EXPECT_EQ(0, std::memcmp(&interpreted[i], &executed[i], sizeof(float)))
                << "element " << i << " differs between the interpreter and the executor";
        }
    }
    EXPECT_EQ(0U, mismatches);
}

} // namespace

TEST(GraphBlobMinimindExecutor, MatchesTheInterpreterBitForBit) {
    expect_both_paths_agree(std::string(RESOURCES_PATH) + "/kat/minimind_blob");
}

TEST(GraphBlobKvDecodeExecutor, MatchesTheInterpreterBitForBit) {
    /* The cache-attention fixture: three decode steps over a persistent key/value cache plus the
     * prompt pass. It is the only committed blob that drives `attention_cache`, so that node's
     * dispatch is judged here or not at all.
     *
     * 缓存注意力夹具：在持久键/值缓存上走三步解码，外加整段一遍。它是唯一驱动
     * `attention_cache` 的已提交 blob，所以那个节点的分派要么在这里被判，要么没人判。 */
    expect_both_paths_agree(std::string(RESOURCES_PATH) + "/kat/kvdecode");
}
