// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_blob_leaky_relu.cpp
 *
 * @brief [en] A committed `.infr` blob names `leaky_relu` and the **library
 * executor** runs it.
 * @brief [zh] 一份已提交的 `.infr` blob 点名 `leaky_relu`，由**库执行器**跑通。
 * @note [en] Before P1-5 (`PLAN-IE-ABSORB-2026-12-11`) this blob was refused by
 * `infr_graph_init` with `INFR_ERR_INVALID_ARGUMENT`: the kernel existed in the
 * registry and had a matrix row, but the executor's operator table had no name
 * for it, so the product could not reach the operator at all. The test asserts
 * the reachability first (the decoded node's `op` string and its two operands)
 * and the numbers second, because a reader that dropped the node and returned
 * the input slot would also produce numbers.
 * @note [zh] P1-5（`PLAN-IE-ABSORB-2026-12-11`）之前，这份 blob 会被
 * `infr_graph_init` 以 `INFR_ERR_INVALID_ARGUMENT`
 * 拒绝：内核在注册表里、矩阵里也有行，但执行器的算子表里没有
 *            它的名字，于是产品根本够不到这个算子。用例先断言**可达性**（解出的节点
 * `op` 字符串与
 *            两个操作数），再断言数字——因为一个丢掉节点、直接返回输入槽的读取器同样会产出数字。
 * @note [en] The slope is the node's **second operand**, not an attribute: the
 * kernel contract receives it as `inputs[1]` (a fourth parameter on
 * `infr_act_f32_fn` would change every activation body in every tier for one
 * operator). The committed `input.f32` / `expect.f32` pair is the oracle, and
 * the comparison is bitwise because the slope is `2**-3` -- a pure exponent
 * shift, so every element has exactly one correct bit pattern.
 * @note [zh] 斜率是节点的**第二操作数**而不是属性：内核契约把它当 `inputs[1]`
 * 收（给 `infr_act_f32_fn`
 * 加第四个参数会为了一个算子改动每一档的每个激活体）。已提交的 `input.f32` /
 * `expect.f32` 就是 oracle，比较逐位，因为斜率是 `2**-3`——一次纯指数
 *            平移，每个元素只有一个正确的位模式。
 * @since 0.1.0
 */

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/leaky_relu"; }

} // namespace

TEST(GraphBlobLeakyRelu, RunsTheNodeNamedInTheBlobAndMatchesTheCommittedExpectation) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());

    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/model.blob");
    const std::vector<unsigned char> input_bytes = read_bytes(fixture_dir() + "/input.f32");
    const std::vector<unsigned char> expect_bytes = read_bytes(fixture_dir() + "/expect.f32");
    ASSERT_FALSE(bytes.empty());
    ASSERT_EQ(0U, input_bytes.size() % sizeof(float));
    ASSERT_EQ(input_bytes.size(), expect_bytes.size());

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    ASSERT_EQ(3U, blob.node_count);

    /* Reachability, by name and by operand count: this is the clause that was red
   * before P1-5.
   *
   * 可达性，按名字与操作数个数断言：这正是 P1-5 之前为红的那一条。 */
    infr_blob_node record{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 1U, &record));
    ASSERT_NE(nullptr, record.op);
    EXPECT_STREQ("leaky_relu", record.op);
    EXPECT_EQ(2U, record.input_count) << "the slope must be the second operand";

    std::vector<infr_graph_slot> slots(blob.slot_count);
    std::vector<infr_graph_node> nodes(blob.node_count);
    const uint32_t refs_needed = infr_blob_graph_ref_capacity(&blob);
    ASSERT_GT(refs_needed, 0U);
    std::vector<uint32_t> refs(refs_needed);
    ASSERT_EQ(INFR_OK, infr_blob_graph_to_runtime(&blob, slots.data(), nodes.data(), refs.data(), refs_needed));

    std::vector<unsigned char> workspace_bytes(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    /* The slope is a **parameter** slot (it carries bytes), and a graph with
   * parameters needs the persistent leg: `infr_graph_init` refuses a parameter
   * slot against a null `state`, which is exactly what the first run of this
   * test said.
   *
   * 斜率是**参数**槽（它带字节），而带参数的图需要持久腿：`infr_graph_init`
   * 对空 `state` 里的参数槽会拒绝——这正是本用例第一次运行说的话。 */
    std::vector<unsigned char> state_bytes(256U, 0U);
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), blob.slot_count, nodes.data(),
                                       blob.node_count, &workspace, nullptr, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));
    EXPECT_EQ(1, infr_blob_graph_constants(&blob, &graph)) << "exactly the slope slot carries bytes";

    uint32_t x_index = 0U;
    uint32_t y_index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&blob, "x", &x_index));
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&blob, "y", &y_index));
    void* x = infr_graph_slot_data(&graph, x_index);
    ASSERT_NE(nullptr, x);
    std::memcpy(x, input_bytes.data(), input_bytes.size());

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, y_index));
    ASSERT_NE(nullptr, y);
    const std::size_t count = expect_bytes.size() / sizeof(float);
    for (std::size_t i = 0; i < count; ++i) {
        float expected = 0.0F;
        std::memcpy(&expected, expect_bytes.data() + (i * sizeof(float)), sizeof(float));
        EXPECT_EQ(0, std::memcmp(&expected, &y[i], sizeof(float)))
            << "element " << i << " diverged from the committed expectation";
    }
}

TEST(GraphBlobLeakyRelu, TheCorpusCrossesZeroSoTheBranchIsExercised) {
    /* A corpus that never crosses zero would pass with `x > 0` as well as with `x
   * >= 0`, and the contract pins `>=` for the sign of the `-0.0`-adjacent case
   * (G-268). Asserting the corpus keeps the fixture honest instead of pinning
   * it in a comment.
   *
   * 不跨零的语料用 `x > 0` 也能过，而契约钉的是 `>=`（`-0.0`
   * 邻域的符号，G-268）。断言语料本身
   * 让夹具保持诚实，而不是把这件事钉在注释里。 */
    const std::vector<unsigned char> input_bytes = read_bytes(fixture_dir() + "/input.f32");
    ASSERT_FALSE(input_bytes.empty());
    bool negative = false;
    bool non_negative = false;
    for (std::size_t i = 0; i + sizeof(float) <= input_bytes.size(); i += sizeof(float)) {
        float value = 0.0F;
        std::memcpy(&value, input_bytes.data() + i, sizeof(float));
        negative = negative || value < 0.0F;
        non_negative = non_negative || value >= 0.0F;
    }
    EXPECT_TRUE(negative) << "no element takes the scaled branch";
    EXPECT_TRUE(non_negative) << "no element takes the identity branch";
}
