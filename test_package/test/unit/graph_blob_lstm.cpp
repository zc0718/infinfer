// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "blob_graph.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] A **v4** blob running one ONNX-shaped LSTM step, checked against ONNX Runtime's own
 *            output.
 * @brief [zh] 一份**v4** blob 跑一次 ONNX 形状的 LSTM 步进，对着 ONNX Runtime 自己的输出核对。
 * @note [en] This is the first fixture with a variadic node (seven inputs, two outputs) and the
 *            first whose expectation was not produced by us: `emit_lstm_fixture.py` builds a real
 *            `onnx.LSTM` node, runs it through ONNX Runtime, and refuses to write the fixture unless
 *            our own reading of the equations agrees to 1e-5. So a failure here means our operator
 *            disagrees with the implementation every framework exports to -- not merely with
 *            itself.
 * @note [zh] 这是第一份带变长节点（七入两出）的夹具，也是第一份期望值不是我们产出的夹具：
 *            `emit_lstm_fixture.py` 构造一个真正的 `onnx.LSTM` 节点、用 ONNX Runtime 跑一遍，并且
 *            在我们自己对公式的读法与它相差超过 1e-5 时拒绝写夹具。所以这里失败意味着我们的算子与
 *            所有框架导出时指向的那份实现不一致——而不只是与它自己不一致。
 * @since 0.1.0
 */

namespace {

std::vector<unsigned char> read_bytes(const std::string &path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open " + path);
    }
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string case_dir(const char *name) { return std::string(RESOURCES_PATH) + "/kat/k6_lstm/" + name; }

} // namespace

TEST(GraphBlobLstm, OneStepMatchesOnnxRuntime) {
    std::string err;
    infrb::Blob blob;
    ASSERT_TRUE(infrb::parse(read_bytes(case_dir("model.blob")), &blob, &err)) << err;
    ASSERT_EQ(4U, blob.version) << "the LSTM step needs the variadic record";
    ASSERT_EQ(1U, blob.nodes.size());
    EXPECT_EQ(2U, blob.nodes[0].out_count) << "one step reports h' and c'";
    EXPECT_EQ(7U, blob.nodes[0].in_count) << "x, h, c, W, R, B, P";

    /* Three caller buffers, in slot order: `x`, `h`, `c`. The plan says which slots they are, and
     * the test asks rather than assuming -- that is the same rule the C executor follows, and it is
     * what keeps the two readers honest about v4.
     *
     * 三块调用方缓冲区，按槽顺序：`x`、`h`、`c`。哪几个槽由布局给出，测试是问而不是假定——C 执行器
     * 遵循同一条规则，而这条规则正是两个读取器在 v4 上不漂移的原因。 */
    const auto supplied = infrb::graph_inputs(blob);
    ASSERT_EQ(3U, supplied.size());

    std::vector<float> arena(blob.arena_floats, 0.0F);
    const char *names[3] = {"input.bin", "initial_h.bin", "initial_c.bin"};
    for (std::size_t index = 0; index < supplied.size(); ++index) {
        const auto bytes = read_bytes(case_dir(names[index]));
        ASSERT_EQ(bytes.size(), infrb::detail::slot_floats(blob.slots[supplied[index]]) * sizeof(float))
            << names[index];
        std::memcpy(arena.data() + blob.slots[supplied[index]].arena, bytes.data(), bytes.size());
    }

    alignas(8) std::uint8_t workspace_bytes[4096] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace)) << "the step did not hand its scratch back";

    const auto outputs = infrb::output_slots(blob);
    ASSERT_EQ(2U, outputs.size());
    const auto expect_h = read_bytes(case_dir("expect_h.bin"));
    const auto expect_c = read_bytes(case_dir("expect_c.bin"));
    ASSERT_EQ(expect_h.size(), infrb::detail::slot_floats(blob.slots[outputs[0]]) * sizeof(float));
    ASSERT_EQ(expect_c.size(), infrb::detail::slot_floats(blob.slots[outputs[1]]) * sizeof(float));

    /* 1e-5, not bitwise: the expectation is ONNX Runtime's fp32 arithmetic, which sums the four
     * gates in its own order. Demanding bitwise equality would make this a test of identical
     * summation order rather than of the equations.
     *
     * 用 1e-5 而不是按位：期望值来自 ONNX Runtime 的 fp32 算术，它按自己的顺序累加四个门。要求按位
     * 相等，就变成在测"求和顺序是否一致"，而不是在测方程。
     */
    float got_h[3] = {};
    float got_c[3] = {};
    std::memcpy(got_h, arena.data() + blob.slots[outputs[0]].arena, sizeof(got_h));
    std::memcpy(got_c, arena.data() + blob.slots[outputs[1]].arena, sizeof(got_c));
    float want_h[3] = {};
    float want_c[3] = {};
    std::memcpy(want_h, expect_h.data(), sizeof(want_h));
    std::memcpy(want_c, expect_c.data(), sizeof(want_c));
    for (std::size_t j = 0; j < 3; ++j) {
        EXPECT_NEAR(want_h[j], got_h[j], 1e-5F) << "Y_h[" << j << "]";
        EXPECT_NEAR(want_c[j], got_c[j], 1e-5F) << "Y_c[" << j << "]";
    }
}

TEST(GraphBlobLstm, RefusesAnLstmNodeWithOneOutput) {
    /* A single-output LSTM node is a graph that cannot mean anything: one step always produces both
     * a cell state and a hidden state. Refusing it is the reader's job, because a writer that got
     * this wrong would otherwise see half its outputs silently dropped.
     *
     * 单输出的 LSTM 节点是一张没有意义的图：一步总是同时产生元胞状态与隐藏状态。拒绝它是读取器的
     * 职责，否则写错这一点的生成器会看到自己一半的输出被悄悄丢掉。 */
    auto bytes = read_bytes(case_dir("model.blob"));
    /* Node 0 starts at byte 24; the record is `op, act, in_count, out_count` and then the refs, so
     * `out_count` is the fourth byte. Setting it to 1 leaves the second output reference as a
     * dangling `refs[6]`, which the record's own "references past the counts" check rejects.
     *
     * 节点 0 从第 24 字节开始；记录是 `op, act, in_count, out_count` 再跟引用，所以 `out_count` 是
     * 第四个字节。把它改成 1 会让第二个输出引用变成悬空的 `refs[6]`，而记录自己的"计数之外的引用"
     * 检查会拒绝它。 */
    bytes[24 + 3] = 1;
    std::string err;
    infrb::Blob blob;
    EXPECT_FALSE(infrb::parse(bytes, &blob, &err));
    EXPECT_NE(std::string::npos, err.find("reference")) << err;
}
