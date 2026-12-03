// The v3 blob, run through the executor **the way the blob says to**.
//
// Three things are checked here, and each one can fail on its own:
//
//   1. a v3 blob is a file this repository can still produce and read -- the fixture under
//      `resources/kat/k2_i8_conv` is committed, so "the format exists" is a fact in the tree rather
//      than a claim in a document;
//   2. the executor drives `infr_conv2d_i8` from the blob's own fields -- kernel, stride, padding,
//      groups, per-channel scales, int32 bias, output zero point -- so a generator that writes the
//      wrong field fails here instead of producing plausible garbage;
//   3. the answer matches a reference computed by an **independent integer implementation** in
//      `emit_k2_i8_blob.py`, which never calls the library. Agreement means two implementations of
//      the same written rule agree, which is the only kind of agreement worth having.
//
// The fp32 blobs are also re-read in the same test file's sibling (`graph_blob_k2.cpp`); if this
// reader had broken v2, that test is the one that would say so, because nothing here touches it.
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "blob_graph.hpp"
#include "parity_harness.hpp"

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/k2_i8_conv"; }

constexpr std::size_t kWorkspaceBytes = 4096U;

} // namespace

TEST(GraphBlobI8, RunsTheCommittedV3Fixture) {
    const auto blob = read_bytes(fixture_dir() + "/model.blob");
    const auto input = read_bytes(fixture_dir() + "/input.i8");
    const auto expected = read_bytes(fixture_dir() + "/expect.i8");
    ASSERT_FALSE(blob.empty());
    ASSERT_FALSE(input.empty());
    ASSERT_FALSE(expected.empty());

    // The magic and the version are what the older reader keys on, so they are asserted here rather
    // than assumed: this fixture is the tree's only v3 blob and its header is the claim.
    EXPECT_EQ(0, std::memcmp(blob.data(), "INFRKAT\0", 8));
    std::uint32_t version = 0;
    std::memcpy(&version, blob.data() + 8, sizeof version);
    EXPECT_EQ(3U, version);

    // One arena buffer per runtime slot, and the fixture has two (the intermediate between the two
    // convolutions, and the output). The executor refuses rather than overrunning when this is too
    // small, which is how the figure was found.
    //
    // 每个运行期槽一块 arena 缓冲区，夹具里有两个（两卷积之间的中间结果，以及输出）。这个数太小
    // 时执行器是拒绝而不是越界——这个数字就是这么被发现的。
    std::vector<std::int8_t> got(expected.size(), 0);
    std::vector<unsigned char> arena(expected.size() * 2U, 0);
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    std::string err;
    ASSERT_TRUE(infrb::run_i8(blob, reinterpret_cast<const std::int8_t*>(input.data()), input.size(), got.data(),
                              got.size(), &arena, &workspace, &err))
        << err;

    // Byte equality, not a tolerance: both sides are integers and the rule is written down. A
    // tolerance here would hide exactly the rounding differences this format exists to expose.
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(static_cast<int>(static_cast<std::int8_t>(expected[i])), static_cast<int>(got[i])) << "element " << i;
    }
    // And the scratch came back, which is the operator's promise and the reason a chain can run
    // several graphs through one workspace.
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

// The same reader, a graph with **two different int8 operators** in it. This is the claim the
// single-operator fixture cannot make: the arm is chosen from the operator the blob declares, the
// two nodes share one arena, and the intermediate slot's non-zero zero point is folded into the
// fully-connected bias the same way the convolution folds it. A reader that guessed the operator,
// or that reused the convolution's scales for the FC, changes these five bytes.
//
// 同一个读取器跑一张**含两种 int8 算子**的图。这是单算子夹具无法主张的事：分支是按 blob 声明的算子
// 选的，两个节点共用一块 arena，中间槽的非零零点与卷积一样被折进全连接偏置。猜算子、或让 FC 沿用卷
// 积的 scale 的读取器，会改变这五个字节。
TEST(GraphBlobI8, RunsAChainOfTwoDifferentOperators) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/k_i8_conv_fc";
    const auto blob = read_bytes(dir + "/model.blob");
    const auto input = read_bytes(dir + "/input.i8");
    const auto expected = read_bytes(dir + "/expect.i8");
    ASSERT_FALSE(blob.empty());
    ASSERT_FALSE(input.empty());
    ASSERT_EQ(5U, expected.size());

    std::vector<std::int8_t> got(expected.size(), 0);
    // Two runtime slots in this graph (the convolution's intermediate, 27 bytes, and the five-byte
    // output), and the reader refuses rather than overrunning when this is short -- which is how
    // this number was found: 20 bytes of "expected.size() * 4" was not enough.
    //
    // 这张图有两个运行期槽（卷积中间结果 27 B、输出 5 B），arena 不够时读取器是拒绝而不是越界——
    // 这个数字就是这么找到的：`expected.size() * 4` 的 20 B 不够。
    std::vector<unsigned char> arena(1024U, 0);
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    std::string err;
    ASSERT_TRUE(infrb::run_i8(blob, reinterpret_cast<const std::int8_t*>(input.data()), input.size(), got.data(),
                              got.size(), &arena, &workspace, &err))
        << err;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(static_cast<int>(static_cast<std::int8_t>(expected[i])), static_cast<int>(got[i])) << "element " << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

// The real model: TFLite-Micro's `hello_world_int8`, translated by the importer and executed by
// this reader one sample at a time. Everything above this test is a graph built here; this one is
// a `.tflite` file nobody in this repository wrote, so it is the first place where "the int8 route
// closes on a real model" is a fact rather than a plan.
//
// The inputs are eight points across the interval the model's own scale and zero point can
// represent, and the outputs cross the output zero point -- so a chain that ignored its input
// (eight identical bytes) or that lost the sign would fail here even if the fixture were
// regenerated wrongly.
//
// 真实模型：TFLite-Micro 的 `hello_world_int8`，由导入器翻译、由这个读取器逐样本执行。上面每个测试都
// 是这里手搭的图；这一份是**本仓没人写过**的 `.tflite` 文件，所以“int8 路线在真实模型上闭合”在这里
// 第一次成为事实而不是计划。
//
// 输入是模型自己的 scale 与零点能表示的区间上的八个点，输出**穿过**输出零点——所以忽略输入（八个相同
// 字节）或丢了符号的链即使夹具被重算错也会在这里红。
TEST(GraphBlobI8, RunsTheRealQuantisedModelSampleBySample) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/hello_i8";
    const auto blob = read_bytes(dir + "/model.blob");
    const auto input = read_bytes(dir + "/input.i8");
    const auto expected = read_bytes(dir + "/expect.i8");
    ASSERT_FALSE(blob.empty());
    ASSERT_EQ(expected.size(), input.size());
    ASSERT_EQ(8U, expected.size());

    bool saw_positive = false;
    bool saw_negative = false;
    for (std::size_t sample = 0; sample < input.size(); ++sample) {
        std::int8_t got = 0;
        std::vector<unsigned char> arena(4096U, 0);
        alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
        infr_workspace workspace{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
        std::string err;
        ASSERT_TRUE(infrb::run_i8(blob, reinterpret_cast<const std::int8_t*>(input.data()) + sample, 1U, &got, 1U,
                                  &arena, &workspace, &err))
            << "sample " << sample << ": " << err;
        EXPECT_EQ(static_cast<int>(static_cast<std::int8_t>(expected[sample])), static_cast<int>(got))
            << "sample " << sample;
        saw_positive = saw_positive || got > 0;
        saw_negative = saw_negative || got < 0;
        EXPECT_EQ(0U, infr_workspace_used(&workspace));
    }
    EXPECT_TRUE(saw_positive);
    EXPECT_TRUE(saw_negative);
}

TEST(GraphBlobI8, RefusesAVersionItDoesNotRead) {
    auto blob = read_bytes(fixture_dir() + "/model.blob");
    ASSERT_GE(blob.size(), 12U);
    const std::uint32_t version = 2;
    std::memcpy(blob.data() + 8, &version, sizeof version);

    std::vector<std::int8_t> got(27, 0);
    std::vector<unsigned char> arena(27, 0);
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    std::string err;
    EXPECT_FALSE(infrb::run_i8(blob, got.data(), 50, got.data(), got.size(), &arena, &workspace, &err));
    EXPECT_NE(std::string::npos, err.find("v3")) << err;
}

TEST(GraphBlobI8, RefusesAnOperatorItDoesNotRun) {
    // `p[3] = groups` is the last field the executor reads from the node, so flipping the op code
    // is the cheapest way to prove the node table is actually consulted rather than a single-conv
    // shortcut being taken. Node records start at byte 24 and the second node is the conv.
    auto blob = read_bytes(fixture_dir() + "/model.blob");
    ASSERT_GE(blob.size(), 24U + 36U + 36U);
    blob[24U + 36U] = 5U; // op 5 is `mul` in this format
    std::vector<std::int8_t> got(27, 0);
    std::vector<std::int8_t> input(50, 0);
    std::vector<unsigned char> arena(27, 0);
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    std::string err;
    EXPECT_FALSE(infrb::run_i8(blob, input.data(), input.size(), got.data(), got.size(), &arena, &workspace, &err));
    EXPECT_NE(std::string::npos, err.find("conv2d")) << err;
}

/* The first **structural** operator through this reader (G-343). Until now `run_i8` could only walk
 * nodes shaped like a convolution: every branch it had read a weight slot and an int32 bias, and a
 * `concat` has a second operand where a filter would be and no bias at all -- which is why the
 * branch sits *before* that preamble rather than inside it.
 *
 * The expectation is an interleave, not an append: the concatenated axis is the innermost one, so
 * the two operands alternate byte by byte. A reader that lost the constant operand, or that only
 * ever appends, cannot produce this pattern.
 *
 * 这是本读取器跑通的**第一个结构算子**（G-343）。在此之前 `run_i8` 只能走形状像卷积的节点：它
 * 拥有的每个分支都读权重槽与 int32 偏置，而 `concat` 在滤波器那个位置放的是第二个操作数、
 * 完全没有偏置——所以这个分支放在那段前导**之前**而不是里面。
 *
 * 期望值是**交错**而不是追加：被拼接的轴是最内层，两路操作数逐字节交替。丢掉常量操作数、
 * 或只会追加的读取器给不出这个图案。
 */
TEST(GraphBlobI8, RunsAStructuralOperatorThroughTheSameReader) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/i8_concat";
    const auto blob = read_bytes(dir + "/model.blob");
    const auto input = read_bytes(dir + "/input.i8");
    const auto expected = read_bytes(dir + "/expect.i8");
    ASSERT_FALSE(blob.empty());
    ASSERT_FALSE(input.empty());
    ASSERT_EQ(8U, expected.size());

    std::vector<std::int8_t> got(expected.size(), 0);
    std::vector<unsigned char> arena(256U, 0);
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    std::string err;
    ASSERT_TRUE(infrb::run_i8(blob, reinterpret_cast<const std::int8_t*>(input.data()), input.size(),
                              got.data(), got.size(), &arena, &workspace, &err))
        << err;

    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(static_cast<int>(static_cast<std::int8_t>(expected[i])), static_cast<int>(got[i]))
            << "element " << i;
    }
    /* The two mistakes this fixture can catch, stated as bytes rather than as a paragraph: the
     * second output byte belongs to the constant, and the pattern is not the input repeated. */
    EXPECT_EQ(-100, static_cast<int>(got[1]));
    EXPECT_NE(static_cast<int>(got[1]), static_cast<int>(static_cast<std::int8_t>(input[1])));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

/* Three structural operators in one graph (G-344). `i8_concat` proves one branch; this proves the
 * chain, which is the shape the detector has and the only shape that checks the intermediate slots
 * stay int8 from node to node.
 *
 * The surviving byte is the **constant** channel's maximum -- 42, not 7 -- so a concat that lost or
 * swapped its second operand cannot pass, and the slice is what selects that channel.
 *
 * 三个结构算子串成一张图（G-344）。`i8_concat` 证明一个分支；这里证明**链**——那既是检测器真实的
 * 形状，也是唯一能检查“中间槽从节点到节点都保持 int8”的形状。
 *
 * 活下来的字节是**常量**那一路通道的最大值——42 而不是 7——于是丢掉或对调了 concat 第二路输入的
 * 读取器过不了；而选定这条通道的正是 slice。
 */
TEST(GraphBlobI8, RunsAChainOfStructuralOperators) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/i8_struct";
    const auto blob = read_bytes(dir + "/model.blob");
    const auto input = read_bytes(dir + "/input.i8");
    const auto expected = read_bytes(dir + "/expect.i8");
    ASSERT_FALSE(blob.empty());
    ASSERT_FALSE(input.empty());
    ASSERT_EQ(6U, expected.size());

    std::vector<std::int8_t> got(expected.size(), 0);
    /* Five runtime slots, one buffer each and no reuse -- the reader is deliberately naive about
     * liveness, so the arena has to hold all of them. */
    std::vector<unsigned char> arena(256U, 0);
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    std::string err;
    ASSERT_TRUE(infrb::run_i8(blob, reinterpret_cast<const std::int8_t*>(input.data()), input.size(),
                              got.data(), got.size(), &arena, &workspace, &err))
        << err;

    /* The chain is `concat -> resize(nearest x2) -> max_pool2d(2/2) -> slice(channel 1) ->
     * transpose(H<->W)`. Nearest x2 followed by a 2x2/2 pool recovers the joined map exactly, so
     * the surviving bytes are the constant channel's, transposed: the input's maximum (7) must not
     * appear, and the constant's (42) must. */
    const std::int8_t want[6] = {-100, -7, 3, 11, 42, -9};
    for (std::size_t i = 0; i < 6U; ++i) {
        EXPECT_EQ(static_cast<int>(want[i]), static_cast<int>(got[i])) << "element " << i;
    }
    EXPECT_EQ(42, static_cast<int>(got[4])) << "the constant channel's maximum must survive";
    EXPECT_NE(7, static_cast<int>(got[0])) << "the input's maximum must not survive the chain";
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

/* The three int8 operators that **compute**, through the same reader (G-345). The structural five
 * never look at a scale; these cannot: `add` and `sub` fold the zero point and `softmax` runs the
 * 256-entry fixed-point table.
 *
 * The expectation comes from the fixture, which recomputes it in Python from the kernel's own two
 * recurrence constants -- the same agreement rule the kernel's parity test applies, restated in
 * another language so a "tuned" table cannot pass both.
 *
 * What only a chain can check: the reader hands each operator the record from the **right** slot.
 * `add`/`sub` must see the zero point of the values they produce; `softmax` must see the input's
 * scale and find an output slot tagged 1/256 with zero point -128.
 *
 * 三个**会计算**的 int8 算子走同一个读取器（G-345）。五个结构算子从不看 scale，这三个不行：`add`/`sub`
 * 要折零点，`softmax` 要跑那张 256 项定点表。
 *
 * 期望值由夹具算——它在 Python 里用与内核**同样的两个递推常数**重算，这正是内核 parity 测试用的那条
 * 一致性规则，换一种语言再写一遍，于是被「调」过的表过不了两边。
 */
TEST(GraphBlobI8, RunsTheOperatorsThatCompute) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/i8_math";
    const auto blob = read_bytes(dir + "/model.blob");
    const auto input = read_bytes(dir + "/input.i8");
    const auto expected = read_bytes(dir + "/expect.i8");
    ASSERT_FALSE(blob.empty());
    ASSERT_FALSE(input.empty());
    ASSERT_EQ(4U, expected.size());

    std::vector<std::int8_t> got(expected.size(), 0);
    /* Three runtime slots (sum, diff, out), one buffer each and no reuse. */
    std::vector<unsigned char> arena(256U, 0);
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    std::string err;
    ASSERT_TRUE(infrb::run_i8(blob, reinterpret_cast<const std::int8_t*>(input.data()), input.size(),
                              got.data(), got.size(), &arena, &workspace, &err))
        << err;

    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(static_cast<int>(static_cast<std::int8_t>(expected[i])), static_cast<int>(got[i]))
            << "element " << i;
    }
    /* Stated twice more as properties, because a byte-for-byte match against a fixture that could
     * itself be wrong is not the same as a distribution: the peak owns the most mass and the four
     * bytes add up to one (255 levels) within a rounding step. */
    EXPECT_EQ(got[3], *std::max_element(got.begin(), got.end()));
    int total = 0;
    for (const std::int8_t value : got) {
        total += static_cast<int>(value) + 128;
    }
    EXPECT_NEAR(255, total, 3);
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

/* The detector's int8 blob, and the **fact** it runs into (G-347/G-348). This is not a smoke test
 * that expects success: it pins what the graph the emitter produces actually needs from this
 * library, and that is a refusal with a reason.
 *
 * Two things were found on the way here, and both are now permanent behaviour rather than a crash:
 * a convolution with no bias used to index `slots[kNoSlot]`, and a node whose operands disagree on
 * their mapping is refused by name. The detector's residual adds mix scales that differ by two
 * orders of magnitude (`conv2d_2` 1.03e-3 against `conv2d_5` 6.0e-5), so `add`/`sub` -- which fold
 * one zero point and never requantise -- cannot serve them. TFLite's `ADD` requantises its operands
 * internally; ours does not yet, and that is the next operator, not a bug in the emitter.
 *
 * 检测器 int8 blob，以及它跑到的那个**事实**（G-347/G-348）。这不是一个期待成功的冒烟测试：它钉住的是
 * 发射器产出的图对本库**真正的要求**——一次带理由的拒绝。
 *
 * 路上发现的两件事现在都是永久行为而不是崩溃：没有偏置的卷积过去会索引 `slots[kNoSlot]`；操作数映射不一致
 * 的节点会按名被拒。检测器的残差加法两侧 scale 差两个数量级（`conv2d_2` 1.03e-3 对 `conv2d_5` 6.0e-5），
 * 而 `add`/`sub` 只折一个零点、从不做再量化，所以服务不了它们。TFLite 的 `ADD` 会在内部对操作数再量化；
 * 我们还没有——那是下一个算子，不是发射器的缺陷。
 */
TEST(GraphBlobI8, TheDetectorInt8BlobStopsAtTheResidualAdd) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/detector";
    const auto blob = read_bytes(dir + "/detector_i8.blob");
    ASSERT_FALSE(blob.empty()) << "run emit_detector_int8_blob.py first";

    const auto image = read_bytes(dir + "/image.f32");
    const std::size_t input_bytes = 1U * 32U * 32U * 3U;
    ASSERT_EQ(input_bytes * sizeof(float), image.size());

    infrb::I8Blob parsed{};
    std::string parse_err;
    ASSERT_TRUE(infrb::detail::parse_i8(blob, &parsed, &parse_err)) << parse_err;
    std::uint32_t input_slot = infrb::kNoSlot;
    for (const infrb::I8Node& node : parsed.nodes) {
        if (node.op == infrb::kOpInput) {
            input_slot = node.out_slot;
        }
    }
    ASSERT_NE(infrb::kNoSlot, input_slot);

    /* Quantise the fixture image with the slot's own step; the reader is handed bytes, exactly as a
     * target would be. */
    const float input_scale = parsed.slots[input_slot].scale;
    std::vector<std::int8_t> input(input_bytes, 0);
    for (std::size_t i = 0; i < input_bytes; ++i) {
        float value = 0.0F;
        std::memcpy(&value, image.data() + (i * sizeof(float)), sizeof value);
        const float quantised = std::nearbyint(value / input_scale);
        input[i] = static_cast<std::int8_t>(std::max(-127.0F, std::min(127.0F, quantised)));
    }

    std::vector<unsigned char> arena(1U << 18, 0);
    alignas(8) std::uint8_t workspace_bytes[262144] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    std::vector<std::int8_t> got(256U * 4U, 0);

    std::string err;
    const bool ran = infrb::run_i8(blob, input.data(), input.size(), got.data(), got.size(), &arena,
                                   &workspace, &err);
    /* The graph does **not** run yet, and the reason has to be the one that is actually blocking:
     * a named refusal, not a crash and not a silent wrong answer. */
    EXPECT_FALSE(ran);
    EXPECT_NE(std::string::npos, err.find("share a quantisation")) << "unexpected refusal: " << err;
}
