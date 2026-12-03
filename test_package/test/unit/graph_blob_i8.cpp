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
    //
    // The sentinel used to be op 5 (`mul`), which this reader **does** run now that the quantised
    // multiply is served -- a test that keeps it would be asking for a refusal the reader no longer
    // owes, and it failed exactly that way. Op 12 (`layer_norm`) has no int8 arm and is refused by
    // name, so the assertion keeps its original meaning: the operator byte is read, and an operator
    // outside the arm list is named rather than guessed at.
    //
    // 哨兵原本是 op 5（`mul`），而读取器在量化乘法落地之后**真的会跑它**——继续用它等于要求一个
    // 读取器不再欠的拒绝，失败的方式正是如此。op 12（`layer_norm`）没有 int8 分支、按名拒绝，
    // 所以断言保住原来的含义：算子字节被读了，而分支表之外的东西会被点名，而不是被猜着跑。
    auto blob = read_bytes(fixture_dir() + "/model.blob");
    ASSERT_GE(blob.size(), 24U + 36U + 36U);
    blob[24U + 36U] = 12U; // op 12 is `layer_norm` in this format, with no int8 body
    std::vector<std::int8_t> got(27, 0);
    std::vector<std::int8_t> input(50, 0);
    std::vector<unsigned char> arena(27, 0);
    alignas(8) std::uint8_t workspace_bytes[kWorkspaceBytes] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    std::string err;
    EXPECT_FALSE(infrb::run_i8(blob, input.data(), input.size(), got.data(), got.size(), &arena,
                               &workspace, &err));
    EXPECT_NE(std::string::npos, err.find("has op 12")) << err;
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
 * never look at a scale; these cannot: `add` and `sub` fold the zero point and `softmax` runs
 * fixed-point arithmetic.
 *
 * The expectation comes from the fixture, which recomputes it in Python -- restated in another
 * language on purpose, so that a "tuned" C body cannot move the fixture with it. The softmax half
 * of that restatement validates itself against 232 bytes TFLite's own interpreter produced before
 * it can bless this fixture (G-373).
 *
 * What only a chain can check: the reader hands each operator the record from the **right** slot.
 * `add`/`sub` must see the zero point of the values they produce; `softmax` must see the input's
 * scale and find an output slot tagged 1/256 with zero point -128.
 *
 * 三个**会计算**的 int8 算子走同一个读取器（G-345）。五个结构算子从不看 scale，这三个不行：`add`/`sub`
 * 要折零点，`softmax` 要跑定点算术。
 *
 * 期望值由夹具算——刻意换一种语言在 Python 里重写，于是被"调"过的 C 本体挪不动它。那份重述里
 * softmax 的那一半，在被用来给本夹具背书之前，会先对着 TFLite 自己解释器产出的 232 个字节自证
 * （G-373）。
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

/* The detector's int8 blob, end to end (G-347/G-348/G-350). It ran into two refusals on the way
 * here -- a bias-less convolution that indexed `slots[kNoSlot]`, and `add`/`sub` operands whose
 * scales differed by two orders of magnitude -- and both are now fixed at their own level: the
 * reader tolerates an absent bias, and the emitter unifies the scales of every operator that cannot
 * requantise, because an activation's scale is the emitter's choice.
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
TEST(GraphBlobI8, RunsTheDetectorInt8BlobEndToEnd) {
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
    ASSERT_TRUE(ran) << "refusal: " << err;
    /* The graph runs; whether the numbers are *right* is the next test (NMS over 32 inputs), and a
     * constant output would be the shape of the failure that gets that far without computing
     * anything. */
    const bool varied = got[0] != got[255] || got[0] != got[1023];
    EXPECT_TRUE(varied) << "the int8 detector produced a constant output";
}

/* b3's last measurement: does the int8 detector pick the **same boxes** as the fp32 one over 32
 * inputs? Both sides run the same `infr_nms_f32`, so any difference comes from quantisation alone --
 * which is the only thing this test is allowed to be measuring.
 *
 * 32 is the number the plan's criterion names, and it is not decoration: a single image cannot tell
 * a quantisation gap from a coincidence, and the interesting quantity is how often the two
 * selections differ, not whether they ever do.
 *
 * b3 的最后一次测量：int8 检测器在 32 张输入上选出的框是否与 fp32 相同？两侧跑同一个 `infr_nms_f32`，
 * 所以任何差异只可能来自量化——这也是本用例唯一被允许测量的东西。32 是 Plan 判据里的数字，不是装饰：
 * 一张图分不清「量化差距」与「巧合」，有意义的量是两个选中集合**多久不同一次**。
 */
TEST(GraphBlobI8, TheInt8DetectorSelectsTheSameBoxesOverThirtyTwoInputs) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/detector";
    const auto fp32_bytes = read_bytes(dir + "/detector.blob");
    const auto int8_bytes = read_bytes(dir + "/detector_i8.blob");
    const auto image_bytes = read_bytes(dir + "/image.f32");
    ASSERT_FALSE(fp32_bytes.empty());
    ASSERT_FALSE(int8_bytes.empty());
    ASSERT_EQ(1U * 32U * 32U * 3U * sizeof(float), image_bytes.size());

    infrb::Blob fp32{};
    std::string err;
    ASSERT_TRUE(infrb::parse(fp32_bytes, &fp32, &err)) << err;
    infrb::I8Blob int8{};
    ASSERT_TRUE(infrb::detail::parse_i8(int8_bytes, &int8, &err)) << err;

    /* Locate the two answers by shape rather than by name: the names come from the ONNX export and
     * are shortened by the blob writer, while `(256,4)` and `(16,16,3)` are what the head produces. */
    const auto find_slot = [](const auto& slots, auto match) -> std::uint32_t {
        for (std::uint32_t index = 0; index < slots.size(); ++index) {
            if (match(slots[index])) {
                return index;
            }
        }
        return 0xFFFFFFFFU;
    };
    /* `boxes` is the last node's output slot -- the same rule `run_i8` uses to decide what to copy
     * out -- and the class map is the `1x16x16x3` slot. Matching on `(256,4)` did not work: the
     * head's last op is a `permute`, so the boxes keep the rank-4 shape the blob declares. */
    /* The **last node that writes a slot**: the blob's final record is the `output` declaration,
     * whose `out_slot` is `kNoSlot` by design. */
    /* Both blobs end with an `output` node that **declares nothing** (`refs = ()`), so "the graph's
     * answer" has been inferred: this test used the last node's slot for boxes and the first
     * 16x16x3 slot for scores, which picked `permute` (1024 DFL values, i.e. 256x4 by coincidence)
     * and `cat_3__concat2` (an intermediate concat piece) -- neither is boxes or scores. Every
     * number this test produced before this line was a comparison of two wrong tensors.
     *
     * 两个 blob 结尾的 `output` 节点**什么都没声明**（`refs = ()`），于是「图的答案」一直是猜的：
     * 本测试用「最后一个节点的槽」当 boxes、用「第一个 16x16x3 的槽」当 scores，结果拿到的是
     * `permute`（1024 个 DFL 值，256x4 只是巧合）和 `cat_3__concat2`（中间 concat 分片）——两个都
     * 不是 boxes/scores。这一行之前本测试产出的每个数字，都是两个错张量在比。
     *
     * The names below are the model's real ones: `conv2d_15` is the class head (3 anchors x 1
     * class) and `cat_4` is the DFL sum (4 sides). 下面两个名字才是模型真实的输出头。 */
    const std::uint32_t boxes_i8 = find_slot(int8.slots, [](const infrb::I8Slot& slot) {
        return slot.name == "cat_4";
    });
    /* The emitter may have **split** the class head: when the curve cannot leave its input's range
     * and no shared operator welds the slot, it writes the pre-activation into the producer's slot
     * and the probabilities into `<name>__act` with a step sized on [0, 1] (G-365). Reading the
     * pre-activation slot here would compare logits against probabilities and look like a
     * regression -- it did, for one run.
     *
     * 发射器可能把分类头**拆开**：曲线出不了输入范围、又没有共享算子焊接那个槽时，它把激活前的值写进
     * 生产者的槽、把概率写进 `<name>__act`，步长按 [0, 1] 定（G-365）。在这里读激活前的槽等于拿逻辑
     * 值比概率，看起来像回归——有一轮正是如此。 */
    std::uint32_t scores_i8 = find_slot(int8.slots, [](const infrb::I8Slot& slot) {
        return slot.name == "conv2d_15__act";
    });
    if (scores_i8 == 0xFFFFFFFFU) {
        scores_i8 = find_slot(int8.slots, [](const infrb::I8Slot& slot) {
            return slot.name == "conv2d_15";
        });
    }
    ASSERT_NE(0xFFFFFFFFU, boxes_i8);
    ASSERT_NE(0xFFFFFFFFU, scores_i8);

    std::uint32_t input_slot = 0xFFFFFFFFU;
    for (const infrb::I8Node& node : int8.nodes) {
        if (node.op == infrb::kOpInput) {
            input_slot = node.out_slot;
        }
    }
    ASSERT_NE(0xFFFFFFFFU, input_slot);
    const float input_scale = int8.slots[input_slot].scale;

    constexpr std::uint32_t kImages = 32U;
    constexpr std::uint32_t kBoxes = 256U;
    constexpr std::uint32_t kCorners = 4U;
    constexpr std::uint32_t kMaxOut = 32U;
    constexpr float kIou = 0.15F;
    constexpr float kScore = 0.68F;

    std::size_t same_sets = 0U;
    std::size_t total_selected = 0U;
    std::size_t total_common = 0U;

    for (std::uint32_t sample = 0; sample < kImages; ++sample) {
        /* The variants the baseline script uses: a shift of the image, and a sign flip every other
         * one, so the score map is not the same map 32 times. The image goes in through the
         * layout helper -- see its comment: the file is NCHW and the blobs are NHWC. */
        std::vector<float> image = infrb::detector_image_nhwc(image_bytes);
        ASSERT_EQ(1U * 32U * 32U * 3U, image.size());
        if ((sample % 2U) == 1U) {
            for (float& value : image) {
                value = -value;
            }
        }
        if (sample >= 2U) {
            const std::size_t shift = (sample * 7U) % image.size();
            std::rotate(image.begin(), image.begin() + static_cast<std::ptrdiff_t>(shift), image.end());
        }

        /* fp32 side. */
        std::vector<float> fp32_arena(static_cast<std::size_t>(fp32.arena_floats), 0.0F);
        alignas(8) std::uint8_t ws_a[65536] = {};
        infr_workspace ws_fp32{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&ws_fp32, ws_a, sizeof(ws_a)));
        std::memcpy(infrb::detail::slot_data(fp32, fp32_arena.data(), infrb::input_slot(fp32)), image.data(),
                    image.size() * sizeof(float));
        ASSERT_TRUE(infrb::run(fp32, fp32_arena.data(), fp32_arena.size(), &ws_fp32, &err)) << err;

        /* int8 side: the same image quantised with the slot's own step. */
        std::vector<std::int8_t> quantised(image.size(), 0);
        for (std::size_t i = 0; i < image.size(); ++i) {
            const float value = std::nearbyint(image[i] / input_scale);
            quantised[i] = static_cast<std::int8_t>(std::max(-127.0F, std::min(127.0F, value)));
        }
        std::vector<unsigned char> i8_arena(1U << 18, 0);
        alignas(8) std::uint8_t ws_b[262144] = {};
        infr_workspace ws_i8{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&ws_i8, ws_b, sizeof(ws_b)));
        std::vector<std::int8_t> i8_out(kBoxes * kCorners, 0);
        std::vector<std::size_t> offsets;
        ASSERT_TRUE(infrb::run_i8(int8_bytes, quantised.data(), quantised.size(), i8_out.data(),
                                  i8_out.size(), &i8_arena, &ws_i8, &err, &offsets))
            << err;

        /* Dequantise both answers, then take the class maximum per box -- the same reduction the
         * fp32 case applies before NMS. */
        std::vector<float> fp32_boxes(static_cast<std::size_t>(kBoxes) * kCorners, 0.0F);
        std::vector<float> fp32_scores(kBoxes, 0.0F);
        /* By name, not by shape -- see the comment above the int8 selection: `output_slot(fp32)` is
         * the `output` node's fallback, which is `permute`, i.e. the DFL stack rather than a box.
         * 按名字取，不按形状取——理由见上面 int8 选择处：`output_slot(fp32)` 拿到的是 `output`
         * 节点的回落值 `permute`，那是 DFL 堆叠而不是框。 */
        const auto fp32_boxes_slot = find_slot(fp32.slots, [](const infrb::Slot& slot) {
            return slot.name == "cat_4";
        });
        const auto fp32_scores_slot = find_slot(fp32.slots, [](const infrb::Slot& slot) {
            return slot.name == "conv2d_15";
        });
        ASSERT_NE(0xFFFFFFFFU, fp32_boxes_slot);
        ASSERT_NE(0xFFFFFFFFU, fp32_scores_slot);
        std::memcpy(fp32_boxes.data(), infrb::detail::slot_data(fp32, fp32_arena.data(), fp32_boxes_slot),
                    fp32_boxes.size() * sizeof(float));
        /* The class map comes from a **prefix run** that stops at the node producing it. The fp32
         * planner reuses arena buffers by liveness, so after the whole graph has run, those bytes
         * may belong to a later node -- reading them post hoc is how this test reported a score
         * gap that was really two different tensors (G-352's caveat, hit again). Ending the graph
         * at the class map keeps the buffer live, so what is read is what was computed. */
        std::size_t score_node = fp32.nodes.size();
        for (std::size_t index = 0; index < fp32.nodes.size(); ++index) {
            const infrb::Node& node = fp32.nodes[index];
            for (std::uint32_t k = 0; k < node.out_count; ++k) {
                if (node.refs[node.in_count + k] == fp32_scores_slot) {
                    score_node = index;
                }
            }
        }
        ASSERT_LT(score_node, fp32.nodes.size());
        infrb::Blob prefix = fp32;
        prefix.nodes.resize(score_node + 1U);
        std::vector<float> prefix_arena(static_cast<std::size_t>(prefix.arena_floats), 0.0F);
        alignas(8) std::uint8_t ws_c[65536] = {};
        infr_workspace ws_prefix{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&ws_prefix, ws_c, sizeof(ws_c)));
        std::memcpy(infrb::detail::slot_data(prefix, prefix_arena.data(), infrb::input_slot(prefix)),
                    image.data(), image.size() * sizeof(float));
        ASSERT_TRUE(infrb::run(prefix, prefix_arena.data(), prefix_arena.size(), &ws_prefix, &err)) << err;
        const float* fp32_score_map =
            infrb::detail::slot_data(prefix, prefix_arena.data(), fp32_scores_slot);
        for (std::uint32_t box = 0; box < kBoxes; ++box) {
            float best = fp32_score_map[box * 3U];
            for (std::uint32_t c = 1U; c < 3U; ++c) {
                best = std::max(best, fp32_score_map[(box * 3U) + c]);
            }
            fp32_scores[box] = best;
        }

        const float boxes_scale = int8.slots[boxes_i8].scale;
        const float boxes_zp = static_cast<float>(int8.slots[boxes_i8].zero_point);
        const float scores_scale = int8.slots[scores_i8].scale;
        const float scores_zp = static_cast<float>(int8.slots[scores_i8].zero_point);
        std::vector<float> i8_boxes(static_cast<std::size_t>(kBoxes) * kCorners, 0.0F);
        for (std::size_t i = 0; i < i8_boxes.size(); ++i) {
            const auto byte = static_cast<std::int8_t>(i8_arena[offsets[boxes_i8] + i]);
            i8_boxes[i] = (static_cast<float>(byte) - boxes_zp) * boxes_scale;
        }
        std::vector<float> i8_scores(kBoxes, 0.0F);
        for (std::uint32_t box = 0; box < kBoxes; ++box) {
            float best = -1e30F;
            for (std::uint32_t c = 0U; c < 3U; ++c) {
                const auto byte = static_cast<std::int8_t>(i8_arena[offsets[scores_i8] + (box * 3U) + c]);
                best = std::max(best, (static_cast<float>(byte) - scores_zp) * scores_scale);
            }
            i8_scores[box] = best;
        }

        const auto select = [&](const std::vector<float>& boxes, const std::vector<float>& scores) {
            const std::uint32_t box_dims[2] = {kBoxes, kCorners};
            const std::uint32_t score_dims[1] = {kBoxes};
            infr_shape box_shape{};
            infr_shape score_shape{};
            infr_tensor box_tensor{};
            infr_tensor score_tensor{};
            EXPECT_EQ(INFR_OK, infr_shape_init(&box_shape, 2U, box_dims));
            EXPECT_EQ(INFR_OK, infr_shape_init(&score_shape, 1U, score_dims));
            EXPECT_EQ(INFR_OK, infr_tensor_init(&box_tensor, const_cast<float*>(boxes.data()), INFR_DTYPE_F32,
                                                &box_shape));
            EXPECT_EQ(INFR_OK, infr_tensor_init(&score_tensor, const_cast<float*>(scores.data()),
                                                INFR_DTYPE_F32, &score_shape));
            std::vector<std::int32_t> chosen(kMaxOut, -1);
            std::uint32_t count = 0U;
            infr_nms_params params{};
            params.max_output_size = kMaxOut;
            params.iou_threshold = kIou;
            params.score_threshold = kScore;
            std::vector<float> scratch(8192U, 0.0F);
            infr_workspace nms_workspace{};
            EXPECT_EQ(INFR_OK, infr_workspace_init(&nms_workspace, scratch.data(), scratch.size() * sizeof(float)));
            EXPECT_EQ(INFR_OK, infr_nms_f32(&box_tensor, &score_tensor, &params, chosen.data(), &count,
                                            &nms_workspace));
            chosen.resize(count);
            return chosen;
        };

        const std::vector<std::int32_t> fp32_selected = select(fp32_boxes, fp32_scores);
        const std::vector<std::int32_t> i8_selected = select(i8_boxes, i8_scores);

        if (sample == 0U) {
            /* ONNX Runtime's answer for this exact image (`ORT_DISABLE_ALL`, no fusion). It is here
             * because the layout mistake was invisible without a reference: the two blob readers
             * agreed with each other while agreeing with nothing else. Feed the image in scrambled
             * and `permute[0]` comes out near 0 instead of -1.1051 -- a finite, plausible number.
             *
             * ONNX Runtime 对同一张图的答案（关掉融合）。放这条断言是因为：没有参照时布局错误看不
             * 出来——两个 blob 读取器彼此一致，却和谁都不一致。把图打乱灌进去，`permute[0]` 会跑
             * 到 0 附近而不是 -1.1051，一个有限、看起来很合理的数。 */
            const std::uint32_t tail = find_slot(fp32.slots, [](const infrb::Slot& slot) {
                return slot.name == "permute";
            });
            ASSERT_NE(0xFFFFFFFFU, tail);
            const float* tail_data = infrb::detail::slot_data(fp32, fp32_arena.data(), tail);
            /* Statistics, not elements: ONNX's `boxes` is `[1, 256, 4]` and the blob's `permute` is
             * `[1, 16, 4, 16]`, so the two hold the same multiset in a different order. Max and
             * sum survive that; an element-wise comparison would only report the layout. */
            float tail_max = 0.0F;
            double tail_sum = 0.0;
            for (std::size_t i = 0; i < static_cast<std::size_t>(kBoxes) * kCorners; ++i) {
                tail_max = std::max(tail_max, std::fabs(tail_data[i]));
                tail_sum += static_cast<double>(tail_data[i]);
            }
            EXPECT_NEAR(17.0599F, tail_max, 1e-2F);
            EXPECT_NEAR(8131.77, tail_sum, 0.5);
            /* The class head carries `INFR_ACT_SIGMOID` on the fp32 side, so this is a probability.
             * The int8 emitter drops that attribute (matrix.yml has no int8 `sigmoid` cell), which
             * is why the int8 side of this test is a logit map -- G-359. Asserting the range here
             * is what keeps the asymmetry from being invisible. */
            float score_max = 0.0F;
            for (std::uint32_t box = 0; box < kBoxes; ++box) {
                score_max = std::max(score_max, fp32_scores[box]);
            }
            EXPECT_NEAR(0.7751F, score_max, 2e-3F);
            EXPECT_LE(score_max, 1.0F);
            float box_gap = 0.0F;
            float box_mag = 0.0F;
            for (std::size_t k = 0; k < fp32_boxes.size(); ++k) {
                box_gap = std::max(box_gap, std::fabs(i8_boxes[k] - fp32_boxes[k]));
                box_mag = std::max(box_mag, std::fabs(fp32_boxes[k]));
            }
            float score_gap = 0.0F;
            for (std::uint32_t k = 0; k < kBoxes; ++k) {
                score_gap = std::max(score_gap, std::fabs(i8_scores[k] - fp32_scores[k]));
            }
            std::size_t fp32_above = 0;
            std::size_t i8_above = 0;
            for (std::uint32_t k = 0; k < kBoxes; ++k) {
                fp32_above += fp32_scores[k] >= kScore ? 1U : 0U;
                i8_above += i8_scores[k] >= kScore ? 1U : 0U;
            }
            const infrb::I8Slot& sslot = int8.slots[scores_i8];
            std::cout << "[nms32] boxes max|fp32| " << box_mag << " gap " << box_gap << " | scores gap " << score_gap
                      << " | above threshold fp32 " << fp32_above << " int8 " << i8_above << "\n";
            std::cout << "[nms32] scores slot " << sslot.name << " dims " << sslot.dims[0] << "x" << sslot.dims[1]
                      << "x" << sslot.dims[2] << "x" << sslot.dims[3] << " scale " << sslot.scale << " zp "
                      << sslot.zero_point << " offset " << offsets[scores_i8] << " bytes "
                      << static_cast<int>(static_cast<std::int8_t>(i8_arena[offsets[scores_i8]])) << ","
                      << static_cast<int>(static_cast<std::int8_t>(i8_arena[offsets[scores_i8] + 1])) << ","
                      << static_cast<int>(static_cast<std::int8_t>(i8_arena[offsets[scores_i8] + 2]))
                      << " | fp32 first " << fp32_scores[0] << "," << fp32_scores[1] << "\n";
        }

        std::size_t common = 0U;
        for (const std::int32_t index : i8_selected) {
            if (std::find(fp32_selected.begin(), fp32_selected.end(), index) != fp32_selected.end()) {
                ++common;
            }
        }
        same_sets += (fp32_selected == i8_selected) ? 1U : 0U;
        total_selected += fp32_selected.size();
        total_common += common;
    }

    /* The criterion, and where it comes from.
     *
     * Equality was never the bar: the reference implementation gets identical 0/32 on the same 32
     * inputs with the same NMS parameters, because the 0.68 threshold turns a 1e-2 quantisation
     * difference into membership churn (G-353). What the reference **does** reach is an overlap of
     * 481/514 = 93.6%, and that is the number this asserts against -- it was measured on an
     * implementation nobody here wrote, before ours was anywhere near it.
     *
     * Measured here: **509/530 = 96.0%**. The three things that had to be true first were that the
     * blob carries the same network (ten activations were being dropped, G-359), that a bias lives in
     * the accumulator domain (G-363), and that the class head's probabilities get a step sized for
     * [0, 1] rather than for its logits (G-365/G-366). The last one alone was worth 11 points.
     *
     * 判据，以及它的来历。
     *
     * 「完全一致」从来不是判据：参考实现在同样 32 张、同样 NMS 参数下也是 identical 0/32，因为 0.68 的
     * 阈值把 1e-2 的量化差放大成成员进出（G-353）。参考**能**达到的是重叠 481/514 = 93.6%，这条用例
     * 断言的就是它——那个数是在一个不是我们写的实现上量的，量的时候我们离它还很远。
     *
     * 这里的实测：**509/530 = 96.0%**。在此之前必须成立的三件事：blob 携带的是同一张网络（十个激活
     * 曾被丢掉，G-359）、偏置活在累加器域（G-363）、分类头的概率拿到按 [0, 1] 而不是按逻辑值定的步长
     * （G-365/G-366）。仅最后一条就值 11 个点。 */
    ASSERT_GT(total_selected, 0U) << "neither side selected anything; the threshold is wrong, not the model";
    const double overlap =
        static_cast<double>(total_common) / static_cast<double>(total_selected);
    std::cout << "[nms32] overlap " << total_common << "/" << total_selected << " = " << (100.0 * overlap)
              << "%" << std::endl;
    EXPECT_GE(overlap, 0.936) << "the reference implementation reaches 93.6% on these inputs";
}

/* Where does int8 first diverge from fp32? One input, slot by slot, in blob order -- the classic
 * "first divergence" measurement, and the only way to tell a systematic offset (every box moves)
 * from a local one (the DFL head alone).
 *
 * It prints rather than asserts: this is a diagnostic, and the number it produces is the input to
 * the next decision, not a criterion.
 *
 * int8 从哪个槽开始与 fp32 分道扬镳？一张输入、按 blob 顺序逐槽比较——经典的「首个分歧」测量，也是
 * 分辨「系统性偏移」与「局部问题」的唯一办法。它只打印不断言：这是诊断，产出的数字是下一步决策的输入。
 */
TEST(GraphBlobI8, ReportsTheFirstSlotWhereInt8DivergesFromFp32) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/detector";
    const auto fp32_bytes = read_bytes(dir + "/detector.blob");
    const auto int8_bytes = read_bytes(dir + "/detector_i8.blob");
    const auto image_bytes = read_bytes(dir + "/image.f32");
    ASSERT_FALSE(fp32_bytes.empty());
    ASSERT_FALSE(int8_bytes.empty());

    infrb::Blob fp32{};
    std::string err;
    ASSERT_TRUE(infrb::parse(fp32_bytes, &fp32, &err)) << err;
    infrb::I8Blob int8{};
    ASSERT_TRUE(infrb::detail::parse_i8(int8_bytes, &int8, &err)) << err;
    /* The emitter **may append** slots: a bounded activation that no shared operator welds can be
     * split into its own node, and that node writes a slot of its own with a step sized on the range
     * the curve produces (G-365). What it may not do is reorder or drop one -- the comparison below
     * pairs slots by index, so the fp32 order has to be a prefix of the int8 order.
     *
     * 发射器**可以追加**槽：不参与共享算子的有界激活可以被拆成自己的节点，而那个节点写一个自己的槽，
     * 步长按曲线产出的范围定（G-365）。它不能做的是重排或丢槽——下面的比较按下标配对，所以 fp32 的
     * 顺序必须是 int8 顺序的前缀。 */
    ASSERT_GE(int8.slots.size(), fp32.slots.size());
    for (std::size_t index = 0; index < fp32.slots.size(); ++index) {
        ASSERT_EQ(fp32.slots[index].name, int8.slots[index].name) << "slot " << index << " moved";
    }

    const std::size_t count = 1U * 32U * 32U * 3U;
    const std::vector<float> image = infrb::detector_image_nhwc(image_bytes);
    ASSERT_EQ(count, image.size());

    std::vector<float> fp32_arena(static_cast<std::size_t>(fp32.arena_floats), 0.0F);
    std::memcpy(infrb::detail::slot_data(fp32, fp32_arena.data(), infrb::input_slot(fp32)), image.data(),
                count * sizeof(float));
    alignas(8) std::uint8_t ws_a[65536] = {};
    infr_workspace ws_fp32{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws_fp32, ws_a, sizeof(ws_a)));
    ASSERT_TRUE(infrb::run(fp32, fp32_arena.data(), fp32_arena.size(), &ws_fp32, &err)) << err;

    std::uint32_t input_slot = 0xFFFFFFFFU;
    for (const infrb::I8Node& node : int8.nodes) {
        if (node.op == infrb::kOpInput) {
            input_slot = node.out_slot;
        }
    }
    ASSERT_NE(0xFFFFFFFFU, input_slot);
    const float input_scale = int8.slots[input_slot].scale;
    std::vector<std::int8_t> quantised(count, 0);
    for (std::size_t i = 0; i < count; ++i) {
        const float value = std::nearbyint(image[i] / input_scale);
        quantised[i] = static_cast<std::int8_t>(std::max(-127.0F, std::min(127.0F, value)));
    }
    std::vector<unsigned char> i8_arena(1U << 18, 0);
    alignas(8) std::uint8_t ws_b[262144] = {};
    infr_workspace ws_i8{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws_i8, ws_b, sizeof(ws_b)));
    std::vector<std::int8_t> i8_out(1024U, 0);
    std::vector<std::size_t> offsets;
    ASSERT_TRUE(infrb::run_i8(int8_bytes, quantised.data(), quantised.size(), i8_out.data(), i8_out.size(),
                              &i8_arena, &ws_i8, &err, &offsets))
        << err;

    struct row {
        std::size_t index;
        std::string name;
        float magnitude;
        float worst;
        float relative;
        float scale;
        std::size_t worst_at;
        float worst_fp32;
        float worst_int8;
    };
    std::vector<row> rows;
    /* A caveat that has to be written down: the fp32 reader's arena **reuses** buffers by liveness,
     * so after the run only the last-written slots still hold their values. Comparing every slot
     * afterwards therefore reports the same bytes under different names -- which is exactly what the
     * first version of this diagnostic did, and why several slots all showed the same 17.0572.
     * The trustworthy part of the report is the **tail**: the slots whose values survive.
     *
     * 必须写下来的一个前提：fp32 读取器的 arena 按存活期**复用**缓冲区，所以跑完之后只有最后写过的槽还留着
     * 值。事后逐槽比较因此会把同一批字节报成不同名字——本诊断的第一版正是这样，于是好几个槽都显示同一个
     * 17.0572。报告里可信的部分是**尾部**：那些值确实还在的槽。
     */
    std::size_t reported = 0U;
    for (std::size_t index = 0; index < fp32.slots.size() && reported < 12U; ++index) {
        const infrb::Slot& a = fp32.slots[index];
        const infrb::I8Slot& b = int8.slots[index];
        if (a.byte_len != 0 || b.byte_len != 0) {
            continue; /* constants are inputs to the comparison, not its subjects */
        }
        std::size_t elements = 1U;
        for (std::uint32_t axis = 0; axis < a.rank; ++axis) {
            elements *= a.dims[axis];
        }
        if (elements == 0U) {
            continue;
        }
        /* Snapshot, not a post-hoc read: see `run_prefix_to`'s comment. The first version of this
         * report read the arena after the whole graph had run and therefore compared the int8 slot
         * against whatever the planner had since put in that buffer -- the `image` slot itself
         * "measured" 17.06, which is the DFL stack's range.
         *
         * 取快照而不是事后读：见 `run_prefix_to` 的注释。本报告的第一版在整图跑完后读 arena，
         * 于是把 int8 槽和 planner 后来放进那块缓冲区的数据相比——`image` 槽自己都"量到" 17.06，
         * 那是 DFL 堆叠的量程。 */
        std::vector<float> live;
        if (!infrb::detail::run_prefix_to(fp32, a.name, image, &live, &err) || live.size() != elements) {
            continue;
        }
        const float* left = live.data();
        /* The graph input is not in the int8 arena -- the reader hands the caller's buffer straight
         * to the first node -- so its bytes are `quantised`, and any *other* slot without an offset
         * would be a bug rather than a special case.
         *
         * 图输入不在 int8 arena 里（读取器把调用方的缓冲区直接交给第一个节点），它的字节就是
         * `quantised`；而**别的**槽如果也没有偏移，那是缺陷而不是特例。 */
        const std::int8_t* right = nullptr;
        if (offsets[index] == infrb::kNotInArena) {
            EXPECT_EQ(static_cast<std::size_t>(input_slot), index)
                << "only the graph input may live outside the arena";
            right = quantised.data();
        } else {
            right = reinterpret_cast<const std::int8_t*>(i8_arena.data() + offsets[index]);
        }
        float worst = 0.0F;
        float magnitude = 0.0F;
        std::size_t worst_at = 0U;
        for (std::size_t k = 0; k < elements; ++k) {
            const float dequantised = (static_cast<float>(right[k]) - static_cast<float>(b.zero_point)) * b.scale;
            const float here = std::fabs(dequantised - left[k]);
            if (here > worst) {
                worst = here;
                worst_at = k;
            }
            magnitude = std::max(magnitude, std::fabs(left[k]));
        }
        const float worst_int8 =
            (static_cast<float>(right[worst_at]) - static_cast<float>(b.zero_point)) * b.scale;
        const float relative = magnitude > 0.0F ? (worst / magnitude) : 0.0F;
        if (static_cast<std::size_t>(index) == input_slot) {
            /* The input is the one slot whose error is **derivable**: quantise and dequantise with
             * the same step, and `round` bounds the error by half a step. So this is an assertion
             * rather than a row in the report -- it is what proves the offset bookkeeping is
             * right, because before `kNotInArena` the "input" row was compared against the first
             * convolution's bytes and disagreed by a sign (G-360).
             *
             * 输入是唯一一个误差**可以推导**的槽：同一步长量化再反量化，`round` 把误差限制在半个
             * 步长内。所以这是一条断言而不是报告里的一行——它证明的就是偏移记账是对的：在
             * `kNotInArena` 之前，「输入」那一行比的是第一个卷积的字节，差了一个符号（G-360）。 */
            EXPECT_LE(worst, (0.5F * b.scale) + 1e-6F)
                << "the input must round-trip within half a quantisation step";
        }
        rows.push_back(row{index, a.name, magnitude, worst, relative, b.scale, worst_at, left[worst_at],
                          worst_int8});
        ++reported;
    }
    std::sort(rows.begin(), rows.end(), [](const row& lhs, const row& rhs) { return lhs.relative > rhs.relative; });
    for (std::size_t i = 0; i < rows.size() && i < 12U; ++i) {
        std::cout << "[divergence] slot " << rows[i].index << " " << rows[i].name << " max|fp32| "
                  << rows[i].magnitude << " worst abs " << rows[i].worst << " relative " << rows[i].relative
                  << " scale " << rows[i].scale << " at " << rows[i].worst_at << " fp32 " << rows[i].worst_fp32
                  << " int8 " << rows[i].worst_int8 << "\n";
    }
    /* Skipped, not passed: this reports a measurement. The numbers it printed on its first run were
     * what found the input-calibration bug, and the same numbers now say the *activation scales* are
     * ~4000x too small -- the fp32 blob reaches 17.06 where the int8 slot's scale only represents
     * 0.0039, so every value saturates. That points at the name mapping between ONNX tensors and
     * blob slots, which is the next thing to check rather than the next thing to work around.
     *
     * 跳过而不是通过：它报告的是一次测量。它第一次跑出的数字找出了输入标定的缺陷，而现在同一批数字
     * 说明**激活 scale** 小了约 4000 倍——fp32 blob 在这里到 17.06，而 int8 槽的 scale 只能表示
     * 0.0039，于是每个值都饱和。那指向 ONNX 张量名与 blob 槽名之间的映射，那是下一件要查的事。 */
    /* Skipped, not passed: this reports a measurement, and the measurement now has an open question
     * of its own. The offset bookkeeping is settled now (the input is not in the arena at all, and
     * `kNotInArena` says so, with a half-step round-trip assertion guarding it -- G-360), so the
     * rows below are attributable; what is still not a *criterion* is how large they are allowed to
     * be, because the int8 blob has no activations at all (G-359).
     *
     * 跳过而不是通过：它报告的是一次测量。偏移记账已经settled（输入根本不在 arena 里，`kNotInArena`
     * 明说这一点，并有半步往返断言守着——G-360），所以下面各行可以归因；仍然不能成为**判据**的是
     * 它们允许多大，因为 int8 blob 一个激活都没有（G-359）。 */
    GTEST_SKIP() << "diagnostic: see the [divergence] lines";
}
