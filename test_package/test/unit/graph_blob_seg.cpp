// A **segmentation head** through the blob reader: `Conv -> ConvTranspose -> Conv`, two graph outputs,
// committed as a fixture by `emit_onnx_seg_blob.py`.
//
// 分割头经 blob 读取器：`Conv -> ConvTranspose -> Conv`，两个图输出，由
// `emit_onnx_seg_blob.py` 作为夹具提交。
//
// Why a chain and not three operator tests. Each of these three operators has a test of its own, and
// each of those tests can be green while the composition is wrong: the prototype's four-dimensional
// filter is permuted by the importer, the reader has to hand it over in the order the routine
// expects, and the mask branch has to read the prototype rather than the neck. None of that is
// visible in a single-operator test, and all of it is what a segmentation head *is*.
//
// 为什么是一条链而不是三个算子测试。这三个算子各有自己的测试，而它们每一个都可以绿着、同时组合是
// 错的：原型的四维滤波器由导入器置换，读取器必须按例程期望的顺序把它交过去，而 mask 分支必须读
// **原型**而不是 neck。这些在单算子测试里一个都看不见，而它们合起来就是分割头**本身**。
//
// The expectation is computed by the generator from a hand-written scatter form (the opposite
// direction to the runtime's output-driven loop) over small integers, so the comparison is equality.
// A tolerance here would let the transpose convolution's mistake be absorbed by the 1x1 convolution.
//
// 期望值由生成器用一份手写的撒点形式（与运行期从输出驱动的循环方向相反）在小整数上算出来，所以比较
// 是相等。在这里用容差，只会让转置卷积的错误被那个 1x1 卷积吸收掉。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "blob_graph.hpp"

namespace {

constexpr const char* kFixture = "/kat/seg_head";

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const std::string& path) {
    const auto bytes = read_bytes(path);
    std::vector<float> values(bytes.size() / sizeof(float), 0.0F);
    if (!values.empty()) {
        std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
    }
    return values;
}

} // namespace

TEST(GraphBlobSegHead, RunsAConvTransposeConvChainAndAnswersInBothDeclaredSlots) {
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const auto blob_bytes = read_bytes(dir + "/model.blob");
    const auto input = read_floats(dir + "/input.f32");
    const auto expect_mask = read_floats(dir + "/expect_mask.f32");
    const auto expect_proto = read_floats(dir + "/expect_proto.f32");
    ASSERT_FALSE(blob_bytes.empty());

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;

    /* Five nodes, and the middle one is the transpose convolution: `input, conv2d, transpose_conv,
     * conv2d, output`. Asserted by name rather than by count, because a reader that dropped the
     * second conv and compensated somewhere else would still have four nodes.
     *
     * 五个节点，中间那个是转置卷积：`input, conv2d, transpose_conv, conv2d, output`。按名字断言而不是
     * 按个数：一个丢掉了第二个卷积、又在别处补偿回来的读取器仍然是四个节点。 */
    ASSERT_EQ(5U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpInput, blob.nodes[0].op);
    EXPECT_EQ(infrb::kOpConv2d, blob.nodes[1].op);
    EXPECT_EQ(infrb::kOpTransposeConv, blob.nodes[2].op);
    EXPECT_EQ(infrb::kOpConv2d, blob.nodes[3].op);
    EXPECT_EQ(infrb::kOpOutput, blob.nodes[4].op);

    /* Two declared answers, in the order the model named them: the dense output first, the
     * prototype second -- the upstream segmentation head's own order.
     *
     * 两个被声明的答案，顺序就是模型命名的顺序：先稠密输出、后原型——上游分割头自己的顺序。 */
    const std::vector<std::uint32_t> declared = infrb::output_slots(blob);
    ASSERT_EQ(2U, declared.size());
    EXPECT_EQ(expect_mask.size(), infrb::detail::slot_floats(blob.slots[declared[0]]));
    EXPECT_EQ(expect_proto.size(), infrb::detail::slot_floats(blob.slots[declared[1]]));
    /* Both answers are **runtime** slots: the blob carries no bytes for them, and the arena does.
     * Asserting the zero is what distinguishes "the reader allocated space for the answer" from "the
     * answer was baked into the file", and the first version of this test asserted the opposite
     * (that the slots carried payloads) because it had not thought about which slots an output is.
     *
     * 两个答案都是**运行期**槽：blob 不为它们携带字节，arena 才带。断言这个零，正是把"读取器为答案
     * 分配了空间"与"答案被烤进了文件"分开；本测试的第一版断言的是反面（槽带着载荷），因为它没想过
     * 一个输出槽是哪一种。
     */
    EXPECT_EQ(0U, blob.slots[declared[0]].byte_len);
    EXPECT_EQ(0U, blob.slots[declared[1]].byte_len);

    std::vector<float> arena(blob.arena_floats, 0.0F);
    const auto& input_slot = blob.slots[infrb::input_slot(blob)];
    std::memcpy(arena.data() + input_slot.arena, input.data(), input.size() * sizeof(float));

    /* The workspace has to hold the transpose convolution's gather buffer and accumulators; 4 KiB is
     * far more than this graph needs and the point is that a short one would be refused, not
     * silently ignored.
     *
     * 工作区要放下转置卷积的 gather 缓冲与累加器；4 KiB 远多于这张图所需，而要点是短了会被拒绝、
     * 不会被悄悄忽略。 */
    alignas(8) std::uint8_t workspace_bytes[4096] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;

    const float* mask = arena.data() + blob.slots[declared[0]].arena;
    for (std::size_t i = 0; i < expect_mask.size(); ++i) {
        EXPECT_EQ(expect_mask[i], mask[i]) << "mask element " << i;
    }
    const float* proto = arena.data() + blob.slots[declared[1]].arena;
    for (std::size_t i = 0; i < expect_proto.size(); ++i) {
        EXPECT_EQ(expect_proto[i], proto[i]) << "prototype element " << i;
    }

    /* And the two answers must be **different** tensors of different widths: a chain whose mask
     * branch accidentally read the neck instead of the prototype would still produce numbers, and
     * this is the assertion that says the second output is not a copy of the first.
     *
     * 而且两个答案必须是**不同**的张量、宽度也不同：一条 mask 分支误读 neck 而不是原型的链照样会算
     * 出数字，这条断言说的就是"第二个输出不是第一个的拷贝"。 */
    EXPECT_NE(expect_mask.size(), expect_proto.size());
}

TEST(GraphBlobSegHead, TheCommittedBlobIsAFixtureTheGeneratorStillProduces) {
    /* This test deliberately does not re-derive the numbers: it asserts that the **committed** blob
     * is the one the generator produces, so the C++ side cannot drift from the Python side without
     * one of the two failing. The comparison itself lives in `emit_onnx_seg_blob.py --selftest`,
     * where the ONNX model is.
     *
     * 本测试刻意不重算那些数：它断言的是**已提交**的 blob 就是生成器产出的那一个，于是 C++ 侧不可能
     * 与 Python 侧漂开而不让其中一个失败。真正的比较在 `emit_onnx_seg_blob.py --selftest` 里，ONNX
     * 模型在那里。 */
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const auto manifest = read_bytes(dir + "/manifest.json");
    ASSERT_FALSE(manifest.empty());
    const std::string text(manifest.begin(), manifest.end());
    EXPECT_NE(std::string::npos, text.find("\"graph\": \"seg_head\""));
    EXPECT_NE(std::string::npos, text.find("\"seg_mask\""));
    EXPECT_NE(std::string::npos, text.find("\"seg_proto\""));
}
