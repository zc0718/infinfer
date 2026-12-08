// A **whole segmentation tail** imported from a torch export, run end to end.
//
// Why this exists next to `kat/seg_head`. That fixture is hand-built and covers Conv/ConvTranspose/
// Conv -- the prototype branch. This one is a real `torch.onnx.export` of the structure a segmentation
// head actually ends with, so it also carries the pieces that only a real exporter produces: a
// `Constant` node holding a shape, a `ReduceMean` with `keepdims=0`, a `Gemm` feeding a rank-changing
// `Reshape`, and the mask product on top of it. The tail is only "supported" if **all** of it runs.
//
// 为什么它和 `kat/seg_head` 并存。那一份是手搭的，覆盖 Conv/ConvTranspose/Conv——原型分支。这一份是
// 一份**真的 `torch.onnx.export`**，所以它还带着只有真导出器才会产出的东西：装形状的 `Constant` 节点、
// `keepdims=0` 的 `ReduceMean`、喂给改秩 `Reshape` 的 `Gemm`，以及压在上面的 mask 乘积。只有当**整条**
// 尾巴都跑起来，它才算"被支持"。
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

constexpr const char* kFixture = "/kat/seg_mask";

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

TEST(GraphBlobSegMask, RunsTheWholeImportedTailIncludingTheMaskProduct) {
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const auto blob_bytes = read_bytes(dir + "/model.blob");
    const auto input = read_floats(dir + "/input.f32");
    const auto expect_masks = read_floats(dir + "/expect_masks.f32");
    const auto expect_protos = read_floats(dir + "/expect_protos.f32");
    ASSERT_FALSE(blob_bytes.empty());

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;

    /* The operators, **by name**: a reader that dropped the mask product would still run the
     * prototype branch and still produce one right answer, which is exactly the failure a count alone
     * cannot see.
     *
     * 算子按**名字**断言：一个丢掉了 mask 乘积的读取器照样会跑原型分支、照样给出一个正确的答案，
     * 而这正是"只数个数"看不见的失败。 */
    std::vector<std::uint8_t> ops;
    for (const auto& node : blob.nodes) {
        ops.push_back(node.op);
    }
    /* The sequence is the model's, with the two nodes an import does not need to keep: the
     * `(0, 2, 3, 1)` transpose is the model *declaring* the layout the runtime already stores, so
     * it is an identity, and the `(1, 0)` transpose feeding the product is the product's own
     * `transpose_b` flag. What is left is the tail itself -- three convolutions, the pool, the
     * coefficient matrix, and one product that no `fc` can express.
     *
     * 这个顺序就是模型的顺序，只去掉了导入不必保留的两个节点：`(0, 2, 3, 1)` 那个转置是模型在
     * **声明**运行期本来就存着的布局，所以它是恒等；喂给乘积的那个 `(1, 0)` 转置就是乘积自己的
     * `transpose_b` 标志。剩下的是尾巴本身——三个卷积、一次池化、一张系数矩阵，和一个 `fc`
     * 表达不了的乘积。 */
    const std::vector<std::uint8_t> expected_ops = {infrb::kOpInput,    infrb::kOpConv2d,
                                                    infrb::kOpTransposeConv, infrb::kOpConv2d,
                                                    infrb::kOpMeanHw,   infrb::kOpFc,
                                                    infrb::kOpMatmul,   infrb::kOpOutput};
    ASSERT_EQ(expected_ops.size(), ops.size());
    for (std::size_t i = 0; i < expected_ops.size(); ++i) {
        EXPECT_EQ(expected_ops[i], ops[i]) << "node " << i;
    }
    /* `(m, k, n, transpose_b)` -- and `transpose_b` is 1 because the model's `@ protos.view(...).t()`
     * has its 2-D transpose folded into the product rather than emitted as a node.
     *
     * `(m, k, n, transpose_b)`——`transpose_b` 为 1，因为模型里 `@ protos.view(...).t()` 的那个 2 维
     * 转置被折进了乘积，而不是单独发一个节点。 */
    EXPECT_EQ(4U, blob.nodes[6].p[0]);
    EXPECT_EQ(8U, blob.nodes[6].p[1]);
    EXPECT_EQ(256U, blob.nodes[6].p[2]);
    EXPECT_EQ(1U, blob.nodes[6].p[3]);

    /* Two declared answers, in the model's own order: the masks first, the prototypes second.
     *
     * 两个被声明的答案，顺序就是模型自己的顺序：先 masks、后 protos。 */
    const std::vector<std::uint32_t> declared = infrb::output_slots(blob);
    ASSERT_EQ(2U, declared.size());
    EXPECT_EQ(expect_masks.size(), infrb::detail::slot_floats(blob.slots[declared[0]]));
    EXPECT_EQ(expect_protos.size(), infrb::detail::slot_floats(blob.slots[declared[1]]));

    std::vector<float> arena(blob.arena_floats, 0.0F);
    const auto& x_slot = blob.slots[infrb::input_slot(blob)];
    ASSERT_EQ(input.size(), infrb::detail::slot_floats(x_slot));
    std::memcpy(arena.data() + x_slot.arena, input.data(), input.size() * sizeof(float));

    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;

    /* The prototypes are compared with equality: the fixture's weights and input are dyadic
     * rationals, so the convolution chain is exact in fp32 and any difference would name an
     * operator rather than a rounding.
     *
     * The masks get one ulp of room, and the reason is a property of the *summation*, not of the
     * operator: a mask row is an 8-term dot product, and the reference adds those terms in its own
     * order. The fixture's committed values and the `fc` kernel therefore differ in the last bit of
     * some elements while agreeing on the arithmetic -- asserting equality here would be asserting
     * an accumulation order, which is not what this test is about. The bound is far below the
     * distance any wrong operator produces (the missing layout declaration moved these values by
     * 2.9 in the first element alone).
     *
     * 原型用相等比较：夹具的权重与输入都是二进分数，所以那条卷积链在 fp32 里是精确的，任何差异都
     * 指向某个算子而不是舍入。
     *
     * masks 留了一个 ulp 的余量，理由属于**求和**而不是算子：一行 mask 是 8 项点积，参考实现按它
     * 自己的顺序相加。于是夹具里的值与 `fc` 核在部分元素的最后一位上不同，而算术是一致的——在这里
     * 断言相等，等于断言一种累加顺序，那不是这个测试要说的事。这个界限远小于任何错误算子造成的距离
     * （漏掉那次布局声明时，仅第一个元素就差了 2.9）。 */
    const float* masks = arena.data() + blob.slots[declared[0]].arena;
    for (std::size_t i = 0; i < expect_masks.size(); ++i) {
        EXPECT_NEAR(expect_masks[i], masks[i], 1.0e-5F) << "mask element " << i;
    }
    const float* protos = arena.data() + blob.slots[declared[1]].arena;
    for (std::size_t i = 0; i < expect_protos.size(); ++i) {
        EXPECT_EQ(expect_protos[i], protos[i]) << "prototype element " << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}
