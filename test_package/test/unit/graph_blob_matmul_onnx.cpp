// `matmul` imported **from ONNX**, which is the shape the library was asked for: a mask product whose
// prototype operand arrives through a `Reshape` that changes the rank.
//
// `matmul` 从 **ONNX 导入**——这正是当初要它的那个形状：mask 乘积，其原型操作数穿过一个改变秩的
// `Reshape` 到达。
//
// Why this fixture is separate from `kat/matmul`. That one proves the reader can run a product whose
// operands are already rank-2 slots. This one proves the **importer** can produce such a graph: the
// `Reshape` stays an alias on disk (the blob has one slot per tensor), so the geometry travels in the
// node's parameters, and the run has to be told `[2,3] x [3,2]` by the node rather than by the slot.
// Without the geometry the product would read a `[1,1,2,3]` input as a 2x3 matrix and the answer
// would be right by accident -- or not at all.
//
// 为什么这份夹具与 `kat/matmul` 分开。那一份证明读取器能跑一个操作数已是秩 2 槽的乘积；这一份证明
// **导入器**能产出这样的图：`Reshape` 在盘上仍是别名（blob 每个张量一个槽），于是几何放在节点参数里，
// 运行趟必须由**节点**而不是槽告诉它 `[2,3] x [3,2]`。没有这个几何，乘积会把 `[1,1,2,3]` 的输入当
// 2×3 矩阵读，答案要么碰巧对、要么根本不对。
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

constexpr const char* kFixture = "/kat/matmul_onnx";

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

TEST(GraphBlobMatmulOnnx, ImportsAReshapedProductAndComputesItWithTheNodesGeometry) {
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const auto blob_bytes = read_bytes(dir + "/model.blob");
    const auto input = read_floats(dir + "/input_x.f32");
    const auto expect = read_floats(dir + "/expect_y.f32");
    ASSERT_FALSE(blob_bytes.empty());

    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;

    /* The importer's two nodes plus the declarations: the `Reshape` is **not** a node -- it stays an
     * alias on disk -- so the product reads the graph input's bytes directly. That is the fact this
     * assertion pins: if a future change materialises the reshape, this count moves and the comment
     * above is what says whether that was intended.
     *
     * 导入器的两个节点加声明：`Reshape` **不是**节点——它在盘上是别名——所以乘积直接读图输入的字节。
     * 这条断言钉住的正是这件事：若将来有人把 reshape 物化，这个计数会变，而上面那段注释就是判断那是否
     * 有意为之的依据。 */
    ASSERT_EQ(3U, blob.nodes.size());
    EXPECT_EQ(infrb::kOpInput, blob.nodes[0].op);
    EXPECT_EQ(infrb::kOpMatmul, blob.nodes[1].op);
    EXPECT_EQ(infrb::kOpOutput, blob.nodes[2].op);
    /* The geometry travels in the record, four words: `(m, k, n, transpose_b)`.
     *
     * 几何走记录里的四个字：`(m, k, n, transpose_b)`。 */
    EXPECT_EQ(2U, blob.nodes[1].p[0]);
    EXPECT_EQ(3U, blob.nodes[1].p[1]);
    EXPECT_EQ(2U, blob.nodes[1].p[2]);
    EXPECT_EQ(0U, blob.nodes[1].p[3]);

    const std::vector<std::uint32_t> declared = infrb::output_slots(blob);
    ASSERT_EQ(1U, declared.size());

    std::vector<float> arena(blob.arena_floats, 0.0F);
    const auto& x_slot = blob.slots[infrb::input_slot(blob)];
    ASSERT_EQ(input.size(), infrb::detail::slot_floats(x_slot));
    std::memcpy(arena.data() + x_slot.arena, input.data(), input.size() * sizeof(float));

    alignas(8) std::uint8_t workspace_bytes[1024] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;

    const float* y = arena.data() + blob.slots[declared[0]].arena;
    for (std::size_t i = 0; i < expect.size(); ++i) {
        EXPECT_EQ(expect[i], y[i]) << "element " << i;
    }
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}
