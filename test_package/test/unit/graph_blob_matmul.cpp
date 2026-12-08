// `matmul` through a **committed blob**, not through a hand-built node table.
//
// The operator's own test (`graph_matmul_node.cpp`) builds the node in C++ and
// proves the arithmetic; this one proves the thing the segmentation head needs
// and the unit test cannot say: that a blob carries the product, that the
// second operand can be a slot with bytes in it, and that the answer lands in
// the slot the graph declares as an output.
//
// `matmul` 走**已提交的 blob**，而不是手搭的节点表。
//
// 算子自己的测试（`graph_matmul_node.cpp`）用 C++
// 搭节点来证明算术；这一份证明的是分割头需要、 而单元测试说不出来的那件事：blob
// 能携带这个乘积、第二操作数可以是一个带字节的槽、答案落在图
// 声明为输出的那个槽里。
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

constexpr const char *kFixture = "/kat/matmul";

std::vector<unsigned char> read_bytes(const std::string &path) {
  std::ifstream stream(path, std::ios::binary);
  EXPECT_TRUE(stream.good()) << "cannot open " << path;
  return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream),
                                    std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const std::string &path) {
  const auto bytes = read_bytes(path);
  std::vector<float> values(bytes.size() / sizeof(float), 0.0F);
  if (!values.empty()) {
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  }
  return values;
}

} // namespace

TEST(GraphBlobMatmul, RunsTheProductInsideTheGraphAndAnswersInTheDeclaredSlot) {
  const std::string dir = std::string(RESOURCES_PATH) + kFixture;
  const auto blob_bytes = read_bytes(dir + "/model.blob");
  const auto input_a = read_floats(dir + "/input_a.f32");
  const auto expect_y = read_floats(dir + "/expect_y.f32");
  ASSERT_FALSE(blob_bytes.empty());

  infrb::Blob blob;
  std::string err;
  ASSERT_TRUE(infrb::parse(blob_bytes, &blob, &err)) << err;

  /* Three nodes and the middle one is the product. Asserted **by name**,
   * because a reader that dropped the `matmul` arm and returned what was
   * already in the slot would still have three nodes and would still produce
   * numbers.
   *
   * 三个节点，中间那个是乘积。断言按**名字**，因为一个丢掉了 `matmul`
   * 分支、直接把槽里已有的 东西返回的读取器同样有三个节点、同样会产出数字。 */
  ASSERT_EQ(3U, blob.nodes.size());
  EXPECT_EQ(infrb::kOpInput, blob.nodes[0].op);
  EXPECT_EQ(infrb::kOpMatmul, blob.nodes[1].op);
  EXPECT_EQ(infrb::kOpOutput, blob.nodes[2].op);

  const std::vector<std::uint32_t> declared = infrb::output_slots(blob);
  ASSERT_EQ(1U, declared.size());
  EXPECT_EQ(expect_y.size(),
            infrb::detail::slot_floats(blob.slots[declared[0]]));

  /* The second operand is a **constant slot**, so its bytes come from the file
   * and not from the caller: the fixture is checking that a product can read a
   * weight that the graph carries.
   *
   * 第二操作数是**常量槽**，所以它的字节来自文件而不是调用方：夹具要检查的正是"乘积可以读一个
   * 图自带的权重"。 */
  const infrb::Slot *a_slot = nullptr;
  const infrb::Slot *b_slot = nullptr;
  for (const auto &candidate : blob.slots) {
    if (candidate.name == "ma") {
      a_slot = &candidate;
    } else if (candidate.name == "mb") {
      b_slot = &candidate;
    }
  }
  ASSERT_NE(nullptr, a_slot);
  ASSERT_NE(nullptr, b_slot);
  EXPECT_EQ(0U, a_slot->byte_len)
      << "the input is a runtime slot: the blob carries no bytes for it";
  EXPECT_NE(0U, b_slot->byte_len)
      << "the second operand is a constant: its bytes are in the file";
  /* The input's **extent** comes from the descriptor, not from `byte_len` -- a
   * runtime slot has no payload, so its size is what its dims say.
   *
   * 输入的长度来自描述符而不是 `byte_len`——运行期槽没有载荷，它的尺寸就是 dims
   * 说的那个。 */
  EXPECT_EQ(input_a.size(), infrb::detail::slot_floats(*a_slot));

  std::vector<float> arena(blob.arena_floats, 0.0F);
  std::memcpy(arena.data() + a_slot->arena, input_a.data(),
              input_a.size() * sizeof(float));

  /* The `[K, N]` layout makes the operator take one transpose, so a workspace
   * of zero bytes must be refused rather than silently reinterpreted as "no
   * transpose needed".
   *
   * `[K, N]`
   * 布局要求算子做一次转置，所以零字节的工作区必须被拒绝，而不是被悄悄理解成"不需要转置"。
   */
  infr_workspace empty{};
  ASSERT_EQ(INFR_OK, infr_workspace_init(&empty, nullptr, 0U));
  std::string short_err;
  EXPECT_FALSE(
      infrb::run(blob, arena.data(), arena.size(), &empty, &short_err));
  EXPECT_FALSE(short_err.empty());

  alignas(8) std::uint8_t workspace_bytes[1024] = {};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes,
                                         sizeof(workspace_bytes)));
  ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err))
      << err;

  const float *y = arena.data() + blob.slots[declared[0]].arena;
  for (std::size_t i = 0; i < expect_y.size(); ++i) {
    EXPECT_EQ(expect_y[i], y[i]) << "element " << i;
  }
  /* Equality, not a tolerance: every number here is an integer product, and a
   * tolerance would let a wrong reduction extent hide behind a small error.
   *
   * 相等而不是容差：这里的每个数都是整数乘积，而容差会让一个错误的归约长度藏在很小的误差后面。
   */
  EXPECT_EQ(0U, infr_workspace_used(&workspace));
}
