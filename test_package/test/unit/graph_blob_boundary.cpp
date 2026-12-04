// The boundary pair through a **blob**: the codes reach a reader, and the reader sizes one f32 slot
// inside an int8 graph.
//
// The library-side contract (`GraphBoundary.*`) proved that `infr_graph` accepts a node whose input
// and output dtypes differ. That is not the same as a *model* being able to say it: a blob carries
// numeric op codes, and until now there was no code for either operator, so an importer had no way
// to write one and a reader no way to run one. This test is the second half of ADR-011 -- small on
// purpose, because what it proves is a vocabulary and an arena plan, not arithmetic.
//
// 边界对走**blob**：码到达读取器，且读取器在 int8 图里给一个 f32 槽算对了尺寸。
//
// 库侧契约（`GraphBoundary.*`）证明了 `infr_graph` 接受「输入与输出 dtype 不同」的节点。那不等于
// **模型**能这么说：blob 带的是数字算子码，而此前这两个算子一个码都没有——导入器写不出来，读取器
// 也跑不了。这条用例是 ADR-011 的另一半：故意做小，因为它证明的是"词表 + arena 规划"，不是算术。
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "blob_graph.hpp"

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    EXPECT_NE(nullptr, fp) << path;
    if (fp == nullptr) {
        return {};
    }
    std::vector<unsigned char> bytes;
    unsigned char chunk[4096];
    std::size_t got = 0;
    while ((got = std::fread(chunk, 1, sizeof chunk, fp)) > 0) {
        bytes.insert(bytes.end(), chunk, chunk + got);
    }
    std::fclose(fp);
    return bytes;
}

TEST(GraphBlobBoundary, RunsAnInt8ToFloatToInt8RoundTripTheBlobDeclares) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/mixed_boundary";
    const auto blob_bytes = read_bytes(dir + "/model.blob");
    const auto input = read_bytes(dir + "/input.i8");
    const auto expected = read_bytes(dir + "/expect.i8");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_EQ(4U, input.size());

    infrb::I8Blob parsed{};
    std::string err;
    ASSERT_TRUE(infrb::detail::parse_i8(blob_bytes, &parsed, &err)) << err;
    ASSERT_EQ(3U, parsed.slots.size());
    /* The middle slot is the one no existing int8 chain has ever had: a four-byte slot between
     * one-byte slots.
     * 中间那个槽是现有任何 int8 链都没有过的东西：夹在一字节槽之间的四字节槽。 */
    ASSERT_EQ(2U, parsed.slots[0].dtype) << "the input slot is int8";
    ASSERT_EQ(infrb::kDtypeF32, parsed.slots[1].dtype) << "the middle slot is the four-byte one";
    ASSERT_EQ(2U, parsed.slots[2].dtype) << "the output slot is int8 again";

    std::vector<std::int8_t> got(4, 0);
    /* The arena is planned in **bytes**: 4 + 4x4 + 4 = 24, not 12. Handing it the element count is
     * exactly the mistake the planner change exists to make impossible.
     * arena 按**字节**规划：4 + 4x4 + 4 = 24，而不是 12。给它元素数正是这次规划改动要防的错。 */
    std::vector<unsigned char> arena(24U, 0);
    std::vector<std::size_t> offsets;
    ASSERT_TRUE(infrb::run_i8(blob_bytes, reinterpret_cast<const std::int8_t*>(input.data()),
                              input.size(), got.data(), got.size(), &arena, nullptr, &err, &offsets))
        << err;

    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(static_cast<int>(static_cast<std::int8_t>(expected[i])), static_cast<int>(got[i]))
            << "element " << i;
    }
    EXPECT_EQ(0U, offsets[1] % sizeof(float)) << "the float slot must be four-byte aligned in the plan";
}

TEST(GraphBlobBoundary, RefusesAnArenaThatIsPlannedInElements) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/mixed_boundary";
    const auto blob_bytes = read_bytes(dir + "/model.blob");
    const auto input = read_bytes(dir + "/input.i8");
    ASSERT_FALSE(blob_bytes.empty());

    std::vector<std::int8_t> got(4, 0);
    std::vector<unsigned char> arena(12U, 0); /* the element count -- one byte per element */
    std::string err;
    EXPECT_FALSE(infrb::run_i8(blob_bytes, reinterpret_cast<const std::int8_t*>(input.data()),
                               input.size(), got.data(), got.size(), &arena, nullptr, &err));
    EXPECT_NE(std::string::npos, err.find("arena")) << err;
}

} // namespace
