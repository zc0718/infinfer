// Conan::ImportStart
#include <gtest/gtest.h>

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
 * @file
 * @brief [en] An int8 transpose convolution through the blob reader: a per-channel filter, an int32
 *            bias, and one requantisation.
 * @brief [zh] int8 转置卷积经 blob 读取器：逐通道滤波器、int32 偏置、一次再量化。
 * @note [en] The expectation is the generator's integer reference, computed from the input's side
 *            before any executor ran, and every scale is one so the requantisation is a copy with a
 *            clamp -- which is why the comparison is byte equality rather than a tolerance.
 * @note [zh] 期望值是生成器那份整数参考——在任何执行器跑起来之前、从输入侧算出来的；所有 scale 都是
 *            一，于是再量化是带截断的复制——这也是比较用逐字节相等而不是容差的原因。
 * @since 0.1.0
 */

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

} // namespace

TEST(GraphBlobTransposeConvI8, RunsAPerChannelQuantisedTransposeConvolution) {
    const std::string dir = std::string(RESOURCES_PATH) + "/kat/transconv_i8";
    const auto blob_bytes = read_bytes(dir + "/model.blob");
    const auto input_bytes = read_bytes(dir + "/input.i8");
    const auto expect_bytes = read_bytes(dir + "/expect.i8");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_EQ(3U * 4U * 2U, input_bytes.size());
    ASSERT_EQ(5U * 7U * 3U, expect_bytes.size());

    /* The blob's version is asserted because an int8 graph is what makes it a v3 record: a v2 blob
     * has no dtype and no quantisation, so an int8 tensor in one would be read as floats.
     *
     * 版本是被断言的，因为正是 int8 图让它成为 v3 记录：v2 blob 没有 dtype 也没有量化，里面的 int8
     * 张量会被当成浮点读。 */
    const std::uint32_t version = static_cast<std::uint32_t>(blob_bytes[8]) |
                                  (static_cast<std::uint32_t>(blob_bytes[9]) << 8) |
                                  (static_cast<std::uint32_t>(blob_bytes[10]) << 16) |
                                  (static_cast<std::uint32_t>(blob_bytes[11]) << 24);
    EXPECT_EQ(3U, version);

    std::vector<unsigned char> arena(512, 0U);
    std::vector<std::int8_t> out(expect_bytes.size(), 0);
    alignas(8) std::uint8_t workspace_bytes[256] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    std::string err;
    ASSERT_TRUE(infrb::run_i8(blob_bytes, reinterpret_cast<const std::int8_t*>(input_bytes.data()),
                              input_bytes.size(), out.data(), out.size(), &arena, &workspace, &err))
        << err;
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
    for (std::size_t i = 0; i < expect_bytes.size(); ++i) {
        EXPECT_EQ(static_cast<int>(static_cast<std::int8_t>(expect_bytes[i])), static_cast<int>(out[i]))
            << "element " << i;
    }
}
