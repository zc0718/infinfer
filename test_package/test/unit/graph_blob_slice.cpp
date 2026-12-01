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
 * @ingroup group_runtime
 * @file
 * @brief [en] `k4_slice`: the first composed operator driven by a blob's own node table.
 * @brief [zh] `k4_slice`：第一个由 blob 自己的节点表驱动的组合算子。
 * @note [en] The expectation was produced by list slicing in `emit_k4_slice_blob.py`, not by this
 *            reader and not by the operator, so a shared mistake cannot make both agree. The
 *            second test shrinks the declared output extent by one: the reader must refuse the
 *            blob instead of writing past the slot.
 * @note [zh] 期望值由 `emit_k4_slice_blob.py` 里的列表切片产生，既不是这个读取器、也不是算子算的，
 *            所以共同的错误无法让两边一致。第二个用例把声明的输出长度减一：读取器必须拒绝这份
 *            blob，而不是写穿槽位。
 * @since 0.1.0
 */

namespace {

std::vector<unsigned char> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string k4_dir() { return std::string(RESOURCES_PATH) + "/kat/k4_slice"; }

} // namespace

TEST(GraphBlobSlice, RunsTheNodeTableAndMatchesTheReference) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(read_file(k4_dir() + "/model.blob"), &blob, &err)) << err;

    const auto input_bytes = read_file(k4_dir() + "/input.bin");
    const auto expect_bytes = read_file(k4_dir() + "/expect_fp32.bin");
    const auto& input_slot = blob.slots[infrb::input_slot(blob)];
    const auto& output_slot = blob.slots[infrb::output_slot(blob)];
    ASSERT_EQ(input_bytes.size(),
              static_cast<std::size_t>(input_slot.dims[0] * input_slot.dims[1] * input_slot.dims[2] * 4U));
    ASSERT_EQ(expect_bytes.size(),
              static_cast<std::size_t>(output_slot.dims[0] * output_slot.dims[1] * output_slot.dims[2] * 4U));

    std::vector<float> arena(blob.arena_floats, 0.0F);
    std::memcpy(arena.data() + input_slot.arena, input_bytes.data(), input_bytes.size());

    alignas(8) std::uint8_t workspace_bytes[64] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;

    /* Bitwise, not a tolerance: a slice is a copy, so every element has exactly one correct value. */
    const auto* out = arena.data() + output_slot.arena;
    ASSERT_EQ(0U, expect_bytes.size() % sizeof(float));
    for (std::size_t i = 0; i < expect_bytes.size() / sizeof(float); ++i) {
        float expected = 0.0F;
        std::memcpy(&expected, expect_bytes.data() + (i * sizeof(float)), sizeof(float));
        EXPECT_EQ(0, std::memcmp(&expected, &out[i], sizeof(float))) << "element " << i;
    }
}

TEST(GraphBlobSlice, ADeclaredShapeThatDisagreesIsRejected) {
    /* The slot now claims `[2,2,3]` while the slice produces `[2,2,4]`. A reader that trusted the
     * parameter block would copy 16 elements into a 12-element slot; the shape check is what stands
     * between the format and a buffer overrun.
     *
     * 槽位此刻声称 `[2,2,3]`，而切片产生 `[2,2,4]`。相信参数块的读取器会把 16 个元素复制进 12 个
     * 元素的槽位；挡在格式与越界之间的是那次形状检查。 */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infrb::Blob blob;
    std::string err;
    ASSERT_TRUE(infrb::parse(read_file(k4_dir() + "/model.blob"), &blob, &err)) << err;

    const auto& input_slot = blob.slots[infrb::input_slot(blob)];
    auto& output_slot = blob.slots[infrb::output_slot(blob)];
    ASSERT_EQ(4U, output_slot.dims[2]);
    output_slot.dims[2] = 3U;

    const auto input_bytes = read_file(k4_dir() + "/input.bin");
    std::vector<float> arena(blob.arena_floats, 0.0F);
    std::memcpy(arena.data() + input_slot.arena, input_bytes.data(), input_bytes.size());

    alignas(8) std::uint8_t workspace_bytes[64] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    EXPECT_FALSE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err))
        << "a slot whose dims disagree with the slice geometry was accepted";
    EXPECT_NE(std::string::npos, err.find("disagree")) << err;
}
