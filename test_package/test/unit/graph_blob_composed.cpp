// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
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
 * @brief [en] `k5_composed`: the composed operators, each driven by its own blob's node table.
 * @brief [zh] `k5_composed`：组合算子，各自由自己的 blob 节点表驱动。
 * @note [en] The criterion differs per operator, and that difference is the point. `transpose`,
 *            `concat` and `resize` only move elements, so their result has exactly one correct
 *            bit pattern and the comparison is bitwise. `softmax` and `layer_norm` compute in
 *            `float` while the generator's expectation is in `double`, so those two are compared
 *            with a window -- a window on a copy would hide an index error, and bitwise on an
 *            exponential would fail for a reason that has nothing to do with the graph.
 * @note [zh] 判据按算子分，而这个差别才是重点。`transpose`/`concat`/`resize` 只搬元素，结果只有唯一
 *            正确的位模式，所以逐位比较；`softmax`/`layer_norm` 用 `float` 计算而生成器的期望是
 *            `double`，这两者用窗口比较——给复制类算子留窗口会盖住下标错误，而对指数做逐位比较会因为
 *            与图无关的理由失败。
 * @since 0.1.0
 */

namespace {

std::vector<unsigned char> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

struct Case {
    const char* name;
    bool bitwise; /* true: pure element movement; false: float arithmetic against a double model */
};

const Case kCases[] = {
    {"transpose", true},
    {"concat", true},
    {"resize", true},
    {"softmax", false},
    {"layer_norm", false},
    /* B1/B2's new op codes. `sub`, `maximum` and `minimum` are exact float operations, so their
     * expectation has exactly one correct bit pattern; `div` rounds, so it takes the window.
     *
     * B1/B2 的新算子码。`sub`、`maximum`、`minimum` 是精确浮点运算，期望值只有唯一正确的位模式；
     * `div` 有舍入，所以走窗口。 */
    {"sub", true},
    {"maximum", true},
    {"minimum", true},
    {"div", false},
    {"pad", true},
};

std::string case_dir(const char* name) { return std::string(RESOURCES_PATH) + "/kat/k5_composed/" + name; }

} // namespace

TEST(GraphBlobComposed, EveryOperatorReproducesItsReference) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    for (const Case& item : kCases) {
        SCOPED_TRACE(item.name);
        infrb::Blob blob;
        std::string err;
        ASSERT_TRUE(infrb::parse(read_file(case_dir(item.name) + "/model.blob"), &blob, &err)) << err;

        const auto input_bytes = read_file(case_dir(item.name) + "/input.bin");
        const auto expect_bytes = read_file(case_dir(item.name) + "/expect_fp32.bin");
        const auto& input_slot = blob.slots[infrb::input_slot(blob)];
        const auto& output_slot = blob.slots[infrb::output_slot(blob)];
        /* Count over the slot's own rank, not a fixed four: these fixtures are rank 3, and the k2
         * idiom (multiply dims[0..2] and dims[3]) reads them as zero-length.
         *
         * 按槽位自己的秩来数，而不是写死四维：本组夹具是秩 3，而 k2 那套写法（乘 dims[0..2] 再乘
         * dims[3]）在它们身上等于零长度。 */
        std::size_t input_elems = 1U;
        for (std::uint32_t axis = 0U; axis < input_slot.rank; ++axis) {
            input_elems *= input_slot.dims[axis];
        }
        ASSERT_EQ(input_bytes.size(), input_elems * sizeof(float));

        std::vector<float> arena(blob.arena_floats, 0.0F);
        std::memcpy(arena.data() + input_slot.arena, input_bytes.data(), input_bytes.size());

        alignas(8) std::uint8_t workspace_bytes[4096] = {};
        infr_workspace workspace{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
        ASSERT_TRUE(infrb::run(blob, arena.data(), arena.size(), &workspace, &err)) << err;
        EXPECT_EQ(0U, infr_workspace_used(&workspace)) << item.name << ": workspace did not come back empty";

        const auto* out = arena.data() + output_slot.arena;
        const auto count = expect_bytes.size() / sizeof(float);
        for (std::size_t i = 0; i < count; ++i) {
            float expected = 0.0F;
            std::memcpy(&expected, expect_bytes.data() + (i * sizeof(float)), sizeof(float));
            if (item.bitwise) {
                EXPECT_EQ(0, std::memcmp(&expected, &out[i], sizeof(float))) << "element " << i;
            } else {
                EXPECT_NEAR(static_cast<double>(expected), static_cast<double>(out[i]), 1e-6) << "element " << i;
            }
        }
    }
}
