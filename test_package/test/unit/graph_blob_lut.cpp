// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_blob_lut.cpp
 *
 * @brief [en] A committed `.infr` blob names `lut`, the **product** decoder and executor run it, and
 * the answer matches the table the fixture was generated from.
 * @brief [zh] 一份已提交的 `.infr` blob 点名 `lut`，由**产品**解码器与执行器跑通，答案与生成夹具的那张
 * 表相符。
 * @note [en] Why a blob fixture on top of `graph_lut.cpp`: that test builds the node through the C
 * API, so it proves the kernel and the node table but says nothing about the route a customer
 * actually has -- a file. This one goes through `infr_blob_graph_open`, the runtime structs and
 * `infr_graph_forward`, which is the same route `graph_blob_leaky_relu.cpp` pins for P1-5, and it
 * is the one the test-side interpreter is *not* on.
 * @note [zh] 为什么在 `graph_lut.cpp` 之外还要一份 blob 夹具：那个用例经 C API 造节点，证明的是内核与
 * 节点表，却对客户真正拥有的那条路——一个文件——什么都没说。这一份走
 * `infr_blob_graph_open`、运行期结构与 `infr_graph_forward`，与 `graph_blob_leaky_relu.cpp`
 * 为 P1-5 钉住的是同一条路，也正是测试侧解释器**不**在的那条路。
 * @note [en] The op code and the node are two claims and this file checks both: the decoded node's
 * `op` string (the runtime decoder's table) and the numbers (the kernel's). A reader that knew the
 * name and silently dropped the node would return `y` untouched; a kernel that read the table with
 * a signed index would agree on half the domain -- the fixture covers all 256 values, so neither
 * survives.
 * @note [zh] op 码与节点是两条主张，本文件两条都查：解出节点的 `op` 字符串（运行时解码表）与数字
 * （内核）。知道名字却悄悄丢掉节点的读取器会原样返回 `y`；按有符号下标读表的内核会在一半定义域上
 * 相符——夹具覆盖全部 256 个值，所以两种都活不下来。
 * @since 0.1.0
 */

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/lut_blob"; }

} // namespace

TEST(GraphBlobLut, RunsTheNodeNamedInTheBlobAndMatchesTheCommittedTable) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/model.blob");
    const std::vector<unsigned char> input_bytes = read_bytes(fixture_dir() + "/input.i8");
    const std::vector<unsigned char> expect_bytes = read_bytes(fixture_dir() + "/expect.i8");
    ASSERT_FALSE(bytes.empty());
    ASSERT_EQ(input_bytes.size(), expect_bytes.size());

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    ASSERT_EQ(3U, blob.node_count);

    /* Reachability first, by name: this is the clause that a decoder without op code 34 fails.
     *
     * 先断言可达性、按名字：解码器若没有 34 号 op 码，就是这一条为红。 */
    infr_blob_node record{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 1U, &record));
    ASSERT_NE(nullptr, record.op);
    EXPECT_STREQ("lut", record.op);
    EXPECT_EQ(2U, record.input_count) << "the table must be the second operand";

    std::vector<infr_graph_slot> slots(blob.slot_count);
    std::vector<infr_graph_node> nodes(blob.node_count);
    const uint32_t refs_needed = infr_blob_graph_ref_capacity(&blob);
    ASSERT_GT(refs_needed, 0U);
    std::vector<uint32_t> refs(refs_needed);
    ASSERT_EQ(INFR_OK, infr_blob_graph_to_runtime(&blob, slots.data(), nodes.data(), refs.data(), refs_needed));

    std::vector<unsigned char> workspace_bytes(4096U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    /* The table is a **constant slot**: it carries bytes and the persistent flag, so the graph needs
     * the state leg for it and `infr_blob_graph_constants` is what fills it.
     *
     * 表是**常量槽**：它带字节和持久标志，所以图需要为它准备持久腿，而 `infr_blob_graph_constants`
     * 就是填充它的那一步。 */
    std::vector<unsigned char> state_bytes(4096U, 0U);
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), blob.slot_count, nodes.data(),
                                       blob.node_count, &workspace, nullptr, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));
    EXPECT_EQ(1, infr_blob_graph_constants(&blob, &graph)) << "exactly the table slot carries bytes";

    uint32_t x_index = 0U;
    uint32_t y_index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&blob, "x", &x_index));
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&blob, "y", &y_index));
    void* x = infr_graph_slot_data(&graph, x_index);
    ASSERT_NE(nullptr, x);
    std::memcpy(x, input_bytes.data(), input_bytes.size());

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const std::int8_t*>(infr_graph_slot_data(&graph, y_index));
    ASSERT_NE(nullptr, y);
    /* Bitwise over every byte of the domain: an int8 answer either is the table's byte or it is not,
     * so there is no tolerance to pick.
     *
     * 定义域的每个字节都逐位比较：int8 的答案要么就是表里那个字节、要么不是，没有容差可选。 */
    EXPECT_EQ(0, std::memcmp(y, expect_bytes.data(), expect_bytes.size()));
}

TEST(GraphBlobLut, TheFixtureShipsTheTableSoTheGraphHasItWithoutTheCaller) {
    /* The table arrives **in the blob**, which is the point of a lookup table: the caller passes an
     * activation and nothing else. Asserting it here keeps a future fixture from moving the table
     * into the test, where it would prove the kernel but not the delivery.
     *
     * 表**在 blob 里**，这正是查表的要点：调用方只传激活、别的什么都不传。在这里断言它，是为了
     * 防止将来的夹具把表挪进测试里——那样证明的是内核，而不是交付。
     *
     * 一个字节都不带输入、也不填 `x` 的图必须仍然能 `init`：表在文件里。 */
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/model.blob");
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));

    uint32_t table_index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&blob, "table", &table_index));
    infr_blob_slot slot{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot(&blob, table_index, &slot));
    EXPECT_EQ(1U, slot.rank);
    EXPECT_EQ(256U, slot.dims[0]);
    EXPECT_EQ(256U, slot.byte_len) << "the table is delivered by the file, not by the caller";
    EXPECT_NE(nullptr, slot.payload);
    EXPECT_NE(0U, slot.flags) << "a constant slot keeps its bytes on the persist leg";
}
