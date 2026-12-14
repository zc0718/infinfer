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
 * @file graph_blob_fc_i4group.cpp
 *
 * @brief [en] A committed `.infr` blob carries **four-bit packed** weights, the product decoder and
 * executor decode them and multiply them against an activation, and the answer matches the
 * fixture's reference within the tolerance the fixture declares.
 * @brief [zh] 一份已提交的 `.infr` blob 携带**四比特打包**权重，由产品解码器与执行器解出并与激活相乘，
 * 答案在夹具自己声明的容差内与参照相符。
 * @note [en] Why this exists on top of `graph_dequantize_i4.cpp`: that test builds the graph through
 * the C API, so it proves the node and the body but says nothing about the packing being **in the
 * file**. This one goes through `infr_blob_graph_open`, the runtime structs and `infr_graph_forward`
 * -- the route a customer has -- and it is the only place where the op word, the quant word and the
 * slot extents are held together by one artefact.
 * @note [zh] 为什么在 `graph_dequantize_i4.cpp` 之外还要这一份：那个用例经 C API 造图，证明的是节点与
 * 实体，却对"打包**在文件里**"什么都没说。这一份走 `infr_blob_graph_open`、运行期结构与
 * `infr_graph_forward`——客户拥有的那条路——而且是 op 词、量化词、槽范围三者被同一件产物扣在一起
 * 的唯一地方。
 * @note [en] The tolerance is **read from the fixture**, not written here: int4 has no bit-exact
 * answer to compare against, so the number that says "close enough" belongs with the bytes that
 * justify it. And the `fc` here has **two** operands, because that is the row's arity -- a bias
 * would make `infr_graph_init` answer `UNSUPPORTED` before any arithmetic, which is how this test
 * found out (the fixture's first version carried one).
 * @note [zh] 容差**从夹具里读**，不写在这里：int4 没有可比的逐位答案，所以"够近"这个数必须和给出它的
 * 那些字节放在一起。这里的 `fc` 是**两个**操作数，因为那一行的元数就是二——带偏置会让
 * `infr_graph_init` 在任何算术之前答 `UNSUPPORTED`，而本用例正是这样发现的（夹具第一版就带着它）。
 * @since 0.1.0
 */

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string read_text(const std::string& path) {
    std::ifstream stream(path);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/fc_i4group"; }

/* One number out of `manifest.json`. The manifest is the fixture's own statement of its terms
 * (shape, group size, offset, tolerance), and reading the two fields this file needs beats adding a
 * JSON dependency to a fixture test.
 *
 * 从 `manifest.json` 里取一个数。manifest 是夹具对自己条款的声明（形状、组大小、偏移、容差），而只取
 * 本文件需要的两个字段，比给一份夹具用例引入 JSON 依赖更合适。 */
double manifest_number(const std::string& text, const std::string& key) {
    const std::string needle = "\"" + key + "\":";
    const std::size_t at = text.find(needle);
    EXPECT_NE(std::string::npos, at) << "manifest has no " << key;
    if (at == std::string::npos) {
        return 0.0;
    }
    return std::stod(text.substr(at + needle.size()));
}

void register_scalar_tier() {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
}

} // namespace

TEST(GraphBlobFcI4Group, DecodesThePackedWeightsAndMultipliesThem) {
    register_scalar_tier();
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/model.blob");
    const std::vector<unsigned char> input_bytes = read_bytes(fixture_dir() + "/input.f32");
    const std::vector<unsigned char> expect_bytes = read_bytes(fixture_dir() + "/expect.f32");
    const std::string manifest = read_text(fixture_dir() + "/manifest.json");
    ASSERT_FALSE(bytes.empty());
    ASSERT_EQ(input_bytes.size(), 128U * 4U) << "128 in-features, f32";
    ASSERT_EQ(expect_bytes.size(), 32U * 4U) << "32 out-features, f32";

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    ASSERT_EQ(4U, blob.node_count);

    /* Reachability by name first: a decoder without op code 35 answers UNSUPPORTED here, before any
     * number is compared.
     *
     * 先按名字断言可达：没有 35 号 op 码的解码器在这里就答 UNSUPPORTED，比任何一个数字都早。 */
    infr_blob_node record{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 1U, &record));
    ASSERT_NE(nullptr, record.op);
    EXPECT_STREQ("dequantize_i4", record.op);
    EXPECT_EQ(2U, record.input_count) << "the scale table must be the second operand";

    std::vector<infr_graph_slot> slots(blob.slot_count);
    std::vector<infr_graph_node> nodes(blob.node_count);
    const uint32_t refs_needed = infr_blob_graph_ref_capacity(&blob);
    ASSERT_GT(refs_needed, 0U);
    std::vector<uint32_t> refs(refs_needed);
    ASSERT_EQ(INFR_OK, infr_blob_graph_to_runtime(&blob, slots.data(), nodes.data(), refs.data(), refs_needed));

    /* The window has to hold the decoded matrix: 32 x 128 floats is 16 KiB, and placing it is the
     * arena's job rather than the caller's.
     *
     * 窗口必须装得下解出来的矩阵：32 x 128 个 float 是 16 KiB，而安排它是 arena 的职责、不是调用方
     * 的。 */
    std::vector<unsigned char> workspace_bytes(48U * 1024U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    std::vector<unsigned char> state_bytes(8U * 1024U, 0U);
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), blob.slot_count, nodes.data(),
                                       blob.node_count, &workspace, nullptr, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));
    EXPECT_EQ(2, infr_blob_graph_constants(&blob, &graph)) << "the packed payload and the scale table carry bytes";

    uint32_t x_index = 0U;
    uint32_t y_index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&blob, "x", &x_index));
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&blob, "y", &y_index));
    void* x = infr_graph_slot_data(&graph, x_index);
    ASSERT_NE(nullptr, x);
    std::memcpy(x, input_bytes.data(), input_bytes.size());

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, y_index));
    ASSERT_NE(nullptr, y);
    const auto* expect = reinterpret_cast<const float*>(expect_bytes.data());
    const double tolerance = manifest_number(manifest, "tolerance_abs");
    ASSERT_GT(tolerance, 0.0) << "the fixture must declare how close is close enough";
    for (uint32_t j = 0U; j < 32U; ++j) {
        EXPECT_NEAR(expect[j], y[j], tolerance) << "output " << j;
    }
}

TEST(GraphBlobFcI4Group, ThePayloadIsPackedAndCarriesItsOwnTerms) {
    /* Three claims about the file itself, each of which a convenient fixture would hide:
     *
     * 1. the payload is **half** the matrix -- 32 x 128 values in 2048 bytes, which is what makes
     *    `init`'s `packed * 2 == n` check true rather than lucky;
     * 2. the record says `PER_GROUP`, so a reader that ignored the quant word would still decode
     *    *something* -- it is this field that says the scales are per group;
     * 3. the weights are the majority of the file, which is the only regime where int4 pays for the
     *    decode it costs (`PLAN-G7-BATCH` §7.7: +24.5% instructions against half the bytes).
     *
     * 关于文件本身的三条主张，每一条都能被一份"顺手"的夹具掩盖：载荷是矩阵的**一半**（32 x 128 个值
     * 装在 2048 B 里），这才让 `init` 的 `packed * 2 == n` 成为事实而不是运气；记录写的是
     * `PER_GROUP`，忽略量化词的读取器仍然能解出**某些东西**，是这个字段说明 scale 是逐组的；权重占
     * 文件的大部分，而这是 int4 唯一赚得回解码代价的工况（`PLAN-G7-BATCH` §7.7：+24.5% 指令换一半
     * 字节）。 */
    register_scalar_tier();
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/model.blob");
    const std::string manifest = read_text(fixture_dir() + "/manifest.json");
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));

    uint32_t packed_index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&blob, "wq", &packed_index));
    infr_blob_slot packed{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot(&blob, packed_index, &packed));
    EXPECT_EQ(static_cast<uint32_t>(INFR_DTYPE_I8), static_cast<uint32_t>(packed.dtype));
    EXPECT_EQ(static_cast<uint32_t>(INFR_QUANT_PER_GROUP), static_cast<uint32_t>(packed.quant_kind));
    EXPECT_EQ(2048U, packed.byte_len) << "two values per byte";
    const double matrix = manifest_number(manifest, "in_features") * manifest_number(manifest, "out_features");
    EXPECT_EQ(2.0 * static_cast<double>(packed.byte_len), matrix)
        << "the extent is the byte count, and the matrix is twice that";

    /* The share is a **measured** number in the manifest and the rule it is checked against is the
     * one the plan priced int4 with -- not a claim this file makes up.
     *
     * 占比是 manifest 里一个**测出来的**数，而它对照的判据正是计划为 int4 定价的那条——不是本文件
     * 自己编的主张。 */
    EXPECT_GE(manifest_number(manifest, "weight_share"), 0.51) << "the fixture must sit in the regime where int4 pays";
}
