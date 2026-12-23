// The public decoder, checked against a blob this repository ships.
//
// `include/infinfer/format/blob_graph.h` exists because the library could execute a graph but could
// not read its own file: the only decoder lived in the QA tree, so a consumer had to vendor test
// infrastructure to open a blob. The point of this test is that the library now answers that
// question **about a file it did not build in the same process** -- `detector/detector.blob` is
// committed, so the reader is being checked against bytes that outlived the writer.
//
// 公开解码器，对着本仓已提交的一个 blob 检查。`blob_graph.h` 存在的原因是"库能执行图、却读不
// 了自己的文件"：唯一的解码器住在 QA 树里，消费者要打开一个 blob 得先搬测试设施。这个测试的要点
// 是——库现在**对着一个不是本进程生成的文件**回答这个问题：`detector/detector.blob` 是提交进来
// 的，读器被检查的是活得比写器更久的字节。
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream),
                                      std::istreambuf_iterator<char>());
}

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/detector"; }

/* The committed file's own numbers, so a decoder that silently reads a shorter prefix, or that
 * mistakes a slot for a node, is caught by an assertion rather than by a later wrong tensor.
 *
 * 已提交文件自己的数字。这样"只读到一半"或"把槽当节点"的解码器会被断言抓住，而不是等到后面某个
 * 张量算错才暴露。 */
constexpr uint32_t kExpectedNodes = 50U;
constexpr uint32_t kExpectedSlots = 65U;

} // namespace

TEST(BlobGraphPublic, OpensTheCommittedContainer) {
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/detector.blob");
    ASSERT_FALSE(bytes.empty());

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    EXPECT_EQ(5U, blob.version);
    EXPECT_EQ(kExpectedNodes, blob.node_count);
    EXPECT_EQ(kExpectedSlots, blob.slot_count);
}

TEST(BlobGraphPublic, EverySlotAndNodeDecodes) {
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/detector.blob");
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));

    /* Walking every record is not busywork: the slot headers are variable length (payload, then an
     * optional per-channel table), so an off-by-one anywhere shifts every later record and the
     * last one lands past the end of the section. This loop is what turns that into a failure
     * here rather than a wrong number somewhere else.
     *
     * 逐条走完不是凑数：槽头是变长的（载荷之后可能还有逐通道表），任何一处差一都会让后面每条记录
     * 错位，最后一条落到段外。这个循环把那种情况变成这里的失败，而不是别处的一个错数。 */
    for (uint32_t i = 0U; i < blob.slot_count; ++i) {
        infr_blob_slot slot{};
        EXPECT_EQ(INFR_OK, infr_blob_graph_slot(&blob, i, &slot)) << "slot " << i;
        EXPECT_LT(slot.rank, INFR_BLOB_MAX_DIMS + 1U) << "slot " << i;
    }
    for (uint32_t i = 0U; i < blob.node_count; ++i) {
        infr_blob_node node{};
        EXPECT_EQ(INFR_OK, infr_blob_graph_node(&blob, i, &node)) << "node " << i;
        EXPECT_NE(nullptr, node.op) << "node " << i;
        /* `output` is the one operator that declares the graph's answer without producing a
         * tensor, so it is the one node whose `outputs` list is empty. Asserting every node
         * produces something makes this test fail on a graph that is perfectly well formed --
         * which is how this line was found.
         *
         * `output` 是唯一"只声明图的答案、不产出张量"的算子，所以它是唯一 `outputs` 为空的节点。
         * 断言每个节点都产出东西，会让这个测试在一张完全合法的图上失败——这一行就是这么被发现的。 */
        const bool declares_only = std::strcmp(node.op, "output") == 0;
        EXPECT_TRUE(declares_only || node.output_count > 0U) << "node " << i;
    }
}

TEST(BlobGraphPublic, TheFirstNodeIsTheGraphInput) {
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/detector.blob");
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));

    infr_blob_node node{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 0U, &node));
    EXPECT_STREQ("input", node.op);
    EXPECT_EQ(0U, node.input_count);
}

TEST(BlobGraphPublic, SlotIndexFindsANamedSlot) {
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/detector.blob");
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));

    /* The name comes from the file rather than from a constant in this test: a name typed here
     * would make the test pass by agreeing with itself.
     *
     * 名字取自文件本身，而不是本测试里的常量：在这里手打一个名字，只会让测试跟自己一致。 */
    infr_blob_slot first{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot(&blob, 0U, &first));

    uint32_t index = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot_index(&blob, first.name, &index));
    EXPECT_EQ(0U, index);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_slot_index(&blob, "no_such_slot", &index));
}

TEST(BlobGraphPublic, RefusesAFileThatIsNotABlob) {
    const unsigned char garbage[64] = {0U};
    infr_blob_graph blob{};
    EXPECT_NE(INFR_OK, infr_blob_graph_open(garbage, sizeof(garbage), &blob));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_open(nullptr, 0U, &blob));
}

TEST(BlobGraphPublic, FeedsTheRuntimeStructsAndCopiesConstants) {
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/detector.blob");
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));

    const uint32_t refs_needed = infr_blob_graph_ref_capacity(&blob);
    ASSERT_GT(refs_needed, 0U);

    std::vector<infr_graph_slot> slots(blob.slot_count);
    std::vector<infr_graph_node> nodes(blob.node_count);
    std::vector<uint32_t> refs(refs_needed);
    ASSERT_EQ(INFR_OK, infr_blob_graph_to_runtime(&blob, slots.data(), nodes.data(), refs.data(),
                                                  refs_needed));

    /* A short scratch buffer must be refused rather than silently overwritten: the operand ids of
     * every node are written through `refs`, so under-sizing it is a write past the end.
     *
     * 太小的暂存区必须被拒绝而不是被悄悄越界写：每个节点的操作数编号都通过 `refs` 写出，给小了
     * 就是越界写。 */
    if (refs_needed > 1U) {
        EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
                  infr_blob_graph_to_runtime(&blob, slots.data(), nodes.data(), refs.data(),
                                             refs_needed - 1U));
    }

    /* One node's operands must be the ones the record said, read back through the pointer the
     * helper installed -- that pointer is the whole reason `refs` exists.
     *
     * 一个节点的操作数必须就是记录里说的那些，并通过助手装上的指针读回来——那个指针正是 `refs`
     * 存在的全部理由。 */
    infr_blob_node record{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 0U, &record));
    ASSERT_EQ(record.output_count, nodes[0].output_count);
    for (uint32_t k = 0U; k < record.output_count; ++k) {
        EXPECT_EQ(record.outputs[k], nodes[0].outputs[k]);
    }
}

/* A v6 image: the width v6 could be *written* at from the day the importer learned `dilations`,
 * and the one the library's own reader never learned. `infr_blob_graph_node` sized versions 4 and
 * 5 and let 6 fall through to the 36-byte v2 record, so every offset in a v6 image was wrong --
 * and nothing noticed, because the reader the KAT chains use (the QA tree's `blob_graph.hpp`) had
 * known v6 all along. Two readers, one of them updated: the drift this case exists to stop.
 *
 * The image is 1232 bytes: one `input` declaration and one 3x3 convolution with dilation 2. The
 * assertion that matters is not the byte count but the two words at offset 84 and 88 -- they are
 * the whole reason v6 exists.
 *
 * v6 映像：从导入器学会 `dilations` 那天起就**写得出来**的宽度，也是库自己的读器一直没学会的那个。
 * `infr_blob_graph_node` 只为版本 4 和 5 算了记录尺寸，让 6 落回 36 字节的 v2 记录，于是 v6 映像里
 * 每个偏移都错——而且没人发现，因为 KAT 链用的读器（QA 树的 `blob_graph.hpp`）一直认得 v6。两个读器、
 * 只更新了一个：这个用例就是用来拦住这种漂移的。
 *
 * 映像 1232 字节：一条 `input` 声明加一个扩张为 2 的 3×3 卷积。真正要断言的不是字节数，而是偏移 84
 * 与 88 处的两个词——它们正是 v6 存在的全部理由。
 */
TEST(BlobGraphPublic, AV6ImageReportsTheDilationItsRecordCarries) {
    const std::string path = std::string(RESOURCES_PATH) + "/kat/conv_dilation/conv_dilation_v6.blob";
    const std::vector<unsigned char> bytes = read_bytes(path);
    ASSERT_FALSE(bytes.empty());

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    EXPECT_EQ(6U, blob.version);
    ASSERT_EQ(3U, blob.node_count);

    /* The declaration carries no dilation of its own, and the reader must answer `1` rather than
     * `0`: a zero dilation tells the gather a filter reads one element, which is a wrong answer
     * that looks like a working graph.
     *
     * 声明节点自己没有扩张，而读器必须回答 `1` 而不是 `0`：扩张为零会告诉采集"滤波器只读一个元素"，
     * 那是一个看起来像正常图的错误答案。 */
    infr_blob_node declaration{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 0U, &declaration));
    EXPECT_EQ(1U, declaration.dilation_h);
    EXPECT_EQ(1U, declaration.dilation_w);

    infr_blob_node conv{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 1U, &conv));
    ASSERT_STREQ("conv2d", conv.op);
    EXPECT_EQ(2U, conv.dilation_h);
    EXPECT_EQ(2U, conv.dilation_w);
    /* The geometry the four words carry is unaffected by the width of the record: kh, stride, pad,
     * groups. Reading them at the wrong offset is exactly what the version table used to do.
     *
     * 四个参数词携带的几何与记录宽度无关：核、步长、填充、分组。在错误的偏移上读它们，正是那张版本表
     * 以前做的事。 */
    EXPECT_EQ(3U, conv.params[0]);
    EXPECT_EQ(1U, conv.params[1]);
    EXPECT_EQ(2U, conv.params[2]);
    EXPECT_EQ(1U, conv.params[3]);
}

/* A v7 image carries the new stored dtype codes 4=F16 and 5=BF16 while keeping v6's record shapes.
 * The fixture is written by `blobfmt.py` and rebuilt byte-for-byte by its self-test, so this test
 * pins the C++ reader to the same bytes the Python writer produced rather than to a local struct.
 *
 * v7 映像携带新的存储 dtype 码 4=F16 与 5=BF16，同时保持 v6 的记录形状。夹具由 `blobfmt.py`
 * 写出，并由其自检逐字节重拼，所以本测试把 C++ 读器钉在 Python 写器产生的同一份字节上，而不是
 * 本地手搭的结构上。 */
TEST(BlobGraphPublic, AV7ImageReportsF16AndBf16Slots) {
    const std::vector<unsigned char> bytes =
        read_bytes(std::string(RESOURCES_PATH) + "/kat/dtype_v7/dtype_v7.blob");
    ASSERT_FALSE(bytes.empty());

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    EXPECT_EQ(7U, blob.version);
    EXPECT_EQ(2U, blob.node_count);
    EXPECT_EQ(3U, blob.slot_count);

    infr_blob_slot x_f16{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot(&blob, 0U, &x_f16));
    EXPECT_STREQ("x_f16", x_f16.name);
    EXPECT_EQ(INFR_DTYPE_F16, x_f16.dtype);
    EXPECT_EQ(0U, x_f16.byte_len);

    infr_blob_slot w_bf16{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot(&blob, 1U, &w_bf16));
    EXPECT_STREQ("w_bf16", w_bf16.name);
    EXPECT_EQ(INFR_DTYPE_BF16, w_bf16.dtype);
    EXPECT_EQ(4U, w_bf16.byte_len);
    ASSERT_NE(nullptr, w_bf16.payload);
    EXPECT_EQ(0x80U, w_bf16.payload[0]);
    EXPECT_EQ(0x3FU, w_bf16.payload[1]);
    EXPECT_EQ(0x00U, w_bf16.payload[2]);
    EXPECT_EQ(0x40U, w_bf16.payload[3]);

    infr_blob_slot y_f16{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot(&blob, 2U, &y_f16));
    EXPECT_STREQ("y_f16", y_f16.name);
    EXPECT_EQ(INFR_DTYPE_F16, y_f16.dtype);

    infr_blob_node conv{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 1U, &conv));
    ASSERT_STREQ("conv2d", conv.op);
    EXPECT_EQ(2U, conv.dilation_h);
    EXPECT_EQ(3U, conv.dilation_w);
}

TEST(BlobGraphPublic, AV7SlotRefusesUnknownOrPreV7DtypeCodes) {
    const std::vector<unsigned char> bytes =
        read_bytes(std::string(RESOURCES_PATH) + "/kat/dtype_v7/dtype_v7.blob");
    ASSERT_FALSE(bytes.empty());
    constexpr uint32_t kSlot0 = 24U + (2U * 92U);

    std::vector<unsigned char> unknown = bytes;
    unknown[kSlot0 + 16U] = 6U;
    infr_blob_graph unknown_blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(unknown.data(), static_cast<uint32_t>(unknown.size()),
                                            &unknown_blob));
    infr_blob_slot slot{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_slot(&unknown_blob, 0U, &slot));
    EXPECT_EQ(static_cast<infr_dtype>(0), slot.dtype)
        << "an unknown stored code must not be reinterpreted as f32";

    std::vector<unsigned char> old = bytes;
    old[8U] = 6U; /* version 6: same node stride, but it predates stored codes 4 and 5 */
    infr_blob_graph old_blob{};
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(old.data(), static_cast<uint32_t>(old.size()), &old_blob));
    EXPECT_EQ(6U, old_blob.version);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_slot(&old_blob, 0U, &slot));
}

TEST(BlobGraphPublic, APersistentSlotIsAllocatedFromTheStateLeg) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    infr_graph_slot slots[2]{};
    for (auto& slot : slots) {
        slot.elem_count = 4U;
        slot.rows = 1U;
        slot.cols = 4U;
        slot.dtype = INFR_DTYPE_F32;
    }
    slots[0].persistent = 1U;
    const std::uint32_t node_in[1] = {0U};
    const std::uint32_t node_out[1] = {1U};
    const infr_graph_node node = {.op = "relu",
                                  .inputs = node_in,
                                  .input_count = 1U,
                                  .outputs = node_out,
                                  .output_count = 1U};
    alignas(8) std::uint8_t workspace_bytes[64] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK,
              infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
    infr_graph no_state{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&no_state, INFR_GRAPH_EVAL, slots, 2U, &node, 1U, &workspace,
                              nullptr, nullptr))
        << "a persistent runtime slot requires the state leg";
    alignas(8) std::uint8_t state_bytes[64] = {};
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes, sizeof(state_bytes)));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node, 1U,
                                       &workspace, nullptr, &state));
    EXPECT_EQ(4U * sizeof(float), infr_state_used(&state));
    EXPECT_EQ(4U * sizeof(float), infr_workspace_used(&workspace));
    auto* x = static_cast<float*>(infr_graph_slot_data(&graph, 0U));
    const float input[4] = {-1.0F, 2.0F, 0.0F, 3.0F};
    std::memcpy(x, input, sizeof(input));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 1U));
    EXPECT_FLOAT_EQ(0.0F, y[0]);
    EXPECT_FLOAT_EQ(2.0F, y[1]);
    EXPECT_FLOAT_EQ(0.0F, y[2]);
    EXPECT_FLOAT_EQ(3.0F, y[3]);
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_FLOAT_EQ(3.0F, y[3]) << "the persistent input must survive a second pass";
}

TEST(BlobGraphPublic, NamedSlotBitsReachTheTranslatedGraphSlot) {
    std::vector<unsigned char> bytes(24U + 60U, 0U);
    std::memcpy(bytes.data(), "INFRKAT\0", 8U);
    const uint32_t version = 3U;
    const uint32_t node_count = 0U;
    const uint32_t slot_count = 1U;
    std::memcpy(bytes.data() + 8U, &version, sizeof version);
    std::memcpy(bytes.data() + 12U, &node_count, sizeof node_count);
    std::memcpy(bytes.data() + 16U, &slot_count, sizeof slot_count);
    const std::size_t slot = 24U;
    std::memcpy(bytes.data() + slot, "w", 2U);
    const uint32_t dtype = 1U;
    const uint32_t rank = 1U;
    const uint32_t dims[4] = {4U, 0U, 0U, 0U};
    const uint32_t byte_len = 0U;
    std::memcpy(bytes.data() + slot + 16U, &dtype, sizeof dtype);
    std::memcpy(bytes.data() + slot + 20U, &rank, sizeof rank);
    std::memcpy(bytes.data() + slot + 24U, dims, sizeof dims);
    std::memcpy(bytes.data() + slot + 40U, &byte_len, sizeof byte_len);
    bytes[slot + 45U] = 3U; /* persistent | weight_tile4 */

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    infr_blob_slot record{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_slot(&blob, 0U, &record));
    EXPECT_EQ(1U, record.persistent);
    EXPECT_EQ(1U, record.weight_layout);
    EXPECT_EQ(3U, record.flags);

    infr_blob_plan plan{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan(&blob, &plan));
    EXPECT_EQ(1U, plan.slot_count);
    EXPECT_EQ(0U, plan.node_count);
    EXPECT_EQ(16U, plan.state_bytes) << "persistent runtime slot belongs on the state leg";
    EXPECT_EQ(0U, plan.workspace_bytes);
    infr_graph_slot translated{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_build(&blob, &translated, 1U, nullptr, 0U, nullptr, 0U,
                                             nullptr, 0U));
    EXPECT_EQ(1U, translated.persistent);
    EXPECT_EQ(INFR_WEIGHT_K_MAJOR_TILE4, translated.quant.weight_layout);
}

TEST(BlobGraphPublic, PlanReportMatchesP0PlanAndIsDeterministic) {
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/detector.blob");
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    infr_blob_plan plan{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan(&blob, &plan));

    infr_plan_report first{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &first, nullptr));
    EXPECT_EQ(sizeof(infr_plan_report), first.struct_size);
    EXPECT_EQ(INFR_PLAN_REPORT_VERSION, first.version);
    EXPECT_EQ(static_cast<uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE), first.pass_mask);
    EXPECT_EQ(plan.slot_count, first.slot_count);
    EXPECT_EQ(plan.node_count, first.node_count);
    EXPECT_EQ(plan.edge_count, first.edge_count);
    EXPECT_EQ(plan.param_bytes, first.param_bytes);
    EXPECT_EQ(plan.state_bytes, first.state_floor);
    EXPECT_EQ(plan.state_bytes, first.state_peak);
    EXPECT_EQ(plan.workspace_bytes, first.workspace_floor);
    EXPECT_EQ(plan.workspace_bytes, first.workspace_peak);
    EXPECT_EQ(0U, first.external_count);
    EXPECT_EQ(0U, first.external_bytes);
    /* detector.blob carries row-major F32 conv2d weights with tile4-eligible shapes:
     * 4608 + 512 + 2304 + 2304 + 1024 + 512 + 2048 + 1536 + 1024 = 15872 bytes. */
    EXPECT_EQ(15872U, first.prepack_bytes);
    EXPECT_EQ(0U, first.scratch_peak);
    EXPECT_EQ(0U, first.reused_slot_count);
    EXPECT_EQ(0U, first.alias_count);
    EXPECT_EQ(0U, first.dropped_node_count);
    EXPECT_EQ(0U, first.decision_count);
    EXPECT_EQ(static_cast<uint32_t>(INFR_PLAN_HINT_NONE), first.hint_state);
    EXPECT_EQ(0U, first.hint_mismatch_mask);

    infr_plan_report second{};
    infr_plan_options options{};
    options.pass_mask = static_cast<uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE);
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, &options, &second, nullptr));
    EXPECT_EQ(0U, std::memcmp(&first, &second, sizeof(first)));
}

TEST(BlobGraphPublic, PlanReportExcludesAlreadyTiledWeightsFromPrepackBytes) {
    std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/detector.blob");
    const auto u32_at = [&bytes](std::size_t at) {
        uint32_t value = 0U;
        std::memcpy(&value, bytes.data() + at, sizeof value);
        return value;
    };
    ASSERT_EQ(5U, u32_at(8U));
    ASSERT_EQ(kExpectedNodes, u32_at(12U));
    ASSERT_EQ(kExpectedSlots, u32_at(16U));
    std::size_t at = 24U + (kExpectedNodes * 84U);
    uint32_t weight_slots = 0U;
    for (uint32_t i = 0U; i < kExpectedSlots; ++i) {
        ASSERT_LE(at + 60U, bytes.size());
        const uint32_t byte_len = u32_at(at + 40U);
        const uint32_t channels = u32_at(at + 56U);
        if (byte_len != 0U) {
            bytes[at + 45U] |= 2U; /* SLOT_FLAG_WEIGHT_TILE4 */
            ++weight_slots;
        }
        at += 60U + static_cast<std::size_t>(byte_len) + (static_cast<std::size_t>(channels) * 4U);
    }
    ASSERT_EQ(bytes.size(), at);
    ASSERT_GT(weight_slots, 0U);

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    infr_plan_report report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));
    EXPECT_EQ(0U, report.prepack_bytes);

    /* The plan-level flag must survive plan build for every weight slot: the graph
     * slot carries TILE4 rather than silently reverting to row-major. */
    std::vector<infr_graph_slot> slots(report.slot_count);
    std::vector<infr_graph_node> nodes(report.node_count);
    std::vector<std::uint32_t> edges(report.edge_count);
    std::vector<std::uint64_t> param_storage((report.param_bytes + 7U) / 8U);
    ASSERT_EQ(INFR_OK, infr_blob_graph_build_plan(
                          &blob, nullptr, slots.data(), report.slot_count, nodes.data(), report.node_count,
                          edges.data(), report.edge_count, param_storage.data(), report.param_bytes));
    uint32_t tiled_slots = 0U;
    for (const infr_graph_slot& slot : slots) {
        if (slot.quant.weight_layout == INFR_WEIGHT_K_MAJOR_TILE4) {
            ++tiled_slots;
        }
    }
    EXPECT_EQ(weight_slots, tiled_slots);
}

TEST(BlobGraphPublic, BuildPlanMatchesP0ReportAndRefusesBadStorage) {
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/detector.blob");
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    infr_plan_report report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));
    ASSERT_GT(report.param_bytes, 0U);

    std::vector<infr_graph_slot> slots(report.slot_count);
    std::vector<infr_graph_node> nodes(report.node_count);
    std::vector<std::uint32_t> edges(report.edge_count);
    std::vector<std::uint64_t> param_storage((report.param_bytes + 7U) / 8U);
    void* params = param_storage.data();
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_blob_graph_build_plan(&blob, nullptr, slots.data(), report.slot_count, nodes.data(),
                                         report.node_count, edges.data(), report.edge_count, params,
                                         report.param_bytes - 1U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build_plan(&blob, nullptr, slots.data(), report.slot_count, nodes.data(),
                                         report.node_count, edges.data(), report.edge_count,
                                         static_cast<std::uint8_t*>(params) + 1U, report.param_bytes));
    ASSERT_EQ(INFR_OK, infr_blob_graph_build_plan(&blob, nullptr, slots.data(), report.slot_count,
                                                  nodes.data(), report.node_count, edges.data(),
                                                  report.edge_count, params, report.param_bytes));

    infr_blob_plan legacy{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan(&blob, &legacy));
    EXPECT_EQ(legacy.slot_count, report.slot_count);
    EXPECT_EQ(legacy.node_count, report.node_count);
    EXPECT_EQ(legacy.edge_count, report.edge_count);
    EXPECT_EQ(legacy.param_bytes, report.param_bytes);
    EXPECT_EQ(legacy.state_bytes, report.state_floor);
    EXPECT_EQ(legacy.workspace_bytes, report.workspace_floor);

    infr_plan_options options{};
    options.pass_mask = static_cast<std::uint32_t>(INFR_PLAN_PASS_P0_CANONICALIZE);
    options.decision_capacity = 1U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_build_plan(&blob, &options, slots.data(), report.slot_count,
                                                  nodes.data(), report.node_count, edges.data(),
                                                  report.edge_count, params, report.param_bytes));
}

TEST(BlobGraphPublic, PlanReportRefusesBadOptionsAndUnopenedBlob) {
    const std::vector<unsigned char> bytes = read_bytes(fixture_dir() + "/detector.blob");
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(bytes.data(), static_cast<uint32_t>(bytes.size()), &blob));
    infr_plan_report report{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_report(nullptr, nullptr, &report, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_report(&blob, nullptr, nullptr, nullptr));
    infr_blob_graph unopened{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_report(&unopened, nullptr, &report, nullptr));

    infr_plan_options options{};
    options.struct_size = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));
    options = {};
    options.version = 2U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));
    options = {};
    options.flags = 1U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));
    options = {};
    options.pass_mask = 0x20U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));
    options = {};
    options.decision_capacity = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_report(&blob, &options, &report, nullptr));
    report = {};
    report.struct_size = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));
}
