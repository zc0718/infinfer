// External-weight binding and zero-copy execution for graph format v8 (C-02.1).
//
// The v8 reader already validates the declaration table; this suite checks the
// runtime half: planning reports the declaration, binding verifies and points
// parameter slots at caller-owned bytes, the state leg allocates nothing for a
// bound parameter, and an unbound declaration refuses an inline fallback.
//
// 图 v8 外部权重绑定与零拷贝执行（C-02.1）。v8 读取器已经校验声明表；本套用例
// 检查运行期的一半：计划报告声明、绑定校验并让参数槽指向调用方内存、持久腿不为
// 绑定参数分配，以及未绑定的声明拒绝静默退回内联拷贝。

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <infinfer/format/blob_graph.h>
#include <infinfer/format/container.h>
#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/activation.h>
#include <infinfer/runtime/graph_exec.h>
#include <infinfer/runtime/state.h>
#include <infinfer/runtime/workspace.h>

#include "vocab_generated_test.hpp"

namespace {

using Bytes = std::vector<std::uint8_t>;

constexpr std::uint32_t kWeightSlot = 1U;
constexpr std::uint32_t kDtypeF32 = static_cast<std::uint32_t>(INFR_DTYPE_F32);

void append_u16(Bytes& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFU));
}

void append_u32(Bytes& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU));
    }
}

void append_u64(Bytes& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU));
    }
}

void put_u32_at(Bytes& out, std::size_t at, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        out[at + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
    }
}

void put_u64_at(Bytes& out, std::size_t at, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out[at + static_cast<std::size_t>(i)] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
    }
}

struct SlotSpec {
    const char* name;
    std::vector<float> payload;
    std::uint32_t extent = 2U;
};

struct NodeSpec {
    std::uint8_t op;
    std::vector<std::uint32_t> inputs;
    std::vector<std::uint32_t> outputs;
};

Bytes make_graph(std::uint32_t version, const std::vector<SlotSpec>& slots, const std::vector<NodeSpec>& nodes) {
    Bytes out;
    const std::uint8_t magic[8] = {'I', 'N', 'F', 'R', 'K', 'A', 'T', 0U};
    out.insert(out.end(), magic, magic + 8);
    append_u32(out, version);
    append_u32(out, static_cast<std::uint32_t>(nodes.size()));
    append_u32(out, static_cast<std::uint32_t>(slots.size()));
    append_u32(out, 0U);
    for (const NodeSpec& node : nodes) {
        out.push_back(node.op);
        out.push_back(0U);
        out.push_back(static_cast<std::uint8_t>(node.inputs.size()));
        out.push_back(static_cast<std::uint8_t>(node.outputs.size()));
        for (std::uint32_t i = 0U; i < 16U; ++i) {
            std::uint32_t ref = 0xFFFFFFFFU;
            const std::size_t total = node.inputs.size() + node.outputs.size();
            if (i < node.inputs.size()) {
                ref = node.inputs[i];
            } else if (i < total) {
                ref = node.outputs[i - node.inputs.size()];
            }
            append_u32(out, ref);
        }
        for (std::uint32_t i = 0U; i < 4U; ++i) {
            append_u32(out, 0U);
        }
        append_u32(out, 1U);
        append_u32(out, 1U);
    }
    for (const SlotSpec& slot : slots) {
        char name[16] = {};
        std::strncpy(name, slot.name, sizeof(name) - 1U);
        out.insert(out.end(), name, name + 16);
        append_u32(out, kDtypeF32);
        append_u32(out, 1U);
        append_u32(out, slot.extent);
        append_u32(out, 0U);
        append_u32(out, 0U);
        append_u32(out, 0U);
        append_u32(out, static_cast<std::uint32_t>(slot.payload.size() * sizeof(float)));
        out.push_back(0U);
        out.push_back(0U);
        append_u16(out, 0U);
        append_u32(out, 0U);
        append_u32(out, 0U);
        append_u32(out, 0U);
        for (float value : slot.payload) {
            std::uint32_t bits = 0U;
            std::memcpy(&bits, &value, sizeof bits);
            append_u32(out, bits);
        }
    }
    return out;
}

struct ExternalRecordSpec {
    std::uint32_t slot_index = 0U;
    std::uint32_t flags = 1U;
    std::uint64_t offset = 0U;
    std::uint64_t length = 0U;
    std::uint32_t crc32 = 0U;
};

Bytes external_table(const std::vector<ExternalRecordSpec>& records) {
    Bytes out(16U, 0U);
    const std::uint8_t magic[8] = {'I', 'N', 'F', 'R', 'T', 'B', 'L', 0U};
    std::memcpy(out.data(), magic, sizeof magic);
    out[8] = 1U;
    out[10] = 16U;
    put_u32_at(out, 12U, static_cast<std::uint32_t>(records.size()));
    for (const ExternalRecordSpec& record : records) {
        const std::size_t base = out.size();
        out.resize(base + 32U, 0U);
        put_u32_at(out, base + 0U, record.slot_index);
        put_u32_at(out, base + 4U, record.flags);
        put_u64_at(out, base + 8U, record.offset);
        put_u64_at(out, base + 16U, record.length);
        put_u32_at(out, base + 24U, record.crc32);
    }
    return out;
}

bool pack_container(const Bytes& graph, const Bytes& table, Bytes* image) {
    std::vector<infr_container_input> sections;
    infr_container_input graph_section{};
    graph_section.type = INFR_SECTION_GRAPH;
    graph_section.flags = 1U;
    graph_section.data = graph.data();
    graph_section.size = static_cast<std::uint32_t>(graph.size());
    sections.push_back(graph_section);
    if (!table.empty()) {
        infr_container_input table_section{};
        table_section.type = INFR_SECTION_TENSORS;
        table_section.flags = 0U;
        table_section.data = table.data();
        table_section.size = static_cast<std::uint32_t>(table.size());
        sections.push_back(table_section);
    }
    const std::uint32_t required =
        infr_container_required(sections.data(), static_cast<std::uint32_t>(sections.size()));
    if (required == 0U) {
        return false;
    }
    image->assign(required, 0U);
    std::uint32_t written = 0U;
    const char* why = nullptr;
    const infr_status status = infr_container_build(image->data(), required, sections.data(),
                                                    static_cast<std::uint32_t>(sections.size()), &written, &why);
    return (status == INFR_OK) && (written == required);
}

Bytes fixture_graph() {
    return make_graph(8U,
                      {
                          {"input", {}},
                          {"weight", {10.0F, 20.0F}},
                          {"output", {}},
                      },
                      {
                          {infrb::kOpInput, {}, {0U}},
                          {infrb::kOpAdd, {0U, kWeightSlot}, {2U}},
                          {infrb::kOpOutput, {2U}, {}},
                      });
}

Bytes fixture_image(const Bytes& table) {
    const Bytes graph = fixture_graph();
    Bytes image;
    if (!pack_container(graph, table, &image)) {
        return Bytes{};
    }
    return image;
}

Bytes external_fixture_image(std::uint32_t version, std::vector<ExternalRecordSpec> records) {
    const Bytes graph = make_graph(version,
                                   {
                                       {"input", {}},
                                       {"weight", {10.0F, 20.0F}},
                                       {"output", {}},
                                   },
                                   {
                                       {infrb::kOpInput, {}, {0U}},
                                       {infrb::kOpAdd, {0U, kWeightSlot}, {2U}},
                                       {infrb::kOpOutput, {2U}, {}},
                                   });
    const Bytes table = external_table(records);
    Bytes image;
    if (!pack_container(graph, table, &image)) {
        return Bytes{};
    }
    return image;
}

Bytes payloadless_fixture_image(std::vector<ExternalRecordSpec> records) {
    const Bytes graph = make_graph(8U,
                                   {
                                       {"input", {}},
                                       {"weight", {}},
                                       {"output", {}},
                                   },
                                   {
                                       {infrb::kOpInput, {}, {0U}},
                                       {infrb::kOpAdd, {0U, kWeightSlot}, {2U}},
                                       {infrb::kOpOutput, {2U}, {}},
                                   });
    const Bytes table = external_table(records);
    Bytes image;
    if (!pack_container(graph, table, &image)) {
        return Bytes{};
    }
    return image;
}

Bytes weight_fixture_image(std::uint32_t extent, const std::vector<float>& payload, const Bytes& table) {
    const Bytes graph = make_graph(8U,
                                   {
                                       {"input", {}, extent},
                                       {"weight", payload, extent},
                                       {"output", {}, extent},
                                   },
                                   {
                                       {infrb::kOpInput, {}, {0U}},
                                       {infrb::kOpAdd, {0U, kWeightSlot}, {2U}},
                                       {infrb::kOpOutput, {2U}, {}},
                                   });
    Bytes image;
    if (!pack_container(graph, table, &image)) {
        return Bytes{};
    }
    return image;
}

struct Prepared {
    infr_blob_plan plan{};
    std::vector<infr_graph_slot> slots;
    std::vector<infr_graph_node> nodes;
    std::vector<std::uint32_t> edges;
    std::vector<std::uint64_t> params;
};

bool prepare_tables(infr_blob_graph* blob, Prepared* prepared) {
    if (infr_blob_graph_plan(blob, &prepared->plan) != INFR_OK) {
        return false;
    }
    prepared->slots.assign(prepared->plan.slot_count, infr_graph_slot{});
    prepared->nodes.assign(prepared->plan.node_count, infr_graph_node{});
    prepared->edges.assign(prepared->plan.edge_count, 0U);
    if (prepared->plan.param_bytes != 0U) {
        prepared->params.assign((prepared->plan.param_bytes + 7U) / 8U, 0U);
    }
    const infr_status status = infr_blob_graph_build(
        blob, prepared->slots.data(), prepared->plan.slot_count, prepared->nodes.data(), prepared->plan.node_count,
        prepared->edges.data(), prepared->plan.edge_count,
        prepared->plan.param_bytes != 0U ? prepared->params.data() : nullptr, prepared->plan.param_bytes);
    return status == INFR_OK;
}

const ExternalRecordSpec kDefaultRecord = {kWeightSlot, 1U, 0U, 8U, 0U};

} // namespace

TEST(ExternalWeights, BlobPlanReportsExternalDeclaration) {
    const std::vector<float> external = {2.0F, 3.0F};
    const std::uint32_t crc =
        infr_container_crc32(external.data(), static_cast<std::uint32_t>(external.size() * sizeof(float)));
    ExternalRecordSpec record = kDefaultRecord;
    record.crc32 = crc;
    const Bytes image = external_fixture_image(8U, {record});
    ASSERT_FALSE(image.empty());
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));
    infr_blob_plan plan{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan(&blob, &plan));
    EXPECT_EQ(1U, plan.external_count);
    EXPECT_EQ(8U, plan.external_bytes);
    EXPECT_EQ(8U, plan.state_bytes);
    EXPECT_EQ(3U, plan.slot_count);
    EXPECT_EQ(3U, plan.node_count);
    infr_plan_report report{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));
    EXPECT_EQ(1U, report.external_count);
    EXPECT_EQ(8U, report.external_bytes);
    infr_plan_preflight preflight{};
    preflight.struct_size = static_cast<std::uint32_t>(sizeof(preflight));
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_preflight(&blob, &preflight));
    EXPECT_EQ(1U, preflight.plan.external_count);
    EXPECT_EQ(8U, preflight.plan.external_bytes);

    const Bytes inline_image = fixture_image(Bytes{});
    ASSERT_FALSE(inline_image.empty());
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(inline_image.data(), static_cast<std::uint32_t>(inline_image.size()), &blob));
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan(&blob, &plan));
    EXPECT_EQ(0U, plan.external_count);
    EXPECT_EQ(0U, plan.external_bytes);
    EXPECT_EQ(8U, plan.state_bytes);
}

TEST(ExternalWeights, BindingRunsZeroCopyFromExternalMemory) {
    std::vector<float> external = {2.0F, 3.0F};
    ExternalRecordSpec record = kDefaultRecord;
    record.crc32 = infr_container_crc32(external.data(), static_cast<std::uint32_t>(external.size() * sizeof(float)));
    const Bytes image = external_fixture_image(8U, {record});
    ASSERT_FALSE(image.empty());
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));
    Prepared prepared;
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    ASSERT_EQ(INFR_OK, infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float),
                                                     prepared.slots.data(), prepared.plan.slot_count));
    ASSERT_EQ(static_cast<const void*>(external.data()), prepared.slots[kWeightSlot].external_data);

    std::vector<std::uint8_t> state_bytes(128U, 0U);
    std::vector<std::uint8_t> workspace_bytes(256U, 0U);
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, prepared.slots.data(), prepared.plan.slot_count,
                                       prepared.nodes.data(), prepared.plan.node_count, &workspace, nullptr, &state));
    EXPECT_EQ(0U, infr_state_used(&state));
    EXPECT_EQ(static_cast<void*>(external.data()), infr_graph_slot_data(&graph, kWeightSlot));
    EXPECT_EQ(0, infr_blob_graph_constants_plan(&blob, nullptr, &graph));

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    auto* input = static_cast<float*>(infr_graph_slot_data(&graph, 0U));
    ASSERT_NE(nullptr, input);
    input[0] = 1.0F;
    input[1] = 2.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* output = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    ASSERT_NE(nullptr, output);
    EXPECT_FLOAT_EQ(3.0F, output[0]);
    EXPECT_FLOAT_EQ(5.0F, output[1]);

    external[0] = 4.0F;
    external[1] = 5.0F;
    input[0] = 1.0F;
    input[1] = 2.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_FLOAT_EQ(5.0F, output[0]);
    EXPECT_FLOAT_EQ(7.0F, output[1]);

    std::vector<std::uint8_t> workspace2_bytes(256U, 0U);
    infr_workspace workspace2{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace2, workspace2_bytes.data(), workspace2_bytes.size()));
    infr_graph without_state{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&without_state, INFR_GRAPH_EVAL, prepared.slots.data(), prepared.plan.slot_count,
                                       prepared.nodes.data(), prepared.plan.node_count, &workspace2, nullptr, nullptr));
    EXPECT_EQ(static_cast<void*>(external.data()), infr_graph_slot_data(&without_state, kWeightSlot));
}

TEST(ExternalWeights, PayloadlessExternalSlotBindsAndRunsZeroCopy) {
    std::vector<float> external = {2.0F, 3.0F};
    ExternalRecordSpec record = kDefaultRecord;
    record.crc32 = infr_container_crc32(external.data(), static_cast<std::uint32_t>(external.size() * sizeof(float)));
    const Bytes image = payloadless_fixture_image({record});
    ASSERT_FALSE(image.empty());
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));
    infr_blob_plan plan{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan(&blob, &plan));
    EXPECT_EQ(1U, plan.external_count);
    EXPECT_EQ(8U, plan.external_bytes);
    Prepared prepared;
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    EXPECT_EQ(0U, prepared.slots[kWeightSlot].is_parameter);
    EXPECT_EQ(nullptr, prepared.slots[kWeightSlot].external_data);
    infr_graph unbound_graph{};
    EXPECT_EQ(static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT),
              infr_blob_graph_constants_plan(&blob, nullptr, &unbound_graph));
    ASSERT_EQ(INFR_OK, infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float),
                                                     prepared.slots.data(), prepared.plan.slot_count));
    EXPECT_EQ(1U, prepared.slots[kWeightSlot].is_parameter);
    EXPECT_EQ(static_cast<const void*>(external.data()), prepared.slots[kWeightSlot].external_data);

    std::vector<std::uint8_t> workspace_bytes(256U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, prepared.slots.data(), prepared.plan.slot_count,
                                       prepared.nodes.data(), prepared.plan.node_count, &workspace, nullptr, nullptr));
    EXPECT_EQ(static_cast<void*>(external.data()), infr_graph_slot_data(&graph, kWeightSlot));
    EXPECT_EQ(0, infr_blob_graph_constants_plan(&blob, nullptr, &graph));
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    auto* input = static_cast<float*>(infr_graph_slot_data(&graph, 0U));
    ASSERT_NE(nullptr, input);
    input[0] = 1.0F;
    input[1] = 2.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* output = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    ASSERT_NE(nullptr, output);
    EXPECT_FLOAT_EQ(3.0F, output[0]);
    EXPECT_FLOAT_EQ(5.0F, output[1]);

    external[0] = 4.0F;
    external[1] = 5.0F;
    input[0] = 1.0F;
    input[1] = 2.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_FLOAT_EQ(5.0F, output[0]);
    EXPECT_FLOAT_EQ(7.0F, output[1]);
}

TEST(ExternalWeights, UnboundExternalRefusesInlineCopy) {
    std::vector<float> external = {2.0F, 3.0F};
    ExternalRecordSpec record = kDefaultRecord;
    record.crc32 = infr_container_crc32(external.data(), static_cast<std::uint32_t>(external.size() * sizeof(float)));
    const Bytes image = external_fixture_image(8U, {record});
    ASSERT_FALSE(image.empty());
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));
    Prepared prepared;
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    std::vector<std::uint8_t> state_bytes(128U, 0U);
    std::vector<std::uint8_t> workspace_bytes(256U, 0U);
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, prepared.slots.data(), prepared.plan.slot_count,
                                       prepared.nodes.data(), prepared.plan.node_count, &workspace, nullptr, &state));
    EXPECT_EQ(static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT), infr_blob_graph_constants_plan(&blob, nullptr, &graph));
    EXPECT_EQ(static_cast<int32_t>(INFR_ERR_INVALID_ARGUMENT), infr_blob_graph_constants(&blob, &graph));
}

TEST(ExternalWeights, BindingRefusesBadMemoryAndGeometry) {
    std::vector<float> external = {2.0F, 3.0F};
    const std::uint32_t crc =
        infr_container_crc32(external.data(), static_cast<std::uint32_t>(external.size() * sizeof(float)));
    ExternalRecordSpec good = kDefaultRecord;
    good.crc32 = crc;
    const Bytes image = external_fixture_image(8U, {good});
    ASSERT_FALSE(image.empty());
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));

    Prepared prepared;
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    EXPECT_EQ(
        INFR_ERR_BUFFER_TOO_SMALL,
        infr_blob_graph_bind_external(&blob, external.data(), 4U, prepared.slots.data(), prepared.plan.slot_count));
    EXPECT_EQ(nullptr, prepared.slots[kWeightSlot].external_data);
    std::vector<float> tampered = external;
    tampered[0] = 9.0F;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_bind_external(&blob, tampered.data(), tampered.size() * sizeof(float),
                                            prepared.slots.data(), prepared.plan.slot_count));
    EXPECT_EQ(nullptr, prepared.slots[kWeightSlot].external_data);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_bind_external(&blob, nullptr, external.size() * sizeof(float), prepared.slots.data(),
                                            prepared.plan.slot_count));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float),
                                            prepared.slots.data(), 1U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_bind_external(nullptr, external.data(), external.size() * sizeof(float),
                                            prepared.slots.data(), prepared.plan.slot_count));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float), nullptr,
                                            prepared.plan.slot_count));

    ExternalRecordSpec wrong_length = good;
    wrong_length.length = 4U;
    wrong_length.crc32 = infr_container_crc32(external.data(), 4U);
    const Bytes short_image = external_fixture_image(8U, {wrong_length});
    ASSERT_FALSE(short_image.empty());
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(short_image.data(), static_cast<std::uint32_t>(short_image.size()), &blob));
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float),
                                            prepared.slots.data(), prepared.plan.slot_count));
    EXPECT_EQ(nullptr, prepared.slots[kWeightSlot].external_data);

    ExternalRecordSpec payloadless_bad = good;
    payloadless_bad.length = 4U;
    payloadless_bad.crc32 = infr_container_crc32(external.data(), 4U);
    const Bytes payloadless_image = payloadless_fixture_image({payloadless_bad});
    ASSERT_FALSE(payloadless_image.empty());
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(payloadless_image.data(),
                                            static_cast<std::uint32_t>(payloadless_image.size()), &blob));
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float),
                                            prepared.slots.data(), prepared.plan.slot_count));
    EXPECT_EQ(nullptr, prepared.slots[kWeightSlot].external_data);
    EXPECT_EQ(0U, prepared.slots[kWeightSlot].is_parameter);

    ExternalRecordSpec runtime_slot = good;
    runtime_slot.slot_index = 0U;
    const Bytes runtime_image = external_fixture_image(8U, {runtime_slot});
    ASSERT_FALSE(runtime_image.empty());
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(runtime_image.data(), static_cast<std::uint32_t>(runtime_image.size()), &blob));
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float),
                                            prepared.slots.data(), prepared.plan.slot_count));

    ExternalRecordSpec missing_slot = good;
    missing_slot.slot_index = 9U;
    const Bytes missing_image = external_fixture_image(8U, {missing_slot});
    ASSERT_FALSE(missing_image.empty());
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(missing_image.data(), static_cast<std::uint32_t>(missing_image.size()), &blob));
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float),
                                            prepared.slots.data(), prepared.plan.slot_count));

    const Bytes old_image = external_fixture_image(7U, {good});
    ASSERT_FALSE(old_image.empty());
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(old_image.data(), static_cast<std::uint32_t>(old_image.size()), &blob));
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float),
                                            prepared.slots.data(), prepared.plan.slot_count));
    EXPECT_EQ(nullptr, prepared.slots[kWeightSlot].external_data);

    const Bytes inline_image = fixture_image(Bytes{});
    ASSERT_FALSE(inline_image.empty());
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(inline_image.data(), static_cast<std::uint32_t>(inline_image.size()), &blob));
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    EXPECT_EQ(INFR_OK, infr_blob_graph_bind_external(&blob, external.data(), external.size() * sizeof(float),
                                                     prepared.slots.data(), prepared.plan.slot_count));
    EXPECT_EQ(nullptr, prepared.slots[kWeightSlot].external_data);
}

TEST(ExternalWeights, RuntimeSlotRequiresEvalAndAlignedParameter) {
    std::vector<float> external = {2.0F, 3.0F};
    ExternalRecordSpec record = kDefaultRecord;
    record.crc32 = infr_container_crc32(external.data(), static_cast<std::uint32_t>(external.size() * sizeof(float)));
    const Bytes image = external_fixture_image(8U, {record});
    ASSERT_FALSE(image.empty());
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));

    Prepared prepared;
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    prepared.slots[kWeightSlot].external_data = external.data();
    std::vector<std::uint8_t> workspace_bytes(256U, 0U);
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, prepared.slots.data(), prepared.plan.slot_count,
                                       prepared.nodes.data(), prepared.plan.node_count, &workspace, nullptr, nullptr));
    EXPECT_EQ(static_cast<void*>(external.data()), infr_graph_slot_data(&graph, kWeightSlot));

    Prepared misaligned;
    ASSERT_TRUE(prepare_tables(&blob, &misaligned));
    misaligned.slots[kWeightSlot].external_data =
        reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(external.data()) + 1U);
    infr_workspace workspace_misaligned{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace_misaligned, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph misaligned_graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&misaligned_graph, INFR_GRAPH_EVAL, misaligned.slots.data(), misaligned.plan.slot_count,
                              misaligned.nodes.data(), misaligned.plan.node_count, &workspace_misaligned, nullptr,
                              nullptr));

    Prepared non_parameter;
    ASSERT_TRUE(prepare_tables(&blob, &non_parameter));
    non_parameter.slots[0U].external_data = external.data();
    std::vector<std::uint8_t> state_bytes(128U, 0U);
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    infr_workspace workspace_non_parameter{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace_non_parameter, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph non_parameter_graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init(&non_parameter_graph, INFR_GRAPH_EVAL, non_parameter.slots.data(),
                              non_parameter.plan.slot_count, non_parameter.nodes.data(), non_parameter.plan.node_count,
                              &workspace_non_parameter, nullptr, &state));

    Prepared training;
    ASSERT_TRUE(prepare_tables(&blob, &training));
    training.slots[kWeightSlot].external_data = external.data();
    std::vector<std::uint8_t> activation_bytes(512U, 0U);
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_activation_init(&activation, activation_bytes.data(), activation_bytes.size()));
    infr_graph training_graph{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&training_graph, INFR_GRAPH_GRAD, training.slots.data(), training.plan.slot_count,
                              training.nodes.data(), training.plan.node_count, nullptr, &activation, nullptr));
}

TEST(ExternalWeights, InlineImageStillCopiesConstants) {
    const Bytes image = fixture_image(Bytes{});
    ASSERT_FALSE(image.empty());
    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));
    Prepared prepared;
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_bind_external(&blob, nullptr, 0U, prepared.slots.data(), prepared.plan.slot_count));
    std::vector<std::uint8_t> state_bytes(128U, 0U);
    std::vector<std::uint8_t> workspace_bytes(256U, 0U);
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, prepared.slots.data(), prepared.plan.slot_count,
                                       prepared.nodes.data(), prepared.plan.node_count, &workspace, nullptr, &state));
    EXPECT_EQ(1, infr_blob_graph_constants_plan(&blob, nullptr, &graph));
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    auto* input = static_cast<float*>(infr_graph_slot_data(&graph, 0U));
    input[0] = 1.0F;
    input[1] = 1.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto* output = static_cast<const float*>(infr_graph_slot_data(&graph, 2U));
    EXPECT_FLOAT_EQ(11.0F, output[0]);
    EXPECT_FLOAT_EQ(21.0F, output[1]);
}

TEST(ExternalWeights, StructuralBoundWeightFootprintMeasurement) {
    constexpr std::uint32_t kExtent = 256U;
    constexpr std::uint32_t kPayloadBytes = kExtent * sizeof(float);
    const std::vector<float> weights(kExtent, 2.0F);
    ExternalRecordSpec record = kDefaultRecord;
    record.length = kPayloadBytes;
    record.crc32 = infr_container_crc32(weights.data(), kPayloadBytes);
    const Bytes table = external_table({record});
    const Bytes external_image = weight_fixture_image(kExtent, {}, table);
    const Bytes inline_image = weight_fixture_image(kExtent, weights, Bytes{});
    ASSERT_FALSE(external_image.empty());
    ASSERT_FALSE(inline_image.empty());
    EXPECT_GT(inline_image.size(), external_image.size());

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(external_image.data(), static_cast<std::uint32_t>(external_image.size()), &blob));
    Prepared external;
    ASSERT_TRUE(prepare_tables(&blob, &external));
    EXPECT_EQ(1U, external.plan.external_count);
    EXPECT_EQ(kPayloadBytes, external.plan.external_bytes);
    EXPECT_EQ(0U, external.plan.state_bytes);
    ASSERT_EQ(INFR_OK, infr_blob_graph_bind_external(&blob, weights.data(), kPayloadBytes, external.slots.data(),
                                                     external.plan.slot_count));
    std::vector<std::uint8_t> external_state_bytes(4096U, 0U);
    std::vector<std::uint8_t> external_workspace_bytes(4096U, 0U);
    infr_state_region external_state{};
    infr_workspace external_workspace{};
    ASSERT_EQ(INFR_OK,
              infr_state_init(&external_state, external_state_bytes.data(), external_state_bytes.size()));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&external_workspace, external_workspace_bytes.data(),
                                           external_workspace_bytes.size()));
    infr_graph external_graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&external_graph, INFR_GRAPH_EVAL, external.slots.data(),
                                       external.plan.slot_count, external.nodes.data(), external.plan.node_count,
                                       &external_workspace, nullptr, &external_state));
    EXPECT_EQ(0U, infr_state_used(&external_state));
    EXPECT_EQ(0, infr_blob_graph_constants_plan(&blob, nullptr, &external_graph));
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    auto* external_input = static_cast<float*>(infr_graph_slot_data(&external_graph, 0U));
    ASSERT_NE(nullptr, external_input);
    external_input[0] = 1.0F;
    external_input[kExtent - 1U] = 4.0F;
    ASSERT_EQ(INFR_OK, infr_graph_forward(&external_graph));
    const auto* external_output = static_cast<const float*>(infr_graph_slot_data(&external_graph, 2U));
    ASSERT_NE(nullptr, external_output);
    EXPECT_FLOAT_EQ(3.0F, external_output[0]);
    EXPECT_FLOAT_EQ(6.0F, external_output[kExtent - 1U]);

    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(inline_image.data(), static_cast<std::uint32_t>(inline_image.size()), &blob));
    Prepared inline_prepared;
    ASSERT_TRUE(prepare_tables(&blob, &inline_prepared));
    EXPECT_EQ(0U, inline_prepared.plan.external_count);
    EXPECT_EQ(kPayloadBytes, inline_prepared.plan.state_bytes);
    std::vector<std::uint8_t> inline_state_bytes(4096U, 0U);
    std::vector<std::uint8_t> inline_workspace_bytes(4096U, 0U);
    infr_state_region inline_state{};
    infr_workspace inline_workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&inline_state, inline_state_bytes.data(), inline_state_bytes.size()));
    ASSERT_EQ(INFR_OK,
              infr_workspace_init(&inline_workspace, inline_workspace_bytes.data(), inline_workspace_bytes.size()));
    infr_graph inline_graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&inline_graph, INFR_GRAPH_EVAL, inline_prepared.slots.data(),
                                       inline_prepared.plan.slot_count, inline_prepared.nodes.data(),
                                       inline_prepared.plan.node_count, &inline_workspace, nullptr, &inline_state));
    EXPECT_EQ(kPayloadBytes, infr_state_used(&inline_state));
    EXPECT_EQ(1, infr_blob_graph_constants_plan(&blob, nullptr, &inline_graph));
}
