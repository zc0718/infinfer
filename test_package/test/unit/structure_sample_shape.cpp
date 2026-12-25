// Conan::ImportStart
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/format/blob_graph.h>
#include <infinfer/format/container.h>
#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/activation.h>
#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/graph_exec.h>
#include <infinfer/runtime/state.h>
#include <infinfer/runtime/workspace.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file structure_sample_shape.cpp
 * @brief [en] Structure classes D and E: `gather` (data-dependent indexed
 *            read with a fixed out-of-bounds policy) and the bounded shape
 *            table (plan-time shape binding over a static graph).
 * @brief [zh] 结构 D、E 两类：`gather`（带固定越界策略的数据相关索引读取）
 *            与有界形状表（对静态图做计划期形状绑定）。
 *
 * @note [en] The committed fixtures `resources/format/sample_min.infr` and
 *            `resources/format/shape_min.infr` are emitted by
 *            `.github/project/qa/prep/emit_structure_sample.py` and
 *            `.github/project/qa/prep/emit_structure_shape.py`. The suites check
 *            the self-description, the reference arithmetic, the declared
 *            out-of-bounds policy and the named refusals.
 * @note [zh] 两份已提交夹具 `resources/format/sample_min.infr` 与
 *            `resources/format/shape_min.infr` 由
 *            `.github/project/qa/prep/emit_structure_sample.py` 与
 *            `.github/project/qa/prep/emit_structure_shape.py` 生成。本套用例
 *            检查自描述、参考算术、声明的越界策略与具名拒绝。
 * @since 0.1.0
 */

namespace {

using Bytes = std::vector<std::uint8_t>;

constexpr std::uint32_t kSampleSlots = 3U;
constexpr std::uint32_t kSampleNodes = 4U;
constexpr std::uint32_t kSampleDataSlot = 0U;
constexpr std::uint32_t kSampleIndexSlot = 1U;
constexpr std::uint32_t kSampleYSlot = 2U;
constexpr std::uint32_t kSampleRows = 2U;
constexpr std::uint32_t kSampleCols = 5U;
constexpr std::uint32_t kSampleCount = 4U;
/* Non-square data rectangle: a row/column transpose cannot accidentally pass. */
constexpr float kSampleData[kSampleRows * kSampleCols] = {1.0F,  2.0F,  3.0F,  4.0F,  5.0F,
                                                          10.0F, 20.0F, 30.0F, 40.0F, 50.0F};
constexpr std::int32_t kSampleCoords[kSampleCount * 2U] = {0, 0, 1, 4, 0, 2, 1, 1};
constexpr float kSampleReference[kSampleCount] = {1.0F, 50.0F, 3.0F, 20.0F};

Bytes read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return Bytes((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

std::string fixture_path(const char* name) {
#ifdef RESOURCES_PATH
    return std::string(RESOURCES_PATH) + "/format/" + name;
#else
    return std::string("resources/format/") + name;
#endif
}

struct SelfDescription {
    bool graph_feature = false;
    std::uint32_t graph_version = 0U;
    std::vector<std::string> ops;
    std::vector<std::string> dtypes;
    std::vector<std::string> features;
};

bool read_description(const Bytes& image, SelfDescription* out) {
    infr_container container{};
    const char* why = nullptr;
    if (infr_container_open(&container, image.data(), static_cast<std::uint32_t>(image.size()),
                            &why) != INFR_OK) {
        return false;
    }
    if (infr_container_check_requirements(&container, nullptr, &why) != INFR_OK) {
        return false;
    }
    std::uint32_t count = 0U;
    if (infr_container_meta_count(&container, &count, &why) != INFR_OK) {
        return false;
    }
    for (std::uint32_t index = 0U; index < count; ++index) {
        infr_meta_record record{};
        if (infr_container_meta_at(&container, index, &record, &why) != INFR_OK) {
            return false;
        }
        const std::string name(record.name, record.name_len);
        if ((record.kind == INFR_META_REQUIRE_FEATURE) && (name == "graph")) {
            out->graph_feature = true;
            out->graph_version = record.version;
        }
        if (record.kind == INFR_META_REQUIRE_FEATURE) {
            out->features.push_back(name);
        }
        if (record.kind == INFR_META_REQUIRE_OP) {
            out->ops.push_back(name);
        }
        if (record.kind == INFR_META_REQUIRE_DTYPE) {
            out->dtypes.push_back(name);
        }
    }
    return true;
}

/* One fixture opened, planned, built and initialised. The tables the graph
 * points at stay owned here so the pointer fields in `infr_graph` do not
 * dangle. */
struct Fixture {
    infr_blob_graph blob{};
    infr_blob_plan plan{};
    std::vector<infr_graph_slot> slots;
    std::vector<infr_graph_node> nodes;
    std::vector<std::uint32_t> edges;
    std::vector<std::uint64_t> params;
    std::vector<std::uint8_t> state_bytes;
    std::vector<std::uint8_t> workspace_bytes;
    infr_state_region state{};
    infr_workspace workspace{};
    infr_graph graph{};
    int constants = 0;

    bool load(const Bytes& image, std::uint32_t extra_workspace = 512U) {
        if (image.empty() ||
            (infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob) !=
             INFR_OK) ||
            (infr_blob_graph_plan(&blob, &plan) != INFR_OK)) {
            return false;
        }
        slots.assign(plan.slot_count, infr_graph_slot{});
        nodes.assign(plan.node_count, infr_graph_node{});
        edges.assign(plan.edge_count, 0U);
        if (plan.param_bytes != 0U) {
            params.assign((plan.param_bytes + 7U) / 8U, 0U);
        }
        if (infr_blob_graph_build(&blob, slots.data(), plan.slot_count, nodes.data(),
                                  plan.node_count, edges.data(), plan.edge_count,
                                  plan.param_bytes != 0U ? params.data() : nullptr,
                                  plan.param_bytes) != INFR_OK) {
            return false;
        }
        state_bytes.assign(plan.state_bytes + 32U, 0U);
        workspace_bytes.assign(plan.workspace_bytes + extra_workspace, 0U);
        if ((infr_state_init(&state, state_bytes.data(), state_bytes.size()) != INFR_OK) ||
            (infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()) !=
             INFR_OK)) {
            return false;
        }
        if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(),
                            plan.node_count, &workspace, nullptr, &state) != INFR_OK) {
            return false;
        }
        constants = infr_blob_graph_constants(&blob, &graph);
        return constants >= 0;
    }
};

/* A gather node built straight from a slot table, so each refusal is a single
 * change to one declared property. */
struct GatherHarness {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(4096U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[3]{};
    std::uint32_t inputs[2] = {0U, 1U};
    std::uint32_t outputs[1] = {2U};
    infr_graph_node node{};
    infr_graph graph{};

    static void set_shape(infr_graph_slot& slot, infr_dtype dtype, std::uint32_t rank,
                          const std::uint32_t* dims) {
        slot.dtype = dtype;
        slot.shape.rank = rank;
        std::uint32_t elements = 1U;
        for (std::uint32_t axis = 0U; axis < rank; ++axis) {
            slot.shape.dims[axis] = dims[axis];
            elements *= dims[axis];
        }
        slot.shape.elem_count = elements;
        slot.elem_count = elements;
    }

    void describe() {
        const std::uint32_t data_dims[2] = {kSampleRows, kSampleCols};
        const std::uint32_t index_dims[2] = {kSampleCount, 2U};
        const std::uint32_t out_dims[1] = {kSampleCount};
        set_shape(slots[0], INFR_DTYPE_F32, 2U, data_dims);
        set_shape(slots[1], INFR_DTYPE_I32, 2U, index_dims);
        set_shape(slots[2], INFR_DTYPE_F32, 1U, out_dims);
    }

    infr_status init() {
        node.op = "gather";
        node.inputs = inputs;
        node.input_count = 2U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = nullptr;
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        return infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace,
                               nullptr, nullptr);
    }
};

} // namespace

TEST(StructureSample, MinimumFixtureGathersAndZeroFillsOutOfBounds) {
    const Bytes image = read_bytes(fixture_path("sample_min.infr"));
    ASSERT_FALSE(image.empty())
        << "emit the fixture with .github/project/qa/prep/emit_structure_sample.py";

    SelfDescription description;
    ASSERT_TRUE(read_description(image, &description));
    EXPECT_TRUE(description.graph_feature);
    EXPECT_EQ(8U, description.graph_version) << "the fixture is a v8 graph and must declare feature graph@8";
    EXPECT_NE(description.ops.end(), std::find(description.ops.begin(), description.ops.end(), "gather"));
    EXPECT_NE(description.dtypes.end(), std::find(description.dtypes.begin(), description.dtypes.end(), "f32"));
    EXPECT_NE(description.dtypes.end(), std::find(description.dtypes.begin(), description.dtypes.end(), "i32"))
        << "the coordinate operand is an int32 slot and must be declared as one";

    Fixture fixture;
    ASSERT_TRUE(fixture.load(image));
    EXPECT_EQ(kSampleSlots, fixture.plan.slot_count);
    EXPECT_EQ(kSampleNodes, fixture.plan.node_count);
    EXPECT_EQ(0, fixture.constants) << "all three slots are runtime buffers";
    EXPECT_EQ(0U, fixture.plan.state_bytes);
    /* data [2,5] f32 = 40 B, index [4,2] i32 = 32 B, y [4] f32 = 16 B. */
    EXPECT_EQ(88U, fixture.plan.workspace_bytes);

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    auto* data = static_cast<float*>(infr_graph_slot_data(&fixture.graph, kSampleDataSlot));
    auto* index = static_cast<std::int32_t*>(infr_graph_slot_data(&fixture.graph, kSampleIndexSlot));
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&fixture.graph, kSampleYSlot));
    ASSERT_NE(nullptr, data);
    ASSERT_NE(nullptr, index);
    ASSERT_NE(nullptr, y);
    for (std::uint32_t i = 0U; i < (kSampleRows * kSampleCols); ++i) {
        data[i] = kSampleData[i];
    }
    for (std::uint32_t i = 0U; i < (kSampleCount * 2U); ++i) {
        index[i] = kSampleCoords[i];
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&fixture.graph));
    for (std::uint32_t i = 0U; i < kSampleCount; ++i) {
        EXPECT_FLOAT_EQ(kSampleReference[i], y[i]) << "element " << i;
    }

    /* Declared out-of-bounds policy: every pair outside [rows, cols) -- negative
     * or past the far edge -- writes exactly zero. It neither clamps to the
     * edge element nor wraps to the other row. */
    const std::int32_t outside[kSampleCount * 2U] = {-1, 0, 2, 0, 0, 5, 1, -1};
    for (std::uint32_t i = 0U; i < (kSampleCount * 2U); ++i) {
        index[i] = outside[i];
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&fixture.graph));
    for (std::uint32_t i = 0U; i < kSampleCount; ++i) {
        EXPECT_FLOAT_EQ(0.0F, y[i]) << "outside pair " << i;
    }

    /* Mixed inside/outside: only the in-range pairs read the rectangle. */
    const std::int32_t mixed[kSampleCount * 2U] = {1, 4, 1, 999, 0, -7, 0, 4};
    const float mixed_reference[kSampleCount] = {50.0F, 0.0F, 0.0F, 5.0F};
    for (std::uint32_t i = 0U; i < (kSampleCount * 2U); ++i) {
        index[i] = mixed[i];
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&fixture.graph));
    for (std::uint32_t i = 0U; i < kSampleCount; ++i) {
        EXPECT_FLOAT_EQ(mixed_reference[i], y[i]) << "mixed pair " << i;
    }

    /* The read never writes the data rectangle. */
    for (std::uint32_t i = 0U; i < (kSampleRows * kSampleCols); ++i) {
        EXPECT_FLOAT_EQ(kSampleData[i], data[i]) << "data element " << i;
    }
}

TEST(StructureSample, IllegalCoordinateTypeAndMalformedShapesAreRefused) {
    GatherHarness harness;
    harness.describe();
    EXPECT_EQ(INFR_OK, harness.init());

    /* A coordinate operand that is not int32 is a caller error, not an
     * unsupported dtype: the row declares int32 coordinates. */
    harness.describe();
    harness.slots[1].dtype = INFR_DTYPE_F32;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init());

    /* Only fp32 data/output is declared for this row. */
    harness.describe();
    harness.slots[0].dtype = INFR_DTYPE_F16;
    harness.slots[2].dtype = INFR_DTYPE_F16;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, harness.init());

    /* The data operand is a rank-2 rectangle. */
    harness.describe();
    harness.slots[0].shape.rank = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init());

    /* Coordinates are a [count, 2] table, not a flat list. */
    harness.describe();
    harness.slots[1].shape.rank = 1U;
    harness.slots[1].shape.dims[0] = kSampleCount * 2U;
    harness.slots[1].shape.dims[1] = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init());

    /* A coordinate row that does not name (row, col) is a shape mismatch. */
    harness.describe();
    harness.slots[1].shape.dims[1] = 3U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init());

    /* The static output shape is one float per coordinate pair. */
    harness.describe();
    harness.slots[2].shape.dims[0] = kSampleCount - 1U;
    harness.slots[2].shape.elem_count = kSampleCount - 1U;
    harness.slots[2].elem_count = kSampleCount - 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init());

    /* A slot table mutated after init is refused at run time instead of
     * reading with a coordinate table the output cannot hold. */
    GatherHarness live;
    live.describe();
    ASSERT_EQ(INFR_OK, live.init());
    live.slots[1].shape.dims[0] = kSampleCount + 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_forward(&live.graph));
}

namespace {

constexpr std::uint32_t kShapeSlots = 3U;
constexpr std::uint32_t kShapeNodes = 4U;
constexpr std::uint32_t kShapeEdges = 6U;
constexpr std::uint32_t kShapeSmall = 4U;
constexpr std::uint32_t kShapeLarge = 2048U;
constexpr std::uint32_t kShapeSmallWorkspace = 48U;
constexpr std::uint32_t kShapeLargeWorkspace = 24576U;
/* `metadata.json` build_profiles budgets: cortex-m23-32k declares 16384 B of
 * arena, cortex-m4-qemu 65536 B. The large shape is above the small MCU cap
 * and inside the larger one -- the profile difference the fixture exists to
 * show. */
constexpr std::uint32_t kM23ArenaBytes = 16384U;
constexpr std::uint32_t kM4ArenaBytes = 65536U;

bool meta_payload_of(const Bytes& image, Bytes* meta) {
    infr_container container{};
    if (infr_container_open(&container, image.data(), static_cast<std::uint32_t>(image.size()),
                            nullptr) != INFR_OK) {
        return false;
    }
    infr_container_section section{};
    if (infr_container_find_section(&container, INFR_SECTION_META, &section) != INFR_OK) {
        return false;
    }
    meta->assign(section.data, section.data + section.size);
    return true;
}

bool rebuild_with_meta(const Bytes& image, const Bytes& meta, Bytes* out) {
    infr_container container{};
    if (infr_container_open(&container, image.data(), static_cast<std::uint32_t>(image.size()),
                            nullptr) != INFR_OK) {
        return false;
    }
    infr_container_section graph{};
    if (infr_container_find_section(&container, INFR_SECTION_GRAPH, &graph) != INFR_OK) {
        return false;
    }
    infr_container_input sections[2]{};
    sections[0].type = INFR_SECTION_META;
    sections[0].flags = 1U;
    sections[0].data = meta.data();
    sections[0].size = static_cast<std::uint32_t>(meta.size());
    sections[1].type = INFR_SECTION_GRAPH;
    sections[1].flags = 1U;
    sections[1].data = graph.data;
    sections[1].size = graph.size;
    const std::uint32_t required = infr_container_required(sections, 2U);
    if (required == 0U) {
        return false;
    }
    out->assign(required, 0U);
    std::uint32_t written = 0U;
    return (infr_container_build(out->data(), required, sections, 2U, &written, nullptr) == INFR_OK) &&
           (written == required);
}

bool find_magic(const Bytes& haystack, const char* magic, std::size_t* at) {
    const auto found = std::search(haystack.begin(), haystack.end(), magic, magic + 8);
    if (found == haystack.end()) {
        return false;
    }
    *at = static_cast<std::size_t>(found - haystack.begin());
    return true;
}

void put_u16_at(Bytes& bytes, std::size_t at, std::uint16_t value) {
    bytes[at] = static_cast<std::uint8_t>(value & 0xFFU);
    bytes[at + 1U] = static_cast<std::uint8_t>((value >> 8) & 0xFFU);
}

void put_u32_at(Bytes& bytes, std::size_t at, std::uint32_t value) {
    for (std::size_t i = 0U; i < 4U; ++i) {
        bytes[at + i] = static_cast<std::uint8_t>((value >> (8U * i)) & 0xFFU);
    }
}

struct ShapeRun {
    infr_blob_plan plan{};
    std::vector<infr_graph_slot> slots;
    std::vector<infr_graph_node> nodes;
    std::vector<std::uint32_t> edges;
    std::vector<std::uint64_t> params;
    std::vector<std::uint8_t> state_bytes;
    std::vector<std::uint8_t> workspace_bytes;
    infr_state_region state{};
    infr_workspace workspace{};
    infr_graph graph{};

    bool build(const infr_blob_graph& blob, std::uint32_t shape_index) {
        if (infr_blob_graph_plan_shape(&blob, shape_index, &plan) != INFR_OK) {
            return false;
        }
        slots.assign(plan.slot_count, infr_graph_slot{});
        nodes.assign(plan.node_count, infr_graph_node{});
        edges.assign(plan.edge_count, 0U);
        if (plan.param_bytes != 0U) {
            params.assign((plan.param_bytes + 7U) / 8U, 0U);
        }
        if (infr_blob_graph_build_shape(&blob, shape_index, slots.data(), plan.slot_count,
                                        nodes.data(), plan.node_count, edges.data(), plan.edge_count,
                                        plan.param_bytes != 0U ? params.data() : nullptr,
                                        plan.param_bytes) != INFR_OK) {
            return false;
        }
        state_bytes.assign(plan.state_bytes + 32U, 0U);
        workspace_bytes.assign(plan.workspace_bytes + 512U, 0U);
        if ((infr_state_init(&state, state_bytes.data(), state_bytes.size()) != INFR_OK) ||
            (infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()) != INFR_OK)) {
            return false;
        }
        return infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(),
                               plan.node_count, &workspace, nullptr, &state) == INFR_OK;
    }
};

} // namespace

TEST(StructureShape, TwoShapesPlanBuildAndExecuteLikeTheReference) {
    const Bytes image = read_bytes(fixture_path("shape_min.infr"));
    ASSERT_FALSE(image.empty())
        << "emit the fixture with .github/project/qa/prep/emit_structure_shape.py";

    SelfDescription description;
    ASSERT_TRUE(read_description(image, &description));
    EXPECT_TRUE(description.graph_feature);
    EXPECT_EQ(8U, description.graph_version);
    EXPECT_NE(description.features.end(),
              std::find(description.features.begin(), description.features.end(), "shape_table"));
    EXPECT_NE(description.ops.end(), std::find(description.ops.begin(), description.ops.end(), "add"));
    EXPECT_NE(description.dtypes.end(), std::find(description.dtypes.begin(), description.dtypes.end(), "f32"));

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));

    std::uint32_t shape_count = 0U;
    ASSERT_EQ(INFR_OK, infr_blob_graph_shape_count(&blob, &shape_count));
    EXPECT_EQ(2U, shape_count) << "shape_min declares the small and large allowed shapes";

    /* Without a bound shape the unbound entry points refuse with a named status
     * instead of silently planning the base slot geometry. */
    infr_blob_plan unbound{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan(&blob, &unbound));
    infr_plan_preflight preflight{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_preflight(&blob, &preflight));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build(&blob, nullptr, 0U, nullptr, 0U, nullptr, 0U, nullptr, 0U));
    infr_plan_report report{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build_plan(&blob, nullptr, nullptr, 0U, nullptr, 0U, nullptr, 0U, nullptr, 0U));
    {
        const std::uint32_t needed = infr_blob_graph_ref_capacity(&blob);
        std::vector<infr_graph_slot> rt_slots(kShapeSlots);
        std::vector<infr_graph_node> rt_nodes(kShapeNodes);
        std::vector<std::uint32_t> rt_refs(needed, 0U);
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
                  infr_blob_graph_to_runtime(&blob, rt_slots.data(), rt_nodes.data(), rt_refs.data(), needed));
    }

    ASSERT_EQ(INFR_OK, infr_kernel_init());

    /* Shape 0: the small allowed shape [4]. */
    ShapeRun small;
    ASSERT_TRUE(small.build(blob, 0U));
    EXPECT_EQ(kShapeSlots, small.plan.slot_count);
    EXPECT_EQ(kShapeNodes, small.plan.node_count);
    EXPECT_EQ(kShapeEdges, small.plan.edge_count);
    EXPECT_EQ(0U, small.plan.state_bytes);
    EXPECT_EQ(kShapeSmallWorkspace, small.plan.workspace_bytes);
    for (std::uint32_t slot = 0U; slot < kShapeSlots; ++slot) {
        EXPECT_EQ(1U, small.slots[slot].shape.rank);
        EXPECT_EQ(kShapeSmall, small.slots[slot].shape.dims[0]) << "slot " << slot;
        EXPECT_EQ(kShapeSmall, small.slots[slot].elem_count) << "slot " << slot;
    }
    auto* x = static_cast<float*>(infr_graph_slot_data(&small.graph, 0U));
    auto* z = static_cast<float*>(infr_graph_slot_data(&small.graph, 1U));
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&small.graph, 2U));
    ASSERT_NE(nullptr, x);
    ASSERT_NE(nullptr, z);
    ASSERT_NE(nullptr, y);
    for (std::uint32_t i = 0U; i < kShapeSmall; ++i) {
        x[i] = static_cast<float>(i) + 1.0F;
        z[i] = static_cast<float>(i) * 10.0F;
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&small.graph));
    for (std::uint32_t i = 0U; i < kShapeSmall; ++i) {
        EXPECT_FLOAT_EQ((static_cast<float>(i) + 1.0F) + (static_cast<float>(i) * 10.0F), y[i])
            << "element " << i;
    }
    EXPECT_EQ(kShapeSmallWorkspace, infr_workspace_used(&small.workspace));

    /* Shape 1: the large allowed shape [2048] over the same static graph. */
    ShapeRun large;
    ASSERT_TRUE(large.build(blob, 1U));
    EXPECT_EQ(kShapeSlots, large.plan.slot_count);
    EXPECT_EQ(kShapeNodes, large.plan.node_count);
    EXPECT_EQ(0U, large.plan.state_bytes);
    EXPECT_EQ(kShapeLargeWorkspace, large.plan.workspace_bytes);
    EXPECT_GT(large.plan.workspace_bytes, kM23ArenaBytes) << "cortex-m23-32k arena cap is 16384 B";
    EXPECT_LE(large.plan.workspace_bytes, kM4ArenaBytes) << "cortex-m4-qemu arena cap is 65536 B";
    for (std::uint32_t slot = 0U; slot < kShapeSlots; ++slot) {
        EXPECT_EQ(1U, large.slots[slot].shape.rank);
        EXPECT_EQ(kShapeLarge, large.slots[slot].shape.dims[0]) << "slot " << slot;
        EXPECT_EQ(kShapeLarge, large.slots[slot].elem_count) << "slot " << slot;
    }
    auto* lx = static_cast<float*>(infr_graph_slot_data(&large.graph, 0U));
    auto* lz = static_cast<float*>(infr_graph_slot_data(&large.graph, 1U));
    const auto* ly = static_cast<const float*>(infr_graph_slot_data(&large.graph, 2U));
    ASSERT_NE(nullptr, lx);
    ASSERT_NE(nullptr, lz);
    ASSERT_NE(nullptr, ly);
    for (std::uint32_t i = 0U; i < kShapeLarge; ++i) {
        lx[i] = static_cast<float>(i);
        lz[i] = 1.0F;
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&large.graph));
    for (std::uint32_t i = 0U; i < kShapeLarge; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(i) + 1.0F, ly[i]) << "element " << i;
    }
    EXPECT_EQ(kShapeLargeWorkspace, infr_workspace_used(&large.workspace));

    /* Binding shape 1 did not disturb the small shape's layout. */
    infr_blob_plan again{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_shape(&blob, 0U, &again));
    EXPECT_EQ(kShapeSmallWorkspace, again.workspace_bytes);
}

TEST(StructureShape, OutOfTableAndMalformedShapeTablesAreRefused) {
    const Bytes image = read_bytes(fixture_path("shape_min.infr"));
    ASSERT_FALSE(image.empty())
        << "emit the fixture with .github/project/qa/prep/emit_structure_shape.py";

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));

    /* A shape index outside the allowed table is refused, not clamped to the
     * last entry. */
    infr_blob_plan plan{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_shape(&blob, 2U, &plan));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_shape(&blob, 0xFFFFFFFFU, &plan));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build_shape(&blob, 2U, nullptr, 0U, nullptr, 0U, nullptr, 0U, nullptr, 0U));

    /* Null and unopened arguments on the shape entry points. */
    infr_blob_graph unopened{};
    std::uint32_t shapes = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_shape_count(nullptr, &shapes));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_shape_count(&blob, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_shape_count(&unopened, &shapes));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_shape(nullptr, 0U, &plan));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_shape(&blob, 0U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_blob_graph_plan_shape(&unopened, 0U, &plan));

    /* Capacity and storage errors on the bound build. */
    infr_blob_plan small_plan{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan_shape(&blob, 0U, &small_plan));
    std::vector<infr_graph_slot> slots(small_plan.slot_count);
    std::vector<infr_graph_node> nodes(small_plan.node_count);
    std::vector<std::uint32_t> edges(small_plan.edge_count);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build_shape(&blob, 0U, nullptr, small_plan.slot_count, nodes.data(),
                                          small_plan.node_count, edges.data(), small_plan.edge_count, nullptr, 0U));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_blob_graph_build_shape(&blob, 0U, slots.data(), small_plan.slot_count - 1U, nodes.data(),
                                          small_plan.node_count, edges.data(), small_plan.edge_count, nullptr, 0U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build_shape(nullptr, 0U, slots.data(), small_plan.slot_count, nodes.data(),
                                          small_plan.node_count, edges.data(), small_plan.edge_count, nullptr, 0U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_blob_graph_build_shape(&unopened, 0U, slots.data(), small_plan.slot_count, nodes.data(),
                                          small_plan.node_count, edges.data(), small_plan.edge_count, nullptr, 0U));

    /* An older fixed-shape artifact has no shape table: the shape entry points
     * say so by name while its ordinary plan still works. */
    const Bytes sample = read_bytes(fixture_path("sample_min.infr"));
    ASSERT_FALSE(sample.empty());
    infr_blob_graph fixed{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(sample.data(), static_cast<std::uint32_t>(sample.size()), &fixed));
    std::uint32_t count = 0U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_shape_count(&fixed, &count));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan_shape(&fixed, 0U, &plan));
    EXPECT_EQ(INFR_OK, infr_blob_graph_plan(&fixed, &plan));
    {
        infr_container fixed_container{};
        ASSERT_EQ(INFR_OK, infr_container_open(&fixed_container, sample.data(),
                                               static_cast<std::uint32_t>(sample.size()), nullptr));
        std::uint32_t overrides = 0U;
        infr_shape_override entry{};
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_shape_table_count(&fixed_container, &overrides, nullptr));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_shape_slot_count(&fixed_container, 0U, &overrides, nullptr));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_shape_slot_at(&fixed_container, 0U, 0U, &entry, nullptr));
    }

    /* The graph section alone is a bare fixed-shape graph: no shape table, and
     * its base slot geometry plans unchanged. */
    infr_container container{};
    ASSERT_EQ(INFR_OK, infr_container_open(&container, image.data(), static_cast<std::uint32_t>(image.size()),
                                           nullptr));
    infr_container_section graph{};
    ASSERT_EQ(INFR_OK, infr_container_find_section(&container, INFR_SECTION_GRAPH, &graph));
    infr_blob_graph bare{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_open(graph.data, graph.size, &bare));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_shape_count(&bare, &count));
    EXPECT_EQ(INFR_OK, infr_blob_graph_plan(&bare, &plan));
    EXPECT_EQ(kShapeSmallWorkspace, plan.workspace_bytes);

    /* Malformed tables built from the committed fixture: every mutation keeps
     * the INFRMETA framing intact and only breaks the shape table payload. */
    Bytes meta;
    ASSERT_TRUE(meta_payload_of(image, &meta));
    std::size_t at = 0U;
    ASSERT_TRUE(find_magic(meta, "INFRCHPS", &at));
    const std::size_t schema_at = at + 8U;
    const std::size_t entry_count_at = at + 12U;
    const std::size_t first_override_at = at + 16U + 4U;
    /* Entry 1 starts after entry 0's override count and three overrides. */
    const std::size_t entry1_count_at = at + 16U + 4U + (3U * 24U);
    /* The shape_table record is the last META record; its 12-byte header is
     * preceded by the 6-byte "shapes" name and its u32 payload_len is 8 bytes
     * into that header. */
    ASSERT_EQ(168U, meta.size() - at) << "shape table payload is the tail of META";
    const std::size_t record_payload_len_at = at - 10U;

    auto expect_count = [&image](const Bytes& meta_bytes, infr_status status) {
        Bytes rebuilt;
        EXPECT_TRUE(rebuild_with_meta(image, meta_bytes, &rebuilt));
        infr_container parsed{};
        EXPECT_EQ(INFR_OK, infr_container_open(&parsed, rebuilt.data(), static_cast<std::uint32_t>(rebuilt.size()),
                                               nullptr));
        std::uint32_t shapes = 0U;
        EXPECT_EQ(status, infr_container_shape_table_count(&parsed, &shapes, nullptr));
    };

    {
        Bytes mutated = meta;
        put_u16_at(mutated, schema_at, 2U);
        expect_count(mutated, INFR_ERR_UNSUPPORTED);
        Bytes rebuilt;
        ASSERT_TRUE(rebuild_with_meta(image, mutated, &rebuilt));
        infr_blob_graph refused{};
        EXPECT_EQ(INFR_ERR_UNSUPPORTED,
                  infr_blob_graph_open(rebuilt.data(), static_cast<std::uint32_t>(rebuilt.size()), &refused));
    }
    {
        Bytes mutated = meta;
        put_u32_at(mutated, entry_count_at, 3U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        Bytes mutated = meta;
        put_u32_at(mutated, entry_count_at, 0U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        Bytes mutated = meta;
        put_u32_at(mutated, entry_count_at, 17U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        Bytes mutated = meta;
        /* Override 0 dims[0] is 8 bytes into the 24-byte override record. */
        put_u32_at(mutated, first_override_at + 8U, 0U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        /* The third override of entry 0 names slot 3, which the 3-slot graph
         * does not have: the container parser accepts the table (it does not
         * read the graph) and blob_graph_open refuses the cross-reference. */
        Bytes mutated = meta;
        put_u32_at(mutated, first_override_at + (2U * 24U), 3U);
        expect_count(mutated, INFR_OK);
        Bytes rebuilt;
        ASSERT_TRUE(rebuild_with_meta(image, mutated, &rebuilt));
        infr_blob_graph refused{};
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
                  infr_blob_graph_open(rebuilt.data(), static_cast<std::uint32_t>(rebuilt.size()), &refused));
    }
    {
        Bytes mutated = meta;
        /* Rank 0 is outside 1..4. */
        put_u32_at(mutated, first_override_at + 4U, 0U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        Bytes mutated = meta;
        /* The first override is rank 1, so dims[1] is a padding word and must be
         * zero; 5 there is malformed rather than ignored. */
        put_u32_at(mutated, first_override_at + 12U, 5U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        Bytes mutated = meta;
        /* Overrides must be in strictly ascending slot order: repeating slot 0 on
         * the second override breaks that canonical order. */
        put_u32_at(mutated, first_override_at + 24U, 0U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        Bytes mutated = meta;
        put_u16_at(mutated, at + 10U, 15U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        Bytes mutated = meta;
        mutated[at] = static_cast<std::uint8_t>('X');
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        Bytes mutated = meta;
        put_u32_at(mutated, entry1_count_at, 4U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        Bytes mutated = meta;
        put_u32_at(mutated, first_override_at + 4U, 2U);
        put_u32_at(mutated, first_override_at + 8U, 0xFFFFFFFFU);
        put_u32_at(mutated, first_override_at + 12U, 0xFFFFFFFFU);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        /* Truncated header: payload_len says 8 and the META payload ends there. */
        Bytes mutated(meta.begin(), meta.begin() + static_cast<std::ptrdiff_t>(at + 8U));
        put_u32_at(mutated, record_payload_len_at, 8U);
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }
    {
        /* One trailing byte after the table is still malformed, not ignored. */
        Bytes mutated = meta;
        mutated.push_back(0U);
        put_u32_at(mutated, record_payload_len_at, static_cast<std::uint32_t>(mutated.size() - at));
        expect_count(mutated, INFR_ERR_INVALID_ARGUMENT);
    }

    /* Container accessor bounds on a well-formed table. */
    {
        Bytes rebuilt;
        ASSERT_TRUE(rebuild_with_meta(image, meta, &rebuilt));
        infr_container valid{};
        ASSERT_EQ(INFR_OK, infr_container_open(&valid, rebuilt.data(), static_cast<std::uint32_t>(rebuilt.size()),
                                               nullptr));
        std::uint32_t entries = 0U;
        std::uint32_t overrides = 0U;
        infr_shape_override entry{};
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_table_count(nullptr, &entries, nullptr));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_table_count(&valid, nullptr, nullptr));
        ASSERT_EQ(INFR_OK, infr_container_shape_table_count(&valid, &entries, nullptr));
        EXPECT_EQ(2U, entries);
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_slot_count(&valid, 2U, &overrides, nullptr));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_slot_count(&valid, 0U, nullptr, nullptr));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_slot_count(nullptr, 0U, &overrides, nullptr));
        ASSERT_EQ(INFR_OK, infr_container_shape_slot_count(&valid, 0U, &overrides, nullptr));
        EXPECT_EQ(kShapeSlots, overrides);
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_slot_at(&valid, 0U, 3U, &entry, nullptr));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_slot_at(&valid, 0U, 0U, nullptr, nullptr));
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_slot_at(nullptr, 0U, 0U, &entry, nullptr));
        const char* why = "unchanged";
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_table_count(&valid, nullptr, &why));
        EXPECT_STREQ("null argument", why);
        why = "unchanged";
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_slot_count(&valid, 0U, nullptr, &why));
        EXPECT_STREQ("null argument", why);
        why = "unchanged";
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_slot_at(&valid, 0U, 0U, nullptr, &why));
        EXPECT_STREQ("null argument", why);
        EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_shape_slot_at(&valid, 2U, 0U, &entry, nullptr));
        ASSERT_EQ(INFR_OK, infr_container_shape_slot_at(&valid, 1U, 2U, &entry, nullptr));
        EXPECT_EQ(2U, entry.slot_index);
        EXPECT_EQ(1U, entry.rank);
        EXPECT_EQ(kShapeLarge, entry.dims[0]);
        EXPECT_EQ(0U, entry.dims[1]);
    }

    /* Accessors on a table whose schema is newer than the reader know report the
     * unsupported schema rather than a shape count. */
    {
        Bytes mutated = meta;
        put_u16_at(mutated, schema_at, 2U);
        Bytes rebuilt;
        ASSERT_TRUE(rebuild_with_meta(image, mutated, &rebuilt));
        infr_container newer{};
        ASSERT_EQ(INFR_OK, infr_container_open(&newer, rebuilt.data(), static_cast<std::uint32_t>(rebuilt.size()),
                                               nullptr));
        std::uint32_t overrides = 0U;
        infr_shape_override entry{};
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_shape_slot_count(&newer, 0U, &overrides, nullptr));
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_shape_slot_at(&newer, 0U, 0U, &entry, nullptr));
    }

    /* A container with only a GRAPH section has no self-description at all: the
     * shape-table query reports absence, not a malformed table. */
    {
        infr_container_input sections[1]{};
        sections[0].type = INFR_SECTION_GRAPH;
        sections[0].flags = 1U;
        sections[0].data = graph.data;
        sections[0].size = graph.size;
        const std::uint32_t required = infr_container_required(sections, 1U);
        ASSERT_GT(required, 0U);
        Bytes graph_only(required, 0U);
        std::uint32_t written = 0U;
        ASSERT_EQ(INFR_OK, infr_container_build(graph_only.data(), required, sections, 1U, &written, nullptr));
        infr_container parsed{};
        ASSERT_EQ(INFR_OK, infr_container_open(&parsed, graph_only.data(), static_cast<std::uint32_t>(graph_only.size()),
                                               nullptr));
        std::uint32_t entries = 0U;
        EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_shape_table_count(&parsed, &entries, nullptr));
    }
}
