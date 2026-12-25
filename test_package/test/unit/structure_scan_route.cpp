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
 * @file structure_scan_route.cpp
 * @brief [en] Structure classes B and C: `stateful_scan` (a bounded recurrence
 *            over rows) and `sparse_conditional` (a top-1 gate over branches).
 * @brief [zh] 结构 B、C 两类：`stateful_scan`（跨行的有界递推）与
 *            `sparse_conditional`（分支上的 top-1 门控）。
 *
 * @note [en] The two committed fixtures `resources/format/scan_min.infr` and
 *            `resources/format/route_min.infr` are emitted by
 *            `.github/project/qa/prep/emit_structure_scan.py` and
 *            `.github/project/qa/prep/emit_structure_route.py`. Each suite
 * checks the self-description, the reference arithmetic and the declared
 *            bounds, and that a graph violating a bound is refused by name
 * rather than clamped.
 * @note [zh] 两份已提交夹具 `resources/format/scan_min.infr` 与
 *            `resources/format/route_min.infr` 由
 *            `.github/project/qa/prep/emit_structure_scan.py` 与
 *            `.github/project/qa/prep/emit_structure_route.py`
 * 生成。两套用例检查
 *            自描述、参考算术与声明的界，以及违反界的图会按名字被拒而不是被截断。
 * @since 0.1.0
 */

namespace {

using Bytes = std::vector<std::uint8_t>;

constexpr std::uint32_t kScanSteps = 4U;
constexpr std::uint32_t kScanState = 2U;
constexpr std::uint32_t kScanSlots = 5U;
constexpr std::uint32_t kScanNodes = 3U;
constexpr std::uint32_t kScanXSlot = 0U;
constexpr std::uint32_t kScanYSlot = 4U;
constexpr float kScanA[kScanState] = {0.5F, 0.25F};
constexpr float kScanB[kScanState] = {2.0F, 0.5F};
constexpr float kScanS0[kScanState] = {1.0F, -2.0F};
constexpr float kScanX[kScanSteps * kScanState] = {1.0F, 2.0F, -1.0F, 0.5F, 0.0F, 4.0F, 3.0F, -2.0F};
/* The rows the emitter derives from `s_t = a * s_{t-1} + b * x_t`; every value
 * is an exact binary fraction, so the f32 answer is exact. */
constexpr float kScanReference[kScanSteps * kScanState] = {2.5F,    0.5F,     -0.75F,  0.375F,
                                                           -0.375F, 2.09375F, 5.8125F, -0.4765625F};
/* The same recurrence from `s0` with a zero input: it can only decay, which is
 * what "no hidden state survives a call" means. */
constexpr float kScanZeroInput[kScanSteps * kScanState] = {0.5F,   -0.5F,     0.25F,   -0.125F,
                                                           0.125F, -0.03125F, 0.0625F, -0.0078125F};

constexpr std::uint32_t kRouteSlots = 4U;
constexpr std::uint32_t kRouteNodes = 3U;
constexpr std::uint32_t kRouteGateSlot = 0U;
constexpr std::uint32_t kRouteYSlot = 3U;
constexpr std::uint32_t kRouteBranches = 2U;
constexpr std::uint32_t kRouteExtent = 3U;
constexpr float kRouteBranch0[kRouteExtent] = {1.0F, -2.0F, 3.5F};
constexpr float kRouteBranch1[kRouteExtent] = {4.0F, 5.0F, -6.0F};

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
    bool f32 = false;
};

bool read_description(const Bytes& image, SelfDescription* out) {
    infr_container container{};
    const char* why = nullptr;
    if (infr_container_open(&container, image.data(), static_cast<std::uint32_t>(image.size()), &why) != INFR_OK) {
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
        if (record.kind == INFR_META_REQUIRE_OP) {
            out->ops.push_back(name);
        }
        if ((record.kind == INFR_META_REQUIRE_DTYPE) && (name == "f32")) {
            out->f32 = true;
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
            (infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob) != INFR_OK) ||
            (infr_blob_graph_plan(&blob, &plan) != INFR_OK)) {
            return false;
        }
        slots.assign(plan.slot_count, infr_graph_slot{});
        nodes.assign(plan.node_count, infr_graph_node{});
        edges.assign(plan.edge_count, 0U);
        if (plan.param_bytes != 0U) {
            params.assign((plan.param_bytes + 7U) / 8U, 0U);
        }
        if (infr_blob_graph_build(&blob, slots.data(), plan.slot_count, nodes.data(), plan.node_count, edges.data(),
                                  plan.edge_count, plan.param_bytes != 0U ? params.data() : nullptr,
                                  plan.param_bytes) != INFR_OK) {
            return false;
        }
        state_bytes.assign(plan.state_bytes + 32U, 0U);
        workspace_bytes.assign(plan.workspace_bytes + extra_workspace, 0U);
        if ((infr_state_init(&state, state_bytes.data(), state_bytes.size()) != INFR_OK) ||
            (infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()) != INFR_OK)) {
            return false;
        }
        if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(), plan.node_count,
                            &workspace, nullptr, &state) != INFR_OK) {
            return false;
        }
        constants = infr_blob_graph_constants(&blob, &graph);
        return constants >= 0;
    }
};

/* A scan node built straight from a slot table, so each refusal is a single
 * change to one declared property. */
struct ScanHarness {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(8192U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[5]{};
    infr_scan_params params{};
    std::uint32_t inputs[4] = {0U, 1U, 2U, 3U};
    std::uint32_t outputs[1] = {4U};
    infr_graph_node node{};
    infr_graph graph{};

    static void set_shape(infr_graph_slot& slot, std::uint32_t rank, const std::uint32_t* dims) {
        slot.shape.rank = rank;
        std::uint32_t elements = 1U;
        for (std::uint32_t axis = 0U; axis < rank; ++axis) {
            slot.shape.dims[axis] = dims[axis];
            elements *= dims[axis];
        }
        slot.shape.elem_count = elements;
        slot.elem_count = elements;
    }

    void describe(std::uint32_t steps, std::uint32_t state, infr_dtype dtype) {
        for (auto& slot : slots) {
            slot.dtype = dtype;
        }
        const std::uint32_t x_dims[2] = {steps, state};
        const std::uint32_t lane_dims[1] = {state};
        set_shape(slots[0], 2U, x_dims);
        set_shape(slots[1], 1U, lane_dims);
        set_shape(slots[2], 1U, lane_dims);
        set_shape(slots[3], 1U, lane_dims);
        set_shape(slots[4], 2U, x_dims);
    }

    infr_status init(std::uint32_t max_steps, bool with_params = true) {
        params.max_steps = max_steps;
        node.op = "stateful_scan";
        node.inputs = inputs;
        node.input_count = 4U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = with_params ? &params : nullptr;
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        return infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 5U, &node, 1U, &workspace, nullptr, nullptr);
    }
};

/* The route counterpart: gate plus the two branch operands, one declared
 * `(k, branches)` pair. */
struct RouteHarness {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(8192U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[4]{};
    infr_route_params params{};
    std::uint32_t inputs[3] = {0U, 1U, 2U};
    std::uint32_t outputs[1] = {3U};
    infr_graph_node node{};
    infr_graph graph{};

    static void set_vector(infr_graph_slot& slot, std::uint32_t extent, infr_dtype dtype) {
        slot.dtype = dtype;
        slot.shape.rank = 1U;
        slot.shape.dims[0] = extent;
        slot.shape.elem_count = extent;
        slot.elem_count = extent;
    }

    void describe(std::uint32_t gate_extent, std::uint32_t branch0_extent, std::uint32_t output_extent,
                  infr_dtype dtype) {
        set_vector(slots[0], gate_extent, dtype);
        set_vector(slots[1], branch0_extent, dtype);
        set_vector(slots[2], kRouteExtent, dtype);
        set_vector(slots[3], output_extent, dtype);
    }

    infr_status init(std::uint32_t k, std::uint32_t branches, bool with_params = true) {
        params.k = k;
        params.branches = branches;
        node.op = "sparse_conditional";
        node.inputs = inputs;
        node.input_count = 3U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = with_params ? &params : nullptr;
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        return infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node, 1U, &workspace, nullptr, nullptr);
    }
};

} // namespace

TEST(StructureScan, MinimumFixtureMatchesTheRecurrence) {
    const Bytes image = read_bytes(fixture_path("scan_min.infr"));
    ASSERT_FALSE(image.empty()) << "emit the fixture with .github/project/qa/prep/emit_structure_scan.py";

    SelfDescription description;
    ASSERT_TRUE(read_description(image, &description));
    EXPECT_TRUE(description.graph_feature);
    EXPECT_EQ(8U, description.graph_version) << "the fixture is a v8 graph and must declare feature graph@8";
    EXPECT_NE(description.ops.end(), std::find(description.ops.begin(), description.ops.end(), "stateful_scan"));
    EXPECT_TRUE(description.f32);

    Fixture fixture;
    ASSERT_TRUE(fixture.load(image));
    EXPECT_EQ(kScanSlots, fixture.plan.slot_count);
    EXPECT_EQ(kScanNodes, fixture.plan.node_count);
    EXPECT_EQ(3, fixture.constants) << "a, b and s0 are the three constant slots";

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    auto* x = static_cast<float*>(infr_graph_slot_data(&fixture.graph, kScanXSlot));
    ASSERT_NE(nullptr, x);
    for (std::uint32_t index = 0U; index < (kScanSteps * kScanState); ++index) {
        x[index] = kScanX[index];
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&fixture.graph));
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&fixture.graph, kScanYSlot));
    ASSERT_NE(nullptr, y);
    for (std::uint32_t index = 0U; index < (kScanSteps * kScanState); ++index) {
        EXPECT_FLOAT_EQ(kScanReference[index], y[index]) << "element " << index;
    }

    /* The next call starts from `s0` again: with a zero input the recurrence can
   * only decay, so a graph that kept the previous answer would fail here. */
    for (std::uint32_t index = 0U; index < (kScanSteps * kScanState); ++index) {
        x[index] = 0.0F;
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&fixture.graph));
    for (std::uint32_t index = 0U; index < (kScanSteps * kScanState); ++index) {
        EXPECT_FLOAT_EQ(kScanZeroInput[index], y[index]) << "element " << index;
    }
}

TEST(StructureScan, DeclaredBoundAndShapeViolationsAreRefused) {
    ScanHarness harness;
    harness.describe(kScanSteps, kScanState, INFR_DTYPE_F32);
    EXPECT_EQ(INFR_OK, harness.init(kScanSteps));

    /* More rows than the declared bound is refused, not clamped. */
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, harness.init(kScanSteps - 1U));
    /* A zero bound is malformed, not "unbounded". */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(0U));

    /* The vector operands must carry one lane per column of `x`. */
    harness.describe(kScanSteps, kScanState, INFR_DTYPE_F32);
    const std::uint32_t wrong_lane[1] = {kScanState + 1U};
    ScanHarness::set_shape(harness.slots[1], 1U, wrong_lane);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(kScanSteps));

    /* Only fp32 is declared for this row. */
    harness.describe(kScanSteps, kScanState, INFR_DTYPE_F16);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, harness.init(kScanSteps));

    /* A missing parameter record is malformed, not "unbounded". */
    harness.describe(kScanSteps, kScanState, INFR_DTYPE_F32);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(kScanSteps, false));

    /* `x` is a table of rows: a rank-1 operand has nothing to scan. */
    harness.describe(kScanSteps, kScanState, INFR_DTYPE_F32);
    harness.slots[0].shape.rank = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(kScanSteps));

    /* The answer must be `[steps, state_size]`. */
    harness.describe(kScanSteps, kScanState, INFR_DTYPE_F32);
    harness.slots[kScanYSlot].shape.dims[0] = kScanSteps + 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(kScanSteps));

    /* A slot table mutated after init is refused at run time instead of writing
   * past the declared bound. */
    ScanHarness live;
    live.describe(kScanSteps, kScanState, INFR_DTYPE_F32);
    ASSERT_EQ(INFR_OK, live.init(kScanSteps));
    live.slots[0].shape.dims[0] = kScanSteps + 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_forward(&live.graph));
}

TEST(StructureScan, WorkspaceWithoutScratchRoomRefusesTheRun) {
    const Bytes image = read_bytes(fixture_path("scan_min.infr"));
    ASSERT_FALSE(image.empty()) << "emit the fixture with .github/project/qa/prep/emit_structure_scan.py";

    /* Exactly the plan's workspace: enough for the slots, not for the scan's
   * per-step scratch (two floats). */
    Fixture tight;
    ASSERT_TRUE(tight.load(image, 0U));
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_graph_forward(&tight.graph));
    EXPECT_EQ(tight.plan.workspace_bytes, infr_workspace_used(&tight.workspace))
        << "the failed scratch allocation did not disturb the slot region";
}

TEST(StructureRoute, GatePicksTheHigherScoreAndTiesGoToTheLowerBranch) {
    const Bytes image = read_bytes(fixture_path("route_min.infr"));
    ASSERT_FALSE(image.empty()) << "emit the fixture with "
                                   ".github/project/qa/prep/emit_structure_route.py";

    SelfDescription description;
    ASSERT_TRUE(read_description(image, &description));
    EXPECT_TRUE(description.graph_feature);
    EXPECT_EQ(8U, description.graph_version);
    EXPECT_NE(description.ops.end(), std::find(description.ops.begin(), description.ops.end(), "sparse_conditional"));
    EXPECT_TRUE(description.f32);

    Fixture fixture;
    ASSERT_TRUE(fixture.load(image));
    EXPECT_EQ(kRouteSlots, fixture.plan.slot_count);
    EXPECT_EQ(kRouteNodes, fixture.plan.node_count);
    EXPECT_EQ(2, fixture.constants) << "b0 and b1 are the two constant slots";

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    auto* gate = static_cast<float*>(infr_graph_slot_data(&fixture.graph, kRouteGateSlot));
    ASSERT_NE(nullptr, gate);
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&fixture.graph, kRouteYSlot));
    ASSERT_NE(nullptr, y);

    struct Probe {
        float gate0;
        float gate1;
        const float* expected;
    };
    const Probe probes[] = {
        {0.25F, 0.75F, kRouteBranch1},
        {0.75F, 0.25F, kRouteBranch0},
        /* A tie picks the lower branch index, which is the only stable answer. */
        {0.5F, 0.5F, kRouteBranch0},
    };
    for (const Probe& probe : probes) {
        gate[0] = probe.gate0;
        gate[1] = probe.gate1;
        ASSERT_EQ(INFR_OK, infr_graph_forward(&fixture.graph));
        for (std::uint32_t lane = 0U; lane < kRouteExtent; ++lane) {
            EXPECT_FLOAT_EQ(probe.expected[lane], y[lane])
                << "gate (" << probe.gate0 << ", " << probe.gate1 << ") lane " << lane;
        }
    }
}

TEST(StructureRoute, UnsupportedOrMalformedRouteIsRefused) {
    RouteHarness harness;
    harness.describe(kRouteBranches, kRouteExtent, kRouteExtent, INFR_DTYPE_F32);
    EXPECT_EQ(INFR_OK, harness.init(1U, 2U));

    /* Top-2 is not this row: refused by name instead of taking the first two. */
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, harness.init(2U, 2U));

    /* The declared branch count must equal the two branch operands. */
    harness.describe(kRouteBranches, kRouteExtent, kRouteExtent, INFR_DTYPE_F32);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(1U, 3U));

    /* The gate carries one score per branch. */
    harness.describe(kRouteBranches + 1U, kRouteExtent, kRouteExtent, INFR_DTYPE_F32);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(1U, 2U));

    /* Both branches must have the output's shape. */
    harness.describe(kRouteBranches, kRouteExtent + 1U, kRouteExtent, INFR_DTYPE_F32);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(1U, 2U));

    /* Only fp32 is declared for this row. */
    harness.describe(kRouteBranches, kRouteExtent, kRouteExtent, INFR_DTYPE_F16);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, harness.init(1U, 2U));

    /* A missing parameter record is malformed, not "defaulted". */
    harness.describe(kRouteBranches, kRouteExtent, kRouteExtent, INFR_DTYPE_F32);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(1U, 2U, false));

    /* A branch of a different rank is a different shape even at equal element
   * count. */
    harness.describe(kRouteBranches, kRouteExtent, kRouteExtent, INFR_DTYPE_F32);
    harness.slots[1].shape.rank = 2U;
    harness.slots[1].shape.dims[1] = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, harness.init(1U, 2U));

    /* A parameter record mutated after init is refused at run time rather than
   * routing with a k this row cannot serve. */
    RouteHarness live;
    live.describe(kRouteBranches, kRouteExtent, kRouteExtent, INFR_DTYPE_F32);
    ASSERT_EQ(INFR_OK, live.init(1U, 2U));
    live.params.k = 2U;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_forward(&live.graph));
}
