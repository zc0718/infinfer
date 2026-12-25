// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/format/blob_graph.h>
#include <infinfer/format/container.h>
#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/activation.h>
#include <infinfer/runtime/graph_exec.h>
#include <infinfer/runtime/profile.h>
#include <infinfer/runtime/state.h>
#include <infinfer/runtime/workspace.h>
// Conan::ImportEnd

/*!
 * @file structure_deploy_min.cpp
 * @brief [en] The structure class G (`deploy_envelope`) minimum artifact: a 65-slot / 65-node f32
 *            add chain with one 8-byte external weight, committed as
 *            `resources/format/structure_deploy_min.infr` by `emit_structure_deploy_min.py`. The
 *            suite checks the self-description's feature/operator/dtype records, that the default
 *            profile accepts it and the run matches the exact reference, and that a profile whose
 *            slot or node cap is below 65 refuses it with the exact deficit instead of silently
 *            planning a truncated graph.
 * @brief [zh] 结构 G 类（`deploy_envelope`）最小产物：65 槽 / 65 节点的 f32 加法链加一个 8 字节外部
 *            权重，由 `emit_structure_deploy_min.py` 写成 `resources/format/structure_deploy_min.infr`。
 *            本套用例检查自描述里的 feature/算子/dtype 记录、default profile 接受并跑出精确参考值，
 *            以及槽/节点上限低于 65 的 profile 会带着确切缺口拒绝，而不是静默规划一张截断的图。
 * @note [en] The 65 threshold is the deployment envelope itself: it exceeds both MCU profile caps
 *            (`cortex-m23-32k` 32/32 and `cortex-m4-qemu` 64/64) and fits the default (256/256) and
 *            SoC (512/512) profiles. The test branches on the caps compiled into this binary, the
 *            same way `GraphBlobBridge.PlanPreflightReportsNeedsAgainstProfileCaps` does, so it is
 *            meaningful on every profile build.
 * @note [zh] 65 这个阈值就是部署包络本身：它超过两个 MCU profile 的上限（`cortex-m23-32k` 32/32、
 *            `cortex-m4-qemu` 64/64），且装得进 default（256/256）与 SoC（512/512）。
 *            与 `GraphBlobBridge.PlanPreflightReportsNeedsAgainstProfileCaps` 一样，用例按编进本
 *            二进制的上限分支，因此在任何 profile 构建上都有意义。
 * @since 0.1.0
 */

namespace {

using Bytes = std::vector<std::uint8_t>;

constexpr std::uint32_t kExpectedSlots = 65U;
constexpr std::uint32_t kExpectedNodes = 65U;
/* Both MCU profiles in `metadata.json` stop at or below this cap: 32/32 and 64/64. */
constexpr std::uint32_t kMcuMaxSlots = 64U;
constexpr std::uint32_t kMcuMaxNodes = 64U;
constexpr std::uint32_t kWeightSlot = 1U;
constexpr std::uint32_t kAdds = 63U;
constexpr std::uint32_t kInputSlot = 0U;
constexpr std::uint32_t kOutputSlot = 64U;
constexpr float kInputValues[2] = {1.0F, 2.0F};
constexpr float kWeightValues[2] = {10.0F, 20.0F};

Bytes read_bytes(const std::string &path) {
  std::ifstream stream(path, std::ios::binary);
  return Bytes((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

std::string deploy_min_path() {
#ifdef INFR_TEST_FIXTURE_DIR
  return std::string(INFR_TEST_FIXTURE_DIR) + "/format/structure_deploy_min.infr";
#else
  return "resources/format/structure_deploy_min.infr";
#endif
}

struct Prepared {
  infr_blob_plan plan{};
  std::vector<infr_graph_slot> slots;
  std::vector<infr_graph_node> nodes;
  std::vector<std::uint32_t> edges;
  std::vector<std::uint64_t> params;
};

bool prepare_tables(infr_blob_graph *blob, Prepared *prepared) {
  if (infr_blob_graph_plan(blob, &prepared->plan) != INFR_OK) {
    return false;
  }
  prepared->slots.assign(prepared->plan.slot_count, infr_graph_slot{});
  prepared->nodes.assign(prepared->plan.node_count, infr_graph_node{});
  prepared->edges.assign(prepared->plan.edge_count, 0U);
  if (prepared->plan.param_bytes != 0U) {
    prepared->params.assign((prepared->plan.param_bytes + 7U) / 8U, 0U);
  }
  const infr_status status =
      infr_blob_graph_build(blob, prepared->slots.data(), prepared->plan.slot_count, prepared->nodes.data(),
                            prepared->plan.node_count, prepared->edges.data(), prepared->plan.edge_count,
                            prepared->plan.param_bytes != 0U ? prepared->params.data() : nullptr,
                            prepared->plan.param_bytes);
  return status == INFR_OK;
}

} // namespace

TEST(StructureDeployMin, SelfDescriptionDeclaresFeatureOperatorsAndDtype) {
  const Bytes image = read_bytes(deploy_min_path());
  ASSERT_FALSE(image.empty())
      << "emit the fixture with .github/project/qa/prep/emit_structure_deploy_min.py";

  infr_container container{};
  const char *why = nullptr;
  ASSERT_EQ(INFR_OK, infr_container_open(&container, image.data(), static_cast<std::uint32_t>(image.size()), &why))
      << why;
  EXPECT_EQ(INFR_OK, infr_container_check_requirements(&container, nullptr, &why)) << why;

  std::uint32_t count = 0U;
  ASSERT_EQ(INFR_OK, infr_container_meta_count(&container, &count, &why)) << why;
  bool graph_feature = false;
  bool add_op = false;
  bool f32_dtype = false;
  for (std::uint32_t index = 0U; index < count; ++index) {
    infr_meta_record record{};
    ASSERT_EQ(INFR_OK, infr_container_meta_at(&container, index, &record, &why)) << why;
    const std::string name(record.name, record.name_len);
    if (record.kind == INFR_META_REQUIRE_FEATURE && name == "graph") {
      graph_feature = true;
      EXPECT_EQ(8U, record.version) << "the fixture is a v8 graph and must declare feature graph@8";
    }
    if (record.kind == INFR_META_REQUIRE_OP && name == "add") {
      add_op = true;
    }
    if (record.kind == INFR_META_REQUIRE_DTYPE && name == "f32") {
      f32_dtype = true;
    }
  }
  EXPECT_TRUE(graph_feature);
  EXPECT_TRUE(add_op);
  EXPECT_TRUE(f32_dtype);
}

TEST(StructureDeployMin, ProfileDecisionAndDefaultExecutionMatchTheReference) {
  infr_runtime_profile profile{};
  ASSERT_EQ(INFR_OK, infr_runtime_limits(&profile));

  const Bytes image = read_bytes(deploy_min_path());
  ASSERT_FALSE(image.empty())
      << "emit the fixture with .github/project/qa/prep/emit_structure_deploy_min.py";

  infr_blob_graph blob{};
  ASSERT_EQ(INFR_OK, infr_blob_graph_open(image.data(), static_cast<std::uint32_t>(image.size()), &blob));

  infr_plan_preflight preflight{};
  preflight.struct_size = static_cast<std::uint32_t>(sizeof(preflight));
  const infr_status preflight_status = infr_blob_graph_plan_preflight(&blob, &preflight);

  EXPECT_EQ(kExpectedSlots, preflight.plan.slot_count);
  EXPECT_EQ(kExpectedNodes, preflight.plan.node_count);
  EXPECT_EQ(1U, preflight.plan.external_count);
  EXPECT_EQ(8U, preflight.plan.external_bytes);
  EXPECT_EQ(profile.graph_max_slots, preflight.available_slots);
  EXPECT_EQ(profile.graph_max_nodes, preflight.available_nodes);

  /* The envelope's reason to exist: a 65-slot/65-node artifact is beyond both MCU caps. */
  EXPECT_GT(kExpectedSlots, kMcuMaxSlots);
  EXPECT_GT(kExpectedNodes, kMcuMaxNodes);

  if ((profile.graph_max_slots >= kExpectedSlots) && (profile.graph_max_nodes >= kExpectedNodes)) {
    /* Default (256/256) and SoC (512/512): accepted, bound and executed. */
    ASSERT_EQ(INFR_OK, preflight_status);
    EXPECT_EQ(0U, preflight.deficit_slots);
    EXPECT_EQ(0U, preflight.deficit_nodes);

    Prepared prepared;
    ASSERT_TRUE(prepare_tables(&blob, &prepared));
    EXPECT_EQ(0U, prepared.plan.state_bytes)
        << "a payload-less external weight declares no inline parameter bytes";

    std::vector<float> weight = {kWeightValues[0], kWeightValues[1]};
    ASSERT_EQ(INFR_OK, infr_blob_graph_bind_external(&blob, weight.data(), weight.size() * sizeof(float),
                                                     prepared.slots.data(), prepared.plan.slot_count));
    EXPECT_EQ(static_cast<const void *>(weight.data()), prepared.slots[kWeightSlot].external_data);

    std::vector<std::uint8_t> state_bytes(prepared.plan.state_bytes + 32U, 0U);
    std::vector<std::uint8_t> workspace_bytes(prepared.plan.workspace_bytes + 512U, 0U);
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, prepared.slots.data(), prepared.plan.slot_count,
                                       prepared.nodes.data(), prepared.plan.node_count, &workspace, nullptr, &state));
    EXPECT_EQ(0U, infr_state_used(&state)) << "a bound external weight allocates no persistent bytes";
    EXPECT_EQ(static_cast<void *>(weight.data()), infr_graph_slot_data(&graph, kWeightSlot));

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    auto *input = static_cast<float *>(infr_graph_slot_data(&graph, kInputSlot));
    ASSERT_NE(nullptr, input);
    input[0] = kInputValues[0];
    input[1] = kInputValues[1];
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const auto *output = static_cast<const float *>(infr_graph_slot_data(&graph, kOutputSlot));
    ASSERT_NE(nullptr, output);
    EXPECT_FLOAT_EQ(static_cast<float>(kInputValues[0] + kAdds * kWeightValues[0]), output[0]);
    EXPECT_FLOAT_EQ(static_cast<float>(kInputValues[1] + kAdds * kWeightValues[1]), output[1]);
    EXPECT_FLOAT_EQ(631.0F, output[0]);
    EXPECT_FLOAT_EQ(1262.0F, output[1]);
  } else {
    /* An MCU profile: refused at plan time with the exact capacity deficit in slots and nodes. */
    ASSERT_EQ(INFR_ERR_BUFFER_TOO_SMALL, preflight_status);
    EXPECT_EQ(profile.graph_max_slots < kExpectedSlots ? kExpectedSlots - profile.graph_max_slots : 0U,
              preflight.deficit_slots);
    EXPECT_EQ(profile.graph_max_nodes < kExpectedNodes ? kExpectedNodes - profile.graph_max_nodes : 0U,
              preflight.deficit_nodes);
    infr_blob_plan strict{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan(&blob, &strict));
  }
}

