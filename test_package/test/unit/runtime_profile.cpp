// Public runtime-profile query: the compiled profile identity and capacity
// limits must be readable without reaching into build macros.
//
// 公开运行时 profile 查询：编入的 profile 身份与容量上限必须可读，而不必伸手进构建宏。

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>

#include <infinfer/infinfer.h>

TEST(RuntimeProfile, LimitsMatchCompiledBuild) {
    infr_runtime_profile profile{};
    ASSERT_EQ(INFR_OK, infr_runtime_limits(&profile));

    EXPECT_EQ(static_cast<uint32_t>(sizeof(infr_runtime_profile)), profile.struct_size);
    EXPECT_EQ(INFR_RUNTIME_PROFILE_VERSION, profile.version);
    EXPECT_EQ(static_cast<uint32_t>(INFR_GRAPH_MAX_SLOTS), profile.graph_max_slots);
    EXPECT_EQ(static_cast<uint32_t>(INFR_GRAPH_MAX_NODES), profile.graph_max_nodes);
    EXPECT_GT(profile.kernel_table_capacity, 0U);
    EXPECT_EQ(static_cast<uint32_t>(INFR_TENSOR_MAX_RANK), profile.tensor_max_rank);
    ASSERT_NE(nullptr, profile.profile_id);
    ASSERT_NE(nullptr, profile.profile_hash);

#ifdef HET_PROFILE_ID
    EXPECT_STREQ(HET_PROFILE_ID, profile.profile_id);
    EXPECT_STREQ(HET_PROFILE_HASH, profile.profile_hash);
    EXPECT_EQ(64U, std::strlen(profile.profile_hash));
#else
    EXPECT_STREQ("default", profile.profile_id);
    EXPECT_STREQ("", profile.profile_hash);
#endif
}

TEST(RuntimeProfile, RejectsNullAndUndersizedRecord) {
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_runtime_limits(nullptr));

    infr_runtime_profile undersized{};
    undersized.struct_size = 1U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_runtime_limits(&undersized));

    infr_runtime_profile sized{};
    sized.struct_size = static_cast<uint32_t>(sizeof(infr_runtime_profile));
    EXPECT_EQ(INFR_OK, infr_runtime_limits(&sized));
    EXPECT_EQ(static_cast<uint32_t>(sizeof(infr_runtime_profile)), sized.struct_size);
}

TEST(RuntimeProfile, FixedAbiWireConstantsAreNotProfileOwned) {
    EXPECT_EQ(4U, static_cast<std::uint32_t>(INFR_TENSOR_MAX_RANK));
    EXPECT_EQ(4, static_cast<int>(INFR_BLOB_MAX_DIMS));
    EXPECT_EQ(16, static_cast<int>(INFR_BLOB_MAX_REFS));
    EXPECT_EQ(32U, static_cast<std::uint32_t>(INFR_CONTAINER_SECTION_STRIDE));
    EXPECT_EQ(16U, static_cast<std::uint32_t>(INFR_CONTAINER_HEADER_FIXED));
    EXPECT_EQ(32U, static_cast<std::uint32_t>(INFR_CONTAINER_MAX_SECTIONS));
}

TEST(RuntimeProfile, CheckedInitRejectsProfileMismatch) {
    std::uint8_t storage[64] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, storage, sizeof(storage)));

    infr_graph_slot slots[2] = {};
    for (auto &slot : slots) {
        slot.elem_count = 4U;
        slot.dtype = INFR_DTYPE_F32;
        slot.shape.rank = 2U;
        slot.shape.dims[0] = 1U;
        slot.shape.dims[1] = 4U;
    }
    std::uint32_t input_slots[1] = {0U};
    std::uint32_t output_slots[1] = {1U};
    infr_graph_node input{};
    input.op = "input";
    input.outputs = input_slots;
    input.output_count = 1U;
    infr_graph_node output{};
    output.op = "output";
    output.inputs = output_slots;
    output.input_count = 1U;
    output.outputs = output_slots;
    infr_graph_node nodes[2] = {input, output};

    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_graph_init_profile(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace, nullptr,
                                      nullptr, nullptr, HET_PROFILE_HASH));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init_profile(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace, nullptr,
                                      nullptr, "wrong-profile", HET_PROFILE_HASH));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init_profile(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace, nullptr,
                                      nullptr, HET_PROFILE_ID, "wrong-hash"));
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
    EXPECT_EQ(0U, graph.slot_count);
    EXPECT_EQ(nullptr, graph.slots);
    EXPECT_EQ(nullptr, graph.workspace);

    ASSERT_EQ(INFR_OK, infr_graph_init_profile(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 2U, &workspace,
                                               nullptr, nullptr, HET_PROFILE_ID, HET_PROFILE_HASH));
    EXPECT_EQ(2U, graph.slot_count);
    EXPECT_EQ(32U, infr_workspace_used(&workspace));
}

TEST(RuntimeProfile, BudgetsAndFeaturesMatchDefaultProfile) {
    infr_runtime_profile profile{};
    ASSERT_EQ(INFR_OK, infr_runtime_limits(&profile));
    EXPECT_EQ(INFR_RUNTIME_PROFILE_VERSION, profile.version);
    EXPECT_EQ(0U, profile.arena_budget_bytes);
    EXPECT_EQ(0U, profile.stack_budget_bytes);
    EXPECT_EQ(0U, profile.flash_budget_bytes);
    ASSERT_NE(nullptr, profile.feature_tier);
    ASSERT_NE(nullptr, profile.feature_backends);
    ASSERT_NE(nullptr, profile.feature_isa);
    EXPECT_STREQ("scalar", profile.feature_tier);
    EXPECT_STREQ("scalar", profile.feature_backends);
    EXPECT_STREQ("", profile.feature_isa);
    EXPECT_EQ(0U, profile.feature_vlen_bits);
}
