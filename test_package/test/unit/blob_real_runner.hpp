// Shared runner for the real-LSTM blob fixtures (f16 and weight-only int8).
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "fixture_io.hpp"

inline void run_real_lstm_blob(const std::string& dir, const void* input_data, std::size_t input_bytes,
                               std::size_t expected_input_bytes, bool f16_output, double tolerance) {
    const std::vector<std::uint8_t> blob_bytes = read_bytes(dir + "/blob.bin");
    const std::vector<float> expected = read_floats(dir + "/expect.bin");
    ASSERT_FALSE(blob_bytes.empty());
    ASSERT_EQ(expected_input_bytes, input_bytes);
    ASSERT_EQ(10U, expected.size());

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());

    infr_blob_graph blob{};
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_open(blob_bytes.data(), static_cast<std::uint32_t>(blob_bytes.size()), &blob));

    infr_blob_plan plan{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_plan(&blob, &plan));
    std::vector<infr_graph_slot> slots(plan.slot_count);
    std::vector<infr_graph_node> nodes(plan.node_count);
    std::vector<std::uint32_t> edges(plan.edge_count);
    struct alignas(8) ParamWord {
        std::uint8_t bytes[8]{};
    };
    std::vector<ParamWord> params((static_cast<std::size_t>(plan.param_bytes) + 7U) / 8U);
    ASSERT_EQ(INFR_OK,
              infr_blob_graph_build(&blob, slots.data(), plan.slot_count, nodes.data(), plan.node_count,
                                    edges.data(), plan.edge_count,
                                    params.empty() ? nullptr : static_cast<void*>(params.data()),
                                    plan.param_bytes));

    std::vector<std::uint8_t> workspace_bytes(plan.workspace_bytes + (1U << 18U), 0U);
    std::vector<std::uint8_t> state_bytes(plan.state_bytes == 0U ? 64U : plan.state_bytes, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()));
    ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes.data(), state_bytes.size()));
    infr_graph graph{};
    ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(),
                                       plan.node_count, &workspace, nullptr, &state));
    ASSERT_GE(infr_blob_graph_constants(&blob, &graph), 0);
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));
    const std::size_t workspace_before_forward = infr_workspace_used(&workspace);

    infr_blob_node first{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, 0U, &first));
    ASSERT_EQ(1U, first.output_count);
    void* input = infr_graph_slot_data(&graph, first.outputs[0]);
    ASSERT_NE(nullptr, input);
    std::memcpy(input, input_data, input_bytes);

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_EQ(workspace_before_forward, infr_workspace_used(&workspace));

    infr_blob_node last{};
    ASSERT_EQ(INFR_OK, infr_blob_graph_node(&blob, blob.node_count - 1U, &last));
    ASSERT_EQ(1U, last.output_count);
    void* raw_output = infr_graph_slot_data(&graph, last.outputs[0]);
    ASSERT_NE(nullptr, raw_output);
    double total = 0.0;
    for (std::uint32_t index = 0U; index < expected.size(); ++index) {
        const double got = f16_output ? static_cast<double>(infr_f16_to_f32(static_cast<const std::uint16_t*>(raw_output)[index]))
                                      : static_cast<double>(static_cast<const float*>(raw_output)[index]);
        EXPECT_NEAR(got, static_cast<double>(expected[index]), tolerance) << "class " << index;
        total += got;
    }
    EXPECT_NEAR(1.0, total, tolerance);
}
