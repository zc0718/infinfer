#include <gtest/gtest.h>

#include <cstdint>

#include <infinfer/infinfer.h>

/* The stress suite used to be a sleep(3); that proved only that a thread can wait. This case
 * exercises the real forward path repeatedly and checks two properties that matter on a device:
 * the result stays correct, and per-call scratch is released so the workspace high-water mark does
 * not creep.
 *
 * 压力套件以前只是 sleep(3)，只证明线程能等待。本用例反复跑真实前向，并检查设备上真正重要的
 * 两件事：结果保持正确，且每次调用的 scratch 都被释放，workspace 高水位不漂移。 */
TEST(Stress, GraphForwardKeepsWorkspaceBounded) {
  constexpr std::uint32_t kElements = 256U;
  constexpr std::uint32_t kIterations = 20000U;

  ASSERT_EQ(INFR_OK, infr_kernel_init());

  infr_graph_slot slots[2] = {};
  slots[0].elem_count = kElements;
  slots[0].rows = 1U;
  slots[0].cols = kElements;
  slots[1].elem_count = kElements;
  slots[1].rows = 1U;
  slots[1].cols = kElements;

  const std::uint32_t relu_in[1] = {0U};
  const std::uint32_t relu_out[1] = {1U};
  const infr_graph_node node = {.op = "relu",
                                .inputs = relu_in,
                                .input_count = 1U,
                                .outputs = relu_out,
                                .output_count = 1U};

  alignas(8) std::uint8_t storage[kElements * sizeof(float) * 2U] = {};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK,
            infr_workspace_init(&workspace, storage, sizeof(storage)));
  infr_graph graph{};
  ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, &node,
                                     1U, &workspace, nullptr, nullptr));

  float *x = static_cast<float *>(infr_graph_slot_data(&graph, 0U));
  ASSERT_NE(nullptr, x);
  for (std::uint32_t i = 0U; i < kElements; ++i) {
    x[i] = (i % 17U == 0U) ? -static_cast<float>(i % 7U) - 0.5F
                           : static_cast<float>(i % 13U) + 0.25F;
  }

  const std::uint32_t used_after_init = infr_workspace_used(&workspace);
  ASSERT_GT(used_after_init, 0U);
  for (std::uint32_t iteration = 0U; iteration < kIterations; ++iteration) {
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph)) << "iteration " << iteration;
    ASSERT_EQ(used_after_init, infr_workspace_used(&workspace))
        << "workspace grew at iteration " << iteration;
  }

  const float *y = static_cast<const float *>(infr_graph_slot_data(&graph, 1U));
  ASSERT_NE(nullptr, y);
  for (std::uint32_t i = 0U; i < kElements; ++i) {
    const float expected = x[i] > 0.0F ? x[i] : 0.0F;
    EXPECT_EQ(expected, y[i]) << "element " << i;
  }
}