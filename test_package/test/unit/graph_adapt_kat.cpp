// The k7 adaptation fixture, run through the graph object on the host.
//
// This is the host half of `k7_adapt`: the target chain (`kat_chain_k7.c`) runs
// the same numbers through the same API against the same committed bytes, and
// `emit_k7_fixture.py` produced them from an independent float32 reference that
// never calls this library. Three claims, each able to fail alone:
//
//   1. the forward pass agrees with the reference *bit for bit* -- not within a
//   tolerance, because
//      the summation order is written down and float32 plus `-ffp-contract=off`
//      makes the order the definition;
//   2. one `backward` + `step` produces the reference's weights, so the
//   gradient and the update are
//      pinned together rather than one at a time;
//   3. forty steps land on the reference's loss, which is the only assertion
//   here that could pass
//      while a single step was subtly wrong -- and vice versa, which is why
//      both are present.
//
// Why bit-exact is the right bar and a tolerance is not: a training loop's
// failure mode is drift, and every tolerance large enough to absorb a different
// rounding order is also large enough to hide one wrong partial.
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "mlp_fixture.hpp"

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const std::string& path) {
    const std::vector<unsigned char> raw = read_bytes(path);
    EXPECT_EQ(0U, raw.size() % sizeof(float)) << path << " is not a whole number of floats";
    std::vector<float> out(raw.size() / sizeof(float));
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/k7_adapt"; }

/* 4 -> 6 -> 6 -> 2, the same shape the fixture's reference trains. The shared
 * table lives in `mlp_fixture.hpp`; the bytes that matter arrive from the
 * fixture.
 *
 * 4→6→6→2，与夹具参考训练的形状相同。共享表在
 * `mlp_fixture.hpp`；要紧的那些字节来自夹具。 */
using namespace mlp_fixture;

/* The legs the fixture declares in its manifest, restated here as the sizes the
 * test allocates: 72 parameters persist across the run, everything else is
 * retained with a gradient.
 *
 * 夹具在 manifest 里声明、这里作为分配尺寸复述的两条腿：72
 * 个参数跨运行保留，其余连梯度一起保留。 */
constexpr size_t kPersistBytes = 72U * sizeof(float); /* 288 B: the parameters. */
/* 752 B: 40 values + 40 gradients for the non-parameter slots, 72 gradients for
 * the parameters (a gradient is rewritten every pass, so it does not persist),
 * and one 36-float scratch.
 *
 * 752 B：40 个值 + 40 个非参数槽的梯度 + 72
 * 个参数的梯度（梯度每趟重写，所以不持久）+ 一块 36 float 的临时区。 */
constexpr size_t kRetainBytes = 752U;

uint32_t bits_of(float value) {
    uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
}

bool init_adapt_graph(const std::vector<float>& weights, const std::vector<float>& input,
                      const std::vector<float>& target, uint8_t* persist, size_t persist_size, uint8_t* retain,
                      size_t retain_size, infr_state_region* state, infr_activation_region* activation,
                      infr_graph* graph) {
    if (infr_state_init(state, persist, persist_size) != INFR_OK ||
        infr_activation_init(activation, retain, retain_size) != INFR_OK ||
        infr_graph_init(graph, INFR_GRAPH_STEP, kSlots, S_COUNT, kNodes, 9, nullptr, activation, state) != INFR_OK ||
        infr_state_seal(state) != INFR_OK) {
        return false;
    }
    std::memcpy(infr_graph_slot_data(graph, S_W1), weights.data(), 24U * sizeof(float));
    std::memcpy(infr_graph_slot_data(graph, S_W2), weights.data() + 24, 36U * sizeof(float));
    std::memcpy(infr_graph_slot_data(graph, S_W3), weights.data() + 60, 12U * sizeof(float));
    std::memcpy(infr_graph_slot_data(graph, S_X), input.data(), input.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(graph, S_T), target.data(), target.size() * sizeof(float));
    static_cast<float*>(infr_graph_slot_data(graph, S_M1))[0] = -1.0F;
    return true;
}

class AdaptKat : public ::testing::Test {
  protected:
    void SetUp() override {
        ASSERT_EQ(INFR_OK, infr_kernel_init());
        saved_tier_ = infr_kernel_tier();
        ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
    }
    void TearDown() override { EXPECT_EQ(INFR_OK, infr_kernel_set_tier(saved_tier_)); }

    infr_tier saved_tier_ = INFR_TIER_SCALAR;
};

TEST_F(AdaptKat, OneStepMatchesTheIndependentReferenceBitForBit) {
    const std::vector<float> weights = read_floats(fixture_dir() + "/weights0.bin");
    const std::vector<float> input = read_floats(fixture_dir() + "/input.bin");
    const std::vector<float> target = read_floats(fixture_dir() + "/target.bin");
    const std::vector<float> expect = read_floats(fixture_dir() + "/expect.bin");
    ASSERT_EQ(72U, weights.size());
    ASSERT_EQ(4U, input.size());
    ASSERT_EQ(2U, target.size());
    ASSERT_EQ(75U, expect.size()) << "loss0, loss1, loss40, then the 72 weights after one step";

    alignas(8) uint8_t persist[kPersistBytes] = {};
    alignas(8) uint8_t retain[kRetainBytes] = {};
    infr_state_region state{};
    infr_activation_region activation{};
    infr_graph graph{};
    ASSERT_TRUE(init_adapt_graph(weights, input, target, persist, sizeof persist, retain, sizeof retain, &state,
                                 &activation, &graph));

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    const float loss0 = *static_cast<const float*>(infr_graph_slot_data(&graph, S_LOSS));
    EXPECT_EQ(bits_of(expect[0]), bits_of(loss0)) << "the forward pass disagrees with the reference";

    static_cast<float*>(infr_graph_grad_data(&graph, S_LOSS))[0] = 1.0F;
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));
    ASSERT_EQ(INFR_OK, infr_graph_step(&graph, 0.05F));

    const auto* w1 = static_cast<const float*>(infr_graph_slot_data(&graph, S_W1));
    const auto* w2 = static_cast<const float*>(infr_graph_slot_data(&graph, S_W2));
    const auto* w3 = static_cast<const float*>(infr_graph_slot_data(&graph, S_W3));
    for (uint32_t i = 0; i < 24U; ++i) {
        EXPECT_EQ(bits_of(expect[3U + i]), bits_of(w1[i])) << "W1[" << i << "] after one step";
    }
    for (uint32_t i = 0; i < 36U; ++i) {
        EXPECT_EQ(bits_of(expect[27U + i]), bits_of(w2[i])) << "W2[" << i << "] after one step";
    }
    for (uint32_t i = 0; i < 12U; ++i) {
        EXPECT_EQ(bits_of(expect[63U + i]), bits_of(w3[i])) << "W3[" << i << "] after one step";
    }

    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    EXPECT_EQ(bits_of(expect[1]), bits_of(*static_cast<const float*>(infr_graph_slot_data(&graph, S_LOSS))));

    // The budget the fixture declares is the budget the run used: a change that
    // quietly grows a leg fails here rather than in a document.
    //
    // 夹具声明的预算就是这次运行用掉的预算：某个悄悄长大的腿在这里失败，而不是在文档里。
    EXPECT_EQ(kPersistBytes, infr_state_used(&state));
    EXPECT_EQ(kRetainBytes, infr_activation_used(&activation));
}

TEST_F(AdaptKat, FortyStepsLandOnTheReferenceLoss) {
    const std::vector<float> weights = read_floats(fixture_dir() + "/weights0.bin");
    const std::vector<float> input = read_floats(fixture_dir() + "/input.bin");
    const std::vector<float> target = read_floats(fixture_dir() + "/target.bin");
    const std::vector<float> expect = read_floats(fixture_dir() + "/expect.bin");
    ASSERT_EQ(75U, expect.size());

    alignas(8) uint8_t persist[kPersistBytes] = {};
    alignas(8) uint8_t retain[kRetainBytes] = {};
    infr_state_region state{};
    infr_activation_region activation{};
    infr_graph graph{};
    ASSERT_TRUE(init_adapt_graph(weights, input, target, persist, sizeof persist, retain, sizeof retain, &state,
                                 &activation, &graph));

    float loss = 0.0F;
    for (uint32_t step = 0; step < 40U; ++step) {
        ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
        loss = *static_cast<const float*>(infr_graph_slot_data(&graph, S_LOSS));
        static_cast<float*>(infr_graph_grad_data(&graph, S_LOSS))[0] = 1.0F;
        ASSERT_EQ(INFR_OK, infr_graph_backward(&graph));
        ASSERT_EQ(INFR_OK, infr_graph_step(&graph, 0.05F));
    }
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
    loss = *static_cast<const float*>(infr_graph_slot_data(&graph, S_LOSS));
    EXPECT_EQ(bits_of(expect[2]), bits_of(loss))
        << "forty steps drifted from the reference: " << loss << " vs " << expect[2];
}

TEST_F(AdaptKat, EvalModeNeedsAWorkspaceInsteadOfGradients) {
    /* The other half of the budget table: the same graph, in the mode an
   * inference build uses. The parameters still persist (they are the model),
   * the activations move to the reusable leg, and no gradient buffer exists at
   * all -- so the RAM an EVAL build needs is 288 + 160, not 288 + 752.
   *
   * 预算表的另一半：同一张图，用推理构建的模式。参数仍然持久（它们就是模型），激活搬到复用腿，
   * 而且根本不存在梯度缓冲——所以 EVAL 构建需要的 RAM 是 288 + 160，而不是 288 +
   * 752。 */
    constexpr size_t kWorkspaceBytes = 160U; /* 40 non-parameter slots' worth of floats. */

    alignas(8) uint8_t persist[kPersistBytes] = {};
    alignas(8) uint8_t workspace_storage[kWorkspaceBytes] = {};
    infr_state_region state{};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_state_init(&state, persist, sizeof persist));
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage, sizeof workspace_storage));

    infr_graph graph{};
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph, INFR_GRAPH_EVAL, kSlots, S_COUNT, kNodes, 9, &workspace, nullptr, &state));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state));
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

    EXPECT_EQ(kPersistBytes, infr_state_used(&state));
    EXPECT_EQ(kWorkspaceBytes, infr_workspace_used(&workspace));
    EXPECT_EQ(nullptr, infr_graph_grad_data(&graph, S_LOSS)) << "an EVAL graph allocates no gradients";
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_backward(&graph));
}

} // namespace
