// Freezing is a *mask*, not a zero gradient -- and the difference is
// observable.
//
// 冻结是一张**掩码**，不是"梯度为零"——而这个区别是可观测的。
//
// Transfer learning's dominant recipe is "freeze the encoder, train the head".
// The arithmetic for that recipe was already here: `fc`, `mean`, `softmax` and
// `layer_norm` all have proven reverses. What was missing was the ability to
// say *which* parameters this run may learn, so `step` moved every parameter
// and there was no way to express a frozen backbone.
//
// The cases below pin the two halves that are easy to get wrong:
//
//   * a frozen weight still **propagates** dX -- freezing a backbone means the
//   layers above keep
//     learning *through* it, so suppressing the input gradient would freeze the
//     whole graph;
//   * a frozen weight **forms no partial**, so its gradient buffer reads back
//   zero rather than the
//     value the previous step left there.
//
// 迁移学习最主流的做法是"冻结 encoder、只训
// head"，而那套算术早就齐了：`fc`/`mean`/`softmax`/ `layer_norm`
// 都有已被证过的反向。缺的是"这一次允许学哪些参数"这句话——于是 `step`
// 会动每一个 参数，冻结主干无从表达。下面两条用例钉住最容易写错的两半：
//
//   * 冻结的权重**仍然传播**
//   dX——冻结主干的意思是它上面的层仍**通过它**学习，抑制输入梯度等于
//     冻住整张图；
//   * 冻结的权重**不形成偏导**，于是它的梯度缓冲读回来是零，而不是上一步留下的值。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>

#include <infinfer/infinfer.h>

namespace {

enum SlotId : uint32_t { S_X = 0, S_W = 1, S_Y = 2, S_COUNT = 3 };

/* One `fc` node: (1x4) * (4x2) -> (1x2). One parameter, one activation, one
 * output.
 *
 * 一个 `fc` 节点：(1×4) * (4×2) -> (1×2)。一个参数、一个激活、一个输出。
 *
 * The weight slot is declared `(N, K) = (2, 4)`, not `(4, 2)`:
 * `infr_graph_init` holds `fc` to `x.cols == w.cols` and `y.cols == w.rows`,
 * i.e. the matrix is stored as N output rows over K inputs. Writing it the
 * other way round was this file's second wrong number, and the refusal
 * (`INFR_ERR_INVALID_ARGUMENT` from `init`) is what found it.
 *
 * 权重槽按 `(N, K) = (2, 4)` 声明，不是 `(4, 2)`：`infr_graph_init` 要求
 * `x.cols == w.cols` 且 `y.cols == w.rows`，即矩阵按"N 个输出行、每行 K
 * 个输入"存。反过来写是本文件的第二个错数字， 而发现它的是 `init`
 * 的那次拒绝（`INFR_ERR_INVALID_ARGUMENT`）。 */
const infr_graph_slot kSlots[S_COUNT] = {
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},
    {.elem_count = 8, .rows = 2, .cols = 4, .is_parameter = 1},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
};

const uint32_t kFcIn[2] = {S_X, S_W};
const uint32_t kFcOut[1] = {S_Y};
const infr_graph_node kNodes[1] = {
    {.op = "fc",
     .inputs = kFcIn,
     .input_count = 2,
     .outputs = kFcOut,
     .output_count = 1},
};

/* The activation leg holds, in this order: the non-parameter forward floats (X
 * 4 + Y 2), a gradient for **every** slot (X 4 + W 8 + Y 2 -- the parameter's
 * included, because `step` reads it), and a scratch as wide as the widest slot
 * (8).
 *
 * 激活腿按这个顺序装：非参数前向 float（X 4 + Y 2）、**每个**槽一块梯度（X 4 +
 * W 8 + Y 2——参数的 也含在内，因为 `step`
 * 要读它）、以及一块与最宽槽等宽的临时区（8）。
 *
 * The first version of this file wrote `6 + 6 + 8 + 8`, having counted the
 * gradient block as "the non-parameter slots again" instead of "every slot".
 * `infr_graph_init` refused the short leg, the fixture's `ASSERT_EQ` recorded
 * the failure, and every later dereference in the test ran on a graph that was
 * never built -- three segfaults for one wrong number.
 *
 * 本文件第一版写的是 `6 + 6 + 8 +
 * 8`：把梯度块当成"非参数槽再来一遍"，而不是"每个槽各一块"。 `infr_graph_init`
 * 拒绝了过短的腿、fixture 的 `ASSERT_EQ`
 * 也记下了这个失败，但测试后面每一处解引用
 * 都跑在一张从未建立起来的图上——一个错的数字换来三次段错误。 */
constexpr size_t kActBytes = (6U + 4U + 8U + 2U + 8U) * sizeof(float);
constexpr size_t kStateBytes = 8U * sizeof(float);

class TrainFreeze : public ::testing::Test {
protected:
  /* The registry has to exist before a graph can dispatch `fc`:
   * `infr_graph_init` only validates the tables, and the forward pass resolves
   * the body by name at run time. Without this the first `infr_graph_forward`
   * answers `INFR_ERR_UNSUPPORTED`, which reads like "no such operator" rather
   * than "nobody registered any".
   *
   * 注册表必须在图能派发 `fc` 之前就存在：`infr_graph_init`
   * 只校验表，前向是运行期按名字 解析体的。缺了这一步，第一次
   * `infr_graph_forward` 会答 `INFR_ERR_UNSUPPORTED`——读起来
   * 像"没有这个算子"，其实是"没人注册过任何算子"。 */
  void SetUp() override { ASSERT_EQ(INFR_OK, infr_kernel_init()); }

  alignas(8) uint8_t state_storage_[kStateBytes] = {};
  alignas(8) uint8_t act_storage_[kActBytes] = {};
  infr_state_region state_{};
  infr_activation_region act_{};
  infr_graph graph_{};

  void build() {
    ASSERT_EQ(INFR_OK, infr_state_init(&state_, state_storage_, kStateBytes));
    ASSERT_EQ(INFR_OK, infr_activation_init(&act_, act_storage_, kActBytes));
    ASSERT_EQ(INFR_OK,
              infr_graph_init(&graph_, INFR_GRAPH_STEP, kSlots, S_COUNT, kNodes,
                              1, nullptr, &act_, &state_));
    ASSERT_EQ(INFR_OK, infr_state_seal(&state_));

    /* Mixed-sign, non-zero weights and inputs: a zero anywhere would make a
     * wrong reverse look right, because the difference it should produce would
     * also be zero.
     *
     * 正负交错、非零的权重与输入：任何一处为零，都会让错的反向看起来是对的——它本该产生的
     * 差值也会是零。 */
    float *w = data(S_W);
    for (uint32_t i = 0; i < kSlots[S_W].elem_count; ++i) {
      w[i] = 0.25F * (static_cast<float>(i) - 3.5F);
    }
    float *x = data(S_X);
    x[0] = 0.5F;
    x[1] = -1.0F;
    x[2] = 0.25F;
    x[3] = 1.5F;
  }

  float *data(uint32_t slot) {
    return static_cast<float *>(infr_graph_slot_data(&graph_, slot));
  }
  float *grad(uint32_t slot) {
    return static_cast<float *>(infr_graph_grad_data(&graph_, slot));
  }

  /* Forward, seed dL/dY with a fixed vector, run the reverse pass.
   *
   * 前向，用固定向量写 dL/dY，跑反向。 */
  void run() {
    ASSERT_EQ(INFR_OK, infr_graph_forward(&graph_));
    float *seed = grad(S_Y);
    seed[0] = 1.0F;
    seed[1] = -2.0F;
    ASSERT_EQ(INFR_OK, infr_graph_backward(&graph_));
  }
};

/* The two things freezing must and must not do, in one place: the input
 * gradient is identical whether or not the weight is frozen, and the weight's
 * own gradient reads back zero.
 *
 * 冻结该做与不该做的两件事放在一处：无论权重是否冻结，输入梯度都一样；而权重自己的梯度读回来
 * 是零。 */
TEST_F(TrainFreeze, FrozenWeightStillPropagatesItsInputGradient) {
  build();

  run();
  float input_with_gradient[4];
  for (uint32_t i = 0; i < 4U; ++i) {
    input_with_gradient[i] = grad(S_X)[i];
  }
  float weight_gradient[8];
  for (uint32_t i = 0; i < 8U; ++i) {
    weight_gradient[i] = grad(S_W)[i];
  }

  const uint32_t only_others[1] = {
      S_X}; /* deliberately *not* a parameter -> must be refused */
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_graph_set_trainable(&graph_, only_others, 1U))
      << "naming a non-parameter slot has to be refused, not ignored";

  ASSERT_EQ(INFR_OK, infr_graph_set_trainable(&graph_, nullptr, 0U))
      << "freeze everything";
  run();

  for (uint32_t i = 0; i < 4U; ++i) {
    EXPECT_FLOAT_EQ(input_with_gradient[i], grad(S_X)[i])
        << "freezing the weight must not change the gradient that reaches the "
           "input (index "
        << i << ")";
  }
  for (uint32_t i = 0; i < 8U; ++i) {
    EXPECT_FLOAT_EQ(0.0F, grad(S_W)[i])
        << "a frozen weight forms no partial, so its buffer reads back zero "
           "(index "
        << i << ")";
  }

  /* And the unfrozen run really did produce a non-zero weight gradient --
   * otherwise the zero above would prove nothing about the mask.
   *
   * 而未冻结那一趟确实产生了非零权重梯度——否则上面的零什么也证明不了。 */
  bool any_non_zero = false;
  for (uint32_t i = 0; i < 8U; ++i) {
    any_non_zero = any_non_zero || std::fabs(weight_gradient[i]) > 1e-6F;
  }
  EXPECT_TRUE(any_non_zero) << "the unfrozen weight gradient was all zeros, so "
                               "the frozen case proves nothing";
}

TEST_F(TrainFreeze, OnlyTrainableSlotsMove) {
  build();
  run();

  float before[8];
  for (uint32_t i = 0; i < 8U; ++i) {
    before[i] = data(S_W)[i];
  }

  const uint32_t frozen[2] = {S_X, S_Y};
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_graph_set_trainable(&graph_, frozen, 2U));

  /* Nothing trainable: `step` is a legal no-op, and the mask is what makes it
   * one.
   *
   * 没有任何可训槽：`step` 是合法的空操作，而让它成为空操作的正是掩码。 */
  ASSERT_EQ(INFR_OK, infr_graph_set_trainable(&graph_, nullptr, 0U));
  ASSERT_EQ(INFR_OK, infr_graph_step(&graph_, 0.5F));
  for (uint32_t i = 0; i < 8U; ++i) {
    EXPECT_FLOAT_EQ(before[i], data(S_W)[i])
        << "a fully frozen graph must not move (index " << i << ")";
  }

  const uint32_t trainable[1] = {S_W};
  ASSERT_EQ(INFR_OK, infr_graph_set_trainable(&graph_, trainable, 1U));
  ASSERT_EQ(INFR_OK, infr_graph_step(&graph_, 0.5F));
  bool moved = false;
  for (uint32_t i = 0; i < 8U; ++i) {
    moved = moved || (std::fabs(before[i] - data(S_W)[i]) > 1e-6F);
    if (std::fabs(before[i] - data(S_W)[i]) > 1e-6F) {
      EXPECT_NEAR(before[i] - data(S_W)[i], 0.5F * grad(S_W)[i], 1e-6F)
          << "the step must be learning_rate * gradient at index " << i;
    }
  }
  EXPECT_TRUE(moved) << "the trainable weight did not move at all";
}

/* Momentum is a state, so its arithmetic is checkable: with a constant gradient
 * and `v` starting at zero, step k moves by `learning_rate * gradient * (1 + k
 * * momentum)`.
 *
 * 动量是一个状态，所以它的算术可查：常量梯度、`v` 从零开始时，第 k 步的位移是
 * `learning_rate * gradient * (1 + k * momentum)`。
 */
TEST_F(TrainFreeze, MomentumAccumulatesAndZeroMomentumEqualsPlainSgd) {
  build();
  run();
  const float learning_rate = 0.1F;
  const float momentum = 0.9F;

  /* One step with momentum 0 must equal one plain step, bit for bit:
   * `infr_graph_step` is the special case, not a second implementation of it.
   *
   * 动量 0 的一步必须与裸 `step` 逐位相同：`infr_graph_step`
   * 是那个特例，不是它的第二份实现。 */
  float gradient[8];
  for (uint32_t i = 0; i < 8U; ++i) {
    gradient[i] = grad(S_W)[i];
  }
  float plain[8];
  for (uint32_t i = 0; i < 8U; ++i) {
    plain[i] = data(S_W)[i];
  }
  ASSERT_EQ(INFR_OK, infr_graph_step(&graph_, learning_rate));

  float velocity[8] = {};
  ASSERT_EQ(INFR_OK, infr_graph_set_trainable(&graph_, nullptr, 0U));
  const uint32_t trainable[1] = {S_W};
  ASSERT_EQ(INFR_OK, infr_graph_set_trainable(&graph_, trainable, 1U));
  ASSERT_EQ(infr_graph_velocity_floats(&graph_), 8U);
  ASSERT_EQ(
      INFR_ERR_INVALID_ARGUMENT,
      infr_graph_step_momentum(&graph_, learning_rate, 0.0F, velocity, 7U))
      << "a buffer one float short is an error, not a clamp";

  /* Restore the weights the plain step moved, then run the same step through
   * the momentum entry with momentum 0.
   *
   * 把裸 step 移动过的权重还原，再把同一步走一遍动量入口、动量取 0。 */
  for (uint32_t i = 0; i < 8U; ++i) {
    data(S_W)[i] = plain[i];
  }
  ASSERT_EQ(INFR_OK, infr_graph_step_momentum(&graph_, learning_rate, 0.0F,
                                              velocity, 8U));
  for (uint32_t i = 0; i < 8U; ++i) {
    EXPECT_FLOAT_EQ(plain[i] - (learning_rate * gradient[i]), data(S_W)[i])
        << "momentum 0 must match plain SGD (index " << i << ")";
  }

  /* Now the accumulation: reset, take two steps with momentum, and the second
   * displacement must be 1.9x the first (1 + 0.9).
   *
   * 再看累积：复位、走两步带动的，第二步的位移必须是第一步的 1.9 倍（1 +
   * 0.9）。 */
  for (uint32_t i = 0; i < 8U; ++i) {
    data(S_W)[i] = plain[i];
    velocity[i] = 0.0F;
  }
  ASSERT_EQ(INFR_OK, infr_graph_step_momentum(&graph_, learning_rate, momentum,
                                              velocity, 8U));
  float after_first[8];
  for (uint32_t i = 0; i < 8U; ++i) {
    after_first[i] = data(S_W)[i];
  }
  ASSERT_EQ(INFR_OK, infr_graph_step_momentum(&graph_, learning_rate, momentum,
                                              velocity, 8U));
  for (uint32_t i = 0; i < 8U; ++i) {
    const float first_move = plain[i] - after_first[i];
    const float second_move = after_first[i] - data(S_W)[i];
    EXPECT_NEAR(1.9F * first_move, second_move, 1e-5F)
        << "with momentum 0.9 the second step must move 1.9x the first (index "
        << i << ")";
  }
}

/* EVAL mode is the inference half of the budget table: only the parameter slot
 * persists, the two non-parameter slots share a 24-byte reusable workspace, and
 * no gradient buffer exists. The frozen-weight training fixture never allocates
 * this leg, so this is its own build of the same graph.
 *
 * EVAL 模式是预算表的推理半边：只有参数槽持久，两个非参数槽共用 24
 * 字节复用区，而且根本不存在梯度缓冲。冻结权重训练 fixture 从未分配这条腿，所以这里单独建同一张图。
 */
TEST_F(TrainFreeze, EvalModeUsesWorkspaceWithoutGradients) {
  constexpr size_t kWorkspaceBytes = 6U * sizeof(float);

  alignas(8) uint8_t persist[kStateBytes] = {};
  alignas(8) uint8_t workspace_storage[kWorkspaceBytes] = {};
  infr_state_region state{};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK, infr_state_init(&state, persist, sizeof persist));
  ASSERT_EQ(INFR_OK,
            infr_workspace_init(&workspace, workspace_storage,
                                sizeof workspace_storage));

  infr_graph graph{};
  ASSERT_EQ(INFR_OK,
            infr_graph_init(&graph, INFR_GRAPH_EVAL, kSlots, S_COUNT, kNodes,
                            1, &workspace, nullptr, &state));
  ASSERT_EQ(INFR_OK, infr_state_seal(&state));

  float *x = static_cast<float *>(infr_graph_slot_data(&graph, S_X));
  x[0] = 0.5F;
  x[1] = -1.0F;
  x[2] = 0.25F;
  x[3] = 1.5F;
  ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

  EXPECT_EQ(kStateBytes, infr_state_used(&state));
  EXPECT_EQ(kWorkspaceBytes, infr_workspace_used(&workspace));
  EXPECT_EQ(nullptr, infr_graph_grad_data(&graph, S_Y))
      << "an EVAL graph allocates no gradients";
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_graph_backward(&graph));
}

} // namespace
