// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>

#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] An **int8** graph through the production executor: dispatch by
 * the slot's own dtype, and the three things this version deliberately refuses.
 * @brief [zh] 一张 **int8** 图走生产执行器：按槽自己的 dtype
 * 派发，以及本版本**刻意**拒绝的三件事。
 * @note [en] What this closes. `infr_graph_forward` used to look every kernel
 * up as
 *            `(name, F32, NO_QUANT)` and cast the slot pointers to `float*`, so
 * no integer graph could run through the production path at all -- the int8
 * story only existed on the KAT blob path. The dispatch now reads the **output
 * slot's** dtype and quantisation record, and the buffers are sized by the
 * slot's own element width (an int8 slot used to reserve four bytes per
 * element).
 * @note [zh] 它闭合了什么。`infr_graph_forward` 过去把每个内核都按 `(name, F32,
 * NO_QUANT)` 查， 并把槽指针转成 `float*`，于是任何整数图都走不了生产路径——int8
 * 只存在于 KAT blob 那条 路上。现在派发读的是**输出槽**的 dtype
 * 与量化记录，缓冲按槽自己的元素宽度定尺寸（int8 槽过去每元素预留四字节）。
 * @note [en] The numbers are hand-checkable and chosen to make the requantiser
 * **do** something: the first layer's accumulator is `[2, -4]`, the multiplier
 * is `0.5`, so the layer answers
 *            `[1, -2]`; `relu` turns that into `[1, 0]`; the second layer's
 * accumulator is `1` with a multiplier of `1.0`, so the graph answers `1`.
 * Every value is exact in int8, so the assertion is equality rather than a
 * tolerance.
 * @note [zh] 数字能手算，而且刻意让再量化器**真的**做事：第一层累加是 `[2,
 * -4]`、乘子 `0.5`，于是 这一层答 `[1, -2]`；`relu` 把它变成 `[1,
 * 0]`；第二层累加是 `1`、乘子 `1.0`，于是图答 `1`。每个值在 int8
 * 里都是精确的，所以断言是相等而不是容差。
 * @note [en] The three refusals are the limits of this version, stated where
 * they can be tested: a node that mixes dtypes (`requant`/`dequantize` would be
 * exactly that), an integer slot with no quantisation record, and — in the last
 * case — a slot written before `dtype` existed, which still means f32.
 * @note [zh] 三处拒绝是本版本的限制，写在能被测到的地方：混 dtype
 * 的节点（`requant`/`dequantize`
 *            正是那种），没有量化记录的整数槽，以及最后一例——`dtype`
 * 存在之前写下的槽，它仍然是 f32。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kLegBytes = 512U;

/* One int8 slot. `ratio` is the kernel's requantisation multiplier: it belongs
 * to the *output* slot because that is the slot whose scale the kernel divides
 * by.
 *
 * 一个 int8 槽。`ratio`
 * 是内核的再量化乘子：它属于**输出**槽，因为内核除以的就是那个槽的 scale。 */
infr_graph_slot i8_slot(std::uint32_t elem_count, std::uint32_t rows,
                        std::uint32_t cols, double ratio,
                        bool is_parameter = false) {
  infr_graph_slot slot{};
  slot.elem_count = elem_count;
  slot.rows = rows;
  slot.cols = cols;
  slot.is_parameter = is_parameter ? 1U : 0U;
  slot.dtype = INFR_DTYPE_I8;
  slot.quant.kind = INFR_QUANT_PER_TENSOR;
  slot.quant.scale = static_cast<float>(ratio);
  if (ratio > 0.0) {
    infr_quant_set_requant(&slot.quant, ratio);
  }
  return slot;
}

struct small_graph {
  std::vector<infr_graph_slot> slots;
  std::vector<infr_graph_node> nodes;
  std::vector<std::uint32_t> in0;
  std::vector<std::uint32_t> out0;
  std::vector<std::uint32_t> in1;
  std::vector<std::uint32_t> out1;
  std::vector<std::uint32_t> in2;
  std::vector<std::uint32_t> out2;

  /* fc(x, w1) -> relu -> fc(., w2): the smallest graph that reaches both
   * kernels the int8 registry actually carries, and whose answer a reader can
   * compute in their head.
   *
   * fc(x, w1) -> relu -> fc(., w2)：最小的、能同时走到 int8
   * 注册表里真有的那两个内核的图， 而且答案读者能在脑子里算出来。 */
  void build_chain() {
    slots = {i8_slot(4U, 1U, 4U, 0.5),       /* 0: x */
             i8_slot(8U, 2U, 4U, 0.5, true), /* 1: w1, 2x4 identity rows */
             i8_slot(2U, 1U, 2U, 0.5),       /* 2: y1 */
             i8_slot(2U, 1U, 2U, 0.0),       /* 3: relu's output */
             i8_slot(2U, 1U, 2U, 1.0, true), /* 4: w2 = [1, 1] */
             i8_slot(1U, 1U, 1U, 1.0)};      /* 5: y2 */
    /* The relu slot still needs *a* record even though the kernel does not
     * requantise: an integer slot without one is refused (see the test below),
     * and that rule is worth obeying here rather than being carved out. Its
     * scale is 1.0 so the second fc layer's resolved multiplier is exactly
     * 1.0 -- the value the comment above expects -- instead of a rounding tie. */
    slots[3].quant.kind = INFR_QUANT_PER_TENSOR;
    slots[3].quant.scale = 1.0F;
    in0 = {0U, 1U};
    out0 = {2U};
    in1 = {2U};
    out1 = {3U};
    in2 = {3U, 4U};
    out2 = {5U};
    nodes = {{.op = "fc",
              .inputs = in0.data(),
              .input_count = 2U,
              .outputs = out0.data(),
              .output_count = 1U},
             {.op = "relu",
              .inputs = in1.data(),
              .input_count = 1U,
              .outputs = out1.data(),
              .output_count = 1U},
             {.op = "fc",
              .inputs = in2.data(),
              .input_count = 2U,
              .outputs = out2.data(),
              .output_count = 1U}};
  }
};

} // namespace

TEST(GraphI8Exec, AnInt8GraphRunsOnTheProductionExecutor) {
  /* The registry is where `infr_graph_forward` looks a body up, so it has to be
   * populated first. Every other graph test does this; leaving it out here read
   * as "int8 is unsupported" for a while, which is exactly the kind of false
   * negative this assert prevents.
   *
   * 注册表就是 `infr_graph_forward`
   * 查内核体的地方，所以必须先填充。其它每个图用例都这样做；漏掉它
   * 一度读起来像"int8 不支持"，正是这条断言要防的那类假阴性。 */
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  small_graph chain;
  chain.build_chain();

  alignas(8) std::uint8_t workspace_bytes[kLegBytes] = {};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes,
                                         sizeof(workspace_bytes)));
  alignas(8) std::uint8_t state_bytes[kLegBytes] = {};
  infr_state_region state{};
  ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes, sizeof(state_bytes)));

  infr_graph graph{};
  ASSERT_EQ(INFR_OK,
            infr_graph_init(&graph, INFR_GRAPH_EVAL, chain.slots.data(),
                            static_cast<std::uint32_t>(chain.slots.size()),
                            chain.nodes.data(),
                            static_cast<std::uint32_t>(chain.nodes.size()),
                            &workspace, nullptr, &state))
      << "an int8 graph is a graph this version runs";

  auto *x = static_cast<std::int8_t *>(infr_graph_slot_data(&graph, 0U));
  auto *w1 = static_cast<std::int8_t *>(infr_graph_slot_data(&graph, 1U));
  auto *w2 = static_cast<std::int8_t *>(infr_graph_slot_data(&graph, 4U));
  ASSERT_NE(nullptr, x);
  ASSERT_NE(nullptr, w1);
  ASSERT_NE(nullptr, w2);
  const std::int8_t input[4] = {2, -4, 0, 0};
  const std::int8_t layer1[8] = {1, 0, 0, 0, 0, 1, 0, 0};
  const std::int8_t layer2[2] = {1, 1};
  std::memcpy(x, input, sizeof(input));
  std::memcpy(w1, layer1, sizeof(layer1));
  std::memcpy(w2, layer2, sizeof(layer2));

  ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));

  const auto *y1 =
      static_cast<const std::int8_t *>(infr_graph_slot_data(&graph, 2U));
  const auto *relu =
      static_cast<const std::int8_t *>(infr_graph_slot_data(&graph, 3U));
  const auto *y2 =
      static_cast<const std::int8_t *>(infr_graph_slot_data(&graph, 5U));
  /* Layer 1: acc = [2, -4], multiplier 0.5 -> [1, -2]. Relu: [1, 0]. Layer 2:
   * acc = 1, multiplier 1.0 -> 1.
   *
   * 第一层：acc = [2, -4]、乘子 0.5 -> [1, -2]。relu：[1, 0]。第二层：acc =
   * 1、乘子 1.0 -> 1。 */
  EXPECT_EQ(1, y1[0]);
  EXPECT_EQ(-2, y1[1]);
  EXPECT_EQ(1, relu[0]) << "relu must not touch a positive value";
  EXPECT_EQ(0, relu[1]) << "relu must clamp -2 to 0";
  EXPECT_EQ(1, y2[0]);

  /* A byte of an int8 slot is a byte: the allocation is sized by the slot's
   * width, so the whole chain lives inside the leg it was given rather than
   * reserving four bytes per element.
   *
   * int8
   * 槽的一个元素就是一个字节：分配按槽的宽度定尺寸，于是整条链住在给它的那条腿里，而不是
   * 每元素预留四字节。
   *
   * The four non-parameter slots are 4 + 2 + 2 + 1 = 9 elements. At four bytes
   * per element the leg would hold 36; with the slot's own width it holds 13
   * (nine bytes plus a 4-byte alignment pad on each of three allocations). The
   * bound is written as "well under 36" rather than 13, because the number of
   * allocations is not what this test is about.
   *
   * 四个非参数槽是 4 + 2 + 2 + 1 = 9 个元素。按每元素四字节算，这条腿要
   * 36；按槽自己的宽度算是 13（九个字节，加上三次分配各 4
   * 字节的对齐填充）。界写成"远小于 36"而不是 13，因为分配次数
   * 不是这条用例要管的事。 */
  EXPECT_LT(infr_workspace_used(&workspace), 36U)
      << "int8 slots must not reserve four bytes each";
  EXPECT_LE(infr_workspace_used(&workspace), 16U)
      << "nine bytes plus alignment, not 36";
}

TEST(GraphI8Exec, AnInt8FcResolvesRequantFromItsThreeScales) {
  /* The blob stores the input, weight and output scales; it does not store the
   * resolved requantisation pair. The output slot's stale multiplier (10.0
   * here) must not be trusted: the expected [1, -1] comes only from
   * 0.5 * 0.25 / 0.5 = 0.25 applied to [4, -4].
   *
   * blob 只存输入、权重、输出三个 scale，不存已解析的再量化对。输出槽里过期的
   * 乘子（这里 10.0）不能被信任：期望的 [1, -1] 只能由 0.5 * 0.25 / 0.5 =
   * 0.25 作用在 [4, -4] 上得到。 */
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
  infr_graph_slot slots[3] = {i8_slot(4U, 1U, 4U, 0.5),
                              i8_slot(8U, 2U, 4U, 0.25, true),
                              i8_slot(2U, 1U, 2U, 0.5)};
  infr_quant_set_requant(&slots[2].quant, 10.0);
  const std::uint32_t inputs[2] = {0U, 1U};
  const std::uint32_t outputs[1] = {2U};
  const infr_graph_node node = {.op = "fc",
                                .inputs = inputs,
                                .input_count = 2U,
                                .outputs = outputs,
                                .output_count = 1U};
  alignas(8) std::uint8_t workspace_bytes[kLegBytes] = {};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes,
                                         sizeof(workspace_bytes)));
  alignas(8) std::uint8_t state_bytes[kLegBytes] = {};
  infr_state_region state{};
  ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes, sizeof(state_bytes)));
  infr_graph graph{};
  ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node,
                                     1U, &workspace, nullptr, &state));
  auto *x = static_cast<std::int8_t *>(infr_graph_slot_data(&graph, 0U));
  auto *w = static_cast<std::int8_t *>(infr_graph_slot_data(&graph, 1U));
  const std::int8_t input[4] = {4, -4, 0, 0};
  const std::int8_t identity[8] = {1, 0, 0, 0, 0, 1, 0, 0};
  std::memcpy(x, input, sizeof(input));
  std::memcpy(w, identity, sizeof(identity));
  ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
  const auto *y = static_cast<const std::int8_t *>(infr_graph_slot_data(&graph, 2U));
  EXPECT_EQ(1, y[0]);
  EXPECT_EQ(-1, y[1]);
}

TEST(GraphI8Exec, AnInt8FcAddsInt32BiasBeforeTheSingleRequantization) {
  /* The third operand is the int32 accumulator bias. Its values are added
   * before the one rounding step: [4, -4] + [4, 8] = [8, 4], times the
   * resolved 0.25 -> [2, 1]. A bias added after requantisation or ignored
   * gives a different byte.
   *
   * 第三操作数是 int32 累加偏置，在唯一一次舍入前加入：
   * [4, -4] + [4, 8] = [8, 4]，乘已解析的 0.25 -> [2, 1]。若在再量化之后
   * 再加偏置或忽略偏置，都会给出不同的字节。 */
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
  infr_graph_slot slots[4] = {i8_slot(4U, 1U, 4U, 0.5),
                              i8_slot(8U, 2U, 4U, 0.25, true),
                              infr_graph_slot{},
                              i8_slot(2U, 1U, 2U, 0.5)};
  slots[2].elem_count = 2U;
  slots[2].rows = 1U;
  slots[2].cols = 2U;
  slots[2].dtype = INFR_DTYPE_I32;
  const std::uint32_t inputs[3] = {0U, 1U, 2U};
  const std::uint32_t outputs[1] = {3U};
  const infr_graph_node node = {.op = "fc",
                                .inputs = inputs,
                                .input_count = 3U,
                                .outputs = outputs,
                                .output_count = 1U};
  alignas(8) std::uint8_t workspace_bytes[kLegBytes] = {};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes,
                                         sizeof(workspace_bytes)));
  alignas(8) std::uint8_t state_bytes[kLegBytes] = {};
  infr_state_region state{};
  ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes, sizeof(state_bytes)));
  infr_graph graph{};
  ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 4U, &node,
                                     1U, &workspace, nullptr, &state));
  auto *x = static_cast<std::int8_t *>(infr_graph_slot_data(&graph, 0U));
  auto *w = static_cast<std::int8_t *>(infr_graph_slot_data(&graph, 1U));
  auto *b = static_cast<std::int32_t *>(infr_graph_slot_data(&graph, 2U));
  const std::int8_t input[4] = {4, -4, 0, 0};
  const std::int8_t identity[8] = {1, 0, 0, 0, 0, 1, 0, 0};
  const std::int32_t bias[2] = {4, 8};
  std::memcpy(x, input, sizeof(input));
  std::memcpy(w, identity, sizeof(identity));
  std::memcpy(b, bias, sizeof(bias));
  ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
  const auto *y = static_cast<const std::int8_t *>(infr_graph_slot_data(&graph, 3U));
  EXPECT_EQ(2, y[0]);
  EXPECT_EQ(1, y[1]);
}

TEST(GraphI8Exec, AnInt8FcFoldsInputZeroPointIntoTheAccumulatorBias) {
  /* A quantised input with zero point 2 contributes `zero_point * sum(w)`
   * to the raw integer dot product; the layer must subtract it in the
   * accumulator bias before requantising. The output zero point is also
   * non-zero, so this case exercises both zero points in one call:
   * row 0: dot=3*1 + (-1)*1=2, correction -2*(1+1)=-4 -> acc=-2, *0.5+1=0;
   * row 1: dot=3*0 + (-1)*2 + 0*1=-2, correction -2*(0+2+1)=-6 -> acc=-8,
   * *0.5+1=-3.
   *
   * 非零输入零点 2 会给整数点积贡献 `zero_point * sum(w)`，图层必须在累加偏置里
   * 先减掉它再再量化。输出零点也非零，一例同时覆盖两个零点：
   * 第 0 行 dot=3*1+(-1)*1=2，校正 -2*(1+1)=-4 -> acc=-2，*0.5+1=0；
   * 第 1 行 dot=3*0+(-1)*2+0*1=-2，校正 -2*(0+2+1)=-6 -> acc=-8，*0.5+1=-3。 */
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  infr_graph_slot slots[3] = {
      i8_slot(4U, 1U, 4U, 1.0), i8_slot(8U, 2U, 4U, 1.0, true), i8_slot(2U, 1U, 2U, 2.0)};
  slots[0].quant.zero_point = 2;
  slots[2].quant.zero_point = 1;
  const std::uint32_t inputs[2] = {0U, 1U};
  const std::uint32_t outputs[1] = {2U};
  const infr_graph_node node = {.op = "fc",
                                .inputs = inputs,
                                .input_count = 2U,
                                .outputs = outputs,
                                .output_count = 1U};
  alignas(8) std::uint8_t workspace_bytes[kLegBytes] = {};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
  alignas(8) std::uint8_t state_bytes[kLegBytes] = {};
  infr_state_region state{};
  ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes, sizeof(state_bytes)));
  infr_graph graph{};
  ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 3U, &node, 1U, &workspace,
                                     nullptr, &state));
  auto *x = static_cast<std::int8_t *>(infr_graph_slot_data(&graph, 0U));
  auto *w = static_cast<std::int8_t *>(infr_graph_slot_data(&graph, 1U));
  const std::int8_t input[4] = {3, -1, 0, 0};
  const std::int8_t weights[8] = {1, 1, 0, 0, 0, 2, 1, 0};
  std::memcpy(x, input, sizeof(input));
  std::memcpy(w, weights, sizeof(weights));
  ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
  const auto *y = static_cast<const std::int8_t *>(infr_graph_slot_data(&graph, 2U));
  const std::int8_t expected[2] = {0, -3};
  infr_test::expect_i8_buffers_parity(expected, y, 2U, "fc input zero point correction");
}

TEST(GraphI8Exec, TrainingRefusesNarrowSlotsBeforeAllocating) {
  /* Reverse bodies and both optimisers index every slot through `float*`.
   * A slot narrower than a float in GRAD/STEP would be zeroed and stepped four
   * bytes per element, past the end of the allocation; rejecting it in
   * `infr_graph_init` keeps the whole training path type-safe while width-4
   * index slots (embedding tokens) remain legal. EVAL remains free to run the
   * same narrow graph.
   *
   * 反向体与两个优化器都用 `float*` 索引每个槽。GRAD/STEP 里比 float 更窄的槽
   * 会按每元素四字节清零/更新，越过分配末尾；在 `infr_graph_init` 统一拒绝，才能
   * 让整条训练路径保持类型安全，同时 width-4 的下标槽（embedding token）仍然合法。
   * EVAL 仍可运行同一张窄图。 */
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  const infr_graph_mode modes[2] = {INFR_GRAPH_GRAD, INFR_GRAPH_STEP};
  for (infr_graph_mode mode : modes) {
    infr_graph_slot slots[2] = {i8_slot(4U, 1U, 4U, 0.5),
                                i8_slot(4U, 1U, 4U, 0.5)};
    const std::uint32_t relu_in[1] = {0U};
    const std::uint32_t relu_out[1] = {1U};
    const infr_graph_node node = {.op = "relu",
                                  .inputs = relu_in,
                                  .input_count = 1U,
                                  .outputs = relu_out,
                                  .output_count = 1U};
    alignas(8) std::uint8_t workspace_bytes[kLegBytes] = {};
    alignas(8) std::uint8_t arena_bytes[kLegBytes] = {};
    infr_workspace workspace{};
    infr_activation_region activation{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes,
                                           sizeof(workspace_bytes)));
    ASSERT_EQ(INFR_OK,
              infr_activation_init(&activation, arena_bytes, sizeof(arena_bytes)));
    infr_graph graph{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_graph_init(&graph, mode, slots, 2U, &node, 1U, &workspace,
                              &activation, nullptr))
        << "mode " << static_cast<int>(mode);
    EXPECT_EQ(0U, infr_workspace_used(&workspace));
    EXPECT_EQ(0U, infr_activation_used(&activation));
  }
}

TEST(GraphI8Exec, ALegacySlotWithNoDtypeIsStillFloat) {
  /* `dtype == 0` is what a caller written before the member existed leaves
   * behind, and every graph written then was f32. This is the one case that
   * keeps every existing caller working, so it is asserted rather than assumed.
   *
   * `dtype == 0`
   * 是"这个成员还不存在时"的调用方留下的东西，而那时写下的每张图都是
   * f32。这是让所有 既有调用方继续工作的那一条，所以要断言而不是假定。 */
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  const infr_graph_slot slots[2] = {
      {.elem_count = 4U, .rows = 1U, .cols = 4U, .is_parameter = 0U},
      {.elem_count = 4U, .rows = 1U, .cols = 4U, .is_parameter = 0U}};
  const std::uint32_t relu_in[1] = {0U};
  const std::uint32_t relu_out[1] = {1U};
  const infr_graph_node nodes[1] = {{.op = "relu",
                                     .inputs = relu_in,
                                     .input_count = 1U,
                                     .outputs = relu_out,
                                     .output_count = 1U}};
  alignas(8) std::uint8_t workspace_bytes[kLegBytes] = {};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes,
                                         sizeof(workspace_bytes)));
  infr_graph graph{};
  ASSERT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes,
                                     1U, &workspace, nullptr, nullptr));
  auto *x = static_cast<float *>(infr_graph_slot_data(&graph, 0U));
  ASSERT_NE(nullptr, x);
  x[0] = -1.5F;
  x[1] = 2.5F;
  x[2] = 0.0F;
  x[3] = 3.0F;
  ASSERT_EQ(INFR_OK, infr_graph_forward(&graph));
  const auto *y = static_cast<const float *>(infr_graph_slot_data(&graph, 1U));
  EXPECT_FLOAT_EQ(0.0F, y[0]);
  EXPECT_FLOAT_EQ(2.5F, y[1]);
}

TEST(GraphI8Exec,
     AMixedDtypeNodeIsRefusedInsteadOfReadingBytesAsSomethingElse) {
  /* An int8 body casts its pointers without looking, so "f32 in, i8 out" would
   * be silent garbage. It is refused at init with the status that says "this
   * version does not accept that shape".
   *
   * int8 的内核体直接强制转换指针、不做判断，所以"f32 进、i8
   * 出"会是静默的垃圾。它在 init 阶段被
   * 拒绝，状态码说的是"本版本不接受这种形状"。 */
  const infr_graph_slot slots[2] = {{.elem_count = 4U,
                                     .rows = 1U,
                                     .cols = 4U,
                                     .is_parameter = 0U}, /* dtype 0 = f32 */
                                    i8_slot(4U, 1U, 4U, 0.5)};
  const std::uint32_t relu_in[1] = {0U};
  const std::uint32_t relu_out[1] = {1U};
  const infr_graph_node nodes[1] = {{.op = "relu",
                                     .inputs = relu_in,
                                     .input_count = 1U,
                                     .outputs = relu_out,
                                     .output_count = 1U}};
  alignas(8) std::uint8_t workspace_bytes[kLegBytes] = {};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes,
                                         sizeof(workspace_bytes)));
  infr_graph graph{};
  EXPECT_EQ(INFR_ERR_UNSUPPORTED,
            infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, 2U, nodes, 1U,
                            &workspace, nullptr, nullptr));
}

TEST(GraphI8Exec, AnIntegerSlotWithoutAQuantRecordIsRefused) {
  /* No scale means no scale to divide by: every kernel that reads one would
   * reject it at run time, which is *after* the graph was declared well formed.
   * Refusing it at init keeps `infr_graph_init` the one place that answers "can
   * this graph run".
   *
   * 没有 scale 就没有可除的
   * scale：每个读它的内核都会在运行期拒绝，而那是图被宣布合法**之后**。 在 init
   * 拒绝它，才能让 `infr_graph_init` 成为"这张图能不能跑"的唯一答案。 */
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  small_graph chain;
  chain.build_chain();
  chain.slots[2].quant = infr_quant{}; /* kind == INFR_QUANT_NONE */
  alignas(8) std::uint8_t workspace_bytes[kLegBytes] = {};
  infr_workspace workspace{};
  ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes,
                                         sizeof(workspace_bytes)));
  alignas(8) std::uint8_t state_bytes[kLegBytes] = {};
  infr_state_region state{};
  ASSERT_EQ(INFR_OK, infr_state_init(&state, state_bytes, sizeof(state_bytes)));
  infr_graph graph{};
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_graph_init(&graph, INFR_GRAPH_EVAL, chain.slots.data(),
                            static_cast<std::uint32_t>(chain.slots.size()),
                            chain.nodes.data(),
                            static_cast<std::uint32_t>(chain.nodes.size()),
                            &workspace, nullptr, &state));
}
