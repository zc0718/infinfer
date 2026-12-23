// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_contract
 * @file
 * @brief [en] The mandated dispatch matrix for `conv2d`/`dwconv2d`: every
 * variant x shape x scratch capacity must answer bit-identically to the scalar
 * reference.
 * @brief [zh] `conv2d`/`dwconv2d` 的强制分派矩阵：每个变体 x 形状 x
 * 暂存容量都必须与 scalar 参考 逐位一致。
 * @note [en] The existing parity suite compares **tiers** (`kernel_parity_*`).
 * It cannot see the branches this file exists for: a shape that takes the fused
 * depthwise cell, a shape that takes the halo staging, and a workspace that is
 * exactly one byte short of the staging buffer (where the operator falls back
 * to the border-checked gather). Those are selected by shape and by capacity,
 * not by tier, and a wrong continuation of any of them produces plausible
 * numbers rather than a crash -- IE's `test_cnn_kernels.c` (N6 of
 * `PLAN-IE-ABSORB-2026-12-11.md`) is the same matrix for its 15 int8 variants.
 * @note [en] Three instruments, all read back from public API only:
 *            1. **bit-identical output** against a reference run of the same
 * shape pinned to `INFR_TIER_SCALAR` with a generous workspace, across the
 * capacity sweep
 *               `{0, 1, measured minimum - 1, measured minimum, +pad, full}`;
 *            2. **call counts** through shims registered at `INFR_TIER_AUTOVEC`
 * (the one tier no build ships; the trick is `graph_call_count.cpp`'s) so the
 * test can name **which** branch ran -- deleting the fused cell turns the count
 * assertion red even though the fallback still computes the right values;
 *            3. **the workspace cursor** is back at zero after every call and
 * after every refusal (INV-8: an `EVAL` loop may not grow).
 * @note [en] The minimum capacity is **measured per shape** (exponential probe
 * + binary search), never hard-coded: D3 of the plan says a cost is a number
 * from a command, and the documented `workspace` requirement is a floor -- the
 * staging buffer and the packed weights are opportunistic allocations whose
 * failure falls back.
 * @note [zh] 既有 parity
 * 套件比的是**档位**（`kernel_parity_*`），看不到本文件存在的那些分支：
 *            走融合深卷积格的形状、走边框暂存的形状、以及工作区刚好比暂存缓冲少一个字节时
 *            （算子退回带边界检查的
 * gather）。这些由形状与容量选择、不由档位选择，而任何一条
 *            接错都给出看似合理的数字而不是崩溃——IE 的 `test_cnn_kernels.c`
 *            （`PLAN-IE-ABSORB-2026-12-11.md` N6）就是同一张矩阵，对着它的 15
 * 个 int8 变体。
 * @note [zh] 三件仪器，全部只经公开 API 读回：
 *            1. **逐位输出**对照同形状、钉死
 * `INFR_TIER_SCALAR`、给足工作区的参考运行，扫
 *               `{0, 1, 实测最小 - 1, 实测最小, +pad, 满}` 六档容量；
 *            2. **调用计数**：把 shim 登记在
 * `INFR_TIER_AUTOVEC`（唯一没有构建会产出的档， 手法来自
 * `graph_call_count.cpp`），于是用例能点名**哪个**分支跑了——删掉融合格
 *               会让计数断言变红，尽管回退路径仍然算出正确的值；
 *            3. **工作区游标**在每次成功与每次拒绝之后都回到零（INV-8：`EVAL`
 * 循环不许越长越胖）。
 * @note [zh] 最小容量**逐形状实测**（倍增探测 + 二分），绝不硬编码：计划的 D3
 * 要求代价是命令里 读出来的数，而文档承诺的 `workspace`
 * 需求是**下界**——暂存缓冲与打包权重都是机会性 分配，失败即回退。
 * @since 0.1.0
 */

namespace {

/* A small deterministic corpus: an integer LCG keeps the values identical on
 * every target, so a failure reproduces by shape name rather than by seed
 * hunting.
 *
 * 小型确定性语料：整数 LCG
 * 让每个目标上的值相同，于是失败按形状名复现，而不是靠找种子。 */
float sample(std::uint32_t seed) {
  const std::uint32_t state = (seed * 1664525U) + 1013904223U;
  const std::int32_t centred =
      static_cast<std::int32_t>((state >> 8) % 2001U) - 1000;
  return static_cast<float>(centred) / 500.0F;
}

std::int8_t sample_i8(std::uint32_t seed) {
  const std::uint32_t state = (seed * 1664525U) + 1013904223U;
  return static_cast<std::int8_t>(
      static_cast<std::int32_t>((state >> 8) % 255U) - 127);
}

/* One geometry: everything that decides which branch runs. The capacities are
 * **not** here on purpose -- they are measured per shape further down.
 *
 * 一个几何：决定走哪条分支的全部信息。容量刻意**不**在这里——它由下面的用例逐形状实测。
 */
struct Geometry {
  const char *name;
  std::uint32_t in_h;
  std::uint32_t in_w;
  std::uint32_t in_c;
  std::uint32_t out_c;
  std::uint32_t kernel;
  std::uint32_t stride;
  std::uint32_t pad;
  std::uint32_t groups;
  bool bias;
};

/* The counting table only varies the zero point on top of a geometry, so it
 * gets its own row type instead of a second boolean flag the capacity table
 * does not use.
 *
 * 计数表只在几何之上变化零点，所以用它自己的行类型，而不是给容量表不用的第二个布尔位。
 */
struct I8ShapeCount {
  Geometry g;
  std::int32_t zero_point;
};

struct F32Case {
  Geometry g{};
  std::uint32_t out_h = 0U;
  std::uint32_t out_w = 0U;
  std::vector<float> input;
  std::vector<float> filter;
  std::vector<float> bias;
  std::vector<float> want;
  infr_shape in_shape{};
  infr_shape filter_shape{};
  infr_shape out_shape{};
  infr_tensor in_tensor{};
  infr_tensor filter_tensor{};
  infr_tensor out_tensor{};
  infr_conv2d_params params{};
};

struct I8Case {
  Geometry g{};
  std::uint32_t out_h = 0U;
  std::uint32_t out_w = 0U;
  bool per_channel = false;
  std::int32_t zero_point = 0;
  std::vector<std::int8_t> input;
  std::vector<std::int8_t> filter;
  std::vector<std::int32_t> bias;
  std::vector<float> channel_scales;
  std::vector<std::int8_t> want;
  infr_shape in_shape{};
  infr_shape filter_shape{};
  infr_shape out_shape{};
  infr_tensor in_tensor{};
  infr_tensor filter_tensor{};
  infr_tensor out_tensor{};
  infr_conv2d_params params{};
};

std::uint32_t out_extent(std::uint32_t in, std::uint32_t kernel,
                         std::uint32_t pad, std::uint32_t stride) {
  return ((in + (2U * pad) - kernel) / stride) + 1U;
}

/* The window a shape gathers: `kh * kw * in_c / groups`. It is the first term
 * of both documented scratch floors and the quantity every branch condition is
 * written in.
 *
 * 一个形状要 gather 的窗口：`kh * kw * in_c /
 * groups`。它是两处文档承诺的暂存下界的第一项， 也是每条分支条件写成的量。 */
std::uint32_t window_len(const Geometry &g) {
  return g.kernel * g.kernel * (g.in_c / g.groups);
}

/* The fused depthwise cell, exactly as `conv2d.cpp` spells the condition: a 3x3
 * window with one input channel per group, and the `dwconv3x3` row present (the
 * scalar tier always has it).
 *
 * 融合深卷积格，条件与 `conv2d.cpp` 的写法完全一致：3x3
 * 窗口、每组一个输入通道，且 `dwconv3x3` 行在场（scalar 档永远在场）。 */
bool uses_fused(const Geometry &g) {
  return g.kernel == 3U && (g.in_c / g.groups) == 1U;
}

void build_shapes(F32Case *c) {
  const Geometry &g = c->g;
  c->out_h = out_extent(g.in_h, g.kernel, g.pad, g.stride);
  c->out_w = out_extent(g.in_w, g.kernel, g.pad, g.stride);
  c->in_shape = {};
  const std::uint32_t in_dims[4] = {1U, g.in_h, g.in_w, g.in_c};
  EXPECT_EQ(INFR_OK, infr_shape_init(&c->in_shape, 4U, in_dims));
  c->filter_shape = {};
  const std::uint32_t filter_dims[4] = {g.out_c, g.kernel, g.kernel,
                                        g.in_c / g.groups};
  EXPECT_EQ(INFR_OK, infr_shape_init(&c->filter_shape, 4U, filter_dims));
  c->out_shape = {};
  const std::uint32_t out_dims[4] = {1U, c->out_h, c->out_w, g.out_c};
  EXPECT_EQ(INFR_OK, infr_shape_init(&c->out_shape, 4U, out_dims));

  c->input.resize(static_cast<std::size_t>(g.in_h) * g.in_w * g.in_c);
  c->filter.resize(static_cast<std::size_t>(g.out_c) * window_len(g));
  c->bias.resize(g.out_c);
  for (std::size_t i = 0; i < c->input.size(); ++i) {
    c->input[i] = sample(static_cast<std::uint32_t>(i) + 1U);
  }
  for (std::size_t i = 0; i < c->filter.size(); ++i) {
    c->filter[i] = sample(static_cast<std::uint32_t>(i) + 7919U);
  }
  for (std::size_t i = 0; i < c->bias.size(); ++i) {
    c->bias[i] = sample(static_cast<std::uint32_t>(i) + 104729U) * 0.25F;
  }

  EXPECT_EQ(INFR_OK, infr_tensor_init(&c->in_tensor, c->input.data(),
                                      INFR_DTYPE_F32, &c->in_shape));
  EXPECT_EQ(INFR_OK, infr_tensor_init(&c->filter_tensor, c->filter.data(),
                                      INFR_DTYPE_F32, &c->filter_shape));
  c->params = {};
  c->params.kernel_h = g.kernel;
  c->params.kernel_w = g.kernel;
  c->params.stride_h = g.stride;
  c->params.stride_w = g.stride;
  c->params.pad_h = g.pad;
  c->params.pad_w = g.pad;
  c->params.in_channels = g.in_c;
  c->params.out_channels = g.out_c;
  c->params.groups = g.groups;
}

void build_shapes(I8Case *c) {
  const Geometry &g = c->g;
  c->out_h = out_extent(g.in_h, g.kernel, g.pad, g.stride);
  c->out_w = out_extent(g.in_w, g.kernel, g.pad, g.stride);
  c->in_shape = {};
  const std::uint32_t in_dims[4] = {1U, g.in_h, g.in_w, g.in_c};
  EXPECT_EQ(INFR_OK, infr_shape_init(&c->in_shape, 4U, in_dims));
  c->filter_shape = {};
  const std::uint32_t filter_dims[4] = {g.out_c, g.kernel, g.kernel,
                                        g.in_c / g.groups};
  EXPECT_EQ(INFR_OK, infr_shape_init(&c->filter_shape, 4U, filter_dims));
  c->out_shape = {};
  const std::uint32_t out_dims[4] = {1U, c->out_h, c->out_w, g.out_c};
  EXPECT_EQ(INFR_OK, infr_shape_init(&c->out_shape, 4U, out_dims));

  c->input.resize(static_cast<std::size_t>(g.in_h) * g.in_w * g.in_c);
  c->filter.resize(static_cast<std::size_t>(g.out_c) * window_len(g));
  c->bias.resize(g.out_c);
  c->channel_scales.resize(g.out_c);
  for (std::size_t i = 0; i < c->input.size(); ++i) {
    c->input[i] = sample_i8(static_cast<std::uint32_t>(i) + 3U);
  }
  for (std::size_t i = 0; i < c->filter.size(); ++i) {
    c->filter[i] = sample_i8(static_cast<std::uint32_t>(i) + 6151U);
  }
  for (std::size_t i = 0; i < c->bias.size(); ++i) {
    c->bias[i] = static_cast<std::int32_t>((i * 37U) % 101U) - 50;
  }
  for (std::size_t i = 0; i < c->channel_scales.size(); ++i) {
    c->channel_scales[i] = 0.01F + (0.001F * static_cast<float>(i));
  }

  EXPECT_EQ(INFR_OK, infr_tensor_init(&c->in_tensor, c->input.data(),
                                      INFR_DTYPE_I8, &c->in_shape));
  EXPECT_EQ(INFR_OK, infr_tensor_init(&c->filter_tensor, c->filter.data(),
                                      INFR_DTYPE_I8, &c->filter_shape));
  c->in_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
  c->in_tensor.quant.scale = 0.02F;
  c->in_tensor.quant.zero_point = c->zero_point;
  if (c->per_channel) {
    c->filter_tensor.quant.kind = INFR_QUANT_PER_CHANNEL;
    c->filter_tensor.quant.channel_scales = c->channel_scales.data();
  } else {
    c->filter_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
    c->filter_tensor.quant.scale = 0.03F;
  }
  c->params = {};
  c->params.kernel_h = g.kernel;
  c->params.kernel_w = g.kernel;
  c->params.stride_h = g.stride;
  c->params.stride_w = g.stride;
  c->params.pad_h = g.pad;
  c->params.pad_w = g.pad;
  c->params.in_channels = g.in_c;
  c->params.out_channels = g.out_c;
  c->params.groups = g.groups;
}

/* One run over a caller-sized arena. The output buffer arrives filled with a
 * sentinel byte pattern so a refusal that wrote half a feature map is visible:
 * every refusal in this operator happens before the first store, and the
 * sentinel is what holds that claim.
 *
 * 一次运行，arena
 * 容量由调用方给。输出缓冲先填哨兵字节，于是"拒绝了却写了一半特征图"会可见：
 * 本算子的每次拒绝都发生在第一次写之前，而哨兵正是钉住这条主张的东西。 */
struct RunResult {
  infr_status status = INFR_OK;
  std::size_t used_after = 0U;
};

constexpr unsigned char kSentinelByte = 0x5AU;

RunResult run_f32(const F32Case &c, std::size_t capacity,
                  std::vector<float> *out) {
  out->resize(static_cast<std::size_t>(c.out_h) * c.out_w * c.g.out_c);
  std::memset(out->data(), kSentinelByte, out->size() * sizeof(float));

  std::vector<unsigned char> arena(capacity == 0U ? 1U : capacity, 0xA5U);
  infr_workspace ws{};
  EXPECT_EQ(INFR_OK, infr_workspace_init(&ws, arena.data(), capacity));
  infr_tensor out_tensor{};
  EXPECT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out->data(), INFR_DTYPE_F32,
                                      &c.out_shape));

  RunResult result{};
  result.status = infr_conv2d_f32(&c.in_tensor, &c.filter_tensor,
                                  c.g.bias ? c.bias.data() : nullptr, &c.params,
                                  &out_tensor, &ws);
  result.used_after = infr_workspace_used(&ws);
  return result;
}

RunResult run_i8(const I8Case &c, std::size_t capacity,
                 std::vector<std::int8_t> *out) {
  out->resize(static_cast<std::size_t>(c.out_h) * c.out_w * c.g.out_c);
  std::memset(out->data(), kSentinelByte, out->size());

  std::vector<unsigned char> arena(capacity == 0U ? 1U : capacity, 0xA5U);
  infr_workspace ws{};
  EXPECT_EQ(INFR_OK, infr_workspace_init(&ws, arena.data(), capacity));
  infr_tensor out_tensor{};
  EXPECT_EQ(INFR_OK, infr_tensor_init(&out_tensor, out->data(), INFR_DTYPE_I8,
                                      &c.out_shape));
  out_tensor.quant.kind = INFR_QUANT_PER_TENSOR;
  out_tensor.quant.scale = 0.05F;
  out_tensor.quant.zero_point = -12;

  RunResult result{};
  result.status = infr_conv2d_i8(&c.in_tensor, &c.filter_tensor,
                                 c.g.bias ? c.bias.data() : nullptr, &c.params,
                                 &out_tensor, &ws);
  result.used_after = infr_workspace_used(&ws);
  return result;
}

/* Sentinel equality, done on bytes because the corpus can contain any bit
 * pattern a float can. */
bool same_bytes(const float *a, const float *b, std::size_t count) {
  return std::memcmp(a, b, count * sizeof(float)) == 0;
}

/* Exponential probe from 0 (which always fails with a non-empty window) to the
 * first success, then binary search: returns the smallest capacity that
 * succeeds. Both ends are asserted, so a search that never found a success
 * cannot pass silently.
 *
 * 从
 * 0（窗口非空，必然失败）倍增探测到首次成功，再二分：返回能成功的最小容量。两端都断言，
 * 于是"一次也没找到成功"的搜索无法静默通过。 */
template <typename Case, typename Run, typename Out>
std::size_t measure_minimum(const Case &c, Run run, Out *scratch) {
  std::size_t low = 0U;
  std::size_t high = 1U;
  constexpr std::size_t kProbeCeiling = std::size_t{64} * 1024U * 1024U;
  bool found = false;
  while (high <= kProbeCeiling) {
    if (run(c, high, scratch).status == INFR_OK) {
      found = true;
      break;
    }
    low = high;
    high *= 2U;
  }
  EXPECT_TRUE(found) << c.g.name
                     << ": no capacity up to the probe ceiling succeeds";
  if (!found) {
    return 0U;
  }
  while (low + 1U < high) {
    const std::size_t mid = low + ((high - low) / 2U);
    if (run(c, mid, scratch).status == INFR_OK) {
      high = mid;
    } else {
      low = mid;
    }
  }
  return high;
}

/* The reference run: the same shape, pinned to the scalar reference, with a
 * workspace far above any measured minimum so the opportunistic allocations
 * (staging, packed weights) all engage.
 *
 * 参考运行：同形状、钉死 scalar
 * 参考、工作区远大于任何实测最小值，于是机会性分配（暂存、打包 权重）全部生效。
 */
template <typename Case, typename Run, typename Out>
void build_reference(Case *c, Run run, Out *want) {
  ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
  const RunResult result = run(*c, std::size_t{1} * 1024U * 1024U, want);
  ASSERT_EQ(INFR_OK, result.status) << c->g.name << ": reference run refused";
  ASSERT_EQ(0U, result.used_after)
      << c->g.name << ": the workspace must be rewound after a success";
}

} // namespace

/* The fp32 half: ten shapes covering the branch selectors of `infr_conv2d_f32`.
 *
 *  fp32 一半：十个形状，覆盖 `infr_conv2d_f32` 的分支选择器。
 */
TEST(Conv2dVariantMatrix, F32ShapesAndScratchCapacitiesMatchScalarBitwise) {
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  if (infr_backend_conv2d_f32_present() != 0) {
    GTEST_SKIP() << "a vendor f32 convolution owns the whole call and uses no scalar scratch";
  }
  ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));

  const Geometry shapes[] = {
      /* dense 3x3, one group, padding 0: the per-group `fc` path with the
       * interior bulk-move gather on interior pixels. 稠密
       * 3x3、单组、零填充：逐分组 `fc` 路径，内部像素走批量移动 gather。 */
      {"f32 dense 3x3", 8U, 8U, 8U, 8U, 3U, 1U, 0U, 1U, true},
      /* depthwise 3x3: the fused `dwconv3x3` cell, one call per output pixel.
       * 深卷积 3x3：融合 `dwconv3x3` 格，每个输出像素一次调用。 */
      {"f32 dw 3x3 fused", 8U, 8U, 16U, 16U, 3U, 1U, 0U, 16U, true},
      /* dense 1x1 without bias: window == channels, no `add` call at all.
       * 无偏置的稠密 1x1：窗口等于通道数，完全没有 `add` 调用。 */
      {"f32 dense 1x1 nobias", 6U, 6U, 8U, 4U, 1U, 1U, 0U, 1U, false},
      /* dense 5x5: a window that is not 3x3, so the fused cell cannot apply.
       * 稠密 5x5：窗口不是 3x3，融合格不适用。 */
      {"f32 dense 5x5", 9U, 9U, 4U, 6U, 5U, 1U, 0U, 1U, true},
      /* dense 3x3, stride 2, padding 1: staging engages and border pixels
       * exist. 稠密 3x3、步长 2、填充 1：暂存生效，且存在边框像素。 */
      {"f32 dense 3x3 s2 p1", 9U, 9U, 8U, 8U, 3U, 2U, 1U, 1U, true},
      /* dense 3x3 with a single input channel: `groups == 1` but `in_per_group
       * == 1`, so the fused cell applies to a dense convolution too -- the loop
       * in the source covers both. 单输入通道的稠密 3x3：`groups == 1` 但
       * `in_per_group == 1`，融合格对稠密卷积也适用 ——源码里的循环两种都覆盖。
       */
      {"f32 dense 3x3 c1", 7U, 7U, 1U, 4U, 3U, 1U, 0U, 1U, true},
      /* depthwise 5x5: per-group path with `groups == in_c > 1`.
       * 深卷积 5x5：`groups == in_c > 1` 的逐分组路径。 */
      {"f32 dw 5x5", 9U, 9U, 12U, 12U, 5U, 1U, 0U, 12U, true},
      /* dense 3x3 without bias on a non-square input.
       * 非方形输入上的无偏置稠密 3x3。 */
      {"f32 dense 3x3 nobias", 10U, 7U, 16U, 8U, 3U, 1U, 0U, 1U, false},
      /* depthwise 3x3, stride 2, padding 1: fused cell and staging in one
       * shape. 深卷积 3x3、步长 2、填充 1：融合格与暂存在同一个形状里。 */
      {"f32 dw 3x3 s2 p1", 9U, 9U, 8U, 8U, 3U, 2U, 1U, 8U, true},
      /* depthwise 3x3 with a single output column: out_w == 1, so a paired
       * implementation (where the build has one) must not pair, and the last
       * column is answered alone. 单输出列的深卷积 3x3：`out_w ==
       * 1`，于是成对实现（构建里有的话）不配成对，最后一列 单独作答。 */
      {"f32 dw 3x3 one col", 6U, 3U, 8U, 8U, 3U, 1U, 0U, 8U, false},
  };

  for (const Geometry &g : shapes) {
    SCOPED_TRACE(g.name);
    F32Case c{};
    c.g = g;
    build_shapes(&c);
    build_reference(&c, run_f32, &c.want);

    std::vector<float> got;
    const std::size_t minimum = measure_minimum(c, run_f32, &got);
    ASSERT_GT(minimum, 1U)
        << "a convolution with a non-empty window cannot run in <= 1 byte";

    /* `0`, `1` and one byte below the measured minimum: a clean refusal, and
     * the sentinel proves nothing was written.
     *
     * `0`、`1` 与比实测最小值少一字节：干净的拒绝，哨兵证明什么都没写。 */
    for (const std::size_t capacity :
         {std::size_t{0}, std::size_t{1}, minimum - 1U}) {
      const RunResult refused = run_f32(c, capacity, &got);
      EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, refused.status)
          << "capacity " << capacity << " must be refused, not approximated";
      EXPECT_EQ(0U, refused.used_after)
          << "a refusal must rewind the workspace";
      bool untouched = true;
      const auto *bytes = reinterpret_cast<const unsigned char *>(got.data());
      for (std::size_t i = 0; i < got.size() * sizeof(float); ++i) {
        untouched = untouched && bytes[i] == kSentinelByte;
      }
      EXPECT_TRUE(untouched) << "a refusal must not write to the output";
    }

    /* The measured minimum is the **degraded** capacity: the opportunistic
     * staging buffer cannot fit, so the operator falls back to the
     * border-checked gather. That path and the staged one must agree bit for
     * bit with the generous reference.
     *
     * 实测最小值就是**退化**容量：机会性的暂存缓冲放不下，算子退回带边界检查的
     * gather。那条 路径与暂存路径必须与给足工作区的参考逐位相同。 */
    for (const std::size_t capacity :
         {minimum, minimum + 64U, (4U * minimum) + 4096U}) {
      const RunResult ran = run_f32(c, capacity, &got);
      ASSERT_EQ(INFR_OK, ran.status) << "capacity " << capacity;
      EXPECT_EQ(0U, ran.used_after) << "a success must rewind the workspace";
      ASSERT_EQ(c.want.size(), got.size());
      EXPECT_TRUE(same_bytes(c.want.data(), got.data(), got.size()))
          << "capacity " << capacity << " diverged from the scalar reference";
    }
  }
}

/* The int8 half: eight shapes covering the same selectors plus the quantisation
 * splits -- asymmetric input (zero point != 0 takes the correction path),
 * per-tensor against per-channel filter (the requantisation call shape
 * changes), and bias folded into the correction.
 *
 * int8
 * 一半：八个形状覆盖同一批选择器，外加量化分叉——非对称输入（零点非零走校正路径）、
 * 逐张量对逐通道滤波（再量化的调用形状改变）、以及偏置并进校正。
 */
TEST(Conv2dVariantMatrix, I8ShapesAndScratchCapacitiesMatchScalarBitwise) {
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));

  struct I8Shape {
    Geometry g;
    bool per_channel;
    std::int32_t zero_point;
  };
  const I8Shape shapes[] = {
      {"i8 dense 3x3 per-tensor", 8U, 8U, 8U, 8U, 3U, 1U, 0U, 1U, true, false,
       0},
      {"i8 dense 3x3 per-channel zp5", 8U, 8U, 8U, 8U, 3U, 1U, 0U, 1U, true,
       true, 5},
      {"i8 dw 3x3 per-channel", 8U, 8U, 16U, 16U, 3U, 1U, 0U, 16U, true, true,
       0},
      {"i8 dense 1x1 per-tensor", 6U, 6U, 8U, 4U, 1U, 1U, 0U, 1U, false, false,
       0},
      {"i8 dense 5x5 per-channel s2", 9U, 9U, 4U, 4U, 5U, 2U, 0U, 1U, true,
       true, 3},
      {"i8 dw 5x5 per-tensor", 9U, 9U, 12U, 12U, 5U, 1U, 0U, 12U, true, false,
       0},
      {"i8 dense 3x3 per-tensor nobias", 10U, 7U, 16U, 8U, 3U, 1U, 0U, 1U,
       false, false, 0},
      {"i8 dense 3x3 one col", 6U, 3U, 8U, 8U, 3U, 1U, 0U, 1U, true, false, 0},
  };

  for (const I8Shape &shape : shapes) {
    SCOPED_TRACE(shape.g.name);
    I8Case c{};
    c.g = shape.g;
    c.per_channel = shape.per_channel;
    c.zero_point = shape.zero_point;
    build_shapes(&c);
    build_reference(&c, run_i8, &c.want);

    std::vector<std::int8_t> got;
    const std::size_t minimum = measure_minimum(c, run_i8, &got);
    ASSERT_GT(minimum, 1U);

    for (const std::size_t capacity :
         {std::size_t{0}, std::size_t{1}, minimum - 1U}) {
      const RunResult refused = run_i8(c, capacity, &got);
      EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, refused.status)
          << "capacity " << capacity;
      EXPECT_EQ(0U, refused.used_after);
      bool untouched = true;
      for (const std::int8_t value : got) {
        untouched =
            untouched && static_cast<unsigned char>(value) == kSentinelByte;
      }
      EXPECT_TRUE(untouched) << "a refusal must not write to the output";
    }

    for (const std::size_t capacity :
         {minimum, minimum + 64U, (4U * minimum) + 4096U}) {
      const RunResult ran = run_i8(c, capacity, &got);
      ASSERT_EQ(INFR_OK, ran.status) << "capacity " << capacity;
      EXPECT_EQ(0U, ran.used_after);
      ASSERT_EQ(c.want.size(), got.size());
      EXPECT_TRUE(std::memcmp(c.want.data(), got.data(), got.size()) == 0)
          << "capacity " << capacity << " diverged from the scalar reference";
    }
  }
}

/* Which branch ran: the values cannot answer this -- every branch is supposed
 * to compute the same numbers -- so the count of calls per kernel name does.
 * The shims register at `INFR_TIER_AUTOVEC` (no build ships that tier) and
 * forward to the scalar row; the call-count mechanism is
 * `graph_call_count.cpp`'s.
 *
 * 哪个分支跑了：数值回答不了这个问题——每个分支本来就该算出同样的数——所以由"每个内核名字的
 * 调用次数"来回答。shim 登记在
 * `INFR_TIER_AUTOVEC`（没有构建产出这一档）并转发给 scalar 行；
 * 调用计数的手法来自 `graph_call_count.cpp`。
 */
namespace {

std::uint32_t g_fc_calls = 0U;
std::uint32_t g_add_calls = 0U;
std::uint32_t g_dwconv_calls = 0U;
std::uint32_t g_dot_calls = 0U;
std::uint32_t g_requant_calls = 0U;

infr_kernel_fn scalar_body(const char *name, infr_dtype dtype,
                           infr_quant_kind quant) {
  const infr_kernel_desc *row =
      infr_kernel_find(name, dtype, quant, INFR_TIER_SCALAR);
  return row == nullptr ? nullptr : row->fn;
}

infr_status counting_fc(const void *const *inputs, void *const *outputs,
                        std::uint32_t element_count, const infr_quant *quant) {
  ++g_fc_calls;
  return scalar_body("fc", INFR_DTYPE_F32,
                     INFR_QUANT_NONE)(inputs, outputs, element_count, quant);
}

infr_status counting_add(const void *const *inputs, void *const *outputs,
                         std::uint32_t element_count, const infr_quant *quant) {
  ++g_add_calls;
  return scalar_body("add", INFR_DTYPE_F32,
                     INFR_QUANT_NONE)(inputs, outputs, element_count, quant);
}

infr_status counting_dwconv(const void *const *inputs, void *const *outputs,
                            std::uint32_t element_count,
                            const infr_quant *quant) {
  ++g_dwconv_calls;
  return scalar_body("dwconv3x3", INFR_DTYPE_F32,
                     INFR_QUANT_NONE)(inputs, outputs, element_count, quant);
}

infr_status counting_dot(const void *const *inputs, void *const *outputs,
                         std::uint32_t element_count, const infr_quant *quant) {
  ++g_dot_calls;
  return scalar_body("dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR)(
      inputs, outputs, element_count, quant);
}

infr_status counting_requant(const void *const *inputs, void *const *outputs,
                             std::uint32_t element_count,
                             const infr_quant *quant) {
  ++g_requant_calls;
  return scalar_body("requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR)(
      inputs, outputs, element_count, quant);
}

void reset_counts() {
  g_fc_calls = 0U;
  g_add_calls = 0U;
  g_dwconv_calls = 0U;
  g_dot_calls = 0U;
  g_requant_calls = 0U;
}

/* In one process running the whole binary, `graph_call_count.cpp` may already
 * own the AUTOVEC slot; registering a second, different body is a conflicting
 * duplicate. Every ctest case runs in its own process, so this only guards the
 * direct `./unit_tests` invocation -- and it skips rather than failing, because
 * "another case owns the instrumentation" is not a defect of this code.
 *
 * 整二进制单进程运行时，`graph_call_count.cpp` 可能已经占了 AUTOVEC
 * 槽；再登记一个不同的体是 冲突的重复行。ctest 每个用例一个进程，所以这只在直接
 * `./unit_tests` 时生效——而且是跳过而不是
 * 失败，因为"另一个用例占着仪器"不是本代码的缺陷。 */
bool register_counting_rows() {
  static const infr_kernel_desc rows[] = {
      {.name = "fc",
       .dtype = INFR_DTYPE_F32,
       .quant = INFR_QUANT_NONE,
       .tier = INFR_TIER_AUTOVEC,
       .fn = counting_fc},
      {.name = "add",
       .dtype = INFR_DTYPE_F32,
       .quant = INFR_QUANT_NONE,
       .tier = INFR_TIER_AUTOVEC,
       .fn = counting_add},
      {.name = "dwconv3x3",
       .dtype = INFR_DTYPE_F32,
       .quant = INFR_QUANT_NONE,
       .tier = INFR_TIER_AUTOVEC,
       .fn = counting_dwconv},
      {.name = "dot",
       .dtype = INFR_DTYPE_I8,
       .quant = INFR_QUANT_PER_TENSOR,
       .tier = INFR_TIER_AUTOVEC,
       .fn = counting_dot},
      {.name = "requant",
       .dtype = INFR_DTYPE_I32,
       .quant = INFR_QUANT_PER_TENSOR,
       .tier = INFR_TIER_AUTOVEC,
       .fn = counting_requant},
  };
  for (const infr_kernel_desc &row : rows) {
    if (infr_kernel_find(row.name, row.dtype, row.quant, INFR_TIER_AUTOVEC) !=
        nullptr) {
      return false;
    }
    if (infr_kernel_register(&row) != INFR_OK) {
      return false;
    }
  }
  return true;
}

} // namespace

TEST(Conv2dVariantMatrix, EveryShapeTakesTheExpectedBranch) {
  ASSERT_EQ(INFR_OK, infr_kernel_init());
  ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
  if (!register_counting_rows()) {
    GTEST_SKIP() << "INFR_TIER_AUTOVEC is already instrumented by another case "
                    "in this process";
  }
  ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_AUTOVEC));

  const Geometry f32_shapes[] = {
      {"count dense 3x3", 8U, 8U, 8U, 8U, 3U, 1U, 0U, 1U, true},
      {"count dw 3x3 fused", 8U, 8U, 16U, 16U, 3U, 1U, 0U, 16U, true},
      {"count dense 3x3 c1", 7U, 7U, 1U, 4U, 3U, 1U, 0U, 1U, true},
      {"count dw 5x5 per-group", 9U, 9U, 12U, 12U, 5U, 1U, 0U, 12U, true},
      {"count dense 3x3 nobias", 10U, 7U, 16U, 8U, 3U, 1U, 0U, 1U, false},
      {"count dw 3x3 s2 p1", 9U, 9U, 8U, 8U, 3U, 2U, 1U, 8U, true},
      {"count dw 3x3 one col", 6U, 3U, 8U, 8U, 3U, 1U, 0U, 8U, false},
  };

  for (const Geometry &g : f32_shapes) {
    SCOPED_TRACE(g.name);
    if (infr_backend_conv2d_f32_present() != 0) {
      /* A vendor f32 convolution takes the whole call before the scalar/AUTOVEC
       * shims; that path is covered by the vendor-aware convolution tests. */
      continue;
    }
    F32Case c{};
    c.g = g;
    build_shapes(&c);
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
    build_reference(&c, run_f32, &c.want);
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_AUTOVEC));

    reset_counts();
    std::vector<float> got;
    const RunResult ran = run_f32(c, std::size_t{1} * 1024U * 1024U, &got);
    ASSERT_EQ(INFR_OK, ran.status);
    EXPECT_TRUE(same_bytes(c.want.data(), got.data(), got.size()))
        << "the counted run must not change numbers";

    const std::uint32_t windows = c.out_h * c.out_w;
    if (uses_fused(g)) {
      /* The fused cell is one `dwconv3x3` call per output pixel and no `fc` at
       * all. This is the assertion that turns red when the fused branch is
       * deleted, even though the per-channel fallback still computes the right
       * values.
       *
       * 融合格是每个输出像素一次 `dwconv3x3`、完全没有
       * `fc`。删掉融合分支时变红的就是这条 ——尽管逐通道回退仍然算出正确的值。
       */
      EXPECT_EQ(windows, g_dwconv_calls)
          << "the fused cell must batch a whole pixel";
      EXPECT_EQ(0U, g_fc_calls)
          << "a fused pixel must not also run per-channel dots";
    } else {
      EXPECT_EQ(0U, g_dwconv_calls)
          << "the fused cell must not fire on a non-3x3 or grouped shape";
      if (infr_kernel_pairs_windows() != 0) {
        /* A paired build answers two windows per call where both are interior;
         * borders and odd last columns fall back to one. Assert the bracket
         * both implementations keep.
         *
         * 成对的构建在两个窗口都在内部时一次调用答两窗；边框与奇数尾列退回单窗。断言两种
         * 实现都守住的区间。 */
        EXPECT_GE(g_fc_calls, g.groups * ((windows + 1U) / 2U));
        EXPECT_LE(g_fc_calls, g.groups * windows);
      } else {
        EXPECT_EQ(g.groups * windows, g_fc_calls)
            << "one group call per window on an unpaired build";
      }
    }
    if (infr_kernel_has("add", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_VENDOR) != 0) {
      /* The vendor add row owns the bias epilogue before the AUTOVEC shim is
       * consulted; the shim must stay silent instead of being counted as the
       * provider of the epilogue.
       *
       * 厂商 add 行在查询 AUTOVEC shim 之前接管偏差尾声；shim 必须保持沉默，不应被当作
       * 尾声的提供者来计数。 */
      EXPECT_EQ(0U, g_add_calls)
          << "the vendor add row owns the bias epilogue, not the AUTOVEC shim";
    } else {
      EXPECT_EQ(g.bias ? windows : 0U, g_add_calls)
          << "the bias epilogue runs once per window, and not at all without one";
    }
  }

  const I8ShapeCount shapes_i8[] = {
      {"count i8 dense 3x3", 8U, 8U, 8U, 8U, 3U, 1U, 0U, 1U, true, 0},
      {"count i8 dense 3x3 zp5", 8U, 8U, 8U, 8U, 3U, 1U, 0U, 1U, true, 5},
      {"count i8 dw 3x3", 8U, 8U, 16U, 16U, 3U, 1U, 0U, 16U, true, 0},
      {"count i8 dense 5x5 s2", 9U, 9U, 4U, 4U, 5U, 2U, 0U, 1U, true, 0},
      {"count i8 dense 3x3 one col", 6U, 3U, 8U, 8U, 3U, 1U, 0U, 1U, true, 0},
  };

  for (const I8ShapeCount &shape : shapes_i8) {
    SCOPED_TRACE(shape.g.name);
    I8Case c{};
    c.g = shape.g;
    c.per_channel = false;
    c.zero_point = shape.zero_point;
    build_shapes(&c);
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
    build_reference(&c, run_i8, &c.want);
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_AUTOVEC));

    reset_counts();
    std::vector<std::int8_t> got;
    const RunResult ran = run_i8(c, std::size_t{1} * 1024U * 1024U, &got);
    ASSERT_EQ(INFR_OK, ran.status);
    ASSERT_EQ(c.want.size(), got.size());
    EXPECT_TRUE(std::memcmp(c.want.data(), got.data(), got.size()) == 0)
        << "the counted run must not change numbers";

    const std::uint32_t windows = c.out_h * c.out_w;
    if (infr_backend_conv2d_i8_scratch_bytes(shape.g.in_h, shape.g.in_w, shape.g.in_c,
                                            shape.g.out_c, shape.g.kernel, shape.g.kernel,
                                            shape.g.groups) != 0U) {
      /* A vendor int8 convolution takes the whole call before the fallback
       * composition is reached; the scalar kernel shims must therefore be
       * silent, not counted as if no backend existed.
       *
       * 厂商 int8 卷积在回落组合之前接管整个调用；标量内核 shim 必须沉默，而不是按没有
       * 后端时的路径计数。 */
      EXPECT_EQ(0U, g_dot_calls + g_requant_calls + g_fc_calls + g_add_calls + g_dwconv_calls)
          << "a vendor i8 convolution runs through the backend, not the scalar shims";
      continue;
    }
    const bool can_pair = (shape.g.groups == 1U) &&
                          ((shape.g.out_c / shape.g.groups) == shape.g.out_c) &&
                          (c.out_w >= 2U) && (infr_kernel_pairs_windows() != 0);
    std::uint32_t expected_dot =
        can_pair ? ((c.out_w + 1U) / 2U) * c.out_h : shape.g.groups * windows;
    if (shape.zero_point != 0) {
      /* The correction sums the weights through `dot` against a ones vector,
       * once per call. 校正用 `dot` 对全 1 向量求权重和，每次调用一次。 */
      expected_dot += 1U;
    }
    EXPECT_EQ(expected_dot, g_dot_calls);
    EXPECT_EQ(windows, g_requant_calls)
        << "the requantiser runs once per window";
    EXPECT_EQ(0U, g_fc_calls + g_add_calls + g_dwconv_calls)
        << "the int8 path must not borrow the fp32 cells";
  }

  EXPECT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
}
