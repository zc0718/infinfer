// The finite-difference harness every gradient test shares (PLAN P6.1, INV-9).
//
// 每个梯度测试共用的有限差分骨架（PLAN P6.1、INV-9）。
//
// Why a shared helper instead of each test rolling its own difference: the
// tolerance is the content of INV-9 ("相对误差 ≤ 1e-4"), and a hand-rolled copy
// is how a test quietly starts comparing against something looser. It also
// makes the convention explicit in one place: the reference is always computed
// by calling **the forward body through the registry**, never by re-deriving
// the function in the test. A test that re-derives the function compares an
// implementation with the mathematician's intent, not with the code the library
// ships.
//
// 为什么共用一个骨架、而不是每个测试自己写差分：容差就是 INV-9
// 的内容（"相对误差 ≤ 1e-4"），
// 手抄一份正是"测试悄悄放宽了标准"的来路。它同时把约定集中到一处：参考值一律用**注册表里
// 的前向体**算出来，而不是在测试里重新推导函数。重新推导的测试比的是"实现 vs
// 数学家的意图"， 不是"实现 vs 库真正发出去的那份代码"。
#pragma once

#include <cmath>
#include <cstdint>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

namespace grad_fd {

// INV-9's number, stated once. Changing it here changes every gradient test at
// once, which is the point: a per-test tolerance would let one test drift while
// the invariant still "holds".
//
// INV-9
// 的那个数，只写一次。改这里就是同时改所有梯度测试的判据，这正是目的：每个测试各写一个
// 容差，会让某一个悄悄漂移而"不变量仍然成立"。
constexpr float kTolerance = 1e-4F;

/**
 * Relative error with a denominator that cannot divide by zero.
 *
 * 分母不会除零的相对误差。
 *
 * The denominator is `max(1, |analytic|, |reference|)` rather than
 * `|reference|`: a derivative that is legitimately zero (relu on its negative
 * half) would otherwise divide by zero and be reported as an infinite error, or
 * -- worse -- a body that always returns 0 would look perfect wherever the
 * reference is also tiny. Scaling by 1 makes "both are zero" exactly zero error
 * and makes the tolerance mean 1e-4 in absolute terms for small values.
 *
 * 分母取 `max(1, |analytic|, |reference|)` 而不是
 * `|reference|`：一个合法为零的导数（relu 的负半轴）
 * 否则会除零、被报成无穷误差；更糟的是，一个"永远返回
 * 0"的体在所有参考值也很小的地方会看起来完美。 用 1 兜底，使"两者都是
 * 0"的误差恰好是 0，也使得在小数值上 1e-4 就是绝对容差。
 */
inline float relative_error(float analytic, float reference) {
  const float denominator =
      std::fmax(1.0F, std::fmax(std::fabs(analytic), std::fabs(reference)));
  return std::fabs(analytic - reference) / denominator;
}

/**
 * The step to use at `x`: `1e-3` scaled by `|x|`, with a floor of `1`.
 *
 * `|x|` 处要用的步长：`1e-3` 乘以 `|x|`，下限为 `1`。
 *
 * Why not a fixed `1e-3`: a central difference of an exactly linear function is
 * still corrupted by float cancellation, and **how much** depends on the size
 * of the value rather than on the reverse body. Measured: `scale` at `x = 3`,
 * factor `2.5` gives `f = 7.5`; with `h = 1e-3` the two samples differ by
 * `0.005` while each carries an ulp of `4.8e-7`, so the measured derivative
 * came back as `7.4987` -- a relative error of `1.7e-4`, over the tolerance,
 * from a body that is exactly right. Scaling the step with `|x|` keeps the
 * difference well above the rounding floor. The alternative (raising the
 * tolerance) would have hidden a real error the same way.
 *
 * 为什么不用固定的
 * `1e-3`：**精确线性**函数的中心差分照样会被浮点相消污染，而污染多大取决于数值
 * 的大小、不取决于反向体。实测：`scale` 在 `x = 3`、因子 `2.5` 时 `f = 7.5`；`h
 * = 1e-3` 下两个 采样只差 `0.005`，而每个采样自身的 ulp 是
 * `4.8e-7`，于是量到的导数是 `7.4987`——相对误差
 * `1.7e-4`，超过容差，而那个反向体完全正确。让步长随 `|x|`
 * 走，差值就远高于舍入底噪。另一条路 （放宽容差）会以同样的方式掩盖真正的错误。
 */
inline float step_for(float x) {
  const float magnitude = std::fabs(x) > 1.0F ? std::fabs(x) : 1.0F;
  return 1e-3F * magnitude;
}

/**
 * `f(x + h) - f(x - h)` over `2h`, with `f` run through the registry by name.
 *
 * `f(x + h) - f(x - h)` 除以 `2h`；`f` 按名字从注册表取出并运行。
 *
 * `body` is the *forward* kernel's function pointer. It is passed in rather
 * than looked up here so that a test can pin a specific tier's forward against
 * that tier's reverse body.
 *
 * `body`
 * 是**前向**内核的函数指针。由调用方传入而不是在这里查表，是为了让测试能把某一档的前向与
 * 同一档的反向体钉在一起。
 */
inline float central_difference(infr_kernel_fn body, float x, float h) {
  const float plus = x + h;
  const float minus = x - h;
  float out_plus = 0.0F;
  float out_minus = 0.0F;
  const void *in_plus[1] = {&plus};
  const void *in_minus[1] = {&minus};
  void *out_plus_ptr[1] = {&out_plus};
  void *out_minus_ptr[1] = {&out_minus};
  const infr_status a = body(in_plus, out_plus_ptr, 1, nullptr);
  const infr_status b = body(in_minus, out_minus_ptr, 1, nullptr);
  if (a != INFR_OK || b != INFR_OK) {
    return std::nanf("");
  }
  return (out_plus - out_minus) / (2.0F * h);
}

/**
 * The forward body registered under `name` for unquantised fp32, or nullptr.
 *
 * 取 `name` 在"非量化 fp32"下的前向体；没有则返回 nullptr。
 */
inline infr_kernel_fn forward_body(const char *name) {
  const infr_kernel_desc *desc =
      infr_kernel_find_best(name, INFR_DTYPE_F32, INFR_QUANT_NONE);
  return desc == nullptr ? nullptr : desc->fn;
}

/**
 * The setup every gradient test needs, in one place.
 *
 * 每个梯度测试都需要的那点前置，只写一处。
 *
 * The registry is process-wide and empty until `infr_kernel_init`, and the pair
 * under test is always the **scalar** forward with the **scalar** reverse body:
 * INV-9 says the derivative is derived from the scalar row, so comparing
 * against whatever tier `find_best` prefers would quietly turn this into a
 * tier-parity claim -- which the parity chains already own, on the target.
 *
 * 注册表是进程级的，且 `infr_kernel_init`
 * 之前是空的；被测的一对永远是**标量**前向与**标量**反向体： INV-9
 * 说的是导数由标量行推导，拿 `find_best`
 * 偏好的档去比会把它悄悄变成"档位等价"的声称—— 那是 parity 链在目标端负责的事。
 */
class Fixture : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    /* The reverse rows are registered by their own entry point rather than by
     * `init`, so that an inference-only binary never links them; a test that
     * asks for a reverse body by name has to ask for the rows first, exactly as
     * `infr_graph_backward` does.
     *
     * 反向行由它们自己的入口登记，而不是由 `init`
     * 登记，这样纯推理的二进制根本不会链进它们；
     * 按名字要反向体的测试必须先要这些行，与 `infr_graph_backward` 的做法一致。
     */
    ASSERT_EQ(INFR_OK, infr_kernel_register_grad());
    saved_ = infr_kernel_tier();
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
  }
  void TearDown() override { EXPECT_EQ(INFR_OK, infr_kernel_set_tier(saved_)); }

  /**
   * The body registered under `name`, or nullptr -- callers use ASSERT_NE so a
   * missing name reads as "this claim has no code behind it", not as a crash.
   */
  static const infr_kernel_desc *lookup(const char *name) {
    return infr_kernel_find_best(name, INFR_DTYPE_F32, INFR_QUANT_NONE);
  }

  infr_tier saved_ = INFR_TIER_SCALAR;
};

} // namespace grad_fd
