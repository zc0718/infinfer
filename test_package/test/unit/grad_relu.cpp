// INV-9, first instance: `relu`'s reverse body against a central difference of
// `relu`.
//
// INV-9 的第一例：`relu` 的反向体对着 `relu` 的中心差分。
//
// The claim under test is not "relu' is 1 on the positive half" -- that would
// be a test of the mathemetician's relu. The claim is that **the reverse body
// registered next to the forward body is the derivative of the forward body
// this library ships**, which is why every reference value below is computed by
// calling `relu`'s registered body and never by writing `x > 0` again.
//
// 这里验的不是"relu' 正半轴为 1"——那是数学家那份 relu
// 的测试。验的是**与前向体注册在一起的
// 反向体，就是本库这份前向体的导数**；所以下面每一个参考值都由 `relu`
// 的注册体算出，绝不重写 一次 `x > 0`。
//
// The test is also the matrix row's `grad_tests` entry (`relu: grad: done`), so
// it has to exist and stay green for that claim to survive; `census_gate` R9b
// checks the first half and the suite checks the second.
//
// 这个测试同时是矩阵里 `relu: grad: done` 的 `grad_tests`
// 条目：它必须存在且绿，那条声称才 还在。`census_gate` 的 R9b
// 查前半段，测试套件查后半段。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

// The registry is process-wide and starts empty until `infr_kernel_init`, and
// the pair under test is the **scalar** forward with the **scalar** reverse
// body: INV-9 says the derivative is derived from the scalar row, so comparing
// against whatever tier `find_best` prefers would quietly turn this into a
// tier-parity claim -- which the parity chains already own, on the target.
//
// 注册表是进程级的，且 `infr_kernel_init`
// 之前是空的；这里要比的是**标量**前向与**标量**反向体： INV-9
// 说的是导数由标量行推导，所以拿 `find_best`
// 偏好的那个档去比，会把它悄悄变成"档位等价" 的声称——那是 parity
// 链已经负责的事，而且在目标端做。
class GradRelu : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    saved_ = infr_kernel_tier();
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
  }
  void TearDown() override { EXPECT_EQ(INFR_OK, infr_kernel_set_tier(saved_)); }

  infr_tier saved_ = INFR_TIER_SCALAR;
};

TEST_F(GradRelu, MatchesCentralDifference) {
  // 1) Both bodies must be reachable by name -- a `grad: done` claim whose
  // reverse body nobody
  //    can ask for is a claim about code that does not exist.
  //
  //    两个体都必须能按名字取到——一个"没人能要到反向体"的 `grad:
  //    done`，是对不存在的代码的声称。
  const infr_kernel_desc *fwd =
      infr_kernel_find_best("relu", INFR_DTYPE_F32, INFR_QUANT_NONE);
  const infr_kernel_desc *rev =
      infr_kernel_find_best("relu_grad", INFR_DTYPE_F32, INFR_QUANT_NONE);
  ASSERT_NE(nullptr, fwd) << "the forward body must be registered under 'relu'";
  ASSERT_NE(nullptr, rev)
      << "grad: done requires a reverse body registered as 'relu_grad'";

  // 2) The analytic derivative, element by element, against the central
  // difference of the
  //    forward. `dy` is nonzero and distinct per element so a body that ignores
  //    its second input (returning a bare `step(z)`) cannot pass.
  //
  //    逐元素的解析导数对着前向的中心差分。`dy`
  //    每个元素非零且各不相同，这样"忽略第二个输入 （只返回
  //    step(z)）"的体通不过。
  const float z[] = {-2.5F, -1.0F, -0.25F, 0.25F, 0.8F, 3.0F};
  const float dy[] = {0.5F, -1.5F, 2.25F, -3.0F, 0.125F, 7.0F};
  constexpr uint32_t n = static_cast<uint32_t>(sizeof(z) / sizeof(z[0]));
  constexpr float h = 1e-3F;

  std::vector<float> dz(n, 0.0F);
  const void *in[2] = {z, dy};
  void *out[1] = {dz.data()};
  ASSERT_EQ(INFR_OK, rev->fn(in, out, n, nullptr));

  for (uint32_t i = 0; i < n; ++i) {
    const float reference =
        dy[i] * grad_fd::central_difference(fwd->fn, z[i], h);
    EXPECT_LT(grad_fd::relative_error(dz[i], reference), grad_fd::kTolerance)
        << "z[" << i << "] = " << z[i] << ": analytic " << dz[i]
        << " vs central difference " << reference;
  }

  // 3) The subgradient at exactly zero is this library's decision (0, matching
  // the forward's
  //    choice of 0 there), and it is not what a central difference would
  //    report. Pinning both numbers keeps the exclusion in (2) honest: the
  //    samples avoid 0 because the two conventions genuinely differ there, not
  //    because the body is wrong.
  //
  //    恰好为零处的次梯度是本库的决定（取 0，与前向在该点取 0
  //    一致），它不是中心差分给出的数。 把两个数都钉住，才能使 (2) 里"避开 0
  //    取样"这个做法站得住：取样避开 0 是因为两套约定在该点
  //    确实不同，而不是因为体算错了。
  const float zero = 0.0F;
  const float one = 1.0F;
  float dz_at_zero = 1.0F;
  const void *in_zero[2] = {&zero, &one};
  void *out_zero[1] = {&dz_at_zero};
  ASSERT_EQ(INFR_OK, rev->fn(in_zero, out_zero, 1, nullptr));
  EXPECT_FLOAT_EQ(0.0F, dz_at_zero)
      << "the subgradient at 0 is 0, matching the forward's output";
  EXPECT_FLOAT_EQ(0.5F, grad_fd::central_difference(fwd->fn, 0.0F, h))
      << "a central difference at 0 reports 0.5, which is a different "
         "convention -- if this "
         "changes, the exclusion in (2) needs re-deriving rather than deleting";
}
