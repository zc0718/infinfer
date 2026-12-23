// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
#include <infinfer/runtime/backend.h>

#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_kernel
 * @file
 * @brief [en] The backend capability API: it answers honestly in both configurations.
 * @brief [zh] 后端能力接口：两种配置下都给出诚实答案。
 * @note [en] Two facts are worth pinning. First, the capability functions exist whether or not a
 *            vendor library was compiled in -- a caller must not need an `#ifdef` to ask. Second,
 *            when one is present, its numbers have to agree with the scalar reference: a vendor
 *            body that links but computes something else is worse than no vendor body, and this is
 *            the only check that can tell the difference.
 * @note [zh] 两件事值得钉住。第一，能力函数在有没有厂商库时都存在——调用方不该为了问一句而写
 *            `#ifdef`。第二，有后端时它的数值必须与标量参考一致：一个能链接却算错的厂商体比
 *            没有更糟，而这是唯一能分辨两者的检查。
 * @since 0.1.0
 */

namespace {

/* Deterministic, spread out and not symmetric: a vendor call that swapped the operands or stopped
 * halfway would still miss this fixture.
 *
 * 确定、分散、且不对称：调换两个操作数或中途停下的厂商调用都会在这个夹具上露出来。 */
std::vector<float> make_row(std::size_t count, float offset) {
    std::vector<float> row(count);
    for (std::size_t i = 0U; i < count; ++i) {
        row[i] = offset + 0.5F * static_cast<float>(i % 7U) - 1.25F * static_cast<float>(i % 3U);
    }
    return row;
}

} // namespace

TEST(BackendFcDot, AnswersInBothConfigurations) {
    const int present = infr_backend_present();
    EXPECT_TRUE(present == 0 || present == 1) << "present must answer 0 or 1, got " << present;

    if (present == 0) {
        std::vector<float> x = make_row(4U, 1.0F);
        std::vector<float> w = make_row(4U, -2.0F);
        float out = -1.0F;
        EXPECT_EQ(INFR_ERR_NOT_IMPLEMENTED, infr_backend_fc_dot_f32(x.data(), w.data(), 4U, &out))
            << "an absent backend must say so rather than compute";
    }
}

TEST(BackendFcDot, TheInt8CapabilitiesAlsoAnswerInBothConfigurations) {
  const int no_vendor = infr_backend_present() == 0 && infr_backend_conv2d_f32_present() == 0;
  /* The int8 capabilities are asked the same question the float one is, and the answer has to be
   * usable without an `#ifdef`: a caller decides whether to build the arguments from the size the
   * query returns, and a configuration that has no backend must say "zero bytes" rather than
   * handing back a number the caller would then allocate against.
   *
   * The refusal statuses are pinned too. `INFR_ERR_NOT_IMPLEMENTED` for the calls and `0` for the
   * queries is what makes the runtime's fall-through reachable -- the convolution and the graph's
   * fully-connected both read that answer and drop to the scalar composition, which is the only
   * reason a build without a vendor still computes correct numbers.
   *
   * int8 能力被问的是同一个问题，而且答案必须能不问 `#ifdef` 就用：调用方靠查询返回的字节数决定
   * 是否构造实参，而没有后端的配置必须说"零字节"，而不是抛回一个调用方会拿去分配的数。
   *
   * 拒绝状态也钉住：调用返回 `INFR_ERR_NOT_IMPLEMENTED`、查询返回 `0`，正是运行时回落路径可达的
   * 原因——卷积与图的全连接都读这个答案再落到标量组合，这也是没有厂商库的构建仍算对数字的唯一
   * 理由。 */
  const uint32_t conv_scratch = infr_backend_conv2d_i8_scratch_bytes(8U, 8U, 4U, 4U, 3U, 3U, 1U);
  const uint32_t dw_scratch = infr_backend_conv2d_i8_scratch_bytes(8U, 8U, 4U, 4U, 3U, 3U, 4U);
  const uint32_t fc_scratch = infr_backend_fc_i8_scratch_bytes(64U, 8U);
  if (no_vendor) {
    EXPECT_EQ(0U, conv_scratch) << "no backend must ask for no scratch";
    EXPECT_EQ(0U, dw_scratch) << "the depthwise form answers the same way";
    EXPECT_EQ(0U, fc_scratch) << "and so does the fully-connected query";
  }

  /* A zero group count is neither dense nor depthwise, and a zero length is not a layer. Both are
   * refused by returning zero, which is the signal the callers already handle. */
  EXPECT_EQ(0U, infr_backend_conv2d_i8_scratch_bytes(8U, 8U, 4U, 4U, 3U, 3U, 0U));
  EXPECT_EQ(0U, infr_backend_fc_i8_scratch_bytes(0U, 8U));

  /* The calls themselves. Without a backend they answer `NOT_IMPLEMENTED` for **every** argument,
   * including a null one -- that is the shipped behaviour of the stub branch and it matches the
   * float sibling above, so it is asserted rather than "fixed": a stub that validated its arguments
   * would be claiming to know what a valid call looks like in a configuration where it has nothing
   * to call. The null-argument check exists on the other side of the `#if`, where it belongs.
   *
   * 调用本身。没有后端时它对**任何**实参都回 `NOT_IMPLEMENTED`、包括空指针——那是桩分支已出货的
   * 行为，且与上面的浮点兄弟一致，所以这里是断言而不是"修掉"：一个会校验实参的桩，等于在一个它
   * 无物可调的配置里声称自己知道什么样的调用是合法的。空指针检查在 `#if` 的另一侧，那才是它该在
   * 的地方。 */
  if (no_vendor) {
    EXPECT_EQ(INFR_ERR_NOT_IMPLEMENTED, infr_backend_conv2d_i8(nullptr));
    EXPECT_EQ(INFR_ERR_NOT_IMPLEMENTED, infr_backend_fc_i8(nullptr));
  }

  if (no_vendor) {
    std::vector<std::int8_t> in(64U, 1);
    std::vector<std::int8_t> filter(8U * 64U, 1);
    std::vector<std::int8_t> out(8U, 0);
    infr_backend_fc_i8_args args{};
    args.input = in.data();
    args.filter = filter.data();
    args.output = out.data();
    args.terms = 64U;
    args.out_c = 8U;
    args.multiplier_q31 = 1;
    args.shift = -1;
    EXPECT_EQ(INFR_ERR_NOT_IMPLEMENTED, infr_backend_fc_i8(&args))
        << "an absent backend must say so rather than compute";
  }
}

TEST(BackendFcDot, Int8MatchesTheScalarReferenceWhenPresent) {
    const uint32_t need = infr_backend_fc_i8_scratch_bytes(4U, 2U);
    if (infr_backend_present() == 0 && infr_backend_conv2d_f32_present() == 0) {
        GTEST_SKIP() << "no vendor int8 fully-connected backend compiled in";
    }
    /* The graph layer folds a non-zero input zero point into the per-output
     * bias before calling this seam: with input zero point 2, filter row sums
     * 2 and 3, and zero caller bias, the corrected bias is {-4, -6}. The raw
     * dots of {3, -1, 0, 0} are {2, -2}; after correction {-2, -8}; ratio 0.5
     * plus output zero point 1 gives {0, -3}. */
    const std::int8_t input[4] = {3, -1, 0, 0};
    const std::int8_t filter[8] = {1, 1, 0, 0, 0, 2, 1, 0};
    const std::int32_t bias[2] = {-4, -6};
    std::int8_t out[2] = {0, 0};
    std::vector<std::uint8_t> scratch(need, 0U);
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    infr_quant_set_requant(&quant, 0.5);
    infr_backend_fc_i8_args args{};
    args.input = input;
    args.filter = filter;
    args.bias = bias;
    args.output = out;
    args.terms = 4U;
    args.out_c = 2U;
    args.multiplier_q31 = quant.requant_multiplier_q31;
    args.shift = quant.requant_shift;
    args.output_zero_point = 1;
    args.scratch = need != 0U ? scratch.data() : nullptr;
    args.scratch_bytes = need;
    ASSERT_EQ(INFR_OK, infr_backend_fc_i8(&args));
    const std::int8_t expected[2] = {0, -3};
    infr_test::expect_i8_buffers_parity(expected, out, 2U, "vendor fc_i8 zero-point-corrected bias");
}

TEST(BackendFcDot, MatchesTheScalarReferenceWhenPresent) {
    if (infr_backend_present() == 0) {
        GTEST_SKIP() << "no vendor backend compiled in";
    }
    ASSERT_EQ(INFR_OK, infr_kernel_init());

    const std::size_t count = 257U; /* deliberately not a multiple of any vector width */
    std::vector<float> x = make_row(count, 0.75F);
    std::vector<float> w = make_row(count, -0.25F);

    float vendor = 0.0F;
    const infr_status vendor_status =
        infr_backend_fc_dot_f32(x.data(), w.data(), static_cast<uint32_t>(count), &vendor);
    if (vendor_status == INFR_ERR_NOT_IMPLEMENTED) {
        /* A backend can be linked in while its float path was not compiled (the vendor package
         * gates it behind its own switch). Skipping with that reason is the honest answer.
         *
         * 后端可以在场、而它的 float 路径没被编出来（厂商包有自己的开关）。带着这个理由跳过
         * 才是诚实的答案。 */
        GTEST_SKIP() << "the vendor package was built without its float path";
    }
    ASSERT_EQ(INFR_OK, vendor_status);

    const infr_kernel_desc* row = infr_kernel_find("fc", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row);
    float reference = 0.0F;
    const void* inputs[2] = {x.data(), w.data()};
    void* outputs[1] = {&reference};
    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, static_cast<uint32_t>(count), nullptr));

    const double tolerance = 1e-5 * std::fabs(static_cast<double>(reference)) + 1e-6;
    EXPECT_NEAR(static_cast<double>(reference), static_cast<double>(vendor), tolerance)
        << "the vendor body must agree with the scalar reference";
}
