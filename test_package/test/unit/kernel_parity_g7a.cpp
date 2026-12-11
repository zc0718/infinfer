// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_arm_neon
 * @file
 * @brief [en] The G7a batch of vector rows against the scalar row and against a `double` reference.
 * @brief [zh] G7a 这一批向量行对着 scalar 行与 `double` 参考比较。
 * @note [en] Two kinds of row, two kinds of verdict, and the split is the point:
 *            `sub`, `maximum`, `minimum`, `div`, `leaky_relu` and `shift` do exactly one IEEE
 *            operation per element, so they must be **bit equal** to the scalar row -- a window
 *            there would hide a body that reorders or rounds differently.
 * @note [zh] 两类行、两种判据，而分界正是重点：`sub`、`maximum`、`minimum`、`div`、`leaky_relu`
 *            与 `shift` 每元素恰好一次 IEEE 运算，因此必须与 scalar 行**逐位相等**——在那里留
 *            窗口会盖住一个换了顺序或换了舍入的体。
 * @note [en] `exp`, `tanh` and `rsqrt` are approximations -- no NEON instruction computes a
 *            transcendental -- so they are judged against the `double` reference at the error the
 *            bodies actually measured (2026-12-11, a55): `exp` 1.07e-7 **relative**, `rsqrt` 1.46e-7
 *            relative, `tanh` 1.19e-7 **absolute** (one ulp of 1.0, where the row saturates).
 *            Each gate is that number rounded up, not a wish.
 * @note [zh] `exp`、`tanh`、`rsqrt` 是近似——没有哪条 NEON 指令算超越函数——所以它们对着
 *            `double` 参考、按体实测到的误差判（2026-12-11，a55）：`exp` **相对** 1.07e-7、
 *            `rsqrt` 相对 1.46e-7、`tanh` **绝对** 1.19e-7（1.0 的一个 ulp，本行在那里饱和）。
 *            每个门限都是那个数向上取整，不是愿望。
 * @since 0.1.0
 */

namespace {

/* One length that exercises the vector body, the tail, and the vector body again after a tail. */
constexpr uint32_t kCount = 37U;

std::vector<float> sweep(uint32_t n) {
    std::vector<float> v(n, 0.0F);
    for (uint32_t i = 0U; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<int>(i % 29U) - 14) * 0.375F;
    }
    return v;
}

void expect_bitwise(const char* name, const std::vector<float>& a, const std::vector<float>& b) {
    for (size_t i = 0U; i < a.size(); ++i) {
        uint32_t xb = 0U;
        uint32_t yb = 0U;
        std::memcpy(&xb, &a[i], sizeof xb);
        std::memcpy(&yb, &b[i], sizeof yb);
        ASSERT_EQ(xb, yb) << name << " at " << i << ": " << a[i] << " vs " << b[i];
    }
}

/* No assertion here on purpose: a missing cell is how this test discovers that the host has no
 * NEON, and an `EXPECT_NE` inside the helper would record a failure before the caller can skip.
 * 这里刻意不断言：缺这一格正是本测试判定"宿主没有 NEON"的方式，而在辅助函数里 `EXPECT_NE`
 * 会在调用者 skip 之前先记一次失败。 */
const infr_kernel_fn find(const char* name, infr_tier tier) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    const infr_kernel_desc* cell = infr_kernel_find(name, INFR_DTYPE_F32, INFR_QUANT_NONE, tier);
    return cell == nullptr ? nullptr : cell->fn;
}

/* Binary rows: `in0 op in1`, compared bit for bit against the scalar row. */
void binary_bitwise(const char* name) {
    const infr_kernel_fn fast = find(name, INFR_TIER_ARM_NEON);
    const infr_kernel_fn ref = find(name, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, ref);
    if (fast == nullptr) {
        GTEST_SKIP() << "no NEON in this build: the arm_neon row is absent by design";
    }

    std::vector<float> a = sweep(kCount);
    /* A divisor that is never zero: `x/0` is `inf` in both bodies and compares equal, but `0/0`
     * is a NaN whose payload the two bodies need not spell the same way, and that is not what
     * this cell is about.
     * 除数永不取零：`x/0` 在两个体里都是 `inf` 且相等，但 `0/0` 的 NaN 载荷两边不必写成一样，
     * 而那并不是这一格要检查的东西。 */
    std::vector<float> b(kCount, 0.0F);
    for (uint32_t i = 0U; i < kCount; ++i) {
        b[i] = static_cast<float>(static_cast<int>(i % 7U) + 1) * 0.5F;
    }
    std::vector<float> got(kCount, 0.0F);
    std::vector<float> want(kCount, 0.0F);
    const void* in[2] = {a.data(), b.data()};
    void* out[1] = {got.data()};
    void* rout[1] = {want.data()};
    ASSERT_EQ(INFR_OK, fast(in, out, kCount, nullptr));
    ASSERT_EQ(INFR_OK, ref(in, rout, kCount, nullptr));
    expect_bitwise(name, got, want);
}

/* Rows whose second input is one broadcast scalar: `scale`'s shape. */
void scalar_bitwise(const char* name, float alpha) {
    const infr_kernel_fn fast = find(name, INFR_TIER_ARM_NEON);
    const infr_kernel_fn ref = find(name, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, ref);
    if (fast == nullptr) {
        GTEST_SKIP() << "no NEON in this build: the arm_neon row is absent by design";
    }

    std::vector<float> a = sweep(kCount);
    std::vector<float> factor = {alpha};
    std::vector<float> got(kCount, 0.0F);
    std::vector<float> want(kCount, 0.0F);
    const void* in[2] = {a.data(), factor.data()};
    void* out[1] = {got.data()};
    void* rout[1] = {want.data()};
    ASSERT_EQ(INFR_OK, fast(in, out, kCount, nullptr));
    ASSERT_EQ(INFR_OK, ref(in, rout, kCount, nullptr));
    expect_bitwise(name, got, want);
}

/* Unary approximate rows: `(double)` reference, a gate taken from the measured error. */
void unary_against_double(const char* name, bool absolute, bool positive_only, double gate,
                          double (*reference)(double)) {
    const infr_kernel_fn fast = find(name, INFR_TIER_ARM_NEON);
    if (fast == nullptr) {
        GTEST_SKIP() << "no NEON in this build: the arm_neon row is absent by design";
    }

    std::vector<float> a = sweep(kCount);
    if (positive_only) {
        for (uint32_t i = 0U; i < kCount; ++i) {
            a[i] = std::fabs(a[i]) + 0.125F;
        }
    }
    /* Two tails that only the approximation can get wrong. */
    a[0] = positive_only ? 1.0e-6F : -9.5F;
    a[1] = 9.5F;
    std::vector<float> got(kCount, 0.0F);
    const void* in[1] = {a.data()};
    void* out[1] = {got.data()};
    ASSERT_EQ(INFR_OK, fast(in, out, kCount, nullptr));

    for (uint32_t i = 0U; i < kCount; ++i) {
        const double x = static_cast<double>(a[i]);
        const double want = reference(x);
        const double have = static_cast<double>(got[i]);
        const double scale = absolute || want == 0.0 ? 1.0 : std::fabs(want);
        EXPECT_LE(std::fabs(have - want), gate * scale) << name << " at " << x << ": " << have << " vs " << want;
    }
}

double ref_exp(double x) { return std::exp(x); }
double ref_tanh(double x) { return std::tanh(x); }
double ref_rsqrt(double x) { return 1.0 / std::sqrt(x); }

} // namespace

TEST(KernelParityG7a, SubFp32MatchesScalarBitwise) { binary_bitwise("sub"); }

TEST(KernelParityG7a, MaximumFp32MatchesScalarBitwise) { binary_bitwise("maximum"); }

TEST(KernelParityG7a, MinimumFp32MatchesScalarBitwise) { binary_bitwise("minimum"); }

TEST(KernelParityG7a, DivFp32MatchesScalarBitwise) { binary_bitwise("div"); }

TEST(KernelParityG7a, LeakyReluFp32MatchesScalarBitwise) { scalar_bitwise("leaky_relu", 0.125F); }

TEST(KernelParityG7a, ShiftFp32MatchesScalarBitwise) { scalar_bitwise("shift", -1.75F); }

/*!
 * @ingroup group_arm_neon
 * @brief [en] NaN propagation is a separate test because `vmaxq_f32`/`vminq_f32` answer the
 *        non-NaN operand by design: a body that forgot the selects would pass every finite case.
 * @brief [zh] NaN 传播单独一条，因为 `vmaxq_f32`/`vminq_f32` 按定义返回非 NaN 的操作数：
 *        忘了那两次 select 的体会通过所有有限值的用例。
 */
TEST(KernelParityG7a, MaximumAndMinimumPropagateNaN) {
    const infr_kernel_fn max_fn = find("maximum", INFR_TIER_ARM_NEON);
    const infr_kernel_fn min_fn = find("minimum", INFR_TIER_ARM_NEON);
    if (max_fn == nullptr || min_fn == nullptr) {
        GTEST_SKIP() << "no NEON in this build: the arm_neon row is absent by design";
    }

    const float nan = std::nanf("");
    const float a[5] = {nan, 1.0F, 2.0F, nan, -3.0F};
    const float b[5] = {1.0F, nan, 2.0F, nan, -4.0F};
    float got_max[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    float got_min[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    const void* in[2] = {a, b};
    void* out_max[1] = {got_max};
    void* out_min[1] = {got_min};
    ASSERT_EQ(INFR_OK, max_fn(in, out_max, 5U, nullptr));
    ASSERT_EQ(INFR_OK, min_fn(in, out_min, 5U, nullptr));

    EXPECT_TRUE(std::isnan(got_max[0]));
    EXPECT_TRUE(std::isnan(got_max[1]));
    EXPECT_EQ(2.0F, got_max[2]);
    EXPECT_TRUE(std::isnan(got_max[3]));
    EXPECT_EQ(-3.0F, got_max[4]);
    EXPECT_TRUE(std::isnan(got_min[0]));
    EXPECT_TRUE(std::isnan(got_min[1]));
    EXPECT_EQ(2.0F, got_min[2]);
    EXPECT_TRUE(std::isnan(got_min[3]));
    EXPECT_EQ(-4.0F, got_min[4]);
}

/*!
 * @ingroup group_arm_neon
 * @brief [en] int8 maximum: signed compare, `INT8_MIN` included so an unsigned-spelled body fails.
 * @brief [zh] int8 最大值：有符号比较，语料带 `INT8_MIN`，写成无符号的体会当场失败。
 */
TEST(KernelParityG7a, MaxInt8MatchesScalarBitwise) {
    const infr_kernel_desc* fast_cell = nullptr;
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    fast_cell = infr_kernel_find("max", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_ARM_NEON);
    if (fast_cell == nullptr) {
        GTEST_SKIP() << "no NEON in this build: the arm_neon row is absent by design";
    }
    const infr_kernel_desc* ref_cell = infr_kernel_find("max", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, ref_cell);

    /* Every remainder the sixteen-wide loop can see, plus both ends of the type. */
    const std::uint32_t lengths[] = {1U, 2U, 15U, 16U, 17U, 31U, 33U, 4096U};
    std::vector<std::int8_t> in(4096);
    for (std::size_t i = 0; i < in.size(); ++i) {
        in[i] = static_cast<std::int8_t>(static_cast<int>((i * 37U) % 251U) - 125);
    }
    in[3] = INT8_MIN;
    in[17] = INT8_MAX;
    in[100] = INT8_MIN;

    for (const std::uint32_t n : lengths) {
        std::int8_t got = 0;
        std::int8_t want = 0;
        const void* inputs[1] = {in.data()};
        void* outputs[1] = {&got};
        void* rout[1] = {&want};
        ASSERT_EQ(INFR_OK, fast_cell->fn(inputs, outputs, n, nullptr));
        ASSERT_EQ(INFR_OK, ref_cell->fn(inputs, rout, n, nullptr));
        ASSERT_EQ(want, got) << "length " << n;
    }
}

TEST(KernelParityG7a, ExpFp32MatchesDoubleReference) { unary_against_double("exp", false, false, 2e-7, ref_exp); }

TEST(KernelParityG7a, TanhFp32MatchesDoubleReference) { unary_against_double("tanh", true, false, 2e-7, ref_tanh); }

TEST(KernelParityG7a, RsqrtFp32MatchesDoubleReference) { unary_against_double("rsqrt", false, true, 3e-7, ref_rsqrt); }
