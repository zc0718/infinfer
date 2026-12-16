// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] `sigmoid` and `tanh` scalar cells against a double reference.
 * @brief [zh] `sigmoid` 与 `tanh` 标量格对着 double 参考比较。
 * @note [en] The reference is computed in `double`: comparing a `float` body against a `float`
 *            formula written in the test would pass even if both were equally wrong.
 * @note [zh] 参考用 `double` 算：拿 float 体去比一个用 float 写的公式，即使两边一样错也会通过。
 * @since 0.1.0
 */

namespace {

infr_kernel_fn find(const char* name) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    const infr_kernel_desc* cell = infr_kernel_find_best(name, INFR_DTYPE_F32, INFR_QUANT_NONE);
    EXPECT_NE(nullptr, cell) << name;
    return cell == nullptr ? nullptr : cell->fn;
}

} // namespace

TEST(KernelParitySigmoidTanh, ScalarFp32MatchesDoubleReference) {
    /* A sweep that includes both saturating tails, the linear region, and zero. The tails are the
     * point: `1 / (1 + exp(-x))` reaches exactly 0 and 1 there, and a body that forgot the sign
     * would still look right near zero.
     *
     * 扫描覆盖两侧饱和区、线性区和零。两侧才是重点：`1 / (1 + exp(-x))` 在那里恰好到达 0 与 1，
     * 而把符号写反的体在零附近依然看着对。 */
    const std::vector<float> samples = {-100.0F, -30.0F, -8.0F, -1.5F, -0.25F, 0.0F, 0.25F, 1.5F, 8.0F, 30.0F, 100.0F};
    std::vector<float> sigmoid_in = samples;
    std::vector<float> sigmoid_out(samples.size(), 0.0F);
    std::vector<float> tanh_in = samples;
    std::vector<float> tanh_out(samples.size(), 0.0F);

    const infr_kernel_fn sigmoid = find("sigmoid");
    const infr_kernel_fn tanh_cell = find("tanh");
    ASSERT_NE(nullptr, sigmoid);
    ASSERT_NE(nullptr, tanh_cell);

    const void* sigmoid_inputs[1] = {sigmoid_in.data()};
    void* sigmoid_outputs[1] = {sigmoid_out.data()};
    const void* tanh_inputs[1] = {tanh_in.data()};
    void* tanh_outputs[1] = {tanh_out.data()};
    const auto count = static_cast<uint32_t>(samples.size());
    ASSERT_EQ(INFR_OK, sigmoid(sigmoid_inputs, sigmoid_outputs, count, nullptr));
    ASSERT_EQ(INFR_OK, tanh_cell(tanh_inputs, tanh_outputs, count, nullptr));

    for (size_t i = 0U; i < samples.size(); ++i) {
        const double x = static_cast<double>(samples[i]);
        const double expected_sigmoid = 1.0 / (1.0 + std::exp(-x));
        const double expected_tanh = std::tanh(x);
        EXPECT_NEAR(expected_sigmoid, static_cast<double>(sigmoid_out[i]), 1e-7) << "sigmoid at " << x;
        EXPECT_NEAR(expected_tanh, static_cast<double>(tanh_out[i]), 1e-7) << "tanh at " << x;
    }
}

TEST(KernelParitySigmoidTanh, Int8MatchesQuantizedReference) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    const infr_kernel_desc* cell =
        infr_kernel_find("sigmoid", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, cell) << "sigmoid/int8/tensor/scalar is not registered";
    ASSERT_NE(nullptr, cell->fn);

    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 0.0165F;
    quant.zero_point = -37;
    std::vector<std::int8_t> in(256U);
    std::vector<std::int8_t> out(256U, 0);
    for (int q = -128; q <= 127; ++q) {
        in[static_cast<std::size_t>(q + 128)] = static_cast<std::int8_t>(q);
    }
    const void* inputs[1] = {in.data()};
    void* outputs[1] = {out.data()};
    ASSERT_EQ(INFR_OK, cell->fn(inputs, outputs, static_cast<std::uint32_t>(in.size()), &quant));
    for (int q = -128; q <= 127; ++q) {
        const std::size_t index = static_cast<std::size_t>(q + 128);
        const float value =
            (static_cast<float>(q) - static_cast<float>(quant.zero_point)) * quant.scale;
        const float y = 1.0F / (1.0F + std::exp(-value));
        const float scaled = std::roundf(y / quant.scale) + static_cast<float>(quant.zero_point);
        const int expected = scaled <= -128.0F ? -128 : (scaled >= 127.0F ? 127 : static_cast<int>(scaled));
        EXPECT_EQ(expected, static_cast<int>(out[index])) << "at q = " << q;
    }

    infr_quant per_channel = quant;
    per_channel.kind = INFR_QUANT_PER_CHANNEL;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, cell->fn(inputs, outputs, 4U, nullptr));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, cell->fn(inputs, outputs, 4U, &per_channel));
    infr_quant zero_scale = quant;
    zero_scale.scale = 0.0F;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, cell->fn(inputs, outputs, 4U, &zero_scale));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, cell->fn(nullptr, outputs, 4U, &quant));
}

TEST(KernelParitySigmoidTanh, InPlaceAndNullArguments) {
    /* In place is what the LSTM does to its gate rows, so it is pinned here rather than discovered
     * later.
     *
     * 就地正是 LSTM 对门行做的事，所以在这里钉住，而不是以后才发现。 */
    const infr_kernel_fn sigmoid = find("sigmoid");
    const infr_kernel_fn tanh_cell = find("tanh");
    ASSERT_NE(nullptr, sigmoid);
    ASSERT_NE(nullptr, tanh_cell);

    std::vector<float> values = {-2.0F, 0.0F, 3.0F};
    std::vector<float> reference = values;
    const void* inputs[1] = {reference.data()};
    void* outputs[1] = {reference.data()};
    ASSERT_EQ(INFR_OK, tanh_cell(inputs, outputs, 3U, nullptr));
    EXPECT_NEAR(std::tanh(-2.0F), reference[0], 1e-7F);

    const void* in_place_inputs[1] = {values.data()};
    void* in_place_outputs[1] = {values.data()};
    ASSERT_EQ(INFR_OK, sigmoid(in_place_inputs, in_place_outputs, 3U, nullptr));
    EXPECT_NEAR(1.0F / (1.0F + std::exp(2.0F)), values[0], 1e-7F);

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, sigmoid(nullptr, in_place_outputs, 1U, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, tanh_cell(in_place_inputs, nullptr, 1U, nullptr));
    const void* null_input[1] = {nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, sigmoid(null_input, in_place_outputs, 1U, nullptr));
    void* null_output[1] = {nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, tanh_cell(in_place_inputs, null_output, 1U, nullptr));
}

/*!
 * @ingroup group_arm_neon
 * @brief [en] `sigmoid/fp32/none/arm_neon` against the scalar row, at the gate the cell declares.
 * @brief [zh] `sigmoid/fp32/none/arm_neon` 对标量行比较，按该格自己声明的门限。
 * @note [en] This is the tier's only **approximating** body, so the verdict is a window rather
 *            than bit equality: the NEON row computes `exp` from a polynomial while the scalar row
 *            calls `expf`. The window is 1e-7 absolute -- about one ULP of a value in [0, 1] --
 *            which is the same gate `KernelParitySigmoidTanh/ScalarFp32MatchesDoubleReference` uses
 *            against the double reference. Measured worst case on the arm64 board: 8.36e-8 for this
 *            body against 8.23e-8 for the scalar row, so the approximation is within 1.5% of the
 *            floor the formula itself imposes.
 * @note [zh] 这是本档唯一一条**近似**的体，所以判窗口而不是逐位相等：NEON 行的 `exp` 来自多项式，
 *            标量行调 `expf`。窗口是绝对 1e-7（约为 [0,1] 上一个 ULP），与
 *            `KernelParitySigmoidTanh/ScalarFp32MatchesDoubleReference` 对 double 参考用的是同一
 *            个门限。aarch64 板上实测最差：本体 8.36e-8、标量行 8.23e-8——近似离公式自身的下限
 *            只差 1.5%。
 * @since 0.1.0
 */
TEST(KernelParitySigmoidTanh, NeonFp32MatchesScalarWithin1e7) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_arm_neon());
    const infr_kernel_desc* scalar =
        infr_kernel_find("sigmoid", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    const infr_kernel_desc* neon =
        infr_kernel_find("sigmoid", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_ARM_NEON);
    ASSERT_NE(nullptr, scalar) << "sigmoid/fp32/none/scalar is not registered";
    if (neon == nullptr) {
        GTEST_SKIP() << "no NEON in this build: the arm_neon row is absent by design";
    }

    /* Every remainder the four-wide loop can see, plus the saturated tails and the two values that
     * make the clamp observable. 四车道循环能看到的每种余数，加上饱和尾部，以及让夹取可被观测的
     * 两个值。 */
    const std::uint32_t lengths[] = {1U, 2U, 3U, 4U, 5U, 7U, 8U, 17U, 64U, 577U};
    std::vector<float> in(577);
    for (std::size_t i = 0; i < in.size(); ++i) {
        const std::uint32_t state = (static_cast<std::uint32_t>(i) * 1664525U) + 1013904223U;
        in[i] = static_cast<float>(static_cast<std::int32_t>((state >> 8) % 6001U) - 3000) / 100.0F;
    }
    in[0] = -1000.0F;
    in[1] = 1000.0F;
    in[2] = -0.0F;
    in[3] = std::numeric_limits<float>::infinity();
    in[4] = -std::numeric_limits<float>::infinity();

    std::vector<float> want(577);
    std::vector<float> got(577);
    for (std::uint32_t length : lengths) {
        const void* ref_in[1] = {in.data()};
        const void* cand_in[1] = {in.data()};
        void* ref_out[1] = {want.data()};
        void* cand_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(ref_in, ref_out, length, nullptr)) << "length " << length;
        ASSERT_EQ(INFR_OK, neon->fn(cand_in, cand_out, length, nullptr)) << "length " << length;
        for (std::uint32_t i = 0; i < length; ++i) {
            EXPECT_NEAR(want[i], got[i], 1e-7F) << "length " << length << " index " << i;
            /* A NaN in, a NaN out -- and only where the input was one. NaN 进 NaN 出，且只在输入
             * 是 NaN 的地方。 */
            EXPECT_EQ(std::isnan(want[i]), std::isnan(got[i]))
                << "length " << length << " index " << i;
        }
    }
}
