// Census cell: requant/i32/tensor/scalar.
//
// This is where a quantized convolution's rounding and saturation live, so it
// is pinned against the written rule (INV-2) rather than against a second copy
// of the body: the reference below is the rule from quant.c written out
// independently, in double, with the boundaries spelled explicitly. Four things
// decide whether a quantized graph is reproducible, and each has a case that
// fails if it is violated:
//
//   1. rounding is half away from zero, not half to even    -> 3 * 0.5 and -3 *
//   0.5
//   2. the bias is added to the accumulator, before rounding -> 10 and -10 with
//   a 0.5 multiplier
//   3. saturation clamps to the int8 range, both ends        -> +1e6 and -1e6
//   4. the zero point is an output offset, added last        -> zero point 40
//   on a known result
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

const infr_kernel_desc* scalar_requant() {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    return infr_kernel_find("requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
}

// The written rule, transcribed independently: saturate in the double domain
// before converting, because an out-of-range float-to-integer conversion is
// undefined behaviour rather than a clamp.
std::int8_t reference_requant(std::int32_t acc, double multiplier, std::int32_t zero_point) {
    const double scaled = (static_cast<double>(acc) * multiplier) + static_cast<double>(zero_point);
    if (scaled <= static_cast<double>(std::numeric_limits<std::int8_t>::min())) {
        return std::numeric_limits<std::int8_t>::min();
    }
    if (scaled >= static_cast<double>(std::numeric_limits<std::int8_t>::max())) {
        return std::numeric_limits<std::int8_t>::max();
    }
    return static_cast<std::int8_t>(scaled >= 0.0 ? scaled + 0.5 : scaled - 0.5);
}

std::int8_t empty_out = 0;

void expect_requant(const std::vector<std::int32_t>& accumulators, const std::vector<std::int32_t>* bias,
                    float multiplier, std::int32_t zero_point) {
    const infr_kernel_desc* kernel = scalar_requant();
    ASSERT_NE(nullptr, kernel);
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 1.0F;
    quant.zero_point = zero_point;
    quant.requant_multiplier = multiplier;

    std::vector<std::int8_t> got(accumulators.size(), 0);
    // `vector::data()` on an empty vector may be NULL, and a NULL accumulator is
    // (correctly) rejected, so the empty case is fed a valid pointer with a count
    // of zero.
    const std::int32_t nothing = 0;
    const void* inputs[2] = {accumulators.empty() ? &nothing : accumulators.data(),
                             bias != nullptr ? bias->data() : nullptr};
    void* outputs[1] = {got.empty() ? static_cast<void*>(&empty_out) : got.data()};
    ASSERT_EQ(INFR_OK, kernel->fn(inputs, outputs, static_cast<std::uint32_t>(accumulators.size()), &quant));
    for (std::size_t i = 0; i < accumulators.size(); ++i) {
        const std::int32_t acc = accumulators[i] + (bias != nullptr ? (*bias)[i] : 0);
        EXPECT_EQ(reference_requant(acc, multiplier, zero_point), got[i])
            << "element " << i << " of " << accumulators.size();
    }
}

} // namespace

TEST(KernelParityRequant, ScalarI32MatchesWrittenRule) {
    // Rounding, half away from zero. With a 0.5 multiplier the odd accumulators
    // land exactly on .5: half-to-even would answer 2 and -2, this rule answers 1
    // and -1.
    expect_requant({1, 3, 5, -1, -3, -5, 0, 2, -2}, nullptr, 0.5F, 0);

    // The same boundaries with a multiplier that is not a power of two, where a
    // body that rounds by truncation or by adding 0.5F as a float would part
    // company from the double definition.
    expect_requant({7, -7, 21, -21, 100, -100}, nullptr, 0.01F, 0);

    // Saturation, both ends, and exactly at the ends: -128 and 127 are
    // representable and must not be clamped away by an off-by-one in the guard.
    expect_requant({-128, 127, -129, 128, -1000000, 1000000}, nullptr, 1.0F, 0);

    // The bias is added to the accumulator *before* rounding, which is the whole
    // reason this cell exists: with a 0.5 multiplier, (10 - 10) * 0.5 = 0,
    // whereas adding a bias of -10 after the requantization would answer -10.
    expect_requant({10, -10, 11, -11}, nullptr, 0.5F, 0);
    const std::vector<std::int32_t> mixed_bias{-10, 10, -10, 10};
    expect_requant({10, -10, 11, -11}, &mixed_bias, 0.5F, 0);

    // A bias alone can saturate, without the accumulator contributing anything.
    const std::vector<std::int32_t> large_bias{500, -500};
    expect_requant({0, 0}, &large_bias, 1.0F, 0);

    // The zero point offsets the output, and is applied after the multiplication:
    // 60 * 0.5 + 40 is 70, not (60 + 40) * 0.5 = 50.
    expect_requant({60, -60, 0}, nullptr, 0.5F, 40);

    // An empty range is legal and touches nothing.
    expect_requant({}, nullptr, 1.0F, 0);
}

TEST(KernelParityRequant, ScalarHonoursPerChannelPairs) {
    // The batched form has to answer exactly what the per-element form answers, because that is the
    // whole trade the operator makes: it resolves one pair per channel and asks for one call instead
    // of one call per channel (gaps G-562). The oracle here is the same body called once per
    // element, so a body that ignored the pairs -- or used channel 0's pair for every channel --
    // parts company on the first assertion.
    //
    // 批处理形式必须与逐元素形式**逐字节相同**，因为算子做的正是这笔交易：每通道解析一对乘子，
    // 然后用一次调用代替每通道一次（gaps G-562）。这里的判据就是同一个体逐元素调用；所以忽略
    // 这对数的体、或对所有通道都用通道 0 的体，会在第一条断言上就分家。
    const double ratios[3] = {0.01, 0.5, 3.7e-5};
    const std::int32_t accumulators[3] = {12345, -6789, 1000000};
    const std::int32_t zero_point = -7;

    const infr_kernel_desc* kernel = scalar_requant();
    ASSERT_NE(nullptr, kernel);

    infr_quant per_channel[3];
    std::int32_t flat[6];
    infr_quant batched{};
    batched.kind = INFR_QUANT_PER_CHANNEL;
    batched.scale = 1.0F;
    batched.zero_point = zero_point;
    batched.channel_count = 3U;
    for (std::size_t c = 0; c < 3U; ++c) {
        per_channel[c] = infr_quant{};
        per_channel[c].kind = INFR_QUANT_PER_TENSOR;
        per_channel[c].scale = 1.0F;
        per_channel[c].zero_point = zero_point;
        infr_quant_set_requant(&per_channel[c], ratios[c]);
        ASSERT_NE(0, per_channel[c].requant_multiplier_q31) << "channel " << c;
        flat[2U * c] = per_channel[c].requant_multiplier_q31;
        flat[(2U * c) + 1U] = per_channel[c].requant_shift;
    }
    // Channel 0's pair also fills the scalar trio, the way the operator fills it, so a body that
    // ignored `requant_pairs` would answer channel 0's values three times.
    //
    // 通道 0 的乘子对同时填进标量三件套（算子就是这么填的），所以忽略 `requant_pairs` 的体
    // 会把通道 0 的值答三遍。
    batched.requant_multiplier = per_channel[0].requant_multiplier;
    batched.requant_multiplier_q31 = per_channel[0].requant_multiplier_q31;
    batched.requant_shift = per_channel[0].requant_shift;
    batched.requant_pairs = flat;

    std::int8_t got[3] = {0, 0, 0};
    const void* batched_inputs[2] = {accumulators, nullptr};
    void* batched_outputs[1] = {got};
    ASSERT_EQ(INFR_OK, kernel->fn(batched_inputs, batched_outputs, 3U, &batched));

    for (std::size_t c = 0; c < 3U; ++c) {
        std::int8_t expected = 0;
        const void* one_input[2] = {&accumulators[c], nullptr};
        void* one_output[1] = {&expected};
        ASSERT_EQ(INFR_OK, kernel->fn(one_input, one_output, 1U, &per_channel[c]));
        EXPECT_EQ(expected, got[c]) << "channel " << c;
    }
    // The three channels must not all answer the same thing, or the comparison above would pass
    // with the pairs ignored. 12,345 * 0.01 and 12,345 * 0.5 are far apart.
    //
    // 三个通道不能都答同一个值，否则上面的比较在"忽略乘子对"时也会通过。12,345 * 0.01 与
    // 12,345 * 0.5 相差很远。
    EXPECT_NE(got[0], got[1]);
}

TEST(KernelParityRequant, ScalarRejectsMissingParameters) {
    const infr_kernel_desc* kernel = scalar_requant();
    ASSERT_NE(nullptr, kernel);
    std::int32_t acc[2] = {1, 2};
    std::int8_t out[2] = {0, 0};
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 1.0F;
    quant.zero_point = 0;
    quant.requant_multiplier = 1.0F;
    const void* inputs[2] = {acc, nullptr};
    void* outputs[1] = {out};

    // No parameters at all: an accumulator cannot be turned into an int8 without
    // a multiplier, and guessing one would be worse than refusing.
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, kernel->fn(inputs, outputs, 2U, nullptr));

    // A declared-but-absent scheme, and a multiplier that is zero or negative:
    // the graph layer resolves `(scale_a * scale_b) / scale_out`, so a
    // non-positive value means it did not.
    infr_quant none = quant;
    none.kind = INFR_QUANT_NONE;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, kernel->fn(inputs, outputs, 2U, &none));
    infr_quant zero = quant;
    zero.requant_multiplier = 0.0F;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, kernel->fn(inputs, outputs, 2U, &zero));
    infr_quant negative = quant;
    negative.requant_multiplier = -1.0F;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, kernel->fn(inputs, outputs, 2U, &negative));

    // Pointers, including a NULL source even though a NULL bias is legal.
    const void* inputs_no_acc[2] = {nullptr, nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, kernel->fn(nullptr, outputs, 2U, &quant));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, kernel->fn(inputs_no_acc, outputs, 2U, &quant));
    void* outputs_null[1] = {nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, kernel->fn(inputs, outputs_null, 2U, &quant));
}
