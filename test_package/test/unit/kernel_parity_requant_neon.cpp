// Census cell: requant/i32/tensor/arm_neon.
//
// The vector body is pinned against the scalar row: `kernel_parity_requant.cpp`
// already pins the rule itself against an independent transcription, so what is
// left to prove here is that the lane-parallel path lands on the same bytes.
//
// Three shapes decide whether it does, and each has a case that fails if it is
// violated:
//
//   1. a negative shift (the ordinary case): multiply, then round the right
//      shift half away from zero                              -> shift -3
//   2. a positive shift: the reference multiplies *before* the high multiply,
//      which is a different order rather than a different rounding -> shift +2
//   3. a per-channel record with mixed shifts: the two branches have to be
//      selected per lane instead of per call                 -> mixed pairs
//
// The corpus carries both ends of int32, where the Q0.31 multiply and the
// positive pre-shift saturate. A body that clips at the wrong point agrees with
// the scalar row everywhere else and disagrees exactly there.
//
// Off ARM the row is simply absent, and the case is a SKIP rather than a
// failure: the cell belongs to the `arm_neon` tier, and a host that cannot run
// that tier has nothing to compare. The lookup is therefore done **before**
// anything else -- the first version of this file asserted on the register
// function's return value first, which turned "this build has no such tier"
// into three failures in 0.00 s.
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

const infr_kernel_desc* requant_row(infr_tier tier) {
    return infr_kernel_find("requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR, tier);
}

infr_quant tensor_quant(std::int32_t multiplier_q31, std::int32_t shift) {
    infr_quant q{};
    q.kind = INFR_QUANT_PER_TENSOR;
    q.zero_point = 3;
    q.requant_multiplier = 1.0f;
    q.requant_multiplier_q31 = multiplier_q31;
    q.requant_shift = shift;
    return q;
}

std::vector<std::int32_t> corpus() {
    std::vector<std::int32_t> in(64U);
    in[0] = std::numeric_limits<std::int32_t>::max();
    in[1] = std::numeric_limits<std::int32_t>::min();
    in[2] = 0;
    in[3] = -1;
    in[4] = 1;
    for (std::size_t i = 5U; i < in.size(); ++i) {
        in[i] = static_cast<std::int32_t>((i * 7919U) % 400000U) - 200000;
    }
    return in;
}

void expect_rows_agree(const infr_quant& q, const std::int32_t* pairs) {
    /* The oracle has to be registered before it can be found: the first version of
     * this helper looked the scalar row up without registering that tier and
     * failed its own ASSERT in 0.00 s. */
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    const infr_kernel_desc* ref = requant_row(INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, ref) << "the scalar row is the oracle and is always registered";

    /* Ask for the row first: a build without this tier has nothing to compare,
     * and that is a skip no matter what the register function returns. */
    EXPECT_EQ(INFR_OK, infr_kernel_register_arm_neon());
    const infr_kernel_desc* row = requant_row(INFR_TIER_ARM_NEON);
    if (row == nullptr) {
        GTEST_SKIP() << "this build carries no arm_neon requant row";
    }

    infr_quant record = q;
    record.requant_pairs = pairs;
    const std::vector<std::int32_t> in = corpus();
    std::vector<std::int8_t> out_ref(in.size(), 0);
    std::vector<std::int8_t> out_row(in.size(), 0);
    const void* inputs[2] = {in.data(), nullptr};
    void* ref_out[1] = {out_ref.data()};
    void* row_out[1] = {out_row.data()};
    ASSERT_EQ(INFR_OK, ref->fn(inputs, ref_out, static_cast<uint32_t>(in.size()), &record));
    ASSERT_EQ(INFR_OK, row->fn(inputs, row_out, static_cast<uint32_t>(in.size()), &record));
    for (std::size_t i = 0U; i < in.size(); ++i) {
        EXPECT_EQ(out_ref[i], out_row[i])
            << "element " << i << " of " << in.size() << " differs (accumulator " << in[i] << ")";
    }
}

TEST(KernelParityRequantNeon, NegativeShiftMatchesScalarBitwise) {
    expect_rows_agree(tensor_quant(1518500249, -3), nullptr);
}

TEST(KernelParityRequantNeon, NegativeHalfwayRoundsAwayFromZero) {
    /* The corpus above happened to contain no negative tie for this multiplier and shift, so the
     * old `vrshlq_s32` body passed it while rounding `-10.5` to `-10` instead of the reference's
     * `-11`. A ratio of 1/4 resolves to multiplier 2^30 with shift -1, and accumulator -3 gives
     * exactly that tie after the high multiply.
     *
     * 上面的语料在这个乘子与移位下恰好没有负的半值，于是旧的 `vrshlq_s32` 体通过了它，
     * 却把 `-10.5` 舍入成 `-10` 而不是参考的 `-11`。比率 1/4 解析为乘子 2^30、移位 -1，
     * 累加器 -3 在高位乘之后正好落在那个半值上。 */
    const std::int32_t accumulators[8] = {-3, -1, -5, -7, 3, 1, 5, 7};
    infr_kernel_register_scalar();
    const infr_kernel_desc* ref = requant_row(INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, ref);
    EXPECT_EQ(INFR_OK, infr_kernel_register_arm_neon());
    const infr_kernel_desc* row = requant_row(INFR_TIER_ARM_NEON);
    if (row == nullptr) {
        GTEST_SKIP() << "this build carries no arm_neon requant row";
    }
    const infr_quant q = tensor_quant(1073741824, -1);
    std::vector<std::int8_t> want(8U, 0);
    std::vector<std::int8_t> got(8U, 0);
    const void* inputs[2] = {accumulators, nullptr};
    void* want_out[1] = {want.data()};
    void* got_out[1] = {got.data()};
    ASSERT_EQ(INFR_OK, ref->fn(inputs, want_out, 8U, &q));
    ASSERT_EQ(INFR_OK, row->fn(inputs, got_out, 8U, &q));
    for (std::size_t i = 0U; i < 8U; ++i) {
        EXPECT_EQ(want[i], got[i]) << "accumulator " << accumulators[i];
    }
}

TEST(KernelParityRequantNeon, PositiveShiftMatchesScalarBitwise) {
    /* The positive-shift branch multiplies before taking the high half, so it is
     * a different sequence and not a different rounding -- which is exactly why
     * it needs its own case. */
    expect_rows_agree(tensor_quant(1073741824, 2), nullptr);
}

TEST(KernelParityRequantNeon, MixedPerChannelPairsMatchScalarBitwise) {
    /* Mixed signs per lane: the per-lane selection is what a body can get wrong
     * while still passing both single-shift cases. */
    const std::int32_t shape[8] = {1518500249, -3, 1073741824, 2, 1962934282, -6, 536870912, 1};
    std::vector<std::int32_t> table(2U * 64U);
    for (std::size_t i = 0U; i < 64U; ++i) {
        table[2U * i] = shape[(2U * i) % 8U];
        table[(2U * i) + 1U] = shape[((2U * i) + 1U) % 8U];
    }
    expect_rows_agree(tensor_quant(1518500249, -3), table.data());
}

} // namespace
