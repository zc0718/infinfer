// The three int8 entry points the kernel registry cannot hold, plus the quantised pad.
//
// These exist because a model quantised by **someone else's** converter gives every operand its own
// step: `ADD`, `SUB` and `MUL` come with three records, and a one-record kernel body cannot serve
// them. The arithmetic is therefore checked here against values chosen so every ratio is a power of
// two -- which makes the reference exact integer arithmetic rather than a second implementation of
// the rounding rule -- and the refusal paths are checked by name.
//
// 三个内核注册表装不下的 int8 入口，加上量化填充。它们存在的原因是**别人**的转换器量化出的模型给每个
// 操作数各自的步长：`ADD`/`SUB`/`MUL` 都带三份记录，而单记录的内核本体服务不了。所以这里的算术用
// 每一个比率都是 2 的幂的值来检查——这让参考实现是精确的整数运算，而不是舍入规则的第二个实现——而
// 拒绝路径逐条按名检查。
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

infr_quant per_tensor(float scale, std::int32_t zero_point) {
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = scale;
    quant.zero_point = zero_point;
    return quant;
}

// Every scale below is a power of two and every scale ratio is therefore exact, so the expected
// numbers are computed by hand and compared with `==`: a tolerance here would hide the rounding this
// file is about.
// 下面每个 scale 都是 2 的幂，于是每个比率都精确，期望值手算并用 `==` 比较：容差会把本文件要查的
// 舍入藏起来。
TEST(Int8Requant, MultiplyScalesEachOperandByItsOwnRecord) {
    const std::int8_t a[] = {5, -3, 127, -128};
    const std::int8_t b[] = {2, 4, -1, 1};
    std::int8_t y[4] = {0, 0, 0, 0};
    const infr_quant a_quant = per_tensor(0.5F, 3);
    const infr_quant b_quant = per_tensor(0.25F, -1);
    const infr_quant y_quant = per_tensor(0.125F, 5);
    // (0.5 * 0.25) / 0.125 == 1, so the product lands in the output's own step: y = (a-3)(b+1) + 5.
    // (0.5 * 0.25) / 0.125 == 1，乘积落在输出自己的步长上：y = (a-3)(b+1) + 5。
    ASSERT_EQ(INFR_OK, infr_mul_i8_requant(a, b, y, 4U, &a_quant, &b_quant, &y_quant));
    EXPECT_EQ(6 * 1 + 5, static_cast<int>(y[0]));
    EXPECT_EQ(-6 * 5 + 5, static_cast<int>(y[1]));
    EXPECT_EQ(124 * 0 + 5, static_cast<int>(y[2]));
    // -131 * 2 + 5 = -257, which saturates rather than wrapping.
    // -131 * 2 + 5 = -257，饱和而不是回绕。
    EXPECT_EQ(-128, static_cast<int>(y[3]));
}

TEST(Int8Requant, AddScalesEachTermAndClampsOnce) {
    const std::int8_t a[] = {5, -3, 127};
    const std::int8_t b[] = {2, 4, 127};
    std::int8_t y[3] = {0, 0, 0};
    const infr_quant a_quant = per_tensor(0.5F, 3);   // ratio 2
    const infr_quant b_quant = per_tensor(0.25F, -1); // ratio 1
    const infr_quant y_quant = per_tensor(0.25F, 2);
    ASSERT_EQ(INFR_OK, infr_add_i8_requant(a, b, y, 3U, &a_quant, &b_quant, &y_quant));
    EXPECT_EQ((5 - 3) * 2 + (2 + 1) * 1 + 2, static_cast<int>(y[0]));
    EXPECT_EQ((-3 - 3) * 2 + (4 + 1) * 1 + 2, static_cast<int>(y[1]));
    // 254 + 128 + 2: each term fits int8 on its own, and the **sum** is what saturates. Clamping
    // each scaled term first would give 127 + 127 + 2 and be wrong by 128.
    // 254 + 128 + 2：每一项自己能装进 int8，饱和的是**和**。先截断每一项会得到 127 + 127 + 2，
    // 差 128。
    EXPECT_EQ(127, static_cast<int>(y[2]));
}

TEST(Int8Requant, SubtractNegatesTheSecondTerm) {
    const std::int8_t a[] = {5, -3};
    const std::int8_t b[] = {2, 4};
    std::int8_t y[2] = {0, 0};
    const infr_quant a_quant = per_tensor(0.5F, 3);
    const infr_quant b_quant = per_tensor(0.25F, -1);
    const infr_quant y_quant = per_tensor(0.25F, 2);
    ASSERT_EQ(INFR_OK, infr_sub_i8_requant(a, b, y, 2U, &a_quant, &b_quant, &y_quant));
    EXPECT_EQ((5 - 3) * 2 - (2 + 1) * 1 + 2, static_cast<int>(y[0]));
    EXPECT_EQ((-3 - 3) * 2 - (4 + 1) * 1 + 2, static_cast<int>(y[1]));
}

TEST(Int8Requant, RefusesWhatItCannotScale) {
    const std::int8_t a[] = {1};
    const std::int8_t b[] = {1};
    std::int8_t y[1] = {0};
    const infr_quant good = per_tensor(1.0F, 0);
    const infr_quant no_scale = per_tensor(0.0F, 0);
    infr_quant per_channel = per_tensor(1.0F, 0);
    per_channel.kind = INFR_QUANT_PER_CHANNEL;

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_mul_i8_requant(nullptr, b, y, 1U, &good, &good, &good));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_add_i8_requant(a, b, nullptr, 1U, &good, &good, &good));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_sub_i8_requant(a, nullptr, y, 1U, &good, &good, &good));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_mul_i8_requant(a, b, y, 1U, nullptr, &good, &good));
    // A per-channel record is a different loop over a different layout, refused by name.
    // 逐通道记录是另一个布局上的另一个循环，按名拒绝。
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_add_i8_requant(a, b, y, 1U, &per_channel, &good, &good));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_sub_i8_requant(a, b, y, 1U, &good, &good, &per_channel));
    // A zero output step cannot be divided by, and a ratio below 2^-31 does not fit the fixed-point
    // pair: both are refusals rather than a silently zeroed tensor.
    // 输出步长为零不能做除数，而小于 2^-31 的比率定点对装不下：两者都是拒绝，而不是悄悄清零的张量。
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_mul_i8_requant(a, b, y, 1U, &good, &good, &no_scale));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_add_i8_requant(a, b, y, 1U, &no_scale, &good, &good));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_sub_i8_requant(a, b, y, 1U, &good, &no_scale, &good));
    const infr_quant tiny = per_tensor(1.0e-30F, 0);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_mul_i8_requant(a, b, y, 1U, &tiny, &good, &good));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_add_i8_requant(a, b, y, 1U, &tiny, &good, &good));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_sub_i8_requant(a, b, y, 1U, &good, &tiny, &good));
}

// The quantised pad, whose whole reason for existing is that the border is written in the tensor's
// own quantisation: with zero point `-1`, a `memset` of zero bytes would place a real value of +step
// on the frame.
// 量化填充。它存在的全部理由就是边框按张量自己的量化写下：零点为 `-1` 时，零字节的 `memset` 会在
// 边框上放一个 +step 的实值。
TEST(Int8Requant, PadWritesTheZeroPointNotTheByteZero) {
    const std::int8_t input_data[] = {8, 9};
    const std::uint32_t in_dims[] = {1U, 1U, 2U, 1U};
    infr_shape in_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    infr_quant quant = per_tensor(0.125F, -1);
    infr_tensor in_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_t, const_cast<std::int8_t*>(input_data), INFR_DTYPE_I8, &in_shape));
    in_t.quant = quant;

    infr_pad_params params{};
    params.rank = 4U;
    params.before[2] = 1U;
    params.after[2] = 1U;
    params.value = 0.0F;

    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_pad_output_shape(&in_t, &params, &out_shape));
    ASSERT_EQ(4U, out_shape.dims[2]);

    std::int8_t got[4] = {0, 0, 0, 0};
    infr_tensor out_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_t, got, INFR_DTYPE_I8, &out_shape));
    out_t.quant = quant;
    ASSERT_EQ(INFR_OK, infr_pad_i8(&in_t, &params, &out_t));
    EXPECT_EQ(-1, static_cast<int>(got[0]));
    EXPECT_EQ(8, static_cast<int>(got[1]));
    EXPECT_EQ(9, static_cast<int>(got[2]));
    EXPECT_EQ(-1, static_cast<int>(got[3]));

    // Two different mappings would put a border of a different real value on the same tensor; the
    // operator refuses rather than producing one (the same rule `concat` and pool follow, G-339).
    // 两份不同的映射会给同一个张量放上实值不同的边框；算子拒绝而不是产出它（`concat` 与池化遵循的
    // 同一条规则，G-339）。
    infr_tensor mismatched{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&mismatched, got, INFR_DTYPE_I8, &out_shape));
    mismatched.quant = per_tensor(0.25F, -1);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_pad_i8(&in_t, &params, &mismatched));

    // And a width this entry point does not serve is refused by argument, not reinterpreted.
    // 而本入口不服务的宽度按参数拒绝，而不是被重新解释。
    std::vector<float> floats(4U, 0.0F);
    infr_tensor f32_out{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&f32_out, floats.data(), INFR_DTYPE_F32, &out_shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_pad_i8(&in_t, &params, &f32_out));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_pad_i8(nullptr, &params, &out_t));
}

// A pad on an **outer** axis: the innermost row then falls entirely outside the input, which is the
// branch a test that only pads the last axis never reaches.
// 在外层轴上的填充：最内层的某一行于是整行落在输入之外，正是只填末轴的测试永远走不到的分支。
TEST(Int8Requant, PadRowOutsideTheInputIsEntirelyBorder) {
    const std::int8_t input_data[] = {4, 5, 6, 7};
    const std::uint32_t in_dims[] = {1U, 2U, 2U, 1U};
    infr_shape in_shape{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&in_shape, 4U, in_dims));
    const infr_quant quant = per_tensor(0.25F, -7);
    infr_tensor in_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&in_t, const_cast<std::int8_t*>(input_data), INFR_DTYPE_I8, &in_shape));
    in_t.quant = quant;

    infr_pad_params params{};
    params.rank = 4U;
    params.before[1] = 1U; // a whole extra row above the input
    params.after[1] = 1U;  // and one below

    infr_shape out_shape{};
    ASSERT_EQ(INFR_OK, infr_pad_output_shape(&in_t, &params, &out_shape));
    ASSERT_EQ(4U, out_shape.dims[1]);

    std::int8_t got[16] = {};
    infr_tensor out_t{};
    ASSERT_EQ(INFR_OK, infr_tensor_init(&out_t, got, INFR_DTYPE_I8, &out_shape));
    out_t.quant = quant;
    ASSERT_EQ(INFR_OK, infr_pad_i8(&in_t, &params, &out_t));

    // Rows 0 and 3 are entirely the quantised zero (the zero point), rows 1 and 2 carry the input.
    // 第 0、3 行整行都是量化后的零（零点），第 1、2 行装的是输入。
    for (std::uint32_t w = 0U; w < 2U; ++w) {
        EXPECT_EQ(-7, static_cast<int>(got[w]));
        EXPECT_EQ(-7, static_cast<int>(got[6U + w]));
    }
    for (std::uint32_t i = 0U; i < 4U; ++i) {
        EXPECT_EQ(static_cast<int>(input_data[i]), static_cast<int>(got[2U + i]));
    }
}

} // namespace
