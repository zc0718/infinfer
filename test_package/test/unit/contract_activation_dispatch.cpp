// P0.5 case 1 (deliberately red): the fused-activation dispatch contract.
//
// The reference defect this pins: an op-code table whose rows had drifted away
// from the codes they claimed to name (a fused activation dispatched to the wrong
// body). Every assertion below is a contract statement from kernel.h, not an
// implementation detail.
//
// Expected state at 0.1.0: RED -- no float32 activation body exists yet, so
// `infr_activation_f32` returns NULL and the numeric checks fail loudly.
//
// One TEST per file: the recipe turns this file into a coverage executable whose
// gtest result is one case, so the count in ctest is the count of defect cases.
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <cstdint>

#include <infinfer/infinfer.h>

TEST(ContractActivation, DispatchMatchesThePinnedContract) {
    // 1) Raw code -> enum: every declared code maps to itself, nothing beyond it.
    for (uint32_t code = 0; code < static_cast<uint32_t>(INFR_ACT_COUNT); ++code) {
        infr_activation act = INFR_ACT_NONE;
        EXPECT_EQ(INFR_OK, infr_activation_from_code(code, &act));
        EXPECT_EQ(static_cast<infr_activation>(code), act);
    }
    infr_activation act = INFR_ACT_NONE;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_activation_from_code(static_cast<uint32_t>(INFR_ACT_COUNT), &act));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_activation_from_code(0, nullptr));

    // 2) Every declared code has a body (INV-4: no silent hole in the dispatch).
    for (uint32_t code = 0; code < static_cast<uint32_t>(INFR_ACT_COUNT); ++code) {
        EXPECT_NE(nullptr, infr_activation_f32(static_cast<infr_activation>(code)))
            << "activation code " << code << " has no float32 body";
    }

    // 3) The bodies compute what the enum promises (per-element, n = 1).
    struct Case {
        infr_activation act;
        float in;
        float want;
    };
    const Case cases[] = {
        {INFR_ACT_RELU, -2.0F, 0.0F},
        {INFR_ACT_RELU, 3.0F, 3.0F},
        {INFR_ACT_RELU_N1_TO_1, -2.0F, -1.0F},
        {INFR_ACT_RELU_N1_TO_1, 0.5F, 0.5F},
        {INFR_ACT_RELU_N1_TO_1, 9.0F, 1.0F},
        {INFR_ACT_RELU6, -1.0F, 0.0F},
        {INFR_ACT_RELU6, 10.0F, 6.0F},
        {INFR_ACT_SIGN_BIT, -2.0F, -1.0F},
        {INFR_ACT_SIGN_BIT, 3.0F, 1.0F},
        {INFR_ACT_HARD_SWISH, 0.0F, 0.0F},
        {INFR_ACT_HARD_SWISH, 3.0F, 3.0F},
        {INFR_ACT_HARD_SWISH, -4.0F, 0.0F},
        /* hard-sigmoid is the SE gate: relu6(x + 3) / 6, so it saturates at 0 and 1
         * and is exactly 0.5 at the origin. 0.5 is the case a "sigmoid" typo would
         * still pass, which is why the two saturation ends are here as well. */
        {INFR_ACT_HARD_SIGMOID, -4.0F, 0.0F},
        {INFR_ACT_HARD_SIGMOID, 0.0F, 0.5F},
        {INFR_ACT_HARD_SIGMOID, 9.0F, 1.0F},
        /* `silu` is a composition, so its pins are the two ends and a value that is neither: 0 maps to 0
         * exactly, a large positive value is almost the identity, a large negative one is almost 0, and
         * `1.0F` is `1/(1+e^-1)`. A composition that swapped its operands would still pass the first
         * and last of those, which is why the middle one is here.
         *
         * `silu` 是组合，所以钉住两端与一个既不是端的值：0 精确映到 0、大正数几乎是恒等、大负数几乎
         * 是 0，而 `1.0F` 是 `1/(1+e^-1)`。把操作数写反的组合仍能通过第一条与最后一条，所以中间这条
         * 在这里。 */
        {INFR_ACT_SILU, 0.0F, 0.0F},
        {INFR_ACT_SILU, 1.0F, 0.7310586F},
        {INFR_ACT_SILU, -1.0F, -0.2689414F},
        {INFR_ACT_SILU, 8.0F, 7.9973172F},
    };
    for (const Case& item : cases) {
        const infr_act_f32_fn fn = infr_activation_f32(item.act);
        if (fn == nullptr) {
            continue; /* Already reported by check 2; do not call through NULL. */
        }
        const float src[1] = {item.in};
        float out = 0.0F;
        fn(src, &out, 1);
        EXPECT_NEAR(item.want, out, 1e-6F) << "activation " << static_cast<int>(item.act) << " at " << item.in;
    }

    // 4) Tanh is pinned against the library, not against a hand-computed constant.
    const infr_act_f32_fn tanh_fn = infr_activation_f32(INFR_ACT_TANH);
    if (tanh_fn != nullptr) {
        for (const float in : {-1.5F, -0.25F, 0.0F, 0.25F, 1.5F}) {
            const float src[1] = {in};
            float out = 0.0F;
            tanh_fn(src, &out, 1);
            EXPECT_NEAR(std::tanh(in), out, 1e-6F) << "tanh at " << in;
        }
    }
}

TEST(ContractActivation, SiluIsTheSameInPlaceAndOutOfPlace) {
    /* The bug this pins: `silu` used to be two cell calls over the whole block -- `sigmoid` into the
     * output, then `output *= input` -- which is right only when the two buffers are distinct.
     * Both executors in this repository apply an activation to the node's own output, so the
     * aliased call is the **normal** one, and it computed `sigmoid(x)**2` silently. The whole-net
     * `minimind` blob is what noticed.
     *
     * 这条用例钉住的错误：`silu` 原本是整块两次格调用——把 `sigmoid` 写进输出，再 `输出 *= 输入`
     * ——那只在两个缓冲区不同的时候才对。本仓库的两个执行器都把激活施加在节点自己的输出上，所以
     * 别名调用才是**常规**调用，而它无声地算出了 `sigmoid(x)**2`。整网 `minimind` blob 发现了
     * 这件事。
     *
     * Three statements, and the third is the one that fails without a fix: the values are the closed
     * form, the aliased call agrees with the separate one **exactly**, and the input buffer is the
     * one that was already consumed (so an aliased call must not be assumed to leave `in` intact).
     *
     * 三条陈述，第三条在没修的时候失败：数值是闭式解、别名调用与分开调用**精确**一致，以及输入
     * 缓冲区本来就是被消耗掉的那一个（所以别名调用不能假设 `in` 保持不变）。 */
    const infr_act_f32_fn fn = infr_activation_f32(INFR_ACT_SILU);
    ASSERT_NE(nullptr, fn);

    const float inputs[5] = {0.0F, 0.048390F, -0.75F, 3.5F, -8.0F};
    float separate[5] = {};
    fn(inputs, separate, 5U);
    float aliased[5] = {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4]};
    fn(aliased, aliased, 5U);

    for (std::size_t i = 0U; i < 5U; ++i) {
        const double closed = static_cast<double>(inputs[i]) / (1.0 + std::exp(-static_cast<double>(inputs[i])));
        EXPECT_NEAR(closed, separate[i], 1e-6) << "silu at " << inputs[i];
        /* Bitwise, not merely close: both calls run the same expression on the same values, so
         * anything else means one of the two paths is doing something the other is not.
         *
         * 逐位相等而不是"接近"：两次调用对同一批值做同一个表达式，不一致就说明其中一条路径在做另一条
         * 没做的事。 */
        EXPECT_EQ(0, std::memcmp(separate + i, aliased + i, sizeof(float)))
            << "in place and out of place disagree at " << inputs[i];
    }
}

TEST(ContractActivation, SigmoidIsTheLogisticCurveAndAgreesWithItsKernel) {
    /* The activation code exists because a detector's class branch is `sigmoid(conv(x))` and its SiLU
     * is `x * sigmoid(x)` -- one fused activation on a copy, not a second node (G-302). Two claims,
     * and the second is the reason this test sits next to `silu`:  the **kernel** `sigmoid` and this
     * activation body must compute the same numbers, because the LSTM path calls the kernel and a
     * detector calls the body, and a drift between them would show up as a score that is right to
     * five digits.
     *
     * 这个激活码存在，是因为检测器的类分支是 `sigmoid(conv(x))`、SiLU 是 `x * sigmoid(x)`——对一个拷贝
     * 施加的一个融合激活，而不是第二个节点（G-302）。两条陈述，而第二条正是这条用例挨着 `silu` 的原因：
     * **内核** `sigmoid` 与这个激活体必须算出同样的数，因为 LSTM 那条路调用内核、检测器调用这里的体，
     * 两者漂移会表现成一个"前五位都对"的分数。 */
    const infr_act_f32_fn fn = infr_activation_f32(INFR_ACT_SIGMOID);
    ASSERT_NE(nullptr, fn);
    EXPECT_EQ(INFR_ACT_COUNT, 10) << "a new code without a table row must fail to build, not to dispatch";

    const float inputs[6] = {0.0F, 1.0F, -1.0F, 12.5F, -12.5F, 0.048390F};
    float body[6] = {};
    fn(inputs, body, 6U);
    float aliased[6] = {inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5]};
    fn(aliased, aliased, 6U);

    /* The registry has to be initialised before it can be asked -- the same omission that made NMS
     * report `NOT_IMPLEMENTED` for an operator that was implemented (G-296). A test is a caller too.
     *
     * 注册表要先初始化才能问——正是这个遗漏让 NMS 对一个**确实实现了的**算子报 `NOT_IMPLEMENTED`
     * （G-296）。用例也是调用方。 */
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const infr_kernel_desc* kernel = infr_kernel_find_best("sigmoid", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, kernel);
    float through_kernel[6] = {};
    const void* kernel_in[1] = {inputs};
    void* kernel_out[1] = {through_kernel};
    ASSERT_EQ(INFR_OK, kernel->fn(kernel_in, kernel_out, 6U, nullptr));

    for (std::size_t i = 0U; i < 6U; ++i) {
        const double closed = 1.0 / (1.0 + std::exp(-static_cast<double>(inputs[i])));
        EXPECT_NEAR(closed, body[i], 1e-6) << "sigmoid at " << inputs[i];
        /* Bitwise against the kernel: same expression, same input, so any difference is a defect
         * rather than rounding -- and `1e-6` would have hidden it.
         *
         * 对着内核比**位**：同样的表达式、同样的输入，于是任何差异都是缺陷而不是舍入——`1e-6` 会把它
         * 藏起来。 */
        EXPECT_EQ(0, std::memcmp(&through_kernel[i], &body[i], sizeof(float)))
            << "activation body and kernel disagree at " << inputs[i];
        EXPECT_EQ(0, std::memcmp(&through_kernel[i], &aliased[i], sizeof(float)))
            << "an aliased call must agree bitwise at " << inputs[i];
    }
}

/* The int8 twin of the fp32 tables, and the one property that makes it checkable.
 *
 * An int8 activation cannot be compared to a closed form directly -- the answer is a byte. What it
 * *can* be compared to is the fp32 body on the same dequantised input, with the difference bounded
 * by **half a step**: quantise, apply, dequantise, and the only error left is the rounding of the
 * result. That bound is derivable, so it is an assertion rather than an observation.
 *
 * 那张 fp32 表的 int8 孪生，以及让它可检验的那条性质。
 *
 * int8 激活不能直接与闭式解比较——答案是字节。它能比的是：同一份反量化输入上的 fp32 本体，差值被
 * **半个步长**限制住。量化、作用、再反量化，剩下的唯一误差就是结果那次舍入。这个界可以推导，所以它是
 * 断言而不是观察。
 */
TEST(ContractActivationI8, SigmoidAndSiluSitWithinHalfAStepOfTheirFp32Bodies) {
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 0.0165F; /* the detector's class-head step, so the bound is the real one */
    quant.zero_point = 0;

    const infr_act_i8_fn sigmoid = infr_activation_i8(INFR_ACT_SIGMOID);
    const infr_act_i8_fn silu = infr_activation_i8(INFR_ACT_SILU);
    const infr_act_i8_fn relu6 = infr_activation_i8(INFR_ACT_RELU6);
    const infr_act_i8_fn hard_swish = infr_activation_i8(INFR_ACT_HARD_SWISH);
    ASSERT_NE(nullptr, sigmoid);
    ASSERT_NE(nullptr, silu);
    ASSERT_NE(nullptr, relu6);
    ASSERT_NE(nullptr, hard_swish);
    const infr_act_f32_fn sigmoid_ref = infr_activation_f32(INFR_ACT_SIGMOID);
    const infr_act_f32_fn silu_ref = infr_activation_f32(INFR_ACT_SILU);
    const infr_act_f32_fn relu6_ref = infr_activation_f32(INFR_ACT_RELU6);
    const infr_act_f32_fn hard_swish_ref = infr_activation_f32(INFR_ACT_HARD_SWISH);
    ASSERT_NE(nullptr, sigmoid_ref);
    ASSERT_NE(nullptr, silu_ref);
    ASSERT_NE(nullptr, relu6_ref);
    ASSERT_NE(nullptr, hard_swish_ref);

    std::int8_t input[256];
    std::int8_t out[256];
    float reference[1];
    for (std::int32_t q = -128; q <= 127; ++q) {
        const std::size_t index = static_cast<std::size_t>(q + 128);
        input[index] = static_cast<std::int8_t>(q);
        for (const auto& pair : {std::pair<infr_act_i8_fn, infr_act_f32_fn>{sigmoid, sigmoid_ref},
                                 std::pair<infr_act_i8_fn, infr_act_f32_fn>{silu, silu_ref},
                                 std::pair<infr_act_i8_fn, infr_act_f32_fn>{relu6, relu6_ref},
                                 std::pair<infr_act_i8_fn, infr_act_f32_fn>{hard_swish, hard_swish_ref}}) {
            out[index] = 0;
            ASSERT_EQ(INFR_OK, pair.first(&input[index], &out[index], 1U, &quant));
            const float value = static_cast<float>(q) * quant.scale;
            pair.second(&value, reference, 1U);
            const float dequantised = static_cast<float>(out[index]) * quant.scale;
            EXPECT_LE(std::fabs(dequantised - reference[0]), (0.5F * quant.scale) + 1e-6F)
                << "at q = " << q;
        }
    }
}

TEST(ContractActivationI8, ACodesWithoutABodyAreNullAndAMissingStepIsRefused) {
    /* The list the emitter reads (`matrix.yml:activation_i8`) is only a claim; this is the library
     * answering the same question. A code that is supported must have a body, and one that is not
     * must be NULL rather than an approximation -- the detector's `silu`/`sigmoid` nodes were
     * emitted as `none` precisely because nobody could ask this question (G-359).
     *
     * 发射器读的那份清单（`matrix.yml:activation_i8`）只是一个主张，这里才是库在回答同一个问题。
     * 支持的码必须有本体，不支持的必须是 NULL 而不是近似——检测器的 `silu`/`sigmoid` 节点当初被发射成
     * `none`，正是因为没人能问这个问题（G-359）。 */
    EXPECT_NE(nullptr, infr_activation_i8(INFR_ACT_NONE));
    EXPECT_NE(nullptr, infr_activation_i8(INFR_ACT_RELU));
    EXPECT_NE(nullptr, infr_activation_i8(INFR_ACT_RELU6));
    EXPECT_NE(nullptr, infr_activation_i8(INFR_ACT_SILU));
    EXPECT_NE(nullptr, infr_activation_i8(INFR_ACT_SIGMOID));
    EXPECT_NE(nullptr, infr_activation_i8(INFR_ACT_HARD_SWISH));
    EXPECT_EQ(nullptr, infr_activation_i8(INFR_ACT_TANH));
    EXPECT_EQ(nullptr, infr_activation_i8(INFR_ACT_COUNT));

    std::int8_t one = 12;
    std::int8_t out = 0;
    const infr_act_i8_fn sigmoid = infr_activation_i8(INFR_ACT_SIGMOID);
    ASSERT_NE(nullptr, sigmoid);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, sigmoid(&one, &out, 1U, nullptr)) << "a curve without a step is not defined";
}
