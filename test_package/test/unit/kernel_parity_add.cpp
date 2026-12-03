// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <vector>

#include <infinfer/infinfer.h>

#include "parity_harness.hpp"
// Conan::ImportEnd

/*!
 * @brief [en] The `add` cell in both of its spellings: `add/fp32/none/scalar` (elementwise binary
 *            add) and `add/int8/tensor/scalar` (the same sum on quantised bytes).
 * @brief [zh] `add` 格的两种拼写：`add/fp32/none/scalar`（逐元素二元加法）与
 *            `add/int8/tensor/scalar`（同样的和在量化字节上）。
 * @note [en] The int8 case is checked against a **wider integer reference**, not against a float
 *            one: the whole claim of an integer kernel is that it computes the integer expression
 *            exactly, so a tolerance would be testing the wrong thing. Saturation is asserted at
 *            both ends for the same reason -- a wrapping add turns 100 + 100 into -56, which any
 *            tolerance would accept.
 * @note [zh] int8 那格对齐的是**更宽的整数参考**，不是浮点参考：整数内核的全部主张就是它把那个
 *            整数表达式算准，用容差去比等于测错了对象。饱和两端同样如此断言——回绕的加法把
 *            100 + 100 变成 -56，任何容差都会接受它。
 * @since 0.1.0
 */

namespace {

const infr_kernel_desc* scalar_add() {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    return infr_kernel_find("add", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
}

}  // namespace

TEST(KernelParityAdd, ScalarFp32MatchesDoubleReference) {
    const infr_kernel_desc* row = scalar_add();
    ASSERT_NE(nullptr, row) << "add/fp32/none/scalar is not registered";

    const float a[5] = {1.5F, -2.25F, 0.0F, 3.75F, -1e-3F};
    const float b[5] = {-0.5F, 0.25F, 0.0F, -3.75F, 1e-3F};
    float want[5];
    for (int i = 0; i < 5; ++i) {
        want[i] = static_cast<float>(static_cast<double>(a[i]) + static_cast<double>(b[i]));
    }
    float got[5] = {};
    const void* inputs[2] = {a, b};
    void* outputs[1] = {got};

    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 5, nullptr));
    infr_test::expect_float_buffers_near(want, got, 5, "add fp32");
}

TEST(KernelParityAdd, AliasingOutputOverInputIsAllowed) {
    // The graph layer does in-place bias adds on the workspace, so y == a has to
    // be a defined input, not an accident that happens to work.
    const infr_kernel_desc* row = scalar_add();
    ASSERT_NE(nullptr, row);
    float a[3] = {1.0F, 2.0F, 3.0F};
    const float b[3] = {0.5F, 0.5F, 0.5F};
    const void* inputs[2] = {a, b};
    void* outputs[1] = {a};

    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 3, nullptr));
    const float want[3] = {1.5F, 2.5F, 3.5F};
    infr_test::expect_float_buffers_near(want, a, 3, "add aliased");
}

TEST(KernelParityAdd, RejectsMissingBuffers) {
    const infr_kernel_desc* row = scalar_add();
    ASSERT_NE(nullptr, row);
    const float a[2] = {1.0F, 2.0F};
    float got[2] = {};
    void* outputs[1] = {got};

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(nullptr, outputs, 2, nullptr));
    const void* no_b[2] = {a, nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(no_b, outputs, 2, nullptr));
    const void* inputs[2] = {a, a};
    void* no_output[1] = {nullptr};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, row->fn(inputs, no_output, 2, nullptr));
}

TEST(KernelParityAddNeon, Fp32MatchesScalarBitwise) {
    EXPECT_EQ(INFR_OK, infr_kernel_register_scalar());
    EXPECT_EQ(INFR_OK, infr_kernel_register_arm_neon());
    const infr_kernel_desc* scalar = scalar_add();
    const infr_kernel_desc* neon =
        infr_kernel_find("add", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_ARM_NEON);
    ASSERT_NE(nullptr, scalar) << "add/fp32/none/scalar is not registered";
    if (neon == nullptr) {
        GTEST_SKIP() << "no NEON in this build: the arm_neon row is absent by design";
    }

    // Bitwise: one IEEE addition per element, no accumulator crossing elements, so
    // the lane width cannot change the answer. Lengths pick the vector loop's two
    // parities of the remainder, plus the two it never enters.
    const std::uint32_t lengths[] = {0U, 1U, 3U, 4U, 5U, 7U, 16U, 17U, 64U};
    std::vector<float> a(64);
    std::vector<float> b(64);
    for (std::size_t i = 0; i < a.size(); ++i) {
        const std::uint32_t state = (static_cast<std::uint32_t>(i) * 1664525U) + 1013904223U;
        a[i] = static_cast<float>(static_cast<std::int32_t>((state >> 8) % 2001U) - 1000) / 100.0F;
        b[i] = -a[i] / 3.0F;
    }
    // The edges: an infinity absorbing a finite value, and -0.0 + +0.0 which must be
    // +0.0 (IEEE round-to-nearest), not -0.0.
    a[0] = std::numeric_limits<float>::infinity();
    b[0] = -1.0F;
    a[1] = -0.0F;
    b[1] = 0.0F;

    for (std::uint32_t length : lengths) {
        // At least one slot: `std::vector<float>(0).data()` is nullptr, the kernel then
        // refuses the call by contract, and the assertion would fail for a reason that has
        // nothing to do with the tier under test. The length passed stays n.
        std::vector<float> want(length == 0U ? 1U : length, 0.0F);
        std::vector<float> got(length == 0U ? 1U : length, 0.0F);
        const void* inputs[2] = {a.data(), b.data()};
        void* want_out[1] = {want.data()};
        void* got_out[1] = {got.data()};
        ASSERT_EQ(INFR_OK, scalar->fn(inputs, want_out, length, nullptr));
        ASSERT_EQ(INFR_OK, neon->fn(inputs, got_out, length, nullptr));
        for (std::uint32_t i = 0; i < length; ++i) {
            EXPECT_EQ(infr_test::float_bits(want[i]), infr_test::float_bits(got[i]))
                << "element " << i << " of " << length;
        }
    }
}

TEST(KernelParityAdd, ScalarInt8MatchesWiderIntegerReference) {
    // Registration is what puts the row in the table; the first version of this test looked it up
    // in an empty registry and failed with "not registered" while the body was fine.
    // 注册才会把行放进表里；本测试第一版在空注册表里查，于是在函数体没问题的情况下报"未注册"。
    ASSERT_NE(nullptr, scalar_add());
    const infr_kernel_desc* row = infr_kernel_find("add", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR,
                                                  INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row) << "add/int8/tensor/scalar is not registered";

    // A shared zero point, because that is the cell's precondition: -4 means every stored byte is
    // four above the real zero.
    // 共用的零点，因为那是这一格的前提：-4 表示每个存下来的字节都比实数零高 4。
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 0.125F;
    quant.zero_point = -4;

    const std::int8_t a[6] = {3, 10, -128, 127, 0, -7};
    const std::int8_t b[6] = {5, -2, -10, 1, -4, -7};
    std::int8_t got[6] = {};
    std::int8_t want[6] = {};
    for (int i = 0; i < 6; ++i) {
        // The expression, written in `int` because that is what the widening is for.
        // 表达式用 `int` 写，因为扩宽就是为它服务的。
        int sum = static_cast<int>(a[i]) + static_cast<int>(b[i]) - quant.zero_point;
        want[i] = static_cast<std::int8_t>(sum > 127 ? 127 : (sum < -128 ? -128 : sum));
    }

    const void* inputs[2] = {a, b};
    void* outputs[1] = {got};
    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 6, &quant));
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(want[i], got[i]) << "element " << i;
    }
    // Spelled out rather than left to the loop: the two elements that prove saturation are the
    // ones a wrapping implementation gets wrong, and a reader of this test should see both numbers.
    // 把饱和两端单独写出来而不是交给循环：回绕实现恰恰错在这两个元素上，读这个测试的人应该
    // 直接看到这两个数。
    EXPECT_EQ(127, got[3]) << "127 + 1 must saturate at 127, not wrap";
    // -128 + (-10) - (-4) = -134, which has to clamp to -128. The first version of this case used
    // b = 0 and expected saturation -- but -128 + 0 - (-4) is -124, so the *test* was wrong, not the
    // kernel. The arithmetic is written out here so the next reader does not repeat it.
    // -128 + (-10) - (-4) = -134，必须钳到 -128。本条用例第一版用 b = 0 并期待饱和——但
    // -128 + 0 - (-4) = -124，**错的是用例**，不是内核。算式写在这里，免得下一位读者再算一遍。
    EXPECT_EQ(-128, got[2]) << "-128 + (-10) - (-4) = -134 must clamp to -128";
}

TEST(KernelParityAdd, ScalarInt8RefusesToGuessItsZeroPoint) {
    ASSERT_NE(nullptr, scalar_add());
    const infr_kernel_desc* row = infr_kernel_find("add", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR,
                                                  INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row);
    const std::int8_t a[1] = {1};
    const std::int8_t b[1] = {2};
    std::int8_t got[1] = {};
    const void* inputs[2] = {a, b};
    void* outputs[1] = {got};

    // No record at all: an integer add without a zero point is a different operation, so the answer
    // is a refusal. Assuming zero would produce a number that looks like a rounding error forever.
    // 完全没有记录：没有零点的整数加法是另一个操作，所以答案是拒绝。假设零点为零会产出一个
    // 看起来永远像舍入误差的数字。
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, row->fn(inputs, outputs, 1, nullptr));
    infr_quant wrong{};
    wrong.kind = INFR_QUANT_PER_CHANNEL;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, row->fn(inputs, outputs, 1, &wrong));
}

TEST(KernelParitySub, ScalarInt8AddsTheZeroPointBack) {
    // `infr_kernel_register_scalar` returns a status, not a pointer; the add tests got away with
    // `ASSERT_NE(nullptr, ...)` because their helper returns the row. Comparing a status to nullptr
    // does not compile, which is the good outcome.
    // `infr_kernel_register_scalar` 返回状态而不是指针；加法那几条用例的辅助函数返回行，所以写法
    // 不同。把状态和 nullptr 比不会编译，这是好结果。
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
    const infr_kernel_desc* row = infr_kernel_find("sub", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR,
                                                  INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row) << "sub/int8/tensor/scalar is not registered";

    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 0.125F;
    quant.zero_point = -4;

    // The value that tells the two spellings apart: with z = -4, `a - b + z` and `a - b - z` differ
    // by 8, so a body that copied `add`'s sign cannot pass this even by accident.
    // 能区分两种写法的那个值：z = -4 时 `a - b + z` 与 `a - b - z` 相差 8，句把加法符号抄过来的
    // 实现没法靠运气通过。
    const std::int8_t a[4] = {10, 3, -128, 127};
    const std::int8_t b[4] = {3, 10, -10, -1};
    std::int8_t got[4] = {};
    std::int8_t want[4] = {};
    for (int i = 0; i < 4; ++i) {
        int difference = static_cast<int>(a[i]) - static_cast<int>(b[i]) + quant.zero_point;
        want[i] = static_cast<std::int8_t>(difference > 127 ? 127
                                                            : (difference < -128 ? -128 : difference));
    }
    const void* inputs[2] = {a, b};
    void* outputs[1] = {got};
    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 4, &quant));
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(want[i], got[i]) << "element " << i;
    }
    EXPECT_EQ(3, got[0]) << "10 - 3 + (-4) must be 3, not 11";
}

TEST(KernelParityCopy, ScalarInt8CopiesBytesNotWords) {
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
    const infr_kernel_desc* row =
        infr_kernel_find("copy", INFR_DTYPE_I8, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row) << "copy/int8/none/scalar is not registered";

    // The bug this catches is the four-byte body with a one-byte count: copying `element_count`
    // bytes and then reading them as int8 must give the same six values back, while the fp32 body
    // would read 24 bytes and walk off the end of the source.
    // 这条抓的是「四字节体配一字节计数」：按字节拷再按 int8 读回来必须还是那六个数，而 fp32 体
    // 会读 24 字节、走出源缓冲区。
    const std::int8_t source[8] = {-128, -1, 0, 1, 99, -99, 127, 5};
    std::int8_t got[8] = {};
    got[6] = 42;
    got[7] = 42;
    const void* inputs[1] = {source};
    void* outputs[1] = {got};
    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 6, nullptr));
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(source[i], got[i]) << "element " << i;
    }
    // Nothing past the count may be touched: a body that copies by words writes all eight bytes.
    // 计数之外一个字节都不许动：按字拷贝的体会把八个字节全写掉。
    EXPECT_EQ(42, got[6]);
    EXPECT_EQ(42, got[7]);
}

TEST(KernelParityMax, ScalarInt8KeepsTheOrdering) {
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
    const infr_kernel_desc* row = infr_kernel_find("max", INFR_DTYPE_I8, INFR_QUANT_NONE,
                                                  INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row) << "max/int8/none/scalar is not registered";

    // The point of this cell for pooling: the byte ordering must be the real-value ordering, and a
    // window's padding must therefore be INT8_MIN. `-128` in the data and a `0` pad would give
    // 0 -- a real value -- instead of the -128 that is actually there.
    // 这一格对池化的意义：字节序必须就是实值序，所以窗口填充必须是 INT8_MIN。数据里的 `-128` 配上
    // 一个 `0` 填充会得到 0（一个真实取值），而不是真正存在的 -128。
    const std::int8_t values[5] = {-128, 7, -3, 127, 0};
    std::int8_t got = 0;
    const void* inputs[1] = {values};
    void* outputs[1] = {&got};
    ASSERT_EQ(INFR_OK, row->fn(inputs, outputs, 5, nullptr));
    EXPECT_EQ(127, got);

    const std::int8_t negatives[3] = {-128, -100, -7};
    got = 0;
    /* `inputs` still pointed at the five-element buffer, so the first version of this case read
     * {-128, 7, -3} and expected -7 -- the fixture was wrong, not the kernel. Repointed here.
     *
     * `inputs` 还指着那五个元素的缓冲，于是本条用例第一版读到的是 {-128, 7, -3} 却期待 -7——错的是
     * 夹具，不是内核。这里重新指向。 */
    const void* negative_inputs[1] = {negatives};
    ASSERT_EQ(INFR_OK, row->fn(negative_inputs, outputs, 3, nullptr));
    EXPECT_EQ(-7, got) << "the max of the negatives is -7, not the first element";
}
