// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>

#include <infinfer/runtime/backend.h>
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] The float convolution backend's thread-pool gate: its **shape** is pinned here, its
 * **value** is pinned by the evidence.
 * @brief [zh] float 卷积后端的线程池门限：**形状**在这里钉住，**数值**由证据钉住。
 * @note [en] Why the shape and not the number. The number is evidence and it moves (S3.7: it is
 * device-bound), so asserting `8000000` here would make every remeasurement a test edit -- and the
 * edit would be made by whoever wanted the test green. What must not move is the shape: a total
 * predicate, inclusive at the gate, nothing below it taking the pool. The value is held to the six
 * recorded points by `.github/project/qa/prep/measure_xnnpack_policy.py --check`, and to the measured
 * bracket by the `_Static_assert`s in `src/backend/xnnpack_policy.c`.
 * @note [zh] 为什么钉形状而不是数值。数值是证据、而且会移动（S3.7：它与设备强绑定），所以在这里
 * 断言 `8000000` 会让每次重量都变成改测试——而改测试的人正是希望它变绿的那个人。不能移动的是形状：
 * 判定是全函数、门限处取闭区间、门限以下没有尺寸走池。数值由
 * `.github/project/qa/prep/measure_xnnpack_policy.py --check` 对着六个记录点钉住，并由
 * `src/backend/xnnpack_policy.c` 里的 `_Static_assert` 钉在实测区间内。
 * @note [en] No `main` here on purpose: the recipe copies this file to `ucov_<name>.cpp` and appends
 * the `InitGoogleTest` entry point, so the same tests run inside the suite and on their own under the
 * instrumentation that measures coverage.
 * @note [zh] 故意没有 `main`：配方会把本文件复制成 `ucov_<name>.cpp` 并追加 `InitGoogleTest` 入口，
 * 于是同一批断言既在整套测试里跑，也在带插桩、用于测覆盖率的那种配置里单独跑。
 * @since 0.1.0
 */

TEST(BackendPoolPolicy, TheGateIsAPositiveSize) {
    EXPECT_GT(infr_backend_conv2d_f32_pool_min_macs(), 0U);
}

TEST(BackendPoolPolicy, TheBoundaryIsInclusive) {
    const uint64_t gate = infr_backend_conv2d_f32_pool_min_macs();
    ASSERT_GT(gate, 1U);
    EXPECT_EQ(0, infr_backend_conv2d_f32_use_pool(gate - 1));
    EXPECT_EQ(1, infr_backend_conv2d_f32_use_pool(gate));
    EXPECT_EQ(1, infr_backend_conv2d_f32_use_pool(gate + 1));
}

TEST(BackendPoolPolicy, NothingBelowTheGateTakesThePool) {
    const uint64_t gate = infr_backend_conv2d_f32_pool_min_macs();
    EXPECT_EQ(0, infr_backend_conv2d_f32_use_pool(0));
    EXPECT_EQ(0, infr_backend_conv2d_f32_use_pool(1));
    EXPECT_EQ(0, infr_backend_conv2d_f32_use_pool(gate / 2));
    EXPECT_EQ(0, infr_backend_conv2d_f32_use_pool(gate - 1));
}

TEST(BackendPoolPolicy, EverythingAboveTheGateTakesThePool) {
    const uint64_t gate = infr_backend_conv2d_f32_pool_min_macs();
    EXPECT_EQ(1, infr_backend_conv2d_f32_use_pool(gate));
    EXPECT_EQ(1, infr_backend_conv2d_f32_use_pool(gate * 2));
    EXPECT_EQ(1, infr_backend_conv2d_f32_use_pool(std::numeric_limits<uint64_t>::max()));
}
