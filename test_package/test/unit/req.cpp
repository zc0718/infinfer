/*! @file
 * @brief [en] The test package asserts the one thing only it can: this package's headers and
 * library are reachable from a consumer translation unit.
 * @brief [zh] 测试包只断言一件只有它能断言的事：这个包的头文件与库在一个消费者翻译单元里可达。
 *
 * @note [en] The template's example asserted a helper the template shipped itself (`test_sum` from
 * `cpptest.hpp`). That helper is gone, and an assertion about it would have been an assertion about
 * the template rather than about this package.
 * @note [zh] 模板的样例断言的是模板自带的一个辅助函数（`cpptest.hpp` 的 `test_sum`）。那个函数已
 * 删除，而对它的断言本来也只关于模板、不关于这个包。
 * @since 0.1.0
 */

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

TEST(TestPackage, TheLibraryIsVisibleAndLinks) {
    EXPECT_EQ(INFR_OK, infr_kernel_init());
}

TEST(TestPackage, TensorInitRefusesMissingArguments) {
    infr_tensor tensor{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_tensor_init(&tensor, nullptr, INFR_DTYPE_F32, nullptr));
}
