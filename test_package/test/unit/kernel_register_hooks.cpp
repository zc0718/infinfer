// The two registration hooks that no test called: the reverse table and the vendor tier.
//
// 两个没有任何用例调用的注册钩子：反向表与厂商档。
//
// They were the only public functions in `include/` with no GTest (audited 2026-12-08, gaps G-492),
// and the reason is visible in their call sites -- `graph_train` registers the reverse rows for
// itself, so every graph test exercises them *indirectly*, and the vendor hook is a no-op unless a
// vendor tier is compiled in. An indirect exercise is not the same thing as a test: a hook that
// silently registers nothing would keep every graph test green (the training unit would just report
// "no reverse registered"), which is exactly the failure a direct test catches.
//
// 它们是 `include/` 里唯一没有 GTest 的公开函数（2026-12-08 审计，gaps G-492），原因从调用点就能看出来
// ——`graph_train` 为自己注册反向行，所以每个图测试都**间接**走过它们；而厂商钩子在没编入厂商档时是空操作。
// 间接走过不等于被测过：一个什么都不注册的钩子会让每个图测试照样绿（训练单元只会报"没注册反向"），
// 而那正是一条直接用例能抓住的失败。
#include <cstdint>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

namespace {

/* A reverse row the training unit looks up by name once the hook has run. `relu_grad` is the
 * smallest of them and carries no requantisation, so finding it cannot be a coincidence of some
 * other registration.
 *
 * 钩子跑过之后训练单元按名字查的一条反向行。`relu_grad` 是其中最小的、且不带再量化，所以找到它不会是
 * 别的注册带来的巧合。
 */
const infr_kernel_desc* relu_grad_row() {
    return infr_kernel_find("relu_grad", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
}

} // namespace

TEST(KernelRegisterHooks, RegisterGradMakesTheReverseRowsFindable) {
    /* The hook is what the training unit calls before it looks up any reverse body, so the
     * assertion is about the **effect**, not the return code: a hook that returned `INFR_OK` while
     * registering nothing would pass a return-code check and fail here.
     *
     * 训练单元在查任何反向体之前调用的就是这个钩子，所以断言的是**效果**而不是返回码：一个返回
     * `INFR_OK` 却什么都没注册的钩子会通过返回码检查，在这里失败。 */
    EXPECT_EQ(INFR_OK, infr_kernel_register_grad());
    const infr_kernel_desc* body = relu_grad_row();
    ASSERT_NE(nullptr, body) << "the reverse table's rows must be findable after the hook runs";
    EXPECT_NE(nullptr, body->fn) << "a reverse row without a body is a registration that lies";
}

TEST(KernelRegisterHooks, RegisterGradIsIdempotent) {
    /* Called twice -- which the training unit does when two graphs are trained in one process --
     * the table must stay coherent: the second call is a re-registration, not a second copy that
     * shadows the first.
     *
     * 调用两次——一个进程里训练两张图时训练单元就是这样——表必须保持自洽：第二次是重注册，不是一份
     * 遮住第一份的副本。 */
    EXPECT_EQ(INFR_OK, infr_kernel_register_grad());
    const infr_kernel_desc* first = relu_grad_row();
    ASSERT_NE(nullptr, first);
    EXPECT_EQ(INFR_OK, infr_kernel_register_grad());
    const infr_kernel_desc* second = relu_grad_row();
    ASSERT_NE(nullptr, second);
    EXPECT_EQ(first->fn, second->fn) << "the same name must resolve to the same body after a re-run";
}

TEST(KernelRegisterHooks, RegisterVendorIsAValidNoOpWithoutAVendor) {
    /* With no vendor tier compiled in, the hook has nothing to register and must still answer
     * `INFR_OK`: refusing here would make `infr_kernel_init` fail on every build without a vendor,
     * and the consumer would see a broken library rather than an absent backend. The second call
     * proves the same thing `init` relies on -- that running it again is harmless.
     *
     * 没有编入厂商档时，钩子没有东西可注册，但仍必须回答 `INFR_OK`：在这里拒绝会让每个没有厂商的构建
     * 在 `infr_kernel_init` 上失败，于是消费者看到的是一个坏掉的库，而不是一个缺席的后端。第二次调用
     * 证明 `init` 依赖的同一件事——再跑一次是无害的。 */
    EXPECT_EQ(INFR_OK, infr_kernel_register_vendor());
    EXPECT_EQ(INFR_OK, infr_kernel_register_vendor());
}
