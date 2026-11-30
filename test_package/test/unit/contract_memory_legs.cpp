// The retain and persist legs: what makes them different from `workspace` is lifetime, and lifetime
// is exactly what these cases pin.
//
// 保留腿与持久腿：它们与 `workspace` 的差别是**生命周期**，而这两组用例钉的就是生命周期。
//
// The three legs share one allocator, so the arithmetic is already covered by
// `contract_workspace_{bounds,guards,rewind}.cpp`. What is not covered there, and is the whole
// reason these two types exist:
//
//   * a retain region goes back to zero between passes, and reserving the same sizes must land on
//     the same addresses -- otherwise a plan computed once is a plan that drifts;
//   * a persist region stops being an allocator once sealed, because every address it handed out
//     has to stay valid for the life of the session.
//
// 三条腿共用一个分配器，所以算术已被 `contract_workspace_{bounds,guards,rewind}.cpp` 覆盖。那里
// 没覆盖、而这两个类型存在的全部理由只有两条：
//   * 保留区在两次 pass 之间归零，而同样大小再保留一次必须落在**同样的地址**上——否则"算过一次
//     的布局"是一份会漂的布局；
//   * 持久区一旦封存就不再是分配器，因为它发出的每个地址都必须在整个会话里有效。
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>

namespace {

// One aligned buffer for both legs; 256 bytes is enough for the sizes below and keeps the numbers
// in the assertions readable.
//
// 两条腿共用一个对齐缓冲；256 字节足够下面这些大小，也让断言里的数字好读。
constexpr size_t kCapacity = 256;

} // namespace

TEST(ContractActivationRegion, ReuseAfterResetIsDeterministic) {
    alignas(8) uint8_t storage[kCapacity] = {};
    infr_activation_region region{};
    ASSERT_EQ(INFR_OK, infr_activation_init(&region, storage, kCapacity));
    EXPECT_EQ(0U, infr_activation_used(&region));

    // A pass's worth of reservations: two planes and a scratch block, the shape a three-layer MLP
    // leaves behind when the graph keeps its inputs and the widest hidden layer.
    //
    // 一次 pass 的保留：两块平面加一块临时区——三层 MLP 在"保留输入与最宽隐层"时留下的形状。
    void *input = nullptr;
    void *hidden = nullptr;
    void *scratch = nullptr;
    ASSERT_EQ(INFR_OK, infr_activation_alloc(&region, 64U, 8U, &input));
    ASSERT_EQ(INFR_OK, infr_activation_alloc(&region, 128U, 8U, &hidden));
    const size_t after_planes = infr_activation_used(&region);
    ASSERT_EQ(INFR_OK, infr_activation_alloc(&region, 32U, 8U, &scratch));
    EXPECT_EQ(224U, infr_activation_used(&region));

    // The next pass asks for the same sizes and must get the same addresses: a layout computed once
    // (and reported once) is only true if the allocator is deterministic across resets.
    //
    // 下一次 pass 要同样的大小，必须拿到同样的地址：一份算过一次（也只报过一次）的布局，只有在
    // 分配器跨重置确定时才是真的。
    ASSERT_EQ(INFR_OK, infr_activation_reset(&region));
    EXPECT_EQ(0U, infr_activation_used(&region));
    void *input2 = nullptr;
    void *hidden2 = nullptr;
    void *scratch2 = nullptr;
    ASSERT_EQ(INFR_OK, infr_activation_alloc(&region, 64U, 8U, &input2));
    ASSERT_EQ(INFR_OK, infr_activation_alloc(&region, 128U, 8U, &hidden2));
    ASSERT_EQ(INFR_OK, infr_activation_alloc(&region, 32U, 8U, &scratch2));
    EXPECT_EQ(input, input2);
    EXPECT_EQ(hidden, hidden2);
    EXPECT_EQ(scratch, scratch2);

    // Exhaustion is a return code, not a crash. 224 bytes are in use and 256 are available, so the
    // last 32 fit exactly and one more byte does not -- and the refused request must leave the
    // cursor alone, or the next pass would start at a different address.
    //
    // 耗尽是一个返回码，不是一次崩溃。已用 224、可用 256，所以最后 32 字节正好放下、再多一个就不
    // 行——而被拒绝的请求不得移动游标，否则下一次 pass 会从另一个地址开始。
    void *tail = nullptr;
    ASSERT_EQ(INFR_OK, infr_activation_alloc(&region, 32U, 8U, &tail));
    EXPECT_EQ(256U, infr_activation_used(&region));
    void *overflow = nullptr;
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_activation_alloc(&region, 1U, 8U, &overflow));
    EXPECT_EQ(256U, infr_activation_used(&region)) << "a refused request must not move the cursor";

    // And the region refuses the two argument shapes that have no meaning.
    //
    // 以及两种没有意义的参数形状会被拒绝。
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_activation_alloc(nullptr, 8U, 8U, &overflow));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_activation_alloc(&region, 8U, 3U, &overflow));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_activation_reset(nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_activation_init(nullptr, storage, kCapacity));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_activation_init(&region, nullptr, 8U));
}

TEST(ContractStateRegion, SealedRegionStopsBeingAnAllocator) {
    alignas(8) uint8_t storage[kCapacity] = {};
    infr_state_region region{};
    ASSERT_EQ(INFR_OK, infr_state_init(&region, storage, kCapacity));
    EXPECT_EQ(0U, infr_state_used(&region));

    // Setup: one parameter block and one momentum block -- the pair `STEP` needs to persist.
    //
    // 建立阶段：一块参数、一块动量——`STEP` 需要持久保存的那一对。
    void *params = nullptr;
    void *momentum = nullptr;
    ASSERT_EQ(INFR_OK, infr_state_alloc(&region, 96U, 8U, &params));
    ASSERT_EQ(INFR_OK, infr_state_alloc(&region, 96U, 8U, &momentum));
    EXPECT_EQ(192U, infr_state_used(&region));

    ASSERT_EQ(INFR_OK, infr_state_seal(&region));

    // After the seal the two addresses are the whole contract: nothing may allocate again, because
    // a new reservation would move the cursor and a caller that cached `params` would then be
    // writing into a block somebody else owns.
    //
    // 封存之后那两枚地址就是全部契约：不许再分配，因为新的保留会移动游标，而缓存过 `params` 的
    // 调用方此后写的就是别人拥有的块。
    void *late = nullptr;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_state_alloc(&region, 8U, 8U, &late));
    EXPECT_EQ(192U, infr_state_used(&region)) << "a refused allocation must not move the cursor";
    EXPECT_NE(params, momentum);

    // Sealing twice states the same invariant twice; it is not an error, and it must not fail.
    //
    // 重复封存声明的是同一个不变量；它不是错误，也不该失败。
    EXPECT_EQ(INFR_OK, infr_state_seal(&region));

    // `init` is the only way back to the unsealed phase, which is what makes "the session owns
    // these bytes" checkable rather than a convention.
    //
    // `init` 是回到未封存阶段的唯一入口，这正是"这些字节归会话所有"可检、而不是约定的原因。
    ASSERT_EQ(INFR_OK, infr_state_init(&region, storage, kCapacity));
    EXPECT_EQ(0U, infr_state_used(&region));

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_state_alloc(nullptr, 8U, 8U, &late));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_state_seal(nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_state_init(&region, nullptr, 8U));
}
