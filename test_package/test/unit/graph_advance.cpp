// Conan::ImportStart
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file graph_advance.cpp
 *
 * @brief [en] `infr_graph_advance(graph, n)` is a **driver**: `n` repeats of
 * `infr_graph_forward`, same order, same dispatch, and the first failure is the
 * answer.
 * @brief [zh] `infr_graph_advance(graph, n)` 是个**驱动**：`n` 次重复
 * `infr_graph_forward`，顺序相同、派发相同，而第一次失败就是答案。
 * @note [en] What the equality case is buying: a driver is only worth having if
 * it is **nothing but** a loop. The risk it hides is a "small improvement" made
 * while writing it -- skipping a pass, re-ordering nodes, caching a slot between
 * passes -- and none of those would show up in a test that only checked the
 * final numbers of one graph. So the same graph is built twice, once driven and
 * once hand-looped, and the comparison is over **every slot byte** plus the
 * number of kernel calls each path made.
 * @note [zh] 相等用例买到什么：驱动只有在**只是**一个循环时才值得存在。它藏着的风险是写它时顺手
 *          做的一点"小改进"——少跑一遍、重排节点、在两次之间缓存某个槽——而这些都不会在"只看一张
 *          图的最终数字"的测试里现身。所以同一张图建两次，一次被驱动、一次手工循环，比较的是
 *          **每个槽的每个字节**，外加两条路各自的内核调用次数。
 * @note [en] Counting is done through shims registered at `INFR_TIER_AUTOVEC`
 * (no build ships that tier), so "24 passes" is observable instead of inferred.
 * The pass count is the only thing separating the two paths, so if the driver
 * ever stopped early, the shims would say so even if the math happened to
 * land on the same numbers.
 * @note [zh] 计数用登记在 `INFR_TIER_AUTOVEC` 的 shim（没有构建产出这一档），于是"24 遍"是**看得见**
 *          的而不是推出来的。两条路唯一的差别就是遍数，所以驱动若提前停下，即使数学上恰好落到同一
 *          组数字，shim 也会说出来。
 * @since 0.1.0
 */

namespace {

/* Every slot is [1]: one float, so a mismatch cannot hide inside a row.
 *
 * 每个槽都是 [1]：一个 float，于是不一致没有地方可藏。 */
constexpr uint32_t kSlotCount = 3U;
uint32_t g_add_calls = 0U;
uint32_t g_mul_calls = 0U;

infr_status counting_add(const void* const* inputs, void* const* outputs, const std::uint32_t len,
                         const infr_quant* quant) {
    ++g_add_calls;
    const infr_kernel_desc* row = infr_kernel_find("add", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    if (row == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    return row->fn(inputs, outputs, len, quant);
}

infr_status counting_mul(const void* const* inputs, void* const* outputs, const std::uint32_t len,
                         const infr_quant* quant) {
    ++g_mul_calls;
    const infr_kernel_desc* row = infr_kernel_find("mul", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    if (row == nullptr) {
        return INFR_ERR_UNSUPPORTED;
    }
    return row->fn(inputs, outputs, len, quant);
}

/* `graph_call_count.cpp` may already own the AUTOVEC tier in a single-process run
 * of the whole binary; skip rather than fail, because "another case holds the
 * instrumentation" is not a defect of this code.
 *
 * 整二进制单进程运行时，`graph_call_count.cpp` 可能已经占着 AUTOVEC 档；跳过而不是失败，因为
 * "另一个用例拿着仪器"不是本代码的缺陷。 */
bool register_counting_rows() {
    static const infr_kernel_desc rows[] = {
        {.name = "add",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_AUTOVEC,
         .fn = counting_add},
        {.name = "mul",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_AUTOVEC,
         .fn = counting_mul},
    };
    for (const infr_kernel_desc& row : rows) {
        if (infr_kernel_find(row.name, row.dtype, row.quant, INFR_TIER_AUTOVEC) != nullptr) {
            return false;
        }
        if (infr_kernel_register(&row) != INFR_OK) {
            return false;
        }
    }
    return true;
}

/* One graph: `p = add(x, x)`, `y = mul(p, x)`. Two kernels per pass, so a pass
 * count is unambiguous, and the second node reads the first one's output, so a
 * driver that re-ordered or skipped work would change `y`.
 *
 * 一张图：`p = add(x, x)`、`y = mul(p, x)`。每遍两个内核，遍数不会有歧义；第二个节点读第一个的
 * 输出，于是重排或跳步的驱动会把 `y` 改掉。 */
struct Harness {
    std::vector<std::uint8_t> storage = std::vector<std::uint8_t>(8192U, 0U);
    infr_workspace workspace{};
    infr_graph_slot slots[kSlotCount]{};
    infr_shape shape{};
    std::uint32_t add_inputs[2] = {0U, 0U};
    std::uint32_t add_outputs[1] = {1U};
    std::uint32_t mul_inputs[2] = {1U, 0U};
    std::uint32_t mul_outputs[1] = {2U};
    infr_graph_node nodes[2]{};
    infr_graph graph{};

    bool build() {
        const std::uint32_t dims[1] = {1U};
        if (infr_shape_init(&shape, 1U, dims) != INFR_OK) {
            return false;
        }
        for (auto& slot : slots) {
            slot.elem_count = 1U;
            slot.shape = shape;
        }
        nodes[0].op = "add";
        nodes[0].inputs = add_inputs;
        nodes[0].input_count = 2U;
        nodes[0].outputs = add_outputs;
        nodes[0].output_count = 1U;
        nodes[1].op = "mul";
        nodes[1].inputs = mul_inputs;
        nodes[1].input_count = 2U;
        nodes[1].outputs = mul_outputs;
        nodes[1].output_count = 1U;
        if (infr_workspace_init(&workspace, storage.data(), storage.size()) != INFR_OK) {
            return false;
        }
        if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots, kSlotCount, nodes, 2U, &workspace, nullptr, nullptr) !=
            INFR_OK) {
            return false;
        }
        *static_cast<float*>(infr_graph_slot_data(&graph, 0U)) = 2.0F;
        return true;
    }

    float slot(std::uint32_t id) const { return *static_cast<const float*>(infr_graph_slot_data(&graph, id)); }
};

std::vector<std::uint8_t> slot_bytes(const Harness& harness) {
    std::vector<std::uint8_t> out;
    for (std::uint32_t slot = 0U; slot < kSlotCount; ++slot) {
        const auto* bytes = static_cast<const std::uint8_t*>(infr_graph_slot_data(&harness.graph, slot));
        out.insert(out.end(), bytes, bytes + sizeof(float));
    }
    return out;
}

} // namespace

TEST(GraphAdvance, TwentyFourAdvanceCallsEqualTwentyFourForwards) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
    if (!register_counting_rows()) {
        GTEST_SKIP() << "INFR_TIER_AUTOVEC is already instrumented by another case in this process";
    }
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_AUTOVEC));

    /* A vendor add/mul row is preferred over every non-scalar tier, so when the
     * vendor is compiled in the AUTOVEC counting shims are unreachable for these
     * cells. Keep the driver comparison and the byte-for-byte result; the
     * vendor-shadowed build asserts the shims stay silent instead of demanding a
     * count that the product path deliberately bypasses.
     *
     * 厂商 add/mul 行优先于所有非 scalar 档，所以编进厂商后端时这两个格的 AUTOVEC
     * 计数 shim 不可达。保留驱动比较与逐字节结果；厂商遮蔽的构建断言 shim 保持沉默，
     * 而不是要求产品路径故意绕过的计数。 */
    const bool vendor_shadows_add_mul =
        infr_kernel_has("add", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_VENDOR) != 0 &&
        infr_kernel_has("mul", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_VENDOR) != 0;

    Harness driven;
    ASSERT_TRUE(driven.build());
    g_add_calls = 0U;
    g_mul_calls = 0U;
    ASSERT_EQ(INFR_OK, infr_graph_advance(&driven.graph, 24U));
    const std::uint32_t driven_add = g_add_calls;
    const std::uint32_t driven_mul = g_mul_calls;

    Harness hand_looped;
    ASSERT_TRUE(hand_looped.build());
    g_add_calls = 0U;
    g_mul_calls = 0U;
    for (std::uint32_t token = 0U; token < 24U; ++token) {
        ASSERT_EQ(INFR_OK, infr_graph_forward(&hand_looped.graph));
    }
    const std::uint32_t hand_add = g_add_calls;
    const std::uint32_t hand_mul = g_mul_calls;

    /* Both counts have to be 24 -- `add` twice per pass would mean a pass ran twice,
     * and anything under 24 means the driver stopped early. A vendor-shadowed
     * build has no counting shim on this path at all, so its counterpart assertion
     * is that the fallback was not called and both paths agree.
     *
     * 两个计数都必须是 24——每遍两次 `add` 意味着某遍跑了两回，而少于 24 意味着驱动提前停了。
     * 厂商遮蔽的构建这条路上没有计数 shim，对应断言是回落内核没被调用且两条路一致。 */
    if (vendor_shadows_add_mul) {
      EXPECT_EQ(0U, driven_add + driven_mul)
          << "the vendor row owns add/mul and bypasses the AUTOVEC counting shims";
    } else {
      EXPECT_EQ(24U, driven_add);
      EXPECT_EQ(24U, driven_mul);
    }
    EXPECT_EQ(hand_add, driven_add) << "the driver must make exactly the calls a hand loop makes";
    EXPECT_EQ(hand_mul, driven_mul);

    /* And the numbers, byte for byte over every slot: `y = (x + x) * x` with x = 2
     * is 8. A driver that had re-ordered the two nodes would still call each kernel
     * 24 times and still pass the counts above, which is why the comparison here is
     * over the slots as well.
     *
     * 然后是数字，逐槽逐字节：x = 2 时 `y = (x + x) * x = 8`。把两个节点重排的驱动仍然会各调
     * 24 次、仍然过得了上面的计数，这就是这里还要逐槽比较的原因。 */
    EXPECT_FLOAT_EQ(8.0F, driven.slot(2U));
    EXPECT_EQ(slot_bytes(hand_looped), slot_bytes(driven));
}

TEST(GraphAdvance, ZeroTokensTouchesNothing) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_register_scalar());
    if (!register_counting_rows()) {
        GTEST_SKIP() << "INFR_TIER_AUTOVEC is already instrumented by another case in this process";
    }
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_AUTOVEC));

    Harness harness;
    ASSERT_TRUE(harness.build());
    const std::vector<std::uint8_t> before = slot_bytes(harness);
    g_add_calls = 0U;
    g_mul_calls = 0U;
    EXPECT_EQ(INFR_OK, infr_graph_advance(&harness.graph, 0U));

    /* Not one kernel call, and not one byte changed: `0` is a no-op, and "no-op"
     * has to include not paying for an empty pass.
     *
     * 一次内核调用也没有、一个字节也没变：`0` 是空操作，而"空操作"必须包括不付一次空跑的代价。 */
    EXPECT_EQ(0U, g_add_calls);
    EXPECT_EQ(0U, g_mul_calls);
    EXPECT_EQ(before, slot_bytes(harness));
}

TEST(GraphAdvance, ANullGraphIsRefused) {
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_advance(nullptr, 5U));
    /* Zero is not an excuse to skip the check: the argument is validated before
     * the loop, so a caller passing neither gets the same named refusal.
     *
     * 零也不是跳过检查的借口：参数在循环之前校验，所以两样都没给的调用方拿到同一个具名拒绝。 */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_graph_advance(nullptr, 0U));
}
