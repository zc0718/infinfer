// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_contract
 * @file
 * @brief [en] Tier selection: the policy decides, and a missing cell falls back
 * instead of failing.
 * @brief [zh] 档位选择：策略说了算，缺格时回退而不是失败。
 * @note [en] Before this, the composed operators named `INFR_TIER_SCALAR` at
 * seven call sites, so every hand-written vector body was unreachable from the
 * shipping path (gaps G-122). The cases below pin the two properties that make
 * the single decision point safe: the policy is what picks, and a cell the
 * policy's tier does not carry still resolves.
 * @note [zh] 在此之前，组合算子在七处调用点写死
 * `INFR_TIER_SCALAR`，于是所有手写向量体在出货 路径上都不可达（gaps
 * G-122）。下面这些用例钉住「单一决策点」得以安全的两条性质：
 *            由策略决定档位；策略档没有的格仍然能解析出行。
 * @since 0.1.0
 */

namespace {

/* What this build's default is, computed here from the same guards the tier
 * bodies use rather than asked of the library -- a check that asks the code
 * under test what to expect proves nothing.
 *
 * 这个构建的默认值在这里按各档内核体自己的守卫算出来，而不是问库——让被测代码告诉
 * 自己该期望什么，什么也证不了。 */
infr_tier expected_platform_tier() {
#if defined(__SSE2__)
    return INFR_TIER_X86;
#elif defined(__ARM_NEON)
    return INFR_TIER_ARM_NEON;
#elif defined(__ARM_FEATURE_DSP)
    return INFR_TIER_ARM_M;
#elif defined(__riscv_vector)
    return INFR_TIER_RVV;
#else
    return INFR_TIER_SCALAR;
#endif
}

/* The registry and the policy are process-wide, so each case saves the policy it
 * found and puts it back: an explicit choice outranks the platform default, which
 * means `init` cannot be used as a reset.
 *
 * 注册表与策略是进程级的，所以每个用例先记下进场时的策略、退出时恢复：显式选择优先于
 * 平台默认，也就意味着 `init` 不能当重置用。
 *
 * `init` 之外还要**显式**把策略设成平台档，因为「显式调用」本身是链上的一环（钉住参考
 * 实现时厂商行不参与）。不这么做，本文件的结果就取决于哪个用例先跑：恢复的是**值**，而
 * 「被显式设过」这个事实一旦成立就不再归零。
 *
 * Beyond `init` the platform tier is set *explicitly*, because the explicit call is itself
 * part of the chain (a pinned reference keeps the vendor rows out). Without it this file's
 * results depend on which case ran first: the value is restored, but "was set explicitly"
 * is a fact that never goes back. */
class KernelDispatch : public ::testing::Test {
protected:
    void SetUp() override {
        EXPECT_EQ(INFR_OK, infr_kernel_init());
        saved_ = infr_kernel_tier();
        ASSERT_EQ(INFR_OK, infr_kernel_set_tier(expected_platform_tier()));
    }
    void TearDown() override { EXPECT_EQ(INFR_OK, infr_kernel_set_tier(saved_)); }

    infr_tier saved_ = INFR_TIER_SCALAR;
};

TEST_F(KernelDispatch, InitPrefersTheVendorRowAndOtherwiseThisBuildsPlatformTier) {
    const infr_kernel_desc* row = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, row);
    /* Vendor first is the shipping chain (ADR-S4): the vendor tier is the only one whose rows
     * can be absent in an otherwise complete build, and `platform_tier()` never returns it, so
     * without that step a registered vendor row is dead code on the shipping path.
     *
     * 厂商档排在最前是出货链（ADR-S4）：它是唯一「构建完整但行可以缺席」的档，而
     * `platform_tier()` 从不返回它；没有这一步，登记好的厂商行在出货路径上就是死代码。 */
    const infr_tier expected = infr_kernel_has("fc", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_VENDOR)
                                   ? INFR_TIER_VENDOR
                                   : expected_platform_tier();
    EXPECT_EQ(expected, row->tier) << "fc/fp32 resolved to the wrong tier";
}

TEST_F(KernelDispatch, ThePolicyIsWhatPicksTheTier) {
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
    const infr_kernel_desc* reference = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, reference);
    EXPECT_EQ(INFR_TIER_SCALAR, reference->tier);

    /* The platform tier, when this build has one, must come back through the
   * same call once the policy says so. Skipped rather than faked on a build
   * whose only tier is the reference.
   *
   * 本构建有平台档时，策略一改，同一次调用就必须返回它。只有参考档的构建上跳过，
   * 而不是假装通过。 */
    const infr_tier platform = expected_platform_tier();
    if (platform == INFR_TIER_SCALAR) {
        GTEST_SKIP() << "this build carries no vector tier, so there is no second "
                        "policy to test";
    }
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(platform));
    const infr_kernel_desc* preferred = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, preferred);
    EXPECT_EQ(platform, preferred->tier);
}

TEST_F(KernelDispatch, ACellTheTierDoesNotCarryResolvesToTheReference) {
    /* `dwconv3x3` is the load-bearing case and not a made-up one: the matrix has it
   * `done` on scalar and `na` on every vector tier, so a depthwise convolution
   * resolves `dwconv3x3` to the reference while neighbouring cells resolve to the
   * platform tier. (`requant` used to serve as this example until the NEON row
   * was implemented; a test that names a cell the platform now carries checks the
   * opposite of what it claims.) If this fell back to NULL instead, every image
   * would stop with INFR_ERR_NOT_IMPLEMENTED the moment the policy stopped being
   * scalar.
   *
   * `dwconv3x3` 是真正承重的例子，不是编的：矩阵里它在 scalar 上是 `done`、在所有
   * 向量档上是 `na`，所以深度卷积会把 `dwconv3x3` 解析到参考档，而相邻的格子解析到
   * 平台档。（`requant` 曾经充当这个例子，直到 NEON 行落地；点名平台已经携带的格子
   * 检查的是相反的结论。）若这里退成 NULL，那么策略一旦不是 scalar，每张图都会以
   * INFR_ERR_NOT_IMPLEMENTED 停下。 */
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(expected_platform_tier()));
    const infr_kernel_desc* row = infr_kernel_find_best("dwconv3x3", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, row) << "the fallback chain must end at the reference, not at NULL";
    EXPECT_EQ(INFR_TIER_SCALAR, row->tier);
}

TEST_F(KernelDispatch, ATierThisBuildNeverRegistersFallsBackPerCell) {
    /* `INFR_TIER_AUTOVEC` is declared by the contract and produced by no build, so asking for
     * it must degrade to the reference for every cell rather than failing. (This used to ask for
     * `INFR_TIER_VENDOR` and say "registered by nothing yet" -- true until a vendor backend
     * registered `add`/`mul` there. A fallback test has to name a tier that stays empty.)
     *
     * `INFR_TIER_AUTOVEC` 在契约里存在、但没有任何构建会产出，所以请求它必须逐格退到参考
     * 实现，而不是失败。（这里原本请求 `INFR_TIER_VENDOR`，理由写着"还没有人登记"——在厂商
     * 后端把 `add`/`mul` 登记进去之前是真的。回退测试必须点名一个**永远空着**的档。） */
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_AUTOVEC));
    struct Cell {
        const char* name;
        infr_dtype dtype;
        infr_quant_kind quant;
    };
    const Cell cells[] = {
        {"fc", INFR_DTYPE_F32, INFR_QUANT_NONE},
        {"add", INFR_DTYPE_F32, INFR_QUANT_NONE},
        {"sum", INFR_DTYPE_F32, INFR_QUANT_NONE},
        {"max", INFR_DTYPE_F32, INFR_QUANT_NONE},
        {"scale", INFR_DTYPE_F32, INFR_QUANT_NONE},
        {"dot", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR},
        {"requant", INFR_DTYPE_I32, INFR_QUANT_PER_TENSOR},
    };
    for (const Cell& cell : cells) {
        const infr_kernel_desc* row = infr_kernel_find_best(cell.name, cell.dtype, cell.quant);
        ASSERT_NE(nullptr, row) << cell.name << " lost its reference row";
        /* The chain ends at the reference only when the vendor tier has nothing for the cell:
         * `add`/`mul` are exactly the two cells CMSIS-NN registers, so on an ARM build the
         * right answer for those is the vendor row, not the reference.
         *
         * 只有当厂商档对这一格什么都没有时，链才落到参考实现：`add`/`mul` 恰好是
         * CMSIS-NN 登记的那两格，所以在 ARM 构建上它们的正确答案是厂商行，不是参考。 */
        const infr_tier expected = infr_kernel_has(cell.name, cell.dtype, cell.quant, INFR_TIER_VENDOR)
                                       ? INFR_TIER_VENDOR
                                       : INFR_TIER_SCALAR;
        EXPECT_EQ(expected, row->tier) << cell.name << " took the wrong step in the chain";
    }
}

/* The vendor step needs a row that exists **in this build** at the vendor tier, and CI hosts
 * have none (CMSIS-NN is the only vendor backend and it is ARM-only). Registering one here is
 * the honest way to reach that branch: the registry is public API, and the name is a probe no
 * model asks for, so it cannot flatter a real cell's coverage.
 *
 * 厂商一步需要一行「**在本构建**的厂商档上存在」的行，而 CI 宿主没有（唯一的厂商后端是
 * ARM 专用的 CMSIS-NN）。在这里登记一行才是能走到那个分支的诚实办法：注册表是公开
 * API，而这个名字是没有模型会去要的探针，因此它不可能给任何真实格的覆盖率贴金。 */
const char* const kVendorProbeCell = "dispatch_probe";

infr_kernel_fn reference_body() {
    const infr_kernel_desc* reference =
        infr_kernel_find("fc", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    return reference == nullptr ? nullptr : reference->fn;
}

void register_vendor_probe() {
    ASSERT_NE(nullptr, reference_body()) << "the reference body is missing, so there is no probe";
    const infr_kernel_desc probe = {kVendorProbeCell, INFR_DTYPE_F32, INFR_QUANT_NONE,
                                    INFR_TIER_VENDOR, reference_body()};
    /* Re-registration with the same body is idempotent by contract, so this is safe even if the
     * case is re-run in the same process.
     *
     * 同一实现体的重复登记按契约是幂等的，所以同一进程里再跑一次也安全。 */
    ASSERT_EQ(INFR_OK, infr_kernel_register(&probe));
}

TEST_F(KernelDispatch, TheChainStartsAtTheVendorRowWhenTheBuildCarriesTheCell) {
    register_vendor_probe();
    const infr_kernel_desc* row =
        infr_kernel_find_best(kVendorProbeCell, INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, row) << "a vendor-only cell disappeared from the chain";
    EXPECT_EQ(INFR_TIER_VENDOR, row->tier);
}

TEST_F(KernelDispatch, AReferencePinMakesAVendorOnlyCellAbsentRatherThanVendor) {
    register_vendor_probe();
    /* The pin has to be the *call*, not the value: a part whose default tier is scalar (Cortex-M3
     * has no DSP extension) must still reach the vendor rows. So this case pins it explicitly and
     * then expects the vendor-only cell to be gone -- `set_tier(SCALAR)` means "reference only".
     *
     * 钉的必须是**调用**而不是值：默认档就是 scalar 的片子（Cortex-M3 没有 DSP 扩展）必须
     * 照样走到厂商行。所以这里显式钉住，然后要求那个只有厂商实现的行**消失**——
     * `set_tier(SCALAR)` 的意思是「只要参考实现」。 */
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
    EXPECT_EQ(nullptr, infr_kernel_find_best(kVendorProbeCell, INFR_DTYPE_F32, INFR_QUANT_NONE))
        << "the reference pin let a vendor-only cell through, which would change KAT goldens";
}

TEST_F(KernelDispatch, HasReportsTheBinariesRowsAndTreatsABadNameAsAbsent) {
    register_vendor_probe();
    EXPECT_EQ(1, infr_kernel_has(kVendorProbeCell, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_VENDOR));
    EXPECT_EQ(0, infr_kernel_has(kVendorProbeCell, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR))
        << "the probe has no reference body, so its reference cell must read as absent";
    EXPECT_EQ(0, infr_kernel_has("nosuchkernel", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR));
    EXPECT_EQ(0, infr_kernel_has(nullptr, INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR));
}

TEST_F(KernelDispatch, RefusesATierOutsideTheEnum) {
    const infr_kernel_desc* before = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, before);
    const infr_tier policy_before = before->tier;

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kernel_set_tier(static_cast<infr_tier>(7)));
    const infr_kernel_desc* after = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, after);
    EXPECT_EQ(policy_before, after->tier) << "a rejected policy must not take effect";
}

TEST_F(KernelDispatch, AnAbsentKernelIsNullAndNotAReferenceRow) {
    EXPECT_EQ(nullptr, infr_kernel_find_best("nosuchkernel", INFR_DTYPE_F32, INFR_QUANT_NONE));
    EXPECT_EQ(nullptr, infr_kernel_find_best(nullptr, INFR_DTYPE_F32, INFR_QUANT_NONE));
}

TEST_F(KernelDispatch, InitIsIdempotent) {
    const infr_tier before = infr_kernel_tier();
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    EXPECT_EQ(INFR_OK, infr_kernel_init());
    EXPECT_EQ(before, infr_kernel_tier()) << "init must not change a settled policy";
}

TEST_F(KernelDispatch, AnExplicitPolicySurvivesInit) {
    /* This is the property the KAT images rely on: they pin the reference tier
     * and then call an operator that registers on every entry.
     *
     * 这是 KAT 镜像依赖的性质：它们钉住参考档，然后去调一个每次入口都会注册的算子。 */
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    EXPECT_EQ(INFR_TIER_SCALAR, infr_kernel_tier()) << "init overrode an explicit choice";
    const infr_kernel_desc* row = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    ASSERT_NE(nullptr, row);
    EXPECT_EQ(INFR_TIER_SCALAR, row->tier);
}

} // namespace
