// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/runtime/backend.h>
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] Minting a policy blob from somebody else's measurement: the rule
 * that places a gate inside a bracket, and the refusals that keep a bad bracket
 * out of the tree.
 * @brief [zh] 用别处量出来的结果铸造策略
 * blob：把门限放进区间的规则，以及把坏区间挡在门外的拒绝。
 * @note [en] Why the rule lives here and the measurement does not. Timing needs
 * a quiet machine, an uninstrumented build and a device whose thread count
 * means something; a library an application links cannot own that. What it can
 * own -- and what must not have a second copy -- is the rule: a gate at half
 * the smallest winner, refusing a bracket narrower than a factor of two,
 * refusing a pool wider than the machine. Those are checked here without any
 * clock, which is the point.
 * @note [zh]
 * 为什么规则在这里而测量不在这里。测量需要安静的机器、无插桩的构建、以及"线程数有意义"
 * 的设备；一个被应用链接的库担不起这些。它能拥有、而且**不能有第二份**的，是规则：门限取最小赢家的
 * 一半、区间窄于 2
 * 倍就拒绝、池比机器宽就拒绝。这些检查一个时钟都不用——这正是要点。
 * @since 0.1.0
 */

namespace {

/* The bracket the compiled default is minted from -- the **8-wide** sweep, which is the width
 * `INFR_POLICY_DEFAULT_WORKERS` caps the pool at (see `xnnpack_policy_points.json`, set
 * `width-8`). Using the real active numbers means `TheGateIsHalfTheSmallestWinner` doubles as a
 * check that the compiled gate is exactly what this function would produce from the recorded
 * evidence -- two implementations of one rule, compared without a clock.
 *
 * 编译默认所铸的那个区间——**8 宽**那次扫描，也就是 `INFR_POLICY_DEFAULT_WORKERS` 封顶的宽度
 * （见 `xnnpack_policy_points.json` 的 `width-8` 集合）。用真实的活动数字，于是
 * `TheGateIsHalfTheSmallestWinner` 同时是一条检查：编译内置门限正是本函数从记录证据里会铸出的
 * 值——同一条规则的两份实现，且不用一个时钟。 */
constexpr uint64_t kMaxLoser = 331776U;
constexpr uint64_t kMinWinner = 2663424U;

std::vector<uint8_t> mint(uint64_t loser, uint64_t winner, uint64_t workers,
                          infr_status *status) {
  std::vector<uint8_t> blob(INFR_BACKEND_POLICY_BLOB_SIZE, 0xAB);
  size_t written = 0;
  *status = infr_backend_policy_mint(loser, winner, workers, blob.data(),
                                     blob.size(), &written);
  EXPECT_EQ(blob.size(), written)
      << "the size is reported even when the call is refused";
  return blob;
}

} // namespace

TEST(BackendPolicyMint, TheBracketThisProjectMeasuredMintsAGateInsideIt) {
  infr_status status = INFR_ERR_UNSUPPORTED;
  const std::vector<uint8_t> blob = mint(kMaxLoser, kMinWinner, 0U, &status);
  ASSERT_EQ(INFR_OK, status);

  infr_backend_policy_reset();
  ASSERT_EQ(INFR_OK, infr_backend_policy_import(blob.data(), blob.size()));
  const uint64_t gate = infr_backend_conv2d_f32_pool_min_macs();
  EXPECT_GT(gate, kMaxLoser)
      << "a gate on or below the largest loser ignores a measurement";
  EXPECT_LT(gate, kMinWinner)
      << "a gate on or above the smallest winner ignores a measurement";
  infr_backend_policy_reset();
}

TEST(BackendPolicyMint, TheGateIsHalfTheSmallestWinner) {
  infr_status status = INFR_ERR_UNSUPPORTED;
  const std::vector<uint8_t> blob = mint(kMaxLoser, kMinWinner, 0U, &status);
  ASSERT_EQ(INFR_OK, status);
  infr_backend_policy_reset();
  ASSERT_EQ(INFR_OK, infr_backend_policy_import(blob.data(), blob.size()));
  EXPECT_EQ(kMinWinner / 2U, infr_backend_conv2d_f32_pool_min_macs());
  infr_backend_policy_reset();
}

TEST(BackendPolicyMint, AnInvertedBracketIsAnArgumentError) {
  infr_status status = INFR_OK;
  (void)mint(kMinWinner, kMaxLoser, 0U, &status);
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, status);
}

TEST(BackendPolicyMint, AZeroLoserIsAnArgumentError) {
  infr_status status = INFR_OK;
  (void)mint(0U, kMinWinner, 0U, &status);
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, status);
}

/* A bracket that is tight is a measurement that cannot place a gate: half the
 * winner would land on or below the loser, and squeezing the gate between two
 * close points would claim a precision the measurement does not have.
 * 窄区间是"放不下门限"的测量：赢家的一半会落到输家身上或以下，而把门限挤进两个相近点之间，等于
 * 声称一个测量本身没有的精度。 */
TEST(BackendPolicyMint, ABracketTighterThanTwoToOneIsRefused) {
  infr_status status = INFR_OK;
  (void)mint(100000U, 150000U, 0U, &status);
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, status);
}

/* Exactly two-to-one is still refused, and the reason is worth spelling out:
 * half of 200k is 100k, which is the loser itself, and `use_pool` is inclusive
 * -- a convolution of exactly that size would then take the pool. That is the
 * one size the measurement says must not. 正好 2:1
 * 也仍然拒绝，理由值得写清楚：200k 的一半是 100k，就是输家本身，而 `use_pool`
 * 取闭区间 ——正好那么大的卷积会走池，而那个尺寸恰恰是测量说"不能走"的。 */
TEST(BackendPolicyMint,
     ExactTwoToOneIsRefusedBecauseTheGateWouldLandOnTheLoser) {
  infr_status status = INFR_OK;
  (void)mint(100000U, 200000U, 0U, &status);
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, status);
}

/* Two above is the first accept: half of 200002 is 100001, one above the loser.
 * The integer division is why the boundary is not exactly 2x -- `2 x loser` and
 * `2 x loser + 1` both floor back onto the loser.
 * 高两个才是第一个能过的：200002 的一半是
 * 100001，比输家高一个。整除正是边界不是正好 2 倍的原因 ——`2×输家` 与
 * `2×输家+1` 都会向下取整回输家身上。 */
TEST(BackendPolicyMint, TwoMacsAboveTwoToOneIsTheFirstBracketThatIsAccepted) {
  infr_status status = INFR_OK;
  (void)mint(100000U, 200001U, 0U, &status);
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, status)
      << "half of 200001 still floors onto the loser";

  status = INFR_ERR_UNSUPPORTED;
  (void)mint(100000U, 200002U, 0U, &status);
  EXPECT_EQ(INFR_OK, status)
      << "half of 200002 is 100001, the first gate strictly above the loser";
}

TEST(BackendPolicyMint, APoolWiderThanTheMachineIsRefused) {
  infr_status status = INFR_OK;
  (void)mint(kMaxLoser, kMinWinner, 1000000U, &status);
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, status)
      << "the same rule import applies: a pool wider than the "
         "machine came from somewhere else";
}

TEST(BackendPolicyMint, ShortCapacityWritesNothingAndStillReportsTheSize) {
  std::vector<uint8_t> short_buffer(INFR_BACKEND_POLICY_BLOB_SIZE - 1U, 0x5A);
  const std::vector<uint8_t> before = short_buffer;
  size_t written = 0;
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_backend_policy_mint(kMaxLoser, kMinWinner, 0U,
                                     short_buffer.data(), short_buffer.size(),
                                     &written));
  EXPECT_EQ(short_buffer, before)
      << "a refused call must not touch the caller's buffer";
  EXPECT_EQ(static_cast<size_t>(INFR_BACKEND_POLICY_BLOB_SIZE), written);
}

TEST(BackendPolicyMint,
     AskingTheSizeWithNoBufferIsAnArgumentErrorButStillAnswers) {
  size_t written = 0;
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_backend_policy_mint(kMaxLoser, kMinWinner, 0U, nullptr, 0U,
                                     &written));
  EXPECT_EQ(static_cast<size_t>(INFR_BACKEND_POLICY_BLOB_SIZE), written);
}
