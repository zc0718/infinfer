// Conan::ImportStart
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file workspace_layout_hash.cpp
 *
 * @brief [en] `infr_workspace_layout_hash`: one comparable number per
 * reusable-layout decision, and the properties that make it useful -- order
 * sensitivity above all.
 * @brief [zh]
 * `infr_workspace_layout_hash`：一次复用布局决策一个可比对的数字，以及让它有用的那些
 *            性质——首先是顺序敏感。
 * @note [en] A budget test that compares **totals** cannot see a layout change:
 * the same bytes in a different order, or the same size under a different
 * alignment, is a different decision with the same sum. That is the defect this
 * function exists for (PLAN-IE-ABSORB A4; gaps G-681).
 * @note [zh]
 * 只比**总数**的预算测试看不见布局变化：同样的字节换了顺序、或同样的尺寸换了对齐，是
 *            总数相同而决策不同的两件事。这正是本函数存在的缺陷（PLAN-IE-ABSORB
 * A4；gaps G-681）。
 * @note [en] The expected values are recomputed here from the documented rule
 * (FNV-1a 32, each `uint32_t` fed little-endian, size then alignment per
 * reservation), so the test pins the **specification** and not merely
 * self-consistency: a reader that swapped the fields or the byte order would
 * still be deterministic and would fail here.
 * @note [zh] 期望值在这里按文档规则重算（FNV-1a 32、每个 `uint32_t`
 * 按小端喂入、每个保留区先大小
 *            后对齐），所以用例钉住的是**规格**而不只是自洽：把字段或字节序换掉的实现仍然确定，
 *            但会在这里失败。
 * @since 0.1.0
 */

namespace {

/* The specification, written a second time and on purpose: FNV-1a 32 over
 * little-endian bytes of (size, alignment) per slot, in order.
 *
 * 规格的第二次拼写，刻意的：按顺序对每个槽的（大小，对齐）的小端字节做 FNV-1a
 * 32。 */
std::uint32_t expected_hash(const std::vector<std::uint32_t> &sizes,
                            const std::vector<std::uint32_t> &alignments) {
  std::uint32_t hash = 2166136261U;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    for (const std::uint32_t value : {sizes[i], alignments[i]}) {
      for (std::uint32_t byte = 0U; byte < 4U; ++byte) {
        hash ^= (value >> (byte * 8U)) & 0xFFU;
        hash *= 16777619U;
      }
    }
  }
  return hash;
}

std::uint32_t hash_of(const std::vector<std::uint32_t> &sizes,
                      const std::vector<std::uint32_t> &alignments) {
  return infr_workspace_layout_hash(sizes.data(), alignments.data(),
                                    static_cast<std::uint32_t>(sizes.size()));
}

} // namespace

TEST(WorkspaceLayoutHash, MatchesTheSpecificationForSeveralLayouts) {
  const std::vector<std::vector<std::uint32_t>> size_sets = {
      {}, {16U}, {16U, 32U, 64U}, {9U, 64U, 192U, 128U}, {1U, 2U, 3U, 4U, 5U},
  };
  const std::vector<std::vector<std::uint32_t>> align_sets = {
      {}, {8U}, {8U, 8U, 8U}, {1U, 4U, 4U, 4U}, {1U, 2U, 4U, 8U, 16U},
  };
  for (std::size_t i = 0; i < size_sets.size(); ++i) {
    EXPECT_EQ(expected_hash(size_sets[i], align_sets[i]),
              hash_of(size_sets[i], align_sets[i]))
        << "layout " << i;
  }
}

TEST(WorkspaceLayoutHash, SwappingTwoReservationsChangesTheNumber) {
  /* The plan's case: same total bytes, different structure. If this passed, the
   * hash would be a byte counter with extra steps.
   *
   * 计划里的情形：总字节相同、结构不同。这条若能通过，哈希就只是一个绕了远路的字节计数器。
   */
  const std::vector<std::uint32_t> sizes_a = {16U, 32U, 64U};
  const std::vector<std::uint32_t> sizes_b = {64U, 32U, 16U};
  const std::vector<std::uint32_t> alignments = {8U, 8U, 8U};
  EXPECT_EQ(112U, 16U + 32U + 64U);
  EXPECT_NE(hash_of(sizes_a, alignments), hash_of(sizes_b, alignments));

  /* And swapping identical sizes is NOT a different decision: a layout that
   * traded two equal slots is the same layout, so this must not change.
   *
   * 而交换两个**相同**尺寸不是不同的决策：两格互换的布局仍是同一份布局，所以这里必须不变。
   */
  const std::vector<std::uint32_t> equal_a = {16U, 16U, 64U};
  const std::vector<std::uint32_t> equal_b = {16U, 16U, 64U};
  EXPECT_EQ(hash_of(equal_a, alignments), hash_of(equal_b, alignments));
}

TEST(WorkspaceLayoutHash, AlignmentAndLengthArePartOfTheDecision) {
  std::vector<std::uint32_t> sizes = {64U};
  EXPECT_NE(hash_of(sizes, std::vector<std::uint32_t>{8U}),
            hash_of(sizes, std::vector<std::uint32_t>{16U}));
  EXPECT_NE(hash_of(sizes, std::vector<std::uint32_t>{8U}),
            hash_of(std::vector<std::uint32_t>{64U, 64U},
                    std::vector<std::uint32_t>{8U, 8U}));
}

TEST(WorkspaceLayoutHash, TheEmptyAndInvalidInputsAreStatedNotGuessed) {
  /* Zero reservations is the offset basis, and an invalid layout is 0 -- a
   * number that is never a real hash, so a caller cannot mistake "invalid" for
   * a decision.
   *
   * 零个保留区返回偏移基值，非法布局返回
   * 0——一个永远不可能是真实哈希的数字，于是调用方不会把 "非法"误当成一个决策。
   */
  const std::uint32_t none = 7U;
  EXPECT_EQ(2166136261U, infr_workspace_layout_hash(&none, &none, 0U));
  EXPECT_EQ(0U, infr_workspace_layout_hash(nullptr, &none, 1U));
  EXPECT_EQ(0U, infr_workspace_layout_hash(&none, nullptr, 1U));
}
