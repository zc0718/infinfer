// Conan::ImportStart
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/format/container.h>
// Conan::ImportEnd

/*!
 * @ingroup group_format
 * @file container_unknown_section.cpp
 *
 * @brief [en] The v0 container refuses **every** section type it has not been
 * taught, and the lenient rule it used to have is gone from the bytes a new
 * file would carry.
 * @brief [zh] v0
 * 容器拒绝**每一种**它没学过的段类型，而它从前那条宽松规则已经从"新文件会带的
 *            字节"上消失。
 * @note [en] Why this is a rule and not a preference: skipping an unknown
 * *optional* section is IE's N1 discipline turned inside out
 * (`PLAN-IE-ABSORB-2026-12-11.md` §2). A v0 file that grew a meaning-changing
 * section would otherwise be read by a v0 reader that reports success for a
 * document it did not honour -- a wrong answer with no complaint, which is the
 * one failure mode the container exists to prevent. The writer already bumps
 * the container version for a new section, and this reader refuses other
 * versions by version, so nothing legitimate loses forward compatibility (gaps
 * G-681).
 * @note [zh] 为什么这是规则而不是偏好：跳过未知的**可选**段是 IE N1 纪律的反面
 *            （`PLAN-IE-ABSORB-2026-12-11.md` §2）。一个长出了语义相关新段的 v0
 * 文件，否则会被 v0
 * 读取器读成"它并未遵守却报成功"——一个不报错的错答案，正是容器存在的理由的反面。
 *            写入方为新段本来就要抬容器版本，而本读取器按版本拒绝其它版本，所以没有任何合法的
 *            前向兼容被牺牲（gaps G-681）。
 * @note [en] The second case keeps a **frozen snapshot of the old rule** in the
 * test and runs both verdicts over the same bytes. The snapshot is the part
 * that makes the change reviewable: it names what the old reader would have
 * answered, instead of asking a reviewer to trust that the difference mattered.
 * @note [zh]
 * 第二个用例在测试里保留**旧规则的冻结快照**，让两个判定跑在同一份字节上。快照正是
 *            让这次改动可评审的部分：它点名旧读取器会回答什么，而不是请评审者相信那个差别重要。
 * @since 0.1.0
 */

namespace {

std::vector<std::uint8_t> bytes_of(std::initializer_list<int> values) {
  std::vector<std::uint8_t> out;
  out.reserve(values.size());
  for (int value : values) {
    out.push_back(static_cast<std::uint8_t>(value));
  }
  return out;
}

void put16(std::vector<std::uint8_t> &out, std::size_t at,
           std::uint16_t value) {
  std::memcpy(out.data() + at, &value, sizeof value);
}

void put32(std::vector<std::uint8_t> &out, std::size_t at,
           std::uint32_t value) {
  std::memcpy(out.data() + at, &value, sizeof value);
}

void put64(std::vector<std::uint8_t> &out, std::size_t at,
           std::uint64_t value) {
  std::memcpy(out.data() + at, &value, sizeof value);
}

struct SectionSpec {
  std::uint32_t type;
  std::uint32_t flags;
  std::vector<std::uint8_t> payload;
};

std::vector<std::uint8_t> build(const std::vector<SectionSpec> &sections) {
  const std::size_t header_size =
      INFR_CONTAINER_HEADER_FIXED +
      (INFR_CONTAINER_SECTION_STRIDE * sections.size());
  std::vector<std::uint8_t> out(header_size, 0U);
  out[0] = 'I';
  out[1] = 'N';
  out[2] = 'F';
  out[3] = 'R';
  put16(out, 4U, 0U);
  put16(out, 6U, 0U);
  put32(out, 8U, static_cast<std::uint32_t>(header_size));
  put32(out, 12U, static_cast<std::uint32_t>(sections.size()));
  for (std::size_t i = 0; i < sections.size(); ++i) {
    const std::size_t entry =
        INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * i);
    while (out.size() % 8U != 0U) {
      out.push_back(0U);
    }
    const std::size_t offset = out.size();
    out.insert(out.end(), sections[i].payload.begin(),
               sections[i].payload.end());
    put32(out, entry, sections[i].type);
    put32(out, entry + 4U, sections[i].flags);
    put64(out, entry + 8U, static_cast<std::uint64_t>(offset));
    put64(out, entry + 16U,
          static_cast<std::uint64_t>(sections[i].payload.size()));
    put32(out, entry + 24U,
          infr_container_crc32(
              sections[i].payload.data(),
              static_cast<std::uint32_t>(sections[i].payload.size())));
  }
  return out;
}

std::vector<std::uint8_t> graph_payload(std::initializer_list<int> body) {
  std::vector<std::uint8_t> payload = {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'};
  const std::vector<std::uint8_t> tail = bytes_of(body);
  payload.insert(payload.end(), tail.begin(), tail.end());
  return payload;
}

infr_status open_with(const std::vector<std::uint8_t> &bytes,
                      const char **why) {
  infr_container container{};
  return infr_container_open(&container, bytes.data(),
                             static_cast<std::uint32_t>(bytes.size()), why);
}

/* The v0 rule as it stood before 2026-12-11: an unknown section is skipped
 * unless it is marked required. Reimplemented here as a **frozen snapshot**,
 * deliberately not calling the library -- the point is to keep the old verdict
 * executable after the code that produced it is gone.
 *
 * 2026-12-11 之前的 v0
 * 规则：未知段只要没标必需就跳过。这里作为**冻结快照**重新实现，刻意不调
 * 库——要点是让旧判定在产生它的代码消失之后仍然可执行。 */
bool old_rule_accepts(const std::vector<std::uint8_t> &bytes) {
  if (bytes.size() < INFR_CONTAINER_HEADER_FIXED) {
    return false;
  }
  const std::uint32_t count = static_cast<std::uint32_t>(bytes[12]) |
                              (static_cast<std::uint32_t>(bytes[13]) << 8U) |
                              (static_cast<std::uint32_t>(bytes[14]) << 16U) |
                              (static_cast<std::uint32_t>(bytes[15]) << 24U);
  for (std::uint32_t i = 0U; i < count; ++i) {
    const std::size_t entry =
        INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * i);
    std::uint32_t type = 0U;
    std::uint32_t flags = 0U;
    std::memcpy(&type, bytes.data() + entry, sizeof type);
    std::memcpy(&flags, bytes.data() + entry + 4U, sizeof flags);
    const bool known =
        type >= static_cast<std::uint32_t>(INFR_SECTION_META) &&
        type <= static_cast<std::uint32_t>(INFR_SECTION_CHECKSUM);
    if (!known && (flags & 1U) != 0U) {
      return false;
    }
  }
  return true;
}

} // namespace

TEST(ContainerUnknownSection, EveryTypeOutsideV0IsRefusedByName) {
  /* Type 7 is what a new section would be numbered; type 0 and an absurd type
   * 4242 must not be read as "no section" either. All three answer the same
   * named rule.
   *
   * 类型 7 是将来新段会用的编号；类型 0 与荒谬的 4242
   * 也不能被读成"没有段"。三者回答同一条 具名规则。 */
  for (const std::uint32_t unknown : {0U, 7U, 4242U}) {
    for (const std::uint32_t flags : {0U, 1U}) {
      const std::vector<std::uint8_t> bytes =
          build({{INFR_SECTION_GRAPH, 1U, graph_payload({1})},
                 {unknown, flags, bytes_of({7, 7, 7, 7})}});
      const char *why = nullptr;
      EXPECT_EQ(INFR_ERR_UNSUPPORTED, open_with(bytes, &why))
          << "type " << unknown << " flags " << flags;
      ASSERT_NE(nullptr, why);
      EXPECT_STREQ("unknown section type", why);
    }
  }

  /* A **known** type this reader does not use is a different question: `STATE`
   * marked required still answers the required-section rule, so the two rules
   * stay distinguishable by name.
   *
   * 本读取器不使用的**已知**类型是另一个问题：标为必需的 `STATE`
   * 仍回答"必需段"规则，于是两条 规则按名字仍可区分。 */
  const std::vector<std::uint8_t> required_state =
      build({{INFR_SECTION_GRAPH, 1U, graph_payload({1})},
             {INFR_SECTION_STATE, 1U, bytes_of({9, 9})}});
  const char *why = nullptr;
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, open_with(required_state, &why));
  ASSERT_NE(nullptr, why);
  EXPECT_STREQ("unknown required section", why);

  /* Control: a known optional section alongside GRAPH still opens, so the new
   * rule did not turn into "refuse anything but GRAPH".
   *
   * 对照：已知的可选段与 GRAPH 并存仍然能打开，说明新规则没有变成"除 GRAPH
   * 外一律拒绝"。 */
  const std::vector<std::uint8_t> known_optional =
      build({{INFR_SECTION_GRAPH, 1U, graph_payload({1})},
             {INFR_SECTION_META, 0U, bytes_of({5, 5})}});
  infr_container container{};
  EXPECT_EQ(INFR_OK,
            infr_container_open(
                &container, known_optional.data(),
                static_cast<std::uint32_t>(known_optional.size()), nullptr));
}

TEST(ContainerUnknownSection, TheLenientRuleIsGoneOnTheSameBytes) {
  /* A file carrying a future section, optional: the old rule accepts it,
   * today's reader refuses it. Running both verdicts on one byte string is the
   * whole point -- the difference is not a claim about history, it is two
   * functions disagreeing about these bytes.
   *
   * 一份带着将来段的文件、标为可选：旧规则接受，今天的读取器拒绝。在同一条字节串上跑两个判定
   * 正是要点——这个差别不是关于历史的主张，而是两个函数对同一份字节的相反回答。
   */
  const std::vector<std::uint8_t> future =
      build({{INFR_SECTION_GRAPH, 1U, graph_payload({2})},
             {7U, 0U, bytes_of({1, 2, 3})}});
  EXPECT_TRUE(old_rule_accepts(future))
      << "the frozen snapshot must reproduce the old verdict";
  const char *why = nullptr;
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, open_with(future, &why));
  ASSERT_NE(nullptr, why);
  EXPECT_STREQ("unknown section type", why);
}
