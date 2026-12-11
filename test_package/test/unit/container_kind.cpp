// Conan::ImportStart
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/format/container.h>
// Conan::ImportEnd

/*!
 * @ingroup group_format
 * @file container_kind.cpp
 *
 * @brief [en] A container says which execution model it carries, and a file
 * that claims **two** is refused instead of ranked.
 * @brief [zh]
 * 容器自己说明它携带哪种执行模型，而声称**两种**的文件被拒绝、而不是被排优先级。
 * @note [en] IE's `ie_model_kind()` answers this by inspecting the document
 * (`PLAN-IE-ABSORB-2026-12-11.md` §2 N1). v0 has no sequence section, so the
 * marker rides in the `PLAN` payload -- a section that was already a hint --
 * and the wire layout is unchanged. The point of the refusal is that a reader
 * which silently prefers one of two execution models runs half a decoder and
 * reports success; that is the failure mode the container exists to prevent
 * (gaps G-686).
 * @note [zh] IE 的 `ie_model_kind()` 靠查看文档来回答（`PLAN-IE-ABSORB-2026-12-11.md`
 * §2 N1）。v0 没有序列段，所以标记搭在 `PLAN` 载荷里——那条段本来就是个提示——wire
 * 布局不变。拒绝的意义在于：静默偏袒两种执行模型之一的读取器只会跑半个解码器还报成功，
 * 而那正是容器存在的理由要防的失败模式（gaps G-686）。
 * @note [en] The `SEQUENCE` arm is exercised by clearing `container.graph` on an
 * opened container, because `infr_container_open` still makes `GRAPH`
 * mandatory. Doing it that way keeps the test honest: it proves the rule
 * (both present is invalid; marker present alone is a sequence) without
 * pretending a sequence-only file opens today.
 * @note [zh] `SEQUENCE`
 * 这一支是用"把已打开容器的 `container.graph` 清空"来验证的，因为
 * `infr_container_open` 目前仍把 `GRAPH` 定为必需。这样做让测试保持诚实：它证明的是
 * 规则（两者同在即非法；只有标记即序列），而不是假装今天就能打开纯序列文件。
 * @since 0.1.0
 */

namespace {

void put16(std::vector<std::uint8_t>& out, std::size_t at, std::uint16_t value) {
    std::memcpy(out.data() + at, &value, sizeof value);
}

void put32(std::vector<std::uint8_t>& out, std::size_t at, std::uint32_t value) {
    std::memcpy(out.data() + at, &value, sizeof value);
}

void put64(std::vector<std::uint8_t>& out, std::size_t at, std::uint64_t value) {
    std::memcpy(out.data() + at, &value, sizeof value);
}

struct SectionSpec {
    std::uint32_t type;
    std::uint32_t flags;
    std::vector<std::uint8_t> payload;
};

std::vector<std::uint8_t> build(const std::vector<SectionSpec>& sections) {
    const std::size_t header_size = INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * sections.size());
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
        const std::size_t entry = INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * i);
        while (out.size() % 8U != 0U) {
            out.push_back(0U);
        }
        const std::size_t offset = out.size();
        out.insert(out.end(), sections[i].payload.begin(), sections[i].payload.end());
        put32(out, entry, sections[i].type);
        put32(out, entry + 4U, sections[i].flags);
        put64(out, entry + 8U, static_cast<std::uint64_t>(offset));
        put64(out, entry + 16U, static_cast<std::uint64_t>(sections[i].payload.size()));
        put32(out, entry + 24U,
              infr_container_crc32(sections[i].payload.data(), static_cast<std::uint32_t>(sections[i].payload.size())));
    }
    return out;
}

std::vector<std::uint8_t> graph_payload() {
    /* INFRKAT magic plus one byte: enough to pass the payload check, nothing
   * that claims to be a graph.
   *
   * INFRKAT magic 加一个字节：够过载荷检查，不声称自己是一张图。 */
    return {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0', 1};
}

/* The marker as the header defines it, spelled out here so the test does not
 * simply agree with whatever the library happens to compare against.
 *
 * 头部定义的标记，在这里原样写出，好让测试不是简单地同意库碰巧比较的那串字节。 */
std::vector<std::uint8_t> seq_plan() {
    const char* marker = INFR_SEQ_MARKER;
    std::vector<std::uint8_t> payload(marker, marker + std::strlen(marker));
    payload.push_back(0U);
    return payload;
}

} // namespace

TEST(ContainerKind, AGraphSectionIsAGraph) {
    const std::vector<std::uint8_t> bytes = build({{INFR_SECTION_GRAPH, 1U, graph_payload()}});
    infr_container container{};
    const char* why = "unchanged";
    ASSERT_EQ(INFR_OK, infr_container_open(&container, bytes.data(), static_cast<std::uint32_t>(bytes.size()), &why));
    infr_model_kind kind = INFR_MODEL_KIND_SEQUENCE;
    EXPECT_EQ(INFR_OK, infr_container_kind(&container, &kind, &why));
    EXPECT_EQ(INFR_MODEL_KIND_GRAPH, kind);
    EXPECT_EQ(nullptr, why);

    /* A short `PLAN` payload cannot hold the marker, so it stays the hints-only
   * plan every older file carries.
   *
   * 短小的 `PLAN` 载荷装不下标记，于是它仍是每个旧文件携带的纯提示 plan。 */
    const std::vector<std::uint8_t> with_hint =
        build({{INFR_SECTION_GRAPH, 1U, graph_payload()}, {INFR_SECTION_PLAN, 0U, {64U, 0U, 0U, 0U}}});
    infr_container hinted{};
    ASSERT_EQ(INFR_OK,
              infr_container_open(&hinted, with_hint.data(), static_cast<std::uint32_t>(with_hint.size()), nullptr));
    kind = INFR_MODEL_KIND_SEQUENCE;
    EXPECT_EQ(INFR_OK, infr_container_kind(&hinted, &kind, nullptr));
    EXPECT_EQ(INFR_MODEL_KIND_GRAPH, kind);
}

TEST(ContainerKind, BothMarkersIsRefusedByName) {
    const std::vector<std::uint8_t> bytes =
        build({{INFR_SECTION_GRAPH, 1U, graph_payload()}, {INFR_SECTION_PLAN, 0U, seq_plan()}});
    infr_container container{};
    const char* why = nullptr;
    ASSERT_EQ(INFR_OK, infr_container_open(&container, bytes.data(), static_cast<std::uint32_t>(bytes.size()), &why));
    infr_model_kind kind = INFR_MODEL_KIND_GRAPH;
    why = nullptr;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_kind(&container, &kind, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("both graph and sequence sections", why);

    /* Same bytes, marker byte corrupted: the payload is no longer a marker, so
   * the file classifies as a graph again. This is what keeps the rule about
   * **these** bytes rather than about "a PLAN section exists".
   *
   * 同一份字节、把标记字节改坏：载荷不再是标记，文件重新分为图。这正是让规则谈
   * **这些字节**、而不是谈"存在一个 PLAN 段"的地方。 */
    std::vector<std::uint8_t> mutated = bytes;
    const std::vector<std::uint8_t> marker = seq_plan();
    const auto at = std::search(mutated.begin(), mutated.end(), marker.begin(), marker.end());
    ASSERT_NE(mutated.end(), at);
    *(at + 7) = 'X';
    infr_container other{};
    ASSERT_EQ(INFR_OK,
              infr_container_open(&other, mutated.data(), static_cast<std::uint32_t>(mutated.size()), nullptr));
    kind = INFR_MODEL_KIND_SEQUENCE;
    EXPECT_EQ(INFR_OK, infr_container_kind(&other, &kind, nullptr));
    EXPECT_EQ(INFR_MODEL_KIND_GRAPH, kind);
}

TEST(ContainerKind, TheSequenceArmIsReachedByTheMarkerAlone) {
    /* `infr_container_open` refuses a file with no `GRAPH` section today, so the
   * only way to ask the classifier about a sequence is to clear the field after
   * opening. The rule under test -- marker alone means sequence -- is the same
   * rule that will judge the file once P1-3b makes `PLAN` the mandatory
   * section.
   *
   * 今天 `infr_container_open` 拒收没有 `GRAPH` 段的文件，所以想拿序列去问分类器的唯一
   * 办法是打开之后把字段清空。被测的规则——只有标记即序列——就是 P1-3b 把 `PLAN`
   * 定为必需段之后用来判同一份文件的规则。 */
    const std::vector<std::uint8_t> bytes =
        build({{INFR_SECTION_GRAPH, 1U, graph_payload()}, {INFR_SECTION_PLAN, 0U, seq_plan()}});
    infr_container container{};
    ASSERT_EQ(INFR_OK,
              infr_container_open(&container, bytes.data(), static_cast<std::uint32_t>(bytes.size()), nullptr));
    container.graph = nullptr;
    infr_model_kind kind = INFR_MODEL_KIND_GRAPH;
    const char* why = "unchanged";
    EXPECT_EQ(INFR_OK, infr_container_kind(&container, &kind, &why));
    EXPECT_EQ(INFR_MODEL_KIND_SEQUENCE, kind);
    EXPECT_EQ(nullptr, why);

    /* Neither marker: say so, do not invent a kind.
   *
   * 两种标记都没有：直说，不要编一个种类。 */
    const std::vector<std::uint8_t> graph_only = build({{INFR_SECTION_GRAPH, 1U, graph_payload()}});
    infr_container plain{};
    ASSERT_EQ(INFR_OK,
              infr_container_open(&plain, graph_only.data(), static_cast<std::uint32_t>(graph_only.size()), nullptr));
    plain.graph = nullptr;
    kind = INFR_MODEL_KIND_GRAPH;
    why = "unchanged";
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_kind(&plain, &kind, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("neither a graph nor a sequence section", why);
}

TEST(ContainerKind, NullArgumentsAreRefused) {
    const std::vector<std::uint8_t> bytes = build({{INFR_SECTION_GRAPH, 1U, graph_payload()}});
    infr_container container{};
    ASSERT_EQ(INFR_OK,
              infr_container_open(&container, bytes.data(), static_cast<std::uint32_t>(bytes.size()), nullptr));
    const char* why = "unchanged";
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_kind(nullptr, nullptr, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("null argument", why);
    infr_model_kind kind = INFR_MODEL_KIND_GRAPH;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_kind(&container, nullptr, nullptr));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_kind(nullptr, &kind, nullptr));
}
