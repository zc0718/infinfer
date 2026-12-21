// Self-description and section-uniqueness tests for the `.infr` container.
//
// 自描述与段唯一性测试：META 自描述载荷的读写、必需能力 fail-closed、可选扩展原样保留、
// 重复 GRAPH/META 段拒绝。

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/format/blob_graph.h>
#include <infinfer/format/container.h>

namespace {

using Bytes = std::vector<std::uint8_t>;

void put16(Bytes &out, std::uint16_t value) {
  out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFU));
}

void put32(Bytes &out, std::uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU));
  }
}

void put16_at(Bytes &out, std::size_t at, std::uint16_t value) {
  out[at] = static_cast<std::uint8_t>(value & 0xFFU);
  out[at + 1U] = static_cast<std::uint8_t>((value >> 8) & 0xFFU);
}

void put32_at(Bytes &out, std::size_t at, std::uint32_t value) {
  for (int i = 0; i < 4; ++i) {
    out[at + static_cast<std::size_t>(i)] =
        static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
  }
}

void put64_at(Bytes &out, std::size_t at, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) {
    out[at + static_cast<std::size_t>(i)] =
        static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFU);
  }
}

struct Section {
  std::uint32_t type;
  std::uint32_t flags;
  Bytes payload;
};

Bytes build_container(const std::vector<Section> &sections) {
  const std::size_t header_size =
      INFR_CONTAINER_HEADER_FIXED + INFR_CONTAINER_SECTION_STRIDE * sections.size();
  Bytes result(header_size, 0U);
  result[0] = 'I';
  result[1] = 'N';
  result[2] = 'F';
  result[3] = 'R';
  put16_at(result, 4U, 0U);
  put16_at(result, 6U, 0U);
  put32_at(result, 8U, static_cast<std::uint32_t>(header_size));
  put32_at(result, 12U, static_cast<std::uint32_t>(sections.size()));
  for (std::size_t i = 0; i < sections.size(); ++i) {
    while (result.size() % 8U != 0U) {
      result.push_back(0U);
    }
    const std::size_t offset = result.size();
    result.insert(result.end(), sections[i].payload.begin(), sections[i].payload.end());
    const std::size_t entry = 16U + (32U * i);
    put32_at(result, entry + 0U, sections[i].type);
    put32_at(result, entry + 4U, sections[i].flags);
    put64_at(result, entry + 8U, static_cast<std::uint64_t>(offset));
    put64_at(result, entry + 16U, static_cast<std::uint64_t>(sections[i].payload.size()));
    const std::uint32_t crc = infr_container_crc32(
        sections[i].payload.empty() ? nullptr : sections[i].payload.data(),
        static_cast<std::uint32_t>(sections[i].payload.size()));
    put32_at(result, entry + 24U, crc);
    put32_at(result, entry + 28U, 0U);
  }
  return result;
}

Bytes graph_header_v2() {
  Bytes out;
  out.insert(out.end(), {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'});
  put32(out, 2U);
  put32(out, 0U);
  put32(out, 0U);
  put32(out, 0U);
  return out;
}

struct MetaRecord {
  std::uint8_t kind;
  std::uint8_t flags;
  std::uint16_t version;
  std::string name;
  Bytes payload;
};

Bytes encode_meta(const std::vector<MetaRecord> &records) {
  Bytes out;
  out.insert(out.end(), {'I', 'N', 'F', 'R', 'M', 'E', 'T', 'A'});
  put16(out, 1U);
  put16(out, 16U);
  put16(out, 0U);
  put16(out, static_cast<std::uint16_t>(records.size()));
  for (const MetaRecord &record : records) {
    out.push_back(record.kind);
    out.push_back(record.flags);
    put16(out, record.version);
    put16(out, static_cast<std::uint16_t>(record.name.size()));
    put16(out, 0U);
    put32(out, static_cast<std::uint32_t>(record.payload.size()));
    out.insert(out.end(), record.name.begin(), record.name.end());
    out.insert(out.end(), record.payload.begin(), record.payload.end());
  }
  return out;
}

Bytes container_with_meta(const Bytes &meta, const Bytes &graph = graph_header_v2()) {
  return build_container({
      {INFR_SECTION_META, 1U, meta},
      {INFR_SECTION_GRAPH, 1U, graph},
  });
}

struct ExternalRecord {
  std::uint32_t slot_index = 0U;
  std::uint32_t flags = 1U;
  std::uint64_t offset = 0U;
  std::uint64_t length = 0U;
  std::uint32_t crc32 = 0U;
};

// Mirrors the tensors schema in src/spec/format.yml (ADR-E3). Tests keep the
// literal wire layout so the product parser is checked independently of the
// generated constants it consumes.
Bytes external_table(const std::vector<ExternalRecord> &records) {
  Bytes out(16U, 0U);
  const std::uint8_t magic[8] = {'I', 'N', 'F', 'R', 'T', 'B', 'L', 0U};
  std::memcpy(out.data(), magic, sizeof magic);
  put16_at(out, 8U, 1U);
  put16_at(out, 10U, 16U);
  put32_at(out, 12U, static_cast<std::uint32_t>(records.size()));
  for (const ExternalRecord &record : records) {
    const std::size_t base = out.size();
    out.resize(base + 32U, 0U);
    put32_at(out, base + 0U, record.slot_index);
    put32_at(out, base + 4U, record.flags);
    put64_at(out, base + 8U, record.offset);
    put64_at(out, base + 16U, record.length);
    put32_at(out, base + 24U, record.crc32);
  }
  return out;
}

infr_status open_bytes(const Bytes &bytes, infr_container *out, const char **why) {
  return infr_container_open(out, bytes.data(), static_cast<std::uint32_t>(bytes.size()), why);
}

Bytes extension_payload(std::uint16_t kind, std::uint16_t flags,
                        std::uint16_t element_bits, std::uint16_t pack_bits,
                        std::uint16_t group_size, const char *capability) {
  Bytes out;
  put16(out, kind);
  put16(out, flags);
  put16(out, element_bits);
  put16(out, pack_bits);
  put16(out, group_size);
  put16(out, 0U);
  for (std::size_t i = 0U; i < 12U; ++i) {
    const char ch = capability[i];
    out.push_back(static_cast<std::uint8_t>(ch));
    if (ch == '\0') {
      break;
    }
  }
  while (out.size() < INFR_EXTENSION_DESCRIPTOR_BYTES) {
    out.push_back(0U);
  }
  return out;
}

void set_text(char *dst, std::size_t capacity, const char *src) {
  std::size_t i = 0U;
  for (; (i + 1U) < capacity && src[i] != '\0'; ++i) {
    dst[i] = src[i];
  }
  dst[i] = '\0';
}

} // namespace

TEST(ContainerDescription, LegacyOpaqueMetaRemainsReadable) {
  const Bytes bytes = container_with_meta(Bytes{9U, 9U, 9U, 9U});
  infr_container container{};
  const char *why = nullptr;
  ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << why;
  std::uint32_t count = 99U;
  EXPECT_EQ(INFR_OK, infr_container_meta_count(&container, &count, &why)) << why;
  EXPECT_EQ(0U, count);
  infr_capability_gap gap{};
  EXPECT_EQ(INFR_OK, infr_container_check_requirements(&container, &gap, &why)) << why;
}

TEST(ContainerDescription, ReadsRecordsAndChecksKnownRequirements) {
  const Bytes payload = {1U, 2U, 3U};
  const Bytes meta = encode_meta({
      {INFR_META_PRODUCER, 0U, 1U, "infinfer-import", {}},
      {INFR_META_REQUIRE_FEATURE, 0U, 7U, "graph", {}},
      {INFR_META_REQUIRE_FEATURE, 0U, 1U, "dilation", {}},
      {INFR_META_REQUIRE_OP, 0U, 1U, "conv2d", {}},
      {INFR_META_REQUIRE_DTYPE, 0U, 1U, "i8", {}},
      {INFR_META_REQUIRE_BACKEND, 0U, 1U, "scalar", {}},
      {INFR_META_EXTENSION, 0U, 2U, "vendor:demo", payload},
      {INFR_META_HINT, 0U, 1U, "profile", {}},
  });
  const Bytes bytes = container_with_meta(meta);
  infr_container container{};
  const char *why = nullptr;
  ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << why;

  std::uint32_t count = 0U;
  ASSERT_EQ(INFR_OK, infr_container_meta_count(&container, &count, &why)) << why;
  ASSERT_EQ(8U, count);

  infr_meta_record record{};
  ASSERT_EQ(INFR_OK, infr_container_meta_at(&container, 0U, &record, &why)) << why;
  EXPECT_EQ(INFR_META_PRODUCER, record.kind);
  EXPECT_EQ(1U, record.version);
  EXPECT_EQ("infinfer-import", std::string(record.name, record.name_len));

  ASSERT_EQ(INFR_OK, infr_container_meta_at(&container, 6U, &record, &why)) << why;
  EXPECT_EQ(INFR_META_EXTENSION, record.kind);
  EXPECT_EQ(0U, record.flags);
  EXPECT_EQ("vendor:demo", std::string(record.name, record.name_len));
  ASSERT_EQ(payload.size(), record.payload_len);
  EXPECT_EQ(0, std::memcmp(payload.data(), record.payload, payload.size()));

  infr_capability_gap gap{};
  EXPECT_EQ(INFR_OK, infr_container_check_requirements(&container, &gap, &why)) << why;
  EXPECT_EQ(0, std::memcmp(container.graph, "INFRKAT\0", 8U));
}

TEST(ContainerDescription, ExtensionDescriptorDecodesAndReportsNeedsVsCaps) {
  const Bytes payload = extension_payload(
      static_cast<std::uint16_t>(INFR_EXTENSION_DTYPE),
      static_cast<std::uint16_t>(INFR_EXTENSION_FLAG_FLOAT | INFR_EXTENSION_FLAG_SCALE),
      8U, 0U, 0U, "dequant.fp8");
  ASSERT_EQ(INFR_EXTENSION_DESCRIPTOR_BYTES, payload.size());
  const Bytes bytes = container_with_meta(encode_meta(
      {{INFR_META_EXTENSION, 0U, 2U, "dtype:fp8", payload}}));
  infr_container container{};
  const char *why = nullptr;
  ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << why;

  infr_extension_descriptor descriptor{};
  ASSERT_EQ(INFR_OK, infr_container_extension_find(
                        &container, "dtype:fp8", 9U, &descriptor, &why))
      << why;
  EXPECT_EQ(sizeof(descriptor), descriptor.struct_size);
  EXPECT_EQ(2U, descriptor.version);
  EXPECT_EQ(static_cast<uint32_t>(INFR_EXTENSION_DTYPE), static_cast<uint32_t>(descriptor.kind));
  EXPECT_EQ(static_cast<uint32_t>(INFR_EXTENSION_FLAG_FLOAT | INFR_EXTENSION_FLAG_SCALE),
            descriptor.flags);
  EXPECT_EQ(8U, descriptor.element_bits);
  EXPECT_EQ(0U, descriptor.pack_bits);
  EXPECT_EQ(0U, descriptor.group_size);
  EXPECT_STREQ("dtype:fp8", descriptor.name);
  EXPECT_STREQ("dequant.fp8", descriptor.capability);

  infr_extension_decision decision{};
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_extension_query(&descriptor, nullptr, 0U, &decision));
  EXPECT_EQ(0U, decision.supported);
  EXPECT_EQ(2U, decision.required_version);
  EXPECT_EQ(0U, decision.supported_version);
  ASSERT_NE(nullptr, decision.reason);
  EXPECT_NE(nullptr, std::strstr(decision.reason, "no extension capability"));
  EXPECT_EQ(INFR_OK, infr_container_check_requirements(&container, nullptr, &why)) << why;

  infr_extension_descriptor old_capability = descriptor;
  old_capability.version = 1U;
  const infr_extension_descriptor *old_caps[] = {&old_capability};
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_extension_query(&descriptor, old_caps, 1U, &decision));
  EXPECT_EQ(1U, decision.supported_version);
  EXPECT_STREQ("extension capability version is too low", decision.reason);

  infr_extension_descriptor capability = descriptor;
  capability.version = 2U;
  const infr_extension_descriptor *caps[] = {&capability};
  EXPECT_EQ(INFR_OK, infr_extension_query(&descriptor, caps, 1U, &decision));
  EXPECT_EQ(1U, decision.supported);
  EXPECT_EQ(2U, decision.supported_version);
  EXPECT_EQ(nullptr, decision.reason);

  const Bytes required = container_with_meta(encode_meta(
      {{INFR_META_EXTENSION, INFR_META_FLAG_REQUIRED, 2U, "dtype:fp8", payload}}));
  infr_container required_container{};
  ASSERT_EQ(INFR_OK, open_bytes(required, &required_container, &why)) << why;
  infr_capability_gap gap{};
  EXPECT_EQ(INFR_ERR_UNSUPPORTED,
            infr_container_check_requirements(&required_container, &gap, &why));
  EXPECT_EQ(INFR_META_EXTENSION, gap.kind);
  EXPECT_EQ(2U, gap.required_version);
  EXPECT_EQ(0U, gap.supported_version);
  EXPECT_EQ("dtype:fp8", std::string(gap.name, gap.name_len));
}

TEST(ContainerDescription, PackedFormatsMustNotMasqueradeAsScalarDtype) {
  infr_extension_descriptor packed{};
  packed.struct_size = sizeof(packed);
  packed.version = 1U;
  packed.kind = INFR_EXTENSION_DTYPE;
  packed.flags = INFR_EXTENSION_FLAG_PACKED | INFR_EXTENSION_FLAG_GROUP;
  packed.element_bits = 4U;
  packed.pack_bits = 8U;
  packed.group_size = 32U;
  set_text(packed.name, sizeof(packed.name), "int4");
  set_text(packed.capability, sizeof(packed.capability), "dequant.i4");

  infr_extension_decision decision{};
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_extension_query(&packed, nullptr, 0U, &decision));
  ASSERT_NE(nullptr, decision.reason);
  EXPECT_NE(nullptr, std::strstr(decision.reason, "packed format must not masquerade as scalar dtype"));

  packed.kind = INFR_EXTENSION_WEIGHT_FORMAT;
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_extension_query(&packed, nullptr, 0U, &decision));
  EXPECT_STREQ("no extension capability matches the requested descriptor", decision.reason);
  infr_extension_descriptor capability = packed;
  const infr_extension_descriptor *caps[] = {&capability};
  EXPECT_EQ(INFR_OK, infr_extension_query(&packed, caps, 1U, &decision));
  EXPECT_EQ(1U, decision.supported);
  EXPECT_EQ(nullptr, infr_dtype_get_info(static_cast<infr_dtype>(99)));

  packed.group_size = 0U; /* GROUP flag without a group size must be refused */
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_extension_query(&packed, caps, 1U, &decision));
  ASSERT_NE(nullptr, decision.reason);
  EXPECT_NE(nullptr, std::strstr(decision.reason, "group_size and the GROUP flag"));
}

TEST(ContainerDescription, MalformedExtensionDescriptorsAreRefusedByName) {
  const Bytes good = extension_payload(
      static_cast<std::uint16_t>(INFR_EXTENSION_DTYPE),
      static_cast<std::uint16_t>(INFR_EXTENSION_FLAG_FLOAT), 8U, 0U, 0U, "dequant.fp8");
  struct Case {
    Bytes payload;
    const char *needle;
  };
  Bytes wrong_size = good;
  wrong_size.pop_back();
  Bytes bad_kind = good;
  put16_at(bad_kind, 0U, 0U);
  Bytes bad_bits = good;
  put16_at(bad_bits, 4U, 0U);
  Bytes bad_reserved = good;
  put16_at(bad_reserved, 10U, 1U);
  Bytes unterminated = good;
  for (std::size_t i = 0U; i < 12U; ++i) {
    unterminated[12U + i] = 'x';
  }
  const std::vector<Case> cases = {
      {wrong_size, "wrong size"}, {bad_kind, "kind is unknown"},
      {bad_bits, "element_bits"}, {bad_reserved, "reserved field"},
      {unterminated, "not NUL-terminated"},
  };
  for (const Case &test : cases) {
    const Bytes bytes = container_with_meta(encode_meta(
        {{INFR_META_EXTENSION, 0U, 1U, "dtype:fp8", test.payload}}));
    infr_container container{};
    const char *why = nullptr;
    ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << test.needle << ": " << why;
    infr_extension_descriptor descriptor{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_container_extension_find(&container, "dtype:fp8", 9U, &descriptor, &why))
        << test.needle;
    ASSERT_NE(nullptr, why) << test.needle;
    EXPECT_NE(nullptr, std::strstr(why, test.needle)) << why;
  }
  const Bytes no_extension = container_with_meta(encode_meta({}));
  infr_container plain{};
  const char *why = nullptr;
  ASSERT_EQ(INFR_OK, open_bytes(no_extension, &plain, &why)) << why;
  infr_extension_descriptor descriptor{};
  EXPECT_EQ(INFR_ERR_UNSUPPORTED,
            infr_container_extension_find(&plain, "dtype:fp8", 9U, &descriptor, &why));
  EXPECT_STREQ("extension record not found", why);
}

TEST(ContainerDescription, UnknownRequiredCapabilitiesAreNamedAndFailClosed) {
  struct Case {
    MetaRecord record;
    const char *name;
    infr_meta_kind kind;
  };
  const std::vector<Case> cases = {
      {{INFR_META_REQUIRE_OP, 0U, 1U, "future_op", {}}, "future_op", INFR_META_REQUIRE_OP},
      {{INFR_META_REQUIRE_DTYPE, 0U, 1U, "fp8", {}}, "fp8", INFR_META_REQUIRE_DTYPE},
      {{INFR_META_REQUIRE_FEATURE, 0U, 1U, "future_ir", {}}, "future_ir",
       INFR_META_REQUIRE_FEATURE},
      {{INFR_META_REQUIRE_BACKEND, 0U, 1U, "cuda", {}}, "cuda",
       INFR_META_REQUIRE_BACKEND},
      {{INFR_META_EXTENSION, INFR_META_FLAG_REQUIRED, 1U, "vendor:required", {}},
       "vendor:required",
       INFR_META_EXTENSION},
  };
  for (const Case &test : cases) {
    const Bytes bytes = container_with_meta(encode_meta({test.record}));
    infr_container container{};
    const char *why = nullptr;
    ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << test.name << ": " << why;
    infr_capability_gap gap{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_container_check_requirements(&container, &gap, &why))
        << test.name;
    ASSERT_NE(nullptr, why);
    EXPECT_EQ(test.kind, gap.kind) << test.name;
    EXPECT_EQ(std::string(test.name), std::string(gap.name, gap.name_len));
    EXPECT_EQ(0U, gap.supported_version) << test.name;

    // The graph opener is the fail-closed path for an artifact; it must reject
    // the same container without needing the container caller to remember.
    infr_blob_graph blob{};
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()),
                                   &blob))
        << test.name;
  }
}

TEST(ContainerDescription, FeatureVersionTooHighReportsSupportedVersion) {
  const Bytes meta = encode_meta({
      {INFR_META_REQUIRE_FEATURE, 0U, 9U, "graph", {}},
  });
  const Bytes bytes = container_with_meta(meta);
  infr_container container{};
  const char *why = nullptr;
  ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << why;
  infr_capability_gap gap{};
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_check_requirements(&container, &gap, &why));
  ASSERT_NE(nullptr, why);
  EXPECT_EQ(INFR_META_REQUIRE_FEATURE, gap.kind);
  EXPECT_EQ(9U, gap.required_version);
  EXPECT_EQ(8U, gap.supported_version);
  EXPECT_EQ("graph", std::string(gap.name, gap.name_len));
}

TEST(ContainerDescription, MalformedMetadataIsRefused) {
  auto expect_open = [](const Bytes &meta, infr_status status, const char *reason) {
    const Bytes bytes = container_with_meta(meta);
    infr_container container{};
    const char *why = nullptr;
    EXPECT_EQ(status, open_bytes(bytes, &container, &why)) << reason;
    if (why != nullptr) {
      EXPECT_NE(std::string::npos, std::string(why).find(reason)) << "why=" << why;
    }
  };

  Bytes header_only;
  header_only.insert(header_only.end(), {'I', 'N', 'F', 'R', 'M', 'E', 'T', 'A'});
  expect_open(header_only, INFR_ERR_INVALID_ARGUMENT, "truncated");

  Bytes schema = encode_meta({{INFR_META_PRODUCER, 0U, 1U, "infinfer-import", {}}});
  schema[8] = 99U;
  expect_open(schema, INFR_ERR_UNSUPPORTED, "schema version");

  Bytes reserved = encode_meta({{INFR_META_PRODUCER, 0U, 1U, "infinfer-import", {}}});
  reserved[16U + 6U] = 1U;
  expect_open(reserved, INFR_ERR_INVALID_ARGUMENT, "reserved field");

  Bytes flags = encode_meta({{INFR_META_PRODUCER, 2U, 1U, "infinfer-import", {}}});
  expect_open(flags, INFR_ERR_UNSUPPORTED, "flags are unknown");

  Bytes kind = encode_meta({{INFR_META_PRODUCER, 0U, 1U, "infinfer-import", {}}});
  kind[16] = 99U;
  expect_open(kind, INFR_ERR_UNSUPPORTED, "kind is unknown");

  Bytes name = encode_meta({{INFR_META_PRODUCER, 0U, 1U, "bad name", {}}});
  expect_open(name, INFR_ERR_INVALID_ARGUMENT, "printable ASCII");

  Bytes trailing = encode_meta({{INFR_META_PRODUCER, 0U, 1U, "infinfer-import", {}}});
  trailing.push_back(0U);
  expect_open(trailing, INFR_ERR_INVALID_ARGUMENT, "trailing bytes");
}

TEST(ContainerDescription, DuplicateGraphAndMetaSectionsAreRefused) {
  const Bytes meta = encode_meta({{INFR_META_PRODUCER, 0U, 1U, "infinfer-import", {}}});
  const Bytes graph = graph_header_v2();

  {
    const Bytes bytes = build_container({
        {INFR_SECTION_GRAPH, 1U, graph},
        {INFR_SECTION_GRAPH, 1U, graph},
    });
    infr_container container{};
    const char *why = nullptr;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, open_bytes(bytes, &container, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("duplicate GRAPH section", why);
  }
  {
    const Bytes bytes = build_container({
        {INFR_SECTION_META, 1U, meta},
        {INFR_SECTION_META, 0U, meta},
        {INFR_SECTION_GRAPH, 1U, graph},
    });
    infr_container container{};
    const char *why = nullptr;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, open_bytes(bytes, &container, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("duplicate META section", why);
  }
}

TEST(ContainerDescription, MetaAtRefusesOutOfRangeAndLegacy) {
  const Bytes legacy = container_with_meta(Bytes{1U, 2U, 3U, 4U});
  infr_container container{};
  ASSERT_EQ(INFR_OK, open_bytes(legacy, &container, nullptr));
  infr_meta_record record{};
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_meta_at(&container, 0U, &record, nullptr));

  const Bytes meta = encode_meta({{INFR_META_PRODUCER, 0U, 1U, "infinfer-import", {}}});
  const Bytes bytes = container_with_meta(meta);
  ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, nullptr));
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_meta_at(&container, 1U, &record, nullptr));
  EXPECT_EQ(INFR_OK, infr_container_meta_at(&container, 0U, &record, nullptr));
}

TEST(ContainerDescription, ExternalWeightTableRoundTripsAndVerifiesMemory) {
  Bytes memory(64U, 0U);
  for (std::size_t i = 0U; i < memory.size(); ++i) {
    memory[i] = static_cast<std::uint8_t>((i * 7U) + 3U);
  }
  const std::uint32_t crc0 =
      infr_container_crc32(memory.data() + 8U, 16U);
  const std::uint32_t crc1 =
      infr_container_crc32(memory.data() + 32U, 8U);
  const Bytes table = external_table({
      {0U, 1U, 8U, 16U, crc0},
      {3U, 1U, 32U, 8U, crc1},
  });
  const Bytes bytes = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_TENSORS, 0U, table},
  });
  infr_container container{};
  const char *why = nullptr;
  ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << why;

  std::uint32_t count = 0U;
  ASSERT_EQ(INFR_OK, infr_container_external_count(&container, &count, &why)) << why;
  EXPECT_EQ(2U, count);
  infr_external_weight record{};
  ASSERT_EQ(INFR_OK, infr_container_external_at(&container, 0U, &record, &why)) << why;
  EXPECT_EQ(0U, record.slot_index);
  EXPECT_EQ(INFR_EXTERNAL_WEIGHT_FLAG_REQUIRED, record.flags);
  EXPECT_EQ(8U, record.offset);
  EXPECT_EQ(16U, record.length);
  EXPECT_EQ(crc0, record.crc32);
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_external_at(&container, 2U, &record, &why));
  EXPECT_NE(nullptr, why);
  EXPECT_EQ(INFR_OK, infr_container_external_verify(&container, 0U, memory.data(),
                                                   memory.size(), &why))
      << why;
  EXPECT_EQ(INFR_OK, infr_container_external_verify(&container, 1U, memory.data(),
                                                   memory.size(), &why))
      << why;

  EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
            infr_container_external_verify(&container, 0U, memory.data(), 16U, &why));
  ASSERT_NE(nullptr, why);
  EXPECT_NE(std::string::npos, std::string(why).find("runs past"));
  memory[9] ^= 0xFFU;
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_container_external_verify(&container, 0U, memory.data(), memory.size(), &why));
  ASSERT_NE(nullptr, why);
  EXPECT_NE(std::string::npos, std::string(why).find("CRC32 mismatch"));
}

TEST(ContainerDescription, ExternalWeightTableMatchesOldEmptySectionAndNoTable) {
  {
    const Bytes bytes = container_with_meta(
        encode_meta({{INFR_META_PRODUCER, 0U, 1U, "infinfer-import", {}}}));
    infr_container container{};
    ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, nullptr));
    std::uint32_t count = 99U;
    EXPECT_EQ(INFR_OK, infr_container_external_count(&container, &count, nullptr));
    EXPECT_EQ(0U, count);
    infr_external_weight record{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_container_external_at(&container, 0U, &record, nullptr));
  }
  {
    const Bytes bytes = build_container({
        {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
        {INFR_SECTION_TENSORS, 0U, Bytes{}},
    });
    infr_container container{};
    ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, nullptr));
    std::uint32_t count = 99U;
    EXPECT_EQ(INFR_OK, infr_container_external_count(&container, &count, nullptr));
    EXPECT_EQ(0U, count);
    infr_external_weight record{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_container_external_at(&container, 0U, &record, nullptr));
  }
}

TEST(ContainerDescription, ExternalWeightTableRefusesMalformedDeclarations) {
  auto expect_table_refused = [](const Bytes &table, infr_status status, const char *reason) {
    const Bytes bytes = build_container({
        {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
        {INFR_SECTION_TENSORS, 0U, table},
    });
    infr_container container{};
    const char *why = nullptr;
    ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << reason;
    std::uint32_t count = 0U;
    EXPECT_EQ(status, infr_container_external_count(&container, &count, &why)) << reason;
    ASSERT_NE(nullptr, why) << reason;
    EXPECT_NE(std::string::npos, std::string(why).find(reason))
        << "why=" << why << " expected=" << reason;
  };
  const Bytes good = external_table({{0U, 1U, 0U, 4U, 0U}});

  Bytes bad = good;
  bad[0] ^= 0xFFU;
  expect_table_refused(bad, INFR_ERR_UNSUPPORTED, "magic");

  bad = good;
  put16_at(bad, 8U, 2U);
  expect_table_refused(bad, INFR_ERR_UNSUPPORTED, "schema version");

  bad = good;
  put16_at(bad, 10U, 20U);
  expect_table_refused(bad, INFR_ERR_INVALID_ARGUMENT, "header_size");

  bad = good;
  put32_at(bad, 16U + 4U, 2U);
  expect_table_refused(bad, INFR_ERR_UNSUPPORTED, "flags");

  bad = good;
  put32_at(bad, 16U + 28U, 1U);
  expect_table_refused(bad, INFR_ERR_INVALID_ARGUMENT, "reserved");

  bad = good;
  put64_at(bad, 16U + 16U, 0U);
  expect_table_refused(bad, INFR_ERR_INVALID_ARGUMENT, "length is zero");

  bad = good;
  put64_at(bad, 16U + 8U, UINT64_MAX);
  put64_at(bad, 16U + 16U, 2U);
  expect_table_refused(bad, INFR_ERR_INVALID_ARGUMENT, "overflows");

  bad = good;
  bad.pop_back();
  expect_table_refused(bad, INFR_ERR_INVALID_ARGUMENT, "does not match");

  bad = external_table({{0U, 1U, 0U, 4U, 0U}, {0U, 1U, 4U, 4U, 0U}});
  expect_table_refused(bad, INFR_ERR_INVALID_ARGUMENT, "duplicate");

  const Bytes duplicate_sections = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_TENSORS, 0U, good},
      {INFR_SECTION_TENSORS, 0U, good},
  });
  infr_container container{};
  ASSERT_EQ(INFR_OK, open_bytes(duplicate_sections, &container, nullptr));
  std::uint32_t count = 0U;
  const char *why = nullptr;
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_container_external_count(&container, &count, &why));
  ASSERT_NE(nullptr, why);
  EXPECT_NE(std::string::npos, std::string(why).find("duplicate TENSORS"));

  // Mutating a byte inside TENSORS after build makes the section CRC fail before
  // any record is returned; open itself still accepts because GRAPH is the only
  // section it interprets.
  Bytes tampered = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_TENSORS, 0U, good},
  });
  std::uint64_t payload_at = 0U;
  for (int i = 0; i < 8; ++i) {
    payload_at |= static_cast<std::uint64_t>(tampered[48U + 8U + static_cast<std::size_t>(i)])
                  << (8 * i);
  }
  ASSERT_LT(payload_at, tampered.size());
  tampered[static_cast<std::size_t>(payload_at)] ^= 0xFFU;
  ASSERT_EQ(INFR_OK, open_bytes(tampered, &container, nullptr));
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_container_external_count(&container, &count, &why));
  ASSERT_NE(nullptr, why);
  EXPECT_NE(std::string::npos, std::string(why).find("TENSORS section CRC32 mismatch"));
}

Bytes plan_hint(std::uint32_t slots, std::uint32_t nodes, std::uint32_t workspace_bytes,
                std::uint32_t flags = 0U) {
  Bytes out(32U, 0U);
  const std::uint8_t magic[8] = {'I', 'N', 'F', 'R', 'P', 'L', 'A', 'N'};
  std::memcpy(out.data(), magic, sizeof magic);
  put16_at(out, 8U, 1U);
  put16_at(out, 10U, 32U);
  put32_at(out, 12U, flags);
  put32_at(out, 16U, slots);
  put32_at(out, 20U, nodes);
  put32_at(out, 24U, workspace_bytes);
  return out;
}

TEST(ContainerDescription, PlanHintRoundTripsAndLegacyPayloadsStayValid) {
  const Bytes bytes = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_PLAN, 0U, plan_hint(4U, 2U, 128U)},
  });
  infr_container container{};
  const char *why = nullptr;
  ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << why;

  infr_plan_hint hint{};
  ASSERT_EQ(INFR_OK, infr_container_plan_hint(&container, &hint, &why)) << why;
  EXPECT_EQ(sizeof(infr_plan_hint), hint.struct_size);
  EXPECT_EQ(1U, hint.version);
  EXPECT_EQ(0U, hint.flags);
  EXPECT_EQ(4U, hint.slot_count);
  EXPECT_EQ(2U, hint.node_count);
  EXPECT_EQ(128U, hint.workspace_bytes);

  const Bytes opaque = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_PLAN, 0U, Bytes{64U, 0U, 0U, 0U}},
  });
  ASSERT_EQ(INFR_OK, open_bytes(opaque, &container, &why)) << why;
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_plan_hint(&container, &hint, &why));
  ASSERT_NE(nullptr, why);
  EXPECT_NE(std::string::npos, std::string(why).find("no structured plan hint"));

  const Bytes sequence = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_PLAN, 0U, Bytes{'I', 'N', 'F', 'R', 'S', 'E', 'Q', 0U}},
  });
  ASSERT_EQ(INFR_OK, open_bytes(sequence, &container, &why)) << why;
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_plan_hint(&container, &hint, &why));

  const Bytes no_plan = build_container({{INFR_SECTION_GRAPH, 1U, graph_header_v2()}});
  ASSERT_EQ(INFR_OK, open_bytes(no_plan, &container, &why)) << why;
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_container_plan_hint(&container, &hint, &why));
}

TEST(ContainerDescription, GraphOpenRejectsMalformedPlanHintButKeepsLegacyAdvisory) {
  const Bytes good = plan_hint(4U, 2U, 128U);
  const Bytes valid = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_PLAN, 0U, good},
  });
  infr_blob_graph blob{};
  EXPECT_EQ(INFR_OK, infr_blob_graph_open(valid.data(), static_cast<std::uint32_t>(valid.size()), &blob));

  Bytes malformed = good;
  malformed.pop_back();
  const Bytes bad = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_PLAN, 0U, malformed},
  });
  infr_container container{};
  ASSERT_EQ(INFR_OK, open_bytes(bad, &container, nullptr));
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_blob_graph_open(bad.data(), static_cast<std::uint32_t>(bad.size()), &blob));

  const Bytes legacy = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_PLAN, 0U, Bytes{'I', 'N', 'F', 'R', 'S', 'E', 'Q', 0U}},
  });
  EXPECT_EQ(INFR_OK,
            infr_blob_graph_open(legacy.data(), static_cast<std::uint32_t>(legacy.size()), &blob));
}

TEST(ContainerDescription, PlanHintRefusesMalformedPayloads) {
  auto expect_plan_refused = [](const Bytes &payload, infr_status status, const char *reason) {
    const Bytes bytes = build_container({
        {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
        {INFR_SECTION_PLAN, 0U, payload},
    });
    infr_container container{};
    const char *why = nullptr;
    ASSERT_EQ(INFR_OK, open_bytes(bytes, &container, &why)) << reason;
    infr_plan_hint hint{};
    EXPECT_EQ(status, infr_container_plan_hint(&container, &hint, &why)) << reason;
    ASSERT_NE(nullptr, why) << reason;
    EXPECT_NE(std::string::npos, std::string(why).find(reason))
        << "why=" << why << " expected=" << reason;
  };
  const Bytes good = plan_hint(4U, 2U, 128U);

  Bytes bad = good;
  put16_at(bad, 8U, 2U);
  expect_plan_refused(bad, INFR_ERR_UNSUPPORTED, "schema version");

  bad = good;
  put16_at(bad, 10U, 30U);
  expect_plan_refused(bad, INFR_ERR_INVALID_ARGUMENT, "header_size");

  bad = good;
  put32_at(bad, 12U, 1U);
  expect_plan_refused(bad, INFR_ERR_UNSUPPORTED, "flags");

  bad = good;
  put32_at(bad, 28U, 1U);
  expect_plan_refused(bad, INFR_ERR_INVALID_ARGUMENT, "reserved");

  bad = good;
  bad.pop_back();
  expect_plan_refused(bad, INFR_ERR_INVALID_ARGUMENT, "truncated");

  bad = good;
  bad.push_back(0U);
  expect_plan_refused(bad, INFR_ERR_INVALID_ARGUMENT, "trailing");

  const Bytes duplicate = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_PLAN, 0U, good},
      {INFR_SECTION_PLAN, 0U, good},
  });
  infr_container container{};
  ASSERT_EQ(INFR_OK, open_bytes(duplicate, &container, nullptr));
  infr_plan_hint hint{};
  const char *why = nullptr;
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_plan_hint(&container, &hint, &why));
  ASSERT_NE(nullptr, why);
  EXPECT_NE(std::string::npos, std::string(why).find("duplicate plan-hint section"));

  Bytes tampered = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_PLAN, 0U, good},
  });
  std::uint64_t payload_at = 0U;
  for (int i = 0; i < 8; ++i) {
    payload_at |= static_cast<std::uint64_t>(tampered[48U + 8U + static_cast<std::size_t>(i)])
                  << (8 * i);
  }
  ASSERT_LT(payload_at, tampered.size());
  tampered[static_cast<std::size_t>(payload_at)] ^= 0xFFU;
  ASSERT_EQ(INFR_OK, open_bytes(tampered, &container, nullptr));
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_container_plan_hint(&container, &hint, &why));
  ASSERT_NE(nullptr, why);
  EXPECT_NE(std::string::npos, std::string(why).find("plan-hint section CRC32 mismatch"));
}

TEST(ContainerDescription, PlanReportReadsExternalWeightsAndHintAdvisory) {
  const Bytes table = external_table({
      {0U, 1U, 0U, 16U, 0U},
      {3U, 1U, 16U, 8U, 0U},
  });
  const Bytes matching = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_TENSORS, 0U, table},
      {INFR_SECTION_PLAN, 0U, plan_hint(0U, 0U, 0U)},
  });
  infr_blob_graph blob{};
  ASSERT_EQ(INFR_OK, infr_blob_graph_open(matching.data(), static_cast<std::uint32_t>(matching.size()),
                                          &blob));
  EXPECT_EQ(1U, blob.container);
  EXPECT_EQ(matching.data(), blob.image);
  EXPECT_EQ(matching.size(), blob.image_len);
  infr_plan_report report{};
  ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));
  EXPECT_EQ(2U, report.external_count);
  EXPECT_EQ(24U, report.external_bytes);
  EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_HINT_MATCH), report.hint_state);
  EXPECT_EQ(0U, report.hint_mismatch_mask);

  const Bytes mismatching = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_PLAN, 0U, plan_hint(4U, 2U, 128U)},
  });
  ASSERT_EQ(INFR_OK, infr_blob_graph_open(mismatching.data(), static_cast<std::uint32_t>(mismatching.size()),
                                          &blob));
  report = {};
  ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));
  EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_HINT_MISMATCH), report.hint_state);
  EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_HINT_MISMATCH_SLOT_COUNT) |
                static_cast<std::uint32_t>(INFR_PLAN_HINT_MISMATCH_NODE_COUNT) |
                static_cast<std::uint32_t>(INFR_PLAN_HINT_MISMATCH_WORKSPACE_BYTES),
            report.hint_mismatch_mask);

  const Bytes no_hint = build_container({{INFR_SECTION_GRAPH, 1U, graph_header_v2()}});
  ASSERT_EQ(INFR_OK, infr_blob_graph_open(no_hint.data(), static_cast<std::uint32_t>(no_hint.size()), &blob));
  report = {};
  ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));
  EXPECT_EQ(0U, report.external_count);
  EXPECT_EQ(0U, report.external_bytes);
  EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_HINT_NONE), report.hint_state);

  Bytes bad = table;
  bad[0] ^= 0xFFU;
  const Bytes malformed = build_container({
      {INFR_SECTION_GRAPH, 1U, graph_header_v2()},
      {INFR_SECTION_TENSORS, 0U, bad},
  });
  ASSERT_EQ(INFR_OK, infr_blob_graph_open(malformed.data(), static_cast<std::uint32_t>(malformed.size()), &blob));
  report = {};
  EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));

  const Bytes bare = graph_header_v2();
  ASSERT_EQ(INFR_OK, infr_blob_graph_open(bare.data(), static_cast<std::uint32_t>(bare.size()), &blob));
  EXPECT_EQ(0U, blob.container);
  report = {};
  ASSERT_EQ(INFR_OK, infr_blob_graph_plan_report(&blob, nullptr, &report, nullptr));
  EXPECT_EQ(static_cast<std::uint32_t>(INFR_PLAN_HINT_NONE), report.hint_state);
}
