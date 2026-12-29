// Shared container-byte builders for the container unit tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

#include <infinfer/format/container.h>

inline std::vector<std::uint8_t> bytes_of(std::initializer_list<int> values) {
  std::vector<std::uint8_t> out;
  out.reserve(values.size());
  for (int value : values) {
    out.push_back(static_cast<std::uint8_t>(value));
  }
  return out;
}

inline void put16(std::vector<std::uint8_t> &out, std::size_t at, std::uint16_t value) {
  std::memcpy(out.data() + at, &value, sizeof value);
}

inline void put32(std::vector<std::uint8_t> &out, std::size_t at, std::uint32_t value) {
  std::memcpy(out.data() + at, &value, sizeof value);
}

inline void put64(std::vector<std::uint8_t> &out, std::size_t at, std::uint64_t value) {
  std::memcpy(out.data() + at, &value, sizeof value);
}

struct SectionSpec {
  std::uint32_t type;
  std::uint32_t flags;
  std::vector<std::uint8_t> payload;
};

inline std::vector<std::uint8_t> build(const std::vector<SectionSpec> &sections) {
  const std::size_t header_size =
      INFR_CONTAINER_HEADER_FIXED + (INFR_CONTAINER_SECTION_STRIDE * sections.size());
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
          infr_container_crc32(sections[i].payload.data(),
                               static_cast<std::uint32_t>(sections[i].payload.size())));
  }
  return out;
}

inline std::vector<std::uint8_t> graph_payload(std::initializer_list<int> body) {
  std::vector<std::uint8_t> payload = {'I', 'N', 'F', 'R', 'K', 'A', 'T', '\0'};
  const std::vector<std::uint8_t> tail = bytes_of(body);
  payload.insert(payload.end(), tail.begin(), tail.end());
  return payload;
}

inline infr_status open_with(const std::vector<std::uint8_t> &bytes, const char **why) {
  infr_container container{};
  return infr_container_open(&container, bytes.data(), static_cast<std::uint32_t>(bytes.size()), why);
}
