// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include <infinfer/format/container.h>
#include <infinfer/runtime/backend.h>
// Conan::ImportEnd

namespace {

/* The blob is a **persisted, untrusted** input, so the tests that matter are
 * the ones that hand it bad bytes. Each case builds a blob, breaks exactly one
 * field, repairs the CRC, and asserts the import is refused -- repairing the
 * CRC is the point: without it every negative case would pass for the same
 * reason (the checksum), and the fingerprint and sanity rules would never be
 * exercised.
 *
 * blob
 * 是**持久化的、不可信的**输入，所以要紧的测试是"把坏字节交给它"的那些。每个用例构造一个
 * blob、只破坏一个字段、再把 CRC 修好，然后断言导入被拒绝——修 CRC
 * 才是关键：不修的话每个负例都会
 * 因为同一个原因（校验和）通过，指纹与合理性规则就永远没被跑到。
 */

constexpr uint32_t kOffVersion = 4;
constexpr uint32_t kOffSchema = 12;
constexpr uint32_t kOffArch = 16;
constexpr uint32_t kOffCpus = 20;
constexpr uint32_t kOffWorkers = 24;
constexpr uint32_t kOffMinMacs = 28;
constexpr uint32_t kOffCrc = 36;

void put_u32(std::vector<uint8_t> &b, uint32_t at, uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) {
    b[at + i] = static_cast<uint8_t>((v >> (8U * i)) & 0xFFU);
  }
}

void put_u64(std::vector<uint8_t> &b, uint32_t at, uint64_t v) {
  for (unsigned i = 0; i < 8; ++i) {
    b[at + i] = static_cast<uint8_t>((v >> (8U * i)) & 0xFFU);
  }
}

uint16_t get_u16(const std::vector<uint8_t> &b, uint32_t at) {
  return static_cast<uint16_t>(static_cast<uint16_t>(b[at]) |
                               (static_cast<uint16_t>(b[at + 1U]) << 8));
}

uint32_t get_u32(const std::vector<uint8_t> &b, uint32_t at) {
  uint32_t v = 0;
  for (unsigned i = 0; i < 4; ++i) {
    v |= static_cast<uint32_t>(b[at + i]) << (8U * i);
  }
  return v;
}

/* Recompute the trailing CRC so a negative case fails for its own reason, not
 * for the checksum. 重算尾部 CRC，让负例因为自己的原因失败，而不是因为校验和。
 */
void fix_crc(std::vector<uint8_t> &b) {
  put_u32(b, kOffCrc, infr_container_crc32(b.data(), kOffCrc));
}

std::vector<uint8_t> fresh_blob() {
  std::vector<uint8_t> blob(INFR_BACKEND_POLICY_BLOB_SIZE, 0U);
  const size_t written = infr_backend_policy_export(blob.data(), blob.size());
  EXPECT_EQ(static_cast<size_t>(INFR_BACKEND_POLICY_BLOB_SIZE), written);
  return blob;
}

/* The compiled-in default, captured before any case changes it: the cases that
 * assert "a rejected blob leaves the default in force" need the value that was
 * in force, not a number typed twice.
 * 编译内置默认值，在任何用例改动它之前取好：断言"被拒绝的 blob
 * 让默认值继续生效"的用例需要的是 当时生效的那个值，而不是再手打一遍的数字。 */
uint64_t compiled_gate() {
  infr_backend_policy_reset();
  return infr_backend_conv2d_f32_pool_min_macs();
}

} // namespace

TEST(BackendPolicyBlob, ExportAsksForAFixedSize) {
  EXPECT_EQ(static_cast<size_t>(INFR_BACKEND_POLICY_BLOB_SIZE),
            infr_backend_policy_export(nullptr, 0));

  /* A short buffer gets the size back and not one byte written: a caller that
   * guessed the capacity must not be handed a half-written blob.
   * "没有任何字节被写入" is checked with a canary, because a function that
   * writes nothing and one that writes zeroes look the same afterwards.
   *
   * 缓冲区不够时只回尺寸、一个字节也不写：猜错容量的调用方不该拿到写了一半的
   * blob。用哨兵字节检查
   * "没有字节被写入"——只写零的函数与什么都不写的函数在事后看起来一样。 */
  std::vector<uint8_t> short_buffer(INFR_BACKEND_POLICY_BLOB_SIZE - 1U, 0xA5U);
  const std::vector<uint8_t> before = short_buffer;
  EXPECT_EQ(
      static_cast<size_t>(INFR_BACKEND_POLICY_BLOB_SIZE),
      infr_backend_policy_export(short_buffer.data(), short_buffer.size()));
  EXPECT_EQ(before, short_buffer);
}

TEST(BackendPolicyBlob, TheEnvelopeNamesItself) {
  infr_backend_policy_reset();
  const std::vector<uint8_t> blob = fresh_blob();
  ASSERT_EQ(static_cast<size_t>(INFR_BACKEND_POLICY_BLOB_SIZE), blob.size());
  EXPECT_EQ('I', blob[0]);
  EXPECT_EQ('P', blob[1]);
  EXPECT_EQ('O', blob[2]);
  EXPECT_EQ('L', blob[3]);
  EXPECT_EQ(static_cast<uint16_t>(INFR_BACKEND_POLICY_BLOB_VERSION),
            get_u16(blob, kOffVersion));
  EXPECT_EQ(0U, get_u16(blob, 6U))
      << "the reserved field must be zero, so an unknown flag is a refusal";
  EXPECT_EQ(infr_container_crc32(blob.data(), kOffCrc), get_u32(blob, kOffCrc));
}

TEST(BackendPolicyBlob, ARoundTripKeepsTheDecision) {
  const uint64_t gate = compiled_gate();
  const std::vector<uint8_t> blob = fresh_blob();
  EXPECT_EQ(INFR_OK, infr_backend_policy_import(blob.data(), blob.size()));
  EXPECT_EQ(gate, infr_backend_conv2d_f32_pool_min_macs());
  EXPECT_LE(infr_backend_conv2d_f32_pool_threads(), 8U)
      << "the compiled-in policy caps the pool; see the width sweep in xnnpack_policy.c";
  infr_backend_policy_reset();
}

TEST(BackendPolicyBlob, ABadCrcIsRefused) {
  const uint64_t gate = compiled_gate();
  std::vector<uint8_t> blob = fresh_blob();
  blob[kOffMinMacs] = static_cast<uint8_t>(
      blob[kOffMinMacs] ^ 0xFFU); /* CRC left stale on purpose */
  EXPECT_EQ(INFR_ERR_UNSUPPORTED,
            infr_backend_policy_import(blob.data(), blob.size()));
  EXPECT_EQ(gate, infr_backend_conv2d_f32_pool_min_macs())
      << "a refused blob must not move the gate";
}

TEST(BackendPolicyBlob, AForeignFingerprintIsRefused) {
  const uint64_t gate = compiled_gate();
  std::vector<uint8_t> blob = fresh_blob();
  put_u32(blob, kOffCpus, get_u32(blob, kOffCpus) + 1U);
  fix_crc(blob);
  EXPECT_EQ(INFR_ERR_UNSUPPORTED,
            infr_backend_policy_import(blob.data(), blob.size()))
      << "a blob measured on a different CPU count describes a different "
         "crossover";
  EXPECT_EQ(gate, infr_backend_conv2d_f32_pool_min_macs());
}

TEST(BackendPolicyBlob, AStaleSchemaIsRefused) {
  const uint64_t gate = compiled_gate();
  std::vector<uint8_t> blob = fresh_blob();
  put_u32(blob, kOffSchema, get_u32(blob, kOffSchema) + 1U);
  fix_crc(blob);
  EXPECT_EQ(INFR_ERR_UNSUPPORTED,
            infr_backend_policy_import(blob.data(), blob.size()))
      << "a table measured under another methodology is not this methodology's "
         "answer";
  EXPECT_EQ(gate, infr_backend_conv2d_f32_pool_min_macs());
}

TEST(BackendPolicyBlob, MoreWorkersThanCpusIsRefused) {
  const uint64_t gate = compiled_gate();
  std::vector<uint8_t> blob = fresh_blob();
  put_u32(blob, kOffWorkers, get_u32(blob, kOffCpus) + 8U);
  fix_crc(blob);
  EXPECT_EQ(INFR_ERR_UNSUPPORTED,
            infr_backend_policy_import(blob.data(), blob.size()));
  EXPECT_EQ(gate, infr_backend_conv2d_f32_pool_min_macs());
}

TEST(BackendPolicyBlob, AZeroGateIsRefused) {
  const uint64_t gate = compiled_gate();
  std::vector<uint8_t> blob = fresh_blob();
  put_u64(blob, kOffMinMacs, 0U);
  fix_crc(blob);
  EXPECT_EQ(INFR_ERR_UNSUPPORTED,
            infr_backend_policy_import(blob.data(), blob.size()))
      << "every convolution taking the pool is not a measurement, it is a zero";
  EXPECT_EQ(gate, infr_backend_conv2d_f32_pool_min_macs());
}

TEST(BackendPolicyBlob, AWrongLengthIsAnArgumentError) {
  const std::vector<uint8_t> blob = fresh_blob();
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_backend_policy_import(nullptr, blob.size()));
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_backend_policy_import(blob.data(), blob.size() - 1U));
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_backend_policy_import(blob.data(), blob.size() + 1U));
}

/* The end-to-end shape a provisioning tool uses: build a blob that carries
 * **this device's** answer, adopt it, and see the decision move -- then forget
 * it and see the compiled default come back.
 * 配网工具用的端到端形状：构造一个携带**本设备**答案的
 * blob、采用它、看着决策移动；再忘掉它， 看着编译内置的默认值回来。 */
TEST(BackendPolicyBlob, AnAdoptedBlobMovesTheDecisionAndResetForgetsIt) {
  const uint64_t gate = compiled_gate();
  const uint64_t other = gate / 3U + 1U;
  ASSERT_GT(other, 0U);
  ASSERT_NE(gate, other);

  std::vector<uint8_t> blob = fresh_blob();
  put_u64(blob, kOffMinMacs, other);
  put_u32(blob, kOffWorkers, 2U);
  fix_crc(blob);

  ASSERT_EQ(INFR_OK, infr_backend_policy_import(blob.data(), blob.size()));
  EXPECT_EQ(other, infr_backend_conv2d_f32_pool_min_macs());
  EXPECT_EQ(2U, infr_backend_conv2d_f32_pool_threads());
  EXPECT_EQ(0, infr_backend_conv2d_f32_use_pool(other - 1U));
  EXPECT_EQ(1, infr_backend_conv2d_f32_use_pool(other));

  infr_backend_policy_reset();
  EXPECT_EQ(gate, infr_backend_conv2d_f32_pool_min_macs());
  EXPECT_LE(infr_backend_conv2d_f32_pool_threads(), 8U)
      << "the compiled-in policy caps the pool; see the width sweep in xnnpack_policy.c";
}
