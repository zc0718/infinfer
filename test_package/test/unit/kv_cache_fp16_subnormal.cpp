// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*
 * The KV cache stores binary16 with denormals flushed, but reads must decode
 * every bit pattern exactly: a caller can hand-fill the region. The shared
 * converter fixed an off-by-one exponent in the old local reader for subnormal
 * halves, and these two cases pin the storage policy and the exact read path.
 *
 * KV cache 写入 binary16 时刷掉非规格化数，但读取必须精确解码每一种位模式：
 * 调用方可以亲手填这块区域。共享转换器修掉了旧本地读取器对非规格化半精度数
 * 的指数差一错误；下面两条用例钉住存储策略与精确读取路径。
 */

namespace {

constexpr std::uint32_t kElems = 8U;

infr_kv_cache make_cache(std::vector<std::uint8_t> *storage) {
    storage->assign(infr_kv_cache_bytes(1U, 1U, 4U, 2U, 2U), 0U);
    infr_kv_cache cache{};
    EXPECT_EQ(INFR_OK, infr_kv_cache_init(&cache, storage->data(), storage->size(), 1U, 1U, 4U, 2U, 2U));
    return cache;
}

} // namespace

TEST(KvCacheFp16, ReadsHandFilledSubnormalsExactly) {
    std::vector<std::uint8_t> storage;
    infr_kv_cache cache = make_cache(&storage);
    auto *plane = static_cast<std::uint16_t *>(infr_kv_cache_k(&cache, 0U, 0U));
    ASSERT_NE(nullptr, plane);
    plane[0] = 0x0001U;
    plane[1] = 0x03FFU;
    plane[2] = 0x0400U;
    plane[3] = 0x8001U;

    std::vector<float> values(kElems, 0.0F);
    ASSERT_EQ(INFR_OK, infr_kv_cache_plane_load_f32(&cache, plane, values.data()));
    EXPECT_FLOAT_EQ(std::ldexp(1.0F, -24), values[0]);
    EXPECT_FLOAT_EQ(1023.0F * std::ldexp(1.0F, -24), values[1]);
    EXPECT_FLOAT_EQ(std::ldexp(1.0F, -14), values[2]);
    EXPECT_FLOAT_EQ(-std::ldexp(1.0F, -24), values[3]);
}

TEST(KvCacheFp16, StoreFlushesSubnormalsButKeepsNormals) {
    std::vector<std::uint8_t> storage;
    infr_kv_cache cache = make_cache(&storage);
    auto *plane = static_cast<std::uint16_t *>(infr_kv_cache_k(&cache, 0U, 0U));
    ASSERT_NE(nullptr, plane);

    std::vector<float> values(kElems, 0.0F);
    values[0] = std::ldexp(1.0F, -24);
    values[1] = std::ldexp(1.0F, -14);
    values[2] = 1.0F;
    ASSERT_EQ(INFR_OK, infr_kv_cache_plane_store_f32(&cache, plane, values.data()));
    EXPECT_EQ(0x0000U, plane[0]);
    EXPECT_EQ(0x0400U, plane[1]);
    EXPECT_EQ(0x3C00U, plane[2]);
}
