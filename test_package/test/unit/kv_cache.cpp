// Conan::ImportStart
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/runtime/kv_cache.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file kv_cache.cpp
 *
 * @brief [en] The KV region is layout arithmetic over caller memory: the byte
 * count is the product of the shape, the key and value pointers land where the
 * layout says, and `reset` gives back the same capacity it started with.
 * @brief [zh]
 * KV 区是调用方内存上的布局算术：字节数是形状的乘积，键与值指针落在布局说的地方，
 * 而 `reset` 交还的容量与开始时一样。
 * @note [en] What each case is buying (`PLAN-IE-ABSORB-2026-12-11.md` §7
 * B2-①): the arithmetic case is the only place a wrong stride can show up before
 * a decode silently reads its neighbour's keys; the reset case pins IE's third
 * constraint -- "reset only zeroes, capacity is kept" -- because the tempting
 * simplification (reset frees and the next init re-allocates) would make every
 * token re-pay the allocation, and nothing in a single-shot test would notice.
 * @note [zh] 每个用例买到什么（`PLAN-IE-ABSORB-2026-12-11.md` §7 B2-①）：算术
 * 用例是"步长算错"在解码静默读邻居的键之前唯一能露面的地方；reset 用例钉住 IE 的第三条
 * 约束——"reset 只清零，容量保留"——因为那个诱人的简化（reset 释放、下次 init 再分配）
 * 会让每个 token 重新付一遍分配的账，而任何单次运行的测试都不会察觉。
 * @note [en] No case measures allocations: the module has no allocator to
 * instrument, so the guarantee is proven structurally -- every pointer handed
 * back is inside the caller's own buffer, which the pointer case asserts against
 * `base` and `bytes`.
 * @note [zh] 没有用例去计量分配：本模块没有可插桩的分配器，所以该保证是用结构证明的
 * ——交还的每个指针都落在调用方自己的缓冲区之内，指针用例正是拿 `base` 与 `bytes`
 * 断言这一点。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kLayer = 0U;

struct Shape {
    std::uint32_t layers;
    std::uint32_t kv_heads;
    std::uint32_t head_dim;
    std::uint32_t max_seq;
    std::uint32_t elem_size;
};

std::size_t block_of(const Shape& shape) {
    return static_cast<std::size_t>(shape.max_seq) * shape.head_dim * shape.elem_size;
}

} // namespace

TEST(KvCache, BytesAreTheProductOfTheShape) {
    const Shape fp32{2U, 4U, 8U, 16U, 4U};
    EXPECT_EQ(2U * 2U * 4U * 16U * 8U * 4U,
              infr_kv_cache_bytes(fp32.layers, fp32.kv_heads, fp32.head_dim, fp32.max_seq, fp32.elem_size));
    const Shape tightest{1U, 1U, 1U, 1U, 1U};
    /* Two elements for one head: one key and one value.
   *
   * 一个头两个元素：一个键、一个值。 */
    EXPECT_EQ(2U, infr_kv_cache_bytes(tightest.layers, tightest.kv_heads, tightest.head_dim, tightest.max_seq,
                                      tightest.elem_size));

    /* Int8 is a quarter of fp32 over the same shape, not a different stride.
   *
   * 同一形状下 int8 是 fp32 的四分之一，而不是另一种步长。 */
    EXPECT_EQ(infr_kv_cache_bytes(fp32.layers, fp32.kv_heads, fp32.head_dim, fp32.max_seq, 4U) / 4U,
              infr_kv_cache_bytes(fp32.layers, fp32.kv_heads, fp32.head_dim, fp32.max_seq, 1U));

    /* A zero axis has no region, and neither does an element size nothing can run.
   *
   * 零轴没有区域，谁也跑不了的元素大小同样没有。 */
    EXPECT_EQ(0U, infr_kv_cache_bytes(0U, 4U, 8U, 16U, 4U));
    EXPECT_EQ(0U, infr_kv_cache_bytes(2U, 0U, 8U, 16U, 4U));
    EXPECT_EQ(0U, infr_kv_cache_bytes(2U, 4U, 0U, 16U, 4U));
    EXPECT_EQ(0U, infr_kv_cache_bytes(2U, 4U, 8U, 0U, 4U));
    EXPECT_EQ(0U, infr_kv_cache_bytes(2U, 4U, 8U, 16U, 3U));

    /* The product must fit in 32 bits: a byte count that wrapped would let init
   * accept a buffer that is smaller than the shape it describes.
   *
   * 乘积必须放进 32 位：回绕的字节数会让 init 接受一块比它所描述的形状更小的缓冲。 */
    EXPECT_EQ(0U, infr_kv_cache_bytes(65536U, 65536U, 65536U, 65536U, 4U));
}

TEST(KvCache, KeyAndValuePointersFollowTheLayout) {
    const Shape shape{2U, 2U, 4U, 8U, 4U};
    const std::uint32_t needed =
        infr_kv_cache_bytes(shape.layers, shape.kv_heads, shape.head_dim, shape.max_seq, shape.elem_size);
    ASSERT_EQ(2U * 2U * 2U * 8U * 4U * 4U, needed);
    std::vector<std::uint8_t> buffer(needed + 16U, 0xABU);

    infr_kv_cache cache{};
    ASSERT_EQ(INFR_OK, infr_kv_cache_init(&cache, buffer.data(), buffer.size(), shape.layers, shape.kv_heads,
                                          shape.head_dim, shape.max_seq, shape.elem_size));
    EXPECT_EQ(needed, cache.bytes);
    EXPECT_EQ(0U, cache.length);

    const std::size_t block = block_of(shape);
    const std::size_t key_plane = static_cast<std::size_t>(shape.kv_heads) * block;
    for (std::uint32_t layer = 0U; layer < shape.layers; ++layer) {
        for (std::uint32_t head = 0U; head < shape.kv_heads; ++head) {
            const std::size_t at = ((static_cast<std::size_t>(layer) * 2U * shape.kv_heads) + head) * block;
            auto* keys = static_cast<std::uint8_t*>(infr_kv_cache_k(&cache, layer, head));
            auto* values = static_cast<std::uint8_t*>(infr_kv_cache_v(&cache, layer, head));
            ASSERT_NE(nullptr, keys);
            ASSERT_NE(nullptr, values);
            /* Every pointer is inside the caller's buffer and lands where the layout
       * says: that is the zero-allocation guarantee, asserted instead of
       * assumed. The value plane of a layer follows the layer's **whole** key
       * plane, which is what `[L][2][Hkv]` means.
       *
       * 每个指针都在调用方缓冲区之内、且落在布局说的地方：这就是零分配的保证，被断言而
       * 不是被假设。一层的值面紧随该层**整块**键面之后，这正是 `[L][2][Hkv]` 的含义。 */
            EXPECT_EQ(buffer.data() + at, keys) << "layer " << layer << " head " << head;
            EXPECT_EQ(keys + key_plane, values);
            EXPECT_GE(keys, buffer.data());
            EXPECT_LT(keys, buffer.data() + needed);
            /* The last value block ends exactly at the end of the region: nothing
       * spills past it and nothing is left over.
       *
       * 最后一个值块恰好结束在区域末尾：没有东西漫出去，也没有剩余。 */
            if ((layer + 1U == shape.layers) && (head + 1U == shape.kv_heads)) {
                EXPECT_EQ(buffer.data() + needed, values + block);
            }
        }
    }

    /* Out of range answers NULL rather than a pointer that happens to be inside
   * the buffer -- "layer 2 of 2" is a bug in the caller, not a place to write.
   *
   * 越界答 NULL，而不是一个恰好落在缓冲区内的指针——"2 层中的第 2 层"是调用方的
   * bug，不是可以写的地方。 */
    EXPECT_EQ(nullptr, infr_kv_cache_k(&cache, shape.layers, kLayer));
    EXPECT_EQ(nullptr, infr_kv_cache_k(&cache, kLayer, shape.kv_heads));
    EXPECT_EQ(nullptr, infr_kv_cache_v(&cache, shape.layers, kLayer));
    EXPECT_EQ(nullptr, infr_kv_cache_v(&cache, kLayer, shape.kv_heads));

    /* The sentinel past the region is untouched: init writes the caller's buffer
   * only through its own declared bytes, and here it writes nothing at all.
   *
   * 区域之后的岗哨字节未被触碰：init 只会在自己声明的字节里写调用方的缓冲，而这里它
   * 一个字节都不写。 */
    for (std::size_t at = needed; at < buffer.size(); ++at) {
        ASSERT_EQ(0xABU, buffer[at]) << "byte " << at;
    }
}

TEST(KvCache, ResetZeroesAndKeepsCapacity) {
    const Shape shape{1U, 1U, 2U, 4U, 1U};
    const std::uint32_t needed =
        infr_kv_cache_bytes(shape.layers, shape.kv_heads, shape.head_dim, shape.max_seq, shape.elem_size);
    ASSERT_EQ(2U * 4U * 2U * 1U, needed);
    std::vector<std::uint8_t> buffer(needed, 0U);

    infr_kv_cache cache{};
    ASSERT_EQ(INFR_OK, infr_kv_cache_init(&cache, buffer.data(), buffer.size(), shape.layers, shape.kv_heads,
                                          shape.head_dim, shape.max_seq, shape.elem_size));

    /* A decode wrote something everywhere and the length moved forward.
   *
   * 一次解码把整片都写过，长度也往前走了。 */
    std::memset(buffer.data(), 0x5AU, needed);
    cache.length = 3U;

    ASSERT_EQ(INFR_OK, infr_kv_cache_reset(&cache));
    EXPECT_EQ(0U, cache.length);
    /* Capacity and shape are the ones init handed out, not zeroes and not
   * re-derived from anything.
   *
   * 容量与形状就是 init 交出的那些，既不是零，也不是从别处重算来的。 */
    EXPECT_EQ(static_cast<std::size_t>(needed), cache.bytes);
    EXPECT_EQ(shape.max_seq, cache.max_seq);
    EXPECT_EQ(shape.elem_size, cache.elem_size);
    EXPECT_EQ(buffer.data(), cache.base);
    for (std::size_t at = 0; at < needed; ++at) {
        ASSERT_EQ(0U, buffer[at]) << "byte " << at;
    }

    /* Still usable after a reset: the pointers are the same ones, so a decoder
   * that cached nothing between tokens keeps working. One head, so the value
   * plane starts one block in.
   *
   * reset 之后仍可用：指针还是同一批，于是 token 之间什么都没缓存的解码器继续工作。
   * 只有一个头，所以值面从一整块之后开始。 */
    EXPECT_EQ(buffer.data(), infr_kv_cache_k(&cache, 0U, 0U));
    EXPECT_EQ(buffer.data() + 8U, infr_kv_cache_v(&cache, 0U, 0U));
    std::memset(buffer.data(), 0x33U, needed);
    ASSERT_EQ(INFR_OK, infr_kv_cache_reset(&cache));
    EXPECT_EQ(0U, buffer[needed - 1U]);
}

TEST(KvCache, InitNamesItsRefusals) {
    std::vector<std::uint8_t> buffer(64U, 0U);
    infr_kv_cache cache{};

    /* fp16 is a schedule question, and the answer is "not yet" (P2-1), not "your
   * typo".
   *
   * fp16 是排期问题，答案是"还没有"（P2-1），不是"你打错了"。 */
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_kv_cache_init(&cache, buffer.data(), buffer.size(), 1U, 1U, 2U, 4U, 2U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kv_cache_init(&cache, buffer.data(), buffer.size(), 1U, 1U, 2U, 4U, 3U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kv_cache_init(&cache, buffer.data(), buffer.size(), 0U, 1U, 2U, 4U, 4U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kv_cache_init(&cache, buffer.data(), buffer.size(), 1U, 1U, 2U, 0U, 4U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kv_cache_init(nullptr, buffer.data(), buffer.size(), 1U, 1U, 2U, 4U, 4U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kv_cache_init(&cache, nullptr, buffer.size(), 1U, 1U, 2U, 4U, 4U));

    /* One byte short is one byte short: the shape needs 1*2*1*4*2*4 = 64 bytes.
   *
   * 少一个字节就是少一个字节：该形状需要 1*2*1*4*2*4 = 64 字节。 */
    EXPECT_EQ(64U, infr_kv_cache_bytes(1U, 1U, 2U, 4U, 4U));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL,
              infr_kv_cache_init(&cache, buffer.data(), buffer.size() - 1U, 1U, 1U, 2U, 4U, 4U));
    EXPECT_EQ(INFR_OK, infr_kv_cache_init(&cache, buffer.data(), buffer.size(), 1U, 1U, 2U, 4U, 4U));

    /* A shape whose byte count does not fit in 32 bits is not a shape: init
   * must name it instead of accepting a size that wrapped.
   *
   * 字节数放不进 32 位的形状不是形状：init 必须点名，而不是接受一个回绕的尺寸。 */
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kv_cache_init(&cache, buffer.data(), static_cast<std::size_t>(1) << 40,
                                                            65536U, 65536U, 65536U, 65536U, 4U));

    /* A region that survived nothing still answers NULL rather than dereferencing
   * a null base.
   *
   * 什么都没绑定的区域仍答 NULL，而不是解引用空 base。 */
    infr_kv_cache empty{};
    EXPECT_EQ(nullptr, infr_kv_cache_k(&empty, 0U, 0U));
    EXPECT_EQ(nullptr, infr_kv_cache_v(&empty, 0U, 0U));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_kv_cache_reset(nullptr));
}
