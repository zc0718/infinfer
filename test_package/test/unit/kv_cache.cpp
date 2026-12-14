// Conan::ImportStart
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/runtime/graph.h>
#include <infinfer/runtime/kv_cache.h>
#include <infinfer/runtime/workspace.h>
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

    /* fp16 used to be a schedule question -- the answer was "not yet", not "your typo". It is a
   * region now, because the two conversion routines give a reader floats, so the only sizes left
   * are the three the format has and 3 is a typo after all.
   *
   * fp16 曾经是排期问题——答案是"还没有"，不是"你打错了"。现在它是一块区域，因为那两个转换例程
   * 能给出 float，于是只剩格式真正拥有的三个尺寸，而 3 终究是笔误。 */
    EXPECT_EQ(INFR_OK, infr_kv_cache_init(&cache, buffer.data(), buffer.size(), 1U, 1U, 2U, 4U, 2U));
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

TEST(KvCache, Fp16IsHalfTheBytesAndThePlaneRoundTrips) {
    /* fp16 is a **storage** decision: the region is half the bytes and the numbers read back
     * unchanged for every value a half can hold. The bit patterns are checked against the canonical
     * encodings, so a converter that agreed with itself would still be caught.
     *
     * fp16 是**存储**决定：区域只有一半字节，而一个半精度能表示的值读回来一字不差。位模式对的是
     * 规范编码，于是"与自己一致"的转换器照样会被抓住。 */
    const std::uint32_t fp32_bytes = infr_kv_cache_bytes(1U, 1U, 4U, 2U, 4U);
    const std::uint32_t fp16_bytes = infr_kv_cache_bytes(1U, 1U, 4U, 2U, 2U);
    EXPECT_EQ(64U, fp32_bytes) << "1 layer * 2 planes * 1 head * 2 slots * 4 dims * 4 bytes";
    EXPECT_EQ(fp32_bytes / 2U, fp16_bytes);

    std::vector<std::uint8_t> storage(fp16_bytes, 0U);
    infr_kv_cache cache{};
    ASSERT_EQ(INFR_OK, infr_kv_cache_init(&cache, storage.data(), storage.size(), 1U, 1U, 4U, 2U, 2U));
    EXPECT_EQ(2U, cache.elem_size);

    const std::vector<float> values{1.0F, -2.0F, 0.5F, 3.25F, 0.0F, -0.0F, 65504.0F, -1.5F};
    ASSERT_EQ(8U, values.size());
    ASSERT_EQ(INFR_OK, infr_kv_cache_plane_store_f32(&cache, infr_kv_cache_k(&cache, 0U, 0U), values.data()));

    const auto* halves = static_cast<const std::uint16_t*>(infr_kv_cache_k(&cache, 0U, 0U));
    ASSERT_NE(nullptr, halves);
    EXPECT_EQ(0x3C00U, halves[0]) << "1.0";
    EXPECT_EQ(0xC000U, halves[1]) << "-2.0";
    EXPECT_EQ(0x3800U, halves[2]) << "0.5";
    EXPECT_EQ(0x4280U, halves[3]) << "3.25";
    EXPECT_EQ(0x0000U, halves[4]) << "+0.0";
    EXPECT_EQ(0x8000U, halves[5]) << "-0.0";
    EXPECT_EQ(0x7BFFU, halves[6]) << "the largest finite half";
    EXPECT_EQ(0xBE00U, halves[7]) << "-1.5";

    std::vector<float> back(values.size(), 0.0F);
    ASSERT_EQ(INFR_OK, infr_kv_cache_plane_load_f32(&cache, infr_kv_cache_k(&cache, 0U, 0U), back.data()));
    for (std::size_t i = 0; i < values.size(); ++i) {
        EXPECT_EQ(values[i], back[i]) << "element " << i;
    }
}

TEST(KvCache, AThirdElementSizeIsARefusalNotAScheduleQuestion) {
    /* `elem_size` 2 used to answer UNSUPPORTED because nothing could read the region. It can now, so
     * the only sizes left are the three the format has -- and 3 is a typo, not a plan.
     *
     * `elem_size` 为 2 曾经答 UNSUPPORTED，因为没人能读那块区域。现在能读了，于是只剩格式真正拥有的
     * 三个尺寸——而 3 是笔误，不是计划。 */
    EXPECT_EQ(0U, infr_kv_cache_bytes(1U, 1U, 4U, 2U, 3U));
    std::vector<std::uint8_t> storage(64U, 0U);
    infr_kv_cache cache{};
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              infr_kv_cache_init(&cache, storage.data(), storage.size(), 1U, 1U, 4U, 2U, 3U));

    /* An int8 region takes neither conversion: its bytes are quantised against a scale the region
     * does not carry, so both routines refuse rather than reinterpret.
     *
     * int8 区两种转换都不接：它的字节按一个本区域不携带的 scale 量化，于是两个例程都拒绝，而不是
     * 重新解释。 */
    infr_kv_cache quantised{};
    ASSERT_EQ(INFR_OK, infr_kv_cache_init(&quantised, storage.data(), storage.size(), 1U, 1U, 4U, 2U, 1U));
    const std::vector<float> values(8, 0.5F);
    std::vector<float> back(8, 0.0F);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_kv_cache_plane_store_f32(&quantised, infr_kv_cache_k(&quantised, 0U, 0U), values.data()));
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_kv_cache_plane_load_f32(&quantised, infr_kv_cache_k(&quantised, 0U, 0U), back.data()));
}

TEST(KvCache, AttentionOverFp16StoredKeysAgreesWithFp32StoredOnes) {
    /* The whole point of fp16 KV: attention is unchanged because the routine is handed floats. This
     * case builds the same K/V twice -- once stored as fp32, once as fp16 and read back -- and holds
     * the two answers to `1e-3`. That tolerance is the fixture's, not the format's: every value here
     * is exactly representable as a half, so the only difference the two paths can show is one the
     * test would have to invent.
     *
     * fp16 KV 的全部要义：attention 不变，因为例程拿到的是 float。本用例把同一份 K/V 建两次——一次按
     * fp32 存、一次按 fp16 存再读回——并把两个答案扣在 `1e-3` 内。那个容差属于夹具而不属于格式：
     * 这里每个值都能被半精度精确表示，所以两条路能出现的差别只可能是用例自己编出来的。 */
    const std::uint32_t heads = 2U;
    const std::uint32_t positions = 2U;
    const std::uint32_t dim = 4U;
    const std::vector<float> q{1.0F,  0.0F,   0.5F,  -1.0F, 0.25F, 1.0F, -0.5F, 2.0F,
                               0.75F, -0.25F, 1.25F, 0.5F,  -1.5F, 0.5F, 0.0F,  1.0F};
    std::vector<float> k(positions * dim);
    std::vector<float> v(positions * dim);
    for (std::uint32_t i = 0; i < positions * dim; ++i) {
        k[i] = static_cast<float>(static_cast<int>(i % 5U) - 2) * 0.5F;
        v[i] = static_cast<float>(static_cast<int>(i % 3U) - 1) * 0.25F;
    }

    infr_attention_params params{};
    params.heads = heads;
    params.scale = 0.5F;
    params.causal = 0U;

    infr_shape q_shape{};
    infr_shape kv_shape{};
    const std::uint32_t q_dims[3] = {heads, positions, dim};
    const std::uint32_t kv_dims[3] = {1U, positions, dim};
    ASSERT_EQ(INFR_OK, infr_shape_init(&q_shape, 3U, q_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&kv_shape, 3U, kv_dims));

    /* One helper per storage size: the fp32 cache hands its plane back as it is, the fp16 one goes
     * through the conversion, and everything downstream is the same code.
     *
     * 每个存储尺寸一个助手：fp32 缓存把平面原样交回，fp16 那份经过转换，而下游是同一条代码。 */
    const auto run_with = [&](std::uint32_t elem_size) {
        std::vector<std::uint8_t> storage(infr_kv_cache_bytes(1U, 1U, dim, positions, elem_size), 0U);
        infr_kv_cache cache{};
        EXPECT_EQ(INFR_OK,
                  infr_kv_cache_init(&cache, storage.data(), storage.size(), 1U, 1U, dim, positions, elem_size));
        EXPECT_EQ(INFR_OK, infr_kv_cache_plane_store_f32(&cache, infr_kv_cache_k(&cache, 0U, 0U), k.data()));
        EXPECT_EQ(INFR_OK, infr_kv_cache_plane_store_f32(&cache, infr_kv_cache_v(&cache, 0U, 0U), v.data()));
        std::vector<float> k_read(k.size(), 0.0F);
        std::vector<float> v_read(v.size(), 0.0F);
        EXPECT_EQ(INFR_OK, infr_kv_cache_plane_load_f32(&cache, infr_kv_cache_k(&cache, 0U, 0U), k_read.data()));
        EXPECT_EQ(INFR_OK, infr_kv_cache_plane_load_f32(&cache, infr_kv_cache_v(&cache, 0U, 0U), v_read.data()));

        std::vector<float> out(q.size(), 0.0F);
        std::vector<float> q_copy(q);
        infr_tensor q_t{};
        infr_tensor k_t{};
        infr_tensor v_t{};
        infr_tensor out_t{};
        EXPECT_EQ(INFR_OK, infr_tensor_init(&q_t, q_copy.data(), INFR_DTYPE_F32, &q_shape));
        EXPECT_EQ(INFR_OK, infr_tensor_init(&k_t, k_read.data(), INFR_DTYPE_F32, &kv_shape));
        EXPECT_EQ(INFR_OK, infr_tensor_init(&v_t, v_read.data(), INFR_DTYPE_F32, &kv_shape));
        EXPECT_EQ(INFR_OK, infr_tensor_init(&out_t, out.data(), INFR_DTYPE_F32, &q_shape));
        alignas(8) std::uint8_t workspace_bytes[128] = {};
        infr_workspace workspace{};
        EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));
        EXPECT_EQ(INFR_OK, infr_attention_f32(&q_t, &k_t, &v_t, &params, &out_t, &workspace));
        return out;
    };

    const std::vector<float> as_fp32 = run_with(4U);
    const std::vector<float> as_fp16 = run_with(2U);
    ASSERT_EQ(as_fp32.size(), as_fp16.size());
    for (std::size_t i = 0; i < as_fp32.size(); ++i) {
        EXPECT_NEAR(as_fp32[i], as_fp16[i], 1e-3F) << "element " << i;
    }
}
