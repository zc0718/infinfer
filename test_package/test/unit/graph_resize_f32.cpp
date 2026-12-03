// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] `infr_resize_f32`: the case that matters is the integer upscale real models emit.
 * @brief [zh] `infr_resize_f32`：要紧的是真实模型实际用的整数上采样。
 * @note [en] Two things are asserted beyond the values. The integer mapping is checked against
 *            hand-computed source indices, because a float-scaled mapping agrees on small extents
 *            and would pass a sloppier test. The cost is checked by counting `copy` calls: an
 *            upscale of two must cost fewer than one call per output, and the count is stated
 *            exactly so a regression that splits runs shows up as a number, not as "still fast".
 * @note [zh] 除了数值，还断言两件事。整数映射要对着手算的源下标检查，因为浮点比例映射在小
 *            尺寸上与它一致，写成松一点的测试就会通过。代价靠数 `copy` 调用：2 倍上采样必须
 *            低于每输出一次，而且把次数写死，这样把段拆碎的回退会显示成一个数字，
 *            而不是"看起来还快"。
 * @since 0.1.0
 */

namespace {

infr_tensor make_tensor(float* data, uint32_t rank, const uint32_t* dims) {
    infr_tensor t{};
    t.data = data;
    t.dtype = INFR_DTYPE_F32;
    t.quant.kind = INFR_QUANT_NONE;
    t.shape.rank = static_cast<uint8_t>(rank);
    t.shape.elem_count = 1U;
    for (uint32_t a = 0U; a < rank; ++a) {
        t.shape.dims[a] = dims[a];
        t.shape.elem_count *= dims[a];
    }
    return t;
}

/* Value at (h, w, c) of an NHWC fixture: unique per coordinate and readable by eye. */
float nhwc_value(uint32_t h, uint32_t w, uint32_t c) {
    return 100.0F * static_cast<float>(h) + 10.0F * static_cast<float>(w) + static_cast<float>(c);
}

std::vector<float> make_nhwc(uint32_t h, uint32_t w, uint32_t c) {
    std::vector<float> v(static_cast<size_t>(h) * w * c);
    size_t p = 0U;
    for (uint32_t y = 0U; y < h; ++y) {
        for (uint32_t x = 0U; x < w; ++x) {
            for (uint32_t ch = 0U; ch < c; ++ch) {
                v[p++] = nhwc_value(y, x, ch);
            }
        }
    }
    return v;
}

infr_resize_params nearest_params(uint32_t rank, const int64_t* out_dims) {
    infr_resize_params p{};
    p.rank = rank;
    p.mode = INFR_RESIZE_NEAREST;
    for (uint32_t a = 0U; a < rank; ++a) {
        p.out_dims[a] = out_dims[a];
    }
    return p;
}

/* ---- the cost assertion: fewer calls than output elements ---- */

std::uint32_t g_copy_calls = 0U;

infr_status counting_copy(const void* const* inputs, void* const* outputs, std::uint32_t element_count,
                          const infr_quant* quant) {
    ++g_copy_calls;
    const infr_kernel_desc* row = infr_kernel_find("copy", INFR_DTYPE_F32, INFR_QUANT_NONE, INFR_TIER_SCALAR);
    return row == nullptr ? INFR_ERR_NOT_IMPLEMENTED : row->fn(inputs, outputs, element_count, quant);
}

void install_counting_copy() {
    const infr_kernel_desc shim_row = [] {
        infr_kernel_desc d{};
        d.name = "copy";
        d.dtype = INFR_DTYPE_F32;
        d.quant = INFR_QUANT_NONE;
        d.tier = INFR_TIER_AUTOVEC;
        d.fn = counting_copy;
        return d;
    }();
    ASSERT_EQ(INFR_OK, infr_kernel_register(&shim_row));
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_AUTOVEC));
}

} // namespace

TEST(GraphResizeF32, UpscaleByTwoRepeatsEachSourcePixel) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    std::vector<float> in = make_nhwc(2U, 2U, 1U);
    infr_tensor input = make_tensor(in.data(), 4U, in_dims);

    const int64_t out_dims[4] = {1, 4, 4, 1};
    const infr_resize_params params = nearest_params(4U, out_dims);

    infr_shape shape{};
    ASSERT_EQ(INFR_OK, infr_resize_output_shape(&input.shape, &params, &shape));
    ASSERT_EQ(4U, shape.rank);
    EXPECT_EQ(1U, shape.dims[0]);
    EXPECT_EQ(4U, shape.dims[1]);
    EXPECT_EQ(4U, shape.dims[2]);
    EXPECT_EQ(1U, shape.dims[3]);
    EXPECT_EQ(16U, shape.elem_count);

    std::vector<float> out(16U, -1.0F);
    const uint32_t out_d[4] = {1U, 4U, 4U, 1U};
    infr_tensor output = make_tensor(out.data(), 4U, out_d);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input, &params, &output));

    /* `src = (dst * in) / out` on both spatial axes: [0, 0, 1, 1]. */
    const uint32_t src[4] = {0U, 0U, 1U, 1U};
    size_t p = 0U;
    for (uint32_t y = 0U; y < 4U; ++y) {
        for (uint32_t x = 0U; x < 4U; ++x) {
            EXPECT_FLOAT_EQ(nhwc_value(src[y], src[x], 0U), out[p++]) << "y=" << y << " x=" << x;
        }
    }
}

TEST(GraphResizeF32, DownscalePicksTheTopLeftOfEachBlock) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 4U, 4U, 1U};
    std::vector<float> in = make_nhwc(4U, 4U, 1U);
    infr_tensor input = make_tensor(in.data(), 4U, in_dims);

    const int64_t out_dims[4] = {1, 2, 2, 1};
    const infr_resize_params params = nearest_params(4U, out_dims);
    std::vector<float> out(4U, -1.0F);
    const uint32_t out_d[4] = {1U, 2U, 2U, 1U};
    infr_tensor output = make_tensor(out.data(), 4U, out_d);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input, &params, &output));

    /* Sources are [0, 2] on both axes: the top-left neighbour, which is what floor division says
     * and what the exporters' asymmetric mapping means.
     *
     * 两条轴的源下标都是 [0, 2]：左上邻点，这就是向下取整的说法，也是导出器 asymmetric 映射
     * 的含义。 */
    EXPECT_FLOAT_EQ(nhwc_value(0U, 0U, 0U), out[0]);
    EXPECT_FLOAT_EQ(nhwc_value(0U, 2U, 0U), out[1]);
    EXPECT_FLOAT_EQ(nhwc_value(2U, 0U, 0U), out[2]);
    EXPECT_FLOAT_EQ(nhwc_value(2U, 2U, 0U), out[3]);
}

TEST(GraphResizeF32, IdentityIsBitwiseEqual) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[4] = {1U, 3U, 5U, 4U};
    std::vector<float> in = make_nhwc(3U, 5U, 4U);
    infr_tensor input = make_tensor(in.data(), 4U, dims);

    const int64_t out_dims[4] = {1, 3, 5, 4};
    const infr_resize_params params = nearest_params(4U, out_dims);
    std::vector<float> out(in.size(), -1.0F);
    infr_tensor output = make_tensor(out.data(), 4U, dims);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input, &params, &output));
    EXPECT_EQ(in, out);
}

TEST(GraphResizeF32, RankOneResizesAlongTheOnlyAxis) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[1] = {5U};
    std::vector<float> in = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F};
    infr_tensor input = make_tensor(in.data(), 1U, in_dims);

    const int64_t out_dims[1] = {3};
    const infr_resize_params params = nearest_params(1U, out_dims);
    std::vector<float> out(3U, -1.0F);
    const uint32_t out_d[1] = {3U};
    infr_tensor output = make_tensor(out.data(), 1U, out_d);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input, &params, &output));

    /* `(dst * 5) / 3` = [0, 1, 3]. */
    EXPECT_FLOAT_EQ(0.0F, out[0]);
    EXPECT_FLOAT_EQ(1.0F, out[1]);
    EXPECT_FLOAT_EQ(3.0F, out[2]);
}

TEST(GraphResizeF32, RefusesWhatItCannotHonour) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[4] = {1U, 2U, 2U, 1U};
    std::vector<float> in(4U, 1.0F);
    infr_tensor input = make_tensor(in.data(), 4U, dims);
    std::vector<float> out(16U, 0.0F);
    const uint32_t out_d[4] = {1U, 4U, 4U, 1U};
    infr_tensor output = make_tensor(out.data(), 4U, out_d);
    infr_shape shape{};

    const int64_t good[4] = {1, 4, 4, 1};
    infr_resize_params params = nearest_params(4U, good);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_resize_output_shape(nullptr, &params, &shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_resize_output_shape(&input.shape, nullptr, &shape));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_resize_output_shape(&input.shape, &params, nullptr));

    infr_resize_params zero = nearest_params(4U, good);
    zero.out_dims[2] = 0;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_resize_output_shape(&input.shape, &zero, &shape));

    infr_resize_params wrong_rank = nearest_params(3U, good);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_resize_output_shape(&input.shape, &wrong_rank, &shape));

    infr_resize_params unknown_mode = nearest_params(4U, good);
    unknown_mode.mode = static_cast<infr_resize_mode>(7);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_resize_output_shape(&input.shape, &unknown_mode, &shape));

    /* A shape that disagrees with the request is refused rather than resized into. */
    const uint32_t wrong_out[4] = {1U, 2U, 4U, 1U};
    infr_tensor mismatched = make_tensor(out.data(), 4U, wrong_out);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_resize_f32(&input, &params, &mismatched));

    /* int8 joined on 2026-12-03 (G-337), so what is refused now is a dtype outside fp32/int8
     * and a mixed pair -- the latter because a conversion per element would be a different
     * operator, not a resize.
     *
     * int8 于 2026-12-03 加入，所以现在被拒的是 fp32/int8 之外的 dtype 和混 dtype
     * 的一对——后者是因为逐元素转换属于另一个算子，不是缩放。 */
    infr_tensor i32_in = make_tensor(in.data(), 4U, dims);
    i32_in.dtype = INFR_DTYPE_I32;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_resize_f32(&i32_in, &params, &output));

    infr_tensor i32_out = make_tensor(out.data(), 4U, out_d);
    i32_out.dtype = INFR_DTYPE_I32;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_resize_f32(&input, &params, &i32_out));

    infr_tensor i8_in_float_out = make_tensor(in.data(), 4U, dims);
    i8_in_float_out.dtype = INFR_DTYPE_I8;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_resize_f32(&i8_in_float_out, &params, &output));

    infr_tensor f32_in_i8_out = make_tensor(out.data(), 4U, out_d);
    f32_in_i8_out.dtype = INFR_DTYPE_I8;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_resize_f32(&input, &params, &f32_in_i8_out));

    /* A rank-3 output is refused on rank before any extent is compared. */
    const uint32_t out_rank3[3] = {1U, 4U, 4U};
    std::vector<float> out3(16U, 0.0F);
    infr_tensor wrong_rank_out = make_tensor(out3.data(), 3U, out_rank3);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_resize_f32(&input, &params, &wrong_rank_out));
}

TEST(GraphResizeF32, CostsFewerCallsThanOutputElements) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    install_counting_copy();

    const uint32_t in_dims[4] = {1U, 2U, 2U, 1U};
    std::vector<float> in = make_nhwc(2U, 2U, 1U);
    infr_tensor input = make_tensor(in.data(), 4U, in_dims);
    const int64_t out_dims[4] = {1, 4, 4, 1};
    const infr_resize_params params = nearest_params(4U, out_dims);
    std::vector<float> out(16U, 0.0F);
    const uint32_t out_d[4] = {1U, 4U, 4U, 1U};
    infr_tensor output = make_tensor(out.data(), 4U, out_d);

    g_copy_calls = 0U;
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input, &params, &output));
    EXPECT_EQ(11U, g_copy_calls)
        << "measured, not estimated: the flat source sequence of a 2x2 -> 4x4 upscale splits into "
           "runs of 1, 2, 1, 1, 2, 2, 2, 1, 1, 2, 1 because a repeated source stops a run";
    const double per_element = static_cast<double>(g_copy_calls) / static_cast<double>(out.size());
    EXPECT_LT(per_element, 1.0) << "an upscale must not cost one call per element";
    EXPECT_DOUBLE_EQ(0.6875, per_element);
}

/* int8 joined on 2026-12-03 (G-337). Nothing in the operator looks at the values, so the case
 * that matters is the one that caught the first attempt: the run bookkeeping is in elements and
 * the pointer step is in bytes, and applying the width twice produced `2.9e-39`-shaped garbage
 * on the fp32 path. The upscale below is the same fixture as the fp32 case, in bytes, so a
 * double-scaled pointer shows up as a wrong byte rather than as a plausible number.
 *
 * int8 于 2026-12-03 加入。算子不看值，所以要紧的正是当初弄错的那件事：段的记账按元素、指针
 * 步长按字节，宽度乘两次会在 fp32 路径上产生 `2.9e-39` 那种垃圾。下面的上采样与 fp32 用例
 * 同一个夹具，只是换成字节——指针被双重缩放时会得到一个错字节，而不是一个看起来合理的数。 */

namespace {

infr_tensor make_tensor_i8(int8_t* data, uint32_t rank, const uint32_t* dims) {
    infr_tensor t{};
    t.data = data;
    t.dtype = INFR_DTYPE_I8;
    t.quant.kind = INFR_QUANT_NONE;
    t.shape.rank = static_cast<uint8_t>(rank);
    t.shape.elem_count = 1U;
    for (uint32_t a = 0U; a < rank; ++a) {
        t.shape.dims[a] = dims[a];
        t.shape.elem_count *= dims[a];
    }
    return t;
}

}  // namespace

TEST(GraphResizeInt8, UpscaleByTwoRepeatsEachSourceByte) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 2U, 2U, 2U};
    const uint32_t out_dims[4] = {1U, 4U, 4U, 2U};

    /* Distinct bytes including negatives: a byte-offset bug reads a neighbour or a zero, and
     * both are visible because no two values repeat. */
    std::vector<int8_t> in = {-128, -100, -60, -33, -12, -5, -1, 7};
    std::vector<int8_t> out(static_cast<size_t>(32U), 99);

    infr_tensor input = make_tensor_i8(in.data(), 4U, in_dims);
    infr_tensor output = make_tensor_i8(out.data(), 4U, out_dims);

    const int64_t out_d[4] = {1, 4, 4, 2};
    const infr_resize_params params = nearest_params(4U, out_d);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input, &params, &output));

    /* Nearest with integer mapping: dst_y/2, dst_x/2. */
    for (uint32_t y = 0U; y < 4U; ++y) {
        for (uint32_t x = 0U; x < 4U; ++x) {
            for (uint32_t c = 0U; c < 2U; ++c) {
                const size_t src = ((static_cast<size_t>(y / 2U) * 2U) + (x / 2U)) * 2U + c;
                const size_t dst = ((static_cast<size_t>(y) * 4U) + x) * 2U + c;
                EXPECT_EQ(in[src], out[dst]) << "dst(" << y << "," << x << "," << c << ")";
            }
        }
    }
    /* The last element is the last source byte, which is also the "every output was written"
     * check: the fixture started at 99, a value no input element has. */
    EXPECT_EQ(7, static_cast<int>(out[31U]));
}

TEST(GraphResizeInt8, DownscaleByTwoPicksTheTopLeftByte) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[4] = {1U, 4U, 4U, 1U};
    const uint32_t out_dims[4] = {1U, 2U, 2U, 1U};

    std::vector<int8_t> in = {-128, -100, -60, -33, -12, -5, -1, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    std::vector<int8_t> out(4U, 99);

    infr_tensor input = make_tensor_i8(in.data(), 4U, in_dims);
    infr_tensor output = make_tensor_i8(out.data(), 4U, out_dims);

    const int64_t out_d[4] = {1, 2, 2, 1};
    const infr_resize_params params = nearest_params(4U, out_d);
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input, &params, &output));

    EXPECT_EQ(-128, static_cast<int>(out[0]));
    EXPECT_EQ(-60, static_cast<int>(out[1]));
    EXPECT_EQ(8, static_cast<int>(out[2]));
    EXPECT_EQ(10, static_cast<int>(out[3]));
}

/* G-339: nearest copies bytes, so both sides must agree on the mapping. Same evidence as the other
 * four operators -- TFLite's validator refuses the graph that would otherwise be built.
 *
 * G-339：最近邻复制的是字节，所以两侧对映射必须一致。证据与其余四个算子相同——否则本会被造
 * 出来的那张图，TFLite 的校验器会拒绝。
 */
TEST(GraphResizeInt8, RefusesAnOutputThatSpeaksADifferentMapping) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t in_dims[1] = {2U};
    const uint32_t out_dims[1] = {4U};
    std::vector<int8_t> in = {-3, 7};
    std::vector<int8_t> out(4U, 0);

    infr_tensor input = make_tensor_i8(in.data(), 1U, in_dims);
    input.quant.kind = INFR_QUANT_PER_TENSOR;
    input.quant.scale = 0.25F;
    input.quant.zero_point = -1;

    infr_tensor output = make_tensor_i8(out.data(), 1U, out_dims);
    output.quant = input.quant;
    output.quant.scale = 0.5F;

    const int64_t target[1] = {4};
    const infr_resize_params params = nearest_params(1U, target);

    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_resize_f32(&input, &params, &output));

    output.quant = input.quant;
    ASSERT_EQ(INFR_OK, infr_resize_f32(&input, &params, &output));
    EXPECT_EQ(-3, static_cast<int>(out[0]));
    EXPECT_EQ(7, static_cast<int>(out[3]));
}
