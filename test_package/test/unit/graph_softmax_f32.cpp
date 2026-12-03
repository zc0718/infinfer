// Conan::ImportStart
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] `infr_softmax_f32`: the normalisation itself, its numerical guard, and the axis.
 * @brief [zh] `infr_softmax_f32`：归一化本身、它的数值护栏，以及轴。
 * @note [en] Three things are worth a test here. The values against a hand computation, because a
 *            softmax that forgets to divide still looks monotonic. The large-logit case, because
 *            the whole reason `shift` exists is that `expf` overflows above ~88 and a fixture with
 *            small numbers would never notice its absence. And an axis that is not the last one,
 *            because the gather stride is the only shape-dependent line in the operator.
 * @note [zh] 这里值得测三件事。数值要对着手算，因为一个忘了除的 softmax 依然单调。大 logit 的
 *            用例要有，因为 `shift` 存在的全部理由是 `expf` 超过约 88 会溢出，而小数字的
 *            夹具永远发现不了它缺席。轴不能只测末轴，因为 gather 的步长是这个算子里唯一
 *            依赖 shape 的一行。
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

} // namespace

TEST(GraphSoftmaxF32, NormalisesTheLastAxis) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {2U, 3U};
    std::vector<float> in = {1.0F, 2.0F, 3.0F, 10.0F, 10.0F, 10.0F};
    infr_tensor input = make_tensor(in.data(), 2U, dims);
    std::vector<float> out(6U, -1.0F);
    infr_tensor output = make_tensor(out.data(), 2U, dims);
    infr_softmax_params params{};
    params.axis = 1U;

    float bytes[8] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&input, &params, &output, &ws));

    /* Hand computation: exp(x - max) / sum, with max = 3 for the first row. */
    const float e0 = std::exp(-2.0F);
    const float e1 = std::exp(-1.0F);
    const float e2 = 1.0F;
    const float denom = e0 + e1 + e2;
    EXPECT_NEAR(e0 / denom, out[0], 1e-6F);
    EXPECT_NEAR(e1 / denom, out[1], 1e-6F);
    EXPECT_NEAR(e2 / denom, out[2], 1e-6F);
    /* A constant row is uniform, which is the case a missing subtraction would still pass -- so it
     * is here to pin the second row, not as the only evidence. */
    EXPECT_NEAR(1.0F / 3.0F, out[3], 1e-6F);
    EXPECT_NEAR(1.0F / 3.0F, out[4], 1e-6F);
    EXPECT_NEAR(1.0F / 3.0F, out[5], 1e-6F);
}

TEST(GraphSoftmaxF32, LargeLogitsStayFinite) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {1U, 2U};
    std::vector<float> in = {1000.0F, 1001.0F};
    infr_tensor input = make_tensor(in.data(), 2U, dims);
    std::vector<float> out(2U, -1.0F);
    infr_tensor output = make_tensor(out.data(), 2U, dims);
    infr_softmax_params params{};
    params.axis = 1U;

    float bytes[8] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&input, &params, &output, &ws));

    /* Without the max shift this is inf/inf = NaN. */
    ASSERT_TRUE(std::isfinite(out[0]));
    ASSERT_TRUE(std::isfinite(out[1]));
    EXPECT_NEAR(1.0F / (1.0F + std::exp(1.0F)), out[0], 1e-6F);
    EXPECT_NEAR(std::exp(1.0F) / (1.0F + std::exp(1.0F)), out[1], 1e-6F);
}

TEST(GraphSoftmaxF32, NormalisesAnAxisThatIsNotTheLast) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {2U, 3U};
    /* Columns: {0, 0}, {1, 1}, {2, 2} -- so every column is uniform and any stride mistake that
     * mixes columns shows up as a wrong value rather than as a plausible one. */
    std::vector<float> in = {0.0F, 1.0F, 2.0F, 0.0F, 1.0F, 2.0F};
    infr_tensor input = make_tensor(in.data(), 2U, dims);
    std::vector<float> out(6U, -1.0F);
    infr_tensor output = make_tensor(out.data(), 2U, dims);
    infr_softmax_params params{};
    params.axis = 0U;

    float bytes[8] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&input, &params, &output, &ws));

    for (size_t i = 0U; i < out.size(); ++i) {
        EXPECT_NEAR(0.5F, out[i], 1e-6F) << "index " << i;
    }
}

TEST(GraphSoftmaxF32, RefusesWhatItCannotHonour) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {1U, 3U};
    std::vector<float> in = {1.0F, 2.0F, 3.0F};
    infr_tensor input = make_tensor(in.data(), 2U, dims);
    std::vector<float> out(3U, 0.0F);
    infr_tensor output = make_tensor(out.data(), 2U, dims);
    infr_softmax_params params{};
    params.axis = 1U;

    float bytes[8] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));

    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_f32(nullptr, &params, &output, &ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_f32(&input, nullptr, &output, &ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_f32(&input, &params, nullptr, &ws));
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_f32(&input, &params, &output, nullptr));

    infr_softmax_params bad_axis = params;
    bad_axis.axis = 2U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_f32(&input, &bad_axis, &output, &ws));

    const uint32_t wrong[2] = {3U, 1U};
    infr_tensor mismatched = make_tensor(out.data(), 2U, wrong);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_softmax_f32(&input, &params, &mismatched, &ws));

    /* int8 joined on 2026-12-03 (G-338), so an int8 tensor alone is no longer the refusal case.
     * What is refused is a **mixed** pair: a conversion per element is a different operator.
     *
     * int8 于 2026-12-03 加入，所以单独一个 int8 张量不再是拒绝用例。被拒的是**混 dtype**
     * 的一对：逐元素转换属于另一个算子。 */
    infr_tensor non_f32 = make_tensor(in.data(), 2U, dims);
    non_f32.dtype = INFR_DTYPE_I8;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_f32(&non_f32, &params, &output, &ws));

    infr_tensor non_f32_out = make_tensor(out.data(), 2U, dims);
    non_f32_out.dtype = INFR_DTYPE_I8;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_f32(&input, &params, &non_f32_out, &ws));

    float tiny[2] = {};
    infr_workspace small{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&small, tiny, sizeof(tiny)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_softmax_f32(&input, &params, &output, &small));
}

/* int8 joined the operator on 2026-12-03 (G-338) as the restricted row-wise cell from G-328. The
 * kernel's bytes are pinned bitwise in `kernel_parity_softmax_row.cpp`; what these cases pin is
 * the operator's share of the contract -- gathering the rows, scattering them back, and the
 * output-convention check that turns "the model wants a different encoding" into a refusal rather
 * than into plausible-looking wrong bytes.
 *
 * int8 于 2026-12-03 加入，即 G-328 的受限逐行格。内核的字节在 `kernel_parity_softmax_row.cpp`
 * 里逐位钉住了；这里钉的是算子负责的那部分契约——把行 gather 出来、再 scatter 回去，以及
 * 「模型想要另一种编码」必须变成拒绝、而不是看起来合理的错字节。 */

namespace {

infr_tensor make_tensor_i8(int8_t* data, uint32_t rank, const uint32_t* dims, infr_quant_kind kind, float scale,
                           int32_t zero_point) {
    infr_tensor t{};
    t.data = data;
    t.dtype = INFR_DTYPE_I8;
    t.quant.kind = kind;
    t.quant.scale = scale;
    t.quant.zero_point = zero_point;
    t.shape.rank = static_cast<uint8_t>(rank);
    t.shape.elem_count = 1U;
    for (uint32_t a = 0U; a < rank; ++a) {
        t.shape.dims[a] = dims[a];
        t.shape.elem_count *= dims[a];
    }
    return t;
}

/* The TFLite softmax output convention the int8 body emits. */
constexpr float kSoftmaxOutputScale = 1.0F / 256.0F;

} // namespace

TEST(GraphSoftmaxInt8, NormalisesContiguousRowsAndPutsTheMassOnTheMaximum) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {2U, 3U};
    /* Row 0 has a clear maximum at index 2; row 1 is flat, so its three outputs must be equal. */
    std::vector<int8_t> in = {-12, -5, 7, 3, 3, 3};
    infr_tensor input = make_tensor_i8(in.data(), 2U, dims, INFR_QUANT_PER_TENSOR, 0.125F, -3);
    std::vector<int8_t> out(6U, -1);
    infr_tensor output = make_tensor_i8(out.data(), 2U, dims, INFR_QUANT_PER_TENSOR, kSoftmaxOutputScale, -128);
    infr_softmax_params params{};
    params.axis = 1U;

    float bytes[16] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&input, &params, &output, &ws));

    /* The maximum does not necessarily own all 255 levels -- here the runner-up is only 1.5
     * `e`-units away -- so what is asserted is the ordering and the sum, not a byte the row's
     * shape does not imply. The "owns 255" case is pinned in the kernel's own test. */
    EXPECT_LT(static_cast<int>(out[0]), static_cast<int>(out[1]));
    EXPECT_LT(static_cast<int>(out[1]), static_cast<int>(out[2]));
    EXPECT_GT(static_cast<int>(out[2]), 0) << "a row this concentrated must put real mass on its max";

    /* A flat row is uniform, and the three bytes are the same number. */
    EXPECT_EQ(out[3], out[4]);
    EXPECT_EQ(out[4], out[5]);

    /* Each row's probabilities sum to 1 within one quantisation step: (byte + 128) / 256. */
    for (int row = 0; row < 2; ++row) {
        int total = 0;
        for (int i = 0; i < 3; ++i) {
            total += static_cast<int>(out[(row * 3) + i]) + 128;
        }
        EXPECT_NEAR(256, total, 3) << "row " << row << " does not sum to one";
    }
    EXPECT_EQ(0U, infr_workspace_used(&ws));
}

TEST(GraphSoftmaxInt8, GathersStridedRowsForAnAxisThatIsNotTheLast) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {2U, 3U};
    /* Columns are {0, 5}, {10, 10} and {20, 15}; the operator normalises each column. The
     * expected bytes come from the row kernel on the gathered column, which is the piece the
     * operator is responsible for. */
    std::vector<int8_t> in = {0, 10, 20, 5, 10, 15};
    infr_tensor input = make_tensor_i8(in.data(), 2U, dims, INFR_QUANT_PER_TENSOR, 0.25F, 0);
    std::vector<int8_t> out(6U, -1);
    infr_tensor output = make_tensor_i8(out.data(), 2U, dims, INFR_QUANT_PER_TENSOR, kSoftmaxOutputScale, -128);
    infr_softmax_params params{};
    params.axis = 0U;

    float bytes[16] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));
    ASSERT_EQ(INFR_OK, infr_softmax_f32(&input, &params, &output, &ws));

    const infr_kernel_desc* row = infr_kernel_find("softmax_row", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, INFR_TIER_SCALAR);
    ASSERT_NE(nullptr, row);
    for (uint32_t column = 0U; column < 3U; ++column) {
        const int8_t gathered[2] = {in[column], in[3U + column]};
        int8_t want[2] = {0, 0};
        const void* row_inputs[1] = {gathered};
        void* row_output[1] = {want};
        ASSERT_EQ(INFR_OK, row->fn(row_inputs, row_output, 2U, &input.quant));
        EXPECT_EQ(want[0], out[column]) << "column " << column << " row 0";
        EXPECT_EQ(want[1], out[3U + column]) << "column " << column << " row 1";
    }
}

TEST(GraphSoftmaxInt8, RefusesAnOutputEncodingItCannotProduce) {
    ASSERT_EQ(INFR_OK, infr_kernel_init());
    const uint32_t dims[2] = {1U, 2U};
    std::vector<int8_t> in = {0, 4};

    float bytes[16] = {};
    infr_workspace ws{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&ws, bytes, sizeof(bytes)));
    infr_softmax_params params{};
    params.axis = 1U;

    std::vector<int8_t> out(2U, 0);
    infr_tensor good_out = make_tensor_i8(out.data(), 2U, dims, INFR_QUANT_PER_TENSOR, kSoftmaxOutputScale, -128);

    /* Unquantised int8 input: softmax over raw bytes has no meaning. */
    infr_tensor none_in = make_tensor_i8(in.data(), 2U, dims, INFR_QUANT_NONE, 0.0F, 0);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_f32(&none_in, &params, &good_out, &ws));

    infr_tensor good_in = make_tensor_i8(in.data(), 2U, dims, INFR_QUANT_PER_TENSOR, 0.5F, -3);
    EXPECT_EQ(INFR_OK, infr_softmax_f32(&good_in, &params, &good_out, &ws));

    /* A different zero point, a different scale, and an unquantised output are all encodings
     * this body cannot produce -- each one is refused instead of written wrong. */
    infr_tensor other_zp = make_tensor_i8(out.data(), 2U, dims, INFR_QUANT_PER_TENSOR, kSoftmaxOutputScale, -127);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_f32(&good_in, &params, &other_zp, &ws));

    infr_tensor other_scale = make_tensor_i8(out.data(), 2U, dims, INFR_QUANT_PER_TENSOR, 1.0F / 255.0F, -128);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_f32(&good_in, &params, &other_scale, &ws));

    infr_tensor none_out = make_tensor_i8(out.data(), 2U, dims, INFR_QUANT_NONE, 0.0F, 0);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_softmax_f32(&good_in, &params, &none_out, &ws));

    /* Two bytes of aligned scratch cannot hold the two rows of two bytes the int8 path needs. */
    alignas(4) uint8_t tiny[2] = {};
    infr_workspace small{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&small, tiny, sizeof(tiny)));
    EXPECT_EQ(INFR_ERR_BUFFER_TOO_SMALL, infr_softmax_f32(&good_in, &params, &good_out, &small));
}
