// The convolution's reverse -- the one row worth the most: giving `conv2d` a backward moves 22
// models from "can run" to "has something to learn" (`.github/project/grad_coverage_gate.py
// --next`).
//
// 卷积的反向——最值钱的那一行：给 `conv2d` 一个反向，会让 22 个模型从"能跑"变成"有东西可学"
// （`.github/project/grad_coverage_gate.py --next`）。
//
// All three partials are checked **separately**, because they fail differently: `dB` is a sum that
// a wrong loop bound leaves short, `dW` is a correlation that a transposed filter layout makes
// plausible-but-mirrored, and `dX` is a scatter that a channel/pixel index swap makes wrong only in
// the interior. Each is compared against a difference taken through `sum(seed * y)`.
//
// 三份偏导**分别**核对，因为它们出错的方式不同：`dB` 是一个求和，循环边界写错就会少一块；`dW` 是
// 一次相关，滤波器布局转置会让它"看起来合理但是镜像的"；`dX` 是一次 scatter，通道/像素索引写反
// 只会在内部元素上错。每一份都对 `sum(seed * y)` 的差分比。
//
// The step is `1e-2` scaled by the value, and the seed is small and distinct, for the reason
// measured in `grad_slice_pad.cpp`: a weighted sum differentiated at `h = 1e-3` loses the tolerance
// to float cancellation alone. The tolerance is the harness's.
//
// 步长是随数值缩放的 `1e-2`，种子小而互不相同，理由与 `grad_slice_pad.cpp` 里量到的一样：加权和
// 在 `h = 1e-3` 下仅浮点相消就会吃掉容差。容差仍用骨架那一个。
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

#include "grad_fd.hpp"

namespace {

constexpr uint32_t kActivationBytes = 16384U;

/* One dense case and one depthwise case, both small enough that every element can be checked by
 * hand if a difference ever disagrees.
 *
 * 一个普通卷积用例、一个逐通道用例，都小到足以在差分不一致时逐个元素手算。
 */
struct ConvCase {
    const char* op;
    uint32_t in_h, in_w, in_c;
    uint32_t kh, kw, out_c;
    uint32_t stride, pad;
    uint32_t groups;
    std::vector<float> x;
    std::vector<float> w;
    std::vector<float> bias;
};

/* 3x3x2 input, 2x2 kernel, 2 output channels, stride 1, no padding: 2x2 output, one element per
 * output pixel and channel. Groups 1.
 *
 * 3x3x2 输入、2x2 核、2 个输出通道、步长 1、无填充：输出 2x2，每个输出像素每通道一个元素。groups=1。
 */
const ConvCase kDense = {
    "conv2d",
    3U,
    3U,
    2U,
    2U,
    2U,
    2U,
    1U,
    0U,
    1U,
    {0.5F, -0.4F, 0.3F, 0.8F, -0.6F, 0.2F, 0.7F, -0.9F, 0.4F, 0.15F, -0.25F, 0.35F, -0.45F, 0.55F, -0.65F, 0.75F,
     -0.85F, 0.95F},
    {0.6F, -0.5F, 0.4F, 0.3F, -0.2F, 0.1F, 0.45F, -0.35F, 0.25F, 0.15F, -0.05F, 0.55F, 0.65F, -0.75F, 0.85F, -0.95F},
    {0.2F, -0.3F},
};

/* 3x3x2 input, 2x2 kernel, 2 output channels with one group per channel: depthwise, multiplier 1.
 * Same element count as the dense case on purpose -- if the two reverses were swapped, the shapes
 * alone would not reveal it.
 *
 * 3x3x2 输入、2x2 核、2 个输出通道、每通道一组：逐通道，倍率 1。元素数刻意与普通用例相同——若两个
 * 反向被接反，光看形状发现不了。
 */
const ConvCase kDepthwise = {
    "dwconv2d",
    3U,
    3U,
    2U,
    2U,
    2U,
    2U,
    1U,
    0U,
    2U,
    {0.5F, -0.4F, 0.3F, 0.8F, -0.6F, 0.2F, 0.7F, -0.9F, 0.4F, 0.15F, -0.25F, 0.35F, -0.45F, 0.55F, -0.65F, 0.75F,
     -0.85F, 0.95F},
    /* **Eight** elements, not sixteen: with one group per channel the filter's fourth axis is
     * `in_per_group == 1`, so `out_c * kh * kw * 1`. The first version of this fixture copied the
     * dense case's sixteen, and the extra eight went straight over the next slot's buffer --
     * `memcpy` into a slot is the caller's promise, so the graph cannot catch it, and the failure
     * surfaced as "the ninth weight's gradient is wrong".
     *
     * **八个**元素而不是十六个：每个通道一组时滤波器第四轴是 `in_per_group == 1`，即
     * `out_c * kh * kw * 1`。本夹具的第一版照抄了普通用例的十六个，多出来的八个直接写进了下一个槽
     * 的缓冲——往槽里 `memcpy` 是调用方的承诺，图抓不到，于是失败表现为"第九个权重的梯度错了"。 */
    {0.6F, -0.5F, 0.4F, 0.3F, -0.2F, 0.1F, 0.45F, -0.35F},
    {0.2F, -0.3F},
};

/* The three operand slots plus the output, with the filter in `[out_c, kh, kw, in_per_group]` --
 * the layout `build_conv_plan` documents, not the exporter's.
 *
 * 三个操作数槽加输出槽，滤波器按 `[out_c, kh, kw, in_per_group]`——`build_conv_plan` 写下的布局，
 * 不是导出器的那个。
 */
struct Built {
    infr_graph_slot slots[4] = {};
    infr_graph_node node{};
    infr_conv2d_params params{};
    uint32_t inputs[3] = {0U, 1U, 2U};
    uint32_t outputs[1] = {3U};
    std::vector<float> y;

    explicit Built(const ConvCase& probe) {
        const uint32_t out_h = ((probe.in_h + (2U * probe.pad) - probe.kh) / probe.stride) + 1U;
        const uint32_t out_w = ((probe.in_w + (2U * probe.pad) - probe.kw) / probe.stride) + 1U;
        const uint32_t in_per_group = probe.in_c / probe.groups;
        const uint32_t x_dims[4] = {1U, probe.in_h, probe.in_w, probe.in_c};
        const uint32_t w_dims[4] = {probe.out_c, probe.kh, probe.kw, in_per_group};
        const uint32_t b_dims[1] = {probe.out_c};
        const uint32_t y_dims[4] = {1U, out_h, out_w, probe.out_c};
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[0].shape, 4U, x_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[1].shape, 4U, w_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[2].shape, 1U, b_dims));
        EXPECT_EQ(INFR_OK, infr_shape_init(&slots[3].shape, 4U, y_dims));
        for (uint32_t slot = 0U; slot < 4U; ++slot) {
            slots[slot].dtype = INFR_DTYPE_F32;
        }
        slots[0].elem_count = probe.in_h * probe.in_w * probe.in_c;
        slots[1].elem_count = probe.out_c * probe.kh * probe.kw * in_per_group;
        slots[2].elem_count = probe.out_c;
        slots[3].elem_count = out_h * out_w * probe.out_c;
        y.assign(slots[3].elem_count, 0.0F);
        /* What this fixture copies in must fit the slots it declares: a `memcpy` longer than a slot
         * spills into the next one's buffer, and nothing downstream can tell.
         *
         * 本夹具拷进去的东西必须装得进它声明的槽：比槽长的 `memcpy` 会溢进下一个槽的缓冲，而下游
         * 没有任何东西看得出来。 */
        EXPECT_EQ(slots[0].elem_count, probe.x.size());
        EXPECT_EQ(slots[1].elem_count, probe.w.size());
        EXPECT_EQ(slots[2].elem_count, probe.bias.size());

        params.kernel_h = probe.kh;
        params.kernel_w = probe.kw;
        params.stride_h = probe.stride;
        params.stride_w = probe.stride;
        params.pad_h = probe.pad;
        params.pad_w = probe.pad;
        params.in_channels = probe.in_c;
        params.out_channels = probe.out_c;
        params.groups = probe.groups;

        node.op = probe.op;
        node.inputs = inputs;
        node.input_count = 3U;
        node.outputs = outputs;
        node.output_count = 1U;
        node.params = &params;
    }
};

/* Seed for the output slot: small and **distinct per position**, so a `dX` that landed one pixel
 * off cannot agree on the sum, and so small that the weighted sum stays near 1 (the cancellation
 * argument again).
 *
 * 输出槽的种子：小，且**逐位置互不相同**，于是"偏一个像素"的 `dX` 不可能在总和上对得上；小到让
 * 加权和停在 1 附近（还是那条相消的理由）。
 */
std::vector<float> seed_for(const ConvCase& probe, uint32_t out_count) {
    std::vector<float> seed(out_count, 0.0F);
    for (uint32_t i = 0U; i < out_count; ++i) {
        seed[i] = 0.05F * static_cast<float>(i + 1U) * ((i % 2U) == 0U ? 1.0F : -1.0F);
    }
    (void)probe;
    return seed;
}

struct Regions {
    std::vector<uint8_t> activation_storage = std::vector<uint8_t>(kActivationBytes, 0U);
    std::vector<uint8_t> workspace_storage = std::vector<uint8_t>(2048U, 0U);
    infr_activation_region activation{};
    infr_workspace workspace{};

    Regions() {
        EXPECT_EQ(INFR_OK, infr_activation_init(&activation, activation_storage.data(), activation_storage.size()));
        EXPECT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()));
    }
};

/* One forward + one seeded reverse over the three given operand buffers.
 *
 * 在给定的三个操作数缓冲上跑一次前向加一次带种子的反向。 */
void run(const ConvCase& probe, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b,
         std::vector<float>* gradients) {
    Built built(probe);
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, built.slots, 4U, &built.node, 1U, &regions.workspace,
                                       &regions.activation, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), x.data(), x.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), w.data(), w.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), b.data(), b.size() * sizeof(float));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    const std::vector<float> seed = seed_for(probe, built.slots[3].elem_count);
    auto* seed_slot = static_cast<float*>(infr_graph_grad_data(&graph, 3U));
    for (uint32_t i = 0U; i < seed.size(); ++i) {
        seed_slot[i] = seed[i];
    }
    EXPECT_EQ(INFR_OK, infr_graph_backward(&graph));
    if (gradients != nullptr) {
        gradients->clear();
        for (uint32_t slot = 0U; slot < 3U; ++slot) {
            const auto* grad = static_cast<const float*>(infr_graph_grad_data(&graph, slot));
            gradients->insert(gradients->end(), grad, grad + built.slots[slot].elem_count);
        }
    }
}

/* `sum(seed * y)` after one forward.
 *
 * 一次前向之后的 `sum(seed * y)`。 */
float value_of(const ConvCase& probe, const std::vector<float>& x, const std::vector<float>& w,
               const std::vector<float>& b) {
    Built built(probe);
    Regions regions;
    infr_graph graph{};
    EXPECT_EQ(INFR_OK, infr_graph_init(&graph, INFR_GRAPH_GRAD, built.slots, 4U, &built.node, 1U, &regions.workspace,
                                       &regions.activation, nullptr));
    std::memcpy(infr_graph_slot_data(&graph, 0U), x.data(), x.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 1U), w.data(), w.size() * sizeof(float));
    std::memcpy(infr_graph_slot_data(&graph, 2U), b.data(), b.size() * sizeof(float));
    EXPECT_EQ(INFR_OK, infr_graph_forward(&graph));
    const std::vector<float> seed = seed_for(probe, built.slots[3].elem_count);
    const auto* y = static_cast<const float*>(infr_graph_slot_data(&graph, 3U));
    float total = 0.0F;
    for (uint32_t i = 0U; i < seed.size(); ++i) {
        total += seed[i] * y[i];
    }
    return total;
}

/* `which`: 0 perturbs the input, 1 the filter, 2 the bias.
 *
 * `which`：0 扰动输入、1 扰动滤波器、2 扰动偏置。 */
void expect_matches_difference(const ConvCase& probe, uint32_t which) {
    std::vector<float> x = probe.x;
    std::vector<float> w = probe.w;
    std::vector<float> b = probe.bias;
    std::vector<float> gradients;
    run(probe, x, w, b, &gradients);

    const uint32_t offset = which == 0U ? 0U
                                        : (which == 1U ? static_cast<uint32_t>(probe.x.size())
                                                       : static_cast<uint32_t>(probe.x.size() + probe.w.size()));
    std::vector<float>& target = which == 0U ? x : (which == 1U ? w : b);
    for (uint32_t i = 0U; i < target.size(); ++i) {
        const float magnitude = std::fabs(target[i]) > 1.0F ? std::fabs(target[i]) : 1.0F;
        const float h = 1e-2F * magnitude;
        std::vector<float> up = target;
        std::vector<float> down = target;
        up[i] += h;
        down[i] -= h;
        const float plus = which == 0U ? value_of(probe, up, w, b)
                                       : (which == 1U ? value_of(probe, x, up, b) : value_of(probe, x, w, up));
        const float minus = which == 0U ? value_of(probe, down, w, b)
                                        : (which == 1U ? value_of(probe, x, down, b) : value_of(probe, x, w, down));
        const float difference = (plus - minus) / (2.0F * h);
        EXPECT_LE(grad_fd::relative_error(gradients[offset + i], difference), grad_fd::kTolerance)
            << "operand " << which << " element " << i;
    }
}

} // namespace

TEST(ComposedGrad, DenseConvIsDifferentiableInAllThreePartials) {
    expect_matches_difference(kDense, 0U);
    expect_matches_difference(kDense, 1U);
    expect_matches_difference(kDense, 2U);

    /* `dB` exactly: every output element contributes once, so channel `co`'s partial is the seed's
     * sum over that channel's positions -- added in the same order the reverse walks them, which
     * makes this an equality rather than a tolerance.
     *
     * 精确的 `dB`：每个输出元素贡献一次，所以通道 `co` 的偏导就是种子在该通道各位置上的和——按反向
     * 走查的同一顺序相加，于是这是一次相等而不是一个容差。 */
    std::vector<float> gradients;
    run(kDense, kDense.x, kDense.w, kDense.bias, &gradients);
    const uint32_t out_count = 2U * 2U * kDense.out_c;
    const std::vector<float> seed = seed_for(kDense, out_count);
    for (uint32_t co = 0U; co < kDense.out_c; ++co) {
        float expected = 0.0F;
        for (uint32_t position = 0U; position < out_count / kDense.out_c; ++position) {
            expected += seed[(position * kDense.out_c) + co];
        }
        const float actual = gradients[static_cast<uint32_t>(kDense.x.size() + kDense.w.size()) + co];
        EXPECT_EQ(expected, actual) << "bias element " << co;
    }

    /* And the check that a mirrored filter layout fails: `dW` for the *second* output channel must
     * be the correlation of the input with that channel's own seeds, not with the first's.
     *
     * 以及一条"滤波器布局镜像会失败"的检查：**第二个**输出通道的 `dW` 必须是输入与它自己的那些种子
     * 的相关，而不是与第一个通道的相关。 */
    const uint32_t in_per_group = kDense.in_c / kDense.groups;
    const uint32_t weight_stride = kDense.kh * kDense.kw * in_per_group;
    for (uint32_t k = 0U; k < weight_stride; ++k) {
        EXPECT_NE(gradients[static_cast<uint32_t>(kDense.x.size()) + k],
                  gradients[static_cast<uint32_t>(kDense.x.size()) + weight_stride + k])
            << "the two filters must not share a gradient at tap " << k;
    }
}

TEST(ComposedGrad, DepthwiseConvIsDifferentiableInAllThreePartials) {
    expect_matches_difference(kDepthwise, 0U);
    expect_matches_difference(kDepthwise, 1U);
    expect_matches_difference(kDepthwise, 2U);
}
