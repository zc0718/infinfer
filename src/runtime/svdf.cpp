// Conan::ImportStart
#include <infinfer/runtime/graph.h>

#include <cstring>

#include "shape_internal.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] SVDF as an L2 composition: a dot product per filter for the activations, then a
 *            multiplication and an addition per term for the time mixing.
 * @brief [zh] SVDF 作为 L2 组合：每个滤波器一次点积算激活值，时间混合则是每项一次乘法加一次加法。
 * @since 0.1.0
 */

/* This is the one operator in the library whose output depends on a previous call, and that is a
 * property of the **state operand**, not of a hidden variable: the caller owns the tensor, hands it
 * in, and gets it advanced. A graph that wants two independent SVDF layers therefore brings two
 * state tensors, and one that reuses a tensor gets exactly what it asked for.
 *
 * 这是本库唯一一个输出依赖上一次调用的算子，而这条性质属于**状态操作数**，不属于隐藏变量：张量由
 * 调用方持有、递进来、被就地推进。于是想要两个独立 SVDF 层的图带两个状态张量，而复用一个张量的图
 * 得到的就是它要的东西。 */

namespace {

struct svdf_plan {
    uint32_t input_size;
    uint32_t num_filters;
    uint32_t num_units;
    uint32_t memory_size;
};

infr_status build_plan(const infr_tensor* input, const infr_tensor* weights_feature, const infr_tensor* weights_time,
                       const infr_tensor* state, const infr_svdf_params* params, const infr_tensor* output,
                       svdf_plan* plan) {
    if (input->shape.rank != 2U || weights_feature->shape.rank != 2U || weights_time->shape.rank != 2U ||
        state->shape.rank != 3U || output->shape.rank != 2U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (params->num_filters == 0U || params->num_units == 0U || params->memory_size == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (input->shape.dims[0] != 1U || output->shape.dims[0] != 1U || state->shape.dims[0] != 1U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (weights_feature->shape.dims[0] != params->num_filters ||
        weights_feature->shape.dims[1] != input->shape.dims[1] || weights_time->shape.dims[0] != params->num_filters ||
        weights_time->shape.dims[1] != params->num_units || state->shape.dims[1] != params->memory_size ||
        state->shape.dims[2] != params->num_filters || output->shape.dims[1] != params->num_units) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    plan->input_size = input->shape.dims[1];
    plan->num_filters = params->num_filters;
    plan->num_units = params->num_units;
    plan->memory_size = params->memory_size;
    return INFR_OK;
}

} // namespace

/**
 * @brief [en] Implements the public `infr_svdf_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_svdf_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_svdf_f32(const infr_tensor* input, const infr_tensor* weights_feature, const infr_tensor* weights_time,
                          const float* bias, infr_tensor* state, const infr_svdf_params* params, infr_tensor* output,
                          infr_workspace* workspace) {
    if (input == nullptr || weights_feature == nullptr || weights_time == nullptr || params == nullptr ||
        state == nullptr || output == nullptr || workspace == nullptr || input->data == nullptr ||
        weights_feature->data == nullptr || weights_time->data == nullptr || state->data == nullptr ||
        output->data == nullptr) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!infr_detail::is_f32(input) || !infr_detail::is_f32(weights_feature) || !infr_detail::is_f32(weights_time) ||
        !infr_detail::is_f32(state) || !infr_detail::is_f32(output)) {
        return INFR_ERR_UNSUPPORTED;
    }
    svdf_plan plan{};
    infr_status status = build_plan(input, weights_feature, weights_time, state, params, output, &plan);
    if (status != INFR_OK) {
        return status;
    }
    status = infr_kernel_init();
    if (status != INFR_OK) {
        return status;
    }
    const infr_kernel_desc* dot = infr_kernel_find_best("fc", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* product = infr_kernel_find_best("mul", INFR_DTYPE_F32, INFR_QUANT_NONE);
    const infr_kernel_desc* sum = infr_kernel_find_best("add", INFR_DTYPE_F32, INFR_QUANT_NONE);
    if (dot == nullptr || product == nullptr || sum == nullptr) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    const size_t mark = infr_workspace_mark(workspace);
    void* activation_raw = nullptr;
    void* unit_raw = nullptr;
    if (infr_workspace_alloc(workspace, (size_t)plan.num_filters * sizeof(float), alignof(float), &activation_raw) !=
            INFR_OK ||
        infr_workspace_alloc(workspace, (size_t)plan.num_units * sizeof(float), alignof(float), &unit_raw) != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return INFR_ERR_BUFFER_TOO_SMALL;
    }
    auto* activation = static_cast<float*>(activation_raw);
    auto* unit = static_cast<float*>(unit_raw);
    const auto* in = static_cast<const float*>(input->data);
    const auto* feature = static_cast<const float*>(weights_feature->data);
    const auto* time = static_cast<const float*>(weights_time->data);
    auto* memory = static_cast<float*>(state->data);
    auto* out = static_cast<float*>(output->data);

    /* The activations first: one dot product per filter, through the registered `fc`.
     *
     * 先算激活值：每个滤波器一次点积，走已注册的 `fc`。 */
    for (uint32_t f = 0U; f < plan.num_filters; ++f) {
        const void* operands[2] = {in, feature + ((size_t)f * plan.input_size)};
        void* dest = &activation[f];
        status = dot->fn(operands, &dest, plan.input_size, nullptr);
        if (status != INFR_OK) {
            goto cleanup;
        }
    }
    /* Then the shift, oldest row dropped: this is the only place in the library that writes to an
     * operand, and it is the contract the header states rather than an optimisation.
     *
     * 然后移位、丢掉最旧的一行：这是本库里唯一会写操作数的地方，而它是头文件写明的契约，不是优化。 */
    if (plan.memory_size > 1U) {
        /* An overlap-safe move, not the plain copy: source and destination overlap here, and a
         * "safer function" rewrite would be the defect. The length is the state the operator owns.
         * 用容忍重叠的搬移而不是普通拷贝：源与目标重叠，改成所谓更安全的函数才是缺陷。长度是算子
         * 自己的那块状态。 */
        std::memmove(memory, memory + (size_t)plan.num_filters, // DevSkim: ignore DS154189
                     (size_t)(plan.memory_size - 1U) * plan.num_filters * sizeof(float));
    }
    std::memcpy(memory + ((size_t)(plan.memory_size - 1U) * plan.num_filters), activation, // DevSkim: ignore DS121708
                (size_t)plan.num_filters * sizeof(float));

    /* Then the time mixing. `weights_time` is `[filter][unit]`, so the operand for one unit is a
     * **strided** column -- which is why this is a per-term multiply and add rather than one dot
     * product. The header says so and calls the transposed layout the obvious follow-up.
     *
     * 然后时间混合。`weights_time` 是 `[滤波器][单元]`，所以一个单元的操作数是一列**跨步**的数据——这
     * 正是这里逐项乘加而不是一次点积的原因。头文件写明了这一点，并把"换成转置布局"记为显而易见的后续。 */
    for (uint32_t u = 0U; u < plan.num_units; ++u) {
        unit[u] = bias == nullptr ? 0.0F : bias[u];
    }
    for (uint32_t m = 0U; m < plan.memory_size; ++m) {
        const float* row = memory + ((size_t)m * plan.num_filters);
        for (uint32_t f = 0U; f < plan.num_filters; ++f) {
            for (uint32_t u = 0U; u < plan.num_units; ++u) {
                const void* product_operands[2] = {&row[f], &time[((size_t)f * plan.num_units) + u]};
                float term = 0.0F;
                void* product_dest = &term;
                status = product->fn(product_operands, &product_dest, 1U, nullptr);
                if (status != INFR_OK) {
                    goto cleanup;
                }
                const void* sum_operands[2] = {&unit[u], &term};
                void* sum_dest = &unit[u];
                status = sum->fn(sum_operands, &sum_dest, 1U, nullptr);
                if (status != INFR_OK) {
                    goto cleanup;
                }
            }
        }
    }
    std::memcpy(out, unit, (size_t)plan.num_units * sizeof(float)); /* DevSkim: ignore DS121708 */
    status = INFR_OK;

/* One release for every exit, rather than the same two lines after each kernel call. The first
 * version repeated them, which both made the function longer and left seven lines that no test can
 * ever reach -- a refusal that cannot happen is not coverage, it is duplication.
 *
 * 每个出口只有一次释放，而不是在每个内核调用后重复那两行。第一版就是重复的，既把函数拉长，又留下七行
 * 任何测试都到不了的代码——不会发生的拒绝不是覆盖率，是重复。 */
cleanup:
    (void)infr_workspace_release(workspace, mark);
    return status;
}
