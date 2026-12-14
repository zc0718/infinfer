// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] The reverse rows, registered by the training entry point rather
 * than by `infr_kernel_init`.
 * @brief [zh] 反向行：由训练入口登记，而不是由 `infr_kernel_init` 登记。
 * @since 0.1.0
 *
 * @note [en] They are a separate translation unit because of link-time
 * trimming. A consumer that only infers must not carry the reverse bodies, and
 * a row holding the address of a body is a reference the linker cannot collect:
 * as long as the rows lived in `register.c`, `infr_kernel_init` pulled them in
 * for everyone and "no gradient code in an inference-only binary" was a
 * sentence rather than a measurement. `infr_graph_backward` asks for these
 * rows, so a training consumer links this file and a forward-only one does not.
 * @note [zh]
 * 它们单独占一个编译单元，原因是链接期裁剪。只做推理的消费者不该带上反向体，而一行
 *            持有某个体的地址就是链接器收不掉的引用：只要这些行还留在
 * `register.c` 里， `infr_kernel_init`
 * 就会替所有人把它们拉进来，"纯推理二进制里没有梯度代码"便只是
 *            一句话而不是一次测量。`infr_graph_backward`
 * 会来要这些行，因此训练消费者链接本文件， 只做前向的消费者不链接。
 */

/**
 * @brief [en] Register every reverse body compiled into this build; idempotent.
 * @brief [zh] 注册本构建内已编译的全部反向体；幂等。
 * @return [en] `INFR_OK`, or the first registration error (see
 * `infr_kernel_register`).
 * @return [zh] `INFR_OK`，或首次登记的错误（见 `infr_kernel_register`）。
 * @since 0.1.0
 */
infr_status infr_kernel_register_grad(void) {
    /* Designated fields for the same reason as the forward table:
   * `infr_kernel_desc` is public and may grow, and a positional row would shift
   * silently the moment a field is inserted.
   *
   * 与前景表同样写明字段名：`infr_kernel_desc`
   * 是公开类型、会增长，位置式写法在插入字段的那一刻 就会静默错位。 */
    /* The reverse body is a registered kernel like any other, so the graph layer asks for
   * it by name and `registry_gate` proves the row exists in the matrix. A reverse body
   * nobody can find by name would be dead code wearing a `grad: done` label. Which
   * reverse bodies exist is the matrix's answer: they are the kernels named `<op>_grad`.
   *
   * 反向体也是一等内核：图层按名字要它，`registry_gate` 证明矩阵里有这一行。按名字找
   * 不到的反向体，只是挂着 `grad: done` 标签的死代码。有哪些反向体由矩阵回答——它们是
   * 名为 `<op>_grad` 的内核。 */
    static const infr_kernel_desc builtins[] = {
        /* INFR-REGISTRY:GENERATED-BEGIN (from src/kernel/matrix.yml; run .github/project/registry_gate.py --write) */
        {.name = "exp_grad",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_exp_grad_f32},
        {.name = "mul_grad",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_mul_grad_f32},
        {.name = "relu_grad",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_relu_grad_f32},
        {.name = "leaky_relu_grad",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_leaky_relu_grad_f32},
        {.name = "rsqrt_grad",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_rsqrt_grad_f32},
        {.name = "sigmoid_grad",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_sigmoid_grad_f32},
        {.name = "tanh_grad",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_tanh_grad_f32},
        /* INFR-REGISTRY:GENERATED-END */
    };
    const uint32_t count = (uint32_t)(sizeof(builtins) / sizeof(builtins[0]));
    for (uint32_t index = 0U; index < count; ++index) {
        const infr_status status = infr_kernel_register(&builtins[index]);
        if (status != INFR_OK) {
            return status;
        }
    }
    return INFR_OK;
}
