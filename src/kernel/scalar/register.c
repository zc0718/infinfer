// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Single entry point that registers every scalar row compiled into
 * this build.
 * @brief [zh] 注册本构建内全部 scalar 行的唯一入口。
 * @since 0.1.0
 */

/* A trimmed build (a scalar body not compiled) also loses its row here, so the
 * registry can never advertise a body that is not linked.
 *
 * 裁剪掉某个标量体时，对应行也消失，注册表不会宣称一个未链接的实现。 */

/**
 * @brief [en] Register the scalar reference rows; idempotent, safe to call at
 * every init.
 * @brief [zh] 注册 scalar 参考行；幂等，可在每次初始化时调用。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_kernel_register_scalar(void) {
    /* Rows name their fields because `infr_kernel_desc` is public and may grow: a
   * positional row would shift silently the moment a field is inserted, which
   * is exactly the defect that stayed invisible on ARM until a stricter
   * toolchain caught it in a consumer. The initform gate holds this file to it.
   *
   * 行里写明字段名，因为 `infr_kernel_desc`
   * 是公开类型、会增长：位置式写法在插入 字段的那一刻就会静默错位——这正是那个在
   * ARM 上一直看不见、直到更严格的工具链 在消费方抓到它的缺陷。initform
   * 门禁把这条约束加在本文件上。 */
    /* Which cells this tier carries is the matrix's answer -- `matrix.yml` is the single
   * source of legal combinations; why a cell exists at
   * all is here, once, because a generated row cannot carry a comment:
   *   - `copy` is the data-movement primitive: `concat`, `slice`, `resize` and
   *     `transpose` are all copies of runs into a different layout.
   *   - `dwconv3x3` is the fused depthwise window: one call per output pixel instead of
   *     one per output element, which is where half of a depthwise convolution's time went.
   *   - `fc` int16 is not a wider int8: its accumulator has to be int64 (one worst-case
   *     term is already about 2^30, so int32 overflows from the third), so the two
   *     quantized cells are separate rows rather than one body with a cast. The pair is
   *     declared together in matrix.yml for the same reason -- what is legal is one
   *     fact, and it lives in one place.
   *   - `quantize`/`dequantize` are kernels like any other: the graph layer has to be
   *     able to ask for them by name, otherwise "quantization is a first-class citizen"
   *     only holds for the bodies the KAT happens to call directly.
   *   - `sigmoid`/`tanh` are the two activations an LSTM cell needs, as cells of their
   *     own: a cell built from `exp` must spell out `1 / (1 + e^-x)` in the graph layer,
   *     and `tanh` as `2*sigmoid(2x) - 1` loses accuracy exactly where the cell
   *     candidate lives.
   *   - `dot` + `requant` are the two halves of a quantized convolution: `fc` cannot
   *     serve it (it requantizes in the same call, so a bias has nowhere to go), `dot`
   *     stops at the int32 accumulator and `requant` adds the bias and rounds once --
   *     two rows because the accumulator is a real interface between them, not an
   *     implementation detail.
   *
   * 这一档覆盖哪些格由矩阵回答（`matrix.yml` 是合法组合的唯一事实源）；一个格为什么存在
   * 只写在这一处，因为生成出来
   * 的行带不了注释：`copy` 是搬运原语（`concat`/`slice`/`resize`/`transpose` 都是把若干
   * 段拷进另一种布局）；`dwconv3x3` 是融合的深卷积窗口（一个输出像素一次调用，深卷积
   * 一半的时间花在那里）；`fc` int16 不是"更宽的 int8"（累加器必须是 int64，单项
   * 最坏情况已约 2^30，int32 从第三项起就溢出），所以两个量化格是两行，而不是一个体加
   * 一次强制转换；`quantize`/`dequantize` 就是普通内核，图层必须能按名字要到它们；
   * `sigmoid`/`tanh` 是 LSTM 单元需要的两个激活，各自成一格（用 `exp` 拼要在图层里写死
   * 公式，把 `tanh` 写成 `2*sigmoid(2x) - 1` 恰好在候选值住的那一段损失精度）；
   * `dot` + `requant` 是量化卷积的两半，累加器是它们之间真实的接口，不是实现细节。 */
    static const infr_kernel_desc builtins[] = {
#if defined(KAT_SCALAR_REGISTER_TABLE)
/* Same two-step stringify as `contract.c`: the KAT build passes the trimmed
 * register file as an unquoted path, and a macro that is the whole header name
 * is what cppcheck cannot expand ("No header in #include").
 *
 * 与 `contract.c` 相同的两级字符串化：KAT 构建传入不带引号的裁剪注册表路径，
 * 而 cppcheck 展开不了直接充当整个头文件名的宏（"No header in #include"）。 */
#define INFR_KAT_STR_(text) #text              /* NOLINT(cppcoreguidelines-macro-usage) */
#define INFR_KAT_STR(text) INFR_KAT_STR_(text) /* NOLINT(cppcoreguidelines-macro-usage) */
#include INFR_KAT_STR(KAT_SCALAR_REGISTER_TABLE)
#else
        /* INFR-REGISTRY:GENERATED-BEGIN (from src/kernel/matrix.yml; generated, do not edit) */
        {.name = "add",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_add_f16},
        {.name = "add",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_add_f32},
        {.name = "add",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_add_i8},
        {.name = "copy",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_copy_f16},
        {.name = "copy",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_copy_f32},
        {.name = "copy",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_copy_i8},
        {.name = "dequantize",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_dequantize_i8},
        {.name = "dequantize_i4",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_GROUP,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_dequantize_i4_i8},
        {.name = "div",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_div_f16},
        {.name = "div",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_div_f32},
        {.name = "dot",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_dot_i8},
        {.name = "dwconv3x3",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_dwconv3x3_f16},
        {.name = "dwconv3x3",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_dwconv3x3_f32},
        {.name = "exp",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_exp_f16},
        {.name = "exp",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_exp_f32},
        {.name = "fc",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_fc_f16},
        {.name = "fc",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_fc_f32},
        {.name = "fc",
         .dtype = INFR_DTYPE_I16,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_fc_i16},
        {.name = "fc",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_fc_i8},
        {.name = "fc_i4",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_GROUP,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_fc_i4_i8},
        {.name = "leaky_relu",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_leaky_relu_f16},
        {.name = "leaky_relu",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_leaky_relu_f32},
        {.name = "lut",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_lut_i8},
        {.name = "max",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_max_f16},
        {.name = "max",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_max_f32},
        {.name = "max",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_max_i8},
        {.name = "maximum",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_maximum_f16},
        {.name = "maximum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_maximum_f32},
        {.name = "minimum",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_minimum_f16},
        {.name = "minimum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_minimum_f32},
        {.name = "minimum",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_minimum_i8},
        {.name = "mul",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_mul_f16},
        {.name = "mul",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_mul_f32},
        {.name = "mul",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_mul_i8},
        {.name = "quantize",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_quantize_f32},
        {.name = "relu",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_relu_f16},
        {.name = "relu",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_relu_f32},
        {.name = "relu",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_relu_i8},
        {.name = "requant",
         .dtype = INFR_DTYPE_I32,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_requant_i32},
        {.name = "rsqrt",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_rsqrt_f16},
        {.name = "rsqrt",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_rsqrt_f32},
        {.name = "scale",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_scale_f16},
        {.name = "scale",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_scale_f32},
        {.name = "scale",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_scale_i8},
        {.name = "shift",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_shift_f16},
        {.name = "shift",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_shift_f32},
        {.name = "sigmoid",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_sigmoid_f16},
        {.name = "sigmoid",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_sigmoid_f32},
        {.name = "sigmoid",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_sigmoid_i8},
        {.name = "softmax_row",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_softmax_row_i8},
        {.name = "sub",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_sub_f16},
        {.name = "sub",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_sub_f32},
        {.name = "sub",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_TENSOR,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_sub_i8},
        {.name = "sum",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_sum_f16},
        {.name = "sum",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_sum_f32},
        {.name = "tanh",
         .dtype = INFR_DTYPE_F16,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_tanh_f16},
        {.name = "tanh",
         .dtype = INFR_DTYPE_F32,
         .quant = INFR_QUANT_NONE,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_tanh_f32},
    /* INFR-REGISTRY:GENERATED-END */
#endif
    };
    uint32_t i;
    infr_status status;

    for (i = 0; i < (uint32_t)(sizeof(builtins) / sizeof(builtins[0])); ++i) {
        status = infr_kernel_register(&builtins[i]);
        if (status != INFR_OK) {
            return status;
        }
    }
    static const infr_kernel_desc_v2 group_v2[] = {
        {.struct_size = sizeof(infr_kernel_desc_v2),
         .version = INFR_KERNEL_DESC_V2_VERSION,
         .name = "dequantize_i4",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_GROUP,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_dequantize_i4_i8,
         .fn_v2 = scalar_dequantize_i4_v2},
        {.struct_size = sizeof(infr_kernel_desc_v2),
         .version = INFR_KERNEL_DESC_V2_VERSION,
         .name = "fc_i4",
         .dtype = INFR_DTYPE_I8,
         .quant = INFR_QUANT_PER_GROUP,
         .tier = INFR_TIER_SCALAR,
         .fn = infr_scalar_fc_i4_i8,
         .fn_v2 = scalar_fc_i4_v2},
    };
    for (i = 0; i < (uint32_t)(sizeof(group_v2) / sizeof(group_v2[0])); ++i) {
        status = infr_kernel_register_v2(&group_v2[i]);
        if (status != INFR_OK) {
            return status;
        }
    }
    return INFR_OK;
}
