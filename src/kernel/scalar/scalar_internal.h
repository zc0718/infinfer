// Conan::ImportStart
#pragma once
#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/* The fp32 order is part of the contract, so it is pinned in the source rather
 * than in the build: every kernel and every composition accumulates in the
 * order written, never as a fused multiply-add. Clang honours the standard
 * pragma, GCC needs its own spelling, and MSVC does not contract unless asked.
 * Without the pin, Apple clang on arm64 fuses the tail of a dot product and the
 * bitwise comparison against the training reference fails by one ulp (gaps
 * G-231); the build files are the template's surface, which is why this cannot
 * be a compile flag here.
 *
 * fp32
 * 的求和顺序是契约的一部分，所以钉子下在源码里而不是构建里：每个内核与每个组合都按写下的顺序
 * 累加，绝不融成乘加。Clang 认标准 pragma，GCC 要它自己的写法，MSVC
 * 不主动融合。没有这个钉子， Apple clang 在 arm64 上会把点积尾部融成
 * FMA，与训练参考的逐位比较就差一个 ulp（gaps G-231）；
 * 构建文件属于模板的表面，这正是它不能在这里做成编译选项的原因。
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Internal contract between the scalar reference bodies and the
 * registry: not public API.
 * @brief [zh] scalar 参考体与注册表之间的内部契约，不是公开 API。
 * @since 0.1.0
 */

/* Consumers reach these symbols only through infr_kernel_register_scalar() +
 * infr_kernel_find(); nothing outside src/kernel/scalar links against them.
 *
 * 外部消费者只能经由 infr_kernel_register_scalar() + infr_kernel_find() 访问
 * 这些符号；src/kernel/scalar 之外没有任何东西链接它们。 */

/* Shared argument checks and casts for elementwise binary scalar kernels. */
static inline infr_status infr_scalar_binary_f32_args(const void *const *inputs, void *const *outputs, const float **a,
                                                      const float **b, float **y) {
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    *a = (const float *)inputs[0];
    *b = (const float *)inputs[1];
    *y = (float *)outputs[0];
    return INFR_OK;
}

static inline infr_status infr_scalar_binary_i8_args(const void *const *inputs, void *const *outputs,
                                                     const infr_quant *quant, const int8_t **a, const int8_t **b,
                                                     int8_t **y, int32_t *zero_point) {
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant == NULL || quant->kind != INFR_QUANT_PER_TENSOR) {
        return INFR_ERR_UNSUPPORTED;
    }
    *zero_point = quant->zero_point;
    *a = (const int8_t *)inputs[0];
    *b = (const int8_t *)inputs[1];
    *y = (int8_t *)outputs[0];
    return INFR_OK;
}

static inline infr_status infr_scalar_requant_pair(const int8_t *a, const int8_t *b, int8_t *y,
                                                   const infr_quant *a_quant, const infr_quant *b_quant,
                                                   const infr_quant *y_quant, infr_quant *scale_a,
                                                   infr_quant *scale_b) {
    if (a == NULL || b == NULL || y == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (a_quant == NULL || b_quant == NULL || y_quant == NULL || a_quant->kind != INFR_QUANT_PER_TENSOR ||
        b_quant->kind != INFR_QUANT_PER_TENSOR || y_quant->kind != INFR_QUANT_PER_TENSOR || !(y_quant->scale > 0.0F)) {
        return INFR_ERR_UNSUPPORTED;
    }
    *scale_a = *y_quant;
    scale_a->zero_point = 0;
    infr_quant_set_requant(scale_a, (double)a_quant->scale / (double)y_quant->scale);
    *scale_b = *scale_a;
    infr_quant_set_requant(scale_b, (double)b_quant->scale / (double)y_quant->scale);
    if (scale_a->requant_multiplier_q31 == 0 && scale_a->requant_multiplier == 0.0F) {
        return INFR_ERR_UNSUPPORTED;
    }
    if (scale_b->requant_multiplier_q31 == 0 && scale_b->requant_multiplier == 0.0F) {
        return INFR_ERR_UNSUPPORTED;
    }
    return INFR_OK;
}

/**
 * @brief [en] Scalar fp32 relu over a buffer of `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 的缓冲做标量 fp32 relu。
 * @since 0.1.0
 */
infr_status infr_scalar_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);

/**
 * @brief [en] Scalar int8 relu over a buffer of `element_count` bytes.
 * @brief [zh] 对 `element_count` 字节的缓冲做标量 int8 relu。
 * @since 0.1.0
 */
infr_status infr_scalar_relu_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Registry-shaped fp32-to-int8 quantize: `outputs[0]` gets
 * `round(x/scale)+zero_point`.
 * @brief [zh] 注册表形状的 fp32→int8 量化：`outputs[0]` 得到
 * `round(x/scale)+zero_point`。
 * @note [en] The direction lives in the name, so one ABI covers both halves and
 * the registry can hand the graph a quantize node without a second signature.
 * @note [zh] 方向写在名字里，因此一套 ABI
 * 同时覆盖两个方向，注册表可以把量化节点作为 普通内核交给图层，不必新增签名。
 * @since 0.1.0
 */
infr_status infr_scalar_quantize_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                     const infr_quant *quant);

/**
 * @brief [en] Registry-shaped 4-bit dequantize: `inputs[0]` holds packed
 * nibbles, `outputs[0]` gets `(nibble - 8) * scale[group]`.
 * @brief [zh] 注册表形状的 4 位反量化：`inputs[0]` 是打包半字节，`outputs[0]`
 * 得到
 *            `(nibble - 8) * scale[group]`。
 * @param inputs [en] One operand: the packed payload.
 * @param inputs [zh] 一个操作数：打包载荷。
 * @param outputs [en] One operand: `element_count` floats.
 * @param outputs [zh] 一个操作数：`element_count` 个 float。
 * @param element_count [en] Decoded value count; see `infr_dequantize_i4`.
 * @param element_count [zh] 解码后的元素个数；见 `infr_dequantize_i4`。
 * @param quant [en] Must be `INFR_QUANT_PER_GROUP`; `channel_count` is the
 * group size.
 * @param quant [zh] 必须是 `INFR_QUANT_PER_GROUP`；`channel_count` 是组大小。
 * @return INFR_OK on success; INFR_ERR_* otherwise.
 * @since 0.1.0
 */
infr_status infr_scalar_dequantize_i4_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                         const infr_quant *quant);
infr_status infr_scalar_fc_i4_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status scalar_dequantize_i4_group(const uint8_t *in, float *out, uint32_t n, const float *scales,
                                       uint32_t group_size);
infr_status scalar_dequantize_i4_v2(const infr_kernel_params *params, const void *const *inputs, void *const *outputs,
                                    uint32_t element_count, const infr_quant *quant);
infr_status scalar_fc_i4_v2(const infr_kernel_params *params, const void *const *inputs, void *const *outputs,
                            uint32_t element_count, const infr_quant *quant);

/**
 * @brief [en] Registry-shaped int8-to-fp32 dequantize: `outputs[0]` gets `(q -
 * zero_point) * scale`.
 * @brief [zh] 注册表形状的 int8→fp32 反量化：`outputs[0]` 得到 `(q -
 * zero_point) * scale`。
 * @since 0.1.0
 */
infr_status infr_scalar_dequantize_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);

/**
 * @brief [en] Clamp an int32 to the int8 range: the shared tail of every
 * quantizing body.
 * @brief [zh] 把 int32 截断到 int8 范围：每个量化体的共用尾部。
 * @since 0.1.0
 */
int8_t infr_scalar_clamp_i8(int32_t value);

/**
 * @brief [en] Multiply one int32 term by a resolved ratio and round it, with
 * **no** zero point and
 *            **no** int8 saturation.
 * @brief [zh] 把一个 int32 项乘上已解析比率并舍入，**不加**零点、**不**做 int8
 * 饱和。
 * @note [en] The half that a requantising sum needs and the requantisation tail
 * does not expose: `add`/`sub` scale each operand with **its own** record and
 * clamp only the sum, which is what the reference kernels do. Clamping each
 * term first would saturate a sum that is inside range on every value where one
 * operand is not.
 * @note [zh] 需要再量化的求和需要、而再量化尾部不暴露的那一半：`add`/`sub`
 * 用**各自**的记录缩放
 *            每个操作数、只对和做一次截断，参考内核就是这样。先截断每一项，会在“某一项超界、
 *            和仍在范围内”的每个值上给出错的答案。
 * @since 0.1.0
 */
int32_t infr_scalar_scale_i32(int32_t value, const infr_quant *quant);

/**
 * @brief [en] Requantize an int64 accumulator to int16: shared by the scalar
 * and DSP int16 bodies.
 * @brief [zh] 把 int64 累加器再量化为 int16：scalar 与 DSP 两个 int16 体共用。
 * @note [en] Sharing the whole tail (not just a clamp) is what makes
 * "bit-identical across tiers" a property of the design: the rounding and
 * saturation have exactly one definition.
 * @note [zh] 共享整个尾部（而不只是一个
 * clamp）才让“跨档位逐位相同”成为设计属性：舍入与饱和 只有一处定义。
 * @since 0.1.0
 */
int16_t infr_scalar_requantize_i16(int64_t acc, const infr_quant *quant);

/**
 * @brief [en] One int8 dot product: zero-centred operands accumulated in int32,
 * requantized to int8.
 * @brief [zh] 一次 int8 点积：零中心化的操作数以 int32 累加，再再量化回 int8。
 * @note [en] Requantization reads `quant->requant_multiplier` and
 * `quant->zero_point`; the multiplier is the already-resolved `(scale_a *
 * scale_b) / scale_out`, so the body never divides. Asymmetric activation
 * offsets are not modelled here: the graph layer routes them through the
 * quantize/dequantize kernels instead.
 * @note [zh] 再量化读 `quant->requant_multiplier` 与
 * `quant->zero_point`；乘子是已解析的
 *            `(scale_a * scale_b) /
 * scale_out`，因此本体不做除法。这里不建模非对称激活偏移： 图层把它们走
 * quantize/dequantize 内核。
 * @since 0.1.0
 */
infr_status infr_scalar_fc_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);

/**
 * @brief [en] One int16 dot product: operands accumulated in int64, requantized
 * and saturated to int16.
 * @brief [zh] 一次 int16 点积：操作数以 int64 累加，再量化并饱和回 int16。
 * @note [en] The accumulator is int64 because int16 products are not small: one
 * term can be about 2^30, so int32 holds a single worst-case term, loses
 * precision on the second and **overflows on the third** -- a 512-wide row,
 * which is an ordinary inner dimension, overshoots the int32 range by about
 * 256x. int32 would not be "tighter", it would be wrong.
 * @note [zh] 累加器是 int64，因为 int16 乘积并不小：单项可达 2^30，因此 int32
 * 只能稳稳装下
 *            **一项**最坏情况，第二项已丢精度，**第三项就溢出**——512
 * 宽的行（正常内维）会 超出 int32 上限约 256 倍。int32
 * 不是“精度紧一点”，而是会算错。
 * @since 0.1.0
 */
infr_status infr_scalar_fc_i16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] One dot product: activations against one weight row,
 * `element_count` = inner dimension.
 * @brief [zh] 一次点积：激活对一行权重，`element_count` 为内维长度。
 * @since 0.1.0
 */
infr_status infr_scalar_fc_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] Elementwise binary add over `element_count` floats (bias add).
 * @brief [zh] 对 `element_count` 个 float 做逐元素二元加法（偏置相加）。
 * @since 0.1.0
 */
infr_status infr_scalar_add_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Scalar int8 add over a buffer of `element_count` bytes, one
 * quantisation for all three tensors.
 * @brief [zh] 对 `element_count` 字节的缓冲做标量 int8
 * 加法，三个张量共用一个量化参数。
 * @note [en] The precondition is part of the contract: `a`, `b` and `y` must
 * share scale **and** zero point, which the registry row's `per_tensor` quant
 * record carries. When they differ the operation is not an integer add at all
 * -- it is an add followed by a requantisation -- and that belongs to whoever
 * knows all three records, not to this body.
 * @note [zh] 前提是契约的一部分：`a`、`b`、`y` 必须共用 scale **与**
 * 零点，注册行上的 `per_tensor`
 *            量化记录携带的就是它。三者不同时，这个操作根本不是整数加法——而是加法后再量化一次
 *            ——那属于同时知道三份记录的那一层，不属于本函数。
 * @since 0.1.0
 */
infr_status infr_scalar_add_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] Scalar int8 sub: `y = saturate(a - b + zero_point)`, one
 * quantisation for all three.
 * @brief [zh] 标量 int8 减法：`y = saturate(a - b +
 * 零点)`，三个张量共用一个量化参数。
 * @note [en] The sign of the zero point differs from the add body's **on
 * purpose**: the real difference is `(qa - z) - (qb - z) = qa - qb`, so
 * restoring the output's offset means adding `z` back, not subtracting it.
 * Copying add's `- z` here is the mistake this note exists to prevent, and the
 * test asserts a value that distinguishes the two.
 * @note [zh] 零点符号与加法体**刻意相反**：实值差是 `(qa - z) - (qb - z) = qa -
 * qb`，所以把输出的 偏移加回去要 `+ z` 而不是 `- z`。照抄加法的 `- z`
 * 正是这条注释要防的错，用例里有一个 能区分两者写法的断言。
 * @since 0.1.0
 */
infr_status infr_scalar_sub_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] Int8 lookup table: `y[i] = table[(uint8_t)x[i]]`, 256 entries,
 * one byte each.
 * @brief [zh] int8 查表：`y[i] = table[(uint8_t)x[i]]`，256 项、每项一个字节。
 * @note [en] The table is `inputs[1]` and holds **quantised bytes**, so nothing
 * is requantised here: the table's contents are the answer, which is the whole
 * reason a table can be generated offline by a script that knows the
 * calibration range. An int8 domain has exactly 256 values, so the size is the
 * dtype's and not a parameter -- which is also what keeps a shape out of a
 * kernel signature.
 * @note [zh] 表是
 * `inputs[1]`，装的是**量化后的字节**，所以这里不做任何再量化：表的内容就是答案，
 *            〜这也正是表可以由一个知道标定区间的脚本离线生成的全部原因。int8
 * 的定义域恰好 256 个 〜值，所以这个尺寸属于 dtype
 * 而不是参数——这也正是内核签名里不必出现形状的原因。
 * @note [en] Output may alias the input: a lookup table is the one operator
 * where an in-place pass is exactly as correct, because every output byte is
 * read before anything is written.
 * @note [zh]
 * 输出可以与输入同一缓冲区：查表是唯一一个就地跑同样正确的算子，因为每个输出字节都在
 *           〜写入任何东西之前就已经读出。
 * @since 0.1.0
 */
infr_status infr_scalar_lut_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] Elementwise binary multiply over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 做逐元素二元乘法。
 * @since 0.1.0
 */
infr_status infr_scalar_mul_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Shared-record int8 multiply: `y = saturate(round(scale * (a -
 * z)(b - z)) + z)`.
 * @brief [zh] 共用量化记录的 int8 乘法：`y = saturate(round(scale * (a - z)(b -
 * z)) + z)`。
 * @note [en] Like `add`/`sub`, the row's one `infr_quant` is the shared record
 * of all three tensors; a general three-record multiply is
 * `infr_mul_i8_requant`, which the graph layer calls when the input scales
 * differ.
 * @note [zh] 与 `add`/`sub` 一样，矩阵行的单份 `infr_quant`
 * 是三个张量共用的记录；三份记录的 通例是 `infr_mul_i8_requant`，输入 scale
 * 不同时由图层次调用它。
 * @since 0.1.0
 */
infr_status infr_scalar_mul_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] Elementwise binary subtract over `element_count` floats;
 * `inputs[0] - inputs[1]`.
 * @brief [zh] 对 `element_count` 个 float 做逐元素二元减法；`inputs[0] -
 * inputs[1]`。
 * @since 0.1.0
 */
infr_status infr_scalar_sub_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Elementwise maximum over `element_count` floats, NaN-propagating.
 * @brief [zh] 对 `element_count` 个 float 逐元素取大，NaN 传播。
 * @since 0.1.0
 */
infr_status infr_scalar_maximum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);

/**
 * @brief [en] Elementwise minimum over `element_count` floats, NaN-propagating.
 * @brief [zh] 对 `element_count` 个 float 逐元素取小，NaN 传播。
 * @since 0.1.0
 */
infr_status infr_scalar_minimum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);

/**
 * @brief [en] Scalar int8 elementwise minimum: order-preserving under a shared
 * quantisation.
 * @brief [zh] 标量 int8 逐元素取小：共用一组量化参数时保序。
 * @since 0.1.0
 */
infr_status infr_scalar_minimum_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                   const infr_quant *quant);

/**
 * @brief [en] Leaky ReLU: `y = x >= 0 ? x : alpha * x`, with alpha at
 * `inputs[1][0]`.
 * @brief [zh] Leaky ReLU：`y = x >= 0 ? x : alpha * x`，alpha 取自
 * `inputs[1][0]`。
 * @note [en] The slope is an input rather than a parameter of the body because
 * the activation function-pointer type has no room for one; see the note on the
 * body.
 * @note [zh]
 * 斜率是一个输入而不是体内的参数，因为激活函数指针类型没有放参数的位置；见体内注释。
 * @since 0.1.0
 */
infr_status infr_scalar_leaky_relu_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                       const infr_quant *quant);

/**
 * @brief [en] Elementwise binary divide over `element_count` floats; IEEE, no
 * epsilon.
 * @brief [zh] 对 `element_count` 个 float 做逐元素二元除法；按 IEEE，不加
 * epsilon。
 * @since 0.1.0
 */
infr_status infr_scalar_div_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Copy `element_count` floats; the layout operators' primitive.
 * @brief [zh] 拷贝 `element_count` 个 float；布局类算子的原语。
 * @since 0.1.0
 */
infr_status infr_scalar_copy_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);

/**
 * @brief [en] Copy `element_count` int8 elements (bytes) from `inputs[0]` to
 * `outputs[0]`.
 * @brief [zh] 把 `element_count` 个 int8 元素（字节）从 `inputs[0]` 拷到
 * `outputs[0]`。
 * @note [en] The layout operators (`concat`, `slice`, `resize`, `transpose`)
 * are runs of copies, so one int8 spelling here is what turns all four of them
 * into int8 operators. Nothing about quantisation enters a copy: the bytes move
 * and their meaning is the caller's.
 * @note [zh]
 * 布局算子（`concat`/`slice`/`resize`/`transpose`）本质是若干段拷贝，所以这一个内核有了
 *            int8 拼写，四个布局算子就都能变成 int8
 * 算子。拷贝里没有量化语义：字节搬过去，含义归 调用方。
 * @since 0.1.0
 */
infr_status infr_scalar_copy_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Fused 3x3 depthwise convolution over a gathered window plane.
 * @brief [zh] 在已 gather 的窗口平面上做融合 3×3 深卷积。
 * @since 0.1.0
 */
infr_status infr_scalar_dwconv3x3_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);

/**
 * @brief [en] Sum of `element_count` floats written to `outputs[0]`.
 * @brief [zh] 把 `element_count` 个 float 求和写入 `outputs[0]`。
 * @since 0.1.0
 */
infr_status infr_scalar_sum_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Maximum of `element_count` floats written to `outputs[0]`.
 * @brief [zh] 把 `element_count` 个 float 的最大值写入 `outputs[0]`。
 * @since 0.1.0
 */
infr_status infr_scalar_max_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Scalar int8 max over `element_count` bytes; writes one byte.
 * @brief [zh] 对 `element_count` 个字节做标量 int8 最大值；写出一个字节。
 * @note [en] Ordering is what a max needs, and quantisation preserves it: for a
 * shared `(scale, zero_point)` the byte comparison *is* the real-value
 * comparison, so this body needs no quantisation record at all. That is also
 * why a pooling window's "minus infinity" is `INT8_MIN` and not `0` -- `0` is a
 * real value for an asymmetric range.
 * @note [zh] 取最大值只需要序关系，而量化保序：共用一组 `(scale, 零点)`
 * 时字节大小关系**就是**实值
 *            大小关系，所以这个函数体根本不需要量化记录。也正因如此，池化窗口的"负无穷"是
 *            `INT8_MIN` 而不是 `0`——在非对称区间里 `0` 是个真实取值。
 * @since 0.1.0
 */
infr_status infr_scalar_max_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] Multiply by the factor carried in `inputs[1][0]` (broadcast
 * scalar).
 * @brief [zh] 乘以 `inputs[1][0]` 承载的因子（广播标量）。
 * @since 0.1.0
 */
infr_status infr_scalar_scale_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);
infr_status infr_scalar_scale_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);

/* The fc contract in one line: `inputs[0]` against `inputs[1]`, one float into
 * `outputs[0]`; the graph layer loops over rows, because shape stays outside
 * of this signature.
 *
 * fc 的契约一句话：`inputs[0]` 对 `inputs[1]`，一个 float 写进 `outputs[0]`；
 * 逐行循环在图层，因为 shape 被挡在签名之外。 */

/**
 * @brief [en] int8 dot product that stops at the int32 accumulator; `quant` is
 * ignored (NULL is legal).
 * @brief [zh] 停在 int32 累加器上的 int8 点积；`quant` 被忽略（NULL 合法）。
 * @note [en] A cell of its own so the graph layer can add a bias *before*
 * requantizing; see the file comment in dot.c for why a flag on `fc` would not
 * do.
 * @note [zh] 单独成一格，是为了让图层能在再量化**之前**加偏置；为什么给 `fc`
 * 加开关不行， 见 dot.c 的文件注释。
 * @since 0.1.0
 */
infr_status infr_scalar_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] Requantize one int32 accumulator to int8: the shared tail of
 * every 8-bit requantizing body.
 * @brief [zh] 把一个 int32 累加器再量化为 int8：每个 8 位再量化体的共用尾部。
 * @since 0.1.0
 */
int8_t infr_scalar_requantize_i32(int32_t acc, const infr_quant *quant);

/**
 * @brief [en] Unquantized fp32 exp over `n` floats; in-place is safe.
 * @brief [zh] 对 `n` 个 float 做非量化 fp32 exp；就地安全。
 * @since 0.1.0
 */
infr_status infr_scalar_exp_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);

/**
 * @brief [en] Unquantized fp32 shift: `y[i] = x[i] + inputs[1][0]`.
 * @brief [zh] 非量化 fp32 平移：`y[i] = x[i] + inputs[1][0]`。
 * @since 0.1.0
 */
infr_status infr_scalar_shift_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

/**
 * @brief [en] Unquantized fp32 reciprocal square root over `n` floats; in-place
 * is safe.
 * @brief [zh] 对 `n` 个 float 做非量化 fp32 倒数平方根；就地安全。
 * @since 0.1.0
 */
infr_status infr_scalar_rsqrt_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);

/**
 * @brief [en] Logistic sigmoid over `element_count` floats; `1 / (1 +
 * exp(-x))`.
 * @brief [zh] 对 `element_count` 个 float 做 logistic sigmoid；`1 / (1 +
 * exp(-x))`。
 * @since 0.1.0
 */
infr_status infr_scalar_sigmoid_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);

/**
 * @brief [en] Quantised int8 sigmoid in the input's own record:
 * `clamp(round(f((q-z)*s)/s)+z)`.
 * @brief [zh] 输入自身量化记录下的 int8
 * sigmoid：`clamp(round(f((q-z)*s)/s)+z)`。
 * @since 0.1.0
 */
infr_status infr_scalar_sigmoid_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                   const infr_quant *quant);

/**
 * @brief [en] Hyperbolic tangent over `element_count` floats.
 * @brief [zh] 对 `element_count` 个 float 做双曲正切。
 * @since 0.1.0
 */
infr_status infr_scalar_tanh_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);

/**
 * @brief [en] relu's reverse body: `dz = (z > 0) ? dy : 0`, with `inputs[0]`
 * the pre-activation and `inputs[1]` the incoming gradient.
 * @brief [zh] relu 的反向体：`dz = (z > 0) ? dy : 0`，`inputs[0]`
 * 是激活前的值， `inputs[1]` 是上游传来的梯度。
 * @since 0.1.0
 */
infr_status infr_scalar_relu_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);

/**
 * @brief [en] exp's reverse body: `dz = dy * y`, with `inputs[0]` the forward's
 * output.
 * @brief [zh] `dz = dy * y`, with `inputs[0]` the forward's output.
 * @since 0.1.0
 */
infr_status infr_scalar_exp_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                     const infr_quant *quant);

/**
 * @brief [en] sigmoid's reverse body: `dz = dy * y * (1 - y)`, with `inputs[0]`
 * the forward's output.
 * @brief [zh] `dz = dy * y * (1 - y)`, with `inputs[0]` the forward's output.
 * @since 0.1.0
 */
infr_status infr_scalar_sigmoid_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                         const infr_quant *quant);

/**
 * @brief [en] tanh's reverse body: `dz = dy * (1 - y * y)`, with `inputs[0]`
 * the forward's output.
 * @brief [zh] `dz = dy * (1 - y * y)`, with `inputs[0]` the forward's output.
 * @since 0.1.0
 */
infr_status infr_scalar_tanh_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);

/**
 * @brief [en] rsqrt's reverse body: `dz = dy * (-0.5) * y^3`, with `inputs[0]`
 * the forward's output.
 * @brief [zh] `dz = dy * (-0.5) * y^3`, with `inputs[0]` the forward's output.
 * @since 0.1.0
 */
infr_status infr_scalar_rsqrt_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                       const infr_quant *quant);

/**
 * @brief [en] mul's reverse body: `dz = dy * other`, with `inputs[0]` the
 * **other** operand -- the graph calls this body once per side.
 * @brief [zh] `dz = dy * other`, with `inputs[0]` the **other** operand -- the
 * graph calls this body once per side.
 * @since 0.1.0
 */
infr_status infr_scalar_mul_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                     const infr_quant *quant);
infr_status infr_scalar_leaky_relu_grad_f32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                            const infr_quant *quant);

/**
 * @brief [en] Bias add plus requantization over `n` accumulators; `inputs[1]`
 * is an optional int32 bias.
 * @brief [zh] 对 `n` 个累加器做偏置相加与再量化；`inputs[1]` 是可选的 int32
 * 偏置。
 * @since 0.1.0
 */
infr_status infr_scalar_requant_i32(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);

/**
 * @brief [en] Softmax over one contiguous int8 row: `exp(x - max) / sum(exp(x -
 * max))`, in the TFLite output convention (scale 1/256, zero point -128).
 * @brief [zh] 对一整段连续的 int8 行做 softmax：`exp(x - max) / sum(exp(x -
 * max))`，采用 TFLite 的输出约定（scale 1/256，零点 -128）。
 * @param inputs [en] `inputs[0]` is the row.
 * @param inputs [zh] `inputs[0]` 是那一行。
 * @param element_count [en] Row length; 0 is rejected, as for `max`.
 * @param element_count [zh] 行长；0 被拒绝，与 `max` 一致。
 * @param outputs [en] `outputs[0]` receives `element_count` bytes.
 * @param outputs [zh] `outputs[0]` 接收 `element_count` 个字节。
 * @param quant [en] The **input** tensor's per-tensor quantisation; only
 * `scale` is read, because subtracting the row maximum cancels the zero point.
 * @param quant [zh] **输入**张量的逐张量量化；只读
 * `scale`，因为减去行最大值会抵消零点。
 * @since 0.1.0
 */
infr_status infr_scalar_softmax_row_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                       const infr_quant *quant);

/**
 * @brief [en] Binary16 scalar reference cells: fp32 arithmetic with an RNE
 * binary16 store.
 * @brief [zh] binary16 标量参考格：fp32 算术 + RNE binary16 存储。
 * @note [en] The element type is `uint16_t` because the kernel signature
 * carries pointers; every body converts through `infr_f16_to_f32()` /
 * `infr_f16_from_f32()`.
 * @note [zh] 元素类型是 `uint16_t`，因为内核签名只带指针；每个体都经
 *            `infr_f16_to_f32()` / `infr_f16_from_f32()` 转换。
 * @since 0.1.0
 */
infr_status infr_scalar_copy_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_scalar_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_scalar_exp_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);
infr_status infr_scalar_rsqrt_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);
infr_status infr_scalar_sigmoid_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);
infr_status infr_scalar_tanh_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                 const infr_quant *quant);
infr_status infr_scalar_add_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);
infr_status infr_scalar_sub_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);
infr_status infr_scalar_mul_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);
infr_status infr_scalar_div_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);
infr_status infr_scalar_maximum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);
infr_status infr_scalar_minimum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                    const infr_quant *quant);
infr_status infr_scalar_leaky_relu_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                       const infr_quant *quant);
infr_status infr_scalar_scale_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);
infr_status infr_scalar_shift_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                  const infr_quant *quant);
infr_status infr_scalar_sum_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);
infr_status infr_scalar_max_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                const infr_quant *quant);
infr_status infr_scalar_fc_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);
infr_status infr_scalar_dwconv3x3_f16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                      const infr_quant *quant);
