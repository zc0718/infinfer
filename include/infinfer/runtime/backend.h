// Conan::ImportStart
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/tensor.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file
 * @brief [en] What the compiled-in backend can do, asked at run time.
 * @brief [zh] 运行期询问"编进来的后端能做什么"。
 * @note [en] Why a capability API instead of a tier. A vendor library such as
 * CMSIS-NN is shape-driven (`n, h, w, c`), while this library's kernel contract
 * is deliberately shape-free (`inputs, outputs, element_count, quant`). A
 * vendor body therefore cannot be a drop-in kernel for most operators, and
 * registering one anyway would be a claim the matrix has not declared. So the
 * vendor side is reached through these two questions -- "is a backend there"
 * and "run this one operation" -- and the composed layers decide when to ask.
 * The functions exist in both configurations; the vendor library only changes
 * what they answer.
 * @note [zh] 为什么是能力接口而不是档位。CMSIS-NN 这类厂商库是**带形状**的（`n,
 * h, w, c`）， 而本库的 kernel 契约刻意**无形状**（`inputs, outputs,
 * element_count, quant`）。因此
 *            厂商实现体对大多数算子做不到"直接当内核"，硬登记一条还会声称矩阵并未声明的格子。
 *            所以厂商侧通过这两个问题到达——"有没有后端""跑这一个操作"——由组合层决定何时询问。
 *            两个函数在两种配置下都存在，厂商库改变的只是它们回答什么。
 * @note [en] Claim `vendor-board-boot` (L3), pinned by `k2_conv_micro` (board KAT chain `k2`).
 * @note [zh] 主张 `vendor-board-boot`（L3），由 `k2_conv_micro`（板级 KAT 链 `k2`）钉住。
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] 1 when this build carries a vendor backend, 0 otherwise.
 * @brief [zh] 本次构建带有厂商后端时返回 1，否则 0。
 * @since 0.1.0
 * @exporter
 */
int infr_backend_present(void);

/**
 * @brief [en] One fully connected output: `out[0] = sum(x[i] * w[i])`, run on
 * the vendor backend.
 * @brief [zh] 一个全连接输出：`out[0] = sum(x[i] * w[i])`，跑在厂商后端上。
 * @param x [en] Input row, `count` floats.
 * @param x [zh] 输入行，`count` 个 float。
 * @param w [en] Weight row, `count` floats.
 * @param w [zh] 权重行，`count` 个 float。
 * @param count [en] Inner dimension; 0 yields `out[0] = 0`.
 * @param count [zh] 内维长度；为 0 时 `out[0] = 0`。
 * @param out [en] Receives the single result.
 * @param out [zh] 接收唯一的结果。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments;
 * INFR_ERR_NOT_IMPLEMENTED when no backend is compiled in, or when the vendor
 * call would need a scratch buffer this layer cannot provide yet.
 * @note [en] This is the smallest honest use of a shape-driven library: one
 * output neuron is `M = 1`, which needs no packing and no scratch. It exists to
 * prove the link and the numbers, not to be faster than the scalar body -- the
 * composed layer still calls the per-row kernel, and the vendor path only pays
 * off once a whole batch crosses the boundary at once.
 * @note [zh] 这是对带形状的库最小而诚实的用法：一个输出神经元就是 `M =
 * 1`，不需要打包、也不需要
 *            临时缓冲。它的存在是为了证明链接与数值，而不是比标量体更快——组合层仍然逐行调用
 *            内核，厂商路径只有在整批一起过边界时才有收益。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_backend_fc_dot_f32(const float *x, const float *w, uint32_t count, float *out);

/**
 * @brief [en] One int8 convolution, described the way a shape-driven library
 * needs it.
 * @brief [zh] 一次 int8 卷积，按带形状的库需要的方式描述。
 * @note [en] Every field is explicit rather than derived, because this struct
 * **is** the boundary where the shape-free kernel contract stops applying: the
 * vendor function takes `n, h, w, c` and padding, so the caller has to hand
 * them over. Nothing here is a kernel argument -- the composed layer fills this
 * in once per call, and the kernel rows underneath keep seeing `(pointer,
 * length, dtype, quant)`.
 * @note [zh]
 * 每个字段都是显式给出的，而不是推导的，因为这个结构体**就是**无形状内核契约失效的那条
 *            边界：厂商函数要 `n, h, w, c`
 * 与填充，所以调用方得交出来。这里没有任何一项是内核参数
 *            ——组合层每次调用填一次，底下的内核行仍然只看到 `(指针, 长度,
 * dtype, quant)`。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_backend_conv2d_i8_args {
    /**
   * @brief [en] Input activations, NHWC, `in_h * in_w * in_c` bytes.
   * @brief [zh] 输入激活，NHWC，`in_h * in_w * in_c` 字节。
   */
    const void *input;
    /**
   * @brief [en] Filter weights, OHWI, `out_c * kernel_h * kernel_w * in_c`
   * bytes.
   * @brief [zh] 滤波权重，OHWI，`out_c * kernel_h * kernel_w * in_c` 字节。
   */
    const void *filter;
    /**
   * @brief [en] Per-output-channel int32 bias, `out_c` entries; NULL means
   * zero.
   * @brief [zh] 每输出通道的 int32 偏置，`out_c` 项；NULL 表示全零。
   */
    const int32_t *bias;
    /**
   * @brief [en] Output activations, NHWC, `out_h * out_w * out_c` bytes.
   * @brief [zh] 输出激活，NHWC，`out_h * out_w * out_c` 字节。
   */
    void *output;
    /** @brief [en] Input height. @brief [zh] 输入高度。 */
    uint32_t in_h;
    /** @brief [en] Input width. @brief [zh] 输入宽度。 */
    uint32_t in_w;
    /** @brief [en] Input channels. @brief [zh] 输入通道数。 */
    uint32_t in_c;
    /** @brief [en] Output height. @brief [zh] 输出高度。 */
    uint32_t out_h;
    /** @brief [en] Output width. @brief [zh] 输出宽度。 */
    uint32_t out_w;
    /** @brief [en] Output channels. @brief [zh] 输出通道数。 */
    uint32_t out_c;
    /** @brief [en] Kernel height. @brief [zh] 卷积核高度。 */
    uint32_t kernel_h;
    /** @brief [en] Kernel width. @brief [zh] 卷积核宽度。 */
    uint32_t kernel_w;
    /** @brief [en] Vertical stride. @brief [zh] 纵向步长。 */
    uint32_t stride_h;
    /** @brief [en] Horizontal stride. @brief [zh] 横向步长。 */
    uint32_t stride_w;
    /** @brief [en] Zero padding on each vertical side. @brief [zh]
   * 上下各加的零填充。 */
    uint32_t pad_h;
    /** @brief [en] Zero padding on each horizontal side. @brief [zh]
   * 左右各加的零填充。 */
    uint32_t pad_w;
    /** @brief [en] Group count: 1 for a dense convolution, `in_c` for a depthwise
   * one. @brief [zh] 分组数：1 是稠密卷积，`in_c` 是深卷积。 */
    uint32_t groups;
    /** @brief [en] Input (activation) quantisation scale. @brief [zh]
   * 输入（激活）量化尺度。 */
    float input_scale;
    /** @brief [en] Input zero point. @brief [zh] 输入零点。 */
    int32_t input_zero_point;
    /** @brief [en] Output quantisation scale. @brief [zh] 输出量化尺度。 */
    float output_scale;
    /** @brief [en] Output zero point. @brief [zh] 输出零点。 */
    int32_t output_zero_point;
    /**
   * @brief [en] One weight scale per output channel, `out_c` entries; NULL
   * means a single per-tensor scale carried in `filter_tensor_scale`.
   * @brief [zh] 每输出通道一个权重尺度，`out_c` 项；NULL 表示用
   * `filter_tensor_scale` 里的 单一个 per-tensor 尺度。
   */
    const float *filter_scales;
    /** @brief [en] Per-tensor weight scale used when `filter_scales` is NULL.
   * @brief [zh] `filter_scales` 为 NULL 时使用的 per-tensor 权重尺度。 */
    float filter_tensor_scale;
    /** @brief [en] Caller-owned scratch, at least
   * `infr_backend_conv2d_i8_scratch_bytes` bytes. @brief [zh]
   * 调用方提供的临时缓冲，至少 `infr_backend_conv2d_i8_scratch_bytes` 字节。 */
    void *scratch;
    /** @brief [en] Size of `scratch` in bytes. @brief [zh] `scratch` 的字节数。
   */
    uint32_t scratch_bytes;
} infr_backend_conv2d_i8_args;

/**
 * @brief [en] How many bytes of scratch one int8 convolution needs,
 * quantisation tables included.
 * @brief [zh] 一次 int8 卷积需要多少字节临时缓冲（含量化表）。
 * @param in_h [en] Input height.
 * @param in_h [zh] 输入高度。
 * @param in_w [en] Input width.
 * @param in_w [zh] 输入宽度。
 * @param in_c [en] Input channels.
 * @param in_c [zh] 输入通道数。
 * @param out_c [en] Output channels.
 * @param out_c [zh] 输出通道数。
 * @param kernel_h [en] Kernel height.
 * @param kernel_h [zh] 卷积核高度。
 * @param kernel_w [en] Kernel width.
 * @param kernel_w [zh] 卷积核宽度。
 * @param groups [en] Group count; 1 or `in_c` today.
 * @param groups [zh] 分组数；目前只收 1 或 `in_c`。
 * @return [en] Bytes the caller must hand over, or 0 when no backend is
 * compiled in or the group count is one the backend does not implement.
 * @return [zh]
 * 调用方必须交出的字节数；没有编入后端、或分组数是本后端不实现的形态时返回 0。
 * @note [en] The per-channel multiplier and shift tables live in the same
 * buffer, so the caller allocates once and the backend never allocates at all
 * -- the reason this is a size query rather than a `malloc` behind the caller's
 * back.
 * @note [zh]
 * 每通道的乘子与移位表也放在同一块缓冲里，于是调用方只分配一次，后端自己完全不分配——
 *            这就是"先问大小"而不是背着调用方 `malloc` 的理由。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_backend_conv2d_i8_scratch_bytes(uint32_t in_h, uint32_t in_w, uint32_t in_c, uint32_t out_c,
                                              uint32_t kernel_h, uint32_t kernel_w, uint32_t groups);

/**
 * @brief [en] Run one whole int8 convolution on the vendor backend.
 * @brief [zh] 在厂商后端上跑一整次 int8 卷积。
 * @param args [en] Everything the call needs; see the struct for the units.
 * @param args [zh] 这次调用需要的一切；单位见结构体。
 * @return INFR_OK on success; INFR_ERR_INVALID_ARGUMENT for a NULL argument, a
 * group count the backend does not implement, or a scratch buffer that is too
 * small; INFR_ERR_NOT_IMPLEMENTED when no backend is compiled in.
 * @note [en] A depthwise convolution is served by the same entry point rather
 * than by a second one, because the runtime already spells it as a convolution
 * with `groups == in_c`: asking the caller to decide which vendor function to
 * call would move a backend detail into every call site, and the two vendor
 * bodies disagree about filter layout (`[out_c][kh][kw][1]` against
 * `[1][kh][kw][C]`), which is exactly the kind of thing a seam should own.
 * @note [zh] 深卷积用同一个入口而不是第二个入口，因为运行时本来就是把它写成
 * `groups == in_c`
 * 的卷积：让调用方决定该调哪个厂商函数，等于把后端细节推到每个调用点；而两个厂商体对滤波
 * 布局的要求相反（`[out_c][kh][kw][1]` 对
 * `[1][kh][kw][C]`），这正是接缝该负责的事。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_backend_conv2d_i8(const infr_backend_conv2d_i8_args *args);

/**
 * @brief [en] The arguments of one int8 fully-connected layer.
 * @brief [zh] 一次 int8 全连接的实参。
 * @note [en] One call covers a whole row: `out_c` outputs from `terms` inputs.
 * That is precisely why this cannot be an `fc` kernel row -- the kernel
 * contract is one dot product and carries neither `terms` nor `out_c`.
 * The filter is `[out_c][terms]` row-major, which is the same layout the
 * reference keeps, so unlike the depthwise case nothing has to be restated.
 * @note [zh] 一次调用覆盖一整行：`terms` 个输入得到 `out_c`
 * 个输出。这正是它做不成 `fc` 内核行的 原因——内核契约是一次点积，既不带 `terms`
 * 也不带 `out_c`。滤波是 `[out_c][terms]`
 * 行主序，与参考保持一致，所以与深卷积不同，这里没有需要重述的东西。
 * @note [en] The requantisation arrives as the resolved q31 pair rather than as
 * scales: the graph has already turned the ratio into that pair once, and a
 * second derivation here would be a second opinion about rounding.
 * @note [zh] 再量化以**已解析的 q31
 * 对**传入，而不是尺度：图层已经把那比值算成这对数一次，这里再推
 * 一次就是对舍入的第二个意见。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_backend_fc_i8_args {
    /** @brief [en] One row of `terms` inputs. @brief [zh] 一行 `terms` 个输入。
   */
    const int8_t *input;
    /** @brief [en] `[out_c][terms]`, row-major. @brief [zh]
   * `[out_c][terms]`，行主序。 */
    const int8_t *filter;
    /** @brief [en] Optional bias, `out_c` values. @brief [zh] 可选偏置，`out_c`
   * 个值。 */
    const int32_t *bias;
    /** @brief [en] `out_c` outputs. @brief [zh] `out_c` 个输出。 */
    int8_t *output;
    /** @brief [en] Reduction length. @brief [zh] 归约长度。 */
    uint32_t terms;
    /** @brief [en] Output channels. @brief [zh] 输出通道数。 */
    uint32_t out_c;
    /** @brief [en] Q0.31 multiplier of the requantisation. @brief [zh] 再量化的
   * Q0.31 乘子。 */
    int32_t multiplier_q31;
    /** @brief [en] Its shift. @brief [zh] 对应的移位量。 */
    int32_t shift;
    /** @brief [en] Output zero point. @brief [zh] 输出零点。 */
    int32_t output_zero_point;
    /* Every doxygen block in this header ends with the closer on a line of its own, and that is a
     * documentation-build requirement rather than a style choice: `docs/build.py` drops the `[zh]`
     * half before Doxygen runs the English build, so a closer sharing a line with `[zh]` text
     * disappears with it and leaves the block open. The pipeline then stops with "1 block
     * comment(s) unclosed" and Doxygen documents nothing -- measured on 2026-12-08. This file was
     * written on 2026-12-04 and the documentation leg had not been triggered since, so the defect
     * sat here invisible until a commit carried the `:book:` trigger. Written down because the next
     * field added to this header will be written the same way.
     *
     * 本头文件里每一个 doxygen 块都以独占一行的结束符收尾，这是**文档构建的要求**而不是风格选择：
     * `docs/build.py` 在 Doxygen 跑英文构建之前会丢掉 `[zh]` 那一半，所以与 `[zh]` 同行写的结束符
     * 会一起消失、把注释块留在打开状态。流水线于是停在"1 block comment(s) unclosed"，Doxygen
     * 什么都不记录——2026-12-08 实测。本文件写于 2026-12-04，而文档腿此后一直没被触发，所以这个
     * 缺陷一直隐形，直到某次提交带上 `:book:` 触发词。写在这里，是因为下一个往本头文件加字段的人
     * 会照着同一种写法写。 */
    /** @brief [en] Scratch from `infr_backend_fc_i8_scratch_bytes`, or NULL when that returned 0.
     * @brief [zh] 来自 `infr_backend_fc_i8_scratch_bytes` 的临时缓冲；它返回 0 时为 NULL。
     */
    void *scratch;
    /** @brief [en] How many bytes `scratch` has. @brief [zh] `scratch` 有多少字节。 */
    uint32_t scratch_bytes;
} infr_backend_fc_i8_args;

/**
 * @brief [en] How many bytes of scratch one int8 fully-connected needs.
 * @brief [zh] 一次 int8 全连接需要多少字节临时缓冲。
 * @param terms [en] Reduction length; 0 yields 0.
 * @param terms [zh] 归约长度；为 0 时返回 0。
 * @param out_c [en] Output channels.
 * @param out_c [zh] 输出通道数。
 * @return [en] Bytes the caller must hand over, or 0 when neither scratch nor a
 * backend is present.
 * @return [zh] 调用方必须交出的字节数；既不需要缓冲、也没有编入后端时返回 0。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_backend_fc_i8_scratch_bytes(uint32_t terms, uint32_t out_c);

/**
 * @brief [en] Run one int8 fully-connected row on the vendor backend.
 * @brief [zh] 在厂商后端上跑一行 int8 全连接。
 * @param args [en] Everything the call needs.
 * @param args [zh] 这次调用需要的一切。
 * @return INFR_OK on success; INFR_ERR_INVALID_ARGUMENT for a NULL argument, a
 * zero length, or a multiplier of zero (the "portable form only" record this
 * seam cannot use); INFR_ERR_NOT_IMPLEMENTED when no backend is compiled in.
 * @note [en] The input is **not** centred here. `infr_scalar_fc_i8` accumulates
 * `x * w` with no zero-point correction -- centring is the graph layer's job --
 * while the vendor call applies its own `input_offset` internally, so this seam
 * passes zero. Measured: handing the zero point over made every channel differ
 * by full scale.
 * @note [zh] 这里的输入**不做定心**。`infr_scalar_fc_i8` 累加 `x * w`
 * 时不做零点修正——定心是图层的 活——而厂商调用在内部应用自己的
 * `input_offset`，所以本接缝传 0。实测：把零点交出去会让每个通道
 * 差满量程。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_backend_fc_i8(const infr_backend_fc_i8_args *args);

/**
 * @brief [en] One float convolution, described the way a shape-driven library
 * needs it.
 * @brief [zh] 一次 float 卷积，按带形状的库需要的方式描述。
 * @note [en] Same reason as the int8 struct: this is the boundary where the
 * shape-free kernel contract stops applying, so every field is explicit. There
 * is no scratch and no size query here on purpose -- a float backend that wants
 * packing buffers owns them itself, and a caller that must first ask "how many
 * bytes" would have to know which vendor answered. The seam is try-then-fall-
 * back: `INFR_ERR_NOT_IMPLEMENTED` is the normal answer in a build without a
 * backend, and the composed layer keeps its scalar path.
 * @note [zh] 与 int8
 * 那个结构体同一个理由：这是无形状内核契约失效的边界，所以每个字段都显式给出。
 * 这里**刻意没有**临时缓冲、也没有尺寸查询——需要打包缓冲的浮点后端自己拥有它们，而"先问多少字节"
 * 会逼调用方知道是哪个厂商在回答。接缝是"先试再落回"：没有后端的构建里
 * `INFR_ERR_NOT_IMPLEMENTED` 就是正常答案，组合层保留自己的标量路径。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_backend_conv2d_f32_args {
    /**
   * @brief [en] Input activations, NHWC, `in_h * in_w * in_c` floats.
   * @brief [zh] 输入激活，NHWC，`in_h * in_w * in_c` 个 float。
   */
    const float *input;
    /**
   * @brief [en] Filter weights, OHWI, `out_c * kernel_h * kernel_w * in_c /
   * groups` floats.
   * @brief [zh] 滤波权重，OHWI，`out_c * kernel_h * kernel_w * in_c / groups`
   * 个 float。
   */
    const float *filter;
    /**
   * @brief [en] Per-output-channel bias, `out_c` entries; NULL means zero.
   * @brief [zh] 每输出通道的偏置，`out_c` 项；NULL 表示全零。
   */
    const float *bias;
    /**
   * @brief [en] Output activations, NHWC, `out_h * out_w * out_c` floats.
   * @brief [zh] 输出激活，NHWC，`out_h * out_w * out_c` 个 float。
   */
    float *output;
    /** @brief [en] Input height. @brief [zh] 输入高度。 */
    uint32_t in_h;
    /** @brief [en] Input width. @brief [zh] 输入宽度。 */
    uint32_t in_w;
    /** @brief [en] Input channels. @brief [zh] 输入通道数。 */
    uint32_t in_c;
    /** @brief [en] Output height. @brief [zh] 输出高度。 */
    uint32_t out_h;
    /** @brief [en] Output width. @brief [zh] 输出宽度。 */
    uint32_t out_w;
    /** @brief [en] Output channels. @brief [zh] 输出通道数。 */
    uint32_t out_c;
    /** @brief [en] Kernel height. @brief [zh] 卷积核高度。 */
    uint32_t kernel_h;
    /** @brief [en] Kernel width. @brief [zh] 卷积核宽度。 */
    uint32_t kernel_w;
    /** @brief [en] Row stride. @brief [zh] 行方向步长。 */
    uint32_t stride_h;
    /** @brief [en] Column stride. @brief [zh] 列方向步长。 */
    uint32_t stride_w;
    /** @brief [en] Padding on every side of the rows. @brief [zh]
   * 行方向四边共用的填充量。 */
    uint32_t pad_h;
    /** @brief [en] Padding on every side of the columns. @brief [zh]
   * 列方向四边共用的填充量。 */
    uint32_t pad_w;
    /** @brief [en] 1 for a dense convolution, `in_c` for a depthwise one. @brief [zh] 稠密卷积为 1，深卷积为 `in_c`。 */
    uint32_t groups;
} infr_backend_conv2d_f32_args;

/**
 * @brief [en] Run one float convolution on the vendor backend, or say there is
 * none.
 * @brief [zh] 在厂商后端上跑一次 float 卷积，或者说清楚没有后端。
 * @param args [en] Everything the call needs.
 * @param args [zh] 这次调用需要的一切。
 * @return INFR_OK on success; INFR_ERR_INVALID_ARGUMENT for a NULL argument or
 * a zero dimension; INFR_ERR_NOT_IMPLEMENTED when no backend is compiled in;
 * INFR_ERR_UNSUPPORTED for a geometry the backend declines, so the caller falls
 * back instead of approximating.
 * @note [en] Depthwise goes through the same entry: `groups == in_c` is a
 * depthwise convolution, and a vendor that models groups natively needs no
 * special case. The reference filter layout is OHWI in both forms, which is
 * what the vendor wants too -- unlike the int8 depthwise path, no relayout
 * happens here.
 * @note [zh] 深卷积走同一个入口：`groups == in_c`
 * 就是深卷积，原生支持分组的厂商不需要特例。 两种形式的参考权重布局都是
 * OHWI，也正是厂商要的布局——与 int8 的深卷积路径不同，这里不做重排。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_backend_conv2d_f32(const infr_backend_conv2d_f32_args *args);

/**
 * @brief [en] 1 when this build carries a float convolution backend, 0
 * otherwise.
 * @brief [zh] 本次构建带有 float 卷积后端时返回 1，否则 0。
 * @return [en] 1 or 0; it answers for the convolution capability only, not for
 * the whole vendor tier.
 * @return [zh] 1 或 0；它只回答卷积这条能力，不代表整个厂商档。
 * @note [en] `infr_backend_present()` answers for one vendor library, so a
 * build can carry a float convolution backend and still report "no backend"
 * there. Callers that pin **which internal path** runs -- the dispatch counters
 * do -- need this narrower question, otherwise their expectations are a
 * statement about the build configuration rather than about the code.
 * @note [zh] `infr_backend_present()`
 * 回答的是某一家厂商库，因此一次构建完全可以带着 float 卷积后端、
 * 在那里仍然报"没有后端"。那些钉住"内部哪条路径在跑"的调用方（派发计数器就是）需要这个更窄的问题，
 * 否则它们的断言陈述的是构建配置，而不是代码。
 * @since 0.1.0
 * @exporter
 */
int infr_backend_conv2d_f32_present(void);

/**
 * @brief [en] Multiply-accumulates at which a float convolution is big enough
 * to want the pool.
 * @brief [zh] 一个 float 卷积"大到值得用线程池"的乘加次数门限。
 * @return [en] The gate in multiply-accumulates (`out_h * out_w * out_c *
 * kernel_h * kernel_w * in_c / groups`, the same quantity the backend
 * computes). It is a compiled-in decision, not a measurement taken at run time.
 * @return [zh] 门限，单位是乘加次数（`out_h * out_w * out_c * kernel_h *
 * kernel_w * in_c /
 * groups`，与后端自己算的量一致）。它是编译期固化下来的**决策**，不是运行期现测的值。
 * @note [en] The number exists in every build, including the one with no vendor
 * backend; there it is the default that a build with the backend would use.
 * `infr_backend_conv2d_f32_present()` says whether anything reads it.
 * @note [zh]
 * 这个数字在**每一种**构建里都存在，包括没有厂商后端的那种；在那里它是带后端构建会用的
 * 默认值。有没有东西读它，由 `infr_backend_conv2d_f32_present()` 回答。
 * @note [en] Why a query instead of a constant in a header: the gate is
 * device-bound (core count, thread start-up cost, memory bandwidth all move
 * it), so what a caller needs to read is "what did
 * **this** build decide", which a compiled-in macro cannot answer once the
 * decision becomes a provisioned value.
 * @note [zh]
 * 为什么是查询而不是头文件里的常量：门限与设备强绑定（核数、起线程的代价、内存带宽都会
 * 移动它），所以调用方要读的是"**这次构建**决定了什么"；一旦决策将来变成可刷写的值，编译期宏就
 * 回答不了这个问题。
 * @since 0.1.0
 * @exporter
 */
uint64_t infr_backend_conv2d_f32_pool_min_macs(void);

/**
 * @brief [en] Whether a float convolution of this size may run on the thread
 * pool.
 * @brief [zh] 这个尺寸的 float 卷积是否可以使用线程池。
 * @param macs [en] Multiply-accumulates the convolution will perform.
 * @param macs [zh] 这次卷积要做的乘加次数。
 * @return [en] 1 when the backend should hand the operation to the pool, 0 when
 * it should run it on the calling thread. The comparison is inclusive: exactly
 * `..._pool_min_macs()` takes the pool.
 * @return [zh] 该交给线程池时返回 1，该在调用线程上跑时返回
 * 0。比较是**闭区间**：正好等于
 * `..._pool_min_macs()` 就走池。
 * @note [en] Why the boundary is the backend's decision and not the caller's:
 * below it a pool is a measured **loss** (10.1x worse at 147k), so a caller who
 * can set a thread count must not be able to set it below the point where it
 * stops being an optimisation.
 * @note [zh]
 * 为什么这条边界是后端的决定而不是调用方的：门限以下的池是实测的**亏损**（147k
 * 时慢 10.1
 * 倍），所以"能设线程数"的调用方也不该被允许把它设到"不再算优化"以下。
 * @since 0.1.0
 * @exporter
 */
int infr_backend_conv2d_f32_use_pool(uint64_t macs);

/**
 * @brief [en] Bytes in a backend policy blob: header, fingerprint, the
 * decision, and a CRC32.
 * @brief [zh] 一个后端策略 blob 的字节数：头部、指纹、决策与 CRC32。
 * @since 0.1.0
 */
#define INFR_BACKEND_POLICY_BLOB_SIZE 40U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Version of the policy blob this build writes and accepts.
 * @brief [zh] 本次构建写出并接受的策略 blob 版本。
 * @since 0.1.0
 */
#define INFR_BACKEND_POLICY_BLOB_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] The pool width this build would ask for: the adopted blob's
 * width, or the compiled-in cap when none was adopted.
 * @brief [zh] 本次构建会要的池宽度：已采用 blob
 * 的宽度；没有采用时是编译内置的上限。
 * @return [en] `min(usable CPUs, 8)` while the compiled-in policy is in force
 * -- one worker per hardware thread is a measured 5-10x **loss** on a many-core
 * host (see the sweep in `xnnpack_policy.c`), so the default caps rather than
 * follows the CPU count. A provisioned width is whatever the provisioning tool
 * measured, which is why the two are not the same number.
 * @return [zh] 编译内置策略生效时为 `min(可用 CPU 数,
 * 8)`——在多核宿主上"每硬件线程一个"实测是 5-10 倍的**亏损**（扫描见
 * `xnnpack_policy.c`），所以默认是**封顶**而不是跟随 CPU 数。刷写过
 * 的宽度就是产测工具量出来的那个宽度，这也正是两个数字不相同的原因。
 * @note [en] Why this is readable: a pool measured at one width is a different
 * arrangement from the same pool at another (S3.7 ⑥), so "how wide was this
 * device provisioned" belongs in the log next to "which gate did it use".
 * @note [zh]
 * 为什么这个值要读得出来：一个宽度的池与另一个宽度是**两种排法**（S3.7
 * ⑥），所以"这台 设备被配网成多宽"应当与"它用了哪个门限"一起进日志。
 * @since 0.1.0
 * @exporter
 */
size_t infr_backend_conv2d_f32_pool_threads(void);

/**
 * @brief [en] Write the backend policy blob: the decision *this* process is
 * using, plus the fingerprint it is valid for.
 * @brief [zh] 写出后端策略 blob：**本进程正在用**的决策，以及它对其有效的指纹。
 * @param buffer [en] Where to write it, or NULL to ask how many bytes are
 * needed.
 * @param buffer [zh] 写到哪里；传 NULL 表示只问需要多少字节。
 * @param capacity [en] Bytes available at `buffer`.
 * @param capacity [zh] `buffer` 处可用的字节数。
 * @return [en] `INFR_BACKEND_POLICY_BLOB_SIZE` always: the size is fixed, so a
 * caller can ask with `NULL, 0`, allocate, and ask again. Nothing is written
 * when the capacity is short.
 * @return [zh] 永远是
 * `INFR_BACKEND_POLICY_BLOB_SIZE`：尺寸是固定的，所以调用方可以先用 `NULL, 0`
 * 问、再分配、再问一次。容量不够时一个字节也不写。
 * @note [en] The library never touches the filesystem: this hands out
 * **bytes**, and the path, the durability and the lifetime belong to the
 * application (the shape FFTW's wisdom has, for the same reason: a library that
 * writes files breaks on a read-only rootfs and inside a container).
 * @note [zh]
 * 库不碰文件系统：这里交出的是**字节**，路径、持久化与寿命归应用（FFTW 的
 * wisdom 也是 这个形状，理由相同：会写文件的库在只读 rootfs
 * 上和容器里都会坏）。
 * @since 0.1.0
 * @exporter
 */
size_t infr_backend_policy_export(void *buffer, size_t capacity);

/**
 * @brief [en] Adopt a policy blob written by `..._export`, after checking it
 * belongs to this build and this machine.
 * @brief [zh] 采用一个由 `..._export` 写出的策略
 * blob，前提是它属于本次构建、这台机器。
 * @param buffer [en] The bytes; they are read, not kept.
 * @param buffer [zh] 字节；只读取，不保留指针。
 * @param length [en] Their length, which must be
 * `INFR_BACKEND_POLICY_BLOB_SIZE`.
 * @param length [zh] 字节数，必须等于 `INFR_BACKEND_POLICY_BLOB_SIZE`。
 * @return [en] `INFR_OK` when the blob was adopted; `INFR_ERR_INVALID_ARGUMENT`
 * for a NULL buffer or a wrong length; `INFR_ERR_UNSUPPORTED` for a blob that
 * was rejected, in which case the compiled-in policy stays in force.
 * @return [zh] 采用成功返回 `INFR_OK`；NULL 或长度不对返回
 * `INFR_ERR_INVALID_ARGUMENT`；被拒绝 返回
 * `INFR_ERR_UNSUPPORTED`，此时编译内置策略继续生效。
 * @note [en] A rejected blob is **not** an error to report upwards: it is the
 * normal outcome of a file copied from another device or left over from another
 * schema, and the right response is to keep running on the compiled-in default.
 * What must never happen is a bad blob being adopted. Rejected, in this order:
 * magic, version, reserved bits, declared size, CRC32, schema, fingerprint
 * (architecture and usable CPU count), pool width above the usable CPU count,
 * and a gate of zero.
 * @note [zh] 被拒绝的 blob
 * **不是**要往上报告的错误：从另一台设备拷来的文件、或上一个 schema 留下
 * 的文件，被拒绝是正常结果，正确反应是继续用编译内置的默认值。绝不允许发生的是**坏
 * blob 被采用**。
 * 拒绝顺序：魔数、版本、保留位、声明长度、CRC32、schema、指纹（架构与可用 CPU
 * 数）、池宽度超过 可用 CPU 数、门限为零。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_backend_policy_import(const void *buffer, size_t length);

/**
 * @brief [en] Forget an adopted policy and go back to the compiled-in one.
 * @brief [zh] 忘掉已采用的策略，回到编译内置的那一份。
 * @note [en] The operation an application needs when it is about to
 * re-provision: without it, "run the measurement again" would mean "restart the
 * process", and a provisioning step that requires a restart is a step that
 * never gets run.
 * @note [zh]
 * 应用在准备重新配网时需要的那个操作：没有它，"再量一次"就等于"重启进程"，而需要
 * 重启的配网工序等于永远不会被跑。
 * @since 0.1.0
 * @exporter
 */
void infr_backend_policy_reset(void);

/**
 * @brief [en] Mint a policy blob from a measurement someone else made: the
 * bracket where the pool lost and where it won.
 * @brief [zh] 用别处量出来的结果铸造一个策略 blob：池输了与池赢了的那个区间。
 * @param max_loser_macs [en] Largest convolution whose pooled run was measured
 * slower.
 * @param max_loser_macs [zh] 实测中"带池更慢"的最大卷积。
 * @param min_winner_macs [en] Smallest convolution whose pooled run was
 * measured faster.
 * @param min_winner_macs [zh] 实测中"带池更快"的最小卷积。
 * @param workers [en] The pool width the measurement used.
 * @param workers [zh] 那次测量使用的池宽度。
 * @param buffer [en] Where to write the blob, or NULL to only learn the size.
 * @param buffer [zh] 写到哪里；传 NULL 只问尺寸。
 * @param capacity [en] Bytes available at `buffer`.
 * @param capacity [zh] `buffer` 处可用的字节数。
 * @param written [en] Receives the blob size (`INFR_BACKEND_POLICY_BLOB_SIZE`)
 * even when the call is refused, so a caller with a short buffer learns what to
 * allocate. May be NULL.
 * @param written [zh] 收到 blob
 * 的尺寸（`INFR_BACKEND_POLICY_BLOB_SIZE`），**即使本次调用被拒绝**
 * 也写，于是缓冲区太小的调用方能知道该分配多少。可以传 NULL。
 * @return [en] `INFR_OK` when a blob was written; `INFR_ERR_INVALID_ARGUMENT`
 * for a NULL buffer, a short capacity, a zero loser, or a winner that is not
 * above the loser; `INFR_ERR_UNSUPPORTED` when the bracket is narrower than a
 * factor of two, when `workers` exceeds the usable CPU count (the same rule
 * `..._import` applies), or when the resulting gate would fall outside the
 * blob's plausible range.
 * @return [zh] 写出 blob 返回
 * `INFR_OK`；NULL、容量不足、输家为零、赢家不高于输家返回
 * `INFR_ERR_INVALID_ARGUMENT`；区间窄于 2 倍、`workers` 超过可用 CPU 数（与
 * `..._import` 同一条 规则）或算出的门限落在 blob 的合理范围之外返回
 * `INFR_ERR_UNSUPPORTED`。
 * @note [en] Why the measurement is not in the library. Timing needs a quiet
 * machine, a real build without instrumentation and a device whose thread count
 * means something; none of that belongs in a library that an application links.
 * What the library owns is the part that must not be duplicated: the rule that
 * places a gate inside a bracket, and the format that carries it. A
 * provisioning tool measures, this function mints, `..._import` adopts -- three
 * steps, three owners.
 * @note [zh]
 * 为什么测量不在库里。测量需要安静的机器、无插桩的真实构建、以及"线程数有意义"的设备；
 * 这些都不属于一个被应用链接的库。库该拥有的是**不能有第二份**的那部分：把门限放进区间的规则，以及
 * 承载它的格式。产测工具负责量、这个函数负责铸、`..._import`
 * 负责采用——三步，三个归属。
 * @note [en] The gate is placed at half of the smallest winner. That is the
 * conservative side on purpose: pooling too early was measured to cost 10.1x
 * while missing a pool costs at most 4.9x, so a wrong guess must fall on "did
 * not pool". Half of the winner is also why the bracket has to span a factor of
 * two -- a tighter bracket has no room for that margin, and a gate squeezed
 * between two close points would claim a precision the measurement does not
 * have.
 * @note [zh]
 * 门限放在"最小赢家的一半"。这是刻意站在保守侧：过早开池实测要亏 10.1
 * 倍，而漏开池最多 少赚 4.9
 * 倍，所以猜错必须落在"没开池"那边。取一半也正是"区间必须跨 2
 * 倍"的原因——更窄的区间容不下
 * 这个余量，而挤在两个相近点之间的门限会声称一个测量本身没有的精度。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_backend_policy_mint(uint64_t max_loser_macs, uint64_t min_winner_macs, uint64_t workers, void *buffer,
                                     size_t capacity, size_t *written);

/**
 * @brief [en] Version of the backend descriptor record this header declares.
 * @brief [zh] 本头文件声明的后端描述符记录版本。
 * @since 0.1.0
 */
#define INFR_BACKEND_DESCRIPTOR_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Memory layout a backend query describes.
 * @brief [zh] 一次后端查询描述的内存布局。
 * @since 0.1.0
 */
// NOLINTNEXTLINE(performance-enum-size): C ABI enum; header must parse as C99 (no fixed base type)
typedef enum infr_backend_layout {
    /** @brief [en] The caller has no layout preference or the kernel is shape-free. @brief [zh] 调用方没有布局偏好，或内核本身无形状。 */
    INFR_BACKEND_LAYOUT_ANY = 0,
    /** @brief [en] NHWC activation/filter layout. @brief [zh] NHWC 激活/滤波布局。 */
    INFR_BACKEND_LAYOUT_NHWC = 1,
    /** @brief [en] Row-major two-dimensional layout. @brief [zh] 行主序二维布局。 */
    INFR_BACKEND_LAYOUT_ROW_MAJOR = 2
} infr_backend_layout;

/**
 * @brief [en] Platform capability bits reported by the compiled build.
 * @brief [zh] 本次编译的构建报告的平台能力位。
 * @since 0.1.0
 */
// NOLINTNEXTLINE(performance-enum-size): C ABI enum; header must parse as C99 (no fixed base type)
typedef enum infr_backend_platform_bit {
    /** @brief [en] x86/x86-64 target. @brief [zh] x86/x86-64 目标。 */
    INFR_BACKEND_PLATFORM_X86 = 1U << 0,
    /** @brief [en] Arm/AArch64 target. @brief [zh] Arm/AArch64 目标。 */
    INFR_BACKEND_PLATFORM_ARM = 1U << 1,
    /** @brief [en] RISC-V target. @brief [zh] RISC-V 目标。 */
    INFR_BACKEND_PLATFORM_RISCV = 1U << 2
} infr_backend_platform_bit;

/**
 * @brief [en] Feature bits a backend or the platform query can report.
 * @brief [zh] 后端或平台查询可以报告的特性位。
 * @since 0.1.0
 */
// NOLINTNEXTLINE(performance-enum-size): C ABI enum; header must parse as C99 (no fixed base type)
typedef enum infr_backend_feature_bit {
    /** @brief [en] Arm DSP extension. @brief [zh] Arm DSP 扩展。 */
    INFR_BACKEND_FEATURE_DSP = 1U << 0,
    /** @brief [en] Arm NEON. @brief [zh] Arm NEON。 */
    INFR_BACKEND_FEATURE_NEON = 1U << 1,
    /** @brief [en] RISC-V Vector extension. @brief [zh] RISC-V Vector 扩展。 */
    INFR_BACKEND_FEATURE_RVV = 1U << 2,
    /** @brief [en] x86 SIMD instructions. @brief [zh] x86 SIMD 指令。 */
    INFR_BACKEND_FEATURE_X86_SIMD = 1U << 3,
    /** @brief [en] Backend may use a thread pool. @brief [zh] 后端可能使用线程池。 */
    INFR_BACKEND_FEATURE_THREADS = 1U << 4,
    /** @brief [en] Float path is compiled. @brief [zh] 浮点路径已编译。 */
    INFR_BACKEND_FEATURE_F32 = 1U << 5,
    /** @brief [en] Int8 path is compiled. @brief [zh] int8 路径已编译。 */
    INFR_BACKEND_FEATURE_INT8 = 1U << 6,
    /** @brief [en] Backend operation is deterministic. @brief [zh] 后端操作具有确定性。 */
    INFR_BACKEND_FEATURE_DETERMINISTIC = 1U << 7
} infr_backend_feature_bit;

/**
 * @brief [en] One capability question to a backend descriptor.
 * @brief [zh] 向后端描述符提出的一个能力问题。
 * @note [en] `shape` and `quant_params` are optional; a shape-free kernel query
 * may leave both NULL. `struct_size` lets later fields be appended without
 * changing the meaning of an older caller's record.
 * @note [zh] `shape` 与 `quant_params` 可选；无形状内核查询可都传 NULL。
 * `struct_size` 让后续字段可以追加，而不改变旧调用方记录的含义。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_backend_query {
    /** @brief [en] Size of this record in bytes. @brief [zh] 本记录的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Operator/kernel name, e.g. `conv2d` or `fc`. @brief [zh] 算子/内核名，如 `conv2d` 或 `fc`。 */
    const char *op;
    /** @brief [en] Activation/input dtype. @brief [zh] 激活/输入 dtype。 */
    infr_dtype dtype;
    /** @brief [en] Quantisation scheme. @brief [zh] 量化方案。 */
    infr_quant_kind quant;
    /** @brief [en] Optional shape; NULL means unconstrained. @brief [zh] 可选形状；NULL 表示不约束。 */
    const infr_shape *shape;
    /** @brief [en] Required memory layout. @brief [zh] 所需内存布局。 */
    infr_backend_layout layout;
    /** @brief [en] Optional quantisation record. @brief [zh] 可选量化记录。 */
    const infr_quant *quant_params;
} infr_backend_query;

/**
 * @brief [en] One typed call handed to a prepared backend handle.
 * @brief [zh] 交给已准备后端句柄的一次类型化调用。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_backend_call {
    /** @brief [en] Input buffers. @brief [zh] 输入缓冲。 */
    const void *const *inputs;
    /** @brief [en] Number of input buffers. @brief [zh] 输入缓冲数。 */
    uint32_t input_count;
    /** @brief [en] Output buffers. @brief [zh] 输出缓冲。 */
    void *const *outputs;
    /** @brief [en] Number of output buffers. @brief [zh] 输出缓冲数。 */
    uint32_t output_count;
    /** @brief [en] Caller-owned scratch. @brief [zh] 调用方拥有的临时缓冲。 */
    void *scratch;
    /** @brief [en] Scratch bytes available. @brief [zh] 可用临时缓冲字节数。 */
    uint32_t scratch_bytes;
} infr_backend_call;
struct infr_backend_descriptor;
/** @brief [en] Capability query callback. @brief [zh] 能力查询回调。 @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_backend_query_fn)(const struct infr_backend_descriptor *backend,
                                             const infr_backend_query *query);
/** @brief [en] Prepare callback; caller owns the handle. @brief [zh] 准备回调；句柄归调用方。 @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_backend_prepare_fn)(const struct infr_backend_descriptor *backend,
                                               const infr_backend_query *query, void *handle, uint32_t handle_bytes);
/** @brief [en] Run callback over a prepared handle. @brief [zh] 在已准备句柄上运行的回调。 @since 0.1.0
 * @exporter
 */
typedef infr_status (*infr_backend_run_fn)(const struct infr_backend_descriptor *backend, void *handle,
                                           const infr_backend_call *call);
/** @brief [en] Release callback for a prepared handle. @brief [zh] 释放已准备句柄的回调。 @since 0.1.0
 * @exporter
 */
typedef void (*infr_backend_release_fn)(const struct infr_backend_descriptor *backend, void *handle);

/**
 * @brief [en] Versioned static backend/tier descriptor.
 * @brief [zh] 版本化的静态后端/档位描述符。
 * @note [en] The descriptor carries capability/query metadata and a caller-owned
 * lifecycle contract. `prepare`/`run`/`release` may be NULL when a backend has
 * no state to prepare yet; `query` is always present. The struct contains no
 * vendor types, so the public header stays independent of CMSIS-NN/XNNPACK.
 * @note [zh] 描述符携带能力/查询元数据与调用方拥有的生命周期契约。后端尚无
 * 状态可准备时 `prepare`/`run`/`release` 可为 NULL；`query` 总是存在。结构体
 * 不含厂商类型，公开头因此与 CMSIS-NN/XNNPACK 独立。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_backend_descriptor {
    /** @brief [en] Size of this record in bytes. @brief [zh] 本记录的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Descriptor contract version. @brief [zh] 描述符契约版本。 */
    uint32_t version;
    /** @brief [en] Stable backend/tier name. @brief [zh] 稳定后端/档位名。 */
    const char *name;
    /** @brief [en] Kernel tier this descriptor represents. @brief [zh] 本描述符代表的档位。 */
    infr_tier tier;
    /** @brief [en] Platform bits this build supports. @brief [zh] 本次构建支持的平台位。 */
    uint32_t platform_mask;
    /** @brief [en] Feature bits this build enables. @brief [zh] 本次构建启用的特性位。 */
    uint32_t feature_flags;
    /** @brief [en] Bytes of caller-owned prepared handle (0 when stateless). @brief [zh] 调用方准备的句柄字节数（无状态时为 0）。 */
    uint32_t handle_bytes;
    /** @brief [en] Required alignment of that handle. @brief [zh] 该句柄所需对齐。 */
    uint32_t handle_alignment;
    /** @brief [en] Required alignment of scratch buffers. @brief [zh] 临时缓冲所需对齐。 */
    uint32_t scratch_alignment;
    /** @brief [en] Nonzero when results are deterministic. @brief [zh] 结果确定时非零。 */
    uint8_t deterministic;
    /** @brief [en] Nonzero when a thread pool may be used. @brief [zh] 可能使用线程池时非零。 */
    uint8_t uses_threads;
    /** @brief [en] Nonzero when the backend is allowed on bare metal. @brief [zh] 允许在裸机上使用时非零。 */
    uint8_t baremetal_ok;
    /** @brief [en] Reserved; must be zero. @brief [zh] 保留；必须为零。 */
    uint8_t reserved;
    /** @brief [en] Capability query callback (required). @brief [zh] 能力查询回调（必需）。 */
    infr_backend_query_fn query;
    /** @brief [en] Optional prepare callback. @brief [zh] 可选准备回调。 */
    infr_backend_prepare_fn prepare;
    /** @brief [en] Optional run callback. @brief [zh] 可选运行回调。 */
    infr_backend_run_fn run;
    /** @brief [en] Optional release callback. @brief [zh] 可选释放回调。 */
    infr_backend_release_fn release;
} infr_backend_descriptor;

/**
 * @brief [en] Platform/toolchain capability snapshot of this build.
 * @brief [zh] 本次构建的平台/工具链能力快照。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_backend_platform_info {
    /** @brief [en] Size of this record in bytes. @brief [zh] 本记录的字节数。 */
    uint32_t struct_size;
    /** @brief [en] Snapshot contract version. @brief [zh] 快照契约版本。 */
    uint32_t version;
    /** @brief [en] Platform bits of the target. @brief [zh] 目标平台位。 */
    uint32_t platform_mask;
    /** @brief [en] ISA/toolchain feature bits. @brief [zh] ISA/工具链特性位。 */
    uint32_t feature_flags;
    /** @brief [en] RISC-V VLEN in bits, or 0 when unknown/not RVV. @brief [zh] RISC-V VLEN（位）；未知或非 RVV 时为 0。 */
    uint32_t vlen_bits;
    /** @brief [en] Number of descriptors in the static table. @brief [zh] 静态表中的描述符数量。 */
    uint32_t backend_count;
} infr_backend_platform_info;

/**
 * @brief [en] Number of static backend/tier descriptors compiled into this build.
 * @brief [zh] 本次构建编入的静态后端/档位描述符数量。
 * @return [en] Descriptor count.
 * @return [zh] 描述符数量。
 * @since 0.1.0
 * @exporter
 */
uint32_t infr_backend_descriptor_count(void);

/**
 * @brief [en] Descriptor at a table index, or NULL when out of range.
 * @brief [zh] 表中打下标的描述符；越界时返回 NULL。
 * @param index [en] Descriptor index.
 * @param index [zh] 描述符下标。
 * @return [en] Static descriptor pointer or NULL.
 * @return [zh] 静态描述符指针或 NULL。
 * @since 0.1.0
 * @exporter
 */
const infr_backend_descriptor *infr_backend_descriptor_at(uint32_t index);

/**
 * @brief [en] Find a descriptor by its stable name.
 * @brief [zh] 按稳定名查找描述符。
 * @param name [en] Descriptor name, e.g. `scalar`, `cmsis_nn`, `xnnpack`.
 * @param name [zh] 描述符名，如 `scalar`、`cmsis_nn`、`xnnpack`。
 * @return [en] Matching descriptor or NULL.
 * @return [zh] 匹配的描述符或 NULL。
 * @since 0.1.0
 * @exporter
 */
const infr_backend_descriptor *infr_backend_descriptor_find(const char *name);

/**
 * @brief [en] Ask one backend descriptor whether it supports a capability cell.
 * @brief [zh] 询问一个后端描述符是否支持某能力格。
 * @param backend [en] Descriptor to query; must not be NULL.
 * @param backend [zh] 要查询的描述符；不得为空。
 * @param query [en] Capability query; must not be NULL and must name an op.
 * @param query [zh] 能力查询；不得为空且必须给出 op。
 * @return [en] `INFR_OK` when supported; `INFR_ERR_UNSUPPORTED` when the backend
 * does not declare the cell or refuses the shape/layout; `INFR_ERR_NOT_IMPLEMENTED`
 * when the backend is compiled out or its required build path is absent;
 * `INFR_ERR_INVALID_ARGUMENT` for malformed arguments.
 * @return [zh] 支持时返回 `INFR_OK`；后端未声明该格或拒绝形状/布局时返回
 * `INFR_ERR_UNSUPPORTED`；后端未编入或所需构建路径缺席时返回
 * `INFR_ERR_NOT_IMPLEMENTED`；参数畸形时返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_backend_descriptor_query(const infr_backend_descriptor *backend, const infr_backend_query *query);

/**
 * @brief [en] Read this build's platform/toolchain capability snapshot.
 * @brief [zh] 读取本次构建的平台/工具链能力快照。
 * @param out [en] Destination; `struct_size` must be set by the caller or zero.
 * @param out [zh] 输出；`struct_size` 可由调用方设置，也可为 0。
 * @return [en] `INFR_OK`, or `INFR_ERR_INVALID_ARGUMENT` for a NULL destination.
 * @return [zh] 成功返回 `INFR_OK`；输出为空返回 `INFR_ERR_INVALID_ARGUMENT`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_backend_platform_query(infr_backend_platform_info *out);

#ifdef __cplusplus
}
#endif
