// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/tensor.h>
#include <infinfer/runtime/workspace.h>
// Conan::ImportEnd

// C linkage, because this header is included from C and from the C++ core.
#ifdef __cplusplus
extern "C" {
#endif

/*!
 * @ingroup group_runtime
 * @file graph.h
 *
 * @brief [en] L2 operator semantics: the operators the graph layer assembles out
 *            of registered kernels.
 * @brief [zh] L2 算子语义：图层用已注册的 kernel 组合出来的算子。
 * @note [en] A convolution is not a kernel: shape has no place in a kernel
 *            signature, and a convolution needs kernel extent, stride and padding
 *            before it can do any arithmetic -- so it lives here, where shape is
 *            allowed, and is built from the registered `fc` dot product plus the
 *            registered `add` for the bias. `matrix.yml` records that dependency
 *            in its `composed` section, and that is the only place the composition
 *            is written down.
 * @note [zh] 卷积不是 kernel：kernel 签名里不出现 shape，而卷积必须先知道
 *            核大小、步长与填充才能算第一个乘加——所以它住在这里（这里允许 shape），
 *            由已注册的 `fc` 点积和已注册的 `add`（加偏置）组合而成。`matrix.yml`
 *            的 `composed` 段记录了这个依赖，那是这份组合唯一的书面来源。
 * @note [en] Every operator here is shape-explicit and allocation-free: the caller
 *            brings the tensors and a workspace, and the operator returns the
 *            workspace cursor to where it found it. That is what keeps `EVAL` from
 *            growing as a graph executes.
 * @note [zh] 这里的每个算子都显式吃 shape、且不分配内存：调用方带来张量与工作区，
 *            算子在返回前把工作区游标退回原处。这正是 `EVAL` 不会随图的执行而长胖
 *            的原因。
 * @note [en] Supported subset, stated so it fails loudly instead of silently
 *            degrading: fp32 only, unquantized only, batch 1, rank 4 NHWC input and
 *            output, filter in OHWI order, `groups` either 1 or `in_channels`.
 *            Anything else returns INFR_ERR_UNSUPPORTED.
 * @note [zh] 支持的子集写在这里，好让它**响亮失败**而不是悄悄降级：仅 fp32、仅非量化、
 *            batch 为 1、输入输出为 4 维 NHWC、滤波器按 OHWI 排列、`groups` 只允许 1
 *            或 `in_channels`。其余一律返回 INFR_ERR_UNSUPPORTED。
 * @note [en] Claim `kat-cross-target` (L2), pinned by `k2_conv_micro` (KAT chain `k2`).
 * @note [zh] 主张 `kat-cross-target`（L2），由 `k2_conv_micro`（KAT 链 `k2`）钉住。
 * @since 0.1.0
 */

/**
 * @brief [en] Geometry of a convolution: what the shape-dependent part needs.
 * @brief [zh] 卷积的几何参数：依赖 shape 的那部分需要的东西。
 * @note [en] Zero-initialise this struct, then assign the fields you mean. Two fields are
 *            sentinels -- `pad_bottom`/`pad_right` mean "same as `pad_h`/`pad_w`" when 0 -- so
 *            a caller that only assigns the near-side pads and leaves these two uninitialised
 *            hands the operator whatever was on the stack. That is not a theoretical hazard:
 *            it silently broke the `k2` chain for a whole day, because every C++
 *            caller in the test suite writes `params{}` and only the C chains did not.
 *            `infr_conv2d_params params = {0};` in C, `infr_conv2d_params params{};` in C++.
 * @note [zh] 请**先清零**这个结构体，再赋值你关心的字段。其中两个字段是哨兵——
 *            `pad_bottom`/`pad_right` 为 0 表示「与 `pad_h`/`pad_w` 相同」——所以只赋近端填充、
 *            把这两个留在未初始化的调用方，等于把栈上的内容交给算子。这不是理论风险：
 *            它让 `k2` 链静默坏了一整天，因为测试套件里每个 C++ 调用方都写
 *            `params{}`，恰恰只有 C 链没有。C 里写 `infr_conv2d_params params = {0};`，
 *            C++ 里写 `infr_conv2d_params params{};`。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_conv2d_params {
    /**
     * @brief [en] Filter height in pixels.
     * @brief [zh] 滤波器的高度（像素）。
     */
    uint32_t kernel_h;
    /**
     * @brief [en] Filter width in pixels.
     * @brief [zh] 滤波器的宽度（像素）。
     */
    uint32_t kernel_w;
    /**
     * @brief [en] Vertical step between output pixels; must be at least 1.
     * @brief [zh] 相邻输出像素的纵向步长；至少为 1。
     */
    uint32_t stride_h;
    /**
     * @brief [en] Horizontal step between output pixels; must be at least 1.
     * @brief [zh] 相邻输出像素的横向步长；至少为 1。
     */
    uint32_t stride_w;
    /**
     * @brief [en] Zero padding added on each side vertically.
     * @brief [zh] 上下各加的零填充。
     */
    uint32_t pad_h;
    /**
     * @brief [en] Zero padding added on each side horizontally.
     * @brief [zh] 左右各加的零填充。
     */
    uint32_t pad_w;
    /**
     * @brief [en] Input channels; must equal the input tensor's innermost extent.
     * @brief [zh] 输入通道数；必须等于输入张量最内轴长度。
     */
    uint32_t in_channels;
    /**
     * @brief [en] Output channels; must equal the filter's outermost extent.
     * @brief [zh] 输出通道数；必须等于滤波器最外轴长度。
     */
    uint32_t out_channels;
    /**
     * @brief [en] 1 for a dense convolution, `in_channels` for a depthwise one.
     * @brief [zh] 1 表示普通卷积，`in_channels` 表示逐通道（depthwise）卷积。
     */
    uint32_t groups;
    /**
     * @brief [en] Zero padding added below; 0 means "same as `pad_h`".
     * @brief [zh] 下侧补零；为 0 表示与 `pad_h` 相同。
     * @note [en] Last in the struct on purpose: a caller that lists the first nine fields
     *            positionally still means what it meant.
     * @note [zh] 刻意放在结构体最后：按位置列出前九个字段的调用者，语义仍然是原来的。
     */
    uint32_t pad_bottom;
    /**
     * @brief [en] Zero padding added on the right; 0 means "same as `pad_w`".
     * @brief [zh] 右侧补零；为 0 表示与 `pad_w` 相同。
     */
    uint32_t pad_right;
    /**
     * @brief [en] Vertical spacing between filter taps; 0 or 1 means a dense window.
     * @brief [zh] 滤波器抽头之间的纵向间隔；0 或 1 表示稠密窗口。
     * @note [en] Last in the struct on purpose, like `pad_bottom`/`pad_right` before it: a
     *            caller that lists the earlier fields positionally still means what it meant.
     *            A value above 1 changes the geometry to the **effective** kernel
     *            `(kernel_h - 1) * dilation_h + 1`; the gather refuses it until it learns to
     *            step, which is a refusal rather than a wrong window.
     * @note [zh] 与前面的 `pad_bottom`/`pad_right` 一样刻意放在结构体末尾：按位置列出前面字段
     *           的调用者，语义仍然是原来的。大于 1 的值把几何换成**有效核**
     *           `(kernel_h - 1) * dilation_h + 1`；采集路径在学会跳步之前会拒绝它——是拒绝，
     *           不是算错窗口。
     */
    uint32_t dilation_h;
    /**
     * @brief [en] Horizontal spacing between filter taps; 0 or 1 means a dense window.
     * @brief [zh] 滤波器抽头之间的横向间隔；0 或 1 表示稠密窗口。
     */
    uint32_t dilation_w;
} infr_conv2d_params;

/**
 * @brief [en] Version of the convolution execution trace record.
 * @brief [zh] 卷积执行轨迹记录的版本。
 * @since 0.1.0
 */
#define INFR_CONV2D_TRACE_VERSION 1U /* NOLINT(cppcoreguidelines-macro-usage) */

/**
 * @brief [en] Which execution path a convolution selected.
 * @brief [zh] 卷积实际选择的执行路径。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_conv2d_path { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written. */
                                /**
   * @brief [en] The composed scalar/kernel path, including fused 3x3 and packed
   *            weight bodies.
   * @brief [zh] 组合式标量/内核路径，包括融合 3x3 与打包权重主体。
   */
                                INFR_CONV2D_PATH_SCALAR = 0,
                                /**
   * @brief [en] The whole convolution ran on the vendor backend.
   * @brief [zh] 整次卷积在厂商后端上运行。
   */
                                INFR_CONV2D_PATH_VENDOR = 1,
                                /**
   * @brief [en] The fp16 storage path widened windows to f32.
   * @brief [zh] fp16 存储路径把窗口扩成 f32 后计算。
   */
                                INFR_CONV2D_PATH_F16 = 2
} infr_conv2d_path;

/**
 * @brief [en] Why a convolution fell back from an opportunistic path.
 * @brief [zh] 卷积从机会性路径回退的原因。
 * @note [en] Bits accumulate; zero means no fallback occurred. The fallback
 *            paths produce bit-identical output to the path they replace.
 * @note [zh] 位会累积；零表示没有发生回退。回退路径与被替代路径的输出逐位相同。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_conv2d_fallback_bit { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written. */
                                        /**
   * @brief [en] No fallback; the selected path ran directly.
   * @brief [zh] 无回退；所选路径直接运行。
   */
                                        INFR_CONV2D_FALLBACK_NONE = 0,
                                        /**
   * @brief [en] The int8 vendor path could not allocate its caller-owned scratch.
   * @brief [zh] int8 厂商路径无法分配调用方持有的临时缓冲。
   */
                                        INFR_CONV2D_FALLBACK_VENDOR_SCRATCH = 1U << 0,
                                        /**
   * @brief [en] A compiled vendor backend was asked and refused the call.
   * @brief [zh] 已编入的厂商后端被调用但拒绝了本次调用。
   */
                                        INFR_CONV2D_FALLBACK_VENDOR_REFUSED = 1U << 1,
                                        /**
   * @brief [en] Halo staging could not fit in the workspace; the border-checked
   *            gather was used.
   * @brief [zh] 边框暂存放不进工作区；改用带边界检查的 gather。
   */
                                        INFR_CONV2D_FALLBACK_HALO_WORKSPACE = 1U << 2,
                                        /**
   * @brief [en] Packed weight tiles could not fit in the workspace; row-major
   *            weights were used.
   * @brief [zh] 打包权重小块放不进工作区；改用行主序权重。
   */
                                        INFR_CONV2D_FALLBACK_PACK_WORKSPACE = 1U << 3
} infr_conv2d_fallback_bit;

/**
 * @brief [en] Per-call execution trace for one convolution.
 * @brief [zh] 单次卷积的逐调用执行轨迹。
 * @note [en] The trace is caller-owned and has no hidden state. A caller
 *            zero-initialises it and passes it to the `_trace` entry points;
 *            `struct_size == 0` or the current size is accepted, and `version`
 *            may be zero or `INFR_CONV2D_TRACE_VERSION`.
 * @note [zh] 轨迹归调用方持有、无隐藏状态。调用方清零后传给 `_trace` 入口；
 *           `struct_size` 为 0 或当前大小均可，`version` 可为 0 或
 *           `INFR_CONV2D_TRACE_VERSION`。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_conv2d_trace {
    /**
     * @brief [en] Size of this record; the call writes the current size.
     * @brief [zh] 本记录大小；调用会写入当前大小。
     */
    uint32_t struct_size;
    /**
     * @brief [en] Trace contract version written by the call.
     * @brief [zh] 调用写入的轨迹契约版本。
     */
    uint32_t version;
    /**
     * @brief [en] Selected execution path as an `infr_conv2d_path`.
     * @brief [zh] 所选执行路径，取值属于 `infr_conv2d_path`。
     */
    uint32_t path;
    /**
     * @brief [en] Accumulated `infr_conv2d_fallback_bit` mask.
     * @brief [zh] 累积的 `infr_conv2d_fallback_bit` 位掩码。
     */
    uint32_t fallback_mask;
} infr_conv2d_trace;

/**
 * @brief [en] Output shape of a convolution, so callers do not re-derive it.
 * @brief [zh] 卷积的输出形状，免得每个调用方自己再推一遍。
 * @param params [en] Geometry; must not be NULL.
 * @param params [zh] 几何参数；不得为 NULL。
 * @param input_shape [en] Rank-4 NHWC input descriptor; must not be NULL.
 * @param input_shape [zh] 4 维 NHWC 输入描述符；不得为 NULL。
 * @param out_shape [en] Receives `[1, out_h, out_w, out_channels]`.
 * @param out_shape [zh] 接收 `[1, out_h, out_w, out_channels]`。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL argument, a rank other
 *         than 4, a zero stride, or a filter larger than the padded input.
 * @note [en] The extent arithmetic lives in one place because getting it wrong is
 *            silent: an off-by-one output height still produces plausible numbers,
 *            just shifted.
 * @note [zh] 尺寸算术只写一处，因为算错是**无声的**：输出高度差一格，结果照样是一堆
 *            看起来合理的数字，只是整体错位。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_conv2d_output_shape(const infr_conv2d_params *params, const infr_shape *input_shape,
                                     infr_shape *out_shape);

/**
 * @brief [en] fp32/fp16 convolution (dense or depthwise) over an NHWC tensor.
 * @brief [zh] 在 NHWC 张量上做 fp32/fp16 卷积（普通或逐通道）。
 * @param input [en] Rank-4 NHWC fp32/fp16 input, `[1, in_h, in_w, in_channels]`; input, filter
 *             and output must share fp32 or fp16 dtype.
 * @param input [zh] 4 维 NHWC fp32/fp16 输入，`[1, in_h, in_w, in_channels]`；输入、滤波器与
 *            输出必须同为 fp32 或同为 fp16。
 * @param filter [en] OHWI filter, `[out_channels, kernel_h, kernel_w, in_channels/groups]`.
 * @param filter [zh] OHWI 滤波器，`[out_channels, kernel_h, kernel_w, in_channels/groups]`。
 * @param bias [en] `out_channels` per-channel offsets, or NULL for none.
 * @param bias [zh] `out_channels` 个逐通道偏移；不使用时为 NULL。
 * @param params [en] Geometry; `in_channels`/`out_channels` must match the tensors.
 * @param params [zh] 几何参数；`in_channels`/`out_channels` 必须与张量一致。
 * @param output [en] Rank-4 NHWC output whose shape must already equal `infr_conv2d_output_shape`; the data is overwritten.
 * @param output [zh] 4 维 NHWC 输出，其形状必须已等于 `infr_conv2d_output_shape`；数据会被覆盖。
 * @param workspace [en] Scratch source; rewound before returning, on every path. For fp16 it needs
 *            `2 * kernel_h * kernel_w * (in_channels/groups)` floats (gathered window plus
 *            expanded filter row). For fp32 the requirement is
 *            `windows * (max(kernel_h * kernel_w * in_channels/groups, out_channels *
 *            kernel_h * kernel_w) + out_channels)` floats, where `windows` is **2** on a build
 *            whose `infr_kernel_pairs_windows()` answers non-zero for a pairable shape
 *            (`groups == 1`, at least two output columns, a window length that is a multiple of
 *            16 and at least eight output channels per group) and **1** everywhere else. The
 *            halo-staging copy and the packed-weight tiles are opportunistic: when they do not
 *            fit, the operator falls back to the border-checked gather and row-major weights
 *            with bit-identical output.
 * @param workspace [zh] 临时空间来源；任何返回路径上都会先回退。需求为
 *            `windows * (max(kernel_h * kernel_w * in_channels/groups, out_channels *
 *            kernel_h * kernel_w) + out_channels)` 个 float，其中 `windows` 在
 *            `infr_kernel_pairs_windows()` 对可成对形状（`groups == 1`、至少两列输出、窗口长度
 *            为 16 的整数倍、每组至少八个输出通道）回答非零的构建上为 **2**，其余一律为 **1**。
 *            边框暂存与打包权重小块是**机会性**的：放不下时算子退回带边界检查的 gather 与行主序
 *            权重，输出逐位相同。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, mismatched shapes,
 *         or a filter larger than the padded input; INFR_ERR_UNSUPPORTED for a dtype,
 *         quantisation or grouping outside the stated subset, or mixed fp32/fp16 tensors;
 *         INFR_ERR_BUFFER_TOO_SMALL when the workspace cannot hold the scratch
 *         (`2 * kernel_h * kernel_w * in_channels/groups` floats for fp16, or
 *         `max(kernel_h * kernel_w * in_channels/groups, out_channels * kernel_h * kernel_w) +
 *         out_channels` floats for fp32).
 * @note [en] fp16 is storage/IO only: input/filter windows are widened to f32 for the registered
 *            `fc`/`add` cells and each output element rounds once with `infr_f16_from_f32`.
 * @note [zh] fp16 仅作存储/IO：输入/滤波器窗口先扩成 f32 交给已注册的 `fc`/`add` 格，每个输出
 *            元素最后用 `infr_f16_from_f32` 舍入一次。
 * @note [en] The inner loop is a call to the registered `fc` (dot product) and the
 *            bias step is a call to the registered `add`, so a faster tier of those
 *            two kernels speeds this operator up without touching this file. The
 *            gather is the only shape-dependent work, and it is scalar here.
 * @note [en] A 3x3 window with one input channel per group takes the registered
 *            `dwconv3x3` instead: one call for a whole output pixel rather than one call
 *            per output channel, because a call cost more than the nine multiplications
 *            it performed (measured). That path gathers one window per
 *            output channel, which is why the scratch requirement above is the larger of
 *            the two shapes. When the cell is absent the operator falls back to `fc`.
 * @note [zh] 内层循环是一次对已注册 `fc`（点积）的调用，偏置步是一次对已注册 `add`
 *            的调用——所以那两个 kernel 换了更快的档位，本算子自动变快，无需改这里。
 *            只有 gather 是依赖 shape 的活，它在本档是标量实现。
 * @note [zh] 每分组一个输入通道且窗口为 3×3 时，改走已注册的 `dwconv3x3`：一个输出像素
 *            一次调用，而不是每个输出通道一次——因为一次调用的成本高于它执行的九次乘法
 *            （实测）。那条路径为**每个输出通道** gather 一个窗口，所以上面的
 *            scratch 需求取两种形状里较大的那个。该格缺席时本算子退回 `fc`。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_conv2d_f32(const infr_tensor *input, const infr_tensor *filter, const float *bias,
                            const infr_conv2d_params *params, infr_tensor *output, infr_workspace *workspace);

/**
 * @brief [en] int8 convolution (dense or depthwise) over an NHWC tensor, with an int32 bias and one
 *            requantization.
 * @brief [zh] 在 NHWC 张量上做 int8 卷积（普通或逐通道），偏置为 int32，全程只再量化一次。
 * @param input [en] Rank-4 NHWC int8 input, `[1, in_h, in_w, in_channels]`, quantised per
 *            tensor. The zero point may be anything: an asymmetric input is handled by correcting
 *            the accumulator with `-zero_point * sum(weights)` per output channel, which is exact
 *            at the padded positions too -- there a raw 0 is turned into the quantised zero that
 *            padding is supposed to mean.
 * @param input [zh] 4 维 NHWC int8 输入，`[1, in_h, in_w, in_channels]`，按张量量化，**零点可以任意**。
 *            非对称输入由累加器校正 `-零点 * 权重之和`（逐输出通道）处理，在被填充的位置同样精确
 *            ——那里把原始的 0 变成填充本该表达的"量化零"。
 * @param filter [en] OHWI int8 filter, `[out_channels, kernel_h, kernel_w, in_channels/groups]`,
 *            quantised per channel (or per tensor); scales must be positive.
 * @param filter [zh] OHWI int8 滤波器，`[out_channels, kernel_h, kernel_w, in_channels/groups]`，
 *            逐通道（或逐张量）量化；scale 必须为正。
 * @param bias [en] `out_channels` int32 offsets, or NULL for none. Added to the accumulator
 *            *before* the requantization, which is the reason this operator is its own function.
 * @param bias [zh] `out_channels` 个 int32 偏移，不用时为 NULL。它加在**再量化之前**的累加器上
 *            ——这正是本算子自成一个函数的理由。
 * @param params [en] Geometry; `in_channels`/`out_channels` must match the tensors.
 * @param params [zh] 几何参数；`in_channels`/`out_channels` 必须与张量一致。
 * @param output [en] Rank-4 NHWC int8 output whose shape must already equal
 *            `infr_conv2d_output_shape`; quantised per tensor, and its zero point may be anything.
 * @param output [zh] 4 维 NHWC int8 输出，其形状必须已等于 `infr_conv2d_output_shape`；按张量
 *            量化，零点可以任意。
 * @param workspace [en] Scratch source; rewound before returning, on every path. Needs
 *            `windows * kernel_h * kernel_w * in_channels/groups` **bytes** for the windows plus
 *            `windows * out_channels * 4` bytes for the pixel's accumulators, where `windows` is
 *            2 on a build whose `infr_kernel_pairs_windows()` answers non-zero and 1 otherwise. A
 *            non-zero input zero point needs a further `out_channels * 4` bytes for the
 *            correction, and a per-channel filter a further `out_channels * 20` bytes (the
 *            resolved pairs plus the flattened form the kernel reads). The halo-staging copy is
 *            opportunistic. The accumulator buffer exists so the requantisation can
 *            be one call over a whole pixel instead of one call per channel: a call costs more
 *            than the arithmetic it performs (measured).
 * @param workspace [zh] 临时空间来源；任何返回路径上都会先回退。需要
 *            `windows * kernel_h * kernel_w * in_channels/groups` 个**字节**装窗口，另加
 *            `windows * out_channels * 4` 字节装一个像素的累加器；`windows` 在
 *            `infr_kernel_pairs_windows()` 回答非零的构建上为 2，否则为 1。输入零点非零时另需
 *            `out_channels * 4` 字节装校正量；逐通道滤波器另需 `out_channels * 20` 字节（解析出的
 *            乘子对，加上内核读取的摊平形式）。边框暂存是机会性的。第二块缓冲区是为了
 *            让再量化能按整像素调用一次、而不是每通道一次：一次调用的成本高于它执行的算术（实测）。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, mismatched shapes, a
 *         non-positive scale, or a filter larger than the padded input; INFR_ERR_UNSUPPORTED for a
 *         dtype, quantisation scheme or grouping outside the stated subset;
 *         INFR_ERR_BUFFER_TOO_SMALL when the workspace cannot hold the window;
 *         INFR_ERR_NOT_IMPLEMENTED when no registered tier supplies `dot` or `requant`.
 * @note [en] The multiplier is resolved once per output channel as
 *            `(input.scale * weight.scale[oc]) / output.scale` and handed to `requant`, so the
 *            division never appears in the inner loop and rounding has exactly one definition.
 * @note [zh] 乘子按输出通道解析一次为 `(input.scale * weight.scale[oc]) / output.scale` 后交给
 *            `requant`，因此内层循环里不出现除法，而舍入只有一处定义。
 * @note [en] Two indirect calls per output element (`dot`, then `requant`). That is the call
 *            structure the fp32 operator above already has, and it is deliberate: a faster tier of
 *            either kernel speeds this operator up without a line changing here.
 * @note [zh] 每个输出元素两次间接调用（先 `dot`，再 `requant`）。这与上面的 fp32 算子调用结构
 *            相同，而且是刻意的：那两个内核哪一档变快，本算子就随之变快，这里一行都不用改。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_conv2d_i8(const infr_tensor *input, const infr_tensor *filter, const int32_t *bias,
                           const infr_conv2d_params *params, infr_tensor *output, infr_workspace *workspace);

/**
 * @brief [en] fp32/fp16 convolution with a caller-owned execution trace.
 * @brief [zh] 带调用方持有的执行轨迹的 fp32/fp16 卷积。
 * @param input [en] Rank-4 NHWC fp32/fp16 input, `[1, in_h, in_w, in_channels]`; input, filter
 *             and output must share fp32 or fp16 dtype.
 * @param input [zh] 4 维 NHWC fp32/fp16 输入，`[1, in_h, in_w, in_channels]`；输入、滤波器与
 *            输出必须同为 fp32 或同为 fp16。
 * @param filter [en] OHWI filter, `[out_channels, kernel_h, kernel_w, in_channels/groups]`.
 * @param filter [zh] OHWI 滤波器，`[out_channels, kernel_h, kernel_w, in_channels/groups]`。
 * @param bias [en] `out_channels` per-channel offsets, or NULL for none.
 * @param bias [zh] `out_channels` 个逐通道偏移；不使用时为 NULL。
 * @param params [en] Geometry; `in_channels`/`out_channels` must match the tensors.
 * @param params [zh] 几何参数；`in_channels`/`out_channels` 必须与张量一致。
 * @param output [en] Rank-4 NHWC output whose shape must already equal `infr_conv2d_output_shape`; the data is overwritten.
 * @param output [zh] 4 维 NHWC 输出，其形状必须已等于 `infr_conv2d_output_shape`；数据会被覆盖。
 * @param workspace [en] Scratch source; rewound before returning, on every path.
 * @param workspace [zh] 临时空间来源；任何返回路径上都会先回退。
 * @param trace [en] Optional trace destination; NULL behaves exactly like `infr_conv2d_f32`.
 * @param trace [zh] 可选的轨迹输出；NULL 时行为与 `infr_conv2d_f32` 完全一致。
 * @return INFR_OK; the same refusal codes as `infr_conv2d_f32`, plus
 *         INFR_ERR_INVALID_ARGUMENT for a malformed trace (`struct_size` below the
 *         record size or an unknown non-zero `version`).
 * @note [en] The output is bit-identical to the base entry point. On success the
 *            trace records the selected `infr_conv2d_path` and any accumulated
 *            `infr_conv2d_fallback_bit` mask, making opportunistic halo, packed-weight
 *            or vendor fallbacks visible to the caller.
 * @note [zh] 输出与基础入口逐位相同。成功时轨迹记录所选 `infr_conv2d_path` 与累积的
 *           `infr_conv2d_fallback_bit` 掩码，使机会性的边框暂存、打包权重或厂商路径
 *           回退对调用方可见。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_conv2d_f32_trace(const infr_tensor *input, const infr_tensor *filter, const float *bias,
                                  const infr_conv2d_params *params, infr_tensor *output, infr_workspace *workspace,
                                  infr_conv2d_trace *trace);

/**
 * @brief [en] int8 convolution with a caller-owned execution trace.
 * @brief [zh] 带调用方持有的执行轨迹的 int8 卷积。
 * @param input [en] Rank-4 NHWC int8 input, quantised per tensor.
 * @param input [zh] 4 维 NHWC int8 输入，按张量量化。
 * @param filter [en] OHWI int8 filter, quantised per channel or per tensor.
 * @param filter [zh] OHWI int8 滤波器，逐通道或逐张量量化。
 * @param bias [en] `out_channels` int32 offsets, or NULL for none.
 * @param bias [zh] `out_channels` 个 int32 偏移；不使用时为 NULL。
 * @param params [en] Geometry; `in_channels`/`out_channels` must match the tensors.
 * @param params [zh] 几何参数；`in_channels`/`out_channels` 必须与张量一致。
 * @param output [en] Rank-4 NHWC int8 output whose shape must already equal `infr_conv2d_output_shape`; the data is overwritten.
 * @param output [zh] 4 维 NHWC int8 输出，其形状必须已等于 `infr_conv2d_output_shape`；数据会被覆盖。
 * @param workspace [en] Scratch source; rewound before returning, on every path.
 * @param workspace [zh] 临时空间来源；任何返回路径上都会先回退。
 * @param trace [en] Optional trace destination; NULL behaves exactly like `infr_conv2d_i8`.
 * @param trace [zh] 可选的轨迹输出；NULL 时行为与 `infr_conv2d_i8` 完全一致。
 * @return INFR_OK; the same refusal codes as `infr_conv2d_i8`, plus
 *         INFR_ERR_INVALID_ARGUMENT for a malformed trace.
 * @note [en] The trace records vendor scratch/refusal and halo-workspace fallbacks
 *            while preserving the bit-identical output of the base entry point.
 * @note [zh] 轨迹记录厂商临时缓冲分配/拒绝与边框暂存工作区回退，同时保持基础入口的
 *           逐位相同输出。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_conv2d_i8_trace(const infr_tensor *input, const infr_tensor *filter, const int32_t *bias,
                                 const infr_conv2d_params *params, infr_tensor *output, infr_workspace *workspace,
                                 infr_conv2d_trace *trace);

/**
 * @brief [en] Which way the second operand of a matrix product is stored.
 * @brief [zh] 矩阵乘的第二个操作数按哪个方向存放。
 * @note [en] The two spellings are the two layouts that actually arrive: `MatMul` in an exported
 *            ONNX graph hands over `[K, N]` (the reduction axis first), while a fully-connected
 *            weight is `[N, K]` (the reduction axis last, which is what `fc` reads). Both are
 *            "the same product"; the flag is how a caller says which one it has instead of
 *            transposing the tensor first -- and a transpose is a whole extra pass over memory
 *            for something the operator can absorb.
 * @note [zh] 这两种拼法就是真正会送来的两种布局：导出的 ONNX 图里 `MatMul` 给的是 `[K, N]`
 *            （归约轴在前），而全连接权重是 `[N, K]`（归约轴在后，也就是 `fc` 读的方向）。
 *            两者是"同一个乘积"；这个标志让调用方说出它手里是哪种，而不是先转置一遍——
 *            转置是一次完整的内存往返，而算子本可以吸收掉它。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_matmul_params {
    /**
     * @brief [en] 0: `b` is `[K, N]`; 1: `b` is `[N, K]`.
     * @brief [zh] 0 表示 `b` 是 `[K, N]`；1 表示 `b` 是 `[N, K]`。
     */
    uint32_t transpose_b;
    /**
     * @brief [en] Rows of the result; 0 means "take it from `a`'s own shape".
     * @brief [zh] 结果的行数；0 表示"取自 `a` 自己的形状"。
     * @note [en] The three extents exist because a product in an exported graph arrives through a
     *            `Reshape` that changes the rank: the slot still carries the producer's shape
     *            (`[1, k, h, w]`) while the product needs `[k, h*w]`, and the blob has one slot per
     *            tensor rather than a second view of the same bytes. Carrying the geometry here is
     *            the same answer `conv2d` gives for kernel/stride/padding -- the node says what it
     *            means, and the operand's element count is checked against it so nothing is
     *            reinterpreted silently. All three are 0 (derive from the shapes) or all three are
     *            set; a mixture is refused.
     * @note [zh] 这三个尺寸存在的原因是：导出图里的乘积是穿过一个**改变秩**的 `Reshape` 到来的——槽仍
     *           带着生产者的形状（`[1, k, h, w]`），而乘积要的是 `[k, h*w]`，而 blob 是每个张量一个槽，
     *           没有"同一份字节的第二个视图"。把几何放在这里，与 `conv2d` 对核/步长/填充给出的答案
     *           是同一条：节点说出它的意思，而操作数的元素个数会拿它来校验，于是没有任何东西被悄悄重新
     *           解释。三个要么全为 0（从形状取）、要么全部给出；混填会被拒绝。
     * @since 0.1.0
     */
    uint32_t m;
    /**
     * @brief [en] Shared (reduction) extent; 0 means "take it from the shapes".
     * @brief [zh] 公共（归约）长度；0 表示"从形状取"。
     */
    uint32_t k;
    /**
     * @brief [en] Columns of the result; 0 means "take it from the shapes".
     * @brief [zh] 结果的列数；0 表示"从形状取"。
     */
    uint32_t n;
} infr_matmul_params;

/**
 * @brief [en] Output shape of a rank-2 matrix product, so callers do not re-derive it.
 * @brief [zh] 秩 2 矩阵乘的输出形状，免得每个调用方自己再推一遍。
 * @param a_shape [en] Rank-2 `[M, K]`.
 * @param a_shape [zh] 秩 2 的 `[M, K]`。
 * @param b_shape [en] Rank-2 `[K, N]` (or `[N, K]` when `transpose_b` is 1).
 * @param b_shape [zh] 秩 2 的 `[K, N]`（`transpose_b` 为 1 时是 `[N, K]`）。
 * @param params [en] Layout selector; must not be NULL.
 * @param params [zh] 布局选择；不得为 NULL。
 * @param out_shape [en] Receives `[M, N]`.
 * @param out_shape [zh] 接收 `[M, N]`。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL argument, a rank other than 2, or a
 *         reduction extent that the two operands disagree about.
 * @note [en] The extent arithmetic lives in one place because getting it wrong is silent: a wrong
 *            `K` reads past the end of `b`, and the numbers that come out still look like a product.
 * @note [zh] 尺寸换算只放在一处，因为算错了是无声的：`K` 错会读越 `b` 的边界，而算出来的数
 *           仍然像一个乘积。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_matmul_output_shape(const infr_shape *a_shape, const infr_shape *b_shape,
                                     const infr_matmul_params *params, infr_shape *out_shape);

/**
 * @brief [en] Rank-2 matrix product `out[M,N] = a[M,K] * b`, as an L2 composition of `fc`.
 * @brief [zh] 秩 2 矩阵乘 `out[M,N] = a[M,K] * b`，作为 `fc` 的 L2 组合。
 * @param a [en] Rank-2 fp32/fp16/int8 `[M, K]`; int8 must be per-tensor with zero point 0.
 * @param a [zh] 秩 2 fp32/fp16/int8 `[M, K]`；int8 必须逐张量量化且零点为 0。
 * @param b [en] Rank-2 `[K, N]`, or `[N, K]` when `transpose_b` is 1; same dtype as `a`,
 *            and int8 likewise per-tensor with zero point 0.
 * @param b [zh] 秩 2 `[K, N]`；`transpose_b` 为 1 时是 `[N, K]`；dtype 与 `a` 相同，int8
 *            同样逐张量量化且零点为 0。
 * @param params [en] Layout selector; must not be NULL.
 * @param params [zh] 布局选择；不得为 NULL。
 * @param out [en] Rank-2 `[M, N]` with the input dtype, already the shape
 *            `infr_matmul_output_shape` returns; int8 output is per-tensor with any zero point.
 * @param out [zh] 秩 2 `[M, N]`（dtype 与输入相同），形状已等于
 *            `infr_matmul_output_shape` 的返回值；int8 输出逐张量量化、零点任意。
 * @param workspace [en] Scratch. With `transpose_b == 1` nothing is taken; with `transpose_b == 0`
 *            it needs `N * K * sizeof(element)` bytes to hold `b` transposed once, which turns
 *            `M * N * K` strided reads into `N * K` of them. The cursor is rewound on every path.
 * @param workspace [zh] 临时空间。`transpose_b == 1` 时不取；`transpose_b == 0` 时需要
 *            `N * K * sizeof(element)` 字节把 `b` 一次性转置，从而把 `M * N * K` 次跨步读变成
 *            `N * K` 次。任何返回路径上都会回退游标。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a rank other than 2, mismatched
 *         reduction extents, a shape the output does not match, or aliased operands;
 *         INFR_ERR_UNSUPPORTED for a dtype, mixed dtypes, or quantisation outside the stated
 *         subset (including int8 asymmetric inputs); INFR_ERR_BUFFER_TOO_SMALL when the workspace
 *         cannot hold the transpose; INFR_ERR_NOT_IMPLEMENTED when no registered tier supplies
 *         `fc`.
 * @note [en] int8 is symmetric per-tensor on both inputs (the registered `fc` cell computes raw
 *            byte dots) and requantises once per output element through `fc`'s `requant` record;
 *            the output zero point is applied by that record.
 * @note [zh] int8 两个输入均为对称逐张量量化（已注册 `fc` 格计算原始字节点积），每个输出元素
 *            通过 `fc` 的 `requant` 记录再量化一次；输出零点由该记录施加。
 * @note [en] There is no arithmetic in this file: every output element is one call to the
 *            registered `fc` body over `K` contiguous values. That is the same composition rule
 *            `conv2d` follows, and it is why this row can be `uses: [fc]` in `matrix.yml` --
 *            the tier that wins for `fc` is the tier this operator runs at.
 * @note [zh] 本文件里没有算术：每个输出元素都是对已注册 `fc` 的一次调用，喂给它 `K` 个连续值。
 *            这与 `conv2d` 遵循的是同一条组合规则，也正是这一行在 `matrix.yml` 里能写成
 *            `uses: [fc]` 的原因——`fc` 赢下的那一档就是这个算子运行的那一档。
 * @note [en] Scoped to rank 2 on purpose. A batched product (`[B, M, K]`) would need a batch axis
 *            in the params and a rule for what a `B` of 1 means; the segmentation head that
 *            motivated this operator multiplies one 2-D coefficient block by one 2-D prototype
 *            matrix, and a row that claims more than it is asked for is a row nobody tests.
 * @note [zh] 刻意只做秩 2。带批的乘积（`[B, M, K]`）要在参数里加一个批轴、还要定下 `B` 为 1
 *           时算什么；催生本算子的分割头只是把一个 2 维系数块乘上一个 2 维原型矩阵，
 *           而一行主张超过自身需要的算子，就是一行没人测的算子。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_matmul_f32(const infr_tensor *a, const infr_tensor *b, const infr_matmul_params *params,
                            infr_tensor *out, infr_workspace *workspace);

/**
 * @brief [en] Window geometry of a pooling operator.
 * @brief [zh] 池化算子的窗口几何。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_pool_params {
    /**
     * @brief [en] Window height in pixels.
     * @brief [zh] 窗口高度（像素）。
     */
    uint32_t kernel_h;
    /**
     * @brief [en] Window width in pixels.
     * @brief [zh] 窗口宽度（像素）。
     */
    uint32_t kernel_w;
    /**
     * @brief [en] Vertical step between windows; must be at least 1.
     * @brief [zh] 相邻窗口的纵向步长；至少为 1。
     */
    uint32_t stride_h;
    /**
     * @brief [en] Horizontal step between windows; must be at least 1.
     * @brief [zh] 相邻窗口的横向步长；至少为 1。
     */
    uint32_t stride_w;
    /**
     * @brief [en] Padding on each side vertically; must be smaller than `kernel_h`.
     * @brief [zh] 上下各加的填充；必须小于 `kernel_h`。
     */
    uint32_t pad_h;
    /**
     * @brief [en] Padding on each side horizontally; must be smaller than `kernel_w`.
     * @brief [zh] 左右各加的填充；必须小于 `kernel_w`。
     */
    uint32_t pad_w;
    /**
     * @brief [en] Channel count; must equal the input's innermost extent.
     * @brief [zh] 通道数；必须等于输入最内轴长度。
     */
    uint32_t channels;
} infr_pool_params;

/**
 * @brief [en] Output shape of a pooling operator.
 * @brief [zh] 池化算子的输出形状。
 * @param params [en] Window geometry; must not be NULL.
 * @param params [zh] 窗口几何；不得为 NULL。
 * @param input_shape [en] Rank-4 NHWC input descriptor; must not be NULL.
 * @param input_shape [zh] 4 维 NHWC 输入描述符；不得为 NULL。
 * @param out_shape [en] Receives `[1, out_h, out_w, channels]`.
 * @param out_shape [zh] 接收 `[1, out_h, out_w, channels]`。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL argument, rank other than 4,
 *         a zero stride or window, or a window larger than the padded input.
 * @since 0.1.0
 * @exporter
 */
infr_status infr_max_pool2d_output_shape(const infr_pool_params *params, const infr_shape *input_shape,
                                         infr_shape *out_shape);

/**
 * @brief [en] Max pooling over an NHWC tensor, in fp32 or int8.
 * @brief [zh] 在 NHWC 张量上做最大池化，支持 fp32 或 int8。
 * @param input [en] Rank-4 NHWC input, `[1, in_h, in_w, channels]`.
 * @param input [zh] 4 维 NHWC 输入，`[1, in_h, in_w, channels]`。
 * @param params [en] Window geometry; `channels` must match the input.
 * @param params [zh] 窗口几何；`channels` 必须与输入一致。
 * @param output [en] Rank-4 NHWC output with the input's dtype whose shape must already equal
 *               `infr_max_pool2d_output_shape`; the data is overwritten.
 * @param output [zh] 与输入同 dtype 的 4 维 NHWC 输出，其形状必须已等于
 *               `infr_max_pool2d_output_shape`；数据会被覆盖。
 * @param workspace [en] Scratch source; rewound before returning, on every path.
 * @param workspace [zh] 临时空间来源；任何返回路径上都会先回退。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a mismatched channel
 *         count, a stride of 0, or padding not smaller than the window;
 *         INFR_ERR_UNSUPPORTED for a dtype other than fp32/int8 or a mixed-dtype pair;
 *         INFR_ERR_BUFFER_TOO_SMALL when the workspace cannot hold `kernel_h*kernel_w`
 *         elements.
 * @note [en] The reduction is a call to the registered `max` kernel over a gathered
 *            window, so this operator has no comparison of its own.
 * @note [zh] 归约是对已注册 `max` kernel 的一次调用（作用在 gather 出来的窗口上），
 *            所以本算子自己没有任何比较运算。
 * @note [en] Padding contributes the dtype's smallest value, not zero: a zero pad would win
 *            the maximum on an all-negative window and silently turn max pooling into
 *            "max of the feature map and 0". For int8 that sentinel is `INT8_MIN`, because
 *            0 is a real value on an asymmetric range. Padding must also be smaller than the
 *            window, so no output position can be entirely padding.
 * @note [zh] 填充贡献的是该 dtype 的最小值而不是 0：填 0 会在全负窗口里赢下最大值，把最大
 *            池化悄悄变成"特征图与 0 取最大"。对 int8 这个哨兵是 `INT8_MIN`，因为非对称区间
 *            上 0 是个真实取值。填充还必须小于窗口，这样任何输出位置都不会完全落在填充里。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_max_pool2d_f32(const infr_tensor *input, const infr_pool_params *params, infr_tensor *output,
                                infr_workspace *workspace);

/**
 * @brief [en] Global average pooling: mean over H and W, per channel.
 * @brief [zh] 全局平均池化：对 H、W 求均值，逐通道。
 * @param input [en] Rank-4 NHWC input, `[1, in_h, in_w, channels]`, fp32/fp16 or int8 with a
 *            per-tensor quantisation.
 * @param input [zh] 4 维 NHWC 输入，`[1, in_h, in_w, channels]`，fp32/fp16 或带逐张量量化的
 *            int8。
 * @param output [en] Rank-4 NHWC output that must already be `[1, 1, 1, channels]` and match
 *            the input dtype (and quantisation mapping for int8).
 * @param output [zh] 4 维 NHWC 输出，必须已等于 `[1, 1, 1, channels]` 且 dtype 与输入相同
 *            （int8 时量化映射也必须相同）。
 * @param workspace [en] Scratch source; rewound before returning, on every path.
 * @param workspace [zh] 临时空间来源；任何返回路径上都会先回退。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a non-rank-4 tensor,
 *         a channel mismatch, or an output that is not `[1,1,1,C]`;
 *         INFR_ERR_UNSUPPORTED for a dtype or quantisation outside the stated subset;
 *         INFR_ERR_BUFFER_TOO_SMALL when the workspace cannot hold `in_h*in_w` floats.
 * @note [en] Composed as `sum` then `scale`, both from the registry: the mean is not a
 *            kernel, it is a reduction plus a multiply by `1/(H*W)`. The factor lives
 *            in a one-element buffer because the kernel contract has no scalar slot.
 * @note [zh] 由注册表里的 `sum` 与 `scale` 组合而成：均值不是 kernel，它是一次归约
 *            再乘 `1/(H*W)`。因子放在单元素缓冲区里，因为 kernel 契约没有标量位置。
 * @note [en] The division happens once per channel, not once per element: `sum` is
 *            exact in ascending order and the single multiply is what makes the result
 *            reproducible across targets.
 * @note [zh] 除法按通道只做一次、不是逐元素做：`sum` 按升序累加是确定的，而只乘一次
 *            正是跨目标可复现的原因。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_mean_hw_f32(const infr_tensor *input, infr_tensor *output, infr_workspace *workspace);

/**
 * @brief [en] Which axis is being concatenated, and how many inputs there are.
 * @brief [zh] 沿哪条轴拼接，以及有多少个输入。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_concat_params {
    /**
     * @brief [en] Zero-based axis index; every input must agree on all the others.
     * @brief [zh] 从 0 开始的轴序号；所有输入必须在其它的轴上完全一致。
     */
    uint32_t axis;
    /**
     * @brief [en] Number of entries in the `inputs` array; at least 1.
     * @brief [zh] `inputs` 数组的项数；至少为 1。
     */
    uint32_t input_count;
} infr_concat_params;

/**
 * @brief [en] Shape of the concatenation of `inputs` along `params->axis`.
 * @brief [zh] 各输入沿 `params->axis` 拼接后的形状。
 * @param inputs [en] At least `params->input_count` non-NULL tensors.
 * @param inputs [zh] 至少 `params->input_count` 个非空张量。
 * @param params [en] Axis and input count.
 * @param params [zh] 轴序号与输入数。
 * @param out_shape [en] Receives the result; untouched on failure.
 * @param out_shape [zh] 接收结果；失败时不改动。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a zero input count,
 *         an out-of-range axis, or inputs that disagree off the concatenated axis.
 * @since 0.1.0
 * @exporter
 */
infr_status infr_concat_output_shape(const infr_tensor *const *inputs, const infr_concat_params *params,
                                     infr_shape *out_shape);

/**
 * @brief [en] Concatenation of `params->input_count` tensors along one axis, in fp32 or int8.
 * @brief [zh] 把 `params->input_count` 个张量沿一条轴拼接，支持 fp32 或 int8。
 * @param inputs [en] At least `params->input_count` non-NULL tensors, all of the same dtype (fp32
 *               unquantised, or int8 bytes copied as they are).
 * @param inputs [zh] 至少 `params->input_count` 个非空张量，dtype 全相同（fp32 未量化，
 *               或按字节原样搬的 int8）。
 * @param params [en] Axis and input count.
 * @param params [zh] 轴序号与输入数。
 * @param output [en] Rank-4-compatible output whose shape must already equal
 *               `infr_concat_output_shape`; the data is overwritten.
 * @param output [zh] 形状必须已等于 `infr_concat_output_shape` 的输出；数据会被覆盖。
 * @param workspace [en] Required to be non-NULL for uniformity with its siblings; concat
 *                  allocates nothing and never touches it.
 * @param workspace [zh] 为与同层算子保持一致而要求非空；拼接不做任何分配，也不会碰它。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments or inconsistent shapes;
 *         INFR_ERR_UNSUPPORTED for a dtype other than fp32/int8, inputs of different dtypes,
 *         or a single run wider than `uint32_t`;
 *         INFR_ERR_NOT_IMPLEMENTED when the `copy` primitive is not registered.
 * @note [en] There is no arithmetic here: each input is a run of `copy` calls into a
 *            strided window of the output, one run per position of the outer axes.
 * @note [zh] 这里没有任何算术：每个输入是若干次 `copy` 调用，写进输出里一个带步长的
 *            窗口，每个外层轴位置一段。
 * @note [en] `input_count == 1` is legal and is the identity, which is what a graph
 *            importer produces after folding a single-input concat -- it is not a special
 *            case in the code, it falls out of the same loop.
 * @note [zh] `input_count == 1` 合法且就是恒等，正是图导入器折掉单输入拼接后得到的东西
 *            ——它在代码里不是特例，而是同一个循环自然给出的结果。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_concat_f32(const infr_tensor *const *inputs, const infr_concat_params *params, infr_tensor *output,
                            infr_workspace *workspace);

/**
 * @brief [en] Where a stack inserts its new axis, and how many tensors it stacks.
 * @brief [zh] 堆叠把新轴插在哪里，以及堆叠多少个张量。
 * @since 0.1.0
 * @note [en] This type has no routine beside it, and that is the honest shape of the operator: a
 *            stack is pure data movement that a **graph node** performs run by run, so the numbers
 *            it needs reach the graph through `node.params` and nothing else takes them. It is a
 *            separate type from `infr_concat_params` on purpose -- there `axis` names an axis the
 *            operands already have, here it names the axis the result gains, and one struct with
 *            two readings of the same field is the defect the operator table exists to prevent.
 * @note [zh] 这个类型旁边没有对应的例程，而那正是这个算子诚实的形状：堆叠是由**图节点**按段执行的
 *           纯数据搬运，于是它需要的数字经 `node.params` 到达图层、没有别的东西接手。它刻意与
 *           `infr_concat_params` 分开——那里的 `axis` 是操作数已有的轴，这里的是结果新得的轴，而
 *           一个字段两种读法的结构正是算子表要防的那种缺陷。
 * @exporter
 */
typedef struct infr_pack_params {
    /**
     * @brief [en] Zero-based position the new axis takes in the output, `0..input_rank`.
     * @brief [zh] 新轴在输出里的从 0 开始的位置，`0..输入秩`。
     */
    uint32_t axis;
    /**
     * @brief [en] Number of entries in the node's `inputs` array; must equal `input_count`.
     * @brief [zh] 节点 `inputs` 数组的项数；必须等于 `input_count`。
     */
    uint32_t values_count;
} infr_pack_params;

/**
 * @brief [en] Which input axis becomes which output axis.
 * @brief [zh] 哪条输入轴变成哪条输出轴。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_transpose_params {
    /**
     * @brief [en] Number of axes; 0 means "no permutation given", and the axes are reversed.
     * @brief [zh] 轴数；0 表示"没给置换"，各轴反转。
     */
    uint32_t rank;
    /**
     * @brief [en] `perm[a]` is the input axis that becomes output axis `a`, as in ONNX
     *            `Transpose`; entries above `rank` are ignored.
     * @brief [zh] `perm[a]` 是变成输出轴 `a` 的输入轴，与 ONNX `Transpose` 一致；
     *            `rank` 以上的项被忽略。
     */
    uint32_t perm[INFR_TENSOR_MAX_RANK];
} infr_transpose_params;

/**
 * @brief [en] Shape produced by transposing `input_shape` with `params`.
 * @brief [zh] 用 `params` 对 `input_shape` 转置后得到的形状。
 * @param input_shape [en] Rank 1..`INFR_TENSOR_MAX_RANK`.
 * @param input_shape [zh] 秩为 1..`INFR_TENSOR_MAX_RANK`。
 * @param params [en] Permutation; `params->rank` must be 0 or equal to `input_shape->rank`.
 * @param params [zh] 置换；`params->rank` 必须是 0 或等于 `input_shape->rank`。
 * @param out_shape [en] Receives the result; untouched on failure.
 * @param out_shape [zh] 接收结果；失败时不改动。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a rank mismatch, or a
 *         `perm` that is not a permutation (an entry out of range or appearing twice).
 * @note [en] A repeated or out-of-range entry is refused rather than clamped: clamping would
 *            produce a legal-looking transpose of the wrong thing.
 * @note [zh] 重复或越界的项被拒绝而不是夹取：夹取会产出一个"看起来合法"的错转置。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_transpose_output_shape(const infr_shape *input_shape, const infr_transpose_params *params,
                                        infr_shape *out_shape);

/**
 * @brief [en] Transpose: permute the axes, moving values with the `copy` kernel, in fp32 or
 *        int8.
 * @brief [zh] 转置：置换各轴，用 `copy` 内核搬值，支持 fp32 或 int8。
 * @param input [en] fp32 unquantised or int8 tensor of rank 1..`INFR_TENSOR_MAX_RANK`.
 * @param input [zh] 秩为 1..`INFR_TENSOR_MAX_RANK` 的 fp32 未量化或 int8 张量。
 * @param params [en] Permutation; `params->rank` must be 0 or equal to the input rank.
 * @param params [zh] 置换；`params->rank` 必须是 0 或等于输入的秩。
 * @param output [en] Output with the input's dtype whose shape must already equal
 *               `infr_transpose_output_shape`; the data is overwritten.
 * @param output [zh] 与输入同 dtype 的输出，形状必须已等于 `infr_transpose_output_shape`；
 *               数据会被覆盖。
 * @param workspace [en] Scratch source. Needed only when no contiguous run exists in output
 *                  order (the NHWC to NCHW case), where it must hold `output->shape.count`
 *                  floats; rewound before returning, on every path.
 * @param workspace [zh] 临时空间来源。只有在输出顺序里不存在连续段时（NHWC 转 NCHW 那种）
 *                  才用到，此时需能放下 `output->shape.count` 个 float；任何返回路径上都会
 *                  先回退。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a rank or shape mismatch;
 *         INFR_ERR_UNSUPPORTED for a dtype other than fp32/int8 or more than `UINT32_MAX`
 *         elements;
 *         INFR_ERR_BUFFER_TOO_SMALL when the workspace cannot hold the gathered output;
 *         INFR_ERR_NOT_IMPLEMENTED when `copy` is not registered.
 * @note [en] Three paths, chosen by what can be a contiguous copy: identity is one call; a
 *            permutation that keeps the last axis in place is one call per position of the
 *            outer axes; everything else gathers into the workspace and issues one call. So
 *            the kernel-call cost is never above one per output element, which is the line the
 *            call-count metric draws.
 * @note [zh] 三条路径，按"什么能成为连续拷贝"来选：恒等是一次调用；保持末轴不动的置换是外层
 *            轴每个位置一次调用；其余情况 gather 进工作区后发一次调用。所以内核调用代价永远
 *            不超过每输出元素一次，也就是调用计数指标画的那条线。
 * @note [en] `perm[0]` is the input axis that becomes output axis 0. A `params->rank` of 0
 *            means the front-end omitted `perm`, and the axes are reversed, which is the ONNX
 *            default.
 * @note [zh] `perm[0]` 是变成输出轴 0 的输入轴。`params->rank` 为 0 表示前端省略了
 *            `perm`，此时各轴反转，这是 ONNX 的默认行为。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_transpose_f32(const infr_tensor *input, const infr_transpose_params *params, infr_tensor *output,
                               infr_workspace *workspace);

/**
 * @brief [en] Which axis to cut in two equal halves.
 * @brief [zh] 把哪一条轴切成两个相等的半。
 * @note [en] Two outputs and not N: the shape this operator exists for is YOLOv8's C2f block, which
 *            halves the channel axis and concatenates the halves back together. A general N-way
 *            split would need a variable output count, which `infr_graph_node` does not carry for
 *            any operator but `svdf`'s fixed two.
 * @note [zh] 两个输出而不是 N 个：这个算子存在的理由是 YOLOv8 的 C2f 块——把通道轴对半切开、再把
 *            两半拼回去。通用的 N 路切分需要一个可变的输出个数，而 `infr_graph_node` 除 `svdf` 固定
 *            的两个之外并不携带这种东西。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_split_params {
    /**
     * @brief [en] Axis to halve; its extent must be even and both halves go to `outputs[0]` and
     *        `outputs[1]` in that order.
     * @brief [zh] 要对半切的轴；它的长度必须是偶数，两半按顺序写进 `outputs[0]` 与 `outputs[1]`。
     */
    uint32_t axis;
} infr_split_params;

/**
 * @brief [en] Bounds declared by a `stateful_scan` node: a bounded state recurrence.
 * @brief [zh] `stateful_scan` 节点声明的上界：一个有界的状态递推。
 * @note [en] The operands are `x` with shape `[steps, state_size]`, the per-lane
 *            factors `a` and `b` with shape `[state_size]`, and the initial state
 *            `s0` with shape `[state_size]`; the single output `y` has shape
 *            `[steps, state_size]` and row `t` is `s_t = a * s_{t-1} + b * x_t`.
 *            `max_steps` is the bound the artifact declares: a node whose `steps`
 *            exceeds it is refused rather than clamped. The operator keeps no
 *            hidden state -- `s0` is an input slot and every step's state is
 *            written to `y` -- so a re-run with the same inputs produces the same
 *            output.
 * @note [zh] 操作数是形状 `[steps, state_size]` 的 `x`、形状 `[state_size]` 的
 *            逐通道系数 `a` 与 `b`、形状 `[state_size]` 的初态 `s0`；唯一输出 `y`
 *            形状 `[steps, state_size]`，第 `t` 行是 `s_t = a * s_{t-1} + b * x_t`。
 *            `max_steps` 是产物声明的上界：`steps` 超过它的节点被拒绝而不是被截断。
 *            该算子没有隐藏状态——`s0` 是输入槽、每一步的状态都写进 `y`——因此同一
 *            输入重跑得到同一输出。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_scan_params {
    /**
     * @brief [en] Largest number of steps this artifact declares; 0 is refused.
     * @brief [zh] 该产物声明的最大步数；0 被拒绝。
     */
    uint32_t max_steps;
} infr_scan_params;

/**
 * @brief [en] Routing rule of a `sparse_conditional` node: top-k over a bounded branch set.
 * @brief [zh] `sparse_conditional` 节点的路由规则：有界分支集上的 top-k。
 * @note [en] The operands are the gate `[branches]` followed by the `branches`
 *            branch slots, all with the output's shape; `y[j]` is the operand of
 *            the branch with the highest gate score. This version implements top-1
 *            only: `k` other than 1 is refused as unsupported. `branches` must
 *            equal the gate's extent and `input_count - 1`. A tie between the top
 *            two scores goes to the lower branch index. The node writes one output
 *            and creates no state for the branches it did not take.
 * @note [zh] 操作数是 gate `[branches]` 及其后的 `branches` 个分支槽，形状都与输出
 *            相同；`y[j]` 取 gate 分数最高的那个分支的操作数。本版本只实现 top-1：
 *            `k` 不是 1 的一律按不支持拒绝。`branches` 必须等于 gate 的长度且等于
 *            `input_count - 1`。前两名分数相同时选较低的分支下标。节点只写一个输出，
 *            也不为未选中的分支建立任何状态。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_route_params {
    /**
     * @brief [en] Top-k branches to route; only 1 is supported in this version.
     * @brief [zh] 路由的 top-k；本版本只支持 1。
     */
    uint32_t k;
    /**
     * @brief [en] Branch count; must equal the gate's extent and `input_count - 1`.
     * @brief [zh] 分支数；必须等于 gate 的长度且等于 `input_count - 1`。
     */
    uint32_t branches;
} infr_route_params;

/**
 * @brief [en] Which axes to cut, and where.
 * @brief [zh] 切哪几条轴，切在哪里。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_slice_params {
    /**
     * @brief [en] Number of entries used in the arrays below; 0 is rejected.
     * @brief [zh] 下面各数组实际使用的项数；0 被拒绝。
     */
    uint32_t axis_count;
    /**
     * @brief [en] Axis each entry applies to; an axis may appear only once.
     * @brief [zh] 每项作用的轴；同一条轴只能出现一次。
     */
    uint32_t axis[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] Start index, inclusive; negative counts from the end.
     * @brief [zh] 起始下标（含）；负数表示从末尾数。
     */
    int64_t start[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] End index, exclusive; negative counts from the end, and `INT64_MAX`
     *            means to the end of that axis.
     * @brief [zh] 结束下标（不含）；负数表示从末尾数，`INT64_MAX` 表示到该轴末尾。
     */
    int64_t end[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] Step along that axis; must be at least 1.
     * @brief [zh] 沿该轴步长；至少为 1。
     */
    int64_t step[INFR_TENSOR_MAX_RANK];
} infr_slice_params;

/**
 * @brief [en] Shape of the slice `params` cuts out of `input_shape`.
 * @brief [zh] `params` 从 `input_shape` 里切出的形状。
 * @param input_shape [en] Rank 1..`INFR_TENSOR_MAX_RANK`.
 * @param input_shape [zh] 秩为 1..`INFR_TENSOR_MAX_RANK`。
 * @param params [en] Axes, start, end and step; axes not listed are kept whole.
 * @param params [zh] 轴、起止与步长；未列出的轴整条保留。
 * @param out_shape [en] Receives the result; untouched on failure.
 * @param out_shape [zh] 接收结果；失败时不改动。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, an axis out of range or
 *         repeated, or a step below 1.
 * @note [en] Start and end are clamped to the axis, so `INT64_MAX` and a negative `-dim - 5`
 *            are both legal and mean the obvious thing. A start at or past the end yields a
 *            zero-length axis, which is a legal result, not an error.
 * @note [zh] 起止被夹到轴长之内，所以 `INT64_MAX` 和 `-dim - 5` 都合法且含义如常。起点等于或
 *            超过终点会得到长度 0 的轴，那是合法结果而不是错误。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_slice_output_shape(const infr_shape *input_shape, const infr_slice_params *params,
                                    infr_shape *out_shape);

/**
 * @brief [en] Slice: cut a strided view out of a tensor, moving values with `copy`, in fp32 or
 *        int8.
 * @brief [zh] 切片：从张量里切出一个带步长的视图，用 `copy` 搬值，支持 fp32 或 int8。
 * @param input [en] fp32 unquantised or int8 tensor of rank 1..`INFR_TENSOR_MAX_RANK`.
 * @param input [zh] 秩为 1..`INFR_TENSOR_MAX_RANK` 的 fp32 未量化或 int8 张量。
 * @param params [en] Axes, start, end and step.
 * @param params [zh] 轴、起止与步长。
 * @param output [en] Output with the input's dtype whose shape must already equal
 *               `infr_slice_output_shape`; the data is overwritten.
 * @param output [zh] 与输入同 dtype 的输出，形状必须已等于 `infr_slice_output_shape`；
 *               数据会被覆盖。
 * @param workspace [en] Scratch source, used only when the innermost axis is strided, where it
 *                  must hold `output->shape.elem_count` floats; rewound on every path.
 * @param workspace [zh] 临时空间来源，仅在末轴带步长时使用，此时需能放下
 *                  `output->shape.elem_count` 个 float；任何路径都会回退。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, an axis out of range or
 *         repeated, or a shape mismatch; INFR_ERR_UNSUPPORTED for a dtype other than
 *         fp32/int8, a step below 1 (a reversal), or more than `UINT32_MAX` elements;
 *         INFR_ERR_BUFFER_TOO_SMALL when the workspace cannot hold the gathered output;
 *         INFR_ERR_NOT_IMPLEMENTED when `copy` is not registered.
 * @note [en] Two paths, the same rule as `transpose`: when the innermost axis has step 1 every
 *            output run is contiguous and costs one `copy` per position of the outer axes;
 *            otherwise the values are gathered and one `copy` is issued. So the kernel-call
 *            cost is never above one per output element.
 * @note [zh] 两条路径，规则与 `transpose` 相同：末轴步长为 1 时每条输出段都连续，外层每个
 *            位置一次 `copy`；否则 gather 后发一次 `copy`。所以内核调用代价永不超过每输出
 *            元素一次。
 * @note [en] A step below 1 is refused rather than supported: a reversal is another operator's
 *            job (the models this library targets do not emit it), and quietly accepting it
 *            would make the contiguous-run test wrong by omission.
 * @note [zh] 步长小于 1 是拒绝而不是支持：反向切片是另一个算子的职责（本库面向的模型也不生成
 *            它），而默默接受会让「段是否连续」的判断因为漏掉这一种而失准。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_slice_f32(const infr_tensor *input, const infr_slice_params *params, infr_tensor *output,
                           infr_workspace *workspace);

/**
 * @brief [en] How much constant padding to add on each axis, and what to fill it with.
 * @brief [zh] 每条轴两端加多少常量填充，以及填什么。
 * @note [en] Constant fill only: `PAD`/`PADV2` and ONNX's `Pad` with `mode=constant` are what
 *            real models use. `REFLECT`/`EDGE` are separate operators with their own index
 *            arithmetic, and a mode field that rejected them at run time would be a shape of
 *            claim the census counts but nothing can fill.
 * @note [zh] 只有常量填充：真实模型用的是 `PAD`/`PADV2` 与 ONNX `mode=constant` 的 `Pad`。
 *            `REFLECT`/`EDGE` 是索引算术另外的算子；用一个运行期拒绝它们的 mode 字段，等于让
 *            census 数上一格永远填不上的东西。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_pad_params {
    /**
     * @brief [en] Axes used in the two arrays; must equal the input tensor's rank.
     * @brief [zh] 两个数组实际使用的项数；必须等于输入张量的秩。
     */
    uint32_t rank;
    /**
     * @brief [en] Elements added before the data on each axis.
     * @brief [zh] 每条轴在数据之前加的元素数。
     */
    uint32_t before[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] Elements added after the data on each axis.
     * @brief [zh] 每条轴在数据之后加的元素数。
     */
    uint32_t after[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] The value written into the padded region.
     * @brief [zh] 写进填充区的值。
     */
    float value;
} infr_pad_params;

/**
 * @brief [en] Shape of `input` grown by `params` on every axis.
 * @brief [zh] `input` 按 `params` 在每条轴上长大后的形状。
 * @param input [en] Input descriptor; must not be NULL.
 * @param input [zh] 输入描述符；不得为 NULL。
 * @param params [en] Padding; `rank` must equal the input's rank.
 * @param params [zh] 填充参数；`rank` 必须等于输入的秩。
 * @param out_shape [en] Receives the padded shape.
 * @param out_shape [zh] 接收填充后的形状。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null argument or a rank that does not match.
 * @return INFR_OK；空参数或秩不匹配时返回 INFR_ERR_INVALID_ARGUMENT。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_pad_output_shape(const infr_tensor *input, const infr_pad_params *params, infr_shape *out_shape);

/**
 * @brief [en] Copy `input` into `output` and fill the rest with `params->value`.
 * @brief [zh] 把 `input` 拷进 `output`，其余位置填 `params->value`。
 * @param input [en] fp32 or fp16 input; must not be NULL.
 * @param input [zh] fp32 或 fp16 输入；不得为 NULL。
 * @param params [en] Padding; must not be NULL.
 * @param params [zh] 填充参数；不得为 NULL。
 * @param output [en] output with the same dtype and shape `infr_pad_output_shape`.
 * @param output [zh] 与输入 dtype 相同、形状等于 `infr_pad_output_shape` 的输出。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null or non-fp32 argument, a rank mismatch,
 *         or an output whose shape is not the padded one; INFR_ERR_NOT_IMPLEMENTED when the
 *         `copy` kernel is missing.
 * @return INFR_OK；参数为空/非 fp32、秩不匹配、或输出形状不是填充后的形状时返回
 *         INFR_ERR_INVALID_ARGUMENT；缺 `copy` 内核时返回 INFR_ERR_NOT_IMPLEMENTED。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_pad_f32(const infr_tensor *input, const infr_pad_params *params, infr_tensor *output);

/**
 * @brief [en] Copy an int8 `input` into `output` and fill the rest with the quantised zero.
 * @brief [zh] 把 int8 `input` 拷进 `output`，其余位置填量化后的零。
 * @param input [en] int8 input carrying a per-tensor quantisation; must not be NULL.
 * @param input [zh] 携带逐张量量化的 int8 输入；不得为 NULL。
 * @param params [en] Padding; must not be NULL. `value` is a **real** number and is quantised
 *            with the input's step, so `0` becomes the zero point rather than the byte `0`.
 * @param params [zh] 填充参数；不得为 NULL。`value` 是**实值**，用输入的步长量化，所以 `0`
 *            得到的是零点而不是字节 `0`。
 * @param output [en] int8 output whose shape must equal `infr_pad_output_shape` and whose
 *            quantisation must equal the input's.
 * @param output [zh] int8 输出，其形状必须等于 `infr_pad_output_shape`、量化必须与输入相同。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null or non-int8 argument, a rank mismatch,
 *         or an output whose shape is not the padded one; INFR_ERR_UNSUPPORTED when the two
 *         quantisation records differ; INFR_ERR_NOT_IMPLEMENTED when the `copy` kernel is missing.
 * @return INFR_OK；参数为空/非 int8、秩不匹配、或输出形状不是填充后的形状时返回
 *         INFR_ERR_INVALID_ARGUMENT；两份量化记录不同时返回 INFR_ERR_UNSUPPORTED；缺
 *         `copy` 内核时返回 INFR_ERR_NOT_IMPLEMENTED。
 * @note [en] The border is written in the tensor's own quantisation, which is the whole reason
 *            this is a separate entry point: a `memset` of zero bytes would place a real value
 *            one step away from zero on the border of any tensor whose zero point is not `0`,
 *            and the first convolution would then see a frame that is not there.
 * @note [zh] 边框按张量自己的量化写下，这正是它单独成为一个入口的全部理由：零字节的 `memset`
 *            会在任何零点不为 `0` 的张量边框上放一个差一步的实值，第一个卷积于是看见一圈
 *            并不存在的边框。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_pad_i8(const infr_tensor *input, const infr_pad_params *params, infr_tensor *output);

/**
 * @brief [en] How a resized axis chooses the input element it copies from.
 * @brief [zh] 缩放后的轴从哪个输入元素取值。
 * @since 0.1.0
 * @exporter
 */
typedef enum infr_resize_mode { /* NOLINT(performance-enum-size): these are C ABI enums and the header must parse as C99, where a fixed narrower base type cannot be written; see the note above `infr_status`. */
                                /**
     * @brief [en] Nearest neighbour, `src = (dst * in) / out` in integer arithmetic -- the
     *            asymmetric mapping ONNX and TFLite exporters emit, and the default upsample of
     *            the detection models this library targets.
     * @brief [zh] 最近邻，`src = (dst * in) / out` 全程整数——即 ONNX 与 TFLite 导出器产生的
     *            asymmetric 映射，也是本库面向的检测模型默认的上采样方式。
     */
                                INFR_RESIZE_NEAREST = 0,
                                /**
     * @brief [en] Linear interpolation with ONNX's `half_pixel` coordinates: the source position of
     *            output `x` is `(x + 0.5) * in / out - 0.5`, clamped to the tensor, and the value is
     *            the weighted sum of the two neighbours on each resized axis. This is what
     *            `F.interpolate(mode="bilinear", align_corners=False)` exports, which is what every
     *            segmentation decoder in the roster uses.
     *
     * fp32 only, and only along the spatial axes of an NHWC rank-4 tensor: an interpolated int8
     * needs a rounding-and-requantisation rule nobody has asked for, and inventing one here would
     * be a decision about somebody else's quantised model.
     * @brief [zh] 带 ONNX `half_pixel` 坐标的线性插值：输出 `x` 的源位置是
     *            `(x + 0.5) * in / out - 0.5`（夹到张量范围内），值是每条被缩放的轴上两个邻居
     *            的加权和。这正是 `F.interpolate(mode="bilinear", align_corners=False)` 导出的
     *            东西，也是名册里每个分割解码器用的东西。
     *
     * 只支持 fp32，且只沿 NHWC 四维张量的空间轴：int8 插值需要一套没人要求的舍入与再量化规则，
     * 在这里发明一条，等于替别人的量化模型做决定。
     * @since 0.1.0
     */
                                INFR_RESIZE_BILINEAR = 1
} infr_resize_mode;

/**
 * @brief [en] Target shape and interpolation rule of a resize.
 * @brief [zh] 缩放的目标形状与插值规则。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_resize_params {
    /**
     * @brief [en] Rank shared by input and output; 1..`INFR_TENSOR_MAX_RANK`.
     * @brief [zh] 输入与输出共同的秩；1..`INFR_TENSOR_MAX_RANK`。
     */
    uint32_t rank;
    /**
     * @brief [en] Extent of each output axis, in element order; every entry must be at least 1.
     * @brief [zh] 每条输出轴的长度，按元素顺序排列；每项至少为 1。
     */
    int64_t out_dims[INFR_TENSOR_MAX_RANK];
    /**
     * @brief [en] Interpolation rule.
     * @brief [zh] 插值规则。
     */
    infr_resize_mode mode;
} infr_resize_params;

/**
 * @brief [en] Shape `params` resizes `input_shape` to.
 * @brief [zh] `params` 把 `input_shape` 缩放成的形状。
 * @param input_shape [en] Rank 1..`INFR_TENSOR_MAX_RANK`, every extent at least 1.
 * @param input_shape [zh] 秩为 1..`INFR_TENSOR_MAX_RANK`，每维长度至少为 1。
 * @param params [en] Target extents and the interpolation rule.
 * @param params [zh] 目标长度与插值规则。
 * @param out_shape [en] Receives the result; untouched on failure.
 * @param out_shape [zh] 接收结果；失败时不改动。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a rank of 0, a rank that
 *         differs from the input's, or an extent below 1; INFR_ERR_UNSUPPORTED for a mode this
 *         build does not implement.
 * @since 0.1.0
 * @exporter
 */
infr_status infr_resize_output_shape(const infr_shape *input_shape, const infr_resize_params *params,
                                     infr_shape *out_shape);

/**
 * @brief [en] Resize: nearest walks the input in output order with one `copy` per run; bilinear
 *        interpolates H/W with ONNX `half_pixel` weights. Supports fp32, fp16 and (nearest only)
 *        int8.
 * @brief [zh] 缩放：最近邻按输出顺序走输入，每一段一次 `copy`；双线性在 H/W 上使用 ONNX
 *        `half_pixel` 权重插值。支持 fp32、fp16 以及（仅最近邻）int8。
 * @param input [en] fp32/fp16 unquantised or int8 tensor of rank 1..`INFR_TENSOR_MAX_RANK`.
 * @param input [zh] 秩为 1..`INFR_TENSOR_MAX_RANK` 的 fp32/fp16 未量化或 int8 张量。
 * @param params [en] Target extents and the interpolation rule.
 * @param params [zh] 目标长度与插值规则。
 * @param output [en] Output with the input's dtype whose shape must already equal
 *               `infr_resize_output_shape`; the data is overwritten.
 * @param output [zh] 与输入同 dtype 的输出，形状必须已等于 `infr_resize_output_shape`；
 *               数据会被覆盖。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a rank or shape mismatch, or an
 *         extent below 1; INFR_ERR_UNSUPPORTED for a dtype other than fp32/fp16/int8, a mixed-
 *         dtype pair, bilinear on int8 or a non-NHWC/incompatible shape, an unimplemented mode,
 *         or more than `UINT32_MAX` outputs; INFR_ERR_NOT_IMPLEMENTED when `copy` is not
 *         registered.
 * @note [en] Nearest needs no workspace: the integer mapping is monotone, so the output is
 *            written straight from the input in order. An integer upscale of `s` costs one call
 *            per `s` outputs; a downscale costs one call per output, and that is stated rather
 *            than optimised away, because those outputs really do read non-adjacent inputs.
 * @note [zh] 最近邻不需要工作区：整数映射单调，输出按顺序直接从输入写出。整数上采样 `s`
 *            倍时每 `s` 个输出一次调用；降采样每输出一次，这一点写出来而不是「优化掉」，
 *            因为那些输出读的确实是不同邻的输入。
 * @note [en] Bilinear is a separate path for fp32/fp16 NHWC rank-4 tensors: it reads four
 *            neighbours per output, accumulates in fp32, and for fp16 rounds once with
 *            `infr_f16_from_f32`. Int8 bilinear is refused rather than approximated.
 * @note [zh] 双线性是 fp32/fp16 NHWC 四维张量的单独路径：每个输出读四个邻点，在 fp32 中
 *            累加，fp16 最后用 `infr_f16_from_f32` 舍入一次。int8 双线性一律拒绝而不是近似。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_resize_f32(const infr_tensor *input, const infr_resize_params *params, infr_tensor *output);

/**
 * @brief [en] Which axis a softmax normalises over.
 * @brief [zh] softmax 在哪条轴上归一化。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_softmax_params {
    /**
     * @brief [en] Axis index in `0..rank-1`; the shape is not changed by this operator.
     * @brief [zh] 轴下标，取值 `0..rank-1`；本算子不改变形状。
     */
    uint32_t axis;
} infr_softmax_params;

/**
 * @brief [en] Softmax over one axis, in fp32/fp16 (max, `exp`, `sum`, `scale`) or int8 (one row body).
 * @brief [zh] 对一条轴做 softmax，fp32/fp16 走（max、`exp`、`sum`、`scale`）组合，int8 走单个行体。
 * @param input [en] fp32/fp16 unquantised tensor, or an int8 tensor quantised per tensor, of rank
 *              1..`INFR_TENSOR_MAX_RANK`.
 * @param input [zh] rank 1..`INFR_TENSOR_MAX_RANK` 的 fp32/fp16 未量化张量，或逐张量量化的 int8 张量。
 * @param params [en] The axis to normalise over.
 * @param params [zh] 被归一化的那条轴。
 * @param output [en] Output with the input's shape and dtype; the data is overwritten. The int8
 *               output must be quantised per tensor with `zero_point == -128` and
 *               `scale == 1/256`, which is the convention the int8 body emits.
 * @param output [zh] 与输入同形状、同 dtype 的输出；数据会被覆盖。int8 输出必须逐张量量化，且
 *               `zero_point == -128`、`scale == 1/256`——这正是 int8 体写出的约定。
 * @param workspace [en] Scratch source; `dim(axis) + 2` floats for fp32/fp16, `2 * dim(axis)`
 *                  bytes for int8.
 * @param workspace [zh] 临时空间来源；fp32/fp16 需 `dim(axis) + 2` 个 float，int8 需
 *                  `2 * dim(axis)` 个字节。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, an axis out of range or a shape
 *         mismatch; INFR_ERR_UNSUPPORTED for a dtype outside fp32/fp16/int8, a mixed pair, or an int8
 *         pair whose quantisation does not match the stated convention; INFR_ERR_BUFFER_TOO_SMALL
 *         when the workspace is too small; INFR_ERR_NOT_IMPLEMENTED when a required kernel is
 *         missing.
 * @note [en] The max is subtracted before `exp`, so logits above ~88 still produce a finite
 *            result; without it `expf` overflows and the division yields NaN. There is no shape
 *            function because the operator never changes the shape.
 * @note [zh] 先减去最大值再 `exp`，所以 logit 超过约 88 时结果仍然有限；不减的话 `expf` 溢出、
 *            除法得到 NaN。没有 shape 函数，因为本算子从不改变形状。
 * @note [en] The int8 form is row-wise and restricted: it calls `softmax_row` once per
 *            slice, and that body owns a 256-entry fixed-point `exp` table. The output
 *            quantisation is checked rather than assumed, because a model asking for a different
 *            scale would otherwise get bytes that mean something else.
 * @note [zh] int8 形态是逐行且受限的：每个切片调用一次 `softmax_row`，该体自带 256 项
 *            定点 `exp` 表。输出量化是被**检查**的而不是假设的——否则要求其它 scale 的模型会拿到
 *            含义不同的字节。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_softmax_f32(const infr_tensor *input, const infr_softmax_params *params, infr_tensor *output,
                             infr_workspace *workspace);

/**
 * @brief [en] First normalised axis, and the epsilon that keeps a flat block finite.
 * @brief [zh] 被归一化的第一条轴，以及让平坦块保持有限的 epsilon。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_layer_norm_params {
    /**
     * @brief [en] Axes `axis..rank-1` are normalised together; 0..rank-1.
     * @brief [zh] `axis..rank-1` 这几条轴一起归一化；取值 0..rank-1。
     */
    uint32_t axis;
    /**
     * @brief [en] Added to the variance before the reciprocal square root, so a block with zero
     *            variance produces zeros instead of infinities.
     * @brief [zh] 在取倒数平方根之前加到方差上，使零方差的块得到全零而不是无穷。
     */
    float epsilon;
} infr_layer_norm_params;

/**
 * @brief [en] fp32/fp16/int8 layer normalisation over the trailing axes, with optional scale and bias.
 * @brief [zh] 在末尾那些轴上做 fp32/fp16/int8 layer normalization，`scale` 与 `bias` 可选。
 * @param input [en] fp32/fp16/int8 tensor of rank 1..`INFR_TENSOR_MAX_RANK`; int8 input/output
 *              are per-tensor with positive scale.
 * @param input [zh] 秩为 1..`INFR_TENSOR_MAX_RANK` 的 fp32/fp16/int8 张量；int8 输入/输出逐张量
 *              量化且 scale 为正。
 * @param scale [en] Optional tensor whose element count equals the normalised extent (ONNX
 *              `Scale`), same dtype as `input`; for int8 per-tensor or per-channel over the
 *              block; NULL skips that multiply.
 * @param scale [zh] 可选的张量，元素个数等于被归一化的长度（ONNX 的 `Scale`），dtype 与
 *              `input` 相同；int8 可为逐张量或对块逐通道；传 NULL 即跳过这一步乘法。
 * @param bias [en] Optional tensor of the same length and dtype as `input` (ONNX `B`), with the
 *             same int8 quantisation rule as `scale`; NULL skips that add.
 * @param bias [zh] 同长度且与 `input` 同 dtype 的可选张量（ONNX 的 `B`），int8 量化规则同
 *             `scale`；传 NULL 即跳过加法。
 * @param params [en] First normalised axis and epsilon.
 * @param params [zh] 被归一化的第一条轴与 epsilon。
 * @param output [en] Output with the input's shape and dtype; the data is overwritten.
 * @param output [zh] 形状与 dtype 均与输入相同的输出；数据会被覆盖。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, an axis out of range, a shape
 *         mismatch, or a scale/bias length that is not the normalised extent;
 *         INFR_ERR_UNSUPPORTED for a dtype other than fp32/fp16/int8, mixed affine dtypes, or
 *         unusable int8 quantisation records; INFR_ERR_NOT_IMPLEMENTED when a required f32 kernel is
 *         missing.
 * @note [en] FP16 computes in f32 and rounds once with `infr_f16_from_f32` at the output; it
 *            does not round intermediate deviations or variance to binary16.
 * @note [zh] FP16 在 f32 中计算，只在输出处用 `infr_f16_from_f32` 舍入一次；中间偏差与方差
 *            不会提前舍成 binary16。
 * @note [en] INT8 dequantises inputs and affine weights into f32, runs the same two-pass normalisation,
 *            and quantises each output element once with `round + zero_point` and saturation.
 * @note [zh] INT8 把输入与仿射权重反量化到 f32，走同样的两遍归一化，再对每个输出元素做一次
 *            `round + zero_point` 与饱和。
 * @note [en] The normalised axes are the trailing ones, so every block is contiguous: no gather and
 *            no workspace. Ten kernel calls per block (plus one per optional tensor), independent
 *            of the block length; the block is materialised twice because squaring it in place
 *            destroys the deviations, and two copies are cheaper than making this the only operator
 *            that needs scratch.
 * @note [zh] 被归一化的轴是末尾那几条，所以每块都连续：没有 gather，也不需要工作区。每块十次
 *            内核调用（每多一个可选张量再加一次），与块长无关；块被生成两次，因为就地平方会
 *            覆盖偏差值，而两次拷贝比"只有这个算子需要临时空间"便宜。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_layer_norm_f32(const infr_tensor *input, const infr_tensor *scale, const infr_tensor *bias,
                                const infr_layer_norm_params *params, infr_tensor *output);

/**
 * @brief [en] The shape and the ONNX attributes one LSTM step reads.
 * @brief [zh] 一次 LSTM 步进要读的形状与 ONNX 属性。
 * @note [en] Every field is named after the ONNX attribute it carries, on purpose: a reader who
 *            knows `onnx.LSTM` should not have to learn a second vocabulary to call this.
 * @note [zh] 每个字段都按它承载的 ONNX 属性命名，这是有意的：会 `onnx.LSTM` 的人不必再学一套
 *            词汇才能调用它。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_lstm_params {
    /**
     * @brief [en] ONNX `hidden_size`; checked against the tensors rather than trusted.
     * @brief [zh] ONNX 的 `hidden_size`；与张量核对，而不是直接相信。
     */
    uint32_t hidden;
    /**
     * @brief [en] ONNX `num_directions`. **Only 1 is implemented**; 2 is refused with
     *            `INFR_ERR_UNSUPPORTED` rather than silently running one direction.
     * @brief [zh] ONNX 的 `num_directions`。**只实现 1**；2 会以 `INFR_ERR_UNSUPPORTED` 被拒绝，
     *            而不是悄悄只跑一个方向。
     */
    uint32_t dirs;
    /**
     * @brief [en] ONNX `clip`: clamp every gate's pre-activation to `[-clip, +clip]`. `0` leaves it
     *            off, which is what ONNX means by "not specified".
     * @brief [zh] ONNX 的 `clip`：把每个门在激活之前的输入钳到 `[-clip, +clip]`。`0` 表示不做，
     *            也就是 ONNX 的"未指定"。
     */
    float clip;
} infr_lstm_params;

/**
 * @brief [en] One LSTM step, shaped exactly like `onnx.LSTM` with `seq_length == 1`.
 * @brief [zh] 一次 LSTM 步进，形状与 `seq_length == 1` 的 `onnx.LSTM` 完全一致。
 * @param x [en] fp32 `[batch, input_size]` — ONNX `X` is `[seq_length, batch, input_size]`, and a
 *          single step is that at `seq_length == 1`, so the leading axis collapses.
 * @param x [zh] fp32 `[batch, input_size]`——ONNX 的 `X` 是 `[seq_length, batch, input_size]`，
 *          单步就是 `seq_length == 1` 的情形，于是首轴折叠掉。
 * @param w [en] ONNX `W`: `[dirs, 4*hidden, input_size]`, gate block order `i, o, f, c`.
 * @param w [zh] ONNX 的 `W`：`[dirs, 4*hidden, input_size]`，门块顺序 `i, o, f, c`。
 * @param r [en] ONNX `R`: `[dirs, 4*hidden, hidden]`.
 * @param r [zh] ONNX 的 `R`：`[dirs, 4*hidden, hidden]`。
 * @param b [en] Optional ONNX `B`: `[dirs, 8*hidden]` = `concat(Wb[i,o,f,c], Rb[i,o,f,c])`. The
 *          operator performs that sum, which is where ONNX puts it; NULL means all zeros.
 * @param b [zh] 可选的 ONNX `B`：`[dirs, 8*hidden]` = `concat(Wb[i,o,f,c], Rb[i,o,f,c])`。这次相加
 *          由算子完成——ONNX 就把它放在这里；传 NULL 表示全零。
 * @param h [en] ONNX `initial_h`: `[dirs, batch, hidden]`.
 * @param h [zh] ONNX 的 `initial_h`：`[dirs, batch, hidden]`。
 * @param c [en] ONNX `initial_c`: `[dirs, batch, hidden]`.
 * @param c [zh] ONNX 的 `initial_c`：`[dirs, batch, hidden]`。
 * @param p [en] Optional ONNX `P` (peepholes): `[dirs, 3*hidden]`, order `i, o, f`. The `i` and `f`
 *          terms multiply the **previous** cell state and the `o` term multiplies the **new** one,
 *          which is the part of ONNX's equations that is easy to get backwards. NULL means zeros.
 * @param p [zh] 可选的 ONNX `P`（窥孔）：`[dirs, 3*hidden]`，顺序 `i, o, f`。`i` 与 `f` 乘的是
 *          **上一步**的元胞状态，`o` 乘的是**新的**那个——这是 ONNX 方程里最容易弄反的一处。
 *          传 NULL 表示全零。
 * @param params [en] Hidden width, direction count and clip threshold.
 * @param params [zh] 隐藏宽度、方向数与钳位阈值。
 * @param h_out [en] ONNX `Y_h`: `[dirs, batch, hidden]`; may alias `h`.
 * @param h_out [zh] ONNX 的 `Y_h`：`[dirs, batch, hidden]`；可以与 `h` 同一块内存。
 * @param c_out [en] ONNX `Y_c`: `[dirs, batch, hidden]`; may alias `c`.
 * @param c_out [zh] ONNX 的 `Y_c`：`[dirs, batch, hidden]`；可以与 `c` 同一块内存。
 * @param workspace [en] Scratch source; must hold `8 * hidden` floats.
 * @param workspace [zh] 临时空间来源；需能放下 `8 * hidden` 个 float。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a rank or extent that disagrees
 *         with `hidden`/`dirs`, or a non-`[dirs, ...]` leading axis; `INFR_ERR_UNSUPPORTED` for a
 *         non-fp32 tensor, `dirs != 1`, or a gate block wider than `UINT32_MAX`;
 *         `INFR_ERR_BUFFER_TOO_SMALL` when the workspace cannot hold `8 * hidden` floats;
 *         `INFR_ERR_NOT_IMPLEMENTED` when a required kernel is missing.
 * @note [en] **The ONNX input list is the specification.** `X, W, R, B, initial_h, initial_c, P`
 *            map to `x, w, r, b, h, c, p` in that order; `Y_h, Y_c` map to the two outputs. `Y` is
 *            absent because at `seq_length == 1` it equals `Y_h`.
 * @note [en] What is deliberately **not** modelled, so an importer knows what to do instead:
 *            `direction != forward` — call this once per direction and flip the time axis yourself;
 *            `sequence_lens` — mask the outputs; `layout == 1` — transpose before and after;
 *            `input_forget == 1` — reject at import (the gate-partition rule differs between opset
 *            versions, and guessing it would produce plausible numbers); non-default `activations`
 *            — reject at import (this operator is fixed at `sigmoid, tanh, tanh`).
 * @note [zh] **ONNX 的输入列表就是本算子的规格。** `X, W, R, B, initial_h, initial_c, P` 依次对应
 *            `x, w, r, b, h, c, p`；`Y_h, Y_c` 对应两个输出。没有 `Y`，因为 `seq_length == 1` 时
 *            它等于 `Y_h`。
 * @note [zh] **刻意不做**的部分，写出来是为了让导入器知道该做什么：`direction != forward`——每个
 *            方向各调一次并自己翻转时间轴；`sequence_lens`——由调用方遮罩输出；`layout == 1`
 *            ——前后各转置一次；`input_forget == 1`——在导入阶段拒绝（门的分块规则在不同 opset 之间
 *            不同，猜它会产出看起来合理的数字）；非默认 `activations`——在导入阶段拒绝（本算子固定
 *            为 `sigmoid, tanh, tanh`）。
 * @note [en] `h_out` may alias `h` and `c_out` may alias `c`, which is what a sequence loop wants.
 *            `x` may not alias either output.
 * @note [zh] `h_out` 可以与 `h` 同一块内存、`c_out` 可以与 `c` 同一块内存，这正是序列循环想要的。
 *            `x` 不得与任一输出重叠。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_lstm_f32(const infr_tensor *x, const infr_tensor *w, const infr_tensor *r, const infr_tensor *b,
                          const infr_tensor *h, const infr_tensor *c, const infr_tensor *p,
                          const infr_lstm_params *params, infr_tensor *h_out, infr_tensor *c_out,
                          infr_workspace *workspace);

/**
 * @brief [en] Shape of a sequence-level fused LSTM, named after the TFLite operator it serves.
 * @brief [zh] 序列级 fused LSTM 的形状，按它服务的那个 TFLite 算子命名。
 * @note [en] Three extents and nothing else: the gates' activation, the clip and `time_major` are
 *            attributes of the *model*, and the two this operator implements are the ones every
 * reference model uses (measured: five fused LSTM nodes across four models, all with the default
 * activation and no clip).
 * @note [zh] 只有三个尺寸：门的激活函数、钳位与 `time_major` 都是**模型**的属性，而本算子实现
 *            的那两项正是每个参考模型都在用的（实测：四个模型里五个 fused LSTM 节点，全部是默认
 *            激活、没有钳位）。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_lstm_fused_params {
    /**
     * @brief [en] `T` in the input's `[1, T, input_size]`.
     * @brief [zh] 输入 `[1, T, input_size]` 里的 `T`。
     */
    uint32_t timesteps;
    /**
     * @brief [en] `I` in the input's `[1, T, input_size]`.
     * @brief [zh] 输入 `[1, T, input_size]` 里的 `I`。
     */
    uint32_t input_size;
    /**
     * @brief [en] `H`: the gate width, and the last extent of the output.
     * @brief [zh] `H`：门的宽度，也是输出的最后一维。
     */
    uint32_t hidden_size;
} infr_lstm_fused_params;

/**
 * @brief [en] Every operand TFLite's `UNIDIRECTIONAL_SEQUENCE_LSTM` can carry, as pointers.
 * @brief [zh] TFLite 的 `UNIDIRECTIONAL_SEQUENCE_LSTM` 能携带的每一个操作数，以指针给出。
 * @note [en] The field order is the operator's input order on purpose, so an importer can fill this
 *            struct from `op.inputs` by index without a lookup table -- and so "which input is
 *            which" has one answer instead of two.
 * @note [zh] 字段顺序刻意就是该算子的输入顺序，于是导入器可以按**下标**从 `op.inputs` 填这个结构
 *            体、不需要查表——"第几个输入是什么"也因此只有一个答案。
 * @note [en] The last seven fields are the parts this subset does **not** implement: peepholes,
 *            projection and layer normalisation. They are fields rather than omissions so that "the
 *            model does not have them" and "we do not implement them" can be told apart: a non-NULL
 *            pointer here is refused with `INFR_ERR_UNSUPPORTED`, while a NULL one is silent. A
 *            measured fact sits behind that choice -- all five fused LSTM nodes in the reference
 *            corpus leave every one of them absent.
 * @note [zh] 最后七个字段是这个子集**不实现**的部分：窥孔、投影与层归一化。它们做成字段而不是直接
 *            省略，是为了让"模型没有它们"和"我们不实现它们"能被区分开：这里非 NULL 会以
 *            `INFR_ERR_UNSUPPORTED` 被拒绝，NULL 则无声。这个选择背后有一条实测事实——参考语料里
 *            五个 fused LSTM 节点全部把这七项留空。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_lstm_fused_weights {
    /**
     * @brief [en] `input_to_*`: `[hidden, input_size]` each.
     * @brief [zh] `input_to_*`：各为 `[hidden, input_size]`。
     */
    const infr_tensor *input_to_input;
    /**
     * @brief [en] `input_to_forget`: `[hidden, input_size]`.
     * @brief [zh] `input_to_forget`：`[hidden, input_size]`。
     */
    const infr_tensor *input_to_forget;
    /**
     * @brief [en] `input_to_cell`: `[hidden, input_size]`.
     * @brief [zh] `input_to_cell`：`[hidden, input_size]`。
     */
    const infr_tensor *input_to_cell;
    /**
     * @brief [en] `input_to_output`: `[hidden, input_size]`.
     * @brief [zh] `input_to_output`：`[hidden, input_size]`。
     */
    const infr_tensor *input_to_output;
    /**
     * @brief [en] `recurrent_to_*`: `[hidden, hidden]` each.
     * @brief [zh] `recurrent_to_*`：各为 `[hidden, hidden]`。
     */
    const infr_tensor *recurrent_to_input;
    /**
     * @brief [en] `recurrent_to_forget`: `[hidden, hidden]`.
     * @brief [zh] `recurrent_to_forget`：`[hidden, hidden]`。
     */
    const infr_tensor *recurrent_to_forget;
    /**
     * @brief [en] `recurrent_to_cell`: `[hidden, hidden]`.
     * @brief [zh] `recurrent_to_cell`：`[hidden, hidden]`。
     */
    const infr_tensor *recurrent_to_cell;
    /**
     * @brief [en] `recurrent_to_output`: `[hidden, hidden]`.
     * @brief [zh] `recurrent_to_output`：`[hidden, hidden]`。
     */
    const infr_tensor *recurrent_to_output;
    /**
     * @brief [en] Gate biases, `[hidden]` each, in the operator's `i, f, c, o` order.
     * @brief [zh] 门偏置，各为 `[hidden]`，按该算子的 `i, f, c, o` 顺序。
     */
    const infr_tensor *input_gate_bias;
    /**
     * @brief [en] `forget_gate_bias`: `[hidden]`.
     * @brief [zh] `forget_gate_bias`：`[hidden]`。
     */
    const infr_tensor *forget_gate_bias;
    /**
     * @brief [en] `cell_gate_bias`: `[hidden]`.
     * @brief [zh] `cell_gate_bias`：`[hidden]`。
     */
    const infr_tensor *cell_gate_bias;
    /**
     * @brief [en] `output_gate_bias`: `[hidden]`.
     * @brief [zh] `output_gate_bias`：`[hidden]`。
     */
    const infr_tensor *output_gate_bias;
    /**
     * @brief [en] Peepholes: **must be NULL**, this subset does not implement them.
     * @brief [zh] 窥孔：**必须为 NULL**，本子集不实现。
     */
    const infr_tensor *cell_to_input;
    /**
     * @brief [en] `cell_to_forget`: must be NULL.
     * @brief [zh] `cell_to_forget`：必须为 NULL。
     */
    const infr_tensor *cell_to_forget;
    /**
     * @brief [en] `cell_to_output`: must be NULL.
     * @brief [zh] `cell_to_output`：必须为 NULL。
     */
    const infr_tensor *cell_to_output;
    /**
     * @brief [en] Projection: must be NULL.
     * @brief [zh] 投影：必须为 NULL。
     */
    const infr_tensor *projection;
    /**
     * @brief [en] Layer-normalisation coefficients: **must all be NULL**.
     * @brief [zh] 层归一化系数：**必须全部为 NULL**。
     */
    const infr_tensor *input_layer_norm_coefficient;
    /**
     * @brief [en] `forget_layer_norm_coefficient`: must be NULL.
     * @brief [zh] `forget_layer_norm_coefficient`：必须为 NULL。
     */
    const infr_tensor *forget_layer_norm_coefficient;
    /**
     * @brief [en] `cell_layer_norm_coefficient`: must be NULL.
     * @brief [zh] `cell_layer_norm_coefficient`：必须为 NULL。
     */
    const infr_tensor *cell_layer_norm_coefficient;
    /**
     * @brief [en] `output_layer_norm_coefficient`: must be NULL.
     * @brief [zh] `output_layer_norm_coefficient`：必须为 NULL。
     */
    const infr_tensor *output_layer_norm_coefficient;
} infr_lstm_fused_weights;

/**
 * @brief [en] A whole unrolled sequence of one fused LSTM layer: `T` steps, no state kept between
 *            calls.
 * @brief [zh] 一层 fused LSTM 的整条展开序列：`T` 步，调用之间不留状态。
 * @param input [en] fp32 `[1, T, I]`.
 * @param input [zh] fp32 `[1, T, I]`。
 * @param initial_output_state [en] fp32 `[1, H]`; the caller's `h_0`.
 * @param initial_output_state [zh] fp32 `[1, H]`；调用方的 `h_0`。
 * @param initial_cell_state [en] fp32 `[1, H]`; the caller's `c_0`.
 * @param initial_cell_state [zh] fp32 `[1, H]`；调用方的 `c_0`。
 * @param weights [en] The four gate matrices, four recurrent matrices, four biases; the seven
 *              optional fields must be NULL.
 * @param weights [zh] 四个门矩阵、四个循环矩阵、四个偏置；七个可选字段必须为 NULL。
 * @param params [en] `T`, `I` and `H`; cross-checked against the tensors, never trusted.
 * @param params [zh] `T`、`I` 与 `H`；与张量核对，绝不直接相信。
 * @param output [en] fp32 `[1, T, H]`: every step's hidden state. The **final cell state is not an
 *             output** -- a sequence that needs to continue calls this operator on the concatenated
 *             sequence, and a model that needs `c_T` would need the projection subset as well.
 * @param output [zh] fp32 `[1, T, H]`：每一步的隐藏状态。**最终元胞状态不是输出**——需要接着算的
 *             序列把两段拼接后整体调用本算子，而需要 `c_T` 的模型同时也要投影那一档。
 * @param workspace [en] Scratch source; must hold `10 * H` floats (four for the gates, four for the
 *             recurrent row, one for the cell state, one for a temporary).
 * @param workspace [zh] 临时空间来源；需能放下 `10 * H` 个 float（四份门、四份循环贡献、一份元胞
 *             状态、一份临时）。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments or a shape that disagrees with
 *         `params`; INFR_ERR_UNSUPPORTED for a non-fp32 tensor, a non-NULL optional weight, or
 *         `hidden_size` too wide to index in 32 bits; INFR_ERR_BUFFER_TOO_SMALL when the workspace
 *         cannot hold `10 * H` floats; INFR_ERR_NOT_IMPLEMENTED when a required kernel is missing.
 * @note [en] The gate order is the operator's `i, f, c, o` -- **not** ONNX's `i, o, f, c`. The two
 *            runs are written out in the implementation rather than derived from an index, because
 *            a gate permutation is exactly the kind of mistake that still produces plausible
 *            numbers.
 * @note [zh] 门序是该算子的 `i, f, c, o`——**不是** ONNX 的 `i, o, f, c`。两套顺序在实现里直接写
 *            出来，而不是由下标推导，因为门序搞错恰好是那种"还能算出看起来合理的数"的错误。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_lstm_fused_f32(const infr_tensor *input, const infr_tensor *initial_output_state,
                                const infr_tensor *initial_cell_state, const infr_lstm_fused_weights *weights,
                                const infr_lstm_fused_params *params, infr_tensor *output, infr_workspace *workspace);

/**
 * @ingroup group_runtime
 * @brief [en] Geometry of a transpose convolution -- the operator a decoder uses to grow a feature
 *            map back toward the input's resolution.
 * @brief [zh] 转置卷积的几何——解码器用来把特征图放大回接近输入分辨率的算子。
 * @note [en] The padding is carried as **four numbers**, not as a SAME/VALID flag. A model states the
 *            output extent it wants, and the two halves of the padding that follows from it are not
 *            equal when the total is odd; deriving them here from an enumeration would mean
 *            guessing, and a guess that is one pixel off shifts every output without failing
 *            anything visible.
 * @note [zh] 填充以**四个数**携带，而不是一个 SAME/VALID 标志。模型给出它想要的输出尺寸，而由它
 *           推出的填充两半在总数为奇数时并不相等；在这里从枚举去推等于猜，而错一个像素的猜测会把
 *           每个输出整体平移，并且不会让任何东西显式失败。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_conv_transpose_params {
    /**
     * @brief [en] Filter height in pixels.
     * @brief [zh] 滤波器高度（像素）。
     */
    uint32_t kernel_h;
    /**
     * @brief [en] Filter width in pixels.
     * @brief [zh] 滤波器宽度（像素）。
     */
    uint32_t kernel_w;
    /**
     * @brief [en] Vertical step between two input pixels' contributions; must be non-zero.
     * @brief [zh] 相邻输入像素贡献之间的垂直步长；不得为零。
     */
    uint32_t stride_h;
    /**
     * @brief [en] Horizontal step; must be non-zero.
     * @brief [zh] 水平步长；不得为零。
     */
    uint32_t stride_w;
    /**
     * @brief [en] Channels the input carries.
     * @brief [zh] 输入携带的通道数。
     */
    uint32_t in_channels;
    /**
     * @brief [en] Channels the filter produces.
     * @brief [zh] 滤波器产出的通道数。
     */
    uint32_t out_channels;
    /**
     * @brief [en] Rows of the output discarded above the first input pixel's contribution.
     * @brief [zh] 输出顶端被丢弃的行数（第一个输入像素贡献之上）。
     */
    uint32_t pad_top;
    /**
     * @brief [en] Rows discarded below the last one.
     * @brief [zh] 底端被丢弃的行数。
     */
    uint32_t pad_bottom;
    /**
     * @brief [en] Columns discarded left of the first input pixel's contribution.
     * @brief [zh] 左侧被丢弃的列数。
     */
    uint32_t pad_left;
    /**
     * @brief [en] Columns discarded right of the last one.
     * @brief [zh] 右侧被丢弃的列数。
     */
    uint32_t pad_right;
} infr_conv_transpose_params;

/**
 * @brief [en] Output shape of a transpose convolution: `[1, out_h, out_w, out_channels]`.
 * @brief [zh] 转置卷积的输出形状：`[1, out_h, out_w, out_channels]`。
 * @param params [en] Geometry; must not be NULL.
 * @param params [zh] 几何参数；不得为 NULL。
 * @param input_shape [en] Rank-4 NHWC input descriptor; must not be NULL.
 * @param input_shape [zh] 4 维 NHWC 输入描述符；不得为 NULL。
 * @param out_shape [en] Receives the output descriptor.
 * @param out_shape [zh] 接收输出描述符。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a NULL argument, a rank other than 4, a zero
 *         stride, a zero channel count, or a padding wider than the map it would produce.
 * @note [en] `out = (in - 1) * stride + kernel - pad_top - pad_bottom`, computed once here so the
 *            caller and the operator cannot disagree about it.
 * @note [zh] `out = (in - 1) * stride + kernel - pad_top - pad_bottom`，只在这里算一次，于是调用方
 *           与算子不会对它有不同意见。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_conv_transpose_output_shape(const infr_conv_transpose_params *params, const infr_shape *input_shape,
                                             infr_shape *out_shape);

/**
 * @brief [en] fp32/fp16 transpose convolution over an NHWC tensor.
 * @brief [zh] 在 NHWC 张量上做 fp32/fp16 转置卷积。
 * @param input [en] Rank-4 NHWC fp32/fp16 input, `[1, in_h, in_w, in_channels]`; input, filter
 *             and output must share fp32 or fp16 dtype.
 * @param input [zh] 4 维 NHWC fp32/fp16 输入，`[1, in_h, in_w, in_channels]`；输入、滤波器与
 *            输出必须同为 fp32 或同为 fp16。
 * @param filter [en] OHWI filter, `[out_channels, kernel_h, kernel_w, in_channels]` -- the same
 *             layout the forward convolution reads, which is also the one TFLite stores. Measured
 *             rather than assumed: two real models carry `[64, 3, 4, 64]` and `[32, 3, 4, 32]`
 *             against inputs whose last axis is 64 and 32.
 * @param filter [zh] OHWI 滤波器，`[out_channels, kernel_h, kernel_w, in_channels]`——与前向卷积读的
 *            布局相同，也是 TFLite 存储的那一个。量过而不是猜的：两个真实模型的滤波器是
 *            `[64, 3, 4, 64]` 与 `[32, 3, 4, 32]`，对应输入的末轴正是 64 与 32。
 * @param bias [en] Optional `[out_channels]`; NULL means no bias. Applied once per output pixel.
 * @param bias [zh] 可选的 `[out_channels]`；NULL 表示无偏置。每个输出像素应用一次。
 * @param params [en] Geometry; cross-checked against the tensors, never trusted.
 * @param params [zh] 几何参数；与张量核对，绝不直接相信。
 * @param output [en] fp32/fp16 `[1, out_h, out_w, out_channels]`; every element is written.
 * @param output [zh] fp32/fp16 `[1, out_h, out_w, out_channels]`；每个元素都会被写。
 * @param workspace [en] Scratch source; must hold `out_channels + in_channels` floats for fp32
 *             (one accumulator and one gathered input row), or `2 * (out_channels + in_channels)`
 *             floats for fp16 (plus a converted filter row and f32 output pixel).
 * @param workspace [zh] 临时空间来源；fp32 需 `out_channels + in_channels` 个 float（一份累加器与
 *            一行 gather 到的输入），fp16 需 `2 * (out_channels + in_channels)` 个 float（再加
 *            一行展开后的滤波器与 f32 输出像素）。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments or a shape that disagrees with
 *         `params`; INFR_ERR_UNSUPPORTED for mixed or non-fp32/fp16 tensors;
 *         INFR_ERR_BUFFER_TOO_SMALL when the workspace is short;
 *         INFR_ERR_NOT_IMPLEMENTED when a required kernel is missing.
 * @note [en] fp16 is storage/IO only: input/filter rows are widened to f32 for the registered
 *            `fc`/`add` cells and each output pixel rounds once with `infr_f16_from_f32`.
 * @note [zh] fp16 仅作存储/IO：输入/滤波器行先扩成 f32 交给已注册的 `fc`/`add` 格，每个输出像素
 *            最后用 `infr_f16_from_f32` 舍入一次。
 * @note [en] The loop is written from the **output's** point of view: a stride greater than one would
 *            leave holes in any input-driven formulation, so each output pixel asks which filter taps
 *            land on a real input pixel and which do not. The dot products are calls to the
 *            registered `fc` and the bias step is a call to the registered `add`, exactly as in the
 *            forward convolution, so a faster tier for those two cells makes this operator faster
 *            without touching this file.
 * @note [zh] 循环是从**输出**的视角写的：步长大于 1 时，任何"输入驱动"的写法都会留下空洞，所以
 *            每个输出像素自己去问哪些滤波器抽头落在真实输入像素上、哪些不落。点积是对已注册 `fc`
 *            的调用，偏置步是对已注册 `add` 的调用，与前向卷积完全一致——于是那两个格换到更快的
 *            档位时，本算子自动变快，不必改这个文件。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_conv_transpose_f32(const infr_tensor *input, const infr_tensor *filter, const float *bias,
                                    const infr_conv_transpose_params *params, infr_tensor *output,
                                    infr_workspace *workspace);

/**
 * @brief [en] int8 transpose convolution over an NHWC tensor, with an int32 bias and one
 *            requantisation.
 * @brief [zh] 在 NHWC 张量上做 int8 转置卷积，偏置为 int32，全程只再量化一次。
 * @param input [en] Rank-4 NHWC int8 input, `[1, in_h, in_w, in_channels]`, quantised per tensor
 *             with **zero point zero**.
 * @param input [zh] 4 维 NHWC int8 输入，`[1, in_h, in_w, in_channels]`，逐张量量化且**零点为零**。
 * @param filter [en] OHWI int8 filter, `[out_channels, kernel_h, kernel_w, in_channels]`, per tensor
 *             or per output channel.
 * @param filter [zh] OHWI int8 滤波器，`[out_channels, kernel_h, kernel_w, in_channels]`，逐张量或
 *            逐输出通道。
 * @param bias [en] Optional `[out_channels]` int32; NULL means no bias. Added to the accumulator
 *             **before** the requantisation.
 * @param bias [zh] 可选的 `[out_channels]` int32；NULL 表示无偏置。加在累加器上、**再量化之前**。
 * @param params [en] Geometry; cross-checked against the tensors, never trusted.
 * @param params [zh] 几何参数；与张量核对，绝不直接相信。
 * @param output [en] int8 `[1, out_h, out_w, out_channels]`, quantised per tensor; every element is
 *             written.
 * @param output [zh] int8 `[1, out_h, out_w, out_channels]`，逐张量量化；每个元素都会被写。
 * @param workspace [en] Scratch source; must hold `kernel_h * kernel_w * in_channels` bytes and
 *             `out_channels` int32 accumulators.
 * @param workspace [zh] 临时空间来源；需能放下 `kernel_h * kernel_w * in_channels` 字节与
 *             `out_channels` 个 int32 累加器。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments or a shape that disagrees with
 *         `params`; INFR_ERR_UNSUPPORTED for a dtype or quantisation outside the subset, **including
 *         an input whose zero point is not zero**; INFR_ERR_BUFFER_TOO_SMALL when the workspace is
 *         short; INFR_ERR_NOT_IMPLEMENTED when a required kernel is missing.
 * @note [en] The gathered window is the whole receptive field in the **filter's** order, with zeros
 *            where no input pixel lands, so one dot product per output channel covers a pixel's
 *            taps. That is also why an asymmetric input is refused: a non-zero zero point would need
 *            a correction whose weight sum changes per output pixel, and getting it wrong shifts
 *            every output by a constant no result makes visible.
 * @note [zh] gather 出来的窗口是**按滤波器顺序**排的整个感受野，没有输入像素落进来的位置是零，于是
 *           每个输出通道一次点积就覆盖了一个像素的全部抽头。也正是因为这样，非对称输入被拒绝：非零
 *           零点需要一个逐输出像素权重和都不同的校正，做错了会让每个输出平移一个常数，而结果里没有
 *           东西把它显出来。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_conv_transpose_i8(const infr_tensor *input, const infr_tensor *filter, const int32_t *bias,
                                   const infr_conv_transpose_params *params, infr_tensor *output,
                                   infr_workspace *workspace);

/**
 * @ingroup group_runtime
 * @brief [en] Geometry of a singular-value-filtered (SVDF) layer: a bank of filters whose outputs are
 *            remembered for a few steps and then mixed into the units.
 * @brief [zh] 奇异值滤波（SVDF）层的几何：一组滤波器，其输出被记住若干步、再混合成单元。
 * @note [en] `memory_size` is the number of past activations the layer keeps; the state tensor is
 *            `[1, memory_size, num_filters]` and the operator **advances it** in place, which is
 *            what makes this the one operator here whose output depends on the previous call.
 * @note [zh] `memory_size` 是这一层保留多少个过去的激活值；状态张量是 `[1, memory_size, num_filters]`，
 *           算子**就地推进**它——这正是本算子在这里独一无二的地方：它的输出依赖上一次调用。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_svdf_params {
    /**
     * @brief [en] Number of filters in the bank; the state's last axis.
     * @brief [zh] 滤波器组里的滤波器个数；状态张量的末轴。
     */
    uint32_t num_filters;
    /**
     * @brief [en] Number of units; the output's last axis.
     * @brief [zh] 单元个数；输出张量的末轴。
     */
    uint32_t num_units;
    /**
     * @brief [en] Steps of history the state holds; must match the state tensor's middle axis.
     * @brief [zh] 状态保存的历史步数；必须与状态张量的中轴一致。
     */
    uint32_t memory_size;
} infr_svdf_params;

/**
 * @brief [en] fp32 SVDF over one input row: advance the state, then mix it into the units.
 * @brief [zh] 单行输入的 fp32 SVDF：推进状态，再把状态混合成单元。
 * @param input [en] Rank-2 `[1, input_size]`.
 * @param input [zh] 2 维 `[1, input_size]`。
 * @param weights_feature [en] `[num_filters, input_size]`.
 * @param weights_feature [zh] `[num_filters, input_size]`。
 * @param weights_time [en] `[num_filters, num_units]` -- the mix applied to the remembered row.
 * @param weights_time [zh] `[num_filters, num_units]`——作用在记住的那一行上的混合。
 * @param bias [en] Optional `[num_units]`; NULL means no bias.
 * @param bias [zh] 可选的 `[num_units]`；NULL 表示无偏置。
 * @param state [en] `[1, memory_size, num_filters]`, **advanced in place**: the oldest row is
 *             dropped, the rest shift down, and this call's activations take the last row.
 * @param state [zh] `[1, memory_size, num_filters]`，**就地推进**：最旧的一行被丢掉，其余下移，本次
 *            调用的激活值占据最后一行。
 * @param params [en] Geometry; cross-checked against every tensor, never trusted.
 * @param params [zh] 几何参数；与每个张量核对，绝不直接相信。
 * @param output [en] fp32 `[1, num_units]`.
 * @param output [zh] fp32 `[1, num_units]`。
 * @param workspace [en] Scratch source; must hold `num_filters + num_units` floats.
 * @param workspace [zh] 临时空间来源；需能放下 `num_filters + num_units` 个 float。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments or a shape that disagrees with
 *         `params`; INFR_ERR_UNSUPPORTED for a non-fp32 tensor; INFR_ERR_BUFFER_TOO_SMALL when the
 *         workspace is short; INFR_ERR_NOT_IMPLEMENTED when a required kernel is missing.
 * @note [en] The time mixing is `num_filters` multiplications per unit per remembered row, run
 *            through the registered `mul` and `add` cells. That is a **call per term**, which the
 *            depthwise story already showed is the expensive shape; a `dot`-shaped cell over a
 *            transposed weight layout is the obvious follow-up and has not been measured yet.
 * @note [zh] 时间混合是"每个单元、每行历史、`num_filters` 次乘法"，走已注册的 `mul` 与 `add`。这是
 *            **每项一次调用**的形状，而深度卷积那段经历已经说明这是贵的那种；把权重换一次转置再用
 *            `dot` 形状的格是显而易见的后续，但还没量过。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_svdf_f32(const infr_tensor *input, const infr_tensor *weights_feature, const infr_tensor *weights_time,
                          const float *bias, infr_tensor *state, const infr_svdf_params *params, infr_tensor *output,
                          infr_workspace *workspace);

/**
 * @ingroup group_runtime
 * @brief [en] Root-mean-square normalisation: what a decoder layer does before its attention block.
 * @brief [zh] 均方根归一化：解码器层在注意力块之前做的那一步。
 * @note [en] It is **not** layer normalisation and the difference is not cosmetic: the mean is not
 *            subtracted, so the result keeps the row's sign and its offset. A decoder built with
 *            layer normalisation here produces plausible-looking numbers, which is why this is its
 *            own operator rather than a mode of `infr_layer_norm_f32`.
 * @note [zh] 它**不是**层归一化，差别也不在措辞：这里不减均值，所以结果保留该行的符号与偏移。若在这一步
 *           用层归一化，产出的数字照样看起来合理——这正是它必须单独一个算子、而不是
 *           `infr_layer_norm_f32` 的一个模式的原因。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_rms_norm_params {
    /**
     * @brief [en] Added to the mean square before the reciprocal square root.
     * @brief [zh] 在取倒数平方根之前加到均方上的量。
     */
    float epsilon;
} infr_rms_norm_params;

/**
 * @brief [en] fp32/fp16/int8 root-mean-square normalisation over the **last** axis, with a
 *        per-element weight.
 * @brief [zh] 在**末轴**上的 fp32/fp16/int8 均方根归一化，带逐元素权重。
 * @param input [en] fp32/fp16/int8, any rank; each row along the last axis is normalised on its own.
 *             int8 input/output are per-tensor with positive scale.
 * @param input [zh] fp32/fp16/int8，任意秩；沿末轴的每一行各自归一化。int8 输入/输出逐张量量化
 *             且 scale 为正。
 * @param weight [en] Matching dtype with exactly the last axis's extent; for int8 per-tensor or
 *             per-channel over the last axis.
 * @param weight [zh] 与输入同 dtype，长度恰为末轴长度；int8 为逐张量或沿末轴逐通道。
 * @param params [en] Geometry; must not be NULL.
 * @param params [zh] 几何参数；不得为 NULL。
 * @param output [en] Same shape and dtype as `input`; every element is written.
 * @param output [zh] 与 `input` 同形状同 dtype；每个元素都会被写。
 * @param workspace [en] Scratch source; fp32 needs `last` floats, fp16 and int8 need `2 * last`
 *             floats (the row and one temporary block).
 * @param workspace [zh] 临时空间来源；fp32 需 `last` 个 float，fp16 与 int8 需 `2 * last` 个
 *             float（一行与一块临时区）。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments or a weight whose extent disagrees
 *         with the last axis; INFR_ERR_UNSUPPORTED for an unsupported dtype or unusable int8
 *         quantisation record; INFR_ERR_BUFFER_TOO_SMALL when the workspace is short;
 *         INFR_ERR_NOT_IMPLEMENTED when a required kernel is missing.
 * @note [en] INT8 dequantises each row and weight into f32, runs the same f32 chain, and quantises
 *            the output once with `round + zero_point` and saturation.
 * @note [zh] INT8 把每行与权重重化到 f32，走同样的 f32 链，再对输出做一次
 *            `round + zero_point` 与饱和。
 * @note [en] Composed from registered cells -- `mul` for the squares, `sum` for their total, `scale`
 *            for the mean and for the broadcast of the single factor, `add` for epsilon, `rsqrt` for
 *            the reciprocal root and `mul` again for the weight -- so the arithmetic has one
 *            definition per step and a faster tier for any of them makes this faster.
 * @note [zh] 由已注册的格拼成——`mul` 算平方、`sum` 求和、`scale` 算均值并把单一因子广播出去、`add`
 *           加 epsilon、`rsqrt` 取倒数根、再用一次 `mul` 上权重——于是每一步的算术只有一个定义，其中
 *           任何一格换到更快的档位，本算子就更快。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_rms_norm_f32(const infr_tensor *input, const infr_tensor *weight, const infr_rms_norm_params *params,
                              infr_tensor *output, infr_workspace *workspace);

/**
 * @ingroup group_runtime
 * @brief [en] Geometry of a rotary position embedding: the angle tables and how many positions they
 *            cover.
 * @brief [zh] 旋转位置编码的几何：角度表以及它们覆盖多少个位置。
 * @note [en] The tables are **constants**. A decoder computes `cos`/`sin` from positions once, and a
 *            graph that carried them as computed values would need `cos` and `sin` kernels that
 *            nothing else here asks for; carrying them as data also makes the operator exactly as
 *            testable as the arithmetic it performs.
 * @note [zh] 角度表是**常量**。解码器只算一次 `cos`/`sin`，而把图里当成算出来的值携带，就需要
 *            `cos`/`sin` 两个格，而这里别处并不需要它们；作为数据携带也让本算子与它执行的算术一样
 *            可测。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_rope_params {
    /**
     * @brief [en] Number of positions the input's first axis covers.
     * @brief [zh] 输入首轴覆盖的位置数。
     */
    uint32_t positions;
    /**
     * @brief [en] First row of the angle tables this call reads; the tables must cover
     *            `start + positions` rows.
     * @brief [zh] 本次调用读的第一行角度表；表必须覆盖 `start + positions` 行。
     * @note [en] A decode step rotates **one** position, and the angle it needs is row `position` of a
     *            table that was computed once. Without this offset the caller would have to slice the
     *            table per step -- and a blob's slice offsets are static, so the whole decoder would
     *            have to be re-emitted for every position.
     * @note [zh] 解码一步只旋转**一个**位置，而它要的角是一次算好的表里的第 `position` 行。没有这个
     *            偏移，调用方就得逐步切片——而 blob 的切片偏移是静态的，于是整个解码器得按位置重新
     *            生成一遍。
     */
    uint32_t start;
} infr_rope_params;

/**
 * @brief [en] fp32/fp16/int8 rotary position embedding over `[positions, heads, dim]`.
 * @brief [zh] 在 `[positions, heads, dim]` 上的 fp32/fp16/int8 旋转位置编码。
 * @param input [en] Rank-3 `[positions, heads, dim]`; `dim` must be even; fp32/fp16/int8.
 * @param input [zh] 3 维 `[positions, heads, dim]`；`dim` 必须是偶数；fp32/fp16/int8。
 * @param cos_table [en] `[positions, dim]`, the cosine of each position's angles; for int8 it is
 *             per-tensor quantised.
 * @param cos_table [zh] `[positions, dim]`，每个位置的角的余弦；int8 时逐张量量化。
 * @param sin_table [en] `[positions, dim]`, the sines of the same angles; for int8 it is
 *             per-tensor quantised.
 * @param sin_table [zh] `[positions, dim]`，同一组角的正弦；int8 时逐张量量化。
 * @param params [en] Geometry; cross-checked against the tensors, never trusted.
 * @param params [zh] 几何参数；与张量核对，绝不直接相信。
 * @param output [en] Same shape and dtype as `input`; every element is written.
 * @param output [zh] 与 `input` 同形状同 dtype；每个元素都会被写。
 * @param workspace [en] Scratch source; fp32 needs `dim` floats (the two rotated halves), fp16 and
 *             int8 need `5 * dim` floats.
 * @param workspace [zh] 临时空间来源；fp32 需 `dim` 个 float（旋转后的两个半区），fp16 与 int8
 *             需 `5 * dim` 个 float。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, an odd `dim`, or a table whose
 *         shape disagrees; INFR_ERR_UNSUPPORTED for an unsupported dtype or unusable int8
 *         quantisation record; INFR_ERR_BUFFER_TOO_SMALL when the workspace is short;
 *         INFR_ERR_NOT_IMPLEMENTED when a required kernel is missing.
 * @note [en] INT8 dequantises the input row and both table rows into f32, runs the same rotation, and
 *            quantises the result once with `round + zero_point` and saturation.
 * @note [zh] INT8 把输入行与两张表行反量化到 f32，走同样的旋转，再把结果做一次
 *            `round + zero_point` 与饱和。
 * @note [en] The rotation is the "rotate half" convention a decoder uses: the first half is turned
 *            against the second half, so element `i` of the lower half mixes with element `i` of
 *            the upper half and not with its neighbour. The interleaved convention produces the
 *            same kind of plausible-but-wrong numbers a permuted gate does, which is why the pairing
 *            is written out in the implementation rather than derived.
 * @note [zh] 用的是解码器的"旋转一半"约定：前半区对着后半区转，于是低半区的第 `i` 个元素与高半区的
 *            第 `i` 个元素混合，而不是与它的邻居。交错约定会产出与"门序搞错"同类的、看起来合理但错误的
 *            数字——这正是配对方式在实现里被写出来而不是推导出来的原因。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_rope_f32(const infr_tensor *input, const infr_tensor *cos_table, const infr_tensor *sin_table,
                          const infr_rope_params *params, infr_tensor *output, infr_workspace *workspace);

/**
 * @ingroup group_runtime
 * @brief [en] Geometry of a scaled dot-product attention.
 * @brief [zh] 缩放点积注意力的几何。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_attention_params {
    /**
     * @brief [en] Number of query heads; cross-checked against the query's first axis.
     * @brief [zh] 查询头的个数；与查询的首轴核对。
     */
    uint32_t heads;
    /**
     * @brief [en] Multiplier applied to the scores before the softmax, normally `1/sqrt(dim)`.
     * @brief [zh] softmax 之前乘在分数上的系数，通常是 `1/sqrt(dim)`。
     */
    float scale;
    /**
     * @brief [en] Non-zero to make query `i` attend only to keys up to its own position.
     * @brief [zh] 非零时，第 `i` 个查询只看得到它自己位置及之前的键。
     */
    uint8_t causal;
} infr_attention_params;

/**
 * @brief [en] fp32/fp16/int8 scaled dot-product attention over `[heads, positions, dim]`, one head
 *        at a time.
 * @brief [zh] 在 `[heads, positions, dim]` 上逐头做 fp32/fp16/int8 缩放点积注意力。
 * @param query [en] `[heads, tq, dim]`; all four tensors must share fp32, fp16 or int8 dtype; int8
 *             records are per-tensor with positive scale.
 * @param query [zh] `[heads, tq, dim]`；四个张量必须同为 fp32、fp16 或 int8；int8 记录逐张量
 *             量化且 scale 为正。
 * @param key [en] `[kv_heads, tkv, dim]`, with `heads % kv_heads == 0`.
 * @param key [zh] `[kv_heads, tkv, dim]`，且 `heads % kv_heads == 0`。
 * @param value [en] `[kv_heads, tkv, dim]`, the same shape as `key`.
 * @param value [zh] `[kv_heads, tkv, dim]`，与 `key` 同形状。
 * @param params [en] Heads, scale and whether the mask is causal.
 * @param params [zh] 头数、缩放系数，以及掩码是否因果。
 * @param output [en] `[heads, tq, dim]`; every element is written.
 * @param output [zh] `[heads, tq, dim]`；每个元素都会被写。
 * @param workspace [en] Scratch source; needs `tkv + dim` floats for fp32 or `tkv + 4 * dim`
 *               floats for fp16/int8.
 * @param workspace [zh] 临时空间来源；fp32 需 `tkv + dim` 个 float，fp16/int8 需
 *               `tkv + 4 * dim` 个 float。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a rank other than 3, an extent
 *         mismatch or a head count that does not divide; INFR_ERR_UNSUPPORTED for mixed or
 *         unsupported dtypes or unusable int8 records; INFR_ERR_BUFFER_TOO_SMALL when the workspace
 *         is short; INFR_ERR_NOT_IMPLEMENTED when a required kernel is missing.
 * @note [en] fp16 is storage/IO only: rows are widened to f32 for the registered cells and the
 *            weighted result rounds once with `infr_f16_from_f32`. int8 dequantises rows with each
 *            tensor's per-tensor record and quantises the result once with `round + zero_point`.
 * @note [zh] fp16 仅作存储/IO：行先扩成 f32 交给已注册的格，加权结果最后用 `infr_f16_from_f32`
 *            舍入一次。int8 用各张量自己的逐张量记录反量化行，再把结果做一次
 *            `round + zero_point`。
 * @note [en] Grouped-query attention is handled by **mapping**, not by copying: when the key has
 *            fewer heads than the query, query head `h` reads key head `h / (heads / kv_heads)`.
 *            `repeat_kv` in a decoder materialises a copy of every key head; this operator does not
 *            need one, and the identity is checked by a test rather than assumed.
 * @note [zh] 分组查询注意力靠**映射**而不是复制：当键的头数少于查询时，第 `h` 个查询头读的键头是
 *            `h / (heads / kv_heads)`。解码器里的 `repeat_kv` 会把每个键头复制一份；本算子不需要，
 *            而这个等价关系由测试钉住，而不是假设。
 * @note [en] With `causal` set and `tq < tkv`, query `i` is taken to be position `tkv - tq + i`, so it
 *            attends to keys `0..tkv - tq + i`. That is the alignment a decoder has when it feeds one
 *            new position to a cache of `tkv - 1` older ones, and getting it backwards shifts every
 *            row by one token -- plausible output, wrong model.
 * @note [zh] 置上 `causal` 且 `tq < tkv` 时，第 `i` 个查询被当作位置 `tkv - tq + i`，于是它看键
 *            `0..tkv - tq + i`。这正是解码器把一个新位置喂给 `tkv - 1` 个旧位置的缓存时的对齐方式；
 *            弄反了就是每一行都错开一个词——输出照样合理，模型是错的。
 * @note [en] No mask tensor: a causal mask is a property of the geometry, and a caller that has an
 *            arbitrary mask should fold it into the scores before calling. The operator reads only the
 *            prefix it is allowed to see, so a future score is never computed, let alone exponentiated.
 * @note [zh] 没有掩码张量：因果掩码是几何的性质，有任意掩码的调用方应当先把它折进分数里。本算子只读
 *            它被允许看到的前缀，所以未来的分数根本不会被计算，更不会被取指数。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_attention_f32(const infr_tensor *query, const infr_tensor *key, const infr_tensor *value,
                               const infr_attention_params *params, infr_tensor *output, infr_workspace *workspace);

/**
 * @ingroup group_runtime
 * @brief [en] Geometry of a decode step: which slot of the cache this token occupies.
 * @brief [zh] 解码一步的几何：这个词占缓存的哪一格。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_attention_cache_params {
    /**
     * @brief [en] Number of query heads; cross-checked against the query's first axis.
     * @brief [zh] 查询头的个数；与查询的首轴核对。
     */
    uint32_t heads;
    /**
     * @brief [en] Slot the new key and value are written to, and the last slot attended to.
     * @brief [zh] 新的键与值写入的槽位，也是被注意到的最后一个槽位。
     */
    uint32_t position;
    /**
     * @brief [en] Multiplier applied to the scores before the softmax, normally `1/sqrt(dim)`.
     * @brief [zh] softmax 之前乘在分数上的系数，通常是 `1/sqrt(dim)`。
     */
    float scale;
} infr_attention_cache_params;

/**
 * @brief [en] One decode step: append the new key and value to the cache, then attend over it.
 * @brief [zh] 一步解码：把新的键与值追加进缓存，然后在缓存上做一次注意力。
 * @param query [en] `[heads, 1, dim]`, the new token's query; all six tensors must share fp32,
 *              fp16 or int8 dtype. For int8 the cache must share the new key/value mapping.
 * @param query [zh] `[heads, 1, dim]`，新词的查询；六个张量必须同为 fp32、fp16 或 int8。int8 时
 *              缓存必须与新键/值共用一份量化映射。
 * @param key [en] `[kv_heads, 1, dim]`, the new token's key.
 * @param key [zh] `[kv_heads, 1, dim]`，新词的键。
 * @param value [en] `[kv_heads, 1, dim]`, the new token's value.
 * @param value [zh] `[kv_heads, 1, dim]`，新词的值。
 * @param key_cache [en] `[kv_heads, capacity, dim]`, written in place at `params->position`.
 * @param key_cache [zh] `[kv_heads, capacity, dim]`，在 `params->position` 处原地写入。
 * @param value_cache [en] `[kv_heads, capacity, dim]`, written in place at `params->position`.
 * @param value_cache [zh] `[kv_heads, capacity, dim]`，在 `params->position` 处原地写入。
 * @param params [en] Heads, the slot this token occupies, and the score scale.
 * @param params [zh] 头数、本词占的槽位，以及分数缩放系数。
 * @param output [en] `[heads, 1, dim]`; every element is written.
 * @param output [zh] `[heads, 1, dim]`；每个元素都会被写。
 * @param workspace [en] Scratch source; needs `capacity + dim` floats for fp32 or
 *               `capacity + 4 * dim` floats for fp16/int8.
 * @param workspace [zh] 临时空间来源；fp32 需 `capacity + dim` 个 float，fp16/int8 需
 *               `capacity + 4 * dim` 个 float。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a rank other than 3, an extent
 *         mismatch, a head count that does not divide, or a `position` outside the cache;
 *         INFR_ERR_UNSUPPORTED for mixed or unsupported dtypes, unusable int8 records, or int8
 *         cache records that differ from the new key/value; INFR_ERR_BUFFER_TOO_SMALL when the
 *         workspace is short; INFR_ERR_NOT_IMPLEMENTED when a required kernel is missing.
 * @note [en] fp16 is storage/IO only: cache appends copy raw binary16 bits, rows are widened to f32
 *            for the registered cells, and the weighted result rounds once with
 *            `infr_f16_from_f32`. int8 appends raw bytes under a matching mapping, dequantises rows
 *            and quantises the result once with `round + zero_point`.
 * @note [zh] fp16 仅作存储/IO：缓存追加复制原始 binary16 位，行扩成 f32 交给已注册的格，加权
 *            结果最后用 `infr_f16_from_f32` 舍入一次。int8 在映射一致时拷贝原始字节，反量化行并
 *            对结果做一次 `round + zero_point`。
 * @note [en] Appending and attending are **one** call on purpose. A decoder that appends in one step and
 *            attends in another has two places to get the slot index wrong, and a wrong slot produces a
 *            model that runs, answers, and is subtly worse. Here the index is read once.
 * @note [zh] 追加与注意力**合成一次**调用是有意的。把追加和注意力拆成两步的解码器，有两处会把槽位
 *            写错；而写错的槽位产出一个能跑、能答、只是悄悄变差的模型。这里那个下标只被读一次。
 * @note [en] The read range is `0..position` inclusive, so the token attends to itself -- that is what a
 *            decoder's causal mask means at `tq = 1`. The cache slots above `position` are untouched and
 *            never read, so a shorter sequence after a longer one is impossible to express by accident.
 * @note [zh] 读取范围是闭区间 `0..position`，于是本词也能看到自己——这正是 `tq = 1` 时因果掩码的含义。
 *            `position` 以上的槽位既不写也不读，所以"先跑长序列再跑短序列"这种事不可能被误表达。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_attention_cache_f32(const infr_tensor *query, const infr_tensor *key, const infr_tensor *value,
                                     infr_tensor *key_cache, infr_tensor *value_cache,
                                     const infr_attention_cache_params *params, infr_tensor *output,
                                     infr_workspace *workspace);

/**
 * @ingroup group_runtime
 * @brief [en] How many rows an embedding lookup gathers.
 * @brief [zh] 一次嵌入查表取多少行。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_embedding_params {
    /**
     * @brief [en] Number of indices; cross-checked against the output's first axis.
     * @brief [zh] 下标的个数；与输出的首轴核对。
     */
    uint32_t tokens;
} infr_embedding_params;

/**
 * @brief [en] Row gather: `output[i] = table[indices[i]]`, one `copy` per token.
 * @brief [zh] 行收集：`output[i] = table[indices[i]]`，每个词一次 `copy`。
 * @param table [en] fp32/fp16/int8 `[vocab, dim]`; the rows that can be named. For int8 the
 *             table's quantisation mapping must equal the output's.
 * @param table [zh] fp32/fp16/int8 `[vocab, dim]`；可以被点名的行。int8 时表的量化映射必须
 *            与输出相同。
 * @param indices [en] `params->tokens` int32 values, each in `[0, vocab)`.
 * @param indices [zh] `params->tokens` 个 int32 值，每个都在 `[0, vocab)` 内。
 * @param params [en] How many indices to read.
 * @param params [zh] 读几个下标。
 * @param output [en] `[tokens, dim]` with the table dtype; every element is written.
 * @param output [zh] 与表同 dtype 的 `[tokens, dim]`；每个元素都会被写。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a shape that is not
 *         `[vocab, dim]`-by-`[tokens, dim]`, a negative or out-of-range index, or a count that
 *         disagrees; INFR_ERR_UNSUPPORTED for mixed or other table dtypes, or int8 with a
 *         different quantisation mapping; INFR_ERR_NOT_IMPLEMENTED when the `copy` cell is
 *         missing.
 * @note [en] There is no arithmetic here, which is the point: an embedding lookup is a row copy, and
 *            writing it as a matrix product against a one-hot row would do `vocab` multiplies to
 *            produce a copy. The indices are **checked**, because an out-of-range index is the one
 *            way a caller can make this operator read outside its table.
 * @note [zh] 这里没有算术，而这就是重点：嵌入查表就是复制一行，把它写成对着 one-hot 行的矩阵乘，
 *            会用 `vocab` 次乘法去产生一次复制。下标是**检查过**的，因为越界下标是调用方让本算子
 *            读到表外去的唯一办法。
 * @note [en] No workspace: nothing is accumulated, so there is nothing to accumulate into.
 * @note [zh] 没有临时空间：没有任何东西被累加，也就没有地方需要累加。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_embedding_f32(const infr_tensor *table, const int32_t *indices, const infr_embedding_params *params,
                               infr_tensor *output);

/**
 * @ingroup group_runtime
 * @brief [en] Shape `[tokens, dim]` an embedding lookup writes.
 * @brief [zh] 一次嵌入查表写出的 `[tokens, dim]`。
 * @param table [en] `[vocab, dim]` table shape; must not be NULL.
 * @param table [zh] `[vocab, dim]` 表形状；不得为 NULL。
 * @param params [en] How many rows to gather.
 * @param params [zh] 取多少行。
 * @param out_shape [en] Receives a rank-2 shape.
 * @param out_shape [zh] 接收一个 2 维形状。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for a null argument, a table that is not rank 2, or a
 *         zero token or dimension count.
 * @return INFR_OK；空参数、不是 2 维的表、或为零的 token/维度数时返回 INFR_ERR_INVALID_ARGUMENT。
 * @note [en] The argument is a shape rather than a tensor, as in `infr_slice_output_shape`: the rule
 *            reads nothing else, so requiring a buffer would make every caller build a view onto
 *            nothing to answer a question about geometry.
 * @note [zh] 参数是形状而不是张量，与 `infr_slice_output_shape` 相同：这条规则别的不读，要求一个缓冲
 *            只会让每个调用方为了回答几何问题而造一个指向虚无的视图。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_embedding_output_shape(const infr_shape *table, const infr_embedding_params *params,
                                        infr_shape *out_shape);


/**
 * @ingroup group_runtime
 * @brief [en] Geometry and thresholds of a greedy non-maximum suppression.
 * @brief [zh] 贪心非极大值抑制的几何与阈值。
 * @note [en] `max_output_size` is the **shape** of the answer, not a suggestion: a blob's slots are
 *            static, so the number of boxes a graph may keep has to be a property of the graph. This
 *            is how TFLite solves the same problem, and it is why the output is a fixed-size index
 *            slot padded with `0` plus a count rather than a variable-length list.
 * @note [zh] `max_output_size` 是答案的**形状**而不是建议：blob 的槽是静态的，所以一张图最多能留下
 *            多少个框必须是图的属性。TFLite 解决同一个问题用的是同一个办法，也正是输出要做成"定长下标
 *            槽（未用填 `0`）+ 一个计数"而不是变长列表的原因。
 * @note [en] **`0` and not `-1`, and that was measured rather than chosen**. The padding
 *            is TFLite's: `NON_MAX_SUPPRESSION_V4` with `pad_to_max_output_size` fills the tail
 *            with zero, and a model written against it may feed that slot straight into a `Gather`
 *            -- so a `-1` here would be a nicer sentinel and a wrong port. `selected_count` is what
 *            says where the real indices end, and it is the only thing that does.
 * @note [zh] **填 `0` 而不是 `-1`，而且是量出来的、不是选的**。这是 TFLite 的填充值：带
 *            `pad_to_max_output_size` 的 `NON_MAX_SUPPRESSION_V4` 把尾巴填成零，而照它写的模型可能
 *            把这个槽直接喂给 `Gather`——所以在这里填 `-1` 是一个更漂亮的哨兵值和一个错误的移植。
 *            "真下标到哪儿为止"由 `selected_count` 说，也只有它说。
 * @since 0.1.0
 * @exporter
 */
typedef struct infr_nms_params {
    /**
     * @brief [en] Upper bound on kept boxes; the output slot holds this many indices, `0` beyond
     *            the count (TFLite's padding value see the note above).
     * @brief [zh] 保留框数的上限；输出槽就装这么多个下标，计数之后填 `0`（TFLite 的填充值，见上面
     *            的注释）。
     */
    uint32_t max_output_size;
    /**
     * @brief [en] IoU above which a lower-scoring box is suppressed. Strictly greater suppresses,
     *            so `1.0` suppresses nothing that is not a duplicate.
     * @brief [zh] 高于该 IoU 的低分框被抑制。**严格大于**才抑制，于是 `1.0` 除了完全重合之外什么都不
     *            抑制。
     */
    float iou_threshold;
    /**
     * @brief [en] Boxes scoring below this are dropped before any comparison; a zero keeps all of
     *            them, including negatives.
     * @brief [zh] 分数低于该值的框在任何比较之前就被丢掉；取零则全部保留，包括负分。
     */
    float score_threshold;
} infr_nms_params;

/**
 * @brief [en] Greedy non-maximum suppression over `[boxes, 4]` and `[boxes]`.
 * @brief [zh] 在 `[boxes, 4]` 与 `[boxes]` 上的贪心非极大值抑制。
 * @param boxes [en] fp32 `[count, 4]`, corners in TFLite's order: `[y1, x1, y2, x2]`. A box whose
 *              `y2 < y1` or `x2 < x1` contributes zero area.
 * @param boxes [zh] fp32 `[count, 4]`，角点按 TFLite 的顺序：`[y1, x1, y2, x2]`。`y2 < y1` 或
 *              `x2 < x1` 的框面积按零算。
 * @param scores [en] fp32 `[count]`; the greedy order is by this, ties broken by **lower index**.
 * @param scores [zh] fp32 `[count]`；贪心顺序按它，同分时**下标小的优先**。
 * @param params [en] Thresholds and the output bound; must not be NULL.
 * @param params [zh] 阈值与输出上界；不得为 NULL。
 * @param selected [en] Receives `max_output_size` indices in selection order, then `0`. Written in
 *                 full on every success, so a caller never reads a stale tail.
 * @param selected [zh] 收到 `max_output_size` 个下标（按选中顺序），其后是 `0`。成功时**整块**
 *                 都会写，调用方不会读到上一轮的尾巴。
 * @param selected_count [en] Receives how many of those indices are real.
 * @param selected_count [zh] 收到其中有多少个是真下标。
 * @param workspace [en] Scratch source; must hold `3 * count` floats (the order, and the sort's
 *             two temporaries).
 * @param workspace [zh] 临时空间来源；需能放下 `count * 3` 个 float（顺序表与排序用的两块临时区）。
 * @return INFR_OK; INFR_ERR_INVALID_ARGUMENT for NULL arguments, a box tensor that is not
 *         `[count, 4]`, a score tensor whose length disagrees, or a zero `max_output_size`;
 *         INFR_ERR_UNSUPPORTED for a non-fp32 tensor; INFR_ERR_BUFFER_TOO_SMALL when the
 *         workspace is short.
 * @note [en] The output is a sequence of **integers**, so its judge is equality, not a tolerance:
 *            one wrong index is a wrong answer and there is no rounding to hide behind. That is
 *            also why the fixture carries a hand-checkable box set rather than random ones.
 * @note [zh] 输出是一串**整数**，所以它的判据是相等而不是容差：错一个下标就是错答案，没有舍入可以
 *            躲。这也是夹具用一组能手算的框、而不是随机框的原因。
 * @note [en] Ties: two boxes with the same score are taken in index order, which keeps the result
 *            a function of the input rather than of the sort's stability. The suppression is
 *            "strictly greater than `iou_threshold`", so a pair that touches exactly at the
 *            threshold survives -- a threshold of `1.0` therefore suppresses only exact duplicates.
 * @note [zh] 同分：同分的两个框按下标顺序取，于是结果由输入决定、而不是由排序是否稳定决定。抑制条件
 *            是**严格大于** `iou_threshold`，所以恰好落在阈值上的两个框都会留下——阈值为 `1.0` 时只有
 *            完全重合才会被抑制。
 * @since 0.1.0
 * @exporter
 */
infr_status infr_nms_f32(const infr_tensor *boxes, const infr_tensor *scores, const infr_nms_params *params,
                         int32_t *selected, uint32_t *selected_count, infr_workspace *workspace);

#ifdef __cplusplus
}
#endif
