// Conan::ImportStart
#pragma once
#include <stdint.h>

#include <infinfer/kernel/kernel.h>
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
 * @since 0.1.0
 */

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief [en] 1 when this build carries a vendor backend, 0 otherwise.
 * @brief [zh] 本次构建带有厂商后端时返回 1，否则 0。
 * @since 0.1.0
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
    /** @brief [en] Group count: 1 for a dense convolution, `in_c` for a depthwise one. @brief [zh]
   * 分组数：1 是稠密卷积，`in_c` 是深卷积。 */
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
 * @return [zh] 调用方必须交出的字节数；没有编入后端、或分组数是本后端不实现的形态时返回 0。
 * @note [en] The per-channel multiplier and shift tables live in the same
 * buffer, so the caller allocates once and the backend never allocates at all
 * -- the reason this is a size query rather than a `malloc` behind the caller's
 * back.
 * @note [zh]
 * 每通道的乘子与移位表也放在同一块缓冲里，于是调用方只分配一次，后端自己完全不分配——
 *            这就是"先问大小"而不是背着调用方 `malloc` 的理由。
 * @since 0.1.0
 */
uint32_t infr_backend_conv2d_i8_scratch_bytes(uint32_t in_h, uint32_t in_w, uint32_t in_c, uint32_t out_c,
                                              uint32_t kernel_h, uint32_t kernel_w, uint32_t groups);

/**
 * @brief [en] Run one whole int8 convolution on the vendor backend.
 * @brief [zh] 在厂商后端上跑一整次 int8 卷积。
 * @param args [en] Everything the call needs; see the struct for the units.
 * @param args [zh] 这次调用需要的一切；单位见结构体。
 * @return INFR_OK on success; INFR_ERR_INVALID_ARGUMENT for a NULL argument, a
 * group count the backend does not implement, or a scratch buffer that is too small;
 * INFR_ERR_NOT_IMPLEMENTED when no backend is compiled in.
 * @note [en] A depthwise convolution is served by the same entry point rather than by a second
 * one, because the runtime already spells it as a convolution with `groups == in_c`: asking the
 * caller to decide which vendor function to call would move a backend detail into every call site,
 * and the two vendor bodies disagree about filter layout (`[out_c][kh][kw][1]` against
 * `[1][kh][kw][C]`), which is exactly the kind of thing a seam should own.
 * @note [zh] 深卷积用同一个入口而不是第二个入口，因为运行时本来就是把它写成 `groups == in_c`
 * 的卷积：让调用方决定该调哪个厂商函数，等于把后端细节推到每个调用点；而两个厂商体对滤波
 * 布局的要求相反（`[out_c][kh][kw][1]` 对 `[1][kh][kw][C]`），这正是接缝该负责的事。
 * @since 0.1.0
 */
infr_status infr_backend_conv2d_i8(const infr_backend_conv2d_i8_args *args);

/**
 * @brief [en] The arguments of one int8 fully-connected layer.
 * @brief [zh] 一次 int8 全连接的实参。
 * @note [en] One call covers a whole row: `out_c` outputs from `terms` inputs. That is precisely why
 * this cannot be an `fc` kernel row -- the kernel contract is one dot product and carries neither
 * `terms` nor `out_c` (G-389). The filter is `[out_c][terms]` row-major, which is the same layout the
 * reference keeps, so unlike the depthwise case nothing has to be restated.
 * @note [zh] 一次调用覆盖一整行：`terms` 个输入得到 `out_c` 个输出。这正是它做不成 `fc` 内核行的
 * 原因——内核契约是一次点积，既不带 `terms` 也不带 `out_c`（G-389）。滤波是 `[out_c][terms]`
 * 行主序，与参考保持一致，所以与深卷积不同，这里没有需要重述的东西。
 * @note [en] The requantisation arrives as the resolved q31 pair rather than as scales: the graph has
 * already turned the ratio into that pair once, and a second derivation here would be a second
 * opinion about rounding.
 * @note [zh] 再量化以**已解析的 q31 对**传入，而不是尺度：图层已经把那比值算成这对数一次，这里再推
 * 一次就是对舍入的第二个意见。
 * @since 0.1.0
 */
typedef struct infr_backend_fc_i8_args {
    /** @brief [en] One row of `terms` inputs. @brief [zh] 一行 `terms` 个输入。 */
    const int8_t *input;
    /** @brief [en] `[out_c][terms]`, row-major. @brief [zh] `[out_c][terms]`，行主序。 */
    const int8_t *filter;
    /** @brief [en] Optional bias, `out_c` values. @brief [zh] 可选偏置，`out_c` 个值。 */
    const int32_t *bias;
    /** @brief [en] `out_c` outputs. @brief [zh] `out_c` 个输出。 */
    int8_t *output;
    /** @brief [en] Reduction length. @brief [zh] 归约长度。 */
    uint32_t terms;
    /** @brief [en] Output channels. @brief [zh] 输出通道数。 */
    uint32_t out_c;
    /** @brief [en] Q0.31 multiplier of the requantisation. @brief [zh] 再量化的 Q0.31 乘子。 */
    int32_t multiplier_q31;
    /** @brief [en] Its shift. @brief [zh] 对应的移位量。 */
    int32_t shift;
    /** @brief [en] Output zero point. @brief [zh] 输出零点。 */
    int32_t output_zero_point;
    /** @brief [en] Scratch from `infr_backend_fc_i8_scratch_bytes`, or NULL when that returned 0.
     * @brief [zh] 来自 `infr_backend_fc_i8_scratch_bytes` 的临时缓冲；它返回 0 时为 NULL。 */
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
 * @return [en] Bytes the caller must hand over, or 0 when neither scratch nor a backend is present.
 * @return [zh] 调用方必须交出的字节数；既不需要缓冲、也没有编入后端时返回 0。
 * @since 0.1.0
 */
uint32_t infr_backend_fc_i8_scratch_bytes(uint32_t terms, uint32_t out_c);

/**
 * @brief [en] Run one int8 fully-connected row on the vendor backend.
 * @brief [zh] 在厂商后端上跑一行 int8 全连接。
 * @param args [en] Everything the call needs.
 * @param args [zh] 这次调用需要的一切。
 * @return INFR_OK on success; INFR_ERR_INVALID_ARGUMENT for a NULL argument, a zero length, or a
 * multiplier of zero (the "portable form only" record this seam cannot use);
 * INFR_ERR_NOT_IMPLEMENTED when no backend is compiled in.
 * @note [en] The input is **not** centred here. `infr_scalar_fc_i8` accumulates `x * w` with no
 * zero-point correction -- centring is the graph layer's job -- while the vendor call applies its
 * own `input_offset` internally, so this seam passes zero. Measured: handing the zero point over
 * made every channel differ by full scale (G-388).
 * @note [zh] 这里的输入**不做定心**。`infr_scalar_fc_i8` 累加 `x * w` 时不做零点修正——定心是图层的
 * 活——而厂商调用在内部应用自己的 `input_offset`，所以本接缝传 0。实测：把零点交出去会让每个通道
 * 差满量程（G-388）。
 * @since 0.1.0
 */
infr_status infr_backend_fc_i8(const infr_backend_fc_i8_args *args);

/**
 * @brief [en] One float convolution, described the way a shape-driven library needs it.
 * @brief [zh] 一次 float 卷积，按带形状的库需要的方式描述。
 * @note [en] Same reason as the int8 struct: this is the boundary where the shape-free kernel
 * contract stops applying, so every field is explicit. There is no scratch and no size query here
 * on purpose -- a float backend that wants packing buffers owns them itself, and a caller that must
 * first ask "how many bytes" would have to know which vendor answered. The seam is try-then-fall-
 * back: `INFR_ERR_NOT_IMPLEMENTED` is the normal answer in a build without a backend, and the
 * composed layer keeps its scalar path.
 * @note [zh] 与 int8 那个结构体同一个理由：这是无形状内核契约失效的边界，所以每个字段都显式给出。
 * 这里**刻意没有**临时缓冲、也没有尺寸查询——需要打包缓冲的浮点后端自己拥有它们，而"先问多少字节"
 * 会逼调用方知道是哪个厂商在回答。接缝是"先试再落回"：没有后端的构建里 `INFR_ERR_NOT_IMPLEMENTED`
 * 就是正常答案，组合层保留自己的标量路径。
 * @since 0.1.0
 */
typedef struct infr_backend_conv2d_f32_args {
    /**
   * @brief [en] Input activations, NHWC, `in_h * in_w * in_c` floats.
   * @brief [zh] 输入激活，NHWC，`in_h * in_w * in_c` 个 float。
   */
    const float *input;
    /**
   * @brief [en] Filter weights, OHWI, `out_c * kernel_h * kernel_w * in_c / groups` floats.
   * @brief [zh] 滤波权重，OHWI，`out_c * kernel_h * kernel_w * in_c / groups` 个 float。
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
    /** @brief [en] Padding on every side of the rows. @brief [zh] 行方向四边共用的填充量。 */
    uint32_t pad_h;
    /** @brief [en] Padding on every side of the columns. @brief [zh] 列方向四边共用的填充量。 */
    uint32_t pad_w;
    /** @brief [en] 1 for a dense convolution, `in_c` for a depthwise one. @brief [zh] 稠密卷积为 1，深卷积为 `in_c`。 */
    uint32_t groups;
} infr_backend_conv2d_f32_args;

/**
 * @brief [en] Run one float convolution on the vendor backend, or say there is none.
 * @brief [zh] 在厂商后端上跑一次 float 卷积，或者说清楚没有后端。
 * @param args [en] Everything the call needs.
 * @param args [zh] 这次调用需要的一切。
 * @return INFR_OK on success; INFR_ERR_INVALID_ARGUMENT for a NULL argument or a zero dimension;
 * INFR_ERR_NOT_IMPLEMENTED when no backend is compiled in; INFR_ERR_UNSUPPORTED for a geometry the
 * backend declines, so the caller falls back instead of approximating.
 * @note [en] Depthwise goes through the same entry: `groups == in_c` is a depthwise convolution,
 * and a vendor that models groups natively needs no special case. The reference filter layout is
 * OHWI in both forms, which is what the vendor wants too -- unlike the int8 depthwise path, no
 * relayout happens here.
 * @note [zh] 深卷积走同一个入口：`groups == in_c` 就是深卷积，原生支持分组的厂商不需要特例。
 * 两种形式的参考权重布局都是 OHWI，也正是厂商要的布局——与 int8 的深卷积路径不同，这里不做重排。
 * @since 0.1.0
 */
infr_status infr_backend_conv2d_f32(const infr_backend_conv2d_f32_args *args);

/**
 * @brief [en] 1 when this build carries a float convolution backend, 0 otherwise.
 * @brief [zh] 本次构建带有 float 卷积后端时返回 1，否则 0。
 * @return [en] 1 or 0; it answers for the convolution capability only, not for the whole vendor
 * tier.
 * @return [zh] 1 或 0；它只回答卷积这条能力，不代表整个厂商档。
 * @note [en] `infr_backend_present()` answers for one vendor library, so a build can carry a float
 * convolution backend and still report "no backend" there. Callers that pin **which internal path**
 * runs -- the dispatch counters do -- need this narrower question, otherwise their expectations are
 * a statement about the build configuration rather than about the code.
 * @note [zh] `infr_backend_present()` 回答的是某一家厂商库，因此一次构建完全可以带着 float 卷积后端、
 * 在那里仍然报"没有后端"。那些钉住"内部哪条路径在跑"的调用方（派发计数器就是）需要这个更窄的问题，
 * 否则它们的断言陈述的是构建配置，而不是代码。
 * @since 0.1.0
 */
int infr_backend_conv2d_f32_present(void);

#ifdef __cplusplus
}
#endif
