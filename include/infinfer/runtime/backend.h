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
 * @param in_h [en] Input height. @param in_h [zh] 输入高度。
 * @param in_w [en] Input width. @param in_w [zh] 输入宽度。
 * @param in_c [en] Input channels. @param in_c [zh] 输入通道数。
 * @param out_c [en] Output channels. @param out_c [zh] 输出通道数。
 * @param kernel_h [en] Kernel height. @param kernel_h [zh] 卷积核高度。
 * @param kernel_w [en] Kernel width. @param kernel_w [zh] 卷积核宽度。
 * @param groups [en] Group count; 1 or `in_c` today. @param groups [zh] 分组数；目前只收 1 或 `in_c`。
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

#ifdef __cplusplus
}
#endif
