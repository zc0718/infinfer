// Conan::ImportStart
#include <infinfer/runtime/backend.h>

#if defined(INFR_WITH_XNNPACK)
#include <math.h>

#include <xnnpack.h>
#endif
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] The XNNPACK backend's float convolution capability: dense and depthwise through one
 * shape-driven entry point.
 * @brief [zh] XNNPACK 后端的 float 卷积能力：稠密与深卷积共用一个带形状的入口。
 * @note [en] A separate translation unit from `xnnpack.c` for the same reason the CMSIS-NN int8
 * bodies are separate from its marker: these bodies call vendor functions and therefore need the
 * vendor's declarations, while the marker needs none -- which is what lets the vendor gate prove
 * "the option switches the backend on" on a machine without the package (V2), and then compile this
 * unit against the real headers wherever they exist (V4).
 * @note [zh] 与 `xnnpack.c` 分开的翻译单元，理由和 CMSIS-NN 的 int8 主体与标记分开一样：这些主体
 * 会调厂商函数、因此需要厂商声明，而标记一条都不需要——于是厂商门禁能在没有那个包的机器上证明
 * "选项把后端打开了"（V2），再在有头文件的地方对着真声明编译本单元（V4）。
 * @since 0.1.0
 */

#if defined(INFR_WITH_XNNPACK)

infr_status infr_backend_conv2d_f32(const infr_backend_conv2d_f32_args *args) {
    if (args == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (args->in_h == 0U || args->in_w == 0U || args->in_c == 0U || args->out_h == 0U || args->out_w == 0U ||
        args->out_c == 0U || args->kernel_h == 0U || args->kernel_w == 0U || args->groups == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (args->input == NULL || args->filter == NULL || args->output == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* Groups must divide both channel counts, otherwise there is no group geometry to describe and
     * the caller should keep its own path rather than be handed a wrong one.
     *
     * 分组必须整除两个通道数，否则没有可描述的分组几何；这时应当让调用方走自己的路径，而不是给它
     * 一个错的。 */
    if ((args->in_c % args->groups) != 0U || (args->out_c % args->groups) != 0U) {
        return INFR_ERR_UNSUPPORTED;
    }

    xnn_operator_t op = NULL;
    /* No code cache and no weights cache in this first cut. A weights cache would have to be keyed on
     * the caller's filter pointer, and a caller is free to rewrite those bytes between calls -- a
     * cache that cannot tell the difference returns stale numbers, which is a correctness risk in
     * exchange for a speed-up nobody has measured yet. S3.5 measures the ratio first.
     *
     * 第一版不带代码缓存、也不带权重缓存。权重缓存只能以调用方的 filter 指针为键，而调用方随时可以
     * 改写那批字节——分不出差别的缓存会返回过期数字，用一个还没人量过的提速去换正确性风险，不划算。
     * 先让 S3.5 把比值量出来。 */
    enum xnn_status status = xnn_create_convolution2d_nhwc_f32(
        args->pad_h, args->pad_w, args->pad_h, args->pad_w, args->kernel_h, args->kernel_w, args->stride_h,
        args->stride_w, /* dilation */ 1U, 1U, args->groups, (size_t)(args->in_c / args->groups),
        (size_t)(args->out_c / args->groups), (size_t)args->in_c, (size_t)args->out_c, args->filter, args->bias,
        -INFINITY, INFINITY, /* flags */ 0U,
        /* code cache */ NULL, /* weights cache */ NULL, &op);
    if (status != xnn_status_success) {
        return INFR_ERR_UNSUPPORTED;
    }

    /* A NULL workspace lets XNNPACK own whatever scratch the operator needs. The single-threaded
     * path is deliberate for now: thread ownership is S3.6, and a threadpool created here would be a
     * second pool next to the caller's.
     *
     * workspace 传 NULL，让 XNNPACK 自己拥有算子需要的临时缓冲。这里刻意单线程：线程归属是 S3.6
     * 的事，在这里建一个线程池会变成调用方线程池旁边的第二个池。 */
    status = xnn_setup_convolution2d_nhwc_f32(op, NULL, args->input, args->output);
    if (status == xnn_status_success) {
        status = xnn_run_operator(op, NULL);
    }
    const infr_status result = status == xnn_status_success ? INFR_OK : INFR_ERR_UNSUPPORTED;
    (void)xnn_delete_operator(op);
    return result;
}

#else

/* Without the package the capability reports "not implemented" instead of vanishing: the composed
 * layer calls it unconditionally and a missing symbol is a link error, not a fallback. The symbol
 * carries no `infr_xnnpack` prefix, so V1's "the option is off and the prefix is gone" check stays
 * meaningful.
 *
 * 没有包时能力报"未实现"而不是消失：组合层无条件调用它，缺符号是链接错误，不是回落。这个符号不带
 * `infr_xnnpack` 前缀，所以 V1 那句"选项关掉、前缀不见了"仍然有意义。 */
infr_status infr_backend_conv2d_f32(const infr_backend_conv2d_f32_args *args) {
    (void)args;
    return INFR_ERR_NOT_IMPLEMENTED;
}

#endif
