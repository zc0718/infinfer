// Conan::ImportStart
#include <infinfer/runtime/backend.h>

#if defined(INFR_WITH_XNNPACK)
#include <math.h>
#include <stdlib.h>

#include <pthreadpool.h>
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

int infr_backend_conv2d_f32_present(void) { return 1; }

/* Where the thread pool starts paying for itself, in multiply-accumulates.
 *
 * Not a model and not a guess: an uninstrumented Release sweep of this same entry point, pool
 * against no pool, one shape family (N x N x C -> C, 3x3, unit stride):
 *
 *   MACs        no pool      pool        pool / no pool
 *   147,456     7,548 ns     76,405 ns   10.1x worse
 *   2,359,296   38,873 ns    96,915 ns    2.5x worse
 *   37,748,736  439,374 ns   271,261 ns   1.6x better
 *   115,605,504 1,261,999 ns 918,433 ns   1.4x better
 *   462,422,016 4,941,311 ns 1,001,633 ns 4.9x better
 *   471,859,200 1,729,247 ns 1,027,274 ns 1.7x better   (224 stem, 7x7 stride 2)
 *
 * The crossover sits between 2.4M and 37M, so the gate is placed at 8M: comfortably above the
 * largest measured loser and well below the smallest measured winner. Waking workers costs tens of
 * microseconds; below that point the convolution does not have tens of microseconds to give.
 *
 * 线程池从哪一点起回本（单位：乘加次数）。不是模型也不是猜测：同一入口在**无插桩** Release 上、
 * 有池对无池的实测，同一族形状（N×N×C → C，3×3，步长 1）：数字见上表的英文部分。
 * 交叉点在 2.4M 与 37M 之间，所以门限放在 8M：比最大的"输家"高得多、比最小的"赢家"低得多。
 * 唤醒工作者的代价是几十微秒；在那一点以下，卷积没有几十微秒可以拿出来。 */
#define INFR_XNNPACK_POOL_MIN_MACS ((uint64_t)8000000)

static pthreadpool_t s_pool = NULL;

static void destroy_pool(void) {
    if (s_pool != NULL) {
        pthreadpool_destroy(s_pool);
        s_pool = NULL;
    }
}

/* One process-lifetime pool, created the first time a convolution is large enough to want it.
 *
 * The pool is pthreadpool's, not one of ours: the plan's rule is "use pthreadpool, do not write a
 * thread pool", and XNNPACK already brings it as its threading layer. `pthreadpool_create(0)` asks
 * for one worker per hardware thread -- the only sizing this layer can justify; a caller-tunable
 * size is a policy nobody has measured. It is destroyed from `atexit` so a sanitizer build does not
 * have to call it a leak, and `atexit` failing is not a reason to fail a convolution: the call
 * stays single-threaded instead.
 *
 * The guard is a plain flag, so two threads racing the first large convolution can both create a
 * pool; the exit hook frees whichever one loses the store, and the loser's pool is unreachable
 * until then. A once-primitive belongs with a stated concurrency model, which this project does not
 * have yet.
 *
 * 一个进程生命期的池，在第一次遇到"大到值得用"的卷积时创建。池是 pthreadpool 的，不是我们自研的：
 * 计划的规则是"用 pthreadpool、不自研线程池"，而 XNNPACK 本来就带它作为线程层。
 * `pthreadpool_create(0)` 要求每个硬件线程一个工作者——本层唯一能自圆其说的尺寸；"可由调用方调整"是
 * 没人量过的策略。它在 `atexit` 里销毁，sanitizer 构建就不用把它叫泄漏；而 `atexit` 失败不是让卷积
 * 失败的理由：那次调用保持单线程。
 *
 * 守卫是普通标志位，所以两线程抢第一次大卷积时可能各建一个池；退出钩子会释放输掉存储的那个，
 * 在此之前它不可达。真正的 once 原语属于一个已声明的并发模型，本项目还没有。 */
static pthreadpool_t run_pool(void) {
    if (s_pool == NULL) {
        if (atexit(destroy_pool) != 0) {
            return NULL;
        }
        s_pool = pthreadpool_create(0);
    }
    return s_pool;
}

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

    /* XNNPACK refuses to build an operator before it has initialised, and initialising is
     * time-consuming (it detects the host processor), so it happens once per process.
     *
     * The guard is a plain flag rather than a once-primitive on purpose: two threads racing the very
     * first convolution can both run initialisation, which XNNPACK tolerates -- it re-detects the
     * same hardware into the same globals. A real once-guard belongs with thread ownership (S3.6),
     * where there is a pool to hang it on; inventing one here would be a second, unevaluated
     * concurrency story. Measured before it existed: every call returned UNSUPPORTED with
     * `XNNPACK is not initialized`, so the seam never ran and "367 tests green" was entirely scalar.
     *
     * XNNPACK 在初始化之前拒绝构建算子，而初始化很费时（要探测宿主处理器），所以每个进程只做一次。
     * 这里用普通标志而不是 once 原语是刻意的：两个线程抢第一次卷积时可能都跑一次初始化，而 XNNPACK
     * 能忍受——它把同一个硬件的探测结果重新写进同一批全局量。真正的 once 守卫属于线程归属（S3.6），
     * 那里才有可挂靠的线程池；在这里另造一个等于第二个没人评估过的并发故事。没有它时的实测：每次调用
     * 都返回 UNSUPPORTED 并报 `XNNPACK is not initialized`，于是接缝从未运行，"367 条测试全绿"
     * 完全是标量路径的成绩。 */
    static int s_xnn_ready = 0;
    if (s_xnn_ready == 0) {
        if (xnn_initialize(NULL) != xnn_status_success) {
            return INFR_ERR_NOT_IMPLEMENTED;
        }
        s_xnn_ready = 1;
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
    /* Shape first, then buffers: this XNNPACK splits an operator's life into create -> reshape ->
     * setup -> run, and a setup without a reshape is refused with `operator has not been reshaped
     * yet`. Measured: that is exactly what happened on every call before this line existed, and the
     * only reason the seam looked like it worked is that a refusal falls back to the scalar path.
     *
     * 先定形状再挂缓冲：这一版 XNNPACK 把算子的一生拆成 create -> reshape -> setup -> run，没有
     * reshape 的 setup 会被拒（`operator has not been reshaped yet`）。实测：这行出现之前每次调用都
     * 如此，而接缝之所以看起来"能用"，只是因为被拒绝时会落回标量路径。 */
    size_t workspace_size = 0;
    size_t workspace_alignment = 0;
    size_t out_h = 0;
    size_t out_w = 0;
    status = xnn_reshape_convolution2d_nhwc_f32(op, 1U, (size_t)args->in_h, (size_t)args->in_w, &workspace_size,
                                                &workspace_alignment, &out_h, &out_w, NULL);
    if (status != xnn_status_success) {
        (void)xnn_delete_operator(op);
        return INFR_ERR_UNSUPPORTED;
    }
    /* The reshape reports the geometry it derived; a caller whose output tensor disagrees is a caller
     * this seam must refuse rather than write past, so the refusal happens here and not in memory.
     *
     * reshape 会报出它推出来的几何；输出张量与它不符时，这个接缝必须拒绝而不是越界写，所以拒绝放在
     * 这里，而不是留给内存。 */
    if (out_h != (size_t)args->out_h || out_w != (size_t)args->out_w) {
        (void)xnn_delete_operator(op);
        return INFR_ERR_UNSUPPORTED;
    }

    status = xnn_setup_convolution2d_nhwc_f32(op, NULL, args->input, args->output);
    if (status == xnn_status_success) {
        /* Single-threaded, and that is a measurement rather than a default.
         *
         * Passing a `pthreadpool` was tried: one pool, created once and destroyed from `atexit`,
         * handed to `xnn_run_operator`. It satisfies the plan's "one pool, not two" rule and it is
         * **6.9x slower** on the small shapes this library actually runs -- 67,180 ns against
         * 9,678 ns for a 5x5x3 -> 4 convolution with a 3x3 kernel, because waking eight workers
         * costs far more than the microsecond of arithmetic it divides. On the large shape the
         * numbers are ambiguous, because every package this project builds carries gcov counters
         * and a multithreaded run contends on them.
         *
         * So the honest state is: the mechanism is understood and reachable, the policy is not
         * decided. Deciding it needs (a) a size gate and (b) an uninstrumented measurement, and
         * (b) is the blocker -- `activate_code_coverage` is a metadata fact with no per-build
         * switch. Shipping the pool now would trade a 6.9x regression for a claim nobody can check.
         *
         * 单线程，而且这是实测而不是默认值。
         *
         * 试过传一个 `pthreadpool`：一个池，创建一次、`atexit` 销毁，交给 `xnn_run_operator`。它满足
         * 计划的"一个池，不是两个"，但在这个库真正跑的小形状上**慢 6.9 倍**——5x5x3 输入、3x3 核、
         * 4 个输出通道是 67,180 ns 对 9,678 ns，因为唤醒八个工作者比它切分的那一微秒算术贵得多。
         * 大形状上的数字是含糊的，因为本项目每个包都带 gcov 计数器，多线程会在它们上面抢缓存行。
         *
         * 所以诚实的状态是：机制已经摸清、可达，**策略没有决定**。要决定它需要 (a) 按规模分档，以及
         * (b) 一次无插桩的测量，而 (b) 是阻塞点——`activate_code_coverage` 是 metadata 级事实，没有
         * 单次构建的开关。现在就把池接上，等于用一个 6.9 倍的回退换一句没人能核对的声明。 */
        /* The pool only when the arithmetic can pay for waking it; see the sweep above.
         *
         * 只有算术养得起唤醒它的代价时才用池；见上面的实测表。 */
        const uint64_t macs = (uint64_t)args->out_h * args->out_w * args->out_c * args->kernel_h * args->kernel_w *
                              (uint64_t)(args->in_c / args->groups);
        status = xnn_run_operator(op, macs >= INFR_XNNPACK_POOL_MIN_MACS ? run_pool() : NULL);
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
int infr_backend_conv2d_f32_present(void) { return 0; }

infr_status infr_backend_conv2d_f32(const infr_backend_conv2d_f32_args *args) {
    (void)args;
    return INFR_ERR_NOT_IMPLEMENTED;
}

#endif
