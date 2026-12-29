// Conan::ImportStart
#include <infinfer/runtime/backend.h>

#if defined(INFR_WITH_XNNPACK)
#include <math.h>
#include <stdlib.h>
#include <string.h>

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

/* Two vendor libraries can be compiled in only one at a time, because the int8 convolution seam
 * (`infr_backend_conv2d_i8`) has exactly one owner and neither backend can serve the other's half:
 * CMSIS-NN's int8 bodies are Cortex-M only, XNNPACK's are not available on bare metal. A build
 * that asks for both would silently pick one, so it is refused here with a sentence instead.
 *
 * 两个厂商库只能同时编进来一个：int8 卷积接缝（`infr_backend_conv2d_i8`）只有一个主人，而两个
 * 后端谁也补不了对方那一半——CMSIS-NN 的 int8 主体只在 Cortex-M 上，XNNPACK 在裸机上不可用。
 * 同时要求两者的构建会静默地挑一个，所以这里用一句话拒绝它。 */
#if defined(INFR_WITH_CMSIS_NN) && defined(INFR_WITH_XNNPACK)
#error "with_cmsis_nn and with_xnnpack are mutually exclusive: the int8 convolution seam has one owner"
#endif

#if defined(INFR_WITH_XNNPACK)

/**
 * @brief [en] Implements the public `infr_backend_conv2d_f32_present` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_f32_present` API。
 * @since 0.1.0
 * @attacher
 */
int infr_backend_conv2d_f32_present(void) { return 1; }

/* The threshold used to live here as a macro. It moved to `xnnpack_policy.c` because a decision has
 * to be readable in the build where this unit is compiled out, and the six measured points moved to
 * `.github/project/qa/prep/xnnpack_policy_points.json` because evidence nobody reads is evidence
 * that rots. This file now only asks the question.
 *
 * 门限原先以宏的形式住在这里。它搬到了 `xnnpack_policy.c`：决策必须在**本单元被编掉**的那种构建
 * 里也读得到；六个实测点则搬到了 `.github/project/qa/prep/xnnpack_policy_points.json`：没人读的
 * 证据一定会腐烂。本文件现在只负责问这一句。 */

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
        /* The width comes from the policy unit, not from a literal here: a provisioned blob records
         * the width it measured at, and running the pool at a different width would mean the
         * measured gate belongs to an arrangement this process is not using.
         *
         * 宽度来自策略单元而不是这里的字面量：刷写的 blob 记录了它测量时的宽度，用另一个宽度跑池
         * 等于让"量出来的门限"属于一个本进程并没有在用的排法。 */
        s_pool = pthreadpool_create(infr_backend_conv2d_f32_pool_threads());
    }
    return s_pool;
}

/* XNNPACK refuses to build an operator before it has initialised, and initialising is
 * time-consuming (it detects the host processor), so it happens once per process. Shared by the
 * float and the int8 entry points: two copies of this flag would be two initialisations and two
 * comments that can drift apart.
 *
 * The guard is a plain flag rather than a once-primitive on purpose: two threads racing the very
 * first convolution can both run initialisation, which XNNPACK tolerates -- it re-detects the
 * same hardware into the same globals. A real once-guard belongs with thread ownership (S3.6),
 * where there is a pool to hang it on; inventing one here would be a second, unevaluated
 * concurrency story. Measured before it existed: every call returned UNSUPPORTED with
 * `XNNPACK is not initialized`, so the seam never ran and "367 tests green" was entirely scalar.
 *
 * XNNPACK 在初始化之前拒绝构建算子，而初始化很费时（要探测宿主处理器），所以每个进程只做一次。
 * float 与 int8 两个入口共用它：两份标志就是两次初始化，以及两段会各自漂移的注释。
 *
 * 这里用普通标志而不是 once 原语是刻意的：两个线程抢第一次卷积时可能都跑一次初始化，而 XNNPACK
 * 能忍受——它把同一个硬件的探测结果重新写进同一批全局量。真正的 once 守卫属于线程归属（S3.6），
 * 那里才有可挂靠的线程池；在这里另造一个等于第二个没人评估过的并发故事。没有它时的实测：每次调用
 * 都返回 UNSUPPORTED 并报 `XNNPACK is not initialized`，于是接缝从未运行，"367 条测试全绿"
 * 完全是标量路径的成绩。 */
static infr_status ensure_xnn_ready(void) {
    static int s_xnn_ready = 0;
    if (s_xnn_ready != 0) {
        return INFR_OK;
    }
    if (xnn_initialize(NULL) != xnn_status_success) {
        return INFR_ERR_NOT_IMPLEMENTED;
    }
    s_xnn_ready = 1;
    return INFR_OK;
}

/* Keep one prepared operator per bridge. XNNPACK prices creation into the first call and copies the
 * packed weights into the handle, so a repeated forward with unchanged weights reuses it. The key
 * covers every create-time argument plus the referenced weight/bias/scale bytes: a caller who
 * rewrites a buffer gets a fresh handle instead of stale packed weights. Like the ready and pool
 * guards this is intentionally not a thread-safe singleton; no concurrent backend contract exists.
 *
 * 每座桥保留一个已准备算子。XNNPACK 的创建代价落在第一次调用，且把打包权重复制进句柄，
 * 所以权重未变的重复前向可直接复用。键覆盖 create 看到的每个参数以及所引用的权重/偏置/尺度
 * 字节：调用方改写缓冲会重建句柄，而不会读到过期的打包权重。与就绪和池守卫一样，这里刻意
 * 不是线程安全单例，项目尚无并发后端契约。 */
typedef struct {
    int valid;
    xnn_operator_t op;
    uint64_t key;
} xnn_cached_operator_t;

static xnn_cached_operator_t s_conv_f32_cache;
static xnn_cached_operator_t s_conv_i8_cache;
static xnn_cached_operator_t s_fc_i8_cache;

static uint64_t xnn_hash_bytes(uint64_t hash, const void *data, size_t bytes) {
    const unsigned char *at = (const unsigned char *)data;
    for (size_t index = 0U; index < bytes; ++index) {
        hash ^= (uint64_t)at[index];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static uint64_t xnn_hash_u64(uint64_t hash, uint64_t value) { return xnn_hash_bytes(hash, &value, sizeof(value)); }

static uint64_t xnn_hash_pointer(uint64_t hash, const void *pointer) {
    return xnn_hash_u64(hash, (uint64_t)(uintptr_t)pointer);
}

static uint64_t xnn_hash_f32(uint64_t hash, float value) {
    uint32_t bits = 0U;
    memcpy(&bits, &value, sizeof(bits)); /* DevSkim: ignore DS121708 */
    return xnn_hash_u64(hash, bits);
}

static void destroy_cached_operators(void) {
    if (s_conv_f32_cache.op != NULL) {
        (void)xnn_delete_operator(s_conv_f32_cache.op);
    }
    if (s_conv_i8_cache.op != NULL) {
        (void)xnn_delete_operator(s_conv_i8_cache.op);
    }
    if (s_fc_i8_cache.op != NULL) {
        (void)xnn_delete_operator(s_fc_i8_cache.op);
    }
    s_conv_f32_cache = (xnn_cached_operator_t){0, NULL, 0U};
    s_conv_i8_cache = (xnn_cached_operator_t){0, NULL, 0U};
    s_fc_i8_cache = (xnn_cached_operator_t){0, NULL, 0U};
}

static void register_cache_cleanup(void) {
    static int s_registered = 0;
    if (s_registered == 0) {
        if (atexit(destroy_cached_operators) == 0) {
            s_registered = 1;
        }
    }
}

static void clear_cached_operator(xnn_cached_operator_t *cache) {
    if (cache->op != NULL) {
        (void)xnn_delete_operator(cache->op);
    }
    *cache = (xnn_cached_operator_t){0, NULL, 0U};
}

static uint64_t conv_f32_cache_key(const infr_backend_conv2d_f32_args *args) {
    uint64_t key = 1469598103934665603ULL;
    key = xnn_hash_u64(key, args->in_c);
    key = xnn_hash_u64(key, args->out_c);
    key = xnn_hash_u64(key, args->kernel_h);
    key = xnn_hash_u64(key, args->kernel_w);
    key = xnn_hash_u64(key, args->stride_h);
    key = xnn_hash_u64(key, args->stride_w);
    key = xnn_hash_u64(key, args->pad_h);
    key = xnn_hash_u64(key, args->pad_w);
    key = xnn_hash_u64(key, args->groups);
    key = xnn_hash_pointer(key, args->filter);
    key = xnn_hash_pointer(key, args->bias);
    const uint64_t filter_elems = (uint64_t)args->out_c * args->kernel_h * args->kernel_w * (args->in_c / args->groups);
    key = xnn_hash_bytes(key, args->filter, (size_t)(filter_elems * sizeof(float)));
    if (args->bias != NULL) {
        key = xnn_hash_bytes(key, args->bias, (size_t)((uint64_t)args->out_c * sizeof(float)));
    }
    return key;
}

static uint64_t conv_i8_cache_key(const infr_backend_conv2d_i8_args *args, const float *scales) {
    uint64_t key = 1469598103934665603ULL;
    key = xnn_hash_u64(key, args->in_c);
    key = xnn_hash_u64(key, args->out_c);
    key = xnn_hash_u64(key, args->kernel_h);
    key = xnn_hash_u64(key, args->kernel_w);
    key = xnn_hash_u64(key, args->stride_h);
    key = xnn_hash_u64(key, args->stride_w);
    key = xnn_hash_u64(key, args->pad_h);
    key = xnn_hash_u64(key, args->pad_w);
    key = xnn_hash_u64(key, args->groups);
    key = xnn_hash_u64(key, (uint64_t)(int64_t)args->input_zero_point);
    key = xnn_hash_u64(key, (uint64_t)(int64_t)args->output_zero_point);
    key = xnn_hash_f32(key, args->input_scale);
    key = xnn_hash_f32(key, args->output_scale);
    key = xnn_hash_pointer(key, args->filter);
    key = xnn_hash_pointer(key, args->bias);
    key = xnn_hash_pointer(key, args->scratch);
    const uint64_t filter_bytes = (uint64_t)args->out_c * args->kernel_h * args->kernel_w * (args->in_c / args->groups);
    key = xnn_hash_bytes(key, args->filter, (size_t)filter_bytes);
    if (args->bias != NULL) {
        key = xnn_hash_bytes(key, args->bias, (size_t)((uint64_t)args->out_c * sizeof(int32_t)));
    }
    key = xnn_hash_bytes(key, scales, (size_t)((uint64_t)args->out_c * sizeof(float)));
    return key;
}

static uint64_t fc_i8_cache_key(const infr_backend_fc_i8_args *args) {
    uint64_t key = 1469598103934665603ULL;
    key = xnn_hash_u64(key, args->terms);
    key = xnn_hash_u64(key, args->out_c);
    key = xnn_hash_u64(key, (uint64_t)(int64_t)args->multiplier_q31);
    key = xnn_hash_u64(key, (uint64_t)(int64_t)args->shift);
    key = xnn_hash_u64(key, (uint64_t)(int64_t)args->output_zero_point);
    key = xnn_hash_pointer(key, args->filter);
    key = xnn_hash_pointer(key, args->bias);
    key = xnn_hash_pointer(key, args->scratch);
    key = xnn_hash_bytes(key, args->filter, (size_t)((uint64_t)args->terms * args->out_c));
    if (args->bias != NULL) {
        key = xnn_hash_bytes(key, args->bias, (size_t)((uint64_t)args->out_c * sizeof(int32_t)));
    }
    return key;
}

/**
 * @brief [en] Implements the public `infr_backend_conv2d_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_f32` API。
 * @since 0.1.0
 * @attacher
 */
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

    const infr_status ready = ensure_xnn_ready();
    if (ready != INFR_OK) {
        return ready;
    }

    const uint64_t cache_key = conv_f32_cache_key(args);
    const int cache_hit =
        (s_conv_f32_cache.valid != 0) && (s_conv_f32_cache.op != NULL) && (s_conv_f32_cache.key == cache_key);
    if (!cache_hit) {
        clear_cached_operator(&s_conv_f32_cache);
    }
    xnn_operator_t op = cache_hit ? s_conv_f32_cache.op : NULL;
    enum xnn_status status = xnn_status_success;
    if (!cache_hit) {
        status = xnn_create_convolution2d_nhwc_f32(
            args->pad_h, args->pad_w, args->pad_h, args->pad_w, args->kernel_h, args->kernel_w, args->stride_h,
            args->stride_w, /* dilation */ 1U, 1U, args->groups, (size_t)(args->in_c / args->groups),
            (size_t)(args->out_c / args->groups), (size_t)args->in_c, (size_t)args->out_c, args->filter, args->bias,
            -INFINITY, INFINITY, /* flags */ 0U,
            /* code cache */ NULL, /* weights cache */ NULL, &op);
        if (status != xnn_status_success) {
            return INFR_ERR_UNSUPPORTED;
        }
        s_conv_f32_cache = (xnn_cached_operator_t){1, op, cache_key};
        register_cache_cleanup();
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
        clear_cached_operator(&s_conv_f32_cache);
        return INFR_ERR_UNSUPPORTED;
    }
    /* The reshape reports the geometry it derived; a caller whose output tensor disagrees is a caller
     * this seam must refuse rather than write past, so the refusal happens here and not in memory.
     *
     * reshape 会报出它推出来的几何；输出张量与它不符时，这个接缝必须拒绝而不是越界写，所以拒绝放在
     * 这里，而不是留给内存。 */
    if (out_h != (size_t)args->out_h || out_w != (size_t)args->out_w) {
        clear_cached_operator(&s_conv_f32_cache);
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
        status = xnn_run_operator(op, infr_backend_conv2d_f32_use_pool(macs) != 0 ? run_pool() : NULL);
    }
    if (status != xnn_status_success) {
        clear_cached_operator(&s_conv_f32_cache);
        return INFR_ERR_UNSUPPORTED;
    }
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_backend_conv2d_i8_scratch_bytes` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_i8_scratch_bytes` API。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_backend_conv2d_i8_scratch_bytes(uint32_t in_h, uint32_t in_w, uint32_t in_c, uint32_t out_c,
                                              uint32_t kernel_h, uint32_t kernel_w, uint32_t groups) {
    if (in_h == 0U || in_w == 0U || in_c == 0U || out_c == 0U || kernel_h == 0U || kernel_w == 0U) {
        return 0U;
    }
    const bool depthwise = groups == in_c && out_c == in_c;
    if (groups != 1U && !depthwise) {
        return 0U;
    }
    /* The only thing this backend stages in caller memory is the per-channel scale array XNNPACK's
     * QC8W operator wants: the runtime hands `filter_scales` over only when the filter carries a
     * per-channel form, and the per-tensor scale is broadcast into the same shape otherwise. The
     * query sizes it unconditionally because it runs before the filter's quantisation mode is
     * looked at, and it must stay non-zero: zero is the seam's word for "no backend", and the
     * caller uses it to fall back.
     *
     * 这个后端唯一在调用方内存里摆放的东西，是 XNNPACK 的 QC8W 算子要的逐通道尺度数组：滤波器
     * 带逐通道量化时运行时直接把 `filter_scales` 交过来，否则把 per-tensor 尺度广播成同样的形状。
     * 查询无条件按下这个尺寸回答，因为它在看滤波器的量化形态之前就发生了；而且它必须非零——零是
     * 接缝里"没有后端"的说法，调用方靠它落回。 */
    return out_c * (uint32_t)sizeof(float);
}

/**
 * @brief [en] Implements the public `infr_backend_conv2d_i8` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_i8` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_backend_conv2d_i8(const infr_backend_conv2d_i8_args *args) {
    if (args == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t need = infr_backend_conv2d_i8_scratch_bytes(args->in_h, args->in_w, args->in_c, args->out_c,
                                                               args->kernel_h, args->kernel_w, args->groups);
    if (need == 0U || args->scratch == NULL || args->scratch_bytes < need || args->input == NULL ||
        args->filter == NULL || args->output == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* The zero points cross the seam as int32 because that is the quantisation contract's width;
     * XNNPACK's qs8 form takes a byte, so a value outside the byte range is refused rather than
     * truncated into a different quantisation.
     *
     * 零点以 int32 穿过接缝，因为那是量化契约的宽度；XNNPACK 的 qs8 形态取一个字节，所以超出字节
     * 范围的值被拒绝，而不是截断成另一种量化。 */
    if (args->input_zero_point < -128 || args->input_zero_point > 127 || args->output_zero_point < -128 ||
        args->output_zero_point > 127) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (!(args->input_scale > 0.0F) || !(args->output_scale > 0.0F)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    float *scales = (float *)args->scratch;
    for (uint32_t c = 0U; c < args->out_c; ++c) {
        const float weight_scale = args->filter_scales != NULL ? args->filter_scales[c] : args->filter_tensor_scale;
        if (!(weight_scale > 0.0F)) {
            return INFR_ERR_INVALID_ARGUMENT;
        }
        scales[c] = weight_scale;
    }

    const infr_status ready = ensure_xnn_ready();
    if (ready != INFR_OK) {
        return ready;
    }

    /* Filter layout, measured rather than assumed: the QC8 operator reads
     * `[G][KH][KW][(C_out / G) * (C_in / G)]`, which for a dense layer is the OHWI this runtime
     * holds and for a depthwise one is `[out_c][kh][kw][1]` -- the same bytes. So nothing is
     * re-laid out here, and that is a difference from the CMSIS-NN body rather than an oversight:
     * that one wants `[kh][kw][C]` for depthwise and copies the filter through the caller's
     * scratch (G-390). The same probe measured the two other conventions this body relies on: the
     * int32 bias is expected in accumulator units, and the requantisation agrees with
     * round-half-away-from-zero bit for bit on asymmetric zero points (dense 3x3 and 1x1,
     * depthwise 3x3 and 5x5; mismatched bytes 0 of 216/75/108/196, max |delta| 0).
     *
     * 滤波布局是**量出来的**而不是假定：QC8 算子读 `[G][KH][KW][(C_out/G)*(C_in/G)]`，稠密时正是
     * 本仓持有的 OHWI，深卷积时是 `[out_c][kh][kw][1]`——同一批字节。所以这里不做任何重排，而这是与
     * CMSIS-NN 主体的**差别**而非疏漏：那个的深卷积要 `[kh][kw][C]`，会把滤波穿过调用方缓冲重排
     * （G-390）。同一次探测还量了这个主体依赖的另外两条约定：int32 偏置按累加器单位收，再量化在
     * 非对称零点上与"半远离零舍入"逐位一致（稠密 3x3/1x1、深卷积 3x3/5x5；错字节 0/216、0/75、
     * 0/108、0/196，最大 |差| 0）。 */
    const uint64_t cache_key = conv_i8_cache_key(args, scales);
    const int cache_hit =
        (s_conv_i8_cache.valid != 0) && (s_conv_i8_cache.op != NULL) && (s_conv_i8_cache.key == cache_key);
    if (!cache_hit) {
        clear_cached_operator(&s_conv_i8_cache);
    }
    xnn_operator_t op = cache_hit ? s_conv_i8_cache.op : NULL;
    enum xnn_status status = xnn_status_success;
    if (!cache_hit) {
        status = xnn_create_convolution2d_nhwc_qs8_qc8w(
            args->pad_h, args->pad_w, args->pad_h, args->pad_w, args->kernel_h, args->kernel_w, args->stride_h,
            args->stride_w, /* dilation */ 1U, 1U, args->groups, (size_t)(args->in_c / args->groups),
            (size_t)(args->out_c / args->groups), (size_t)args->in_c, (size_t)args->out_c,
            (int8_t)args->input_zero_point, args->input_scale, scales, (const int8_t *)args->filter, args->bias,
            (int8_t)args->output_zero_point, args->output_scale, /* the activation is applied by the runtime */
            (int8_t)-128, (int8_t)127, /* flags */ 0U, /* code cache */ NULL, /* weights cache */ NULL, &op);
        if (status != xnn_status_success) {
            return INFR_ERR_UNSUPPORTED;
        }
        s_conv_i8_cache = (xnn_cached_operator_t){1, op, cache_key};
        register_cache_cleanup();
    }

    /* Same create -> reshape -> setup -> run order as the float body, for the same measured reason:
     * a setup without a reshape is refused. The workspace stays XNNPACK's own.
     *
     * 与 float 主体同样的 create -> reshape -> setup -> run 顺序，理由同样是量出来的：没有 reshape
     * 的 setup 会被拒。临时缓冲仍由 XNNPACK 自己拥有。 */
    size_t workspace_size = 0;
    size_t workspace_alignment = 0;
    size_t out_h = 0;
    size_t out_w = 0;
    status = xnn_reshape_convolution2d_nhwc_qs8_qc8w(op, 1U, (size_t)args->in_h, (size_t)args->in_w, &workspace_size,
                                                     &workspace_alignment, &out_h, &out_w, NULL);
    if (status != xnn_status_success) {
        clear_cached_operator(&s_conv_i8_cache);
        return INFR_ERR_UNSUPPORTED;
    }
    if (out_h != (size_t)args->out_h || out_w != (size_t)args->out_w) {
        clear_cached_operator(&s_conv_i8_cache);
        return INFR_ERR_UNSUPPORTED;
    }

    status = xnn_setup_convolution2d_nhwc_qs8_qc8w(op, NULL, (const int8_t *)args->input, (int8_t *)args->output);
    if (status == xnn_status_success) {
        const uint64_t macs = (uint64_t)args->out_h * args->out_w * args->out_c * args->kernel_h * args->kernel_w *
                              (uint64_t)(args->in_c / args->groups);
        status = xnn_run_operator(op, infr_backend_conv2d_f32_use_pool(macs) != 0 ? run_pool() : NULL);
    }
    if (status != xnn_status_success) {
        clear_cached_operator(&s_conv_i8_cache);
        return INFR_ERR_UNSUPPORTED;
    }
    return INFR_OK;
}

/**
 * @brief [en] Implements the public `infr_backend_fc_i8_scratch_bytes` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_fc_i8_scratch_bytes` API。
 * @since 0.1.0
 * @attacher
 */
uint32_t infr_backend_fc_i8_scratch_bytes(uint32_t terms, uint32_t out_c) {
    if (terms == 0U || out_c == 0U) {
        return 0U;
    }
    /* The per-channel scale array, for the same reason the convolution sizes its own: the QC8W
     * fully-connected takes one scale per output channel, and the seam carries a single resolved
     * ratio. It has to stay non-zero, because zero is how this seam says "no backend".
     *
     * 逐通道尺度数组，理由与卷积那边相同：QC8W 全连接每个输出通道要一个尺度，而接缝只带一个
     * 已解析的比率。它必须非零，因为零是这个接缝说"没有后端"的方式。 */
    return out_c * (uint32_t)sizeof(float);
}

/**
 * @brief [en] Implements the public `infr_backend_fc_i8` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_fc_i8` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_backend_fc_i8(const infr_backend_fc_i8_args *args) {
    if (args == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    const uint32_t need = infr_backend_fc_i8_scratch_bytes(args->terms, args->out_c);
    if (need == 0U || args->input == NULL || args->filter == NULL || args->output == NULL || args->scratch == NULL ||
        args->scratch_bytes < need) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    /* A zero multiplier is the seam's "the graph did not resolve this record" case, and the caller
     * uses it to stay on the reference loop; inheriting it here would divide by zero.
     *
     * 乘子为零是接缝里"图层没解出这条记录"的情况，调用方靠它留在参考循环上；在这里继承它等于
     * 除以零。 */
    if (args->multiplier_q31 == 0) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (args->output_zero_point < -128 || args->output_zero_point > 127) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    /* The seam hands over the resolved Q0.31 pair, not scales, because the graph has already turned
     * the ratio into that pair once and a second derivation would be a second opinion about
     * rounding. XNNPACK's QC8W form only takes float scales, so the pair is turned back into the
     * ratio it denotes -- `multiplier / 2^31 * 2^shift` -- and the input and output scales are both
     * 1, which makes XNNPACK's `input_scale * kernel_scale / output_scale` that same ratio.
     *
     * The reconstruction is exact in double and rounded once to float by the assignment below; the
     * relative error that costs (2^-24) is what the measurement on `helloi8` bounds: see the record
     * in gaps G-440.
     *
     * 接缝交过来的是已解析的 Q0.31 对而不是尺度，因为图层已经把那个比率算成这对数一次，再推一次
     * 就是对舍入的第二个意见。XNNPACK 的 QC8W 形态只收浮点尺度，所以把这对数还原成它表示的比率
     * ——`multiplier / 2^31 * 2^shift`——并把输入、输出尺度都设成 1，于是 XNNPACK 的
     * `input_scale * kernel_scale / output_scale` 就是这个比率。
     *
     * 还原在 double 里是精确的，下面那次赋值只舍入一次到 float；它带来的相对误差（2^-24）由
     * `helloi8` 上的实测兜住：见 gaps G-440 的记录。 */
    const double ratio = ((double)args->multiplier_q31 / 2147483648.0) * ldexp(1.0, (int)args->shift);
    if (!(ratio > 0.0)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    float *scales = (float *)args->scratch;
    for (uint32_t c = 0U; c < args->out_c; ++c) {
        scales[c] = (float)ratio;
    }

    const infr_status ready = ensure_xnn_ready();
    if (ready != INFR_OK) {
        return ready;
    }

    /* The filter is `[out_c][terms]` row-major, which is the layout the QC8W fully-connected reads
     * (`[output_channels][input_channels]`), so unlike the depthwise convolution nothing is
     * restated. The input arrives already centred by the graph layer and this seam passes zero as
     * its zero point, exactly as the CMSIS-NN body does (G-388).
     *
     * 滤波是 `[out_c][terms]` 行主序，正是 QC8W 全连接读的布局（`[output_channels][input_channels]`），
     * 所以与深卷积不同，这里没有需要重述的东西。输入由图层定心后进来，本接缝的零点传 0，与
     * CMSIS-NN 主体一致（G-388）。 */
    const uint64_t cache_key = fc_i8_cache_key(args);
    const int cache_hit = (s_fc_i8_cache.valid != 0) && (s_fc_i8_cache.op != NULL) && (s_fc_i8_cache.key == cache_key);
    if (!cache_hit) {
        clear_cached_operator(&s_fc_i8_cache);
    }
    xnn_operator_t op = cache_hit ? s_fc_i8_cache.op : NULL;
    enum xnn_status status = xnn_status_success;
    if (!cache_hit) {
        status = xnn_create_fully_connected_nc_qs8_qc8w(
            (size_t)args->terms, (size_t)args->out_c, (size_t)args->terms, (size_t)args->out_c,
            /* input zero point */ 0, /* input scale */ 1.0F, scales, args->filter, args->bias,
            (int8_t)args->output_zero_point, /* output scale */ 1.0F,
            /* the activation is applied by the runtime */ (int8_t)-128, (int8_t)127, /* flags */ 0U,
            /* code cache */ NULL, /* weights cache */ NULL, &op);
        if (status != xnn_status_success) {
            return INFR_ERR_UNSUPPORTED;
        }
        s_fc_i8_cache = (xnn_cached_operator_t){1, op, cache_key};
        register_cache_cleanup();
    }
    /* This one reshapes without reporting a workspace: the fully-connected signature has no
     * workspace outputs, unlike the convolution's.
     *
     * 这一条的 reshape 不报 workspace：与卷积不同，全连接的签名里没有这两个输出。 */
    status = xnn_reshape_fully_connected_nc_qs8_qc8w(op, 1U, NULL);
    if (status == xnn_status_success) {
        status = xnn_setup_fully_connected_nc_qs8_qc8w(op, args->input, args->output);
    }
    if (status == xnn_status_success) {
        const uint64_t macs = (uint64_t)args->terms * args->out_c;
        status = xnn_run_operator(op, infr_backend_conv2d_f32_use_pool(macs) != 0 ? run_pool() : NULL);
    }
    if (status != xnn_status_success) {
        clear_cached_operator(&s_fc_i8_cache);
        return INFR_ERR_UNSUPPORTED;
    }
    return INFR_OK;
}

#else

/* Without the package the capability reports "not implemented" instead of vanishing: the composed
 * layer calls it unconditionally and a missing symbol is a link error, not a fallback. The symbol
 * carries no `infr_xnnpack` prefix, so V1's "the option is off and the prefix is gone" check stays
 * meaningful.
 *
 * 没有包时能力报"未实现"而不是消失：组合层无条件调用它，缺符号是链接错误，不是回落。这个符号不带
 * `infr_xnnpack` 前缀，所以 V1 那句"选项关掉、前缀不见了"仍然有意义。 */
/**
 * @brief [en] Implements the public `infr_backend_conv2d_f32_present` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_f32_present` API。
 * @since 0.1.0
 * @attacher
 */
int infr_backend_conv2d_f32_present(void) { return 0; }

/**
 * @brief [en] Implements the public `infr_backend_conv2d_f32` API declared in the header.
 * @brief [zh] 实现公共头中声明的 `infr_backend_conv2d_f32` API。
 * @since 0.1.0
 * @attacher
 */
infr_status infr_backend_conv2d_f32(const infr_backend_conv2d_f32_args *args) {
    (void)args;
    return INFR_ERR_NOT_IMPLEMENTED;
}

/* No int8 stubs here on purpose. The int8 seam is answered by `cmsis_nn_ops.c` whenever CMSIS-NN
 * is not compiled in -- its real body when it is, its stubs otherwise -- and by this file only when
 * XNNPACK is the backend. Two stub definitions would be a duplicate symbol in the default build,
 * which is what the first version of this file did; the seam has one owner in every one of the
 * three configurations, and it is written down in exactly one place per configuration.
 *
 * 这里故意没有 int8 桩。只要没有编进 CMSIS-NN，int8 接缝就由 `cmsis_nn_ops.c` 回答——它是真体时
 * 用真体，否则用桩——只有在 XNNPACK 当后端时本文件才回答。两份桩会在默认构建里变成重复符号，
 * 本文件的第一版正是如此；三种配置下接缝都恰好有一个主人，且每种配置下只写在一处。 */

#endif
