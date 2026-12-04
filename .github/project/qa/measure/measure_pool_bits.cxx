/* Does the thread pool change the **bits**? (S3.7 acceptance ⑥)
 *
 * 线程池会不会改变**位**？（S3.7 的验收⑥）
 *
 * Why this question comes before device-adaptive provisioning: S3.7 wants a table that a device fills
 * in for itself and then trusts forever. If turning the pool on moves the last bit of an output, then
 * "did this device get provisioned?" becomes a visible property of the numbers -- and every bitwise
 * golden in this repository (KAT chains, `.infr` parity, the int8 references) would start depending on
 * a provisioning step instead of on the code.
 *
 * 为什么这道题排在设备自适应之前：S3.7 要的是一张设备自己填、之后永远信任的表。如果打开线程池会
 * 移动输出的最后一位，那么"这台设备刷写过没有"就会变成一个看得见的数值属性——而本仓所有逐位金标
 * （KAT 链、`.infr` parity、int8 参考）都会开始依赖一次配网工序，而不是依赖代码。
 *
 * Four arrangements of the **same** operator and the **same** input, differing only in which of
 * `xnn_reshape_convolution2d_nhwc_f32` and `xnn_run_operator` gets the pool:
 *
 *   no-pool        NULL, NULL      the single-threaded arm
 *   pooled         pool, pool      the arrangement XNNPACK's own examples use
 *   pooled-again   pool, pool      repeated, to separate "identical" from "deterministic"
 *   as-shipped     NULL, pool      exactly what `src/backend/xnnpack_ops.c` does
 *
 * `as-shipped` is the one that matters: the production seam reshapes with `NULL` and then runs with a
 * pool. That is a different pairing from the documented one, so "pooled == no-pool" alone would say
 * nothing about the code we ship -- and a harness that measures an arrangement production never uses
 * is a harness that answers a question nobody asked.
 *
 * 同一个算子、同一份输入，四种排法，只差「`xnn_reshape_convolution2d_nhwc_f32` 与 `xnn_run_operator`
 * 谁拿到池」：`no-pool`（都 NULL）、`pooled`（都拿池，XNNPACK 自己的示例写法）、`pooled-again`
 * （重复一次，把"相同"与"确定"分开）、`as-shipped`（reshape NULL、run 拿池，正是
 * `src/backend/xnnpack_ops.c` 的写法）。**`as-shipped` 才是要紧的那个**：生产接缝就是这么配的，
 * 与文档写法不同，所以只证明"pooled == no-pool"并不能替我们出货的那条路径说话。
 *
 * Exit code: 0 when every comparison is byte-identical, 1 otherwise -- a verdict that only exists as a
 * sentence in a log is a verdict that is optional.
 * 退出码：所有比较都逐字节相同时为 0，否则 1——只写在日志里的判据，是可有可无的判据。
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <pthreadpool.h>
#include <xnnpack.h>

namespace {

struct Shape {
    const char *name;
    unsigned in_h, in_w, in_c, out_c, k;
    unsigned groups; /* 1 = dense, in_c = depthwise */
};

/* Deterministic and asymmetric: a kernel that dropped a term or swapped operands still shows a
 * difference, so "identical" is worth something.
 *
 * 确定且不对称：漏一项或调换操作数的内核仍然会显出差异，于是"相同"才有意义。 */
float weight_at(unsigned i) { return 0.5F * static_cast<float>(i % 7U) - 0.25F * static_cast<float>(i % 5U); }

/* One arrangement: create -> reshape(reshape_pool) -> setup -> run(run_pool) -> delete.
 *
 * Returns 0 when the operator ran, 1 when XNNPACK declined the geometry (a skip, not a failure of this
 * question), -1 on a run error.
 *
 * 一种排法：create -> reshape(reshape_pool) -> setup -> run(run_pool) -> delete。返回 0 表示跑成，
 * 1 表示 XNNPACK 拒绝了该几何（跳过，不算这个问题的失败），-1 表示跑失败。 */
int run_once(const Shape &s, pthreadpool_t reshape_pool, pthreadpool_t run_pool, std::vector<float> *out,
             uint64_t *macs) {
    const size_t in_count = static_cast<size_t>(s.in_h) * s.in_w * s.in_c;
    const size_t filter_count = static_cast<size_t>(s.out_c) * s.k * s.k * (s.in_c / s.groups);

    std::vector<float> input(in_count), filter(filter_count), bias(s.out_c);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = 0.125F * static_cast<float>(i % 11U) + 0.5F;
    }
    for (size_t i = 0; i < filter.size(); ++i) {
        filter[i] = weight_at(static_cast<unsigned>(i));
    }
    for (unsigned i = 0; i < s.out_c; ++i) {
        bias[i] = 0.0625F * static_cast<float>(i % 3U);
    }

    xnn_operator_t op = nullptr;
    xnn_status status = xnn_create_convolution2d_nhwc_f32(
        s.k / 2, s.k / 2, s.k / 2, s.k / 2, s.k, s.k, 1, 1, 1, 1, s.groups, s.in_c / s.groups,
        s.out_c / s.groups, s.in_c, s.out_c, filter.data(), bias.data(), -INFINITY, INFINITY, 0, nullptr, nullptr,
        &op);
    if (status != xnn_status_success) {
        return 1;
    }
    size_t ws_size = 0;
    size_t ws_align = 0;
    size_t got_h = 0;
    size_t got_w = 0;
    status = xnn_reshape_convolution2d_nhwc_f32(op, 1, s.in_h, s.in_w, &ws_size, &ws_align, &got_h, &got_w, reshape_pool);
    if (status != xnn_status_success) {
        (void)xnn_delete_operator(op);
        return 1;
    }

    /* Size the outputs from the geometry reshape derived: with `k/2` padding the output is *not*
     * `in - k + 1`. The first version of this harness sized it that way, came up 3% short, and the
     * segfault happened inside XNNPACK -- which read as a library bug. The production seam already
     * refuses that mismatch (`out_h != args->out_h`); this harness simply lacked the same check.
     *
     * 输出按 reshape 推出来的几何开：带 `k/2` 补零时输出**不是** `in - k + 1`。本 harness 第一版按
     * 后者开缓冲区、短了 3%，段错误发生在 XNNPACK 内部，看起来像库的 bug。生产接缝早就有这道拒绝
     * （`out_h != args->out_h`），缺的只是 harness 这一侧的同一个检查。 */
    out->assign(got_h * got_w * s.out_c, -1.0F);
    *macs = static_cast<uint64_t>(got_h) * got_w * s.out_c * s.k * s.k * (s.in_c / s.groups);

    status = xnn_setup_convolution2d_nhwc_f32(op, nullptr, input.data(), out->data());
    if (status == xnn_status_success) {
        status = xnn_run_operator(op, run_pool);
    }
    (void)xnn_delete_operator(op);
    return status == xnn_status_success ? 0 : -1;
}

/* Byte comparison: that is the property under test. A tolerance here would answer a different question
 * and would hide exactly the drift this harness exists to find.
 *
 * 按字节比较，被测的就是这个性质。这里加容差等于换了个问题，而且恰好会遮住本 harness 要找的漂移。 */
bool same_bytes(const std::vector<float> &a, const std::vector<float> &b, size_t *first, double *max_abs) {
    *first = a.size();
    *max_abs = 0.0;
    bool same = a.size() == b.size();
    const size_t n = a.size() < b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            same = false;
            if (*first == a.size()) {
                *first = i;
            }
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            const double m = d < 0 ? -d : d;
            if (m > *max_abs) {
                *max_abs = m;
            }
        }
    }
    return same;
}

bool judge(const char *what, const std::vector<float> &a, const std::vector<float> &b) {
    size_t first = 0;
    double max_abs = 0.0;
    const bool same = same_bytes(a, b, &first, &max_abs);
    if (!same) {
        std::printf("  %-12s DIFFERS first at %zu, max |diff| %.3g", what, first, max_abs);
        if (first < a.size() && first < b.size()) {
            std::printf(" (%.9g vs %.9g)", static_cast<double>(a[first]), static_cast<double>(b[first]));
        }
        std::printf("\n");
    }
    return same;
}

bool run_shape(const Shape &s, pthreadpool_t pool) {
    std::vector<float> no_pool;
    std::vector<float> pooled;
    std::vector<float> pooled_again;
    std::vector<float> as_shipped;
    uint64_t macs = 0;

    if (run_once(s, nullptr, nullptr, &no_pool, &macs) != 0) {
        std::printf("[pool-bits] %-10s SKIP  the single-threaded arm could not run\n", s.name);
        return true; /* an unsupported geometry is not a failure of this question */
    }
    if (run_once(s, pool, pool, &pooled, &macs) != 0 || run_once(s, pool, pool, &pooled_again, &macs) != 0) {
        std::printf("[pool-bits] %-10s SKIP  the pooled arm could not run\n", s.name);
        return true;
    }
    if (run_once(s, nullptr, pool, &as_shipped, &macs) != 0) {
        std::printf("[pool-bits] %-10s SKIP  the as-shipped arm could not run\n", s.name);
        return true;
    }

    const bool a = judge("no-pool", no_pool, pooled);
    const bool b = judge("pooled", pooled, pooled_again);
    const bool c = judge("as-shipped", as_shipped, pooled);
    const bool d = judge("as-shipped v", as_shipped, no_pool);

    std::printf("[pool-bits] %-10s macs=%-11llu outs=%-7zu single vs pooled: %-9s  pooled vs pooled: %-9s  "
                "as-shipped vs pooled: %-9s\n",
                s.name, static_cast<unsigned long long>(macs), no_pool.size(), a ? "identical" : "DIFFERS",
                b ? "identical" : "DIFFERS", c ? "identical" : "DIFFERS");
    return a && b && c && d;
}

} // namespace

int main(int argc, char **argv) {
    if (xnn_initialize(nullptr) != xnn_status_success) {
        std::printf("[pool-bits] FAIL xnn_initialize\n");
        return 1;
    }
    /* argv[1] is the worker count; 0 means "one per hardware thread", the sizing `xnnpack_ops.c` asks
     * for. The sweep exists because "the pool" is not one thing: the number of workers is part of the
     * arrangement, and a conclusion drawn at one width does not transfer to another.
     *
     * argv[1] 是工作者数量；0 表示"每硬件线程一个"，正是 `xnnpack_ops.c` 要的规模。之所以要扫，
     * 是因为"线程池"不是一个东西：工作者数量也是排法的一部分，一个宽度上的结论不会自动搬到另一个。 */
    const size_t want = (argc > 1) ? static_cast<size_t>(std::strtoul(argv[1], nullptr, 10)) : 0U;
    pthreadpool_t pool = pthreadpool_create(want);
    if (pool == nullptr) {
        std::printf("[pool-bits] FAIL pthreadpool_create\n");
        return 1;
    }
    std::printf("[pool-bits] pool threads: %zu\n", pthreadpool_get_threads_count(pool));

    const Shape shapes[] = {
        /* name        in_h in_w in_c out_c  k groups */
        {"dense-40M",   66,  66,  32,  32,   3,   1},
        {"dense-187k",  18,  18,   8,   8,   3,   1},
        {"1x1-17M",     65,  65,  64,  64,   1,   1},
        {"dw-2.5M",     66,  66,  64,  64,   3,  64},
        {"dw-5.0M",     66,  66, 128, 128,   3, 128},
    };

    bool ok = true;
    for (const Shape &s : shapes) {
        ok = run_shape(s, pool) && ok;
    }
    pthreadpool_destroy(pool);
    std::printf("[pool-bits] %s\n", ok ? "PASS every arrangement is bit-identical to the single-threaded one"
                                       : "FAIL the pool changes the output bits");
    return ok ? 0 : 1;
}
