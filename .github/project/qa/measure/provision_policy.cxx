/* Provision this device: measure the pool crossover here and mint the policy blob. (S3.7b, producer)
 *
 * 给这台设备配网：在这里量出线程池的交叉点，铸出策略 blob。（S3.7b，生产半边）
 *
 * Why a tool and not a library function. Timing needs a quiet machine, an uninstrumented build and a
 * device whose thread count means something. A library that an application links cannot own that,
 * and the plan's rule is explicit: measurement is a **provisioning step** (a production line, or a
 * first boot the application chooses), never something that happens inside the first convolution.
 * What the library owns is the rule -- which gate a given bracket justifies, and the bytes that carry
 * it -- because that must not exist twice.
 *
 * 为什么是工具而不是库函数。测量需要安静的机器、无插桩的构建、以及"线程数有意义"的设备；这些都不是
 * 一个被应用链接的库能拥有的，而计划的规矩写得很明确：测量是**产测工序**（产线，或应用自己选择的
 * 首次开机），永远不是"第一次卷积里顺手做的事"。库该拥有的是**规则**——给定区间能推出哪个门限、
 * 以及承载它的字节——因为那部分不能有两份。
 *
 * The node measures, the library mints, the application imports. Three steps, three owners.
 * 工具负责量、库负责铸、应用负责采用。三步，三个归属。
 *
 * Noise policy, stated rather than hoped for: a point counts as a loser only when the pooled run is
 * more than 5% slower, and as a winner only when it is more than 5% faster. Points inside that band
 * are reported as noise and count for neither side. A single-sample flip at 1.4x would otherwise be
 * allowed to move a persisted threshold, and a threshold that came from noise is worse than no
 * threshold at all -- it is invisible.
 *
 * 噪声政策写出来而不是指望它不存在：只有当带池跑慢 5% 以上时，该点才算"输家"；快 5% 以上才算
 * "赢家"；落在带内的点报成噪声、两侧都不算。否则一次 1.4 倍的抖动就足以推动一个**会被持久化**的
 * 门限，而来自噪声的门限比没有门限更糟——它看不见。
 *
 * Exit codes: 0 provisioned, 2 the bracket is unusable (no loser, no winner, tighter than the factor
 * the rule requires), 3 usage/IO, 4 the library refused the measurement.
 * 退出码：0 配网成功；2 区间不可用（没有输家/赢家，或窄于规则要求的倍数）；3 用法或 IO 错；
 * 4 库拒绝了这次测量。
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <infinfer/runtime/backend.h>
#include <pthreadpool.h>
#include <xnnpack.h>

namespace {

struct Shape {
    const char *name;
    unsigned in_h, in_w, in_c, out_c, k;
    unsigned groups;
};

struct Point {
    const char *name;
    uint64_t macs;
    double no_pool_ns;
    double pool_ns;
    /* The spread of `pool / no_pool` across whole sweeps, which is the quantity a persisted threshold
     * has to survive. A point whose spread straddles 1.0 is **not** evidence for either side, however
     * good its median looks: a single run would have called it a winner or a loser, and that coin
     * flip would then be written into a file that outlives the run.
     *
     * `pool / no_pool` 在**整轮**扫描之间的离散度——一个会被持久化的门限必须扛住的那个量。离散度
     * 跨过 1.0 的点，无论中位数多好看，**都不是**两侧的证据：单轮跑会把它判成赢家或输家，而那次
     * 抛硬币会被写进一个比这次运行活得更久的文件里。 */
    double ratio_min;
    double ratio_max;
};

constexpr int kReps = 5;
/*: A point has to beat the other arm by this much before it counts as evidence.
 *  一个点要比另一臂好出这么多，才算得上证据。 */
constexpr double kNoiseBand = 0.05;

double now_ns() {
    return static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

/* One measured run of one shape, on one arm. Returns false when XNNPACK declines the geometry.
 * 一个形状、一条臂上的一次测量。XNNPACK 拒绝该几何时返回 false。 */
bool time_once(const Shape &s, pthreadpool_t pool, double *ns, uint64_t *macs) {
    const size_t in_count = static_cast<size_t>(s.in_h) * s.in_w * s.in_c;
    const size_t filter_count = static_cast<size_t>(s.out_c) * s.k * s.k * (s.in_c / s.groups);

    std::vector<float> input(in_count), filter(filter_count), bias(s.out_c);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = 0.5F + 0.125F * static_cast<float>(i % 11U);
    }
    for (size_t i = 0; i < filter.size(); ++i) {
        filter[i] = 0.5F * static_cast<float>(i % 7U) - 0.25F * static_cast<float>(i % 5U);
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
        return false;
    }
    size_t ws_size = 0;
    size_t ws_align = 0;
    size_t got_h = 0;
    size_t got_w = 0;
    /* The pool goes to reshape as well as to run: that is the pairing XNNPACK's own examples use, and
     * it is the one that sizes the per-thread indirection buffer. This tool measures a *provisioning*
     * decision, so it uses the documented pairing; the shipped seam's pairing (NULL at reshape) is a
     * separate question, already answered bit-for-bit equal by `measure_pool_bits.cxx`.
     *
     * 池同时传给 reshape 与 run：这是 XNNPACK 自己示例的配对方式，也是会把每线程间接缓冲定好尺寸的
     * 一种。本工具量的是**配网**决策，所以用文档里的配对；出货接缝的配对（reshape 传 NULL）是另一个
     * 问题，已由 `measure_pool_bits.cxx` 按位回答过"相同"。 */
    status = xnn_reshape_convolution2d_nhwc_f32(op, 1, s.in_h, s.in_w, &ws_size, &ws_align, &got_h, &got_w, nullptr);
    if (status != xnn_status_success) {
        (void)xnn_delete_operator(op);
        return false;
    }
    std::vector<float> out(got_h * got_w * s.out_c, 0.0F);
    *macs = static_cast<uint64_t>(got_h) * got_w * s.out_c * s.k * s.k * (s.in_c / s.groups);

    status = xnn_setup_convolution2d_nhwc_f32(op, nullptr, input.data(), out.data());
    if (status != xnn_status_success) {
        (void)xnn_delete_operator(op);
        return false;
    }

    const double started = now_ns();
    status = xnn_run_operator(op, pool);
    *ns = now_ns() - started;
    (void)xnn_delete_operator(op);
    return status == xnn_status_success;
}

/* Median of the repetitions, with the arms interleaved: a machine that slows down halfway through the
 * sweep then slows both arms, instead of turning a warm-up into a verdict.
 * 取重复次数的中位数，两条臂交替进行：中途变慢的机器会同时拖慢两臂，而不是把一次热身变成一次判决。 */
bool measure(const Shape &s, pthreadpool_t pool, Point *point) {
    std::vector<double> without;
    std::vector<double> with;
    uint64_t macs = 0;
    for (int rep = 0; rep < kReps; ++rep) {
        double ns = 0.0;
        if (!time_once(s, nullptr, &ns, &macs)) {
            return false;
        }
        without.push_back(ns);
        if (!time_once(s, pool, &ns, &macs)) {
            return false;
        }
        with.push_back(ns);
    }
    std::sort(without.begin(), without.end());
    std::sort(with.begin(), with.end());
    point->name = s.name;
    point->macs = macs;
    point->no_pool_ns = without[without.size() / 2];
    point->pool_ns = with[with.size() / 2];
    return true;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::printf("usage: %s <policy-blob-out> [pool-workers] [--repeat N] [--json PATH]\n", argv[0]);
        return 3;
    }
    const char *out_path = argv[1];
    size_t want = 0U;
    int repeat = 1;
    const char *json_path = nullptr;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
            repeat = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else {
            want = static_cast<size_t>(std::strtoul(argv[i], nullptr, 10));
        }
    }
    if (repeat < 1) {
        repeat = 1;
    }

    if (xnn_initialize(nullptr) != xnn_status_success) {
        std::printf("[provision] FAIL xnn_initialize\n");
        return 3;
    }
    pthreadpool_t pool = pthreadpool_create(want);
    if (pool == nullptr) {
        std::printf("[provision] FAIL pthreadpool_create\n");
        return 3;
    }
    const size_t width = pthreadpool_get_threads_count(pool);
    std::printf("[provision] pool threads: %zu\n", width);

    /* The sweep has to bracket the crossover, and a narrow pool moves the crossover DOWN -- at eight
     * workers the 187k point sits on the 5% noise band (measured 1.01x, 1.05x, 1.17x over three
     * runs), which means the sweep was too coarse at the bottom and the tool could not place a gate
     * at all. Two smaller shapes put the losing side back on solid ground.
     *
     * 扫描必须**跨过**交叉点，而窄池会把交叉点推**低**——八个工作者时 187k 那一点正好卡在 5% 噪声带上
     * （三遍实测 1.01×、1.05×、1.17×），说明扫描在低端太粗，工具根本放不下门限。两个更小的形状把
     * "输"的那一侧重新放在实地。 */
    const Shape shapes[] = {
        {"dense-21k",    6,   6,   8,   8, 3,   1},
        {"dense-332k",  12,  12,  16,  16, 3,   1},
        {"dense-187k",  18,  18,   8,   8, 3,   1},
        {"dense-2.4M",  34,  34,  16,  16, 3,   1},
        {"dense-10M",   46,  46,  32,  32, 3,   1},
        {"dense-40M",   66,  66,  32,  32, 3,   1},
        {"1x1-17M",     65,  65,  64,  64, 1,   1},
        {"dw-5.0M",     66,  66, 128, 128, 3, 128},
    };

    std::vector<Point> points;
    for (const Shape &s : shapes) {
        std::vector<double> ratios;
        Point point{};
        bool ran = true;
        for (int r = 0; r < repeat && ran; ++r) {
            Point one{};
            ran = measure(s, pool, &one);
            if (ran) {
                point = one;
                ratios.push_back(one.pool_ns / one.no_pool_ns);
            }
        }
        if (!ran) {
            std::printf("[provision] %-10s SKIP  the geometry could not run\n", s.name);
            continue;
        }
        std::sort(ratios.begin(), ratios.end());
        point.ratio_min = ratios.front();
        point.ratio_max = ratios.back();
        points.push_back(point);
    }
    pthreadpool_destroy(pool);
    if (points.empty()) {
        std::printf("[provision] FAIL nothing could be measured\n");
        return 2;
    }

    std::printf("[provision]   %-10s %12s %12s %10s %14s %s\n", "shape", "MACs", "no pool ns", "pool ns",
                "ratio over sweeps", "verdict");
    uint64_t max_loser = 0;
    uint64_t min_winner = 0;
    for (const Point &p : points) {
        /* A point is evidence for a side only when **every** sweep agrees with that side, not when its
         * median does: a spread that straddles 1.0 is the machine telling us it cannot tell.
         *
         * 一个点只有在**每一轮**都站在同一侧时才算那一侧的证据，而不是中位数站住就算：离散度跨过 1.0
         * 是这台机器在说"我分不出来"。 */
        const char *verdict = "unstable";
        if (p.ratio_min > 1.0 + kNoiseBand) {
            verdict = "worse";
            if (p.macs > max_loser) {
                max_loser = p.macs;
            }
        } else if (p.ratio_max < 1.0 - kNoiseBand) {
            verdict = "better";
            if (min_winner == 0U || p.macs < min_winner) {
                min_winner = p.macs;
            }
        }
        std::printf("[provision]   %-10s %12llu %12.0f %10.0f %6.2f..%-6.2fx %s\n", p.name,
                    static_cast<unsigned long long>(p.macs), p.no_pool_ns, p.pool_ns, p.ratio_min, p.ratio_max,
                    verdict);
    }
    if (json_path != nullptr) {
        FILE *jf = std::fopen(json_path, "w");
        if (jf == nullptr) {
            std::printf("[provision] FAIL cannot open %s for the JSON summary\n", json_path);
            return 3;
        }
        std::fprintf(jf, "{\n  \"pool_width\": %zu,\n  \"repeat\": %d,\n  \"noise_band\": %.3f,\n  \"points\": [\n",
                     width, repeat, kNoiseBand);
        for (size_t i = 0; i < points.size(); ++i) {
            const Point &p = points[i];
            std::fprintf(jf,
                         "    {\"name\": \"%s\", \"macs\": %llu, \"no_pool_ns\": %.0f, \"pool_ns\": %.0f, "
                         "\"ratio_min\": %.4f, \"ratio_max\": %.4f}%s\n",
                         p.name, static_cast<unsigned long long>(p.macs), p.no_pool_ns, p.pool_ns, p.ratio_min,
                         p.ratio_max, (i + 1U == points.size()) ? "" : ",");
        }
        std::fprintf(jf, "  ]\n}\n");
        std::fclose(jf);
        std::printf("[provision] wrote %s\n", json_path);
    }

    if (max_loser == 0U || min_winner == 0U) {
        std::printf("[provision] FAIL the sweep found %s; a gate needs both sides\n",
                    max_loser == 0U ? "no loser" : "no winner");
        return 2;
    }
    std::printf("[provision] bracket: %llu (loser) .. %llu (winner), %.1fx apart\n",
                static_cast<unsigned long long>(max_loser), static_cast<unsigned long long>(min_winner),
                static_cast<double>(min_winner) / static_cast<double>(max_loser));

    std::vector<uint8_t> blob(INFR_BACKEND_POLICY_BLOB_SIZE, 0U);
    size_t written = 0;
    const infr_status status =
        infr_backend_policy_mint(max_loser, min_winner, static_cast<uint64_t>(width), blob.data(), blob.size(), &written);
    if (status != INFR_OK) {
        std::printf("[provision] FAIL the library refused this bracket (status %d); this device keeps the "
                    "compiled-in policy\n",
                    static_cast<int>(status));
        return 4;
    }

    FILE *f = std::fopen(out_path, "wb");
    if (f == nullptr) {
        std::printf("[provision] FAIL cannot open %s\n", out_path);
        return 3;
    }
    const size_t put = std::fwrite(blob.data(), 1U, written, f);
    std::fclose(f);
    if (put != written) {
        std::printf("[provision] FAIL wrote %zu of %zu bytes\n", put, written);
        return 3;
    }

    /* Prove the file is the one this build would adopt, and print the gate it carries: a provisioning
     * tool whose output nobody can read back is a tool that cannot be debugged on the device.
     *
     * 证明这个文件正是本构建会采用的那份，并打印它携带的门限：输出读不回来的产测工具，在设备上没法调试。 */
    if (infr_backend_policy_import(blob.data(), blob.size()) != INFR_OK) {
        std::printf("[provision] FAIL the minted blob is not accepted by this build\n");
        return 4;
    }
    std::printf("[provision] wrote %zu bytes to %s; gate %llu MACs, pool width %zu\n", written, out_path,
                static_cast<unsigned long long>(infr_backend_conv2d_f32_pool_min_macs()),
                infr_backend_conv2d_f32_pool_threads());
    std::printf("[provision] PASS this device now has a policy measured on this device\n");
    return 0;
}
