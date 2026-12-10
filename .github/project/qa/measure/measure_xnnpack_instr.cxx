/* XNNPACK's half of the instruction-count comparison, measured the way our half
 * is measured.
 *
 * Why this file exists. G-624 removed a fill loop whose cost scaled with the
 * kernel size out of `measure_instr_ab.c`'s `k3 - k0` difference, and in doing
 * so changed our own readings by 7% (fp32) and 15% (int8). The XNNPACK numbers
 * the dashboard divides by -- 0.498 and 0.128 instructions per MAC on A55 --
 * were taken *before* that change and by a harness that no record survives for:
 * the rows that introduced them are among the ones lost in the 2026-12-09
 * ledger rollback. A ratio whose denominator is a number nobody can re-derive
 * is a number that cannot be defended, so this file re-derives it.
 *
 * How it stays like-for-like with `measure_instr_ab.c`:
 *
 *   * **same shape** -- 16x16x64 in, 3x3, 64 out, pad 1, 9,437,184 MACs. Our
 *     instrument reports exactly that MAC count for `n=16 c=64 dc=64 k=3`;
 *     XNNPACK is asked for the same convolution with its own padding, so both
 *     sides pay for their own padding inside the measured region (ours does it
 *     as a halo copy, XNNPACK inside its microkernel).
 *   * **same data** -- the fill patterns are copied from the other file, and the
 *     filter is per-channel quantised (qc8w) with a non-zero bias, which is what
 *     an exported int8 model carries.
 *   * **same difference shape** -- this program takes `mode 0` (build the
 *     runtime, reshape, set up, checksum, do **not** invoke) and `mode 1` (the
 *     same plus `reps` invokes). The only thing that differs between the two
 *     instruction counts is the invoke, so setup, allocation, filling and the
 *     checksum all cancel exactly -- no subtraction of an estimate, and no
 *     "weights are packed at setup so we ignore it" argument that has to be
 *     taken on faith.
 *   * **no library objects of ours** -- linking our sources would let the
 *     compiler share code between the two halves and blur what is being
 *     counted.
 *
 * What it deliberately does **not** measure: time. Under `qemu-aarch64 -d exec
 * -singlestep` the guest clock is meaningless (ADR-008), so this program prints
 * no rates at all -- a rate printed here would be read as a result.
 *
 * 这个文件存在的原因：G-624 把一笔随 k 变化的填充从 `measure_instr_ab.c`
 * 的 `k3 - k0` 差值里拿掉后，我们自己的读数变了 7%（fp32）/ 15%（int8）。而
 * 看板用来做除数的 XNNPACK 数字（A55 上 0.498 / 0.128 条/MAC）是在那次改动
 * **之前**、由一个已无记录存活的 harness 取的——引入它们的那几行台账正是
 * 2026-12-09 回滚里丢掉的那些。分母没人能重新推出来，比值就不可辩护，所以
 * 由本文件重新推一遍。
 *
 * 与本仓的那一半如何保持同口径：同形状（16x16x64 → 64 通道 3x3、pad 1、
 * 9,437,184 MAC）、同数据（填充式样从另一个文件抄来，逐通道量化 + 非零 bias）、
 * 同差值形态（`mode 0` 建运行期并 setup 但不 invoke，`mode 1` 多做 `reps` 次
 * invoke；两者之差只含 invoke，setup/分配/填充/校核全部精确抵消），且**不链本仓
 * 任何目标文件**（否则编译器可能在两半之间共享代码，把被计数的东西弄模糊）。
 *
 * 刻意**不测**时间：`qemu-aarch64 -d exec -singlestep` 下客户机时钟无意义
 * （ADR-008），所以本程序不打印任何速率——在这里打印的速率会被当成结论读。
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <pthreadpool.h>
#include <xnnpack.h>

namespace {

/* The shape our instrument reports for `n=16 c=64 dc=64 k=3`, spelled once.
 *
 * 本仓仪器在 `n=16 c=64 dc=64 k=3` 上报的形状，只写一次。 */
constexpr unsigned kSpatial = 16;
constexpr unsigned kChannels = 64;
constexpr unsigned kOutChannels = 64;
constexpr unsigned kKernel = 3;
constexpr unsigned kPad = (kKernel - 1) / 2;
constexpr size_t kMacs = static_cast<size_t>(kSpatial) * kSpatial * kOutChannels * kKernel * kKernel *
                         kChannels;

constexpr float kInputScale = 0.02F;
constexpr float kFilterScale = 0.01F;
constexpr float kOutputScale = 0.05F;

struct Verdict {
    int rc;
    double checksum;
};

/* Everything up to and including the runtime setup is shared by both modes; the
 * only difference is whether the invokes happen. The checksum is taken in both
 * modes so the tail cancels too.
 *
 * 到运行期 setup 为止两个模式完全相同，唯一差别是是否真的 invoke。校核在
 * 两个模式里都做，于是尾部也抵消。
 */
Verdict run(unsigned dt, unsigned mode, unsigned reps) {
    const size_t in_count = static_cast<size_t>(kSpatial) * kSpatial * kChannels;
    const size_t w_count = static_cast<size_t>(kOutChannels) * kKernel * kKernel * kChannels;
    const size_t out_count = static_cast<size_t>(kSpatial) * kSpatial * kOutChannels;

    if (xnn_initialize(nullptr) != xnn_status_success) {
        std::fprintf(stderr, "xnn_initialize failed\n");
        return {1, 0.0};
    }

    xnn_subgraph_t subgraph = nullptr;
    xnn_status status = xnn_create_subgraph(/*external_value_ids=*/2, /*flags=*/0, &subgraph);
    if (status != xnn_status_success) {
        std::fprintf(stderr, "xnn_create_subgraph: %d\n", static_cast<int>(status));
        xnn_deinitialize();
        return {1, 0.0};
    }

    const size_t in_dims[4] = {1, kSpatial, kSpatial, kChannels};
    const size_t filter_dims[4] = {kOutChannels, kKernel, kKernel, kChannels};
    const size_t bias_dims[1] = {kOutChannels};
    const size_t out_dims[4] = {1, kSpatial, kSpatial, kOutChannels};

    uint32_t input_id = 0;
    uint32_t filter_id = 0;
    uint32_t bias_id = 0;
    uint32_t output_id = 0;

    /* Both dtypes get the identical data patterns, so the two runs also serve as
     * a cross-check that the *shape* is the same on both sides.
     *
     * 两种 dtype 用同一套数据式样，于是两次运行顺带互相印证形状一致。 */
    std::vector<float> in_f;
    std::vector<float> w_f;
    std::vector<int8_t> in_q;
    std::vector<int8_t> w_q;
    std::vector<float> scales(kOutChannels);
    std::vector<float> bias_scales(kOutChannels);
    std::vector<int32_t> bias_q(kOutChannels);
    std::vector<float> bias_f(kOutChannels);
    std::vector<float> out_f(out_count, 0.0F);
    std::vector<int8_t> out_q(out_count, 0);

    if (dt == 1U) {
        in_q.resize(in_count);
        w_q.resize(w_count);
        for (size_t i = 0; i < in_count; ++i) {
            in_q[i] = static_cast<int8_t>(static_cast<int>((i * 37U) % 251U) - 125);
        }
        for (size_t i = 0; i < w_count; ++i) {
            w_q[i] = static_cast<int8_t>(static_cast<int>((i * 53U) % 199U) - 99);
        }
        for (unsigned oc = 0; oc < kOutChannels; ++oc) {
            bias_q[oc] = static_cast<int32_t>((oc * 7U) % 17U) - 8;
            scales[oc] = 0.002F + 0.0002F * static_cast<float>(oc % 5U);
            /* XNNPACK validates a quantised bias against the product of the input scale and
             * the filter scale, per channel; anything else is `invalid_parameter`, not a
             * warning. Spelling the product here is what makes the int8 arm carry the same
             * quantisation record our arm carries instead of dropping the bias.
             *
             * XNNPACK 会按「输入 scale × 滤波 scale」逐通道校验量化 bias，差一点就是
             * `invalid_parameter` 而不是警告。在这里把乘积写出来，int8 臂才带上与我们
             * 那臂相同的量化记录，而不是干脆不带 bias。 */
            bias_scales[oc] = kInputScale * scales[oc];
        }
        status = xnn_define_quantized_tensor_value(subgraph, xnn_datatype_qint8, /*zero_point=*/0,
                                                   kInputScale, 4, in_dims, nullptr,
                                                   /*external_id=*/0,
                                                   XNN_VALUE_FLAG_EXTERNAL_INPUT, &input_id);
        if (status == xnn_status_success) {
            status = xnn_define_channelwise_quantized_tensor_value(
                subgraph, xnn_datatype_qcint8, scales.data(), 4, /*channel_dim=*/0, filter_dims,
                w_q.data(), XNN_INVALID_VALUE_ID, /*flags=*/0, &filter_id);
        }
        if (status == xnn_status_success) {
            status = xnn_define_channelwise_quantized_tensor_value(
                subgraph, xnn_datatype_qcint32, bias_scales.data(), 1, /*channel_dim=*/0,
                bias_dims, bias_q.data(), XNN_INVALID_VALUE_ID, /*flags=*/0, &bias_id);
        }
        if (status == xnn_status_success) {
            status = xnn_define_quantized_tensor_value(subgraph, xnn_datatype_qint8,
                                                       /*zero_point=*/0, kOutputScale, 4, out_dims,
                                                       nullptr, /*external_id=*/1,
                                                       XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &output_id);
        }
    } else {
        in_f.resize(in_count);
        w_f.resize(w_count);
        for (size_t i = 0; i < in_count; ++i) {
            in_f[i] = static_cast<float>((i * 37U) % 251U) / 251.0F - 0.5F;
        }
        for (size_t i = 0; i < w_count; ++i) {
            w_f[i] = static_cast<float>((i * 53U) % 199U) / 199.0F - 0.5F;
        }
        for (unsigned oc = 0; oc < kOutChannels; ++oc) {
            bias_f[oc] = static_cast<float>(oc) / 64.0F - 0.5F;
        }
        status = xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 4, in_dims, nullptr,
                                         /*external_id=*/0, XNN_VALUE_FLAG_EXTERNAL_INPUT,
                                         &input_id);
        if (status == xnn_status_success) {
            status = xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 4, filter_dims,
                                             w_f.data(), XNN_INVALID_VALUE_ID, /*flags=*/0,
                                             &filter_id);
        }
        if (status == xnn_status_success) {
            status = xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 1, bias_dims,
                                             bias_f.data(), XNN_INVALID_VALUE_ID, /*flags=*/0,
                                             &bias_id);
        }
        if (status == xnn_status_success) {
            status = xnn_define_tensor_value(subgraph, xnn_datatype_fp32, 4, out_dims, nullptr,
                                             /*external_id=*/1, XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
                                             &output_id);
        }
    }
    if (status == xnn_status_success) {
        status = xnn_define_convolution_2d(
            subgraph, /*pad_top=*/kPad, /*pad_right=*/kPad, /*pad_bottom=*/kPad,
            /*pad_left=*/kPad, kKernel, kKernel, /*sub_height=*/1, /*sub_width=*/1,
            /*dilation_height=*/1, /*dilation_width=*/1, /*groups=*/1, kChannels, kOutChannels,
            /*output_min=*/-INFINITY, /*output_max=*/INFINITY, input_id, filter_id, bias_id,
            output_id, /*flags=*/0);
    }
    if (status != xnn_status_success) {
        std::fprintf(stderr, "xnn_define_*: %d\n", static_cast<int>(status));
        xnn_delete_subgraph(subgraph);
        xnn_deinitialize();
        return {1, 0.0};
    }

    pthreadpool_t pool = pthreadpool_create(1);
    xnn_runtime_t runtime = nullptr;
    status = xnn_create_runtime_v4(subgraph, /*weights_cache=*/nullptr, /*workspace=*/nullptr,
                                   pool, /*flags=*/0, &runtime);
    if (status == xnn_status_success) {
        status = xnn_reshape_runtime(runtime);
    }
    xnn_external_value external[2] = {
        {0, dt == 1U ? static_cast<void *>(in_q.data()) : static_cast<void *>(in_f.data())},
        {1, dt == 1U ? static_cast<void *>(out_q.data()) : static_cast<void *>(out_f.data())},
    };
    if (status == xnn_status_success) {
        status = xnn_setup_runtime_v2(runtime, 2, external);
    }
    if (status != xnn_status_success) {
        std::fprintf(stderr, "xnn runtime setup: %d\n", static_cast<int>(status));
        if (runtime != nullptr) {
            xnn_delete_runtime(runtime);
        }
        xnn_delete_subgraph(subgraph);
        pthreadpool_destroy(pool);
        xnn_deinitialize();
        return {1, 0.0};
    }

    for (unsigned rep = 0; rep < (mode == 1U ? reps : 0U); ++rep) {
        status = xnn_invoke_runtime(runtime);
        if (status != xnn_status_success) {
            std::fprintf(stderr, "xnn_invoke_runtime: %d\n", static_cast<int>(status));
            break;
        }
    }

    /* The tail runs in both modes, on the same number of elements, so it
     * cancels in the difference. It is also the control that the invoke actually
     * happened: mode 0's checksum is the initial state, mode 1's is not.
     *
     * 尾部在两个模式里都跑、元素数相同，于是在差值里抵消。它同时是"invoke 真的
     * 发生了"的对照：mode 0 的校核是初态，mode 1 的不是。 */
    double checksum = 0.0;
    if (dt == 1U) {
        for (size_t i = 0; i < out_count; ++i) {
            checksum += static_cast<double>(out_q[i]) * static_cast<double>(i + 1U);
        }
    } else {
        for (size_t i = 0; i < out_count; ++i) {
            checksum += static_cast<double>(out_f[i]) * static_cast<double>(i + 1U);
        }
    }

    xnn_delete_runtime(runtime);
    xnn_delete_subgraph(subgraph);
    pthreadpool_destroy(pool);
    xnn_deinitialize();
    return {0, checksum};
}

}  // namespace

int main(int argc, char **argv) {
    const unsigned dt = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : 0U;
    const unsigned mode = argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 0U;
    const unsigned reps = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 1U;
    const Verdict v = run(dt, mode, reps);
    /* One line, machine readable: the trace counter reads the count, a human
     * reads the checksum, and the comparison loop in the ledger reads both.
     *
     * 一行、可机读：轨迹计数器读条数，人读校核，台账里的比较读两者。 */
    std::printf("rc=%d dt=%u mode=%u reps=%u macs=%zu checksum=%.6f\n", v.rc, dt, mode, reps,
                kMacs, v.checksum);
    return v.rc == 0 ? 0 : 7;
}
