/*! @file
 * @brief [en] Does the int8 convolution seam exist in this build, and does it agree with an
 * independent reference?
 * @brief [zh] 这个构建里的 int8 卷积接缝存在吗？它与一份独立参考是否一致？
 *
 * @note [en] Why this program exists. The chain face (`measure_qemu_face.py --dtype i8`) proves
 * that a build with the vendor library produces the golden bytes; it cannot prove that the
 * vendor body produced them, because on int8 the two arms are *expected* to agree bit for bit
 * -- measured: XNNPACK's qs8 requantisation matches round-half-away-from-zero exactly on
 * asymmetric zero points, so "F1 == F0" is the correct outcome and the fp32 harness's rule
 * ("bit-identical means the vendor never engaged") does not transfer. The engagement proof has
 * to be a different observation, and this program is it: the same source is linked twice, once
 * into an F0 image (where the seam is a stub: `scratch_bytes` answers 0 and the call answers
 * NOT_IMPLEMENTED) and once into an F1 image (where it is the vendor body), and the two answers
 * are opposite. A stub cannot accidentally produce a non-zero scratch size.
 * @note [zh] 为什么有这个程序。链面（`measure_qemu_face.py --dtype i8`）证明带厂商库的构建产出了
 * golden 字节；它**不能**证明是厂商体产出的，因为 int8 上两臂本来就**应该**逐位一致——实测：
 * XNNPACK 的 qs8 再量化在非对称零点上与"半远离零舍入"完全一致，所以"F1 == F0"是正确结果，
 * fp32 量具那条"逐位相同 ⇒ 厂商没干活"不能照搬。接缝在场的证明必须是另一种观察，就是这个程序：
 * 同一份源链接两次，一次进 F0 镜像（接缝是桩：`scratch_bytes` 答 0、调用答 NOT_IMPLEMENTED），
 * 一次进 F1 镜像（是厂商体），两次的回答相反。桩不可能偶然答出一个非零的缓冲尺寸。
 *
 * The reference is written out here rather than borrowed from the library: borrowing it would
 * compare the library with itself. It is the definition the quantisation contract states --
 * int32 accumulation of `(q_x - zp_x) * q_w`, the bias already in that scale, one requantisation
 * with round-half-away-from-zero, one clamp.
 *
 * 参考在这里写出来而不是从库里借：借它等于拿库跟它自己比。它写的是量化契约说的那个定义——
 * `(q_x - zp_x) * q_w` 的 int32 累加、偏置已在这个尺度里、一次半远离零舍入的再量化、一次钳位。
 *
 * @since 0.1.0
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <infinfer/kernel/kernel.h>
#include <infinfer/runtime/backend.h>

#define IN_H 5U
#define IN_W 5U
#define IN_C 3U
#define OUT_C 4U
#define KSIZE 3U
#define OUT_H (IN_H - KSIZE + 1U)
#define OUT_W (IN_W - KSIZE + 1U)
#define OUT_TOTAL (OUT_H * OUT_W * OUT_C)

static const float kInputScale = 0.02F;
static const float kFilterScale = 0.01F;
static const float kOutputScale = 0.05F;
static const int32_t kInputZeroPoint = -7;
static const int32_t kOutputZeroPoint = 3;

static int8_t quantize(float value, float scale, int32_t zero_point) {
    double q = round((double)value / (double)scale) + (double)zero_point;
    if (q < -128.0) {
        q = -128.0;
    }
    if (q > 127.0) {
        q = 127.0;
    }
    return (int8_t)q;
}

int main(void) {
    const uint32_t out_h = OUT_H;
    const uint32_t out_w = OUT_W;

    int8_t input[IN_H * IN_W * IN_C];
    int8_t filter[OUT_C * KSIZE * KSIZE * IN_C];
    int32_t bias[OUT_C];
    float scales[OUT_C];
    int8_t got[OUT_TOTAL];
    int8_t want[OUT_TOTAL];

    for (uint32_t i = 0U; i < IN_H * IN_W * IN_C; ++i) {
        const int raw = (int)((i * 37U) % 251U) - 125;
        input[i] = quantize((float)raw * 0.01F, kInputScale, kInputZeroPoint);
    }
    for (uint32_t i = 0U; i < OUT_C * KSIZE * KSIZE * IN_C; ++i) {
        const int raw = (int)((i * 53U) % 201U) - 100;
        filter[i] = quantize((float)raw * 0.01F, kFilterScale, 0);
    }
    for (uint32_t c = 0U; c < OUT_C; ++c) {
        scales[c] = kFilterScale;
        bias[c] = (int32_t)c * 7 - 5;
    }

    /* Reference: the contract, spelled out. 参考：契约，逐句写出来。 */
    const uint32_t out_count = out_h * out_w * OUT_C;
    for (uint32_t oy = 0U; oy < out_h; ++oy) {
        for (uint32_t ox = 0U; ox < out_w; ++ox) {
            for (uint32_t oc = 0U; oc < OUT_C; ++oc) {
                double acc = (double)bias[oc];
                for (uint32_t ky = 0U; ky < KSIZE; ++ky) {
                    for (uint32_t kx = 0U; kx < KSIZE; ++kx) {
                        for (uint32_t ci = 0U; ci < IN_C; ++ci) {
                            const int32_t x = (int32_t)input[((oy + ky) * IN_W + (ox + kx)) * IN_C + ci];
                            const int32_t w = (int32_t)filter[((oc * KSIZE + ky) * KSIZE + kx) * IN_C + ci];
                            acc += (double)(x - kInputZeroPoint) * (double)w;
                        }
                    }
                }
                want[(oy * out_w + ox) * OUT_C + oc] =
                    quantize((float)(acc * (double)kInputScale * (double)kFilterScale / (double)kOutputScale), 1.0F,
                             kOutputZeroPoint);
            }
        }
    }

    const uint32_t scratch_bytes =
        infr_backend_conv2d_i8_scratch_bytes(IN_H, IN_W, IN_C, OUT_C, KSIZE, KSIZE, 1U);
    unsigned mismatch = 0U;
    int worst = -1;
    int status = -1;
    if (scratch_bytes != 0U && scratch_bytes <= sizeof(int32_t) * 64U) {
        static int32_t scratch[64];
        infr_backend_conv2d_i8_args args = {0};
        args.input = input;
        args.filter = filter;
        args.bias = bias;
        args.output = got;
        args.in_h = IN_H;
        args.in_w = IN_W;
        args.in_c = IN_C;
        args.out_h = out_h;
        args.out_w = out_w;
        args.out_c = OUT_C;
        args.kernel_h = KSIZE;
        args.kernel_w = KSIZE;
        args.stride_h = 1U;
        args.stride_w = 1U;
        args.pad_h = 0U;
        args.pad_w = 0U;
        args.groups = 1U;
        args.input_scale = kInputScale;
        args.input_zero_point = kInputZeroPoint;
        args.output_scale = kOutputScale;
        args.output_zero_point = kOutputZeroPoint;
        args.filter_scales = scales;
        args.filter_tensor_scale = kFilterScale;
        args.scratch = scratch;
        args.scratch_bytes = (uint32_t)sizeof(scratch);
        status = (int)infr_backend_conv2d_i8(&args);
        if (status == 0) {
            worst = 0;
            for (uint32_t i = 0U; i < out_count; ++i) {
                int delta = (int)got[i] - (int)want[i];
                if (delta < 0) {
                    delta = -delta;
                }
                if (delta != 0) {
                    mismatch++;
                }
                if (delta > worst) {
                    worst = delta;
                }
            }
        }
    }

    /* The int8 fully-connected seam, on the same terms: does it exist in this build, and does it
     * agree with the contract written out here?
     *
     * The seam carries the **resolved** Q0.31 pair rather than scales (the graph turned the ratio
     * into that pair once), so the reference reconstructs the ratio it denotes and rounds
     * half-away-from-zero -- the definition the library states, written again so the comparison is
     * not the library against itself.
     *
     * int8 全连接接缝，按同样的标准：它在这次构建里存在吗？与这里写出来的契约一致吗？
     *
     * 接缝带的是**已解析**的 Q0.31 对而不是尺度（图层已经把比率算成这对数一次），所以参考还原它
     * 表示的比率并按半远离零舍入——库写明的定义，在这里再写一遍，免得变成库跟自己比。 */
    const uint32_t fc_terms = 24U;
    const uint32_t fc_out_c = 5U;
    int8_t fc_input[24];
    int8_t fc_filter[5 * 24];
    int8_t fc_got[5];
    int8_t fc_want[5];
    for (uint32_t i = 0U; i < fc_terms; ++i) {
        fc_input[i] = (int8_t)((int)((i * 29U) % 199U) - 99);
    }
    for (uint32_t i = 0U; i < fc_out_c * fc_terms; ++i) {
        fc_filter[i] = (int8_t)((int)((i * 41U) % 181U) - 90);
    }
    infr_quant fc_quant;
    memset(&fc_quant, 0, sizeof(fc_quant));
    infr_quant_set_requant(&fc_quant, 0.00037);
    const double fc_ratio =
        ((double)fc_quant.requant_multiplier_q31 / 2147483648.0) * ldexp(1.0, (int)fc_quant.requant_shift);
    for (uint32_t oc = 0U; oc < fc_out_c; ++oc) {
        double acc = 0.0;
        for (uint32_t t = 0U; t < fc_terms; ++t) {
            acc += (double)fc_input[t] * (double)fc_filter[(oc * fc_terms) + t];
        }
        double q = acc * fc_ratio;
        q = q >= 0.0 ? floor(q + 0.5) : ceil(q - 0.5);
        q += (double)kOutputZeroPoint;
        if (q < -128.0) {
            q = -128.0;
        }
        if (q > 127.0) {
            q = 127.0;
        }
        fc_want[oc] = (int8_t)q;
    }
    const uint32_t fc_scratch_bytes = infr_backend_fc_i8_scratch_bytes(fc_terms, fc_out_c);
    unsigned fc_mismatch = 0U;
    int fc_worst = -1;
    int fc_status = -1;
    if (fc_scratch_bytes != 0U && fc_scratch_bytes <= sizeof(int32_t) * 64U) {
        static int32_t fc_scratch[64];
        infr_backend_fc_i8_args fc_args = {0};
        fc_args.input = fc_input;
        fc_args.filter = fc_filter;
        fc_args.bias = NULL;
        fc_args.output = fc_got;
        fc_args.terms = fc_terms;
        fc_args.out_c = fc_out_c;
        fc_args.multiplier_q31 = fc_quant.requant_multiplier_q31;
        fc_args.shift = fc_quant.requant_shift;
        fc_args.output_zero_point = kOutputZeroPoint;
        fc_args.scratch = fc_scratch;
        fc_args.scratch_bytes = (uint32_t)sizeof(fc_scratch);
        fc_status = (int)infr_backend_fc_i8(&fc_args);
        if (fc_status == 0) {
            fc_worst = 0;
            for (uint32_t i = 0U; i < fc_out_c; ++i) {
                int delta = (int)fc_got[i] - (int)fc_want[i];
                if (delta < 0) {
                    delta = -delta;
                }
                if (delta != 0) {
                    fc_mismatch++;
                }
                if (delta > fc_worst) {
                    fc_worst = delta;
                }
            }
        }
    }

    /* The runner forwards a guest's stdout only when the run fails, so a passing run's numbers
     * travel through a file -- the same reason the chain driver writes one.
     *
     * 运行器只在失败时转发 guest 的 stdout，所以通过的那次运行的数字走文件——与链驱动写文件
     * 同一个理由。 */
    FILE* report = fopen("probe.txt", "w");
    if (report != NULL) {
        /* `infr_backend_present` is printed as `cmsis_marker` because that is what it is today:
         * its only definition lives in `cmsis_nn.c`, so it answers 0 in an XNNPACK build even
         * though the int8 seam below is the vendor body. The harness gates on `seam`, not on it.
         *
         * `infr_backend_present` 以 `cmsis_marker` 的名字打印，因为它今天就是这个：唯一定义在
         * `cmsis_nn.c`，所以在 XNNPACK 构建里它答 0，哪怕下面的 int8 接缝就是厂商体。量具的门
         * 卡在 `seam` 上，不在它上面。 */
        (void)fprintf(report,
                      "cmsis_marker=%d seam=%u status=%d mismatch=%u worst=%d fc_seam=%u "
                      "fc_status=%d fc_mismatch=%u fc_worst=%d\n",
                      infr_backend_present(), (unsigned)scratch_bytes, status, mismatch, worst,
                      (unsigned)fc_scratch_bytes, fc_status, fc_mismatch, fc_worst);
        (void)fclose(report);
    }
    (void)printf(
        "[probe-i8] cmsis_marker=%d seam=%u status=%d mismatch=%u worst=%d fc_seam=%u fc_status=%d "
        "fc_mismatch=%u fc_worst=%d\n",
        infr_backend_present(), (unsigned)scratch_bytes, status, mismatch, worst, (unsigned)fc_scratch_bytes,
        fc_status, fc_mismatch, fc_worst);
    return 0;
}
