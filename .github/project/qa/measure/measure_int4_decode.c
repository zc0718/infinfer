/* P5.2 probe: what does int4 weight decoding cost on top of an int8 dot?
 *
 * Why: PLAN-G7-BATCH §7.3 models C2 (int4 weights) as half of C1's payload, and §7.4's R-b rule
 * refuses to start work unless the measured decode增量 is small enough to leave an ROI ≥ 1. This
 * file supplies that one number on the same instrument as every other row: instructions, counted as
 * the difference between a build that runs the body once and one that runs it four times.
 *
 * 为什么要有它：§7.3 把 C2（int4 权重）建模成 C1 载荷的一半，而 §7.4 的 R-b 规则要求"解码增量"
 * 先量出来才决定开不开工。本文件用与其它所有行同一把尺（指令数，1 次 vs 4 次取差/3）给出那一个数。
 *
 * Three bodies, same arithmetic and the same checksum:
 *   mode 0  int8 weights, row-major          (what ships today)
 *   mode 1  int4 weights, packed 2/byte      (C2: offset-8 nibbles, unpacked in the loop)
 *   mode 2  fp32 weights                     (C0, the reference point)
 *
 * 三个体、同一份算术与同一个校验和：mode 0 是今天出货的 int8 行主序；mode 1 是 C2 的 int4 两元素/字节；
 * mode 2 是 fp32 的 C0 参照点。
 *
 * Not a kernel and not shipped: nothing here is registered in `matrix.yml`, and no layout is written
 * into a blob. It exists to price C2 before anyone touches the format.
 * 它不是内核、也不出货：`matrix.yml` 里没有它，也没有任何布局被写进 blob。它存在的唯一目的是在
 * 有人动格式之前先把 C2 定价。
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if !defined(__ARM_NEON)
int main(void) {
    printf("needs NEON\n");
    return 2;
}
#else
#include <arm_neon.h>

#define K 576U
#define ROWS 64U

static int8_t x[K];
static float xf[K];
static int8_t w8[ROWS * K];
static uint8_t w4[ROWS * K / 2U];
static float wf[ROWS * K];
static int32_t out[ROWS];
static volatile uint32_t sink;

/* mode 3 works on the **shipped** shape: the packed matrix is decoded into a float buffer first
 * (`dequantize_i4`), and the ordinary f32 dot runs over that buffer afterwards. Modes 0..2 all fuse
 * the decode into the loop or never decode at all, so none of them prices what a customer's graph
 * actually does -- two nodes, one materialised matrix.
 *
 * mode 3 跑的是**出货**形状：打包矩阵先被解进一块 float 缓冲（`dequantize_i4`），随后普通的 f32
 * 点积在那块缓冲上跑。mode 0..2 要么把解码融进循环、要么根本不解码，所以它们都没给客户图真正做的
 * 事定价——两个节点、一份物化后的矩阵。
 */
static float wdec[ROWS * K];
#define GROUP 32U
static float group_scale[ROWS * K / GROUP];

#ifndef MODE
#define MODE 0
#endif
#ifndef REPS
#define REPS 1
#endif
/* How many activation rows share one decoded matrix. The shipped graph decodes **once** and then
 * runs `fc` per row, so this is the knob that decides whether the decode is amortised -- and the
 * reason the reading has to be taken at more than one value of it.
 *
 * 多少行激活共用一份解出来的矩阵。出货图**只解一次**，然后按行跑 `fc`，所以这个旋钮决定解码是否被
 * 摊薄——也正是读数必须在不止一个取值上取的原因。 */
#ifndef BATCH
#define BATCH 1
#endif

/* mode 0: int8 weights, one row at a time, sixteen elements per pass. */
static void run_i8(void) {
    uint32_t r;
    for (r = 0; r < ROWS; ++r) {
        const int8_t *wp = w8 + (size_t)r * K;
        int32x4_t acc = vdupq_n_s32(0);
        uint32_t i = 0U;
        for (; i + 16U <= K; i += 16U) {
            const int8x16_t vx = vld1q_s8(x + i);
            const int8x16_t vw = vld1q_s8(wp + i);
            const int16x8_t xlo = vmovl_s8(vget_low_s8(vx));
            const int16x8_t xhi = vmovl_s8(vget_high_s8(vx));
            const int16x8_t wlo = vmovl_s8(vget_low_s8(vw));
            const int16x8_t whi = vmovl_s8(vget_high_s8(vw));
            acc = vmlal_s16(acc, vget_low_s16(xlo), vget_low_s16(wlo));
            acc = vmlal_high_s16(acc, xlo, wlo);
            acc = vmlal_s16(acc, vget_low_s16(xhi), vget_low_s16(whi));
            acc = vmlal_high_s16(acc, xhi, whi);
        }
        out[r] = vaddvq_s32(acc);
    }
}

/* mode 1: int4 weights packed two per byte, nibbles stored offset by 8 (so 0..15 is -8..7).
 * The unpack is `and`/`shr`/`zip` plus one `sub` for the offset, then the same widening and
 * multiply-accumulate the int8 body uses -- the only difference C2 is allowed to have.
 * 每字节两个 int4、以 8 为偏移（0..15 即 -8..7）。解包是 and/shr/zip 加一次减偏移，之后与 int8 体
 * 完全相同的加宽与乘加——C2 允许有的差别只有这一处。 */
static void run_i4(void) {
    const uint8x16_t mask = vdupq_n_u8(0x0FU);
    const uint8x16_t eight = vdupq_n_u8(8U);
    uint32_t r;
    for (r = 0; r < ROWS; ++r) {
        const uint8_t *wp = w4 + (size_t)r * K / 2U;
        int32x4_t acc = vdupq_n_s32(0);
        uint32_t i = 0U;
        for (; i + 32U <= K; i += 32U) {
            const uint8x16_t packed = vld1q_u8(wp + i / 2U);
            const uint8x16_t lo = vsubq_u8(vandq_u8(packed, mask), eight);
            const uint8x16_t hi = vsubq_u8(vshrq_n_u8(packed, 4), eight);
            const uint8x16x2_t zipped = vzipq_u8(lo, hi);
            const int8x16_t vw0 = vreinterpretq_s8_u8(zipped.val[0]);
            const int8x16_t vw1 = vreinterpretq_s8_u8(zipped.val[1]);
            const int8x16_t vx0 = vld1q_s8(x + i);
            const int8x16_t vx1 = vld1q_s8(x + i + 16U);
            const int16x8_t x0lo = vmovl_s8(vget_low_s8(vx0));
            const int16x8_t x0hi = vmovl_s8(vget_high_s8(vx0));
            const int16x8_t x1lo = vmovl_s8(vget_low_s8(vx1));
            const int16x8_t x1hi = vmovl_s8(vget_high_s8(vx1));
            const int16x8_t w0lo = vmovl_s8(vget_low_s8(vw0));
            const int16x8_t w0hi = vmovl_s8(vget_high_s8(vw0));
            const int16x8_t w1lo = vmovl_s8(vget_low_s8(vw1));
            const int16x8_t w1hi = vmovl_s8(vget_high_s8(vw1));
            acc = vmlal_s16(acc, vget_low_s16(x0lo), vget_low_s16(w0lo));
            acc = vmlal_high_s16(acc, x0lo, w0lo);
            acc = vmlal_s16(acc, vget_low_s16(x0hi), vget_low_s16(w0hi));
            acc = vmlal_high_s16(acc, x0hi, w0hi);
            acc = vmlal_s16(acc, vget_low_s16(x1lo), vget_low_s16(w1lo));
            acc = vmlal_high_s16(acc, x1lo, w1lo);
            acc = vmlal_s16(acc, vget_low_s16(x1hi), vget_low_s16(w1hi));
            acc = vmlal_high_s16(acc, x1hi, w1hi);
        }
        out[r] = vaddvq_s32(acc);
    }
}

/* mode 2: fp32 weights, four per pass. */
static void run_f32(void) {
    uint32_t r;
    for (r = 0; r < ROWS; ++r) {
        const float *wp = wf + (size_t)r * K;
        float32x4_t acc = vdupq_n_f32(0.0F);
        uint32_t i = 0U;
        for (; i + 4U <= K; i += 4U) {
            acc = vmlaq_f32(acc, vld1q_f32(xf + i), vld1q_f32(wp + i));
        }
        out[r] = (int32_t)vaddvq_f32(acc);
    }
}

/* mode 3: decode into floats, then the f32 dot. The decode pass is branch-free scalar work with a
 * per-group scale load -- which is what `infr_dequantize_i4` does, and the reason its cost is paid
 * once per weight rather than once per weight per row.
 *
 * mode 3：先解成 float，再跑 f32 点积。解码那一趟是无分支的标量活，加一次逐组 scale 读取——这正是
 * `infr_dequantize_i4` 做的事，也是它的代价按**每个权重一次**（而不是每个权重每行一次）付的原因。 */
static void decode_i4(void) {
    uint32_t i;
    for (i = 0U; i < ROWS * K; ++i) {
        const uint32_t shift = (i & 1U) != 0U ? 4U : 0U;
        const int32_t code = (int32_t)((w4[i / 2U] >> shift) & 0x0FU) - 8;
        wdec[i] = (float)code * group_scale[i / GROUP];
    }
}

static void run_i4_then_f32(void) {
    uint32_t r;
    uint32_t b;
    decode_i4();
    /* The same decoded matrix serves `BATCH` activation rows: decoding once and reusing is what the
     * graph does (one `dequantize_i4` node, then `fc` per row), so this loop is the shape the plan
     * proposes to amortise.
     *
     * 同一份解出来的矩阵服务 `BATCH` 行激活：解一次、反复用，正是图做的事（一个 `dequantize_i4`
     * 节点，然后按行 `fc`），所以这个循环就是计划想摊薄的那个形状。 */
    for (b = 0U; b < BATCH; ++b) {
        for (r = 0; r < ROWS; ++r) {
            const float *wp = wdec + (size_t)r * K;
            float32x4_t acc = vdupq_n_f32(0.0F);
            uint32_t i = 0U;
            for (; i + 4U <= K; i += 4U) {
                acc = vmlaq_f32(acc, vld1q_f32(xf + i), vld1q_f32(wp + i));
            }
            out[r] = out[r] + (int32_t)vaddvq_f32(acc);
        }
    }
}

int main(void) {
    uint32_t i;
    long rep;
    for (i = 0; i < K; ++i) {
        x[i] = (int8_t)((int)(i % 17U) - 8);
        xf[i] = (float)x[i];
    }
    for (i = 0; i < ROWS * K; ++i) {
        w8[i] = (int8_t)((int)(i % 15U) - 7);
        wf[i] = (float)w8[i];
        /* Nibbles: pairs (2k, 2k+1) -> low, high, offset by 8. */
        if ((i & 1U) == 0U) {
            w4[i / 2U] = (uint8_t)((uint8_t)(w8[i] + 8) & 0x0FU);
        } else {
            w4[i / 2U] = (uint8_t)(w4[i / 2U] | (uint8_t)(((uint8_t)(w8[i] + 8) & 0x0FU) << 4));
        }
    }
    /* Filled at run time, not folded from a literal: a `1.0F` the compiler can see would collapse the
     * per-group multiply out of the decode pass and price a decode nobody ships.
     *
     * 运行时填，不从字面量折叠：编译器看得见的 `1.0F` 会把逐组乘法从解码那一趟里抹掉，量到的是一个
     * 没人出货的解码。 */
    for (i = 0; i < ROWS * K / GROUP; ++i) {
        group_scale[i] = 1.0F;
    }
    for (rep = 0; rep < REPS; ++rep) {
#if MODE == 0
        run_i8();
#elif MODE == 1
        run_i4();
#elif MODE == 3
        run_i4_then_f32();
#else
        run_f32();
#endif
    }
    sink = (uint32_t)out[0];
    printf("mode=%d reps=%ld out0=%d out63=%d sum=%d\n", MODE, (long)REPS, out[0], out[ROWS - 1], (int)sink);
    return 0;
}
#endif
