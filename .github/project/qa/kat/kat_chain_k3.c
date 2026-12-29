// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include "kat_chain_k3.h"
// Conan::ImportEnd

/*
 * The cell table is generated from `src/kernel/matrix.yml` for the one tier this image was built
 * for, so the chain cannot claim a cell the matrix does not and cannot skip one the matrix does.
 * `KAT_K3_REGISTER` comes from the same header: the register function of that tier only, because
 * the other tiers' sources are not linked into this image.
 *
 * 格表由 `matrix.yml` 生成，只含本镜像那一个档位，因此链既不能多声称也不能少测。
 * `KAT_K3_REGISTER` 同样来自生成的头，只调该档位的注册函数——其余档位的源不在本镜像里。
 */
#include "generated/kat_k3_cells.h"

/* 257 elements of fp32 in four buffers is ~4 KB of static storage: no heap on bare metal, and the
 * M-profile boards this runs on have megabytes of RAM. 263 is deliberately not a power of two so
 * a body that assumes one shows up.
 *
 * 四个 fp32 缓冲共约 4 KB 静态存储：裸机不用堆，而这些 M 档板有兆级 RAM。257 故意不是 2 的幂，
 * 好让"假设长度是 2 的幂"的实现暴露出来。 */
#define K3_MAX 257u

static const unsigned k3_lengths[] = {0u, 1u, 3u, 4u, 5u, 7u, 8u, 9u, 16u, 17u, 64u, K3_MAX};
#define K3_LENGTH_COUNT (sizeof k3_lengths / sizeof k3_lengths[0])

static float g_x[K3_MAX];
static float g_w[K3_MAX];
static float g_fa[K3_MAX];
static float g_fb[K3_MAX];
static int8_t g_xi[K3_MAX];
static int8_t g_wi[K3_MAX];
static int8_t g_qa[K3_MAX];
static int8_t g_qb[K3_MAX];
static int16_t g_xs[K3_MAX];
static int16_t g_ws[K3_MAX];
static int16_t g_sa[K3_MAX];
static int16_t g_sb[K3_MAX];
/* The accumulator cell's answer is an int32, not a byte: `dot` stops before the requantisation so
 * a convolution can add a bias first, which means the value the chain compares is wider than any
 * of the other cells' outputs.
 *
 * 累加器格的答案是 int32 而不是一字节：`dot` 停在再量化之前，好让卷积先把偏置加上，因此本链
 * 要比的值比其它任何格的输出都宽。 */
static int32_t g_ia[K3_MAX];
static int32_t g_ib[K3_MAX];
/* `requant` reads an int32 accumulator, so it needs its own input: `g_ia` is `dot`'s answer and the
 * two cells would overwrite each other's corpus.
 *
 * `requant` 读的是 int32 累加器，所以本格要有自己的输入：`g_ia` 是 `dot` 的答案，两者共用会互相覆盖
 * 语料。 */
static int32_t g_ra[K3_MAX];
static uint16_t g_xh[K3_MAX];
static uint16_t g_wh[K3_MAX];
static uint16_t g_fah[K3_MAX];
static uint16_t g_fbh[K3_MAX];
/* `scale` takes one broadcast factor as its second input, so it has to live somewhere. */
static float g_factor;
static uint16_t g_factor_h;

/* How many output elements were actually compared, across the whole run. A cell count alone is not
 * evidence: the first version of this chain reported every cell as compared while comparing nothing
 * inside them, because both rows were handed the same NULL operand. The driver fails the run when
 * this is zero.
 *
 * 真正被比较过的输出元素个数。只看格数不算证据：本链第一版"比较了每一格"却一个元素都没比——两个
 * 行都收到了同一个 NULL 操作数。这个数为 0 时驱动直接判失败。 */
static unsigned long g_elements_compared;

/* One binary32, compared as bits. Elementwise cells do exactly one IEEE operation, so the verdict
 * really is bit equality -- and comparing bits rather than `==` keeps +0.0 and -0.0 distinct,
 * which is the difference the reference's `x > 0 ? x : 0` is there to produce.
 *
 * 按位比较一个 binary32。逐元素格只做一次 IEEE 运算，所以判据就是位相等；用位而不是 `==`
 * 还能把 +0.0 与 -0.0 区分开，而这正是参考里 `x > 0 ? x : 0` 要产生的差别。 */
static int bits_equal(float a, float b) {
    uint32_t x;
    uint32_t y;
    memcpy(&x, &a, sizeof x);
    memcpy(&y, &b, sizeof y);
    return x == y;
}

/* Without libm, inspect the exponent bits instead of `v - v`: all-ones exponent means
 * infinity or NaN, and every other exponent is finite. */
static int is_finite_bits(float v) {
    uint32_t x;
    memcpy(&x, &v, sizeof x);
    return (x & 0x7F800000U) != 0x7F800000U;
}

/* Relative window for the accumulating cells. The measured worst cases on the targets this runs on
 * are fc 1.024e-06 and sum 1.756e-06 (gaps G-57, G-60), so 4e-06 sits above them rather than being
 * a number chosen to make the run pass. A `1.0` floor keeps it from becoming an absolute-zero test
 * on tiny values, where a relative bound says nothing.
 *
 * 累加类格的相对窗口。本链运行的目标上实测最差为 fc 1.024e-06、sum 1.756e-06（gaps G-57/G-60），
 * 4e-06 在它们之上，而不是"调到能过"的数。以 1.0 兜底，避免在极小值上退化成绝对零判据。 */
static int within_window(float a, float b) {
    /* A relative window says nothing about infinity or NaN: `|inf - inf|` is NaN, and
     * `NaN <= x` is false, so a cell that legitimately answers `inf` (rsqrt at zero) would be
     * reported as a disagreement with itself. For non-finite values the only honest verdict is
     * bit equality -- which is also what both rows produce here (`+inf`, and the canonical
     * quiet NaN for negative inputs).
     *
     * 相对窗口对无穷与 NaN 什么也没说：`|inf - inf|` 是 NaN，而 `NaN <= x` 为假，于是
     * 一个合法地回答 `inf` 的格（零点的 rsqrt）会被报成"与自己不一致"。非有限值上唯一
     * 诚实的判据是逐位相等——两行在这里也正是这么答的（`+inf`，负输入给规范静默 NaN）。 */
    /* `isfinite` is out: the chain links without libm on purpose (the images are already as
     * small as the linker can make them). Test the exponent bits directly: a finite value has an
     * exponent other than all ones, which covers both infinity and NaN without libm.
     *
     * 不用 `isfinite`：本链刻意不链接 libm（镜像已经压到链接器能压的最小）。直接检查指数位：
     * 有限值的指数位不是全 1，这样无需 libm 也同时覆盖无穷与 NaN。 */
    if (!is_finite_bits(a) || !is_finite_bits(b)) {
        return bits_equal(a, b);
    }
    float d = a > b ? a - b : b - a;
    float m = a > b ? a : b;
    if (m < 0.0f) {
        m = -m;
    }
    if (m < 1.0f) {
        m = 1.0f;
    }
    return d <= (float)KAT_K3_WINDOW * m;
}

/* Deterministic corpus, built the same way on every target from integer maths only: the LCG state
 * is exact, the division by 1000 is exact in binary32 for these magnitudes, so no target can
 * disagree about the input and blame the kernel.
 *
 * 确定性语料：只用整数运算在同一套规则下生成，LCG 状态精确、除以 1000 在这些量级上于 binary32
 * 中精确，因此没有目标会对输入产生分歧、再把责任推给内核。 */
static void build_corpus(void) {
    uint32_t s = 12345u;
    unsigned i;
    for (i = 0; i < K3_MAX; ++i) {
        int32_t v;
        s = s * 1664525u + 1013904223u;
        v = (int32_t)((s >> 9) % 4001u) - 2000;
        g_x[i] = (float)v / 1000.0f;
        s = s * 1664525u + 1013904223u;
        v = (int32_t)((s >> 9) % 4001u) - 2000;
        g_w[i] = (float)v / 1000.0f;
    }
    /* The corners a vector body can get wrong: the int8 extremes and the int16 extremes, plus -1
     * and 0 so a signed compare against zero is exercised.
     *
     * 向量实现容易搞错的角：int8/int16 的极值，加上 -1 与 0，好让"与零的有符号比较"被走到。 */
    g_xi[0] = INT8_MIN;
    g_wi[0] = INT8_MIN;
    g_xi[1] = INT8_MAX;
    g_wi[1] = INT8_MAX;
    g_xi[2] = -1;
    g_wi[2] = 1;
    g_xs[0] = INT16_MIN;
    g_ws[0] = INT16_MIN;
    g_xs[1] = INT16_MAX;
    g_ws[1] = INT16_MAX;
    g_xs[2] = -1;
    g_ws[2] = 1;
    for (i = 3; i < K3_MAX; ++i) {
        g_xi[i] = (int8_t)((int32_t)((i * 37u) % 255u) - 127);
        g_wi[i] = (int8_t)((int32_t)((i * 91u + 7u) % 255u) - 127);
        g_xs[i] = (int16_t)((int32_t)((i * 911u) % 65533u) - 32766);
        g_ws[i] = (int16_t)((int32_t)((i * 131u + 29u) % 65533u) - 32766);
    }
    /* `requant` reads int32 accumulators, so it needs its own extremes: both ends of the type, where
     * the Q0.31 multiply and the positive pre-shift saturate, plus a spread wide enough to cross the
     * int8 clamp in both directions. A corpus of zeros would let both rows agree on a constant.
     *
     * `requant` 读 int32 累加器，因此要有自己的极值：类型的两端（Q0.31 乘与正移位在这里饱和），再加上
     * 一个宽到能双向跨过 int8 钳位的分布。若语料全为零，两行会在一个常数上“一致”。 */
    g_ra[0] = INT32_MAX;
    g_ra[1] = INT32_MIN;
    g_ra[2] = 0;
    g_ra[3] = -1;
    for (i = 4; i < K3_MAX; ++i) {
        g_ra[i] = (int32_t)((i * 7919u) % 400000u) - 200000;
    }
    g_factor = 1.75f;
    for (i = 0; i < K3_MAX; ++i) {
        g_xh[i] = infr_f16_from_f32(g_x[i]);
        g_wh[i] = infr_f16_from_f32(g_w[i]);
    }
    g_factor_h = infr_f16_from_f32(g_factor);
}

/* Two parameter sets per dtype: one that keeps the result inside the dtype (so the verdict is about
 * arithmetic) and one that saturates it (so the verdict is also about the clamp). The saturation
 * corners themselves are pinned exactly by the host unit tests
 * (`KernelParityFcInt8/AppliesMultiplierAndZeroPointThenClamps`); what this adds is that both tiers
 * saturate **the same way** on the same target.
 *
 * The first multiplier is chosen from the corpus, not by taste. This chain's int8 dot accumulates
 * 0..63,344 and the int16 one 0..1.35e10, so 1e-3 and 1e-8 map those ranges onto the int8/int16
 * ranges with resolution. The earlier value of 1e-6 for **both** made the comparison blind: a
 * structural error of 168,962 in the int8 accumulator still rounded to the same byte (3), which is
 * how a deliberately broken arm_neon body first passed here. A comparison that cannot see a 169k
 * difference is not a comparison.
 *
 * 每种 dtype 两组参数：一组让结果落在 dtype 内（判算术），一组直接饱和（判钳位）。饱和角本身由宿主
 * 单测精确钉住（`KernelParityFcInt8/...`）；这里补的是两个档位在**同一目标上以同样方式**饱和。
 * 第一个乘数是**按语料量出来的**，不是随手取的：本链 int8 点积累积到 0..63,344、int16 到 0..1.35e10，
 * 1e-3 与 1e-8 把这些范围映射进 int8/int16 且保有分辨率。原先两者都用 1e-6，比较是**瞎的**：
 * int8 累积器上 168,962 的结构性误差仍然舍入到同一个字节（3）——这正是我故意写坏的 arm_neon
 * 体第一次在这里通过的原因。看不出 16.9 万差异的比较不算比较。 */
static const float k3_multipliers_int8[2] = {1.0e-3f, 1.0e6f};
static const float k3_multipliers_int16[2] = {1.0e-8f, 1.0e6f};
#define K3_MULT_COUNT 2u

static float k3_multiplier_for(infr_dtype dtype, unsigned pass) {
    /* fp32 conversions (`quantize`) take the fp32 row of the int8 table: their scales are applied to
     * O(1) inputs, not to an accumulator, so 1e-3 and 1e6 bracket the useful range the same way. */
    return (dtype == INFR_DTYPE_I16) ? k3_multipliers_int16[pass] : k3_multipliers_int8[pass];
}

static void fill_quant(infr_quant *q, float multiplier) {
    q->kind = INFR_QUANT_PER_TENSOR;
    q->scale = 1.0f;
    q->zero_point = 3;
    q->requant_multiplier = multiplier;
}

/* `requant` needs the *resolved* pair, not the ratio: `fill_quant` leaves the Q0.31 multiplier and
 * the shift at zero, and a zero multiplier maps every element to the zero point -- both rows would
 * agree on a constant and the chain would compare nothing. The two passes therefore pick one shift
 * on each side of zero, because `multiply_by_q31` computes the positive-shift case in a different
 * order (multiply before the high multiply) and a chain that only ever saw one side would not
 * notice a body that got the other one wrong.
 *
 * `requant` 要的是**已解析**的乘子对，不是比率：`fill_quant` 把 Q0.31 乘子与移位留在 0，而乘子为 0
 * 会把每个元素都映到零点——两行在一个常数上“一致”，链等于什么都没比较。所以两轮分别取零两侧的移位：
 * `multiply_by_q31` 对正移位走的是另一种运算顺序（先乘后取高位），只看一侧的链发现不了把另一侧
 * 写错的体。 */
static void fill_requant(infr_quant *q, unsigned pass) {
    q->kind = INFR_QUANT_PER_TENSOR;
    q->scale = 1.0f;
    q->zero_point = 3;
    q->requant_multiplier = 1.0f;
    if (pass == 0u) {
        q->requant_multiplier_q31 = 1518500249; /* ~0.7071 */
        q->requant_shift = -3;
    } else {
        q->requant_multiplier_q31 = 1073741824; /* 0.5 */
        q->requant_shift = 2;
    }
}

/* Compare one cell at one length. Returns 1 when the two rows agree, 0 when they do not.
 *
 * The conversion cells (quantize, dequantize) do not share their input and output dtype, which is
 * why the dtypes are derived here rather than read from the cell: everything else keeps one dtype
 * end to end.
 *
 * 比较一格在一个长度上的结果。两行一致返回 1，否则 0。转换类（quantize/dequantize）的输入与输出
 * dtype 不同，所以这里按调用形态**推导**两端 dtype，而不是照读格里的那一个——其余形态两端同 dtype。 */
static int compare_at(const kat_k3_cell *cell, const infr_kernel_desc *ref, const infr_kernel_desc *row, unsigned n) {
    const void *in_ref[2] = {0, 0};
    const void *in_row[2] = {0, 0};
    void *out_ref[1];
    void *out_row[1];
    /* Zeroed, not just filled: `fill_quant` writes four fields and a kernel that reads a
     * fifth would be reading whatever was on the stack -- the same value on both arms only by
     * luck. Zero is the record a caller gets from `infr_quant_set_requant` for every field it
     * does not resolve.
     *
     * 先清零再填：`fill_quant` 只写四个字段，内核要是读第五个，读到的就是栈上原来的东西——
     * 两臂恰好读到同一个值纯属运气。零正是调用方从 `infr_quant_set_requant` 那里拿到的、
     * 每个它没有解析的字段的值。 */
    infr_quant q = {0};
    infr_status sa;
    infr_status sb;
    unsigned i;
    unsigned count;
    int in_i8 = (cell->dtype == INFR_DTYPE_I8);
    int out_i8 = in_i8;
    int in_i16 = (cell->dtype == INFR_DTYPE_I16);
    int out_i16 = in_i16;
    int in_f16 = (cell->dtype == INFR_DTYPE_F16);
    int out_f16 = in_f16;

    /* A conversion cell reads one dtype and writes the other. */
    if (cell->call == KAT_K3_CALL_QUANTIZE) {
        in_i8 = 0;
        in_i16 = 0;
        in_f16 = 0;
        out_i8 = 1;
        out_f16 = 0;
    } else if (cell->call == KAT_K3_CALL_DEQUANTIZE) {
        in_i8 = 1;
        in_i16 = 0;
        in_f16 = 0;
        out_i8 = 0;
        out_i16 = 0;
        out_f16 = 0;
    } else if (cell->call == KAT_K3_CALL_REQUANT) {
        /* int32 in, int8 out: the widest input and the narrowest output of any cell here. */
        in_i8 = 0;
        in_i16 = 0;
        in_f16 = 0;
        out_i8 = 1;
        out_i16 = 0;
        out_f16 = 0;
    }

    /* Dot products accumulate, so every distinct parameter set is its own comparison. */
    unsigned passes = (cell->call == KAT_K3_CALL_DOT_Q || cell->call == KAT_K3_CALL_QUANTIZE ||
                       cell->call == KAT_K3_CALL_DEQUANTIZE || cell->call == KAT_K3_CALL_REQUANT)
                          ? (unsigned)K3_MULT_COUNT
                          : 1u;
    unsigned pass;
    for (pass = 0; pass < passes; ++pass) {
        if (cell->call == KAT_K3_CALL_REQUANT) {
            fill_requant(&q, pass);
        } else {
            fill_quant(&q, k3_multiplier_for(cell->dtype, pass));
        }

        switch (cell->call) {
        case KAT_K3_CALL_BINARY:
            /* Two real operands. Handing `add` a NULL second input made both rows refuse, and two
             * refusals compare equal -- the first version of this chain passed every cell without
             * comparing an element. */
            if (in_f16) {
                in_ref[0] = g_xh;
                in_ref[1] = g_wh;
                in_row[0] = g_xh;
                in_row[1] = g_wh;
            } else {
                in_ref[0] = g_x;
                in_ref[1] = g_w;
                in_row[0] = g_x;
                in_row[1] = g_w;
            }
            break;
        case KAT_K3_CALL_SCALE:
            if (in_f16) {
                in_ref[0] = g_xh;
                in_ref[1] = &g_factor_h;
                in_row[0] = g_xh;
                in_row[1] = &g_factor_h;
            } else {
                in_ref[0] = g_x;
                in_ref[1] = &g_factor;
                in_row[0] = g_x;
                in_row[1] = &g_factor;
            }
            break;
        case KAT_K3_CALL_DOT:
            if (in_f16) {
                in_ref[0] = g_xh;
                in_ref[1] = g_wh;
                in_row[0] = g_xh;
                in_row[1] = g_wh;
            } else {
                in_ref[0] = g_x;
                in_ref[1] = g_w;
                in_row[0] = g_x;
                in_row[1] = g_w;
            }
            break;
        case KAT_K3_CALL_DOT_Q:
            if (in_i8) {
                in_ref[0] = g_xi;
                in_ref[1] = g_wi;
                in_row[0] = g_xi;
                in_row[1] = g_wi;
            } else {
                in_ref[0] = g_xs;
                in_ref[1] = g_ws;
                in_row[0] = g_xs;
                in_row[1] = g_ws;
            }
            break;
        case KAT_K3_CALL_DOT_ACC:
            /* int8 operands, no parameters: `dot` does not requantize, and passing a quant would only
             * prove that it ignores one.
"
             *
"
             * int8 操作数、不带参数：`dot` 不做再量化，传一个 quant 只能证明它会忽略它。 */
            in_ref[0] = g_xi;
            in_ref[1] = g_wi;
            in_row[0] = g_xi;
            in_row[1] = g_wi;
            break;
        case KAT_K3_CALL_QUANTIZE:
            in_ref[0] = g_x;
            in_row[0] = g_x;
            break;
        case KAT_K3_CALL_DEQUANTIZE:
            in_ref[0] = g_xi;
            in_row[0] = g_xi;
            break;
        case KAT_K3_CALL_REQUANT:
            /* No bias: the cell is compared with the optional operand absent, which is the shape a
             * pointwise convolution reaches. A bias would exercise the same add on both rows, so it
             * would not separate them.
             *
             * 不带偏置：本格比较的是“可选操作数缺席”的形状，也就是逐点卷积会走的那一条。带偏置只是
             * 在两行上各做同一个加法，分不开它们。 */
            in_ref[0] = g_ra;
            in_row[0] = g_ra;
            break;
        default:
            if (in_i8) {
                in_ref[0] = g_xi;
                in_row[0] = g_xi;
            } else if (in_i16) {
                in_ref[0] = g_xs;
                in_row[0] = g_xs;
            } else if (in_f16) {
                in_ref[0] = g_xh;
                in_row[0] = g_xh;
            } else {
                in_ref[0] = g_x;
                in_row[0] = g_x;
            }
            break;
        }

        if (cell->call == KAT_K3_CALL_DOT_ACC) {
            out_ref[0] = g_ia;
            out_row[0] = g_ib;
        } else if (out_i8) {
            out_ref[0] = g_qa;
            out_row[0] = g_qb;
        } else if (out_i16) {
            out_ref[0] = g_sa;
            out_row[0] = g_sb;
        } else if (out_f16) {
            out_ref[0] = g_fah;
            out_row[0] = g_fbh;
        } else {
            out_ref[0] = g_fa;
            out_row[0] = g_fb;
        }

        {
            /* Every quantised entry point takes the resolved parameters; the rest take NULL. */
            /* Every quantised entry point takes the resolved parameters. That includes the
             * quantised **binary** cell: `add/i8` refuses a NULL record by contract (both bodies
             * open with "the record is the whole precondition"), so feeding it one made both rows
             * refuse -- and the chain calls a matching pair of refusals at a non-zero length a
             * failure, which is how the k3 chain sat red on aarch64 for `add/i8` at every length
             * (gaps G-634). The unquantised cells still get NULL, and `dot/i8` keeps the NULL it
             * has always been given: that row reads `channel_count`, and the chain leaves it zero.
             *
             * 每个量化入口都接收解析好的参数——包括量化的**二元**格：`add/i8` 按契约拒绝 NULL
             * 记录（两个体的开头都写着"记录就是全部前提"），于是两行都拒绝，而链把「非零长度上
             * 成对的拒绝」判为失败——`add/i8` 在 aarch64 上每个长度都红的原因就在这里（gaps
             * G-633）。未量化的格仍拿 NULL，`dot/i8` 也保持它一直拿的 NULL：那一行会读
             * `channel_count`，而链把它留成零。 */
            const int quantised_binary =
                (cell->call == KAT_K3_CALL_BINARY && cell->quant_kind != INFR_QUANT_NONE) ? 1 : 0;
            const infr_quant *qp =
                (cell->call == KAT_K3_CALL_DOT_Q || cell->call == KAT_K3_CALL_QUANTIZE ||
                 cell->call == KAT_K3_CALL_DEQUANTIZE || cell->call == KAT_K3_CALL_REQUANT || quantised_binary != 0)
                    ? &q
                    : 0;
            sa = ref->fn(in_ref, out_ref, n, qp);
            sb = row->fn(in_row, out_row, n, qp);
        }
        /* Both refusing is agreement; one refusing is not. Zero length is the usual case here, and
         * the reference rejects it for the reductions, so the status is part of the contract.
         *
         * A refusal at a non-zero length is different: the harness feeds a valid call, so a refusal
         * there means this chain is not measuring the kernel at all. That is exactly how the first
         * version passed with `add` never compared (both rows got a NULL operand, both refused, and
         * the statuses matched), so it is a failure now rather than a skip. */
        if (sa != sb) {
            return 0;
        }
        if (sa != INFR_OK) {
            if (n != 0u) {
                return 0;
            }
            continue;
        }

        /* Only the reduction and dot cells produce a single value; conversions are elementwise. */
        count = (cell->call == KAT_K3_CALL_REDUCE || cell->call == KAT_K3_CALL_DOT || cell->call == KAT_K3_CALL_DOT_Q ||
                 cell->call == KAT_K3_CALL_DOT_ACC)
                    ? 1u
                    : n;
        for (i = 0; i < count; ++i) {
            if (cell->call == KAT_K3_CALL_DOT_ACC) {
                /* Exact integer equality, with the sign included by construction: the accumulator is
                 * the whole answer, so there is nothing to round and nothing to tolerate.
                 *
                 * 精确整数相等，符号天然包含在内：累加器就是全部答案，没有要舍入的东西、也没有可容差
                 * 的余地。 */
                if (g_ia[i] != g_ib[i]) {
                    return 0;
                }
            } else if (out_i8) {
                if (g_qa[i] != g_qb[i]) {
                    return 0;
                }
            } else if (out_i16) {
                if (g_sa[i] != g_sb[i]) {
                    return 0;
                }
            } else if (out_f16) {
                if (cell->cmp_mode == KAT_K3_CMP_BITWISE) {
                    if (g_fah[i] != g_fbh[i]) {
                        return 0;
                    }
                } else if (!within_window(infr_f16_to_f32(g_fah[i]), infr_f16_to_f32(g_fbh[i]))) {
                    return 0;
                }
            } else if (cell->cmp_mode == KAT_K3_CMP_BITWISE) {
                if (!bits_equal(g_fa[i], g_fb[i])) {
                    return 0;
                }
            } else if (!within_window(g_fa[i], g_fb[i])) {
                return 0;
            }
            g_elements_compared += 1ul;
        }
    }
    return 1;
}

infr_status kat_k3_run(kat_k3_result *out) {
    infr_status status;
    unsigned c;
    unsigned li;

    if (out == 0) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    out->compared = 0u;
    out->missing = 0u;
    out->mismatched = ~0u;
    out->length = 0u;
    out->length_index = 0u;
    out->elements = 0ul;
    g_elements_compared = 0ul;

    status = infr_kernel_register_scalar();
    if (status != INFR_OK) {
        return status;
    }
    status = KAT_K3_REGISTER();
    if (status != INFR_OK) {
        return status;
    }
    build_corpus();

    for (c = 0; c < KAT_K3_CELL_COUNT; ++c) {
        const kat_k3_cell *cell = &kat_k3_cells[c];
        const infr_kernel_desc *ref = infr_kernel_find(cell->kernel, cell->dtype, cell->quant_kind, INFR_TIER_SCALAR);
        const infr_kernel_desc *row =
            infr_kernel_find(cell->kernel, cell->dtype, cell->quant_kind, (infr_tier)KAT_K3_TIER);
        if (ref == 0) {
            /* The reference is not a capability of the build: a missing scalar row means the image
             * is wrong, not that the tier disagrees. */
            return INFR_ERR_NOT_IMPLEMENTED;
        }
        if (row == 0) {
            /* matrix.yml calls this cell done for this tier, so its absence is a contradiction
             * rather than a skip. The driver turns `missing` into a failure. */
            out->missing += 1u;
            continue;
        }
        for (li = 0; li < (unsigned)K3_LENGTH_COUNT; ++li) {
            if (!compare_at(cell, ref, row, k3_lengths[li])) {
                out->mismatched = c;
                out->length = k3_lengths[li];
                out->length_index = li;
                return INFR_OK;
            }
        }
        out->compared += 1u;
    }
    out->elements = g_elements_compared;
    return INFR_OK;
}
