/* M0 measurement harness: instructions per call and per MAC, on a target-class ISA.
 *
 * Why instruction counts and not time: this project has no silicon (P4.2 is blocked on hardware),
 * and ADR-008 says emulator runs are compared by **instruction count** and relative A/B, never by
 * emulated time. A time ratio from qemu says nothing about the board; an instruction count is a
 * property of the code the compiler emitted for that ISA.
 *
 * 为什么数指令而不是计时：本项目没有硅片（P4.2 卡在硬件），ADR-008 规定模拟器上的比较只用
 * **指令数**与相对 A/B，不报模拟时间。qemu 的时间比值说明不了板子上的事，而指令数是"编译器为
 * 该 ISA 生成的代码"的性质。
 *
 * What it measures: `instr ≈ startup + calls * a + macs * b`.
 *   - `k == 0` runs everything except the convolution, so `startup` can be subtracted instead of
 *     being silently attributed to the per-call cost.
 *   - `k` is varied while `n` (and therefore the output size and the **call count**) is held fixed
 *     by `pad = (k-1)/2`: two inner dimensions give `b`, the intercept gives `a`. Same design as
 *     gaps G-129's time-based fit, one level lower.
 *
 * 测什么：`instr ≈ 启动 + 调用次数 * a + MAC 数 * b`。
 *   - `k == 0` 跑除卷积以外的一切，从而把"启动"减掉，而不是把它悄悄算进每调用成本。
 *   - 变 `k` 而用 `pad=(k-1)/2` 把 `n`（也就是输出尺寸与**调用次数**）钉住：两个内维解出 `b`，
 *     截距解出 `a`。与 gaps G-129 的时间版两点拟合同一设计，只是低一层。
 *
 * How to run (armv7hf, no silicon; the ARM toolchain comes from the Conan cache):
 *
 *   TC=$(ls -d $HOME/.conan2/p/arm-toolchain/p | head -1)   # the real name has a hash suffix
 *   export PATH="$TC/bin:$PATH"
 *   for f in $(find src -name '*.c'); do
 *       arm-none-linux-gnueabihf-gcc -O2 -std=c11 -march=armv7-a -mfpu=neon -mfloat-abi=hard \
 *           -ffp-contract=off -Iinclude -c "$f" -o "/tmp/armlib/$(echo "$f" | tr '/' '_').o"
 *   done
 *   # ... the same for every src .cpp file with -std=c++17 -fno-exceptions -fno-rtti ...
 *   arm-none-linux-gnueabihf-g++ -O2 -march=armv7-a -mfpu=neon -mfloat-abi=hard -static \
 *       -Iinclude .github/project/qa/measure/measure_instr_ab.c /tmp/armlib/*.o -o /tmp/instr_ab -lm
 *
 *   for tier in 0 3; do for k in 0 1 3 5; do
 *       f=$(mktemp /tmp/trXXXXXX.log)                 # NEVER a fixed path, see below
 *       qemu-arm -d exec -singlestep /tmp/instr_ab 16 $tier $k >/dev/null 2>"$f"
 *       echo " tier=$tier k=$k instr=$(grep -c '^Trace' "$f")"
 *       rm -f "$f"
 *   done; done
 *   # int8 is the seventh argument (dt), per-tensor weights the eighth (wq),
 *   # dense channels the ninth (dc); depthwise int8 is the same call with dw=1
 *   qemu-arm -d exec -singlestep /tmp/instr_ab 16 0 3 0 8 1 0 64 ...
 *
 * **The trace file must be unique per run.** `-d exec` writes to stderr, so a fixed path (`2>/tmp/tr.log`)
 * lets two concurrent runs append to one file and `grep -c` then counts both processes' lines. That is
 * not hypothetical: on 2026-12-08 two sessions did exactly this and the same configuration reported
 * 306,761 and 2,029,916 instructions with an identical checksum. `mktemp` per run is the fix.
 *
 * **trace 文件必须每次唯一。** `-d exec` 写到 stderr，所以固定路径（`2>/tmp/tr.log`）会让两个并发运行
 * 追加到同一个文件，`grep -c` 数的是两个进程混在一起的行数。这不是假想：2026-12-08 两个会话正是这样做，
 * 同一配置报出 306,761 与 2,029,916 两个数而校验和相同。每次 `mktemp` 就是修法。
 *
 * `grep -c '^Trace'` is the instruction count because `-singlestep` ends every translation block
 * after one instruction and `-d exec` logs each block. Determinism is the acceptance criterion:
 * the same configuration must produce the identical count twice, or the number is not a property of
 * the code. The scope of that claim is **one binary in one environment**: rebuilding this file moves
 * the *startup* term by a few hundred instructions (measured: +792 on the fp32 C=4 run when the int8
 * path was added), because a different binary has a different amount of work before `main`. The
 * comparable quantities across builds are therefore the **net** count and the **fit** (`a`, `b`), not
 * the absolute total -- which is exactly how G-514 and G-516 were reconciled between two binaries.
 *
 * `grep -c '^Trace'` 就是指令数：`-singlestep` 让每个翻译块只含一条指令，`-d exec` 每条都记一行。
 * 判据是确定性——同一配置连跑两次必须逐条相同，否则这个数不是代码的性质。这条主张的范围是
 * **同一个二进制、同一个环境**：重建本文件会让**启动**项移动几百条指令（实测：加入 int8 路径时，
 * fp32 C=4 那组整体 +792），因为不同的二进制在 `main` 之前做的事不一样多。所以跨构建可比的量是
 * **净指令数**与**拟合**（`a`、`b`），不是绝对总数——G-514 与 G-516 在两条独立二进制之间对账，
 * 用的就是这个口径。
 *
 * Covered by arguments, not by a second file: depthwise (`dw`, which selects `dwconv3x3` for fp32
 * when `in_per_group == 1 && k == 3`) and int8 (`dt`, with `wq` for the weight scheme and `dc` for the
 * dense channel count). The int8 path is a separate function rather than a branch inside the fp32
 * path, so a mistake in the new code cannot silently change what the fp32 path measures.
 *
 * 以参数覆盖、而不是另起文件：深卷积（`dw`，fp32 下 `in_per_group == 1 && k == 3` 时选中
 * `dwconv3x3`）与 int8（`dt`，另有 `wq` 选权重方案、`dc` 选稠密通道数）。int8 走**独立函数**
 * 而不是在 fp32 路径里加分支，这样新代码的错误不可能静默改变 fp32 路径所测的东西。
 *
 * Still not covered: the elementwise/pooling operators (M0-e).
 *
 * 仍未覆盖：逐元素/池化算子（M0-e）。
 */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <infinfer/infinfer.h>

/* The int8 operator, measured with the same one-call shape as the fp32 one.
 *
 * Why a separate function: the fp32 counts in G-514/G-516 are already recorded, and a shared code
 * path with an added branch is one more way for them to move without anyone noticing. Two functions
 * cost a duplicated shape setup; they buy the guarantee that the old numbers still describe this
 * file.
 *
 * The quantization record is the realistic one, not the cheapest one: per-tensor input, per-channel
 * weights (what exported int8 models carry), per-tensor output, and a non-zero bias -- the bias is
 * added to the accumulator *before* the requantisation, so leaving it NULL would skip a branch of
 * the operator that every real model takes.
 *
 * int8 算子，采用与 fp32 完全相同的"一次调用"形状。
 *
 * 为什么单独一个函数：G-514/G-516 的 fp32 数字已经记录在案，而"共用一条代码路径 + 加一个分支"
 * 正是那些数字会在无人察觉时移动的一种方式。两个函数代价是形状设置重复一遍，换来的是"旧数字仍然
 * 描述这个文件"。
 *
 * 量化记录取**真实**的那种而不是最省的那种：输入逐张量、权重逐通道（导出的 int8 模型就是这样），
 * 输出逐张量，并且带非零 bias——bias 加在再量化**之前**的累加器上，留 NULL 就会跳过算子的一条
 * 真实模型必然会走的分支。
 */
static int measure_i8(unsigned n, unsigned k, unsigned dw, unsigned c, unsigned out_c, unsigned in_per_group,
                      unsigned wq) {
    const unsigned pad = k == 0U ? 0U : (k - 1U) / 2U;
    const size_t in_count = (size_t)n * n * c;
    const size_t w_count = (size_t)out_c * (k == 0U ? 1U : k) * (k == 0U ? 1U : k) * in_per_group;
    /* The fill loop must cost the same in every arm, or its work lands in the k-difference and gets
     * attributed to the operator. `k == 0` needs almost no weights, and filling only those made that
     * arm cheaper by a whole real weight block -- measured at 0.035 instructions per MAC on this
     * shape, which is 15% of the int8 operator and 7% of the fp32 one (gaps G-624).
     *
     * 填充循环在每个臂上必须一样贵，否则它的工作量会落进 k 的差值、被算到算子头上。只给 `k == 0`
     * 填那点权重会让这个臂白白便宜一整个真实权重块——本形状上实测 0.035 条/MAC，占 int8 的 15%、
     * fp32 的 7%（gaps G-624）。 */
    const size_t w_fill = (size_t)out_c * 9U * in_per_group;
    const size_t w_alloc = w_count > w_fill ? w_count : w_fill;
    const size_t out_count = (size_t)n * n * out_c;

    int8_t *in = (int8_t *)calloc(in_count, sizeof(int8_t));
    int8_t *w = (int8_t *)calloc(w_alloc, sizeof(int8_t));
    int8_t *out = (int8_t *)calloc(out_count, sizeof(int8_t));
    int32_t *bias = (int32_t *)calloc(out_c, sizeof(int32_t));
    float *w_scales = (float *)calloc(out_c, sizeof(float));
    uint8_t *arena = (uint8_t *)calloc(1U << 20, 1U);
    if (in == NULL || w == NULL || out == NULL || bias == NULL || w_scales == NULL || arena == NULL) {
        free(in);
        free(w);
        free(out);
        free(bias);
        free(w_scales);
        free(arena);
        return 4;
    }
    for (size_t i = 0; i < in_count; ++i) {
        in[i] = (int8_t)((int)((i * 37U) % 251U) - 125);
    }
    for (size_t i = 0; i < w_fill; ++i) {
        w[i] = (int8_t)((int)((i * 53U) % 199U) - 99);
    }
    for (unsigned oc = 0; oc < out_c; ++oc) {
        bias[oc] = (int32_t)((oc * 7U) % 17U) - 8;
        w_scales[oc] = 0.002F + 0.0002F * (float)(oc % 5U);
    }

    infr_shape is = {0};
    infr_shape fs = {0};
    infr_shape os = {0};
    is.rank = 4U;
    is.dims[0] = 1U;
    is.dims[1] = n;
    is.dims[2] = n;
    is.dims[3] = c;
    is.elem_count = (uint32_t)in_count;
    fs.rank = 4U;
    fs.dims[0] = out_c;
    fs.dims[1] = k;
    fs.dims[2] = k;
    fs.dims[3] = in_per_group;
    fs.elem_count = (uint32_t)w_count;
    os.rank = 4U;
    os.dims[0] = 1U;
    os.dims[1] = n;
    os.dims[2] = n;
    os.dims[3] = out_c;
    os.elem_count = (uint32_t)out_count;

    infr_tensor ti;
    infr_tensor tf;
    infr_tensor to;
    if (infr_tensor_init(&ti, in, INFR_DTYPE_I8, &is) != INFR_OK ||
        infr_tensor_init(&tf, w, INFR_DTYPE_I8, &fs) != INFR_OK ||
        infr_tensor_init(&to, out, INFR_DTYPE_I8, &os) != INFR_OK) {
        free(in);
        free(w);
        free(out);
        free(bias);
        free(w_scales);
        free(arena);
        return 5;
    }
    /* Scales chosen so the output does **not** saturate: a saturated checksum is a constant and
     * would stop being an integrity check. With these, the largest case here (k=5, C=4) lands around
     * 50 of 127.
     *
     * scale 取得让输出**不饱和**：全饱和的校验和是个常数，就不再是完整性检查。按这组数，本文件里
     * 最大的情形（k=5、C=4）落在 127 的 50 左右。 */
    ti.quant.kind = INFR_QUANT_PER_TENSOR;
    ti.quant.scale = 0.02F;
    ti.quant.zero_point = -3;
    /* `wq == 1` declares the filter per **tensor**, which is the degenerate case of the same
     * operator: `infr_conv2d_i8` then calls `requant` once per pixel instead of once per channel
     * (conv2d.cpp, the `filter->quant.kind` branch). Measuring both is what separates "int8 costs
     * more per element" into "the dot is slower" and "the per-channel multiplier is resolved per
     * element" -- two different defects with two different fixes.
     *
     * `wq == 1` 把滤波器声明成逐**张量**，它是同一个算子的退化情形：`infr_conv2d_i8` 于是每像素调用
     * 一次 `requant`，而不是每通道一次（conv2d.cpp 里 `filter->quant.kind` 的那个分支）。两个都量，
     * 才能把"int8 每元素更贵"拆成"点积更慢"与"逐通道乘子是逐元素解析的"——两种缺陷、两种修法。 */
    tf.quant.kind = wq == 1U ? INFR_QUANT_PER_TENSOR : INFR_QUANT_PER_CHANNEL;
    tf.quant.scale = w_scales[0];
    tf.quant.channel_scales = w_scales;
    tf.quant.channel_count = out_c;
    tf.quant.axis = 0U;
    to.quant.kind = INFR_QUANT_PER_TENSOR;
    to.quant.scale = 1.0F;
    to.quant.zero_point = -12;

    infr_workspace ws;
    if (infr_workspace_init(&ws, arena, 1U << 20) != INFR_OK) {
        free(in);
        free(w);
        free(out);
        free(bias);
        free(w_scales);
        free(arena);
        return 6;
    }

    infr_conv2d_params params = {0};
    params.kernel_h = k == 0U ? 1U : k;
    params.kernel_w = params.kernel_h;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = pad;
    params.pad_w = pad;
    params.in_channels = c;
    params.out_channels = out_c;
    params.groups = dw == 1U ? c : 1U;

    const infr_status rc = (k == 0U) ? INFR_OK : infr_conv2d_i8(&ti, &tf, bias, &params, &to, &ws);

    double sum = 0.0;
    for (size_t i = 0; i < out_count; ++i) {
        sum += (double)out[i] * (double)(i + 1U);
    }
    /* There is no fused int8 depthwise kernel today (matrix.yml: `dwconv3x3` is fp32 only), so the
     * depthwise int8 shape runs the per-channel path in both tiers -- which is the fact this
     * argument exists to measure rather than to assume.
     *
     * 今天没有融合的 int8 深卷积内核（matrix.yml 里 `dwconv3x3` 只有 fp32），所以深卷积 int8 形状在
     * 两个 tier 上走的都是逐通道路径——这正是这个参数要**量**而不是假设的事实。 */
    const size_t calls = (size_t)n * n * out_c;
    const size_t macs = (size_t)n * n * out_c * (size_t)k * k * (size_t)in_per_group;
    (void)printf("rc=%d op=0 n=%u tier=%d k=%u dw=%u ch=%u dt=1 wq=%u calls=%zu elems=%zu macs=%zu "
                 "checksum=%.6f\n",
                 (int)rc, n, (int)infr_kernel_tier(), k, dw, c, wq, calls, (size_t)n * n * out_c, macs, sum);
    free(in);
    free(w);
    free(out);
    free(bias);
    free(w_scales);
    free(arena);
    return rc == INFR_OK ? 0 : 7;
}

int main(int argc, char **argv) {
    const unsigned n = argc > 1 ? (unsigned)atoi(argv[1]) : 16U; /* spatial side, in == out */
    const int tier = argc > 2 ? atoi(argv[2]) : -1;              /* -1 = leave the policy alone */
    const unsigned k = argc > 3 ? (unsigned)atoi(argv[3]) : 3U;  /* 0 = no conv call at all */
    /* `dw == 1` is the depthwise shape: in_c == out_c == channels and groups == channels, so the
     * operator takes its fused `dwconv3x3` branch when k == 3 (gaps G-132): one call per output
     * pixel instead of one per output channel. That is the shape that decides whether MobileNet's
     * backbone gains anything on this ISA, which is why it is an argument and not a second file.
     *
     * `dw == 1` 是深卷积形状：in_c == out_c == 通道数且 groups == 通道数，于是 k == 3 时算子走融合的
     * `dwconv3x3` 分支（gaps G-132）：一个输出像素一次调用，而不是每个输出通道一次。MobileNet 主干
     * 能不能吃到红利由它决定，所以做成参数而不是第二个文件。 */
    const unsigned dw = argc > 4 ? (unsigned)atoi(argv[4]) : 0U;
    const unsigned channels = argc > 5 ? (unsigned)atoi(argv[5]) : 8U;
    /* `dt == 1` measures the int8 operator instead of the fp32 one (M0-c).
     *
     * `dt == 1` 测 int8 算子而不是 fp32（M0-c）。 */
    const unsigned dt = argc > 6 ? (unsigned)atoi(argv[6]) : 0U;
    /* `wq == 1` makes the int8 filter per tensor instead of per channel. */
    /* `wq == 1` 让 int8 滤波器按张量量化而不是逐通道。 */
    const unsigned wq = argc > 7 ? (unsigned)atoi(argv[7]) : 0U;
    /* `dc` is the dense shape's channel count. It exists because the recorded C=4 shape answers
     * "how expensive is one call" but not "does int8 win on a layer anyone ships": a MobileNet
     * point convolution is C=64, and the per-element cost only pays off above a MAC/call the C=4
     * shape never reaches. The default is 4, which is what G-514/G-516 were measured at, so an
     * argument-less run still reproduces them.
     *
     * `dc` 是稠密形状的通道数。它存在的理由：已记录的 C=4 形状回答的是"一次调用多贵"，不是"int8
     * 在真网层上赢不赢"——MobileNet 的点卷积是 C=64，而每元素成本只有在 MAC/次 足够大时才划得来，
     * C=4 这个形状从来到不了那里。默认值 4 就是 G-514/G-516 的测量条件，所以不带参数的运行仍然复现
     * 它们。 */
    const unsigned dc = argc > 8 ? (unsigned)atoi(argv[8]) : 4U;
    /* `op` picks the operator: 0 = `conv2d` (the default, and what every earlier number in the
     * ledger was measured on), 1 = `max_pool2d`, 2 = `mean_hw`. The two non-convolution operators
     * are here rather than in a second file because the cost model is the same one --
     * `instr ≈ startup + calls * a + elems * b` -- and a second harness would be a second set of
     * constants to keep honest. They are measured from the start of M0b because a plan that says
     * "cut the per-element cost of the non-convolution operators by 25%" has no baseline
     * otherwise, and a criterion without a baseline is a wish (G-525).
     *
     * `op` 选算子：0 = `conv2d`（默认，台账里此前的每个数都是它）、1 = `max_pool2d`、2 = `mean_hw`。
     * 两个非卷积算子放在这里而不是另立一个文件，因为成本模型是同一个——
     * `instr ≈ 启动 + 调用次数 × a + 元素数 × b`——而第二个 harness 就是第二套要维持诚实的常量。
     * 它们从 M0b 起就要测，因为"把非卷积算子的每元素成本降 25%"这条判据此前没有基线，而没有
     * 基线的判据只是愿望（G-525）。 */
    const unsigned op = argc > 9 ? (unsigned)atoi(argv[9]) : 0U;
    const unsigned c = dw == 1U ? channels : dc;
    const unsigned out_c = dw == 1U ? channels : dc;
    const unsigned in_per_group = dw == 1U ? 1U : c;

    if (infr_kernel_init() != INFR_OK) {
        return 2;
    }
    if (tier >= 0 && infr_kernel_set_tier((infr_tier)tier) != INFR_OK) {
        return 3;
    }
    if (dt == 1U) {
        return measure_i8(n, k, dw, c, out_c, in_per_group, wq);
    }

    const unsigned pad = k == 0U ? 0U : (k - 1U) / 2U;
    const size_t in_count = (size_t)n * n * c;
    const size_t w_count = (size_t)out_c * (k == 0U ? 1U : k) * (k == 0U ? 1U : k) * in_per_group;
    /* The fill loop must cost the same in every arm, or its work lands in the k-difference and gets
     * attributed to the operator. `k == 0` needs almost no weights, and filling only those made that
     * arm cheaper by a whole real weight block -- measured at 0.035 instructions per MAC on this
     * shape, same fixed cost as the int8 harness (gaps G-624).
     *
     * 填充循环在每个臂上必须一样贵，否则它的工作量会落进 k 的差值、被算到算子头上。只给 `k == 0`
     * 填那点权重会让这个臂白白便宜一整个真实权重块——本形状上实测 0.035 条/MAC，占 int8 的 15%、
     * fp32 的 7%（gaps G-624）。 */
    const size_t w_fill = (size_t)out_c * 9U * in_per_group;
    const size_t w_alloc = w_count > w_fill ? w_count : w_fill;
    const size_t out_count = (size_t)n * n * out_c;

    float *in = (float *)calloc(in_count, sizeof(float));
    float *w = (float *)calloc(w_alloc, sizeof(float));
    float *out = (float *)calloc(out_count, sizeof(float));
    float *arena = (float *)calloc(1U << 20, 1U);
    if (in == NULL || w == NULL || out == NULL || arena == NULL) {
        free(in);
        free(w);
        free(out);
        free(arena);
        return 4;
    }
    for (size_t i = 0; i < in_count; ++i) {
        in[i] = (float)((i * 37U) % 251U) / 251.0F - 0.5F;
    }
    for (size_t i = 0; i < w_fill; ++i) {
        w[i] = (float)((i * 53U) % 199U) / 199.0F - 0.5F;
    }

    infr_shape is = {0};
    infr_shape fs = {0};
    infr_shape os = {0};
    is.rank = 4U;
    is.dims[0] = 1U;
    is.dims[1] = n;
    is.dims[2] = n;
    is.dims[3] = c;
    is.elem_count = (uint32_t)in_count;
    fs.rank = 4U;
    fs.dims[0] = out_c;
    fs.dims[1] = k;
    fs.dims[2] = k;
    fs.dims[3] = in_per_group;
    fs.elem_count = (uint32_t)w_count;
    os.rank = 4U;
    os.dims[0] = 1U;
    os.dims[1] = n;
    os.dims[2] = n;
    os.dims[3] = out_c;
    os.elem_count = (uint32_t)out_count;

    infr_tensor ti;
    infr_tensor tf;
    infr_tensor to;
    if (infr_tensor_init(&ti, in, INFR_DTYPE_F32, &is) != INFR_OK ||
        infr_tensor_init(&tf, w, INFR_DTYPE_F32, &fs) != INFR_OK ||
        infr_tensor_init(&to, out, INFR_DTYPE_F32, &os) != INFR_OK) {
        free(in);
        free(w);
        free(out);
        free(arena);
        return 5;
    }
    infr_workspace ws;
    if (infr_workspace_init(&ws, arena, 1U << 20) != INFR_OK) {
        free(in);
        free(w);
        free(out);
        free(arena);
        return 6;
    }

    /* The two non-convolution operators. Both read the same input the convolution uses, so their
     * numbers sit on the same axis as the ones already in the ledger. Call counts are **read out of
     * the operators**, not assumed: `max_pool2d` calls `max` once per (output pixel, channel) -- the
     * loop nest in `pool.cpp:227-257` -- and `mean_hw` calls `sum` once and `scale` once per channel
     * (`mean.cpp:85` / `:93`).
     *
     * 两个非卷积算子。两者都读卷积用的同一张输入，于是数字与台账里已有的同轴。调用次数是**从算子里
     * 读出来的**，不是假设的：`max_pool2d` 每个（输出像素, 通道）调一次 `max`——见 `pool.cpp:227-257`
     * 的循环嵌套；`mean_hw` 每通道各调一次 `sum` 与一次 `scale`（`mean.cpp:85` / `:93`）。 */
    /* `op == 4` and `op == 5` are the **same 4-byte copy written two ways**: through `memcpy` with a
     * runtime length -- the spelling `pool.cpp` uses for its window slots -- and through a typed
     * assignment. One measured question: does a runtime length stop the compiler from turning the
     * copy into a single store? G-529 fits 41.1 instructions per tap on the pooling path and cannot
     * yet say whether that is the copy or the loop around it; this answers it without touching a
     * library file.
     *
     * `op == 4` 与 `op == 5` 是**同一次 4 字节拷贝的两种写法**：`memcpy` 配运行期长度——`pool.cpp`
     * 物化窗口槽时就是这种写法——以及一次类型化赋值。要量的问题只有一个：运行期长度会不会让编译器
     * 无法把这次拷贝折成一条存储？G-529 在池化路径上拟合出每次抽头 41.1 条，但还不能说明那 41 条
     * 属于拷贝本身还是它外面的循环；这里在不碰任何库文件的前提下回答它。 */
    if (op == 4U || op == 5U) {
        const size_t elems = (size_t)n * n * c;
        /* Read through `volatile`: the first version wrote `const size_t element_bytes = 4U` and the
         * compiler folded it, so *both* spellings measured the same code and the experiment proved
         * nothing. In `pool.cpp` the length comes from a runtime dtype, so this has to be opaque too.
         *
         * 经 `volatile` 读取：第一版写的是 `const size_t element_bytes = 4U`，编译器把它折掉了，于是
         * **两种写法测的是同一段代码**，实验什么也没证明。`pool.cpp` 里这个长度来自运行期的 dtype，
         * 所以这里也必须对编译器不透明。 */
        volatile size_t element_bytes_v = 4U;
        const size_t element_bytes = element_bytes_v;
        const unsigned char *src8 = (const unsigned char *)in;
        unsigned char *dst8 = (unsigned char *)out;
        size_t i;
        if (op == 4U) {
            for (i = 0; i < elems; ++i) {
                memcpy(dst8 + (i * element_bytes), src8 + (i * element_bytes), element_bytes);
            }
        } else {
            float *dstf = (float *)out;
            const float *srcf = (const float *)in;
            for (i = 0; i < elems; ++i) {
                dstf[i] = srcf[i];
            }
        }
        (void)printf("rc=0 op=%u n=%u tier=%d elems=%zu element_bytes=%zu checksum=%.6f\n", op, n,
                     (int)infr_kernel_tier(), elems, element_bytes, (double)out[0]);
        free(in);
        free(w);
        free(out);
        free(arena);
        return 0;
    }

    if (op == 1U || op == 2U) {
        const size_t elems = (op == 1U) ? (size_t)(n / k) * (size_t)(n / k) * c : (size_t)c;
        const size_t pcalls = (op == 1U) ? elems : (size_t)2U * c;
        infr_shape ps = {0};
        ps.rank = 4U;
        ps.dims[0] = 1U;
        ps.dims[1] = (op == 1U) ? (n / k) : 1U;
        ps.dims[2] = (op == 1U) ? (n / k) : 1U;
        ps.dims[3] = c;
        ps.elem_count = (uint32_t)elems;
        infr_tensor po;
        if (infr_tensor_init(&po, out, INFR_DTYPE_F32, &ps) != INFR_OK) {
            free(in);
            free(w);
            free(out);
            free(arena);
            return 5;
        }
        infr_status prc;
        if (op == 1U) {
            infr_pool_params pool = {0};
            pool.kernel_h = k;
            pool.kernel_w = k;
            pool.stride_h = k;
            pool.stride_w = k;
            pool.channels = c;
            prc = infr_max_pool2d_f32(&ti, &pool, &po, &ws);
        } else {
            prc = infr_mean_hw_f32(&ti, &po, &ws);
        }
        double psum = 0.0;
        for (size_t i = 0; i < elems; ++i) {
            psum += (double)out[i] * (double)(i + 1U);
        }
        (void)printf("rc=%d op=%u n=%u tier=%d k=%u ch=%u calls=%zu elems=%zu checksum=%.6f\n", (int)prc, op, n,
                     (int)infr_kernel_tier(), k, c, pcalls, elems, psum);
        free(in);
        free(w);
        free(out);
        free(arena);
        return prc == INFR_OK ? 0 : 7;
    }

    infr_conv2d_params params = {0};
    params.kernel_h = k == 0U ? 1U : k;
    params.kernel_w = params.kernel_h;
    params.stride_h = 1U;
    params.stride_w = 1U;
    params.pad_h = pad;
    params.pad_w = pad;
    params.in_channels = c;
    params.out_channels = out_c;
    params.groups = dw == 1U ? c : 1U;

    /* Exactly one call: any repetition would have to be divided out again, and a loop around the
     * call is one more thing that can be compiled away.
     *
     * 只调用一次：重复调用还要再除回去，而套一层循环又多了一个可能被优化掉的东西。 */
    const infr_status rc = (k == 0U) ? INFR_OK : infr_conv2d_f32(&ti, &tf, NULL, &params, &to, &ws);

    double sum = 0.0;
    for (size_t i = 0; i < out_count; ++i) {
        sum += (double)out[i] * (double)(i + 1U);
    }
    /* Fused depthwise (k == 3, one input channel per group) is one call per output pixel; the
     * per-channel path is one call per output channel. Reporting the branch the operator actually
     * takes is what makes `a` and `b` mean the same thing as they do for the dense case.
     *
     * 融合深卷积（k == 3、每分组一个输入通道）是一个输出像素一次调用；逐通道路径是每个输出通道一次。
     * 报告算子实际走的那条分支，`a` 与 `b` 才和稠密情形同义。 */
    const bool fused = dw == 1U && k == 3U;
    const size_t calls = fused ? (size_t)n * n : (size_t)n * n * out_c;
    const size_t macs = (size_t)n * n * out_c * (size_t)k * k * (size_t)in_per_group;
    (void)printf("rc=%d op=0 n=%u tier=%d k=%u dw=%u ch=%u calls=%zu elems=%zu macs=%zu "
                 "checksum=%.6f\n",
                 (int)rc, n, (int)infr_kernel_tier(), k, dw, c, calls, (size_t)n * n * out_c, macs, sum);
    free(in);
    free(w);
    free(out);
    free(arena);
    return rc == INFR_OK ? 0 : 7;
}
