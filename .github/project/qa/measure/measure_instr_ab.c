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
 *       qemu-arm -d exec -singlestep /tmp/instr_ab 16 $tier $k 2>/tmp/tr.log | tr -d '\n'
 *       echo " tier=$tier k=$k instr=$(grep -c '^Trace' /tmp/tr.log)"
 *   done; done
 *
 * `grep -c '^Trace'` is the instruction count because `-singlestep` ends every translation block
 * after one instruction and `-d exec` logs each block. Determinism is the acceptance criterion:
 * the same tier must produce the identical count twice, or the number is not a property of the code.
 *
 * `grep -c '^Trace'` 就是指令数：`-singlestep` 让每个翻译块只含一条指令，`-d exec` 每条都记一行。
 * 判据是确定性——同一 tier 连跑两次必须逐条相同，否则这个数不是代码的性质。
 *
 * Not covered here: depthwise path selection (`infr_conv2d_f32` picks `dwconv3x3` when
 * `in_per_group == 1 && k == 3`), int8 (`infr_conv2d_i8` needs quantisation params), and the
 * elementwise/pooling operators. Those are the next M0 points, added as arguments rather than as
 * a second harness.
 *
 * 未覆盖：深卷积分支的选择（`in_per_group == 1 && k == 3` 时 `infr_conv2d_f32` 走 `dwconv3x3`）、
 * int8（`infr_conv2d_i8` 需要量化参数）、以及逐元素/池化。它们是 M0 的后续点，以参数形式加进来，
 * 不再另起一个 harness。
 */
#include <stdio.h>
#include <stdlib.h>

#include <infinfer/infinfer.h>

int main(int argc, char **argv) {
    const unsigned n = argc > 1 ? (unsigned)atoi(argv[1]) : 16U;   /* spatial side, in == out */
    const int tier = argc > 2 ? atoi(argv[2]) : -1;                /* -1 = leave the policy alone */
    const unsigned k = argc > 3 ? (unsigned)atoi(argv[3]) : 3U;    /* 0 = no conv call at all */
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
    const unsigned c = dw == 1U ? channels : 4U;
    const unsigned out_c = dw == 1U ? channels : 4U;
    const unsigned in_per_group = dw == 1U ? 1U : c;

    if (infr_kernel_init() != INFR_OK) {
        return 2;
    }
    if (tier >= 0 && infr_kernel_set_tier((infr_tier)tier) != INFR_OK) {
        return 3;
    }

    const unsigned pad = k == 0U ? 0U : (k - 1U) / 2U;
    const size_t in_count = (size_t)n * n * c;
    const size_t w_count = (size_t)out_c * (k == 0U ? 1U : k) * (k == 0U ? 1U : k) * in_per_group;
    const size_t out_count = (size_t)n * n * out_c;

    float *in = (float *)calloc(in_count, sizeof(float));
    float *w = (float *)calloc(w_count, sizeof(float));
    float *out = (float *)calloc(out_count, sizeof(float));
    float *arena = (float *)calloc(1U << 20, 1U);
    if (in == NULL || w == NULL || out == NULL || arena == NULL) {
        return 4;
    }
    for (size_t i = 0; i < in_count; ++i) {
        in[i] = (float)((i * 37U) % 251U) / 251.0F - 0.5F;
    }
    for (size_t i = 0; i < w_count; ++i) {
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
        return 5;
    }
    infr_workspace ws;
    if (infr_workspace_init(&ws, arena, 1U << 20) != INFR_OK) {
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

    /* Exactly one call: any repetition would have to be divided out again, and a loop around the
     * call is one more thing that can be compiled away.
     *
     * 只调用一次：重复调用还要再除回去，而套一层循环又多了一个可能被优化掉的东西。 */
    const infr_status rc =
        (k == 0U) ? INFR_OK : infr_conv2d_f32(&ti, &tf, NULL, &params, &to, &ws);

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
    (void)printf("rc=%d n=%u tier=%d k=%u dw=%u ch=%u calls=%zu macs=%zu checksum=%.6f\n",
                 (int)rc, n, (int)infr_kernel_tier(), k, dw, c, calls, macs, sum);
    free(in);
    free(w);
    free(out);
    free(arena);
    return rc == INFR_OK ? 0 : 7;
}
