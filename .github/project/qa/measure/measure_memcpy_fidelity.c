/* What the staging copy costs when it runs the body a device would actually pick.
 *
 * Why this file exists. Every instruction count in this repository is taken from a **static**
 * aarch64 binary under `qemu-aarch64 -d exec`. In that binary glibc's `memcpy` ifunc resolves to
 * `__memcpy_generic` -- the byte loop -- under every CPU model qemu offers (`cortex-a55`,
 * `a72`, `a76`, `max` all measured, all generic), because the selection wants the MIDR that
 * qemu-user does not expose. A device runs `__memcpy_simd`. So any figure that includes the
 * halo staging carries the generic body's cost and is an **upper bound**, and the size of that
 * overstatement is measurable rather than arguable: copy the same buffers both ways and count.
 *
 * 这个文件存在的原因：本仓所有指令数都取自**静态** aarch64 二进制在 `qemu-aarch64 -d exec`
 * 下运行，而那个二进制里 glibc 的 `memcpy` ifunc 在**每一个** qemu CPU 模型下都解析到
 * `__memcpy_generic`（字节循环）——因为它要读 qemu-user 不暴露的 MIDR。真机上跑的是
 * `__memcpy_simd`。所以任何含边框暂存的数字都带着字节循环的代价、只是**上界**；这个高估有
 * 多大是可以量出来的，不用争：同一对缓冲两种走法各跑一遍数一数。
 *
 * Usage: `memcpy_fidelity <bytes> <reps> <which>` where `which` is 0 = generic, 1 = simd.
 * The answer this program is for is the **difference** between the two runs at the same size.
 *
 * 用法：`memcpy_fidelity <字节数> <次数> <哪个>`，`which` 0 = generic、1 = simd。要的答案是
 * 同一尺寸下两次运行的**差**。
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The two bodies glibc's aarch64 memcpy ifunc chooses between. Both are global symbols in a
 * static link, so calling them by name is what lets this program hold everything else equal.
 *
 * glibc 的 aarch64 memcpy ifunc 在这两者之间选。静态链接里两个都是全局符号，按名字调用它们
 * 正是"其余条件完全相同"的保证。 */
extern void *__memcpy_generic(void *dst, const void *src, size_t n);
extern void *__memcpy_simd(void *dst, const void *src, size_t n);

int main(int argc, char **argv) {
    const size_t bytes = argc > 1 ? (size_t)strtoul(argv[1], NULL, 10) : 82944U;
    const unsigned reps = argc > 2 ? (unsigned)strtoul(argv[2], NULL, 10) : 1U;
    const unsigned which = argc > 3 ? (unsigned)strtoul(argv[3], NULL, 10) : 0U;
    unsigned char *src = (unsigned char *)malloc(bytes);
    unsigned char *dst = (unsigned char *)malloc(bytes);
    if (src == NULL || dst == NULL) {
        free(src);
        free(dst);
        return 4;
    }
    for (size_t i = 0; i < bytes; ++i) {
        src[i] = (unsigned char)((i * 37U) % 251U);
        dst[i] = 0U;
    }
    for (unsigned r = 0; r < reps; ++r) {
        if (which == 1U) {
            (void)__memcpy_simd(dst, src, bytes);
        } else {
            (void)__memcpy_generic(dst, src, bytes);
        }
    }
    /* A checksum over the destination, so a call the compiler dropped or a copy that did not
     * happen shows up as a different number instead of as a faster run.
     *
     * 对目的地做校核：被编译器丢掉、或没真的发生的拷贝会变成一个不同的数，而不是一次更快的
     * 运行。 */
    unsigned long sum = 0U;
    for (size_t i = 0; i < bytes; ++i) {
        sum += (unsigned long)dst[i] * ((i % 251U) + 1U);
    }
    printf("rc=0 bytes=%zu reps=%u which=%u checksum=%lu\n", bytes, reps, which, sum);
    free(src);
    free(dst);
    return 0;
}
