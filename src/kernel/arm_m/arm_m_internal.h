// Conan::ImportStart
#pragma once
#include <infinfer/kernel/kernel.h>
// Conan::ImportEnd

/* The fp32 order is part of the contract, so it is pinned in the source rather than in the build:
 * every kernel and every composition accumulates in the order written, never as a fused
 * multiply-add. Clang honours the standard pragma, GCC needs its own spelling, and MSVC does not
 * contract unless asked. Without the pin, Apple clang on arm64 fuses the tail of a dot product and
 * the bitwise comparison against the training reference fails by one ulp (gaps G-231); the build
 * files are the template's surface, which is why this cannot be a compile flag here.
 *
 * fp32 的求和顺序是契约的一部分，所以钉子下在源码里而不是构建里：每个内核与每个组合都按写下的顺序
 * 累加，绝不融成乘加。Clang 认标准 pragma，GCC 要它自己的写法，MSVC 不主动融合。没有这个钉子，
 * Apple clang 在 arm64 上会把点积尾部融成 FMA，与训练参考的逐位比较就差一个 ulp（gaps G-231）；
 * 构建文件属于模板的表面，这正是它不能在这里做成编译选项的原因。
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

/*!
 * @ingroup group_arm_m
 * @file
 * @brief [en] Internal contract of the Cortex-M DSP tier: not public API.
 * @brief [zh] Cortex-M DSP 档位的内部契约，不是公开 API。
 * @since 0.1.0
 */

#if defined(__ARM_FEATURE_DSP)
#include <arm_acle.h>

/**
 * @brief [en] Four int8 products added into one int32 accumulator, in four instructions.
 * @brief [zh] 把四个 int8 乘积加进一个 int32 累加器，四条指令。
 * @note [en] This is the shape the DSP extension is built for, and the reason the previous body lost
 *            to the scalar loop: `SXTAB16`/`SXTB16` widen a **pair** of int8 lanes out of a 32-bit
 *            word in one instruction, where the old body paid `ldrsb` + `uxth` + `orr` per lane.
 *            Measured on `mps2-an386` at `-O2`: 6.00 instructions per MAC before, 3.25 after, and
 *            the scalar loop's own 5.00 (gaps G-543, G-549).
 * @note [en] Bit-exact by construction, not by luck: every product is an exact int8 x int8, and
 *            `SMLAD` adds two of them into the accumulator with the same 32-bit modular arithmetic
 *            the scalar `acc += x[i] * w[i]` performs, so the result cannot depend on the grouping.
 *            The `k3` tier-parity KAT is what checks that claim on the target.
 * @note [zh] 逐位相同是构造出来的而不是碰巧：每个乘积都是精确的 int8 × int8，而 `SMLAD` 把两个
 *            乘积加进累加器时用的是与标量 `acc += x[i] * w[i]` 相同的 32 位模算术，所以结果不可能
 *            依赖分组方式。这句话由 `k3` 档位对拍 KAT 在目标上验证。
 * @note [en] `__builtin_memcpy` rather than a pointer cast: the arrays guarantee no alignment, and
 *            the cast would be undefined behaviour. `-O2` lowers it to a single `ldr`.
 * @note [zh] 用 `__builtin_memcpy` 而不是指针强转：数组不保证对齐，强转是未定义行为。`-O2` 下它
 *            降为一条 `ldr`。
 * @param x [en] Left operand, four int8 values.
 * @param x [zh] 左操作数，四个 int8。
 * @param w [en] Right operand, four int8 values.
 * @param w [zh] 右操作数，四个 int8。
 * @param acc [en] Running 32-bit accumulator.
 * @param acc [zh] 运行中的 32 位累加器。
 * @return [en] The accumulator with four more products added.
 * @return [zh] 又加了四个乘积的累加器。
 * @since 0.1.0
 */
/**
 * @brief [en] The lane pair `(b1, b3)` of a word whose low lane pair is `(b0, b2)`.
 * @brief [zh] 一个字的 `(b1, b3)` 车道对，它的低车道对是 `(b0, b2)`。
 * @note [en] `SXTB16` selects bits [7:0] and [23:16], so it yields `(b0, b2)`; the other pair
 *            needs the same instruction on a word rotated by 8. The rotate is **one** instruction
 *            because the encoding takes it as an operand (`SXTB16 rd, rm, ROR #8`), and that is
 *            the one thing the intrinsics here cannot express: written as `v >> 8` the compiler
 *            emits a separate `ror`, which is exactly the two instructions per four lanes that
 *            separated this body from CMSIS-NN (measured 3.25 instructions per MAC written that
 *            way, 2.50 with this form, 2.375 for CMSIS-NN; gaps G-549/G-552). Four lines of
 *            inline assembly buy 23% of the kernel.
 * @note [en] Still a **pure integer** operation, so the result cannot depend on the spelling; `k3`
 *            re-checks that on the target rather than on the host.
 * @note [zh] `SXTB16` 取 bit[7:0] 与 [23:16]，所以它给出 `(b0, b2)`；另一对要在右移 8 位的同一个字上
 *            做同一条指令。这里的旋转**是一条指令**，因为编码把它当操作数（`SXTB16 rd, rm, ROR #8`），
 *            而这正是 intrinsic 表达不了的那一件事：写成 `v >> 8` 编译器会单独发一条 `ror`，那恰好
 *            就是这个体与 CMSIS-NN 之间每四个车道两条指令的差距（实测写成那样 3.25 条/MAC，本写法
 *            **2.50**，CMSIS-NN 2.375；gaps G-549/G-552）。四行内联汇编换来内核的 23%。
 * @note [zh] 仍然是**纯整数**运算，结果不可能依赖写法；由 `k3` 在目标上而不是宿主上复核。
 * @param v [en] Four int8 values packed in one word.
 * @param v [zh] 打包在一个字里的四个 int8。
 * @return [en] The sign-extended lanes `(b1, b3)`.
 * @return [zh] 符号扩展后的车道 `(b1, b3)`。
 * @since 0.1.0
 */
static inline int16x2_t infr_arm_m_lanes_hi(int8x4_t v) {
    int16x2_t lanes;
    __asm__("sxtb16 %0, %1, ror #8" : "=r"(lanes) : "r"(v));
    return lanes;
}

static inline int32_t infr_arm_m_mac4(const int8_t *x, const int8_t *w, int32_t acc) {
    int8x4_t vx;
    int8x4_t vw;

    __builtin_memcpy(&vx, x, sizeof vx);
    __builtin_memcpy(&vw, w, sizeof vw);
    /* `SXTB16` takes bits [7:0] **and [23:16]**, not [7:0] and [15:8]: one call gives the lanes
     * (b0, b2). The second call therefore shifts the word by **8** so that [7:0] = b1 and
     * [23:16] = b3, giving (b1, b3). Getting this wrong is silent: shifting by 16 instead puts a
     * zero in the high lane, so the pair sums x2*w2 twice and never adds x1*w1 or x3*w3 -- the
     * counts stay identical and only a bitwise comparison can see it (the `k3` tier parity did,
     * exit 21 on the `fc` int8 cell; gaps G-549).
     *
     * `SXTB16` 取的是 bit[7:0] **与 bit[23:16]**，不是 [7:0] 与 [15:8]：一次调用给出车道
     * (b0, b2)。所以第二次要右移 **8** 位，让 [7:0] = b1、[23:16] = b3，得到 (b1, b3)。写错是
     * 静默的：右移 16 会让高车道变成 0，于是 x2*w2 被加了两遍、x1*w1 与 x3*w3 一次都没加——指令数
     * 一模一样，只有逐位比较看得见（`k3` 档位对拍就看见了，`fc` int8 格退出 21；gaps G-549）。 */
    acc = __smlad(__sxtb16(vx), __sxtb16(vw), acc);
    acc = __smlad(infr_arm_m_lanes_hi(vx), infr_arm_m_lanes_hi(vw), acc);
    return acc;
}
/**
 * @brief [en] Eight int8 products into one accumulator: two `MAC4` groups behind one loop test.
 * @brief [zh] 八个 int8 乘积加进一个累加器：两组 `MAC4` 共用一次循环判断。
 * @note [en] The loop test is four instructions of the fifteen that one `MAC4` group costs, so
 *            doubling the group halves that share. Measured on `mps2-an386`: 4.00 instructions per
 *            MAC for the four-wide loop, 3.00 for the eight-wide one (gaps G-549).
 * @note [zh] 一次循环判断是一条 `MAC4` 组十五条指令里的四条，所以把组加倍就把它摊薄一半。在
 *            `mps2-an386` 上实测：四宽循环 4.00 条/MAC，八宽 3.00 条/MAC（gaps G-549）。
 * @param x [en] Left operand, eight int8 values.
 * @param x [zh] 左操作数，八个 int8。
 * @param w [en] Right operand, eight int8 values.
 * @param w [zh] 右操作数，八个 int8。
 * @param acc [en] Running 32-bit accumulator.
 * @param acc [zh] 运行中的 32 位累加器。
 * @return [en] The accumulator with eight more products added.
 * @return [zh] 又加了八个乘积的累加器。
 * @since 0.1.0
 */
static inline int32_t infr_arm_m_mac8(const int8_t *x, const int8_t *w, int32_t acc) {
    acc = infr_arm_m_mac4(x, w, acc);
    return infr_arm_m_mac4(x + 4, w + 4, acc);
}

/**
 * @brief [en] Sixteen int8 products into one accumulator: four `MAC4` groups behind one loop test.
 * @brief [zh] 十六个 int8 乘积加进一个累加器：四组 `MAC4` 共用一次循环判断。
 * @note [en] The loop test is now one instruction per sixteen MACs (0.06), which is where this
 *            stops paying: the remaining cost is `ldr`+`SXTB16`+`SMLAD` arithmetic, and CMSIS-NN
 *            is at 2.375 with the same instruction set. Measured 2.75 per MAC with the eight-wide
 *            group (gaps G-552).
 * @note [zh] 循环判断现在是每十六个 MAC 一条指令（0.06），也就到此为止：剩下的全是
 *            `ldr`+`SXTB16`+`SMLAD` 算术，而 CMSIS-NN 用同一套指令集是 2.375。八宽时实测 2.75 条/MAC
 *            （gaps G-552）。
 * @param x [en] Left operand, sixteen int8 values.
 * @param x [zh] 左操作数，十六个 int8。
 * @param w [en] Right operand, sixteen int8 values.
 * @param w [zh] 右操作数，十六个 int8。
 * @param acc [en] Running 32-bit accumulator.
 * @param acc [zh] 运行中的 32 位累加器。
 * @return [en] The accumulator with sixteen more products added.
 * @return [zh] 又加了十六个乘积的累加器。
 * @since 0.1.0
 */
static inline int32_t infr_arm_m_mac16(const int8_t *x, const int8_t *w, int32_t acc) {
    acc = infr_arm_m_mac8(x, w, acc);
    return infr_arm_m_mac8(x + 8, w + 8, acc);
}

#endif /* __ARM_FEATURE_DSP */

/**
 * @brief [en] int8 dot product using the DSP extension's paired multiply-accumulate.
 * @brief [zh] 用 DSP 扩展的成对乘加指令完成 int8 点积。
 * @note [en] Only declared when the translation unit is compiled for a core with
 *            `__ARM_FEATURE_DSP`; `infr_kernel_register_arm_m()` is what decides
 *            whether the registry ever sees this row.
 * @note [zh] 只在编译目标带 `__ARM_FEATURE_DSP` 时存在；是否进入注册表由
 *            `infr_kernel_register_arm_m()` 决定。
 * @since 0.1.0
 */
infr_status infr_arm_m_fc_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                             const infr_quant *quant);

/**
 * @brief [en] int16 dot product using the DSP extension's dual multiply-accumulate into 64 bits.
 * @brief [zh] 用 DSP 扩展的成对乘加（64 位累加）完成 int16 点积。
 * @note [en] Declared under the same `__ARM_FEATURE_DSP` condition as the int8 row; the registry
 *            decides whether it is ever visible.
 * @note [zh] 与 int8 行同一个 `__ARM_FEATURE_DSP` 条件；是否可见由注册表决定。
 * @since 0.1.0
 */
infr_status infr_arm_m_fc_i16(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);

/**
 * @brief [en] int8 ReLU using the SIMD32 half of the DSP extension (`SADD8` + `SEL`).
 * @brief [zh] 用 DSP 扩展的 SIMD32 部分（`SADD8` + `SEL`）完成 int8 的 ReLU。
 * @note [en] A different feature macro from the dot-product rows: byte-parallel arithmetic needs
 *            `__ARM_FEATURE_SIMD32`, and the registry row is conditional on it exactly as the
 *            other two are conditional on `__ARM_FEATURE_DSP`.
 * @note [zh] 与点积行的特性宏不同：按字节并行运算需要 `__ARM_FEATURE_SIMD32`，注册行以它为条件，
 *            就像另两行以 `__ARM_FEATURE_DSP` 为条件一样。
 * @since 0.1.0
 */
infr_status infr_arm_m_relu_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant);

/**
 * @brief [en] int8 dot product into an int32 accumulator; `quant` is ignored (NULL is legal).
 * @brief [zh] int8 点积写进 int32 累加器；`quant` 被忽略（NULL 合法）。
 * @since 0.1.0
 */
infr_status infr_arm_m_dot_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                              const infr_quant *quant);
