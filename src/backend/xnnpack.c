// Conan::ImportStart
#if defined(INFR_WITH_XNNPACK)
#include <infinfer/kernel/kernel.h>

#include <xnnpack.h>
#endif
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file
 * @brief [en] The XNNPACK backend's presence marker: the SoC half of the vendor tier.
 * @brief [zh] XNNPACK 后端的在场标记：厂商档的 SoC 那一半。
 * @since 0.1.0
 */

/* Why this file is almost empty, and why that is the honest shape for it.
 *
 * `vendor_gate` proves two things about an optional backend and nothing else: with the option off
 * the object defines none of its symbols, and with it on the object defines the marker below.
 * Those two facts cannot be proven by a file that has not been written yet, so the file exists as
 * soon as the option does -- otherwise the switch in `metadata.json` would name a translation unit
 * that is not there, and the gate's only two rules could not be run at all.
 *
 * The header include is the load-bearing part of the on branch: it is what makes
 * `conan create -o with_xnnpack=True` fail when the package is not reachable, instead of
 * succeeding and leaving a marker that proves nothing.
 *
 * What is deliberately NOT here: any operator. The per-op bridge needs weight packing caches and
 * a layout decision (NHWC / OHWI), and writing it before the parity harness exists would be a
 * cell claimed `done` with nothing to compare it to -- the failure mode `matrix.yml` spends its
 * comments preventing. S3.3 adds the bodies; this commit adds the thing they hang on.
 *
 * 为什么这个文件几乎是空的，以及为什么这样才是诚实的写法。
 *
 * `vendor_gate` 对一个可选后端只证明两件事：选项关掉时目标文件不定义它的任何符号，打开时定义
 * 下面这个标记。这两件事无法由一个还不存在的文件证明，所以文件与选项同时存在——否则
 * `metadata.json` 里的开关就指向一个不在那儿的翻译单元，而门禁仅有的两条规则根本跑不起来。
 *
 * 打开的那一半里，真正承重的是头文件包含：它让 `conan create -o with_xnnpack=True` 在包不可达时
 * **失败**，而不是成功之后留下一个什么也证明不了的标记。
 *
 * 这里**故意没有**任何算子。逐算子桥需要权重打包缓存与布局决定（NHWC / OHWI），在 parity 骨架
 * 存在之前就写，等于给一个格子记 `done` 却没有东西可比——那正是 `matrix.yml` 花大段注释在防的
 * 失败。S3.3 加主体；这次提交加它们要挂在的那个东西。
 */

#if defined(INFR_WITH_XNNPACK)

/**
 * @brief [en] Whether this build carries the XNNPACK backend.
 * @brief [zh] 本次构建是否带有 XNNPACK 后端。
 * @return [en] 1 when compiled with `INFR_WITH_XNNPACK`.
 * @return [zh] 用 `INFR_WITH_XNNPACK` 编译时返回 1。
 * @since 0.1.0
 */
int infr_xnnpack_backend_present(void) { return 1; }

#else

/* No symbols, by design. A typedef is the smallest legal way to keep the unit non-empty without
 * emitting anything -- an entirely empty translation unit is not valid C. The same trick the
 * CMSIS-NN unit uses, for the same reason.
 *
 * 按设计不产生符号。typedef 是让翻译单元非空又不发出的最小合法写法——完全空的翻译单元不是合法
 * 的 C。与 CMSIS-NN 那个单元用的是同一个手法，理由相同。 */
typedef int infr_xnnpack_backend_absent_t;

#endif
