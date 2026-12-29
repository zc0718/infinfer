/* `clock_gettime` is a POSIX call and this file is compiled with `-std=c11`, where glibc hides it
 * unless the feature level is asked for. It has to precede **every** include -- the first one pulls
 * glibc's `features.h`, and a level asked for afterwards is a level never applied.
 *
 * `clock_gettime` 是 POSIX 调用，而本文件以 `-std=c11` 编译，glibc 在那个模式下默认把它藏起来。
 * 这行必须在**每一个** include 之前——第一个头就会拉进 glibc 的 `features.h`，之后再要级别等于
 * 没要。 */
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

// Conan::ImportStart
#include <infinfer/kernel/kernel.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "kat_chain.h"
#if defined(KAT_CHAIN_K1)
#include "kat_chain_k1.h"
#endif
#if defined(KAT_CHAIN_K2)
#include "kat_chain_k2.h"
#endif
#if defined(KAT_CHAIN_K2M)
#include "kat_chain_k2m.h"
#endif
#if defined(KAT_CHAIN_K2I8)
#include "kat_chain_k2i8.h"
#endif
#if defined(KAT_CHAIN_HELLOI8)
#include "kat_chain_helloi8.h"
#endif
#if defined(KAT_CHAIN_LSTMREAL)
#include "kat_chain_lstmreal.h"
#endif
#if defined(KAT_CHAIN_TRANSCONV)
#include "kat_chain_transconv.h"
#endif
#if defined(KAT_CHAIN_SVDF)
#include "kat_chain_svdf.h"
#endif
#if defined(KAT_CHAIN_NMS)
#include "kat_chain_nms.h"
#endif
#if defined(KAT_CHAIN_DETECTOR)
#include "kat_chain_detector.h"
#endif
#if defined(KAT_CHAIN_DETECTOR_I8)
#include "kat_chain_detector_i8.h"
#endif
#if defined(KAT_CHAIN_DETECTOR_TFLITE)
#include "kat_chain_detector_tflite.h"
#endif
#if defined(KAT_CHAIN_KVDECODE)
#include "kat_chain_kvdecode.h"
#endif
/* The nano chain compiles the same header: it defines both `KAT_CHAIN_MINIMINDNANO` and
 * `KAT_CHAIN_MINIMIND`, so the typedef block below is shared and only the sizes in the chain's own
 * header differ. One chain source, two fixtures -- a second copy of the driver block would be a
 * second place for the two profiles to drift.
 *
 * nano 链编译同一个头：它同时定义 `KAT_CHAIN_MINIMINDNANO` 与 `KAT_CHAIN_MINIMIND`，于是下面的
 * typedef 块是共用的，只有链自己头文件里的尺寸不同。一份链源码、两份夹具——第二份驱动块就是两个
 * profile 可以漂移的第二个地方。 */
#if defined(KAT_CHAIN_MINIMIND)
#include "kat_chain_minimind.h"
#endif
#if defined(KAT_CHAIN_K3)
#include "kat_chain_k3.h"
#endif
#if defined(KAT_CHAIN_FCI4)
#include "kat_chain_fci4.h"
#endif
#if defined(KAT_CHAIN_K4)
#include "kat_chain_k4.h"
#endif
#if defined(KAT_CHAIN_K5)
#include "kat_chain_k5.h"
#endif
#if defined(KAT_CHAIN_K6)
#include "kat_chain_k6.h"
#endif

#if defined(KAT_CHAIN_K7)
#include "kat_chain_k7.h"
#endif
#if defined(KAT_CHAIN_K8)
#include "kat_chain_k8.h"
#endif
#if defined(KAT_CHAIN_FP16)
#include "kat_chain_fp16.h"
#endif
#if defined(KAT_CHAIN_PROFILE)
#include "kat_chain_profile.h"
#endif
#if !defined(KAT_EMIT) && !defined(KAT_CHAIN_K3) && !defined(KAT_CHAIN_PROFILE)
#if defined(KAT_CHAIN_FP16)
/* self-comparing: tolerance and reference travel in the chain, not a baked image */
#elif defined(KAT_CHAIN_K5) || defined(KAT_CHAIN_K6) || defined(KAT_CHAIN_K7) || defined(KAT_CHAIN_K8)
/* Self-comparing chains carry their fixtures in their own headers. Without this branch the
 * final `#else` pulls in k0's image and a fresh cache cannot build one chain alone.
 *
 * 自比对链把夹具放在自己的头文件里。没有这条分支就会落到最后的 `#else` 引入 k0 映像，
 * 空缓存单独构建一条链会失败。 */
#elif defined(KAT_CHAIN_K2M)
#include "generated/kat_k2m_image.h"
#elif defined(KAT_CHAIN_K4)
#include "generated/kat_k4_image.h"
#elif defined(KAT_CHAIN_K2I8)
#include "generated/kat_k2i8_image.h"
#elif defined(KAT_CHAIN_HELLOI8)
#include "generated/kat_helloi8_image.h"
#elif defined(KAT_CHAIN_LSTMREAL)
#include "generated/kat_lstmreal_image.h"
#elif defined(KAT_CHAIN_TRANSCONV)
#include "generated/kat_transconv_image.h"
#elif defined(KAT_CHAIN_SVDF)
#include "generated/kat_svdf_image.h"
#elif defined(KAT_CHAIN_KVDECODE)
#include "generated/kat_kvdecode_image.h"
#elif defined(KAT_CHAIN_NMS)
#include "generated/kat_nms_image.h"
#elif defined(KAT_CHAIN_DETECTOR)
#include "generated/kat_detector_image.h"
#elif defined(KAT_CHAIN_DETECTOR_TFLITE)
#include "generated/kat_detector_tflite_input.h"
#elif defined(KAT_CHAIN_DETECTOR_I8)
#include "generated/kat_detector_i8_input.h"
#elif defined(KAT_CHAIN_K2)
#include "generated/kat_k2_image.h"
#elif defined(KAT_CHAIN_K1)
#include "generated/kat_k1_image.h"
#else
#include "generated/kat_k0_image.h"
#endif
#endif
#if defined(KAT_EMIT)
#include <stdio.h>
#endif
// Conan::ImportEnd

/*
 * k0_actquant driver. One source, three worlds:
 *
 *   KAT_EMIT  - host build that runs the chain and writes the expectation blob
 *               (the only place expectations are ever produced).
 *   (default) - target/host *check* build: runs the same chain and compares the
 *               produced bytes against the baked expectation, bit for bit.
 *
 * Exit status is the verdict, never stdout: semihosting `printf` blocks when no
 * console is attached (measured on mps2-an385), so the pass/fail path must not
 * contain a write.
 *
 * k0_actquant 驱动，一份源码三个世界：KAT_EMIT 在宿主上跑链并写出期望字节（唯一
 * 产生期望的地方）；默认是校验构建，在目标上跑同一条链，与烘焙的期望逐位比对。
 * 判定只走退出码，不靠 stdout：无控制台时 semihosting `printf` 会阻塞（mps2-an385
 * 实测），所以 pass/fail 路径上不能有写操作。
 */

#if defined(KAT_REPORT_DIFF) && KAT_REPORT_DIFF && !defined(KAT_REPORT_TOL)
/* The window `k3` already measured for fp32 accumulation (fc 1.024e-06, sum 1.756e-06);
 * a face that needs a wider one has to say so at the build.
 * `k3` 对 fp32 累加已经量过的窗口（fc 1.024e-06、sum 1.756e-06）；需要更宽的，在构建时写。 */
#define KAT_REPORT_TOL 4e-06
#endif

#if defined(KAT_REPORT_BYTES) && KAT_REPORT_BYTES && !defined(KAT_REPORT_TOL_I8)
/* One LSB, which is the criterion this project already uses for an int8 kernel against the
 * double-precision reference (main plan, Step 2 of the quantisation work). Measured before the
 * number was chosen, on the chain that exercises it: `k2i8` on `rv64-linux` comes out 1 byte of
 * 27 apart, by 1 LSB, between the XNNPACK face and the generator's reference (2026-12-07). The
 * two agree on the rounding rule but not on its implementation -- the reference uses the Q31
 * multiplier/shift pair, XNNPACK its own -- so a tie lands on either side of the boundary. A
 * face that needs a wider window has to say so at the build.
 *
 * 一个 LSB，这正是本项目对 int8 内核相对 double 参考已经在用的判据（主计划量化工作第 ② 步）。
 * 数字定下来之前先量过，就在用它那条链上：`rv64-linux` 的 `k2i8`，XNNPACK 面与生成器参考
 * 相差 1 字节（共 27 字节）、差 1 LSB（2026-12-07）。两边在舍入规则上一致、在实现上不一致
 * ——参考用 Q31 乘子/移位对，XNNPACK 用自己的——所以平局会落在边界两侧。需要更宽窗口的面
 * 在构建时自己写。 */
#define KAT_REPORT_TOL_I8 1
#endif

/* How many times the chain ran inside the bracket; 1 when `KAT_REPEAT` is not given. Written into
 * both report modes so a reader can turn `elapsed_ns` back into one chain run.
 *
 * 括号里跑了几次链；没给 `KAT_REPEAT` 时是 1。两种报告模式都写它，读者才能把 `elapsed_ns`
 * 换算回单次。 */
#if defined(KAT_REPEAT) && KAT_REPEAT > 1
#define KAT_REPEAT_COUNT ((unsigned)KAT_REPEAT)
#else
#define KAT_REPEAT_COUNT 1u
#endif

#define KAT_EXIT_CHAIN 10  /* A cell returned non-OK. */
#define KAT_EXIT_EXPECT 11 /* The produced bytes differ from the baked ones. */
#define KAT_EXIT_FAULT 13  /* The target took a CPU exception (see kat_fault_handler). */
/* k3 only. 仅 k3 使用。 */
#define KAT_EXIT_TIER_MISSING 12 /* A cell the matrix calls done was not registered. */
#define KAT_EXIT_TIER_DIFF 20    /* Plus the first disagreeing cell index, capped at 7. */

/* One driver, two chains: the only difference between them is which run/expect
 * pair it calls. Everything downstream compares bytes and reports an exit code.
 *
 * 一个驱动、两条链：差别只在调哪一对 run/expect。下游一律比字节、用退出码报告。 */
#if defined(KAT_CHAIN_FP16)
/* k9 compares FP16 blocks against the f32 chain over the same decoded inputs; the tolerance
 * is read from fixture metadata and emitted into the image, so the target owns its verdict. */
#define KAT_SELFCOMPARING 1
typedef kat_fp16_result kat_result;
#define kat_run kat_fp16_run
#elif defined(KAT_CHAIN_PROFILE)
/* The profile chain checks compiled limits and the checked-init guard on the target, so its
 * verdict is entirely in its own result record. */
#define KAT_SELFCOMPARING 1
typedef kat_profile_result kat_result;
#define kat_run kat_profile_run
#elif defined(KAT_CHAIN_K8)
/* k8 owns its expectation no less than k7 does, and for a stronger reason: it runs a real
 * pretrained model, so the only expectation worth comparing against is the one an independent
 * implementation of the definition produced. Nothing here was baked by a host run of this
 * library.
 *
 * k8 与 k7 一样自己持有期望，理由更强：它跑的是一个真实的预训练模型，因此唯一值得比的期望来自
 * 另一份独立写出的定义实现——不是本库某次宿主运行烘焙出来的东西。
 */
#define KAT_SELFCOMPARING 1
typedef kat_k8_result kat_result;
#define kat_run kat_k8_run
#elif defined(KAT_CHAIN_K6)
/* k6 is self-comparing for the same reason k5 is, and then some: its expectation was produced by
 * ONNX Runtime, so there is nothing of ours to bake.
 *
 * k6 与 k5 一样自比对，而且更进一步：它的期望值由 ONNX Runtime 产出，所以没有我们的东西可烘焙。
 */
#define KAT_SELFCOMPARING 1
typedef kat_k6_result kat_result;
#define kat_run kat_k6_run
#elif defined(KAT_CHAIN_K7)
/* k7 owns its expectation the same way k5 does: the fixture's independent float32 reference is
 * compiled into the image, so the driver has nothing to bake and nothing to compare.
 *
 * k7 与 k5 一样自己持有期望：夹具那份独立的 float32 参考被编进镜像，所以驱动没有东西要烘焙、
 * 也没有东西要比。 */
#define KAT_SELFCOMPARING 1
typedef kat_k7_result kat_result;
#define kat_run kat_k7_run
#elif defined(KAT_CHAIN_K5)
/* k5, like k3, owns its expectations: five generated fixtures compared on this target, so there
 * is no single expectation to bake. The verdict is the counters, and `mismatched` carries the
 * operator index.
 *
 * k5 与 k3 一样自己持有期望：五份生成的夹具在本目标上比完，所以没有单一期望可烘焙。判定是
 * 那些计数，`mismatched` 携带算子下标。
 */
#define KAT_SELFCOMPARING 1
typedef kat_k5_result kat_result;
#define kat_run kat_k5_run
#elif defined(KAT_CHAIN_K3)
/* k3 compares the tier row against the scalar row inside the chain, on this target, so there is no
 * expectation to bake and no blob to compare: the result is a verdict, carried by the exit code
 * alone. Baking a host-produced blob would be wrong here -- the whole point is that the reference
 * lives on the target.
 *
 * k3 在链内部、在本目标上把档位行与 scalar 行比完，所以没有期望要烘焙、没有 blob 要比：产物只有
 * 判定，由退出码携带。这里烘焙宿主 blob 是错的——本链的要义就是参考在目标上。 */
#define KAT_SELFCOMPARING 1
typedef kat_k3_result kat_result;
#define kat_run kat_k3_run
#elif defined(KAT_CHAIN_K2M)
typedef kat_k2m_result kat_result;
#define kat_run kat_k2m_run
#define kat_expect_len kat_k2m_expect_len
#define kat_expect kat_k2m_expect
#elif defined(KAT_CHAIN_FCI4)
/* Self-comparing: the answer is a float dot product, so a driver-side `memcmp` would hold this
 * target's rounding to the host's. The chain applies the fixture's `1e-4` rule instead, which is
 * twenty times below the smallest step a four-bit code can move a weight.
 *
 * 自比对：答案是浮点点积，驱动侧的 `memcmp` 会把本目标的舍入绑到宿主上。链改用夹具那条 `1e-4`
 * 规则，而它比四比特码能挪动权重的最小一步低二十倍。 */
#define KAT_SELFCOMPARING 1
typedef kat_fci4_result kat_result;
#define kat_run kat_fci4_run
#elif defined(KAT_CHAIN_K4)
typedef kat_k4_result kat_result;
#define kat_run kat_k4_run
#define kat_expect_len kat_k4_expect_len
#define kat_expect kat_k4_expect
#elif defined(KAT_CHAIN_K2I8)
typedef kat_k2i8_result kat_result;
#define kat_run kat_k2i8_run
#define kat_expect_len kat_k2i8_expect_len
#define kat_expect kat_k2i8_expect
#elif defined(KAT_CHAIN_HELLOI8)
typedef kat_helloi8_result kat_result;
#define kat_run kat_helloi8_run
#define kat_expect_len kat_helloi8_expect_len
#define kat_expect kat_helloi8_expect
#elif defined(KAT_CHAIN_SVDF)
typedef kat_svdf_result kat_result;
#define kat_run kat_svdf_run
#define kat_expect_len kat_svdf_expect_len
#define kat_expect kat_svdf_expect
#elif defined(KAT_CHAIN_NMS)
typedef kat_nms_result kat_result;
#define kat_run kat_nms_run
#define kat_expect_len kat_nms_expect_len
#define kat_expect kat_nms_expect
#elif defined(KAT_CHAIN_DETECTOR)
/* Self-comparing: the graph has a `softmax` and a `sigmoid`, both of which reach `expf`, so newlib
 * and glibc round the last place differently and a driver-side memcmp would go red for a reason
 * that is not this library's arithmetic. The chain holds itself to the written `1e-5` rule.
 *
 * 自比对：图里有 `softmax` 与 `sigmoid`，两者都到 `expf`，于是 newlib 与 glibc 在最后一位上舍入
 * 不同，驱动侧的 memcmp 会为一个不是本库算术的理由变红。链自己按书面 `1e-5` 规则判定。
 */
#define KAT_SELFCOMPARING 1
typedef kat_detector_result kat_result;
#define kat_run kat_detector_run
#define kat_expect_len kat_detector_expect_len
#define kat_expect kat_detector_expect
#elif defined(KAT_CHAIN_DETECTOR_I8)
/* Self-comparing, and for an extra reason: the quantised graph has an `activation` op whose output
 * step is its own, so the chain dequantises before it compares. The verdict is the same shape the
 * fp32 detector chain reports -- counters the driver reads -- because "compared nothing" must stay
 * unreachable here too.
 *
 * 自比对，而且多一条理由：量化图里有 `activation` 算子、输出步长是它自己的，所以链在比较前先反量化。
 * 判定形状与 fp32 检测器链相同——驱动读计数——因为「什么都没比」在这里同样必须不可达。
 */
#define KAT_SELFCOMPARING 1
typedef kat_detector_i8_result kat_result;
#define kat_run kat_detector_i8_run
#define kat_expect_len kat_detector_i8_expect_len
#define kat_expect kat_detector_i8_expect
#elif defined(KAT_CHAIN_DETECTOR_TFLITE)
/* Self-comparing: the chain holds the target's bytes to TFLite's own int8 answer with a one-step
 * bound, which is the bound the host measured. A driver-side memcmp would be a **stricter** claim
 * than anything measured, and it would go red on the logistic curve -- the one place two correct
 * implementations legitimately differ.
 *
 * 自比对：链把目标端的字节对齐到 TFLite 自己的 int8 答案，界是宿主量到的一步。驱动侧的 memcmp
 * 会比任何量过的说法都严，而且会在 logistic 曲线上变红——那是两份正确实现唯一合法分歧的地方。
 */
#define KAT_SELFCOMPARING 1
typedef kat_detector_tflite_result kat_result;
#define kat_run kat_detector_tflite_run
#define kat_expect_len kat_detector_tflite_expect_len
#define kat_expect kat_detector_tflite_expect
#elif defined(KAT_CHAIN_KVDECODE)
/* Self-comparing for the same reason `lstmreal` is: the softmax calls `expf`, and newlib and glibc
 * round it differently in the last place, so a driver-side memcmp would go red for a reason that is
 * not this library's arithmetic. The chain holds itself to the written `1e-5` rule and, separately,
 * to a byte-exact statement about its own two paths.
 *
 * 与 `lstmreal` 同理自比对：softmax 调 `expf`，newlib 与 glibc 在最后一位上舍入不同，于是驱动侧的
 * memcmp 会为一个不是本库算术的理由变红。链自己按书面 `1e-5` 规则判定，另外还断言一条关于它自己
 * 两条路径的逐字节陈述。 */
#define KAT_SELFCOMPARING 1
typedef kat_kvdecode_result kat_result;
#define kat_run kat_kvdecode_run
#define kat_expect_len kat_kvdecode_expect_len
#define kat_expect kat_kvdecode_expect
#elif defined(KAT_CHAIN_MINIMIND)
/* Self-comparing: the expectation is the model's own logits, and `silu` and `attention` both call
 * `expf`, so newlib and glibc round differently in the last place. The chain holds itself to the
 * written `1e-5` rule and the exit code carries its verdict.
 *
 * 自比对：期望值是模型自己的 logits，而 `silu` 与 `attention` 都调 `expf`，newlib 与 glibc 在最后
 * 一位上舍入不同。链自己按书面 `1e-5` 规则判定，退出码携带它的结论。 */
#define KAT_SELFCOMPARING 1
typedef kat_minimind_result kat_result;
#define kat_run kat_minimind_run
#define kat_expect_len kat_minimind_expect_len
#define kat_expect kat_minimind_expect
#elif defined(KAT_CHAIN_TRANSCONV)
typedef kat_transconv_result kat_result;
#define kat_run kat_transconv_run
#define kat_expect_len kat_transconv_expect_len
#define kat_expect kat_transconv_expect
#elif defined(KAT_CHAIN_LSTMREAL)
/* Self-comparing, for the same reason k8 is: the expectation was produced by an interpreter over
 * the blob's own slots, not by a host run of this library, so there is nothing of ours to bake and
 * nothing for the driver to compare. The chain compares its own ten scores against those bytes with
 * `1e-5` and returns the verdict; the exit code carries it.
 *
 * One consequence worth stating: the target is *not* held to bit equality with the host here.
 * `expf`, `tanhf` and the sigmoid's division are libm calls, and newlib and glibc round them
 * differently in the last place -- a memcmp would go red for a reason that has nothing to do with
 * this library's arithmetic. What the target does have to do is agree with the written rule, which
 * is what the tolerance states.
 *
 * 与 k8 同理自比对：期望值来自读 blob 自己槽的解释器，而不是本库某次宿主运行，所以没有我们的
 * 东西可烘焙、驱动也没有东西要比。链把自己的十个分数对着那些字节按 `1e-5` 比完并返回判定，退出码
 * 承载它。
 *
 * 有一个后果值得写出来：这里的目标端**不**被要求与宿主逐位相等。`expf`、`tanhf` 以及 sigmoid 里的
 * 除法都是 libm 调用，newlib 与 glibc 在最后一位上舍入不同——memcmp 会为一个与本库算术无关的理由
 * 变红。目标端真正要做到的是与那条书面规则一致，容差说的正是这件事。
 */
#define KAT_SELFCOMPARING 1
typedef kat_lstmreal_result kat_result;
#define kat_run kat_lstmreal_run
#define kat_expect_len kat_lstmreal_expect_len
#define kat_expect kat_lstmreal_expect
#elif defined(KAT_CHAIN_K2)
typedef kat_k2_result kat_result;
#define kat_run kat_k2_run
#define kat_expect_len kat_k2_expect_len
#define kat_expect kat_k2_expect
#elif defined(KAT_CHAIN_K1)
typedef kat_k1_result kat_result;
#define kat_run kat_k1_run
#define kat_expect_len kat_k1_expect_len
#define kat_expect kat_k1_expect
#else
typedef kat_k0_result kat_result;
#define kat_run kat_k0_run
#define kat_expect_len kat_k0_expect_len
#define kat_expect kat_k0_expect
#endif

/* The image certifies the **reference** tier, and says so instead of relying on
 * it. The operators register on every entry now, so on a build that carries a
 * vector tier (x86-64, aarch64, armv7hf+neon-vfpv4, rv64gcv) the policy would
 * otherwise become that tier on the first operator call. The emitter and the
 * checker must agree, or the golden is produced under one tier and compared
 * under another: the memcmp at the end of every chain would go red for a reason
 * that has nothing to do with the graph.
 *
 * 本镜像认证的是**参考档**，而且写出来而不是靠默认。算子现在每次入口都注册，所以在
 * 带向量档的构建上（x86-64、aarch64、armv7hf+neon-vfpv4、rv64gcv），策略会在第一次
 * 调算子时变成那一档。发射器与校验器必须一致，否则 golden 在一个档下发射、在另一个档
 * 下比较——每条链末尾的 memcmp 会为了与图无关的理由变红。 */
/* Which tier this image certifies. KAT certifies the reference, and that stays the default so every
 * existing run builds byte-for-byte what it built before. A bench image names the other face with
 * `-DKAT_TIER=INFR_TIER_X86`: same driver, same golden, same comparison chain, and the only
 * difference between an F0 image and an F1 image is the constant this file pins.
 *
 * 本镜像认证哪一档。KAT 认证参考实现，这仍然是默认值，于是既有每一轮构建出来的字节不变。基准
 * 镜像用 `-DKAT_TIER=INFR_TIER_X86` 点名另一面：同一个驱动、同一份 golden、同一条比对链，F0 镜像
 * 与 F1 镜像只差本文件钉住的那个常量。 */
#ifndef KAT_TIER
#define KAT_TIER INFR_TIER_SCALAR
#endif

#if defined(KAT_CHAIN_K2) || defined(KAT_CHAIN_K2M) || defined(KAT_CHAIN_K2I8) || defined(KAT_CHAIN_HELLOI8) ||        \
    defined(KAT_CHAIN_LSTMREAL) || defined(KAT_CHAIN_TRANSCONV) || defined(KAT_CHAIN_SVDF) ||                          \
    defined(KAT_CHAIN_NMS) || defined(KAT_CHAIN_KVDECODE) || defined(KAT_CHAIN_DETECTOR) ||                            \
    defined(KAT_CHAIN_DETECTOR_I8) || defined(KAT_CHAIN_K4) || defined(KAT_CHAIN_K7) ||        \
    defined(KAT_CHAIN_FP16) || defined(KAT_CHAIN_PROFILE)
static int kat_pin_reference_tier(void) { return infr_kernel_set_tier(KAT_TIER) == INFR_OK ? 0 : 1; }
#else
/* `k0`/`k1`/`k3` look their kernels up by name and never reach a composed
 * operator, so they do not link the dispatcher and there is no policy to pin.
 *
 * `k0`/`k1`/`k3` 按名字查内核、从不经过组合算子，所以它们不链接分发器，也没有策略
 * 要钉。 */
static int kat_pin_reference_tier(void) { return 0; }
#endif

#if defined(KAT_EMIT)

/* Expectation blob: magic, version, length, then the two checked tensors as raw
 * bytes so the comparison downstream can be a memcmp rather than a float compare.
 *
 * 期望 blob：magic、版本、长度，随后两个张量的裸字节——下游比对因此是 memcmp，
 * 而不是浮点比较。 */
static const char k_blob_magic[4] = {'K', 'A', 'T', 'R'};

int main(int argc, char **argv) {
    kat_result r;
    /* The emitter cannot use KAT_EXPECT_LEN: that macro lives in the baked
     * header, which only the check build includes. A fixed ceiling plus a guard
     * keeps it honest. 8 KiB because the MobileNet chain's checked tensor is 1000
     * floats (4 KB); the smaller chains use tens of bytes, so the ceiling costs
     * nothing on the host and still refuses a chain that grows unreasonably.
     *
     * 发射器用不了 KAT_EXPECT_LEN：那个宏在烘出来的头部里，而只有校验构建才包含它。所以
     * 用一个固定上限加一道守卫。取 8 KiB 是因为 MobileNet 链被校验的张量是 1000 个 float
     * （4 KB）；更小的链只用几十字节，所以这个上限在宿主上不花钱，同时仍能拒绝无节制变大的链。 */
#if !defined(KAT_SELFCOMPARING)
    unsigned char expect[8192];
#endif
    unsigned char header[8];
    unsigned v;
    FILE *f;

    if (argc != 2) {
        (void)fprintf(stderr, "usage: %s <out.bin>\n", argv[0]);
        return 2;
    }
    if (kat_pin_reference_tier() != 0) {
        return KAT_EXIT_CHAIN;
    }
    int run_status = kat_run(&r);

    if (run_status != INFR_OK) {
        /* Name the code: `kat_emit` failing with a bare exit 10 has cost a rebuild-and-
         * guess cycle before, and the status is the one thing that separates "the graph
         * is wrong" from "the arena is short".
         *
         * 把状态码说出来：`kat_emit` 只报一个退出码 10，以前就得靠重编加猜，而这个码正是
         * 区分"图不对"与"arena 不够"的唯一信息。 */
        (void)fprintf(stderr, "kat_emit: chain failed (%d)\n", run_status);
        return KAT_EXIT_CHAIN;
    }
#if defined(KAT_SELFCOMPARING)
    /* Nothing to bake: the chain owns its expectations and has just compared them on this host.
     * The image still travels -- magic, then a zero length -- so the four-step pipeline needs no
     * special case, and the check build never includes this header for a self-comparing chain.
     *
     * 没有可烘焙的东西：期望归链自己持有，而且刚在这台宿主上比完了。映像照发——magic，然后
     * 长度 0——四步流水线因此不需要特例，而自比对链的校验构建从不包含这个头。 */
    v = 0;
#else
    v = kat_expect_len();
    if (v > sizeof expect) {
        (void)fprintf(stderr, "kat_emit: checked tensor exceeds the emitter buffer\n");
        return 2;
    }
    kat_expect(&r, expect);
#endif

    header[0] = 'K';
    header[1] = 'A';
    header[2] = 'T';
    header[3] = 'R';
    header[4] = (unsigned char)(v & 0xFFu);
    header[5] = (unsigned char)((v >> 8) & 0xFFu);
    header[6] = (unsigned char)((v >> 16) & 0xFFu);
    header[7] = (unsigned char)((v >> 24) & 0xFFu);

    f = fopen(argv[1], "wb");
    if (f == 0) {
        (void)fprintf(stderr, "kat_emit: cannot open %s\n", argv[1]);
        return 2;
    }
    (void)fwrite(header, 1, sizeof(header), f);
#if !defined(KAT_SELFCOMPARING)
    (void)fwrite(expect, 1, v, f);
#endif
    if (fclose(f) != 0) {
        (void)fprintf(stderr, "kat_emit: write failed\n");
        return 2;
    }
    return 0;
}

#else /* check build */

/* Freestanding means "this image owns its own startup": M-profile ARM and
 * bare-metal RISC-V. It must NOT be keyed on `__arm__`, because AArch32 Linux
 * defines that too - measured: the armv7hf Linux build then compiled the bare-metal
 * path, supplied no `main`, and glibc's crt1.o failed with "undefined reference to
 * main". A Linux userspace build has a C runtime and takes `main()` instead.
 *
 * 自带启动代码 = M-profile ARM 与裸机 RISC-V。**不能用 `__arm__` 作判据**：AArch32
 * Linux 同样定义它——实测 armv7hf Linux 构建因此编成了裸机路径、不提供 `main`，
 * glibc 的 crt1.o 报 “undefined reference to main”。Linux 用户态有 C 运行时，走 `main()`。 */
#if (defined(__arm__) && defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M')) ||                                \
    (defined(__riscv) && !defined(__linux__))
#define KAT_FREESTANDING 1
#else
#define KAT_FREESTANDING 0
#endif

#if KAT_FREESTANDING
/* Section bounds the linker script provides; the ARM vector table also needs
 * `_estack`. Both scripts define the four data/bss symbols.
 *
 * 链接脚本提供的段边界；ARM 的向量表另外需要 `_estack`。两份脚本都定义了
 * 数据段与 bss 段的四个符号。 */
extern unsigned _sidata[];
extern unsigned _sdata[];
extern unsigned _edata[];
extern unsigned _sbss[];
extern unsigned _ebss[];
#if defined(__arm__)
/* Start of the vector table, named by the linker script (see smoke.ld).
 * 向量表起始地址，由链接脚本给出（见 smoke.ld）。 */
extern unsigned _svectors[];
#endif

/* The job every C runtime does before main, and the reason a bare-metal KAT
 * needs it: without the copy, `.data` holds whatever RAM contained (the k0 KAT
 * found this the hard way -- a garbage registry count on mps2-an505), and without
 * the zeroing, `.bss` does too.
 *
 * Byte-wise on purpose, with `volatile`, so the compiler cannot turn it into a
 * libc `memcpy` call: startup must not depend on the library it is about to make
 * usable, and a libc call here is exactly what made the first version of this
 * step unfollowable on mps2-an505.
 *
 * 每个 C 运行时在 main 之前都要做的事，也是裸机 KAT 非做不可的原因：不搬
 * `.data` 它就等于内存残留值（k0 KAT 就是这么撞见的——mps2-an505 上注册表计数
 * 是垃圾），不清零 `.bss` 同理。
 *
 * 刻意写成 volatile 的逐字节循环，让编译器不能把它变成 libc `memcpy` 调用：启动
 * 代码不该依赖它正在初始化其可用性的库，而第一版正是被那个 libc 调用卡住的。 */
void kat_startup_init(void) {
    volatile unsigned char *src = (volatile unsigned char *)_sidata;
    volatile unsigned char *dst = (volatile unsigned char *)_sdata;

#if defined(__arm__)
    /* Point the vector base at the table this image carries, before anything
     * else can fault. A loader that only fills SP and PC (QEMU's generic
     * `-device loader`) leaves VTOR at 0, so an image linked above address 0
     * faults into a table that is not there: measured on mps2-an505, the
     * HardFault fetch reads 0 at 0x0C, loads PC 0 and dies of INVSTATE instead
     * of reaching the handler. On the boards whose table sits at 0x0 this
     * writes the reset value, so one line covers both shapes.
     *
     * 在可能出异常之前，把向量基址指到本镜像真正带的那张表。只填 SP 和 PC 的
     * 加载器（QEMU 的通用 `-device loader`）会把 VTOR 留在 0，于是链接在非 0
     * 地址的镜像会到一张不存在的表里取向量：mps2-an505 实测取 HardFault 向量时
     * 在 0x0C 读到 0、装载 PC=0、以 INVSTATE 死掉，根本到不了处理函数。表本来
     * 就在 0x0 的板子上这一行写的是复位值，所以一条语句覆盖两种形状。 */
    *(volatile unsigned *)0xE000ED08u = (unsigned)_svectors;
#endif

#if defined(__ARM_FP) && defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M')
    /* Enable CP10/CP11 before anything touches a float. A Cortex-M4F refuses
     * floating-point instructions until the coprocessor is granted, and it
     * refuses them as a fault, not as a slow path: the hard-float variant of
     * this board faulted with exit 13 on the first run, and the measurement
     * bench (`qa/measure/mcu/bench.c`) carries the same six lines for the same
     * reason. Soft-float builds do not reach here -- `__ARM_FP` is undefined
     * for them -- so the M0/M3 images are byte-for-byte what they were.
     *
     * 碰浮点之前先把 CP10/CP11 打开。Cortex-M4F 在协处理器未被授权前拒绝执行浮
     * 点指令，而且是**取故障**、不是走慢路径：这张板的硬浮点变体第一次运行就以
     * exit 13 死在故障上，测量台架（`qa/measure/mcu/bench.c`）出于同样原因也带着
     * 这六行。soft 构建不会走到这里（`__ARM_FP` 未定义），所以 M0/M3 镜像一个字节
     * 都没变。 */
    *(volatile unsigned *)0xE000ED88u |= (unsigned)(0xFU << 20);
    __asm__ volatile("dsb" : : : "memory");
    __asm__ volatile("isb" : : : "memory");
#endif

#if !defined(KAT_SKIP_DATA)
#if defined(KAT_COPY_READ_ONLY)
    /* Diagnostic: read the whole source range, write nothing. Isolates "can the
     * CPU read the .data load image" from "can it write the .data run image". */
    {
        volatile unsigned char sink = 0u;
        while (dst < (volatile unsigned char *)_edata) {
            sink = (unsigned char)(sink ^ *src++);
            dst++;
        }
        if (sink == 0xFFu) {
            (void)sink;
        }
    }
#elif defined(KAT_COPY_WRITE_ONLY)
    /* Diagnostic: write the destination range, read nothing, N bytes at most. */
    {
        unsigned written = 0u;
        while (dst < (volatile unsigned char *)_edata && written < (unsigned)(0x550)) {
            *dst++ = 0x5Au;
            ++written;
#if defined(KAT_WRITE_LIMIT)
            if (written >= (unsigned)(KAT_WRITE_LIMIT)) {
                break;
            }
#endif
        }
    }
#elif defined(KAT_COPY_ZEROS)
    /* Diagnostic: same destination, same length, content independent of the
     * load image. Separates "the payload breaks the runtime" from "writing this
     * range at all breaks something". */
    while (dst < (volatile unsigned char *)_edata) {
        *dst++ = 0u;
    }
#else
    while (dst < (volatile unsigned char *)_edata) {
        *dst++ = *src++;
    }
#endif
#endif
#if !defined(KAT_SKIP_BSS)
    for (dst = (volatile unsigned char *)_sbss; dst < (volatile unsigned char *)_ebss; ++dst) {
        *dst = 0u;
    }
#else
    (void)dst;
#endif
}
#endif

#if KAT_FREESTANDING && defined(__arm__)
/* M-profile reset reads SP from offset 0 and PC from offset 4 of the raw image,
 * so the vector table comes from the linker script and this handler is its only
 * entry. `_estack` is the top of RAM it names.
 *
 * M-profile 复位从裸镜像偏移 0 取 SP、偏移 4 取 PC；向量表由链接脚本给出，本
 * 函数是它唯一的入口；`_estack` 就是它写的 RAM 顶。 */
extern unsigned _estack;
#endif

#if defined(__riscv) && defined(__riscv_vector)
/* The vector unit is off after reset, and nothing else turns it on.
 *
 * `mstatus.VS` resets to Off, so the first `vsetvli` of a vector body traps; and with VS on but
 * `FS` still Off, a floating-point vector instruction traps in turn. Both were measured on
 * rv64-virt while writing gaps G-61, and this chain is the first KAT image to contain vector code
 * at all -- which is why the setup lives here rather than in the chain: it belongs to the target's
 * startup, and a chain that had to remember it would forget it eventually.
 *
 * 复位后向量单元是关的，且没有别人会去打开它。`mstatus.VS` 复位为 Off，向量体的第一条
 * `vsetvli` 就会陷入；只开 VS 而 `FS` 仍为 Off 时，浮点向量指令照样陷入。两条都在写 G-61 时于
 * rv64-virt 上实测过。本链是第一个含向量代码的 KAT 镜像，所以这段放在这里而不是链里：它属于目标
 * 的启动，放在链里早晚会被忘掉。 */
static void kat_enable_vector_state(void) {
    unsigned bits = (1u << 9) | (1u << 13); /* mstatus.VS = Initial, mstatus.FS = Initial */
    __asm__ volatile("csrs mstatus, %0" : : "r"(bits) : "memory");
}
#endif

#if defined(KAT_TIME) && defined(__arm__)
/* The bracket a face-level measurement is built around (S5.1).
 *
 * Why SysTick and not `DWT->CYCCNT`: on the M4 model this repository runs, DWT is not
 * modelled -- `DWT_CTRL` reads back 0 and `CYCCNT` never moves (measured 2026-12-04,
 * Renode 1.17.1, stm32f4_discovery). SysTick does move, and it moves with the work: a
 * loop of 4,096 iterations advanced it by 17,701 ticks, the same loop at 32,768 by
 * 141,565 -- exactly 8x (measured). The emulator's own instruction counter moved
 * 49,233 -> 393,297 over the same two images, also exactly 8x.
 *
 * The counter is 24 bits and a chain run is longer than 2^24 ticks, so the reload
 * interrupt counts the wraps. Every exception vector points at `kat_fault_handler`
 * (see smoke.ld); under `KAT_TIME` that handler answers a SysTick entry by counting it
 * and returning, which is the only change a timing image makes to the verdict path.
 *
 * The values below are read out of the image's RAM by the harness: they are `volatile`
 * and externally linked so the symbol survives `--gc-sections` and `nm` can find it.
 *
 * 为什么用 SysTick 而不是 `DWT->CYCCNT`：本仓跑的 M4 模型没有实现 DWT——`DWT_CTRL`
 * 读回 0，`CYCCNT` 从不变化（2026-12-04 实测，Renode 1.17.1，stm32f4_discovery）。
 * SysTick 会动，而且随工作量动：4,096 次迭代的循环推进 17,701 tick，同一循环 32,768
 * 次是 141,565——正好 8 倍；模拟器自己的指令计数器在同一对镜像上是 49,233 →
 * 393,297，也正好 8 倍（均实测）。
 *
 * 计数器只有 24 位，而一条链的运行超过 2^24 tick，所以由重装中断来数圈数。所有异常
 * 向量都指向 `kat_fault_handler`（见 smoke.ld）；`KAT_TIME` 下它对 SysTick 入口的回应
 * 是记一笔并返回，这是计时镜像对判定路径做的唯一改动。
 *
 * 下面这些值由量具从镜像的 RAM 里读出：它们 `volatile` 且外部链接，好让符号在
 * `--gc-sections` 下存活、`nm` 找得到。 */
volatile unsigned kat_time_start;
volatile unsigned kat_time_end;
volatile unsigned kat_time_wraps;
volatile unsigned kat_time_state; /* 0 = never opened, 1 = open, 2 = closed */

#define KAT_SYST_CSR (*(volatile unsigned *)0xE000E010u)
#define KAT_SYST_RVR (*(volatile unsigned *)0xE000E014u)
#define KAT_SYST_CVR (*(volatile unsigned *)0xE000E018u)
#define KAT_ICSR (*(volatile unsigned *)0xE000ED04u)
#define KAT_SYST_EXCEPTION 15u

static void kat_time_open(void) {
    kat_time_wraps = 0u;
    kat_time_start = 0u;
    kat_time_end = 0u;
    KAT_SYST_RVR = 0x00FFFFFFu;
    KAT_SYST_CVR = 0u;
    KAT_SYST_CSR = 7u; /* ENABLE | TICKINT | CLKSOURCE = cpu */
    /* The first read is taken *after* enabling: a write of 0 to CVR only asks for a
     * reload, and the value it reads back before the reload is not the top of the
     * period. Taking it here makes the elapsed count the difference of two readings
     * of the same register, which is the only form that cannot be off by one period.
     *
     * 第一次读数在使能**之后**取：向 CVR 写 0 只是请求重装，重装之前读回的值不是
     * 周期的顶部。在这里取值，让经过时间成为同一个寄存器两次读数之差——这是唯一
     * 不会差一整圈的写法。 */
    kat_time_start = KAT_SYST_CVR & 0x00FFFFFFu;
    kat_time_state = 1u;
}

static void kat_time_close(void) {
    kat_time_end = KAT_SYST_CVR & 0x00FFFFFFu;
    KAT_SYST_CSR = 0u; /* stop before anything else can read the bracket */
    kat_time_state = 2u;
}
#endif

/* External linkage, not `static`: the RISC-V start stub below calls it by name.
 * 外部链接而非 `static`：下面的 RISC-V 启动桩按名字调用它。 */
int kat_check(void) {
    kat_result r;
    /* Zero on every build that does not bracket time; the report lines always print it, because a
     * missing field would make the harness guess whether a number existed.
     *
     * 不量时间的构建里恒为 0；报告行总是把它打印出来，因为缺一个字段会让量具去猜"那个数到底
     * 有没有"。 */
    unsigned long long kat_elapsed_ns = 0ull;
#if !defined(KAT_SELFCOMPARING) && !defined(KAT_NO_VERIFY)
    unsigned char expect[KAT_EXPECT_LEN];
#endif
#if defined(__riscv) && defined(__riscv_vector)
    /* Before the first vector instruction of the image, which is inside the chain. */
    kat_enable_vector_state();
#endif
    /* The image certifies the **reference** tier, and says so instead of relying
     * on it. The operators register on every entry now, so on a target whose
     * build carries a vector tier (aarch64, armv7hf+neon-vfpv4, rv64gcv) the
     * policy would otherwise become that tier on the first operator call and the
     * goldens, which are emitted by the host's reference run, would stop being
     * bit-comparable -- memcmp at the end of every chain would go red for a
     * reason that has nothing to do with the graph.
     *
     * 本镜像认证的是**参考档**，而且写出来而不是靠默认。算子现在每次入口都注册，
     * 所以在带向量档的构建上（aarch64、armv7hf+neon-vfpv4、rv64gcv），策略会在第一次
     * 调算子时变成那一档，而由宿主参考运行发射的 golden 就不再逐位可比——每条链末尾的
     * memcmp 会为了与图无关的理由变红。 */
    if (kat_pin_reference_tier() != 0) {
        return KAT_EXIT_CHAIN;
    }
#if defined(KAT_TIME) && defined(__arm__)
    /* The bracket covers the chain and nothing else: the tier pin and the comparison are
     * identical between the two faces, so charging them to either side would only dilute
     * the ratio toward 1 -- and a diluted ratio cannot manufacture a win.
     *
     * 计价区间只包住链本身：档位钉与比对在两面之间完全相同，把它们算到任何一边只会把比值
     * 稀释向 1——而被稀释的比值造不出胜负。 */
    kat_time_open();
#endif
    /* Userspace time ruler (ADR-S8). On a Linux target the chain is timed by `clock_gettime`, not
     * by a target counter: qemu-user has no cycle counter to read, and the harness cannot time the
     * process because the runner's own startup is larger than the chain (`k2i8` finishes in 0.01 s).
     * The number is **host** time spent emulating, so it is admissible only as a relative A/B
     * between two faces of the same image, paired with the dynamic instruction count.
     *
     * 用户态时间尺子（ADR-S8）。Linux 目标上用 `clock_gettime` 而不是目标侧计数器：qemu-user
     * 没有周期计数器可读，而量具不能给进程计时，因为运行器自身的启动比链还长（`k2i8` 0.01 s
     * 就结束）。这个数是**宿主**花在模拟上的时间，所以只能当同一镜像两个面之间的相对 A/B，
     * 而且必须与动态指令数成对使用。 */
#if defined(KAT_TIME) && !KAT_FREESTANDING && !defined(__arm__)
    struct timespec kat_t0;
    struct timespec kat_t1;
    (void)clock_gettime(CLOCK_MONOTONIC, &kat_t0);
#endif
    /* `KAT_REPEAT` turns the chain into a hot loop, so a face has enough work to measure. It exists
     * because the qemu-user faces are otherwise **below the host timer's resolution**: `k2i8` runs
     * 209,215 instructions and finishes in 0.01 s, which is one tick of `/usr/bin/time` (measured
     * 2026-12-07). It is a measurement switch only -- a chain with cross-call state would change
     * meaning under it, so it is used on the stateless faces and nowhere else.
     *
     * `KAT_REPEAT` 把链变成热循环，让一个面有足够的活可量。它存在的原因是 qemu-user 的面否则
     * **低于宿主计时器的分辨率**：`k2i8` 跑 209,215 条指令、0.01 s 结束，那是 `/usr/bin/time`
     * 的一格（2026-12-07 实测）。它只是测量开关——带跨调用状态的链在它下面会变意思，所以只用在
     * 无状态的面上。 */
    int status = INFR_OK;
#if defined(KAT_REPEAT) && KAT_REPEAT > 1
    for (unsigned kat_rep = 0u; kat_rep < (unsigned)KAT_REPEAT; ++kat_rep) {
        status = kat_run(&r);
        if (status != INFR_OK) {
            break;
        }
    }
#else
    status = kat_run(&r);
#endif
#if defined(KAT_TIME) && defined(__arm__)
    kat_time_close();
#endif
#if defined(KAT_TIME) && !KAT_FREESTANDING && !defined(__arm__)
    (void)clock_gettime(CLOCK_MONOTONIC, &kat_t1);
    kat_elapsed_ns = ((unsigned long long)kat_t1.tv_sec - (unsigned long long)kat_t0.tv_sec) * 1000000000ull +
                     (unsigned long long)kat_t1.tv_nsec - (unsigned long long)kat_t0.tv_nsec;
#endif

    if (status != INFR_OK) {
#if defined(KAT_STATUS_CODE)
        /* Diagnostic: carry the chain's status out as 60 + status, so a probe can
         * tell INVALID_ARGUMENT (61) from UNSUPPORTED (62), BUFFER_TOO_SMALL (63)
         * and NOT_IMPLEMENTED (64) without a debugger. Default builds keep the
         * single 10, because a verdict must be one number.
         *
         * 诊断：把链返回的状态码以 60 + status 带出来，探针不必调试器就能区分
         * INVALID_ARGUMENT(61) / UNSUPPORTED(62) / BUFFER_TOO_SMALL(63) /
         * NOT_IMPLEMENTED(64)。默认构建仍是单一的 10，因为判定只能是一个数。 */
        return (int)(60 + status);
#else
        return KAT_EXIT_CHAIN;
#endif
    }
#if defined(KAT_STAGE)
    /* Bisect probe. Returning here instead of continuing matters: with the chain
     * cut short the result struct is only partly written, and running the
     * expectation on it turns the run into garbage-shaped float work -- a
     * measurement that changes what it measures. So the probe reports the stage
     * it reached and does nothing else.
     *
     * 二分探针。这里直接返回而不是往下走是有原因的：链被截断后结果结构体只写了一
     * 部分，再拿它跑期望计算，等于用垃圾数据做浮点运算——那是一个会改变被测量对象
     * 的测量。所以探针只报“走到了第几阶段”，别的什么都不做。 */
    return 100 + (KAT_STAGE);
#endif
#if defined(KAT_SELFCOMPARING)
    /* The verdict is the counters the chain filled in. `missing` is a contradiction between the
     * matrix and the registry, not a disagreement, and it gets its own code so the two are never
     * confused in a log. A disagreement carries the cell index (capped) because that is the one
     * piece of information a debugger would otherwise be needed for.
     *
     * 判定来自链填好的计数。`missing` 是矩阵与注册表矛盾、不是不一致，因此单独一个码，免得日志里
     * 混淆。不一致会把格下标带出来（封顶），因为那是唯一本来需要调试器才能拿到的信息。 */
    if (r.missing != 0u) {
        return KAT_EXIT_TIER_MISSING;
    }
    if (r.mismatched != ~0u) {
#if defined(KAT_K3_DIAG)
        /* Diagnostic: name the cell *and* the corpus length in one exit code, 100 + cell*16 +
         * length index. The default build keeps the single documented code, because a verdict must
         * be one number; this exists because a target has no console to print to, and bisecting
         * twelve lengths by rebuild is the alternative.
         *
         * 诊断：一个退出码同时给出格与语料长度，100 + cell*16 + 长度下标。默认构建仍是那个单一
         * 的判定码——判定只能是一个数；这段存在的理由是目标上没有控制台可打印，而替代方案是
         * 重编十二次来二分长度。 */
        return 100 + (int)(r.mismatched * 16u) + (int)r.length_index;
#else
        return KAT_EXIT_TIER_DIFF + (int)(r.mismatched < 8u ? r.mismatched : 8u);
#endif
    }
    if (r.compared == 0u || r.elements == 0ul) {
        /* Nothing compared is not a pass: it would make an image built without the tier sources
         * look green -- or, worse, one whose cells were called with the wrong arguments and
         * agreed only because both rows refused. Both counters have to be non-zero.
         *
         * 「什么都没比」不是通过：否则没编进档位源的镜像会变绿；更糟的是格被用错参数调用，
         * 两个行都拒绝因而"一致"。两个计数都必须非零。 */
        return KAT_EXIT_TIER_MISSING;
    }
    return 0;
#elif defined(KAT_REPORT_BYTES) && KAT_REPORT_BYTES && !KAT_FREESTANDING
    /* Userspace only: report how many output bytes differ and by how much, instead of the byte
     * verdict. The int8 face needs its own mode because the fp32 one reads the expectation as
     * floats -- a byte-level disagreement reinterpreted as fp32 words is not a smaller number, it
     * is a meaningless one.
     *
     * 仅用户态：报出有多少输出字节不同、差多少，而不是只给一个字节判定。int8 面要自己的模式，
     * 因为 fp32 那个模式把期望读成 float——把字节级分歧重解释成 fp32 字不是更小的数，而是没有
     * 意义的数。 */
    kat_expect(&r, expect);
    {
        const signed char *got = (const signed char *)(const void *)expect;
        const signed char *want = (const signed char *)(const void *)kat_expect_bytes;
        const size_t count = (size_t)KAT_EXPECT_LEN;
        unsigned mismatch = 0u;
        int worst = 0;
        size_t worst_at = 0u;
        size_t i;
        for (i = 0u; i < count; ++i) {
            int delta = (int)got[i] - (int)want[i];
            if (delta < 0) {
                delta = -delta;
            }
            if (delta != 0) {
                mismatch++;
            }
            if (delta > worst) {
                worst = delta;
                worst_at = i;
            }
        }
        /* Same channel as the fp32 mode: the runner forwards a guest's stdout only when the run
         * fails, so the number a passing run produced has to travel through a file.
         *
         * 与 fp32 模式同一个通道：运行器只在失败时转发 guest 的 stdout，所以通过的那次运行量到的
         * 数字必须走文件。 */
        FILE *report = fopen("kat_report.txt", "w");
        if (report != NULL) {
            (void)fprintf(report, "count=%u mismatch=%u worst=%d at=%u tol=%d repeat=%u elapsed_ns=%llu\n",
                          (unsigned)count, mismatch, worst, (unsigned)worst_at, (int)(KAT_REPORT_TOL_I8),
                          (unsigned)(KAT_REPEAT_COUNT), kat_elapsed_ns);
            (void)fclose(report);
        }
        (void)printf("[kat] KAT_REPORT_BYTES count=%u mismatch=%u worst=%d at=%u tol=%d repeat=%u "
                     "elapsed_ns=%llu\n",
                     (unsigned)count, mismatch, worst, (unsigned)worst_at, (int)(KAT_REPORT_TOL_I8),
                     (unsigned)(KAT_REPEAT_COUNT), kat_elapsed_ns);
        return worst <= (int)(KAT_REPORT_TOL_I8) ? 0 : KAT_EXIT_EXPECT;
    }
#elif defined(KAT_REPORT_DIFF) && KAT_REPORT_DIFF && !KAT_FREESTANDING
    /* Userspace only: print the worst **relative** deviation from the golden instead of a byte
     * verdict. S5.5 needs this because the SoC face's F1 (a vendor library) is not bit-identical
     * to the in-tree reference -- a vectorised reduction keeps its own accumulators -- and exit 11
     * ("they differ") says nothing about by how much. The tolerance is a compile-time number, so
     * it appears in the build command that produced the verdict.
     *
     * The comparison assumes fp32 outputs, which is what the chains that use this switch carry.
     * The floor of 1e-6 on the denominator keeps a near-zero golden from turning a tiny absolute
     * difference into an enormous relative one.
     *
     * 仅用户态：打印与 golden 的**最大相对偏差**，而不是字节判定。S5.5 需要它，因为 SoC 面的 F1
     * （厂商库）与仓内参考不是逐位相同——向量化的归约自带累加器——而 exit 11（"不一致"）并不
     * 说明差多少。容差是编译期常量，所以它出现在产生该判定的构建命令里。
     *
     * 比较假定输出是 fp32，用这个开关的链都是。分母的 1e-6 地板防止"接近零的 golden"把一个很小的
     * 绝对差变成巨大的相对值。 */
    kat_expect(&r, expect);
    {
        const float *got = (const float *)(const void *)expect;
        const float *want = (const float *)(const void *)kat_expect_bytes;
        const size_t count = (size_t)KAT_EXPECT_LEN / sizeof(float);
        double worst = 0.0;
        size_t worst_at = 0u;
        size_t i;
        for (i = 0u; i < count; ++i) {
            const double reference = (double)want[i];
            const double produced = (double)got[i];
            const double scale = fabs(reference) > 1e-6 ? fabs(reference) : 1e-6;
            const double relative = fabs(produced - reference) / scale;
            if (relative > worst) {
                worst = relative;
                worst_at = i;
            }
        }
        /* The runner prints a guest's stdout only when the run fails, so a passing run's
         * number would be invisible -- measured: both faces exited 0 and the harness saw
         * `worst=None`. Write it to a file the driver reads, and keep the printf for a
         * hand-run of the image.
         *
         * 运行器只在失败时转发 guest 的 stdout，于是**通过**的那次运行里的数字看不见——实测：
         * 两个面都 exit 0，量具读到 `worst=None`。所以写进一个文件供驱动读取，同时保留 printf
         * 以便手工跑镜像。 */
        FILE *report = fopen("kat_report.txt", "w");
        if (report != NULL) {
            (void)fprintf(report, "count=%u worst=%.6e at=%u tol=%.6e repeat=%u elapsed_ns=%llu\n", (unsigned)count,
                          worst, (unsigned)worst_at, (double)(KAT_REPORT_TOL), (unsigned)(KAT_REPEAT_COUNT),
                          kat_elapsed_ns);
            (void)fclose(report);
        }
        (void)printf("[kat] KAT_REPORT_DIFF count=%u worst=%.6e at=%u tol=%.6e repeat=%u elapsed_ns=%llu\n",
                     (unsigned)count, worst, (unsigned)worst_at, (double)(KAT_REPORT_TOL), (unsigned)(KAT_REPEAT_COUNT),
                     kat_elapsed_ns);
        return worst <= (double)(KAT_REPORT_TOL) ? 0 : KAT_EXIT_EXPECT;
    }
#elif defined(KAT_NO_VERIFY)
    /* A measurement image: its verdict is the number the bracket left in RAM, and the
     * comparison is deliberately not run.
     *
     * This is not a relaxation of "nothing compared is not a pass": the image that
     * certifies this chain is the *same chain built without this switch*, and it still
     * compares. A measurement image exists only because the F1 face's arithmetic is
     * expected to differ in the last bits (2026-12-03: `--tier x86` agrees on structural
     * cells and disagrees on arithmetic ones, exit 11), and a run that stopped at the
     * first disagreement would time a truncated chain.
     *
     * 测量镜像：它的判定是区间留在 RAM 里的那个数，比对故意不跑。
     *
     * 这不是对「什么都没比不是通过」的放松：为本链背书的是**不带这个开关的同一条链**，
     * 它照旧比对。测量镜像存在的唯一理由是 F1 面的算术预计会在末位不同（2026-12-03：
     * `--tier x86` 在结构格上一致、算术格上不一致，exit 11），而在第一次不一致处停下的
     * 运行计时的是一条被截断的链。 */
    (void)r;
    return 0;
#else
    kat_expect(&r, expect);
    if (memcmp(expect, kat_expect_bytes, KAT_EXPECT_LEN) != 0) {
        return KAT_EXIT_EXPECT;
    }
    return 0;
#endif
}

#if KAT_FREESTANDING && defined(__arm__)

static void kat_exit(int code) {
    /* SYS_EXIT_EXTENDED (0x20): a two-word block, reason = ADP_Stopped_
     * ApplicationExit (0x20026) and the subcode, which QEMU returns as the
     * process exit status. Plain SYS_EXIT cannot express a failing code.
     *
     * SYS_EXIT_EXTENDED（0x20）：两字块，reason = ADP_Stopped_ApplicationExit
     * (0x20026) 与 subcode；QEMU 把 subcode 作为进程退出码。朴素 SYS_EXIT
     * 无法表达失败码。 */
    unsigned block[2];
    block[0] = 0x20026u;
    block[1] = (unsigned)code;
    {
        register unsigned r0 __asm__("r0") = 0x20u;
        register unsigned r1 __asm__("r1") = (unsigned)(uintptr_t)block;
        __asm__ volatile("bkpt 0xAB" : : "r"(r0), "r"(r1) : "memory");
    }
    for (;;) {
    }
}

/* SYS_WRITE0 is unused by the verdict path and QEMU discards it without a
 * console chardev, so the fault site is recovered from exit codes instead (see
 * KAT_FAULT_SLICE below). Kept out of the binary on purpose.
 *
 * SYS_WRITE0 不在判定路径上、且 QEMU 没接控制台时会丢弃它，所以出错位置改用
 * 退出码切片重建（见下面的 KAT_FAULT_SLICE）。刻意不进二进制。 */

void reset_handler(void) {
    kat_startup_init();
    kat_exit(kat_check());
}

#if defined(KAT_FAULT_SLICE)
#if !defined(KAT_FAULT_REG)
/* Exception frame word to report: 6 = PC (the faulting instruction), 5 = LR.
 * 取哪一帧字：6 = PC（出错指令），5 = LR。 */
#define KAT_FAULT_REG 6
#endif

/* Naked, so the stack pointer still points at the exception frame when it is read;
 * the asm then hands the frame base to an ordinary C function, which is free to
 * push. Kept in the diagnostics build only.
 *
 * naked 入口：读栈指针时它仍指向异常帧；汇编随后把帧基址交给普通 C 函数，那边
 * 随便压栈都不影响。只在诊断构建里存在。 */
__attribute__((naked, noreturn)) void kat_fault_report(void) {
    __asm__ volatile("mrs r0, msp\n\t"
                     "b kat_fault_report_from\n");
}

void kat_fault_report_from(unsigned frame_base) {
    kat_exit((int)((((const unsigned *)frame_base)[KAT_FAULT_REG] >> (8 * KAT_FAULT_SLICE)) & 0xFFu));
}
#endif

#if defined(KAT_FAULT_DUMP)
/* Park the exception frame and the fault status registers in a fixed RAM range so a
 * run with no debugger can be read from outside (QEMU monitor `xp /14xw 0x700000`).
 * Needed because an exit code carries one byte and the frame alone cannot tell an
 * undefined instruction from a stacking failure — CFSR/HFSR can.
 *
 * 把异常帧与故障状态寄存器停到一块固定 RAM，供无调试器的运行从外部读取（QEMU monitor
 * `xp /14xw 0x700000`）。原因：退出码只能带一个字节，而光看帧分不清“未定义指令”和
 * “入栈失败”，CFSR/HFSR 能分清。 */
#define KAT_DUMP_BASE 0x00700000u

__attribute__((naked, noreturn)) void kat_fault_dump(void) {
    __asm__ volatile("mrs r0, msp\n\t"
                     "b kat_fault_dump_from\n");
}

void kat_fault_dump_from(unsigned frame_base) {
    volatile unsigned *out = (volatile unsigned *)KAT_DUMP_BASE;
    unsigned i;

    out[0] = frame_base;
    for (i = 0u; i < 8u; ++i) {
        out[1u + i] = ((const unsigned *)frame_base)[i];
    }
    out[9] = *(volatile unsigned *)0xE000ED28u;  /* CFSR: what kind of fault */
    out[10] = *(volatile unsigned *)0xE000ED2Cu; /* HFSR: forced/escalated? */
    out[11] = *(volatile unsigned *)0xE000ED34u; /* MMFAR */
    out[12] = *(volatile unsigned *)0xE000ED38u; /* BFAR */
    out[13] = 0x5A5A5A5Au;                       /* marker: dump completed */
    for (;;) {
    }
}
#endif

/* Every fault vector points here (see smoke.ld). A fault is a verdict, not a
 * lockup: without this the CPU reads the HardFault vector out of whatever byte
 * follows .text and double-faults, which looks like "qemu died" instead of
 * "this binary faulted". The exit code keeps it distinguishable from a plain
 * expectation mismatch.
 *
 * 所有异常向量都指向这里（见 smoke.ld）。异常也是判定结果而不是挂死：没有它时
 * CPU 会把 .text 后面的字节当 HardFault 向量、直接双异常，看起来像“qemu 挂了”
 * 而不是“这个镜像异常了”。用独立退出码把它与期望不符区分开。 */
void kat_fault_handler(void) {
#if defined(KAT_TIME)
    /* Every vector points here, SysTick's included, so a reload interrupt arrives as a
     * "fault". A timing image wants it counted, not fatal -- and it must return *before*
     * the frame reading below, which would otherwise treat the stacked interrupt frame as
     * the fault it is looking for.
     *
     * `ICSR.VECTACTIVE` is the exception number being serviced; 15 is SysTick.
     *
     * 所有向量都指向这里，SysTick 也在其中，所以一次重装中断是以"异常"的面目到达的。
     * 计时镜像要的是记一笔而不是致命——而且必须在下面读帧之前返回，否则会把压好的中断
     * 帧当成它要找的那个故障。`ICSR.VECTACTIVE` 是正在服务的异常号，15 是 SysTick。 */
    if ((KAT_ICSR & 0x1FFu) == KAT_SYST_EXCEPTION && kat_time_state == 1u) {
        ++kat_time_wraps;
        return;
    }
#endif
    /* The M-profile exception frame sits at MSP on entry:
     * [0..3] R0-R3, [4] R12, [5] LR, [6] PC (the faulting instruction), [7] xPSR.
     *
     * With KAT_FAULT_SLICE=n the handler exits with byte n of one of those words
     * instead of the plain 13: QEMU discards semihosting SYS_WRITE0 without a
     * console, so a few runs reconstruct the fault site when nothing else can.
     * KAT_FAULT_REG picks which word (default 6, the PC; 5 is the LR). The default
     * build keeps the plain code, because a verdict must be one number.
     *
     * M-profile 异常帧在入口处就在 MSP 上：[6] 是出错指令地址、[5] 是 LR。带
     * KAT_FAULT_SLICE=n 时退出码变成所选字（KAT_FAULT_REG，默认 6，取 5 则是 LR）
     * 的第 n 个字节——QEMU 在没有控制台时会丢弃 SYS_WRITE0，几次运行就能重建出错
     * 位置；默认构建仍是单纯一个码，因为判定只能是一个数。
     *
     * The MSP must be read before anything is pushed: a normal C prologue moves the
     * stack pointer, and then `frame[6]` reads past the real frame. Measured: it
     * reported four identical zero slices, i.e. "faulted at address 0", which sends
     * the investigation the wrong way.
     *
     * MSP 必须在任何压栈之前读：普通 C 函数序言会移动栈指针，之后 `frame[6]` 读到
     * 真帧之外。实测四个切片全读出 0（"在地址 0 出错"），把排查带偏。 */
#if defined(KAT_FAULT_SLICE)
    kat_fault_report();
    for (;;) {
    }
#elif defined(KAT_FAULT_DUMP)
    kat_fault_dump();
    for (;;) {
    }
#else
    kat_exit(KAT_EXIT_FAULT);
#endif
}

#elif KAT_FREESTANDING

/* External linkage on purpose: the start stub below is written in asm and looks
 * these up by name, so they must not be `static` (a static symbol has no link
 * name the assembler can reach).
 *
 * 刻意用外部链接：下面的启动桩是汇编写的，按名字找这两个符号；`static` 的符号
 * 没有汇编器能找到的链接名。 */
void kat_exit(int code) {
    /* SiFive test finisher: QEMU exits with the 16-bit code written above the
     * 0x5555 magic. RISC-V semihosting is not serviced by QEMU 8.2 (measured).
     *
     * SiFive test finisher：向 0x5555 魔数之上写 16 位码，QEMU 即以该码退出。
     * QEMU 8.2 不服务 RISC-V semihosting（实测）。 */
    *(volatile unsigned *)0x100000u = ((unsigned)code << 16) | 0x5555u;
    for (;;) {
    }
}

__asm__(".section .text.start,\"ax\"\n"
        ".globl _start\n"
        "_start:\n"
        "  li sp, 0x80200000\n"
        "  call kat_startup_init\n"
        "  call kat_check\n"
        "  call kat_exit\n"
        "  tail _start\n");

#else

/* Host and Linux userspace: the C runtime already did the startup, `main` returns
 * the verdict, and the shell forwards it as the exit status.
 *
 * 宿主与 Linux 用户态：启动已由 C 运行时完成，`main` 的返回值就是判定，由 shell
 * 转成退出码。 */
int main(void) { return kat_check(); }

#endif

#endif /* KAT_EMIT */
