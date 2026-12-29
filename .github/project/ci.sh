#!/usr/bin/env bash
# Project-owned gates, called by the template's `project-gates` job.
#
# The template reserves this one hook on purpose: a derived project adds its own
# checks here instead of editing a template workflow, so the next template
# upgrade does not have to reconcile a hand-merged job list. The job runs this
# file when it exists and prints a notice when it does not, which is why a gate
# that is only listed in a local note is a gate that never runs.
#
# Every gate prints its own verdict and exits non-zero when red; this script runs
# them all and fails if any of them failed, so one red gate does not hide the
# verdict of the next.
#
# 模板预留的项目门禁钩子。派生项目在这里加自己的检查，而不是去改模板
# workflow —— 这样模板升级时不必再手工合并 job 列表。钩子存在时执行它，不存在时
# 只打印一条 notice，所以"只写在本地笔记里的门禁"等于没跑。

set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1

# docannot and census read YAML; the hook has no step of its own to install it.
if ! python3 -c "import yaml" >/dev/null 2>&1; then
    python3 -m pip install --quiet --only-binary :all: pyyaml || {
        echo "::error::ci.sh could not install pyyaml, so the YAML-reading gates cannot run"
        exit 1
    }
fi

status=0
# `format_parity_gate.py` is deliberately **not** here: it imports numpy and onnx and reads the
# TFLite schema out of the gitignored `workspace/`, none of which this job has. Running it here
# failed the gate for a reason that had nothing to do with the tree (run 48011521064, 2026-12-08)
# and skipped five downstream jobs. It is declared in `toolchains.json:heavy_checks` as
# `front-end-parity`, which is where `ci_policy_gate` Y5 requires a check this job cannot run.
#
# `model_block_gate.py` is likewise **not** in the CI gate list: it needs numpy, onnx,
# onnxruntime and the built `infinfer_python` extension, and is declared as the `model_block`
# heavy check. When those dependencies are absent it prints SKIP and exits non-zero (2) rather
# than returning 0 as if it had verified the block numerics.
#
# `format_parity_gate.py` 刻意**不**在这里：它 import numpy 与 onnx，还要从 gitignore 的 `workspace/`
# 里读 TFLite schema，这三样本作业都没有。放在这里会让门禁因与树无关的原因变红（run 48011521064，
# 2026-12-08），并顺带跳过五个下游作业。它已作为 `front-end-parity` 声明在
# `toolchains.json:heavy_checks` 里——那正是 `ci_policy_gate` Y5 要求"本作业跑不了的检查"待的地方。
# `model_block_gate.py` 同样不列入这里：它需要 numpy、onnx、onnxruntime 和已构建的
# `infinfer_python` 扩展，作为 `model_block` 重检查声明；缺依赖时它打印 SKIP 并以非零
# （2）退出，而不是返回 0 冒充已验证。
GATES="sources.py pid_pin_gate.py docannot_gate.py census_gate.py body_gate.py since_gate.py registry_gate.py profile_gate.py isa_gate.py apicontract_gate.py rootlayout_gate.py scope_gate.py toolchain_gate.py initform_gate.py sanitize_gate.py header_dialect_gate.py coverage_gate.py procdocs_gate.py claim_gate.py gaps_gate.py deps_gate.py docvoice_gate.py docpath_gate.py docshape_gate.py doclang_gate.py scaffold_gate.py ci_policy_gate.py compliance_gate.py p3_gate.py plan_gate.py vendor_gate.py vendor_capability_gate.py measurement_gate.py bare_consumer_gate.py grad_gate.py trim_gate.py budget_gate.py stack_gate.py infr_security_gate.py infr_claims_gate.py notes_leak_gate.py coverage_note_gate.py vocab_gen.py format_schema_gate.py blob_vocab_gate.py node_vocab_gate.py op_dod_gate.py grad_coverage_gate.py syslibs_gate.py contract_surface_gate.py docidentity_gate.py dtype_coverage_gate.py external_weight_gate.py llm_coverage_gate.py structure_extension_gate.py"
for gate in ${GATES}; do
    echo "--- .github/project/${gate}"
    python3 ".github/project/${gate}" || status=1
done

# The gates' own proofs. A gate that cannot be shown to fail is a gate nobody should trust, and its
# fixture is the thing that breaks silently when a rule's wording changes -- measured: adding the
# deps licence rule turned four of its fixtures red, and nothing noticed, because `--selftest` was
# only ever run by hand. All 21 run in under two seconds.
# 门禁自己的证明。一条证明不了会红的闸不值得信任，而规则的措辞一改，坏掉的正是它的 fixture——
# 实测：给 `deps` 加许可规则后它的四条 fixture 变红，而没人发现，因为 `--selftest` 只被手工跑过。
# 全部合起来是秒级，不是分钟级。
for gate in ${GATES}; do
    echo "--- .github/project/${gate} --selftest"
    python3 ".github/project/${gate}" --selftest || status=1
done

# The generated documentation surface is a contract: it is the requirement intake, so a page that
# has drifted from the matrix is a wrong answer, not a stale file.
# 生成出来的文档面是一份契约：它就是需求入口，所以与矩阵脱节的那一页是**错误答案**，不是过期文件。
# Both are checked for drift, and both must be able to fail the run -- a page that cannot fail the
# build is a page nobody re-generates.
#
# 两页都查漂移，而且都必须能让整轮失败——一页不能弄红构建的页面，就是没人会重新生成的那一页。
# The two front ends must land in the same bytes. `onnx_subset` is proven by the importer's own
# selftest, `tflite_subset` by its: each builds a one-operator model, translates it, and compares
# the result to a blob written by hand. Running only one of them would be the same mistake as
# having one door -- the claim is that the model behaves the same whichever side it came from.
#
# 两个前端必须落在同一批字节上：`onnx_subset` 由导入器自己的 selftest 证明，`tflite_subset` 由它
# 自己的——各自造一个单算子模型、翻译、再与手写 blob 比对。只跑其中一个，与"只开一扇门"是同一个错。
#
# The two are not equally available, and pretending otherwise is how a check stops running. The
# ONNX importer needs the `onnx` package, so that half runs when it imports and says **in the log**
# when it does not. The `.tflite` half needs numpy and the generated TFLite schema, which lives
# under `workspace/` -- gitignored, so a clean checkout has no copy -- and the script therefore
# skips itself with the reason printed (INV-6). Measured the loud way: this hook used to call it
# unconditionally, and every push from the commit that wired it in went red on a fresh runner.
#
# 两者的可运行性并不相同，假装相同正是检查悄悄停跑的方式。ONNX 导入器要 `onnx` 包，所以那半在它可
# 导入时运行、不可导入时**在日志里**说没跑。`.tflite` 那半要 numpy 与生成的 TFLite schema，而后者住在
# `workspace/` 下——被 gitignore，干净 checkout 没有副本——所以脚本自己**跳过并打印原因**（INV-6）。
# 这一课是撞出来的：这个钩子原先无条件调用它，于是从把它接进来的那次提交起，全新 runner 上每次 push
# 都红。
if python3 -c "import onnx" >/dev/null 2>&1; then
    python3 .github/project/qa/prep/emit_onnx_blob.py --selftest || status=1
    # The importer's own rule for the one dynamic dimension it reads. Found by a real model
    # (`onnx/models` resnet18-v1-7 declares `['N', 3, 224, 224]`), which used to fail at `Gemm`
    # because a symbolic batch became a zero extent.
    #
    # 导入器对"它唯一读的那个动态维"自己的规则。由一份真模型发现（`onnx/models` 的
    # resnet18-v1-7 声明 `['N', 3, 224, 224]`），此前它会在 `Gemm` 处失败，因为符号化批次被读成了
    # 零长度。
    python3 api/infinfer_import/onnx_subset.py --selftest || status=1
    # The ONNX half of `transpose_conv`, held to the **committed TFLite fixture's own graph**: the
    # two front ends must land on the same slots, the same payload bytes and the same packed
    # geometry, or one of them is wrong about a filter layout nobody would notice from a shape.
    #
    # `transpose_conv` 的 ONNX 那一半，被按住比对**已提交 TFLite 夹具自己的图**：两个前端必须落在
    # 同样的槽、同样的载荷字节与同样的打包几何上，否则其中一个对某个滤波器布局判断错了，而那是从
    # 形状上看不出来的。
    python3 .github/project/qa/prep/emit_onnx_transconv_blob.py --selftest || status=1
    # And the **composition** a segmentation head is: `Conv -> ConvTranspose -> Conv` with two graph
    # outputs. Each of the three operators has its own test; only this one can notice that the chain
    # is wired the other way round.
    #
    # 以及分割头**本身**的那个组合：`Conv -> ConvTranspose -> Conv` 加两个图输出。三个算子各有自己的
    # 测试；只有这一条能发现整条链接反了。
    python3 .github/project/qa/prep/emit_onnx_seg_blob.py --selftest || status=1
    # And the product a segmentation mask actually needs, imported from a hand-built export: the
    # one place where `matmul`'s `(m, k, n)` record and a `Reshape`-fed operand meet. Needs numpy
    # and `onnx`, not torch, so it runs wherever the block above does.
    #
    # 以及分割 mask 真正需要的那个乘积，从一份手搭的导出导入：`matmul` 的 `(m, k, n)` 记录与
    # `Reshape` 喂来的操作数相遇的唯一一处。它要 numpy 与 `onnx`、不要 torch，所以上面那段能跑
    # 的地方它就能跑。
    python3 .github/project/qa/prep/emit_onnx_matmul_blob.py --selftest || status=1
else
    echo "[ci] emit_onnx_blob.py --selftest NOT run: this python3 has no 'onnx' package"
    echo "[ci] emit_onnx_transconv_blob.py --selftest NOT run: this python3 has no 'onnx' package"
    echo "[ci] emit_onnx_seg_blob.py --selftest NOT run: this python3 has no 'onnx' package"
    echo "[ci] emit_onnx_matmul_blob.py --selftest NOT run: this python3 has no 'onnx' package"
fi
# The whole-tail fixture is generated from a **real torch export**, so regenerating it needs torch
# -- which no runner in this project has. Saying so in the log is the point: a fixture whose
# generator silently never runs is a fixture nobody can rebuild, and the difference between "checked
# and green" and "not checked" must not have to be inferred from the absence of a line.
#
# 整条尾巴的夹具是从一份**真的 torch 导出**生成的，所以复算它要 torch——本项目的 runner 都没有。
# 把这件事写进日志才是重点：一个生成器从不运行的夹具，是谁也重建不了的夹具，而“检查过且绿”与
# “没检查”之间的差别，不该靠日志里少了一行去推断。
if python3 -c "import torch" >/dev/null 2>&1; then
    python3 .github/project/qa/prep/emit_onnx_seg_mask_blob.py --selftest || status=1
else
    echo "[ci] emit_onnx_seg_mask_blob.py --selftest NOT run: this python3 has no 'torch' package"
fi
python3 .github/project/qa/prep/tflite_subset.py || status=1
# The two int8 fixture generators are pure Python: no numpy, no flatbuffers, no generated schema, so
# they run everywhere and their own claims stay checked on a clean runner. The `.tflite` *importer*
# above is the one that needs the workspace schema; keeping the distinction explicit is what stops a
# dependency from quietly turning into a skip.
#
# 两个 int8 夹具生成器都是纯 Python：不要 numpy、不要 flatbuffers、不要生成的 schema，所以在任何环境
# 都能跑，它们自己的主张在干净 runner 上也被检查。需要 workspace schema 的是上面那个 `.tflite`
# **导入器**——把这条界线写明，才不会有依赖悄悄变成跳过。
python3 .github/project/qa/prep/emit_k2_i8_blob.py --selftest || status=1
python3 .github/project/qa/prep/emit_k_i8_conv_fc.py --selftest || status=1
# The first fixture whose graph is **structural** rather than convolutional, so the reader's
# non-convolution branch is checked on a clean runner too. Pure standard library, same as the two
# above.
# 第一份图是**结构**而不是卷积的夹具，于是读取器的非卷积分支在干净 runner 上也会被检查；
# 与上面两份一样只用标准库。
python3 .github/project/qa/prep/emit_i8_concat_blob.py --selftest || status=1
python3 .github/project/qa/prep/emit_i8_struct_blob.py --selftest || status=1
python3 .github/project/qa/prep/emit_i8_math_blob.py --selftest || status=1
# This one needs the real model and the schema, so it skips with a reason on a clean runner -- the
# same boundary as `tflite_subset` above, and the reason is printed rather than implied.
# 这一份要真实模型与 schema，所以干净 runner 上按理由跳过——与上面的 `tflite_subset` 同一条界线，
# 而且理由是被打印出来的，不是暗示的。
python3 .github/project/qa/prep/emit_hello_i8_blob.py --selftest || status=1
python3 .github/project/qa/prep/emit_lstm_real_blob.py --selftest || status=1
python3 .github/project/qa/prep/emit_transconv_blob.py --selftest || status=1
python3 .github/project/qa/prep/emit_svdf_blob.py --selftest || status=1
python3 .github/project/qa/prep/emit_kvdecode_blob.py --selftest || status=1
python3 .github/project/qa/prep/emit_minimind_blob.py --selftest || status=1
python3 .github/project/docs/capability_surface.py --selftest || status=1
python3 .github/project/docs/capability_surface.py --check || status=1
python3 .github/project/docs/evidence_surface.py --selftest || status=1
python3 .github/project/docs/evidence_surface.py --check || status=1
python3 .github/project/docs/gallery_surface.py --selftest || status=1
python3 .github/project/docs/gallery_surface.py --check || status=1
python3 .github/project/docs/performance_surface.py --check || status=1
python3 .github/project/docs/claim_surface.py --selftest || status=1
python3 .github/project/docs/claim_surface.py --check || status=1

# S2.5: the arm side of the vendor switch, **build only**. Two answers are required here, and they
# are opposite: the vendor the dependency policy allows for bare metal must compile, and the one it
# does not allow must fail. Both are cheap (105 translation units each), which is why this is a leg
# of this hook rather than a heavy check in `toolchains.json` -- and `ci_policy` Y5 keeps that
# distinction honest by refusing any script listed there that this hook runs.
#
# What it cannot run, it says out loud and by name. The cross compiler lives in the Conan cache and
# the vendor headers live under `workspace/`, which is gitignored: a fresh runner has neither, and a
# leg that quietly passed there would be a leg that never ran. Measured precedent in this very
# hook: a check called unconditionally went red on every fresh runner from the commit that wired it
# in, which is why the guard below asks the script rather than repeating its discovery.
#
# S2.5：厂商开关在 arm 侧的证据，**只 build**。这里要求两条相反的答案：依赖策略允许上裸机的那
# 个厂商必须编得过，不允许的那个必须编不过。两者都便宜（各 105 个翻译单元），所以它是本钩子的
# 一条腿而不是 `toolchains.json` 的 heavy check——`ci_policy` 的 Y5 用"拒绝本钩子运行清单里的
# 脚本"来守住这个区分。
#
# 跑不了的，它点名说出来。交叉编译器在 Conan 缓存里，厂商头文件在 `workspace/` 下（被 gitignore）：
# 全新 runner 两样都没有，而在那儿悄悄通过的一条腿，就是一条从没跑过的腿。本钩子里有实测先例：
# 一个无条件调用的检查从接进来那次提交起在全新 runner 上每次 push 都红——所以下面的守卫去问脚本，
# 而不是把它的探测再写一遍。
if python3 .github/project/qa/prep/cross_build_vendor.py --available >/dev/null 2>&1; then
    echo "--- qa/prep/cross_build_vendor.py --with cmsis-nn"
    python3 .github/project/qa/prep/cross_build_vendor.py --with cmsis-nn || status=1
    echo "--- qa/prep/cross_build_vendor.py --with xnnpack --expect-fail"
    python3 .github/project/qa/prep/cross_build_vendor.py --with xnnpack --expect-fail || status=1
else
    python3 .github/project/qa/prep/cross_build_vendor.py --available 2>&1 | sed 's/^\[cross\]/[ci] cross_build_vendor/'
fi

# C-02.6: one v8 external-weight blob, host and house ARMv7 Linux/QEMU consumer. The same
# blob and caller bytes must produce the same zero-copy structure and output bits. A runner
# without the house compiler/qemu-arm prints why it skipped; a toolchain gap is not a red gate.
if python3 .github/project/qa/prep/cross_target_external_blob.py --available >/dev/null 2>&1; then
    echo "--- qa/prep/cross_target_external_blob.py --selftest"
    python3 .github/project/qa/prep/cross_target_external_blob.py --selftest || status=1
else
    python3 .github/project/qa/prep/cross_target_external_blob.py --available 2>&1 | sed 's/^\[cross-target\]/[ci] cross_target_external_blob/'
fi

# C-04: the RVV done cells across QEMU VLEN 128/256/512 and the runtime VLEN query.
# The committed record is checked on every runner; the QEMU legs run when the house RV
# compiler and qemu-riscv64 are present and otherwise name the skip.
echo "--- qa/prep/vlen_matrix.py --check"
python3 .github/project/qa/prep/vlen_matrix.py --check || status=1
if python3 .github/project/qa/prep/vlen_matrix.py --available >/dev/null 2>&1; then
    echo "--- qa/prep/vlen_matrix.py"
    python3 .github/project/qa/prep/vlen_matrix.py || status=1
    echo "--- qa/prep/vlen_matrix.py --selftest"
    python3 .github/project/qa/prep/vlen_matrix.py --selftest || status=1
else
    python3 .github/project/qa/prep/vlen_matrix.py --available 2>&1 | sed 's/^\[vlen\]/[ci] vlen_matrix/'
fi

# S3.7a：门限是"证据 → 决策"的一个点。这条腿**不是**计时：它读记录下来的六个点、重算区间，并在
# 源码与证据不一致时报红。把它留在 CI 里而不是留在某人的记忆里，是因为"注释说这个数是从测量来的"
# 是唯一一种不会失败的证据——数字可以漂走，而注释看起来仍然成立。
#
# S3.7a: the gate is one point derived from evidence. This leg is **not** a timing check -- it reads
# the six recorded points, recomputes the bracket, and fails when the source disagrees. It lives in CI
# rather than in someone's memory because "the comment says we measured this" is the one kind of
# evidence that cannot fail: the number drifts and the comment still reads true.
echo "--- qa/prep/measure_xnnpack_policy.py --check"
python3 .github/project/qa/prep/measure_xnnpack_policy.py --check || status=1

# 2026-12-04：两个 session 同时写同一份计划，其中一个"读旧内容→整文件写回"，把另一个几分钟前加的几节丢掉了，
# 而**没有任何东西报错**。§0.10 写了"禁止整文件重写"，但没有东西能判断它有没有被遵守。这条腿只盯**锚点**
# （标题、粗体小节首行、工作分解表的行、台账 `| G-NNN |`），丢一个就红；干净 clone 上没有 `workspace/`，
# 它自己会点名 SKIP——在那儿悄悄通过的检查等于撒谎。
#
# 2026-12-04: two sessions wrote the same plan, one read stale content and wrote the whole file back,
# and several sections the other had just added vanished -- with nothing failing. §0.10 said "no
# whole-file rewrites" and nothing could tell whether it had been followed. This leg watches only the
# **anchors** (headings, bold-lead sections, work-breakdown rows, ledger ids) and fails when one is
# gone; on a clean clone there is no `workspace/`, so it names the SKIP instead of passing quietly.
echo "--- qa/prep/plan_guard.py --check"
python3 .github/project/qa/prep/plan_guard.py --check || status=1

# 2026-12-09：`.infr` 的生产者在 Python 侧（`blobfmt`）。它必须与出货的 C 写侧逐字节一致，否则
# 同一个模型从 CLI 导出的文件和从 C 代码生成的会是两份格式。这条腿把树里每个已提交的 `.infr`
# 用它自己的段重拼一遍、要求字节相同，并走一遍"从 blob 生成容器"的入口。
#
# 2026-12-09: the `.infr` producer lives on the Python side (`blobfmt`). It has to agree with the
# shipped C writer byte for byte, or the same model exports as two different formats depending on
# which path ran. This leg rebuilds every committed `.infr` from its own sections and requires
# identical bytes, then walks the blob-to-container entry point.
echo "--- qa/prep/blobfmt.py --selftest"
python3 .github/project/qa/prep/blobfmt.py --selftest || status=1

if [ "${status}" -ne 0 ]; then
    echo "::error::one or more project-owned gates failed"
fi
exit "${status}"
