#!/usr/bin/env python3
"""Build one KAT chain and run it on the host plus every QEMU board.

The order is the whole point of the P1.3 design:

  1. host emit   - run the chain on the host, write the expectation blob. This is
                   the *only* producer of expectations; nothing is hand-typed.
  2. emit image  - turn that blob into a C header of raw bytes.
  3. host check  - rebuild the same driver against the baked header, so the host
                   is the first target to prove the comparison path works.
  4. targets     - cross-compile the identical driver per board and run it via
                   run_kat.py's board profiles (exit code is the verdict).

`-ffp-contract=off` is pinned for **every** compiler, including the host: `fc`
accumulates `acc += x*w`, and on an FPU target GCC will happily fuse that into an
FMA while x86-64 SSE2 at -O2 will not. That single difference moves the last bit
of a dot product, which would make "cross-target bitwise equality" a property of
the compiler's default rather than of the kernels. Pinning contraction off makes
the comparison meaningful; whether the *library* build should pin it too is
recorded as a gap, not decided here.
"""
import argparse
import glob
import hashlib
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
# Root by marker, not by depth. This tree has already moved once (`workspace/qa` ->
# `.github/project/qa` on 2026-11-27) and a `parents[N]` constant goes silently wrong when it
# happens again -- `metadata.json` sits at the repository root by INV-11 and is the marker.
# 根目录按标记找，不按层数：这棵树已经搬过一次（2026-11-27 从 `workspace/qa` 到
# `.github/project/qa`），`parents[N]` 那种常数下次就会静静地错；`metadata.json` 由 INV-11
# 固定放在仓根，就是那个标记。
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())
BOARDS = HERE.parent / "boards"
# The emitters are siblings of this chain directory, and they are named through `HERE` rather
# than a repo-relative string: the two halves of the pipeline move together or not at all.
PREP = HERE.parent / "prep"
# Build output does not live in the tree. It never was source, and keeping it out means the
# repository needs no ignore rule for it -- `.gitignore` is exactly the template's file, with
# nothing added. The cache is keyed by the repository path so two checkouts on one machine cannot
# mistake each other's objects for fresh ones; `INFRINFER_QA_CACHE` overrides the location.
# 构建产物不放进树里。它本来就不是源码，放外面就使仓库不需要为它写任何忽略规则——
# `.gitignore` 就是模板原文件，一个字节没加。缓存按仓库路径分键，所以同一台机器上的两个
# checkout 不会互相当成“上次编好的”；位置可用 `INFRINFER_QA_CACHE` 覆盖。
CACHE = (pathlib.Path(os.environ.get("INFRINFER_QA_CACHE",
                                    pathlib.Path.home() / ".cache" / "infinfer" / "qa"))
         / hashlib.sha256(str(ROOT).encode("utf-8")).hexdigest()[:8])
BUILD = CACHE / "build"
GENERATED = CACHE / "generated"

KERNEL_SOURCES = [
    ROOT / "src/kernel/contract.c",
    # The dtype facts and fp16 conversions live in `src/runtime/dtype.c`; the scalar `fp16_ops.c`
    # bodies call them even in chains that never reach a composed operator, so the unit belongs to
    # every KAT image rather than only the C++-linked ones. Leaving it out made `k0` fail to link
    # with undefined `infr_f16_to_f32`/`infr_f16_from_f32`.
    #
    # dtype 事实与 fp16 转换在 `src/runtime/dtype.c`；标量 `fp16_ops.c` 即使在不走组合算子的链里
    # 也会调用它们，所以本单元属于每张 KAT 镜像，而不只是链接 C++ 的那些链。漏掉它让 `k0` 出现
    # `infr_f16_to_f32`/`infr_f16_from_f32` 未定义引用而链接失败。
    ROOT / "src/runtime/dtype.c",
    # Every scalar body, by glob rather than by name. The explicit list this replaced was a
    # trap: `scalar/register.c` names the new kernel, the link then wants its body, and the
    # only symptom is `undefined reference` at KAT build time -- which no CI gate runs. Adding
    # `mul` (2026-11-26) failed exactly that way (gaps G-94).
    #
    # 按 glob 取全部 scalar 体，而不是逐个点名。原来那份显式清单是个坑：`scalar/register.c`
    # 里写了新 kernel，链接时就缺它的体，而唯一的症状是 KAT 构建期的 `undefined reference`
    # ——那一步没有任何 CI 门禁会跑。2026-11-26 加 `mul` 时正是这样炸的（gaps G-94）。
    *sorted((ROOT / "src/kernel/scalar").glob("*.c")),
    # The vendor tier's registration entry is called unconditionally by `infr_kernel_init`, so its
    # translation unit is as load-bearing as `scalar/register.c` -- and the same trap applies:
    # adding the call without adding the file is an `undefined reference` that only the KAT build
    # ever sees. Measured: the vendor tier landed with this exact link error, and nothing else
    # noticed because KAT is local-only.
    #
    # 厂商档的注册入口由 `infr_kernel_init` 无条件调用，所以它的翻译单元和 `scalar/register.c`
    # 一样是承重的，而同一个坑也适用：加了调用却没加文件，就是只有 KAT 构建才看得见的
    # `undefined reference`。实测：厂商档落地时正是这个链接错误，别处都没发现，因为 KAT 只在本地跑。
    *sorted((ROOT / "src/kernel/vendor").glob("*.c")),
]
# The L2 operators live in C++17 (`src/runtime`). A chain that calls them has to be
# linked by the C++ driver even though every source file it *writes* is C.
CPP_SOURCES = sorted((ROOT / "src/runtime").glob("*.cpp"))
CHAINS_NEEDING_CPP = {"k2", "k2m", "k2i8", "helloi8", "lstmreal", "transconv", "svdf", "kvdecode",
                     "minimind", "minimindnano", "minimindq8", "k4", "k5", "k6", "k7", "k8", "nms", "fci4",
                     "fp16blocks", "profile",
                     # The blob executor calls the L2 operators, and those live in `src/runtime`
                     # as C++; the detector's graph reaches twelve of them (conv2d, max_pool2d,
                     # resize, softmax, slice, concat, transpose, add, sub, ...) plus a declaration.
                     #
                     # blob 执行器调的是 L2 算子，而它们以 C++ 住在 `src/runtime`；检测器的图碰到其中
                     # 十二个（conv2d、max_pool2d、resize、softmax、slice、concat、transpose、add、
                     # sub……）外加一次声明。
                     "detector", "detector_i8", "detector_tflite"}
CHAIN_SOURCES = {
    "k0": [HERE / "kat_chain.c"],
    "k1": [HERE / "kat_chain_k1.c"],
    "k2": [HERE / "kat_chain_k2.c", HERE / "blob_graph.c"],
    # The blob itself arrives as a generated `.S` (`.incbin`), added in `sources()`: 1.4 MB
    # spelled as a C array is ~7 MB of source for every target build to parse.
    "k2m": [HERE / "kat_chain_k2m.c", HERE / "blob_graph.c"],
    # The int8 chain runs the same executor over a v3 blob; it is small enough that the
    # blob, the input and the expectation all travel as C arrays.
    #
    # int8 链让同一个执行器跑 v3 blob；它小到可以让 blob、输入与期望都以 C 数组旅行。
    "k2i8": [HERE / "kat_chain_k2i8.c", HERE / "blob_graph.c"],
    # A real quantised model on the target: the same executor over the v3 blob the importer wrote
    # from `hello_world_int8.tflite`. It is the first chain whose expectation comes from a model
    # nobody in this repository wrote.
    #
    # 目标端的真实量化模型：同一个执行器跑导入器从 `hello_world_int8.tflite` 写出的 v3 blob。
    # 这是第一条期望值来自“本仓没人写过”的模型的链。
    "helloi8": [HERE / "kat_chain_helloi8.c", HERE / "blob_graph.c"],
    "lstmreal": [HERE / "kat_chain_lstmreal.c", HERE / "blob_graph.c"],
    "transconv": [HERE / "kat_chain_transconv.c", HERE / "blob_graph.c"],
    "svdf": [HERE / "kat_chain_svdf.c", HERE / "blob_graph.c"],
    "kvdecode": [HERE / "kat_chain_kvdecode.c", HERE / "blob_graph.c"],
    "minimind": [HERE / "kat_chain_minimind.c", HERE / "blob_graph.c"],
    # The same two sources at a size a 32 KB part can hold. Two chain ids rather than a flag on one,
    # because a chain id is what a board's `chains` list names -- and that list is how "this board
    # was measured" is recorded.
    #
    # 同样两份源码，缩到 32 KB 板装得下的尺寸。用两个链 id 而不是给一个链加开关，因为链 id 正是板型
    # `chains` 名单里写的那个名字——而那份名单就是"这块板量过"的记录。
    "minimindnano": [HERE / "kat_chain_minimind.c", HERE / "blob_graph.c"],
    # The same graph again, with its seven in-block matrices stored as per-channel int8: the one
    # chain whose weights are not fp32 in flash (P4.10 A2).
    #
    # 同一张图，块内 7 个矩阵以 per-channel int8 存放：唯一一条权重在 flash 里不是 fp32 的链
    # （P4.10 A2）。
    "minimindq8": [HERE / "kat_chain_minimind.c", HERE / "blob_graph.c"],
    # The fixture is 448 B, so it travels as C arrays like `k2i8` and `k4`. What makes this chain
    # different is not its size but its answer: int32, compared by equality.
    #
    # 夹具 448 B，所以像 `k2i8` 与 `k4` 一样以 C 数组旅行。这条链的不同之处不是尺寸而是答案：int32，
    # 按相等比较。
    "nms": [HERE / "kat_chain_nms.c", HERE / "blob_graph.c"],
    # The fixture is 26.6 KiB, so it travels as an `.incbin` segment; the input (3 KiB) and the
    # expectation (7 KiB) stay C arrays. What is new here is not the size but the **answer**: two
    # tensors chosen by an `output` declaration rather than by being last (G-305).
    #
    # 夹具 26.6 KiB，所以以 `.incbin` 段旅行；输入（3 KiB）与期望值（7 KiB）仍是 C 数组。这里新的
    # 不是尺寸，而是**答案**：两个由 `output` 声明选出的张量，而不是"因为它在最后"。
    "detector": [HERE / "kat_chain_detector.c", HERE / "blob_graph.c"],
    # The **same graph, quantised**: same executor, same expectation (ONNX Runtime's answer)
    # with the tolerance the int8 step allows. It exists because M7 asks for a target leg and
    # the host overlap is not one.
    #
    # **同一张图、量化之后**：同一个执行器、同一个期望（ONNX Runtime 的答案），容差按 int8 步长
    # 给。它存在是因为 M7 要求一条目标端腿，而宿主上的重叠率不是目标端。
    "detector_i8": [HERE / "kat_chain_detector_i8.c", HERE / "blob_graph.c"],
    # The blob the **importer** produced from TFLite's own int8 model, held to what TFLite's
    # interpreter answers. It sits beside `detector_i8` rather than replacing it because they carry
    # different artifacts: that one is the measurement script's blob against ONNX Runtime's float
    # answer, this one is the front end's blob against TFLite's int8 answer.
    #
    # **导入器**从 TFLite 自己的 int8 模型产出的 blob，对着 TFLite 解释器的答案校验。它与
    # `detector_i8` 并立而不是取代它，因为两者装的是不同产物：前者是测量脚本的 blob 对 ONNX
    # Runtime 的浮点答案，后者是前端的 blob 对 TFLite 的 int8 答案。
    "detector_tflite": [HERE / "kat_chain_detector_tflite.c", HERE / "blob_graph.c"],
    "k3": [HERE / "kat_chain_k3.c"],
    # The first chain whose operator is *composed*: the blob drives `infr_slice_f32`, so the target
    # also proves the run-coalescing survives a hand-built node table. Small enough to travel as C
    # arrays, like k2i8.
    #
    # 第一条跑**组合**算子的链：blob 驱动 `infr_slice_f32`，于是目标端还顺带证明段合并在手工节点表
    # 上成立。小到可以像 k2i8 一样以 C 数组旅行。
    "k4": [HERE / "kat_chain_k4.c", HERE / "blob_graph.c"],
    # The four-bit fixture: a blob whose weights are packed two values per byte, decoded by the
    # reader's own arithmetic and multiplied by the same `fc` every other chain uses. Small enough
    # to travel as C arrays, big enough that the decoded matrix is the largest object any chain
    # carries -- which is the point: int4 exists to shrink weights, and the decode has to materialise
    # them once.
    #
    # 四比特夹具：权重一个字节装两个值的 blob，由读取器自己的算术解出，再由其它链同样用的 `fc`
    # 相乘。小到可以以 C 数组旅行，大到解出的矩阵是所有链里最大的一件东西——这正是要点：int4 的
    # 意义是缩小权重，而解码必须把它们物化一次。
    "fci4": [HERE / "kat_chain_fci4.c", HERE / "blob_graph.c"],
    # The composed operators behind one chain: same executor, one hand-built node table each, so
    # a target proves the vocabulary (axis packing, constant operands, workspace rewind) rather
    # than one operator. Small enough to travel as C arrays, like k4.
    #
    # 组合算子装在一条链里：同一个执行器、每份一张手工节点表，验证的是那套词汇（轴打包、常量
    # 操作数、工作区回退）而不是某一个算子。小到可以像 k4 一样以 C 数组旅行。
    "k5": [HERE / "kat_chain_k5.c", HERE / "blob_graph.c"],
    # The first **v4** chain: one variadic node reads seven slots and writes two, so the target also
    # proves the record shape an RNN cell needs. Self-comparing, and its expectation is ONNX
    # Runtime's own output -- see `emit_lstm_fixture.py`.
    #
    # 第一条 **v4** 链：一个变长节点读七个槽、写两个，于是目标端还证明了 RNN 单元需要的那种记录
    # 形状。自比对，期望值就是 ONNX Runtime 自己的输出——见 `emit_lstm_fixture.py`。
    "k6": [HERE / "kat_chain_k6.c", HERE / "blob_graph.c"],
    # The training chain: a 4->6->6->2 MLP takes one SGD step and then forty, against the
    # fixture's independent float32 reference. It is the only chain that links the training
    # translation unit, and the only one whose expectation is a *derived* sequence rather than
    # one forward pass -- which is why it also asserts a decreasing loss.
    #
    # 训练链：4→6→6→2 的 MLP 走一步 SGD 再走四十步，对齐夹具那份独立的 float32 参考。它是唯一
    # 链接训练编译单元的链，也是唯一期望值是一条**推导序列**而不只是一次前向的链——这也是它同时
    # 断言损失下降的原因。
    "k7": [HERE / "kat_chain_k7.c"],
    "k8": [HERE / "kat_chain_k8.c"],
    "fp16blocks": [HERE / "kat_chain_fp16.c"],
    "profile": [HERE / "kat_chain_profile.c"],
}
CHAIN_FLAGS = {
    "k0": [],
    "k1": ["-DKAT_CHAIN_K1"],
    "k2": ["-DKAT_CHAIN_K2"],
    "k2m": ["-DKAT_CHAIN_K2M"],
    "k2i8": ["-DKAT_CHAIN_K2I8", "-DKAT_BLOB_TRIM", "-DKAT_BLOB_I8_CONV"],
    # The int8 reader's slot and node tables are sized per build (they are on the stack, and `k2i8`
    # has to fit a 32 KiB part). This chain is the one that runs `i8_wide` -- 11 nodes / 31 slots,
    # past the 8 / 16 default -- so it asks for the room and the default stays what small targets
    # can afford.
    #
    # int8 读取器的槽表与节点表按构建给尺寸（它们在栈上，而 `k2i8` 要装进 32 KiB 的片子）。
    # 跑 `i8_wide` 的是这条链——11 节点 / 31 槽，超过 8 / 16 的默认值——所以由它来要这块空间，
    # 默认值仍旧保持小目标能承受的那个。
    "helloi8": ["-DKAT_CHAIN_HELLOI8", "-DKAT_I8_MAX_NODES=16", "-DKAT_I8_MAX_SLOTS=40",
                "-DKAT_BLOB_TRIM", "-DKAT_BLOB_I8_FC", "-DKAT_BLOB_I8_ACTIVATION"],
    # The fused arm is behind its own switch for the same reason the ONNX one is: only this chain
    # calls it, and an image that carries an operator it never runs pays flash for nothing.
    # fused 分支与 ONNX 那个同样放在自己的开关后面：只有这条链调它，带一个从不运行的算子进镜像
    # 等于白付 flash。
    "lstmreal": ["-DKAT_CHAIN_LSTMREAL", "-DKAT_BLOB_WITH_LSTM_FUSED"],
    "transconv": ["-DKAT_CHAIN_TRANSCONV", "-DKAT_BLOB_WITH_TRANSPOSE_CONV", "-DKAT_BLOB_TRIM"],
    "svdf": ["-DKAT_CHAIN_SVDF", "-DKAT_BLOB_WITH_SVDF", "-DKAT_BLOB_TRIM"],
    "kvdecode": ["-DKAT_CHAIN_KVDECODE", "-DKAT_BLOB_WITH_ATTENTION"],
    # A decoder needs three words a convolutional model never did, so this chain is the one that
    # compiles them in -- and the only one whose blob carries both a rank-3 slot and an int32 one.
    #
    # 解码器需要三个卷积模型从不需要的词，所以这条链正是把它们编进来的那一条——也是唯一一条
    # blob 里既有 rank-3 槽、又有 int32 槽的链。
    "minimind": ["-DKAT_CHAIN_MINIMIND", "-DKAT_BLOB_WITH_MINIMIND",
                 "-DKAT_BLOB_WITH_ATTENTION"],
    # The tables are sized to this chain's largest graph (77 nodes / 99 slots) instead of the
    # 256/256 every other chain was measured with: on a 32 KB part that difference is the RAM.
    #
    # 表按本链最大的图（77 节点 / 99 槽）定尺寸，而不是其余链被量过时的 256/256：在 32 KB 的板子上
    # 这个差就是 RAM 本身。
    "minimindnano": ["-DKAT_CHAIN_MINIMIND", "-DKAT_CHAIN_MINIMINDNANO", "-DKAT_BLOB_WITH_MINIMIND",
                     "-DKAT_BLOB_WITH_ATTENTION", "-DMINIMIND_PROFILE_NANO",
                     "-DKAT_BLOB_MAX_NODES=96", "-DKAT_BLOB_MAX_SLOTS=112"],
    "minimindq8": ["-DKAT_CHAIN_MINIMIND", "-DKAT_CHAIN_MINIMINDQ8", "-DKAT_BLOB_WITH_MINIMIND",
                   "-DKAT_BLOB_WITH_ATTENTION", "-DKAT_BLOB_WITH_DEQUANTIZE",
                   "-DMINIMIND_PROFILE_Q8", "-DKAT_BLOB_MAX_NODES=96",
                   "-DKAT_BLOB_MAX_SLOTS=112"],
    "nms": ["-DKAT_CHAIN_NMS", "-DKAT_BLOB_WITH_NMS", "-DKAT_BLOB_TRIM"],
    # No per-operator switch: the reader compiles conv2d/max_pool2d/resize/softmax/slice/concat/
    # transpose/add/sub unconditionally, and only the large attention/lstm/cache arms are behind
    # macros.
    #
    # 没有逐算子开关：读取器无条件编译 conv2d/max_pool2d/resize/softmax/slice/concat/transpose/
    # add/sub，只有大的 attention/lstm/缓存分支在宏后面。
    #
    # The node and slot tables are **pinned** instead of left at the 256/256 default. 50 nodes and
    # 65 slots fit either way -- what does not fit is the 18 KB of `.bss` the defaults reserve for
    # capacity this graph can never use: measured on the 128 KiB vendor board, the default image
    # does not link (`region RAM overflowed by 1180 bytes`) while 64/80 links and passes. So this is
    # the difference between that board hosting the chain and not. The cost of pinning is that a
    # graph which grows past 64 nodes fails loudly rather than quietly taking more RAM, which is the
    # side to err on.
    #
    # 节点表与槽表被**钉住**而不是留 256/256 的默认。50 个节点、65 个槽两种尺寸都装得下——装不下的
    # 是默认尺寸为"这张图永远用不到的那部分容量"预留的 18 KB `.bss`：在 128 KiB 的厂商板上实测，
    # 默认尺寸的镜像**链不起来**（`region RAM overflowed by 1180 bytes`），64/80 能链上并通过。
    # 所以这是"那块板能不能承载这条链"的分界。钉住它的代价是图长过 64 个节点会**响亮地**失败，而不是
    # 悄悄多占 RAM——错也要错在这一侧。
    "detector": ["-DKAT_CHAIN_DETECTOR", "-DKAT_BLOB_MAX_NODES=64", "-DKAT_BLOB_MAX_SLOTS=80"],
    "detector_i8": ["-DKAT_CHAIN_DETECTOR_I8"],
    # The imported blob is **71 nodes and 112 slots**, past the 64/80 defaults `k2i8` needs. The two
    # tables live on the stack, and the defaults were chosen for a 32 KiB board; this chain only runs
    # where the RAM is measured to fit, so the numbers are pinned here rather than raised globally.
    #
    # 导入的 blob 是 **71 节点 / 112 槽**，超过 `k2i8` 需要的 64/80 默认值。两张表在栈上，而默认
    # 值是为 32 KiB 的片子定的；这条链只在量过得住的板上跑，所以数字钉在这里，而不是全局抬高。
    "detector_tflite": ["-DKAT_CHAIN_DETECTOR_TFLITE", "-DKAT_I8_MAX_SLOTS=112",
                        "-DKAT_I8_MAX_NODES=71"],
    "k3": ["-DKAT_CHAIN_K3"],
    "k4": ["-DKAT_CHAIN_K4", "-DKAT_BLOB_TRIM", "-DKAT_BLOB_FP32_LAYOUT"],
    # The reader parses a slot's quant record (and accepts an int8 slot at all) only in a build
    # that can act on it, so the four-bit chain has to ask for that arm: without it every slot
    # arrives with no kind and the decode refuses the payload -- measured, not guessed (the first
    # run answered `KAT_BLOB_ERR_SLOT`).
    #
    # 读取器只在**用得上**它的构建里解析量化记录（也只在那时接受 int8 槽），所以四比特链必须
    # 主动要那条臂：没有它每个槽都没有种类，解码会拒绝载荷——这是实测而不是推断（第一次运行
    # 答 `KAT_BLOB_ERR_SLOT`）。
    "fci4": ["-DKAT_CHAIN_FCI4", "-DKAT_BLOB_WITH_DEQUANTIZE"],
    "k5": ["-DKAT_CHAIN_K5", "-DKAT_BLOB_TRIM", "-DKAT_BLOB_FP32_LAYOUT", "-DKAT_BLOB_FP32_BINARY"],
    # `KAT_BLOB_WITH_LSTM` is what compiles the reader's LSTM arm in: the k2 MobileNet image does
    # not fit AN505's 32 KiB window with it (524 B over), and 32 KiB is the board's fact.
    #
    # `KAT_BLOB_WITH_LSTM` 才是把读取器的 LSTM 分支编进来的开关：带着它 k2 的 MobileNet 镜像会
    # 超出 AN505 的 32 KiB 窗口 524 字节，而 32 KiB 是那块板子的事实。
    "k6": ["-DKAT_CHAIN_K6", "-DKAT_BLOB_WITH_LSTM", "-DKAT_BLOB_TRIM"],
    "k7": ["-DKAT_CHAIN_K7"],
    "k8": ["-DKAT_CHAIN_K8"],
    "profile": ["-DKAT_CHAIN_PROFILE"],
    "fp16blocks": ["-DKAT_CHAIN_FP16"],
}

# Chains that link the product graph runtime and still have to fit a small target's flash
# (G-382). The repository tables stay the single source: at build time we take the rows for
# the operators named by the chain source and bake them as cache headers; the default
# library build, where none of these KAT_*_TABLE macros is defined, keeps every row.
#
# 链接产品图运行时的链，仍需装进小目标的 flash（G-382）。仓内表仍是唯一来源：构建时从
# 链源码点名的算子取出对应行，烘成缓存头文件；默认库构建不定义这些 KAT_*_TABLE 宏，
# 因而保留全部行。
GRAPH_TRIMMED_CHAINS = {"k7"}
SCALAR_TRIMMED_CHAINS = {"k4", "k5"}
_GRAPH_TRIM_FLAGS = {}
_SCALAR_TRIM_FLAGS = {}


def _strip_c_comments(text):
    return re.sub(r"/\*.*?\*/", "", text, flags=re.S)


def _braced_entries(text):
    entries = []
    depth = 0
    start = None
    for index, char in enumerate(text):
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and start is not None:
                entries.append(text[start:index + 1])
                start = None
    return entries


def _graph_chain_ops(chain):
    source = HERE / f"kat_chain_{chain}.c"
    ops = sorted(set(re.findall(r'\.op\s*=\s*"([a-z0-9_]+)"', source.read_text(encoding="utf-8"))))
    if not ops:
        raise SystemExit(f"run_kat: graph trim for {chain} found no .op nodes in {source.name}")
    return ops


def _write_if_changed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def _trimmed_graph_flags(chain):
    if chain not in GRAPH_TRIMMED_CHAINS:
        return []
    if chain in _GRAPH_TRIM_FLAGS:
        return _GRAPH_TRIM_FLAGS[chain]
    ops = _graph_chain_ops(chain)
    opset = set(ops)

    exec_text = (ROOT / "src/runtime/graph_exec.cpp").read_text(encoding="utf-8")
    a = exec_text.index("const builtin_handler_entry kBuiltinHandlers[] = {")
    b = exec_text.index("\n};", a)
    handlers = []
    seen = set()
    for line in exec_text[a:b].splitlines():
        match = re.match(r'\s*\{"([a-z0-9_]+)"', line)
        if match and match.group(1) in opset:
            handlers.append(line.strip())
            seen.add(match.group(1))
    if seen != opset:
        raise SystemExit(f"run_kat: graph trim for {chain}: missing builtin handler rows {sorted(opset - seen)}")
    handler_path = GENERATED / f"kat_{chain}_builtin_handlers.inc"
    _write_if_changed(handler_path, "\n".join(handlers) + "\n")

    internal_text = (ROOT / "src/runtime/graph_internal.hpp").read_text(encoding="utf-8")
    a = internal_text.index("inline constexpr op_row kOps[] = {")
    b = internal_text.index("\n};", a)
    block = _strip_c_comments(internal_text[a + len("inline constexpr op_row kOps[] = {") : b])
    rows = []
    seen = set()
    for entry in _braced_entries(block):
        match = re.search(r'"([a-z0-9_]+)"', entry)
        if match and match.group(1) in opset:
            rows.append(entry.strip().rstrip(','))
            seen.add(match.group(1))
    if seen != opset:
        raise SystemExit(f"run_kat: graph trim for {chain}: missing kOps rows {sorted(opset - seen)}")
    kops_path = GENERATED / f"kat_{chain}_kops.inc"
    _write_if_changed(kops_path, ",\n".join(rows) + ",\n")

    register_text = (ROOT / "src/kernel/scalar/register.c").read_text(encoding="utf-8")
    a = register_text.index("INFR-REGISTRY:GENERATED-BEGIN")
    b = register_text.index("INFR-REGISTRY:GENERATED-END")
    block = _strip_c_comments(register_text[a:b])
    rows = []
    seen = set()
    for entry in _braced_entries(block):
        match = re.search(r'\.name\s*=\s*"([^"]+)"', entry)
        if match and match.group(1) in opset and ".dtype = INFR_DTYPE_F32" in entry:
            rows.append(entry.strip().rstrip(','))
            seen.add(match.group(1))
    if seen != opset:
        raise SystemExit(f"run_kat: graph trim for {chain}: missing scalar f32 rows {sorted(opset - seen)}")
    register_path = GENERATED / f"kat_{chain}_scalar_register.inc"
    _write_if_changed(register_path, ",\n".join(rows) + ",\n")

    facts_lines = (ROOT / "src/kernel/op_generated.inc").read_text(encoding="utf-8").splitlines()
    facts = []
    in_op_facts = False
    for line in facts_lines:
        if line.startswith("static const infr_op_descriptor kOpFacts[] = {"):
            in_op_facts = True
            facts.append(line)
            continue
        if in_op_facts and line.startswith("};"):
            in_op_facts = False
            facts.append(line)
            continue
        if in_op_facts and line.strip().startswith("{sizeof(infr_op_descriptor)"):
            match = re.search(r'"([^"]*)"', line)
            if match and match.group(1) in opset:
                facts.append(line)
            continue
        facts.append(line)
    facts_path = GENERATED / f"kat_{chain}_op_facts.inc"
    _write_if_changed(facts_path, "\n".join(facts) + "\n")

    # Paths are passed **unquoted**: each consumer stringifies its macro in two
    # steps before `#include`, which is the spelling cppcheck can expand and the
    # compiler accepts.
    # 路径**不带引号**传入：各消费方先做两级字符串化再 `#include`，这是 cppcheck
    # 能展开、编译器也接受的拼法。
    flags = [
        f'-DKAT_BUILTIN_HANDLERS_TABLE={handler_path.as_posix()}',
        f'-DKAT_K_OPS_TABLE={kops_path.as_posix()}',
        f'-DKAT_SCALAR_REGISTER_TABLE={register_path.as_posix()}',
        f'-DKAT_OP_FACTS_INCLUDE={facts_path.as_posix()}',
    ]
    _GRAPH_TRIM_FLAGS[chain] = flags
    return flags


def _trimmed_scalar_flags(chain):
    if chain not in SCALAR_TRIMMED_CHAINS:
        return []
    if chain in _SCALAR_TRIM_FLAGS:
        return _SCALAR_TRIM_FLAGS[chain]
    register_text = (ROOT / "src/kernel/scalar/register.c").read_text(encoding="utf-8")
    a = register_text.index("INFR-REGISTRY:GENERATED-BEGIN")
    b = register_text.index("INFR-REGISTRY:GENERATED-END")
    block = _strip_c_comments(register_text[a:b])
    rows = []
    for entry in _braced_entries(block):
        if ".dtype = INFR_DTYPE_F32" in entry:
            rows.append(entry.strip().rstrip(','))
    register_path = GENERATED / f"kat_{chain}_scalar_register.inc"
    _write_if_changed(register_path, ",\n".join(rows) + ",\n")
    flags = [f'-DKAT_SCALAR_REGISTER_TABLE={register_path.as_posix()}']
    _SCALAR_TRIM_FLAGS[chain] = flags
    return flags

CHAIN_IDS = {
    "k0": "k0_actquant",
    "k1": "k1_mlp3",
    "k2": "k2_conv_micro",
    "k2m": "k2m_mobilenet",
    "k2i8": "k2_i8_conv",
    "helloi8": "hello_i8",
    "lstmreal": "lstm_real",
    "transconv": "transconv",
    "svdf": "svdf",
    "kvdecode": "kvdecode",
    "minimind": "minimind",
    "minimindnano": "minimind_nano",
    "minimindq8": "minimind_q8",
    "nms": "nms",
    "detector": "detector",
    "detector_i8": "detector",
    "detector_tflite": "detector",
    "k3": "k3_tier_parity",
    "k4": "k4_slice",
    "fci4": "fc_i4group",
    "k5": "k5_composed",
    "k6": "k6_lstm",
    "k7": "k7_adapt",
    "k8": "k8_speech",
    "profile": "profile_limits",
    "fp16blocks": "k9_fp16_blocks",
}
# The MobileNet chain runs on the two FPU MCUs only. The claim it carries is a memory row
# (flash / RAM / peak arena) on a Cortex-M with an FPU; adding the soft-float M3 and the
# RISC-V boards would multiply a 1.4 MB image by six to answer a question nobody asked.
# k2m_mobilenet 只在两个带 FPU 的 MCU 上跑。它要交的是带 FPU 的 Cortex-M 上的一行内存数字
# （flash / RAM / 峰值 arena）；把无 FPU 的 M3 和 RISC-V 板也拉进来，只是把 1.4 MB 的镜像
# 复制六份，去回答一个没人问的问题。
K2M_BOARDS = ("m4-an386", "m7-an500")
# The whole-decoder chain carries **two** blobs -- the prompt pass and the three decode steps -- and
# they are 101 KB and 114 KB of weights, so the pair does not fit the AN505 profile's FLASH region:
# measured, `region FLASH overflowed by 217984 bytes`. That is a memory row about this fixture, not a
# statement about the Cortex-M33, and the honest thing is to say which boards it does not fit rather
# than shrink the model until every board agrees.
#
# 整解码器这条链带**两张** blob——整段与三步解码——分别是 101 KB 与 114 KB 的权重，所以这一对放不进
# AN505 板型的 FLASH 区：实测 `region FLASH overflowed by 217984 bytes`。那是关于这份夹具的一行内存
# 事实，不是关于 Cortex-M33 的陈述；诚实的做法是说清它放不进哪些板，而不是把模型缩到所有板都点头。
MINIMIND_BLOBS_BYTES = 215604  # 101,356 B of prompt pass + 114,248 B of three decode steps
# The two blobs are 210 KB of weights, so the pair does not fit the AN505 profile: measured,
# `region FLASH overflowed by 217984 bytes`. That profile declares `flash.length = 32K` -- a machine
# limit, not a statement about the Cortex-M33 -- so the eligibility rule is **the board's own
# declared flash**, not a list of names: a profile that says how much flash it has has to have
# enough for the blobs plus the code around them, and a profile that declares none is not bounded.
#
# 两张 blob 是 210 KB 权重，所以这一对放不进 AN505 板型：实测 `region FLASH overflowed by 217984
# bytes`。那个板型自己声明了 `flash.length = 32K`——那是机器限制，不是关于 Cortex-M33 的陈述——
# 所以准入规则用**板子自己声明的 flash**，而不是一张名字表：声明了多大 flash 的板型就得装得下两张
# blob 加周围的代码，没声明的则没有这个界。
MINIMIND_MIN_FLASH_BYTES = 240 * 1024
# The detector's blob is 26,592 B of weights plus 50 node records, and the image also carries the
# input (3 KiB) and the expectation (7 KiB). 64 KiB of declared flash is the honest floor for
# "blob + the code around it"; AN505 declares 32 KiB and is therefore out.
#
# 检测器的 blob 是 26,592 B 权重加 50 条节点记录，镜像里还带着输入（3 KiB）与期望值（7 KiB）。
# "blob + 周围的代码"诚实的下限是 64 KiB 声明 flash；AN505 声明 32 KiB，因此出局。
DETECTOR_BLOB_BYTES = 27192
DETECTOR_MIN_FLASH_BYTES = 64 * 1024


def flash_bytes(board_name):
    """A board's declared flash length in bytes, or None when it declares none.

    板子声明了多少字节 flash；没声明就是 None。"""
    ld = load_board(board_name).get("ld") or {}
    text = (ld.get("flash") or {}).get("length")
    if not text:
        return None
    match = re.fullmatch(r"\s*(0[xX][0-9a-fA-F]+|[0-9]+)\s*([kKmM]?)\s*", str(text))
    if match is None:
        raise SystemExit(f"run_kat: board {board_name} declares an unreadable flash length {text!r}")
    value = int(match.group(1), 0)
    return value * {"": 1, "k": 1024, "m": 1024 * 1024}[match.group(2).lower()]
# k3 is the only chain that compiles tier sources: it compares the tier row of a cell against the
# scalar row **on the target**, which is the evidence every other chain cannot give (k0/k1/k2 are
# written on top of the scalar registry). Built per tier, because the other tiers' sources do not
# belong in the image and their register functions would not link.
TIER_CHAINS = {"k3"}
MATRIX = ROOT / "src/kernel/matrix.yml"
# Populated only when the caller selects a metadata build profile. The KAT runner is one CLI
# process, so keeping the resolved profile flags here avoids threading them through every build
# helper while still applying the same definitions to host and target objects.
#
# 仅当调用方选择 metadata 构建 profile 时填充。KAT 运行器是单进程 CLI，把解析出的 profile 标志
# 放在这里，就不必穿过每个构建辅助函数，同时宿主与目标对象仍拿到同一组定义。
PROFILE_FLAGS = []
STACK_USAGE_FLAGS = []
SANITIZE_FLAGS = []
TIER_CELLS_HEADER = GENERATED / "kat_k3_cells.h"
CPP_FLAGS = ["-fno-exceptions", "-fno-rtti", "-fno-threadsafe-statics"]
INCLUDES = [
    "-I",
    str(ROOT / "include"),
    "-I",
    str(HERE),
    "-I",
    str(CACHE),
    # k8 runs the fixture the generator writes next to the host test, so both halves include
    # the very same header rather than a copy.
    # k8 跑的是生成器写在宿主测试旁边的夹具，于是两半包含同一个头文件，而不是副本。
    "-I",
    str(ROOT / "test_package" / "test" / "unit"),
]
FP_FLAGS = ["-ffp-contract=off"]

# The scalar row of every chain is the **reference** the other tiers are judged against, so the
# compiler must not vectorise it. An auto-vectorised reduction groups the sum differently from one
# compiler (and one optimisation level) to the next, which turns the window from "the tier's own
# rounding" into "whichever grouping this build happened to emit". Measured 2026-12-11 (gaps
# G-655): `fc/fp32` in k3 disagreed at n=8 on `rv64-virt` while **the same image passed on Renode**
# and an independent harness reproduced both rows within 1.4e-7 at all twelve corpus lengths -- the
# side that moved was the reference, not the tier body.
#
# 每条链的标量行是其他档位被比较时的**参照**，所以编译器不能向量化它。自动向量化的归约会按编译器
# （与优化档）不同而不同地分组求和，窗口就从“档位自己的舍入”变成“这次构建碰巧发的是哪种分组”。
# 2026-12-11 实测（gaps G-655）：`fc/fp32` 在 n=8 上 `rv64-virt` 报不一致，而**同一张镜像在 Renode
# 上是 PASS**，且独立骨架在十二个长度上都把两行复现在 1.4e-7 内——动的那一侧是参照，不是档位体。
SCALAR_REF_FLAGS = ["-fno-tree-vectorize"]
# A KAT image should contain what it calls and nothing else. Without this the
# link pulls whole library objects in: the k0 image was 3.4 KB of intent and
# 11.4 KB of mostly-unreached C library, and on one target model the extra code
# was what took the run down. Trimming is not an optimisation here, it is part
# of the measurement staying about the kernels.
#
# KAT 镜像里只该有它调用的东西。不加裁剪时，链接会把整份库对象拉进来：k0 的意图是
# 3.4 KB，实际镜像 11.4 KB 而大半是没被调用的 C 库，其中一部分在某个目标模型上正
# 是让运行失败的原因。这里的裁剪不是优化，而是让测量只关于内核本身。
TRIM_FLAGS = ["-ffunction-sections", "-fdata-sections"]
TRIM_LINK = ["-Wl,--gc-sections"]


def run(argv, **kwargs):
    """Run a command, echoing it first so a failure is reproducible by hand."""
    print("[run_kat] $ " + " ".join(str(a) for a in argv), flush=True)
    return subprocess.run([str(a) for a in argv], check=True, **kwargs)


def find_tool(env_name, pattern, binary, probe):
    """Resolve the house toolchain from the Conan cache, by declared version.

    "Newest file in the cache wins" is not a version policy: the cache holds
    several trains at once (11.3, 12.3, 14.3 for RISC-V), so an mtime pick swaps
    the compiler the board profile asked for without saying anything -- and a
    target built with the wrong train is not the target that was claimed. The
    profile declares `version_probe`; the compiler that reports it is the one
    used, and anything else is an error that names what was found.

    “缓存里最新的那个”不是版本策略：缓存同时放着多个 train（RISC-V 侧有 11.3 /
    12.3 / 14.3），按 mtime 选会**悄悄**换掉板型 profile 要的编译器，而用错 train
    构建出来的目标就不是被宣称的那个目标。profile 声明 `version_probe`，报出它的
    编译器才会被采用；否则报错并列出实际找到的东西。
    """
    override = os.environ.get(env_name)
    if override:
        candidate = pathlib.Path(override) / binary
        if not candidate.is_file():
            raise SystemExit(f"run_kat: {env_name}={override} has no {binary}")
        # The override names a **location**, not a licence to skip the probe. It used to return
        # here unchecked, and the hole was measured (2026-12-04): with `ARM_EABI_BIN` set, a
        # declared probe of "99.9" was accepted while the compiler reported 11.3.1 -- so "this
        # evidence came from the pinned train" was one environment variable away from being
        # false. A compiler with the right name from the wrong train is not the toolchain the
        # evidence names.
        #
        # override 给的是**位置**，不是跳过探针的许可。这里原本直接返回、不验版本，而漏洞是实测
        # 出来的（2026-12-04）：设上 `ARM_EABI_BIN` 后，声明探针 "99.9" 竟然被接受，而编译器报的
        # 是 11.3.1——于是“这份证据来自钉住的 train”离变成假话只差一个环境变量。名字正确但 train
        # 错误的编译器，不是证据点名的那个工具链。
        first = (subprocess.run([str(candidate), "--version"], capture_output=True, text=True,
                                check=False).stdout.splitlines() or [""])[0].strip()
        if probe in first:
            return candidate
        raise SystemExit(
            f"run_kat: {env_name}={override} provides {binary}, but it reports {first!r} and "
            f"this board declares {probe!r}; refusing to measure with a different train")
    hits = sorted(glob.glob(str(pathlib.Path.home() / ".conan2/p/b" / pattern / "p/bin" / binary)))
    if not hits:
        raise SystemExit(
            f"run_kat: no {binary} in the Conan cache (set {env_name} to its bin dir)")
    found = []
    for hit in hits:
        done = subprocess.run([hit, "--version"], capture_output=True, text=True, check=False)
        first = (done.stdout.splitlines() or [""])[0].strip()
        found.append((hit, first))
        if probe in first:
            return pathlib.Path(hit)
    detail = "\n".join(f"  {hit}: {first}" for hit, first in found)
    raise SystemExit(
        f"run_kat: no cached {binary} reports {probe!r}; refusing to guess\n{detail}")


_TOOL_CACHE = {}


def tool_for(env_name, pattern, binary, probe):
    """Resolve one compiler per (binary, probe) pair and remember it."""
    key = (binary, probe)
    if key not in _TOOL_CACHE:
        _TOOL_CACHE[key] = find_tool(env_name, pattern, binary, probe)
    return _TOOL_CACHE[key]


def load_board(name):
    return json.loads((BOARDS / f"{name}.json").read_text(encoding="utf-8"))


def sources(chain, tier=None, extra_sources=()):
    """Every translation unit one chain image needs, in link order.

    `extra_libs` is the same idea for a **static archive**: an F1 face links the vendor library,
    and a static archive has to come after the objects that reference it.
    `extra_libs` 是同一件事的**静态库**版本：F1 面要链接厂商库，而静态库必须排在引用它的
    目标文件之后。

    `extra_sources` is how a *face* build adds a library the tree does not carry: S5.1
    compiles the same chain twice, once without a vendor library and once with its
    translation units appended. Keeping the list a parameter instead of a module global means
    two faces can be built in one process without one inheriting the other's sources.

    `extra_sources` 是**面**构建追加仓外库的方式：S5.1 把同一条链编两遍，一遍不带厂商库、
    一遍把它的翻译单元接在末尾。做成参数而不是模块级全局，两个面才能在同一个进程里构建而
    不互相继承对方的源清单。
    """
    extra = []
    if chain == "profile":
        # `infr_runtime_limits` lives in the C runtime profile unit; the target profile check
        # links it next to the C++ graph initializer. The blob preflight path adds the reader and
        # container parser so the target proves the same cap rejection on a real v4 image.
        extra.append(ROOT / "src/runtime/profile.c")
        extra.extend([ROOT / "src/format/blob_graph.cpp", ROOT / "src/format/blob_graph_queries.cpp",
                      ROOT / "src/format/shape_binding.cpp", ROOT / "src/format/container.c"])
    if chain in TIER_CHAINS:
        # Every `.c` of the tier, `register.c` included: the chain looks the rows up by name, so a
        # tier built without its registry cannot be compared at all.
        extra = sorted((ROOT / f"src/kernel/{tier}").glob("*.c"))
        if not extra:
            raise SystemExit(f"run_kat: no sources under src/kernel/{tier}/")
    elif chain in ("k2m", "lstmreal", "minimind", "minimindnano", "minimindq8", "detector",
                   "detector_i8", "detector_tflite"):
        # The blob as a linker-visible object rather than as a C array: 1.4 MB for MobileNet, and
        # 39 KB for the translated LSTM, which is past the point where spelling bytes as text buys
        # anything. Generated next to the header by the chain's own emitter, and listed here so
        # every build of the chain -- host and target -- links the same bytes.
        #
        # blob 以链接可见对象而不是 C 数组的形式进来：MobileNet 是 1.4 MB，译出来的 LSTM 是 39 KB，
        # 都已经过了"把字节拼成文本还有任何好处"的那条线。由该链自己的发射器生成在头文件旁边，并在
        # 这里登记，于是这条链的每一次构建——宿主与目标——链接的是同一份字节。
        segment = {"k2m": "k2m", "lstmreal": "lstmreal", "minimind": "minimind",
                   "minimindnano": "minimind_nano", "minimindq8": "minimind_q8",
                   "detector": "detector", "detector_i8": "detector_i8",
                   "detector_tflite": "detector_tflite"}[chain]
        extra = [GENERATED / f"kat_{segment}_blob.S"]
        if chain in ("minimind", "minimindnano"):
            # Two graphs, two segments: the prompt pass and the three decode steps -- per profile.
            # 两张图、两个段：整段与三步解码——每个 profile 一套。
            segment_name = "kat_minimind_nano" if chain == "minimindnano" else "kat_minimind"
            extra.append(GENERATED / f"{segment_name}_decode_blob.S")
    if chain in CHAINS_NEEDING_CPP:
        # The composed operators call `infr_kernel_init` on every entry, and that function
        # names all five register functions, so an image that links only the scalar bodies
        # cannot link at all. Every tier goes in, by glob: the files whose ISA guard is off
        # compile to nothing, so a target only gains its own tier's bodies. `kat_check` pins
        # the reference tier, so what the chain computes does not change.
        #
        # Only the chains that reach the composed operators need this. `k3` builds a single
        # tier on purpose and globs it itself, so adding the tiers here would define every
        # symbol twice (measured: `multiple definition of infr_arm_m_relu_i8`).
        #
        # 组合算子每次入口都会调 `infr_kernel_init`，而它点名了五个注册函数，只链接
        # scalar 体的镜像根本链不起来。所以整档按 glob 加进来：ISA 守卫关着的文件编成空，
        # 目标端只多出自己那一档的体。`kat_check` 钉住参考档，链算出来的东西不变。
        # 只有走组合算子的链需要这份清单。`k3` 故意只建一档并自己 glob，在这里再加会
        # 让每个符号定义两次（实测：`multiple definition of infr_arm_m_relu_i8`）。
        extra = [
            *extra,
            ROOT / "src/kernel/dispatch.c",
            *sorted((ROOT / "src/kernel/x86").glob("*.c")),
            *sorted((ROOT / "src/kernel/arm_neon").glob("*.c")),
            *sorted((ROOT / "src/kernel/arm_m").glob("*.c")),
            *sorted((ROOT / "src/kernel/rvv").glob("*.c")),
        ]
    # `src/backend` is where every `infr_backend_*` definition lives, and the runtime calls one of
    # them unconditionally on the int8 path. It was missing from this list from the day the int8
    # capabilities moved into their own unit: `k2i8` then failed to link with
    # "undefined reference to `infr_backend_conv2d_i8_scratch_bytes`", and nothing noticed because
    # KAT is local-only -- the third time that trap fired (G-94, then the vendor tier, now this).
    # With the library switched off the units are stubs, which is exactly the F0 face.
    #
    # `src/backend` 是每个 `infr_backend_*` 定义所在处，而 int8 路径上运行时无条件调用其中之一。
    # 自从 int8 能力搬进独立单元，这份清单里就没有它：`k2i8` 随即报
    # "undefined reference to `infr_backend_conv2d_i8_scratch_bytes`" 链不起来，而没人发现，
    # 因为 KAT 只在本地跑——这个坑第三次咬人（G-94、厂商档、现在这次）。库关掉时这些单元是桩，
    # 那正是 F0 面。
    backend = sorted((ROOT / "src/backend").glob("*.c"))
    return [*CHAIN_SOURCES[chain], HERE / "kat_driver.c", *KERNEL_SOURCES, *backend, *extra,
            *extra_sources]


def cxx_for(cc):
    """The C++ driver that pairs with a C compiler (cc -> c++, gcc -> g++)."""
    text = str(cc)
    if text.endswith("gcc"):
        return pathlib.Path(text[:-3] + "g++")
    if text.endswith("cc"):
        return pathlib.Path(text[:-2] + "c++")
    return pathlib.Path("c++")


def objects_for(chain, cc, cxx, out_dir, extra_flags, opt="-O2", tier=None, extra_sources=()):
    """Compile every source of a chain, each with the compiler its language needs.

    Compiling C as C++ is not a shortcut: `uint32_t` is `unsigned long` on the ARM
    target, so `unsigned int *` stops converting and the chain stops building. Each
    language keeps its own compiler; only the *link* is done by the C++ driver, which
    is all a C++ runtime actually requires.
    """
    out_dir.mkdir(parents=True, exist_ok=True)  # every caller gets its own directory now
    trim_flags = _trimmed_graph_flags(chain) + _trimmed_scalar_flags(chain)
    objects = []
    for src in sources(chain, tier, extra_sources):
        obj = out_dir / f"{chain}_{pathlib.Path(src).parent.name}_{pathlib.Path(src).stem}.o"
        # `src/kernel/scalar/*` is the chain's reference; see `SCALAR_REF_FLAGS` for why it is
        # pinned.
        # `src/kernel/scalar/*` 是链的参照；钉住它的理由见 `SCALAR_REF_FLAGS`。
        ref_flags = SCALAR_REF_FLAGS if pathlib.Path(src).parent.name == "scalar" else []
        is_cpp = pathlib.Path(src).suffix == ".cpp"
        compiler = cxx if is_cpp else cc
        lang_flags = ["-std=c++17", *CPP_FLAGS] if is_cpp else ["-std=c11"]
        run([compiler, opt, *lang_flags, *CHAIN_FLAGS[chain], *trim_flags, *PROFILE_FLAGS, *STACK_USAGE_FLAGS,
             *SANITIZE_FLAGS, *extra_flags, *FP_FLAGS, *TRIM_FLAGS, *ref_flags, *INCLUDES, "-c",
             src, "-o", obj])
        objects.append(obj)
    if chain in CHAINS_NEEDING_CPP:
        for src in CPP_SOURCES:
            obj = out_dir / f"{chain}_{src.stem}.o"
            run([cxx, opt, "-std=c++17", *CPP_FLAGS, *trim_flags, *PROFILE_FLAGS, *STACK_USAGE_FLAGS, *SANITIZE_FLAGS,
                 *extra_flags, *FP_FLAGS, *TRIM_FLAGS, *INCLUDES, "-c", src, "-o", obj])
            objects.append(obj)
    return objects


def artifact_text(cc, elf, tool, objects=None):
    """Dump the part of the ELF that proves a compile flag actually took effect.

    The assertions downstream are measured, not assumed: on armv7hf `-mfpu=
    neon-vfpv4` moves Tag_FP_arch from VFPv3 to VFPv4 and adds "with Fused-MAC"
    to Tag_Advanced_SIMD_arch, while AArch64 static ELFs from this toolchain carry
    no .ARM.attributes FP tags at all - so the aarch64 side has to be checked in
    the disassembly instead.

    下游断言来自实测而非推测：armv7hf 加 `-mfpu=neon-vfpv4` 会把 Tag_FP_arch 从 VFPv3 变成 VFPv4，
    并给 Tag_Advanced_SIMD_arch 加上 "with Fused-MAC"；而本工具链产出的 AArch64 静态 ELF
    根本没有 .ARM.attributes 的浮点标签，所以 aarch64 一侧只能到反汇编里查。
    """
    if tool == "objdump-objects":
        # Disassemble only what we compiled. The alternative - grepping the linked
        # ELF - would always find SIMD somewhere inside static glibc, which makes
        # the check vacuous on one side and false on the other.
        #
        # 只反汇编我们自己编译的对象：直接 grep 链接后的 ELF 一定会在静态 glibc 里找到
        # SIMD，那样断言一边是空话、另一边是假红。
        binary = pathlib.Path(str(cc).replace("-gcc", "-objdump"))
        parts = []
        for obj in objects or []:
            parts.append(subprocess.run([str(binary), "-d", str(obj)],
                                        capture_output=True, text=True).stdout)
        return "".join(parts)
    binary = pathlib.Path(str(cc).replace("-gcc", f"-{tool}"))
    argv = [str(binary), "-A", str(elf)] if tool == "readelf" else [str(binary), "-d", str(elf)]
    return subprocess.run(argv, capture_output=True, text=True).stdout


def check_artifact(cc, elf, asserts, objects=None):
    """Refuse a variant whose flags did not reach the artifact.

    A variant exists to cover a capability, so "it compiled and passed" is not the
    whole claim: `-mfpu=neon-vfpv4` that silently lost the flag would still pass
    every KAT while covering nothing. These assertions are what makes the coverage
    real.

    变体存在的意义就是覆盖一项能力，所以"能编能跑"不是全部论断：一个静默丢掉的
    `-mfpu=neon-vfpv4` 仍然能通过所有 KAT，却什么都没覆盖。这些断言就是把覆盖变真的那一步。
    """
    for rule in asserts or []:
        text = artifact_text(cc, elf, rule.get("tool", "readelf"), objects)
        what = rule.get("what", "artifact")
        if "expect" in rule and rule["expect"] not in text:
            raise RuntimeError(f"{elf.name}: {what}: expected {rule['expect']!r} in the artifact")
        if "forbid_re" in rule and re.search(rule["forbid_re"], text):
            raise RuntimeError(f"{elf.name}: {what}: forbidden pattern {rule['forbid_re']!r} is present")


def variants_of(board):
    """The base build, followed by every declared variant of that board."""
    return [None, *board.get("variants", [])]



def emit_k2_model_header():
    """Both k2 generated headers: the weights/input the hand-written chain bakes in,
    and the blob image the executor parses.

    They come from one file apiece and one file only -- the blob -- so a model change
    cannot land on one path and miss the other. 两个头都只从一个来源（blob）生成，
    所以模型改动不可能只落在一条路径上。
    """
    run([sys.executable, PREP / "emit_k2_model_header.py",
         ROOT / "test_package/resources/kat/k2_conv_micro/model.blob",
         ROOT / "test_package/resources/kat/k2_conv_micro/input.bin",
         GENERATED / "kat_k2_model.h"])
    run([sys.executable, PREP / "emit_blob_image.py",
         "--name", "kat_k2_blob",
         ROOT / "test_package/resources/kat/k2_conv_micro/model.blob",
         GENERATED / "kat_k2_blob.h"])


def emit_k4_headers():
    """The three arrays the slice chain travels with, all from the committed fixture.

    Same rule as `emit_k2i8_headers`: the expectation is the generator's own list slicing, not a
    host run of the reader, so a target that matches it agrees with the written rule instead of
    agreeing with itself.

    与 `emit_k2i8_headers` 同一条规则：期望值是生成器自己的列表切片，而不是读取器的宿主运行，
    所以与它相符的目标端对齐的是**写下来的规则**，而不是它自己。
    """
    fixture = ROOT / "test_package/resources/kat/k4_slice"
    run([sys.executable, PREP / "emit_blob_image.py", "--name", "kat_k4_blob",
         fixture / "model.blob", GENERATED / "kat_k4_blob.h"])

    def raw_header(source, name, out):
        data = pathlib.Path(source).read_bytes()
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(out).write_text(
            f"/* Generated by run_kat.py from {pathlib.Path(source).name}; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {name}[] = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n")

    raw_header(fixture / "input.bin", "kat_k4_input_bytes", GENERATED / "kat_k4_input.h")
    raw_header(fixture / "expect_fp32.bin", "kat_k4_expect_bytes", GENERATED / "kat_k4_expect.h")


# The composed operators, in the order the chain's `mismatched` index refers to, with the
# comparison each one earns. The order is a literal for exactly that reason: sorted directory
# listing would renumber the indices the day another fixture appears.
#
# 组合算子，按链里 `mismatched` 下标所指的顺序排列，并带上各自应得的比对方式。顺序写成字面
# 量正是为了这个：按目录名排序会在又一份夹具出现的那天把下标全部重编号。
K5_FIXTURES = (
    ("transpose", True),
    ("concat", True),
    ("resize", True),
    ("softmax", False),
    ("layer_norm", False),
    # B1/B2's new op codes (14..18). Until these rows existed the codes were only exercises on the
    # host: no blob carrying one of them had ever reached a target. `sub`/`maximum`/`minimum` are
    # exact float operations, `div` divides, so only the division takes the tolerance.
    #
    # B1/B2 的新算子码（14..18）。在这些行存在之前，这些码只是宿主上的练习：没有一个携带它们的 blob
    # 到过目标。`sub`/`maximum`/`minimum` 是精确浮点运算，`div` 是除法，所以只有除法走容差。
    ("sub", True),
    ("maximum", True),
    ("minimum", True),
    ("div", False),
    ("pad", True),
)
K5_WORKSPACE_BYTES = 1024


def emit_fci4_headers():
    """One header for the `fci4` chain: the blob, the input, the expectation, and the arena.

    Same rule as `k5`: every size is measured from the fixture. The arena in particular -- the
    decoded matrix is 32 x 128 floats, so a hand-written constant here would be the first thing to
    go stale the day the fixture's shape changes, and it would fail on a target rather than on the
    host.

    与 `k5` 同一条规则：每个尺寸都从夹具量出来。尤其是 arena——解出的矩阵是 32 x 128 个 float，手写
    的常数会在夹具形状变化的那天第一个过期，而且它会在目标端而不是宿主上失败。
    """
    import struct

    sys.path.insert(0, str(PREP))
    import blobfmt  # noqa: E402  (needs PREP on the path first)

    fixture = ROOT / "test_package/resources/kat/fc_i4group"
    blob = (fixture / "model.blob").read_bytes()
    counts, refs, _ops = blobfmt.layout(blob)
    arena_need = blobfmt.plan_arena(counts, refs)
    raw_input = (fixture / "input.f32").read_bytes()
    raw_expect = (fixture / "expect.f32").read_bytes()
    if len(raw_input) % 4 or len(raw_expect) % 4:
        raise SystemExit("run_kat: fc_i4group payload is not a whole number of floats")
    values = list(struct.unpack(f"<{len(raw_input) // 4}f", raw_input))
    expects = list(struct.unpack(f"<{len(raw_expect) // 4}f", raw_expect))

    lines = [
        "/* Generated by run_kat.py from test_package/resources/kat/fc_i4group; do not edit. */",
        "#pragma once",
        f"#define KAT_FCI4_BLOB_LEN {len(blob)}u",
        f"#define KAT_FCI4_ARENA {arena_need}u",
        f"#define KAT_FCI4_INPUT {len(values)}u",
        f"#define KAT_FCI4_EXPECT {len(expects)}u",
        f"#define KAT_FCI4_WORKSPACE_BYTES {K5_WORKSPACE_BYTES}u",
        f"static const unsigned char kat_fci4_blob[] = {{{','.join(str(byte) for byte in blob)}}};",
        f"static const float kat_fci4_input[] = {{{','.join(f'{value!r}f' for value in values)}}};",
        f"static const float kat_fci4_expect[] = {{{','.join(f'{value!r}f' for value in expects)}}};",
        "",
    ]
    (GENERATED / "kat_fci4_fixture.h").write_text("\n".join(lines))


def emit_k5_headers():
    """One header for the whole `k5_composed` chain: every blob, input, expectation, and every
    buffer size measured from the fixtures themselves.

    The sizes are the point. `k5`'s fixtures have different shapes, so the arena, the input and the
    expectation each have different needs, and a hand-written maximum is a constant nobody
    revisits when a fixture changes. Here the arena comes from `blobfmt.plan_arena` -- the same
    planner both executors re-derive -- and the other two are just the maxima.

    The comparison class travels with each fixture instead of living in the chain, so adding an
    operator is one row here and nothing to remember in C.

    尺寸是重点。`k5` 有五种形状，arena、输入、期望各有五个不同的需求，而手写的最大值是夹具一
    变就没人回头改的常数。这里 arena 由 `blobfmt.plan_arena` 给出——两份执行器各自重新推导的同
    一个规划——另两个就是取最大。

    比对类别随夹具一起走，而不是住在 C 里，于是新增一个算子只是这里加一行，C 那边没有要记的事。
    """
    sys.path.insert(0, str(PREP))
    import blobfmt  # noqa: E402  (needs PREP on the path first)

    root = ROOT / "test_package/resources/kat/k5_composed"
    present = sorted(entry.name for entry in root.iterdir() if entry.is_dir())
    covered = sorted(name for name, _ in K5_FIXTURES)
    if present != covered:
        raise SystemExit(
            f"run_kat: k5 fixtures on disk {present} do not match K5_FIXTURES {covered}; "
            "an uncovered fixture would never run on a target")

    lines = [
        "/* Generated by run_kat.py from test_package/resources/kat/k5_composed; do not edit. */",
        "#pragma once",
        "typedef struct kat_k5_fixture {",
        "    const unsigned char *blob;",
        "    unsigned blob_len;",
        "    const float *input;",
        "    unsigned input_len;",
        "    const float *expect;",
        "    unsigned expect_len;",
        "    int bitwise; /* 1: layout operator, byte-for-byte; 0: reducing, within tolerance. */",
        "} kat_k5_fixture;",
        "",
    ]
    arena_need = 0
    input_max = 0
    expect_max = 0
    table = []
    for index, (name, bitwise) in enumerate(K5_FIXTURES):
        fixture = root / name
        blob = (fixture / "model.blob").read_bytes()
        counts, refs, _ops = blobfmt.layout(blob)
        arena_need = max(arena_need, blobfmt.plan_arena(counts, refs))

        raw_input = (fixture / "input.bin").read_bytes()
        raw_expect = (fixture / "expect_fp32.bin").read_bytes()
        if len(raw_input) % 4 or len(raw_expect) % 4:
            raise SystemExit(f"run_kat: {name} payload is not a whole number of floats")
        values = list(struct.unpack(f"<{len(raw_input) // 4}f", raw_input))
        expects = list(struct.unpack(f"<{len(raw_expect) // 4}f", raw_expect))
        for value in (*values, *expects):
            if value != value or value in (float("inf"), float("-inf")):
                raise SystemExit(f"run_kat: {name} carries a non-finite float")
        input_max = max(input_max, len(values))
        expect_max = max(expect_max, len(expects))

        lines.append(f"static const unsigned char kat_k5_blob_{index}[] = {{"
                     f"{','.join(str(byte) for byte in blob)}}};")
        lines.append(f"static const float kat_k5_input_{index}[] = {{"
                     f"{','.join(f'{value!r}f' for value in values)}}};")
        lines.append(f"static const float kat_k5_expect_{index}[] = {{"
                     f"{','.join(f'{value!r}f' for value in expects)}}};")
        table.append(f"    {{kat_k5_blob_{index}, (unsigned) sizeof kat_k5_blob_{index}, "
                     f"kat_k5_input_{index}, {len(values)}u, kat_k5_expect_{index}, "
                     f"{len(expects)}u, {1 if bitwise else 0}}}")

    lines = [
        lines[0], lines[1],
        f"#define KAT_K5_CASE_COUNT {len(K5_FIXTURES)}u",
        f"#define KAT_K5_ARENA {arena_need}u",
        f"#define KAT_K5_INPUT {input_max}u",
        f"#define KAT_K5_EXPECT {expect_max}u",
        f"#define KAT_K5_WORKSPACE_BYTES {K5_WORKSPACE_BYTES}u",
    ] + lines[2:]
    lines.append("")
    lines.append("static const kat_k5_fixture kat_k5_fixtures[KAT_K5_CASE_COUNT] = {")
    lines.extend(f"{row}," for row in table)
    lines.append("};")
    lines.append("")
    (GENERATED / "kat_k5_fixtures.h").write_text("\n".join(lines))


def emit_k6_headers():
    """One header for the `k6_lstm` chain: the blob's bytes, three caller buffers, two expectations.

    Every size comes from the fixture -- the arena from `blobfmt.plan_arena`, the buffer lengths from
    `blobfmt.graph_inputs` -- so a fixture that changes shape changes the C side with it rather than
    leaving a stale constant behind. Same rule as `k5`, and the reason `k5` has no hand-tuned numbers
    either.

    整个头文件由夹具决定：arena 来自 `blobfmt.plan_arena`，缓冲区长度来自 `blobfmt.graph_inputs`，
    于是夹具改形状时 C 侧跟着改，而不是留下一个过期的常数。规则与 `k5` 相同，也正是 `k5` 里没有
    手调常数的原因。
    """
    sys.path.insert(0, str(PREP))
    import blobfmt  # noqa: E402  (needs PREP on the path first)

    fixture = ROOT / "test_package/resources/kat/k6_lstm"
    blob = (fixture / "model.blob").read_bytes()
    counts, refs, ops = blobfmt.layout(blob)
    supplied = blobfmt.graph_inputs(counts, refs, ops)
    if len(supplied) != 3:
        raise SystemExit(f"run_kat: k6 expects three caller buffers (x, h, c), the blob declares {len(supplied)}")

    def floats_of(name):
        raw = (fixture / name).read_bytes()
        if len(raw) % 4:
            raise SystemExit(f"run_kat: {name} is not a whole number of floats")
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))

    inputs = [floats_of("input.bin"), floats_of("initial_h.bin"), floats_of("initial_c.bin")]
    expects = [floats_of("expect_h.bin"), floats_of("expect_c.bin")]
    for values, name in zip(inputs, ("input.bin", "initial_h.bin", "initial_c.bin")):
        if len(values) != supplied[inputs.index(values)]:
            raise SystemExit(f"run_kat: {name} has {len(values)} floats, its slot declares "
                             f"{supplied[inputs.index(values)]}")

    def array(kind, name, values):
        body = ",".join(f"{value!r}f" if kind == "float" else str(value) for value in values)
        return f"static const {kind} {name}[] = {{{body}}};"

    lines = [
        "/* Generated by run_kat.py from test_package/resources/kat/k6_lstm; do not edit.",
        " * The expectation in here was produced by ONNX Runtime, not by this repository. */",
        "#pragma once",
        f"#define KAT_K6_ARENA {blobfmt.plan_arena(counts, refs)}u",
        f"#define KAT_K6_X {supplied[0]}u",
        f"#define KAT_K6_H {supplied[1]}u",
        f"#define KAT_K6_C {supplied[2]}u",
        f"#define KAT_K6_WORKSPACE_BYTES {K5_WORKSPACE_BYTES}u",
        array("unsigned char", "kat_k6_blob", blob).replace("u)", "u)"),
        f"#define KAT_K6_BLOB_LEN {len(blob)}u",
        array("float", "kat_k6_x_bytes", inputs[0]),
        array("float", "kat_k6_initial_h_bytes", inputs[1]),
        array("float", "kat_k6_initial_c_bytes", inputs[2]),
        array("float", "kat_k6_expect_h", expects[0]),
        array("float", "kat_k6_expect_c", expects[1]),
        "static const uint32_t kat_k6_input_lens[3] = {"
        f"KAT_K6_X, KAT_K6_H, KAT_K6_C}};",
        "",
    ]
    (GENERATED / "kat_k6_fixtures.h").write_text("\n".join(lines))


def emit_k7_headers():
    """The training fixture's numbers as C arrays: the same bytes the host test reads.

    The generator compares nothing here -- it *is* the reference -- so this step only transcribes
    the committed fixture, and `--check` in the same script is what keeps the two in step.

    训练夹具的数字写成 C 数组：与宿主测试读的是同一批字节。生成器在这里不做比较——它**就是**参考
    ——所以这一步只转写已入库的夹具，而同一个脚本的 `--check` 才是让两边保持一致的东西。
    """
    run([sys.executable, PREP / "emit_k7_fixture.py", "--emit-header", GENERATED / "kat_k7_data.h"])


def emit_fp16_tol_header():
    """Emit the FP16 block tolerance from its fixture metadata.

    The target chain and the host C++ block tests read the same file; the target reaches it
    through this generated header, so the threshold is not a second literal in C.
    """
    fixture = ROOT / "test_package/resources/kat/lowp_blocks.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    max_abs = float(data["fp16_max_abs"])
    max_rel = float(data["fp16_max_rel"])
    (GENERATED / "kat_fp16_tol.h").write_text(
        f"/* Generated by run_kat.py from {fixture.name}; do not edit. */\n"
        "#pragma once\n"
        f"#define KAT_FP16_MAX_ABS {max_abs!r}\n"
        f"#define KAT_FP16_MAX_REL {max_rel!r}\n",
        encoding="utf-8")


def emit_fixture_headers(chain):
    """Every fixture-derived header a chain needs, from one place."""
    if chain == "k2":
        emit_k2_model_header()
    elif chain == "k2i8":
        emit_k2i8_headers()
    elif chain == "helloi8":
        emit_helloi8_headers()
    elif chain == "lstmreal":
        emit_lstmreal_headers()
    elif chain == "transconv":
        emit_transconv_headers()
    elif chain == "svdf":
        emit_svdf_headers()
    elif chain == "kvdecode":
        emit_kvdecode_headers()
    elif chain in ("minimind", "minimindnano", "minimindq8"):
        emit_minimind_headers(chain)
    elif chain == "nms":
        emit_nms_headers()
    elif chain == "detector":
        emit_detector_headers()
    elif chain == "detector_i8":
        emit_detector_i8_headers()
    elif chain == "detector_tflite":
        emit_detector_tflite_headers()
    elif chain == "k4":
        emit_k4_headers()
    elif chain == "fci4":
        emit_fci4_headers()
    elif chain == "k5":
        emit_k5_headers()
    elif chain == "k6":
        emit_k6_headers()
    elif chain == "k2m":
        emit_k2m_blob_header()
    elif chain == "k7":
        emit_k7_headers()
    elif chain == "fp16blocks":
        emit_fp16_tol_header()


def emit_k2i8_headers():
    """Emit the three C arrays the int8 chain travels with, all from one committed fixture.

    The expectation is the part that matters: it comes from `expect.i8`, which the generator
    computed with an integer reference **before** any executor ran. The chain compares its own
    output against those bytes on the target, so a target run is checked against a separate
    implementation of the rule rather than against a host run of itself.

    The arrays are named `*_bytes` because `kat_k2i8_expect` is already a function in the chain's
    header -- the first version of this emitter generated an array of that name and every build of
    the chain failed to compile, which is a cheap lesson to only need once.

    三个 C 数组都来自同一个入库夹具。要紧的是期望：它来自 `expect.i8`，而那是生成器在任何执行器
    跑起来之前用整数参考算出的。链在目标端把自己的输出与那些字节相比，于是目标运行对齐的是**那份
    规则的另一个实现**，而不是它自己的宿主运行。

    数组名带 `_bytes`，因为 `kat_k2i8_expect` 已经是链头里的函数——本发射器的第一版就生成了这个
    同名数组，于是链的每次构建都编不过。这个教训一次就够。
    """
    fixture = ROOT / "test_package/resources/kat/k2_i8_conv"
    run([sys.executable, PREP / "emit_blob_image.py", "--name", "kat_k2i8_blob",
         fixture / "model.blob", GENERATED / "kat_k2i8_blob.h"])

    def raw_header(source, name, out):
        data = pathlib.Path(source).read_bytes()
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(out).write_text(
            f"/* Generated by run_kat.py from {pathlib.Path(source).name}; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {name}[] = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n")

    raw_header(fixture / "input.i8", "kat_k2i8_input_bytes", GENERATED / "kat_k2i8_input.h")
    raw_header(fixture / "expect.i8", "kat_k2i8_expect_bytes", GENERATED / "kat_k2i8_expect.h")


def emit_helloi8_headers():
    """The real model's three arrays, from its one committed fixture.

    Same rule as `emit_k2i8_headers`: the expectation is the generator's integer reference, not a
    host run of the executor under test, so a target run is compared against a separate
    implementation of the written rule.

    `input.i8` holds one byte per sample -- eight runs of a scalar-input graph -- and `expect.i8`
    holds the eight outputs, so the two arrays have the same length and the chain can index them
    with one counter.

    The blob is 1188 B, small enough to spell as a C array: the `.incbin` route exists for the
    1.4 MB MobileNet image, not for this.

    与 `emit_k2i8_headers` 同一条规则：期望值是生成器的整数参考，而不是被测执行器的宿主运行，于是
    目标运行对齐的是那份书面规则的另一个实现。`input.i8` 每样本一字节（标量输入图跑八遍）、
    `expect.i8` 是八个输出，所以两个数组等长，链用一个计数器就能索引两者。blob 只有 1188 B，小到
    可以用 C 数组拼写：`.incbin` 那条路是给 1.4 MB 的 MobileNet 映像用的，不是给它的。
    """
    fixture = ROOT / "test_package/resources/kat/hello_i8"
    run([sys.executable, PREP / "emit_blob_image.py", "--name", "kat_helloi8_blob",
         fixture / "model.blob", GENERATED / "kat_helloi8_blob.h"])

    def raw_header(source, name, out):
        data = pathlib.Path(source).read_bytes()
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(out).write_text(
            f"/* Generated by run_kat.py from {pathlib.Path(source).name}; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {name}[] = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n")

    raw_header(fixture / "input.i8", "kat_helloi8_input_bytes", GENERATED / "kat_helloi8_input.h")
    raw_header(fixture / "expect.i8", "kat_helloi8_expect_bytes", GENERATED / "kat_helloi8_expect.h")

    # The second graph in this chain is not the model: it is the reader's own ceiling, made
    # runnable. `i8_wide` is ten identity `fc` stages (11 nodes / 31 slots) so the slot and node
    # tables are indexed past the 8 / 16 default by something that actually executes; a ceiling
    # no fixture reaches is a number nobody has run at. Its expectation is `max(input, 0)`, which
    # follows from identity stages under scale 1.0 rather than from any executor.
    #
    # 这条链里第二张图不是模型，而是**读取器自己的上限**被做成可跑的：`i8_wide` 是十级恒等
    # `fc`（11 节点 / 31 槽），于是槽表与节点表被真的执行过的东西索引到 8 / 16 默认值之外；
    # 没有夹具够得着的上限就是没人跑过的数字。它的期望值是 `max(input, 0)`，由 scale 1.0 下的
    # 恒等级推出，不来自任何执行器。
    wide = ROOT / "test_package/resources/kat/i8_wide"
    run([sys.executable, PREP / "emit_blob_image.py", "--name", "kat_i8wide_blob",
         wide / "model.blob", GENERATED / "kat_i8wide_blob.h"])
    raw_header(wide / "input.i8", "kat_i8wide_input_bytes", GENERATED / "kat_i8wide_input.h")
    raw_header(wide / "expect.i8", "kat_i8wide_expect_bytes", GENERATED / "kat_i8wide_expect.h")


def emit_lstmreal_headers():
    """The translated real model's three arrays, from its one committed fixture.

    The blob is 39,908 B, so it travels as an `.incbin` segment rather than a C array: spelling that
    many bytes as text would add six figures of source to review for no benefit. The input and the
    expectation are small enough to stay arrays.

    The expectation is `emit_lstm_real_blob.py`'s interpreter over the blob's own slots -- a
    separate implementation of the written rule, computed before any executor ran. It is compared
    with `1e-5` rather than byte for byte, and the chain's header says why: that reference is Python
    double arithmetic, so last-bit equality is not a claim either side makes.

    blob 有 39,908 B，所以走 `.incbin` 段而不是 C 数组：把这个多的字节拼成文本，只是给 review 增加
    六位数的源码而没有收益。输入与期望都小到可以留作数组。

    期望值来自 `emit_lstm_real_blob.py` 读 blob 自己槽的解释器——那条书面规则的另一个实现，在任何
    执行器跑起来之前算出。比较用 `1e-5` 而不是逐字节，理由写在链头里：那份参考是 Python 的双精度
    算术，所以"最后一位相等"不是任何一方的主张。
    """
    fixture = ROOT / "test_package/resources/kat/lstm_real"
    run([sys.executable, PREP / "emit_blob_image.py", "--segment", "--name", "kat_lstmreal_blob",
         fixture / "blob.bin", GENERATED / "kat_lstmreal_blob.h"])

    def raw_header(source, name, out):
        data = pathlib.Path(source).read_bytes()
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(out).write_text(
            f"/* Generated by run_kat.py from {pathlib.Path(source).name}; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {name}[] = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n")

    raw_header(fixture / "input.bin", "kat_lstmreal_input_bytes", GENERATED / "kat_lstmreal_input.h")
    raw_header(fixture / "expect.bin", "kat_lstmreal_expect_bytes", GENERATED / "kat_lstmreal_expect.h")


def emit_minimind_headers(chain):
    """The whole decoder's blob as an `.incbin` segment, and its logits as an array.

    The blob is 101,356 bytes, past the point where spelling bytes as text buys anything -- the same
    line the MobileNet and translated-LSTM chains are on. The expectation is 1,536 bytes and stays a
    plain array.

    Nothing is emitted for an input: the whole decoder is constant, tokens included, so the chain
    passes no buffers and the executor's "zero inputs" path is the one that gets exercised.

    blob 有 101,356 字节，已经过了"把字节拼成文本还有任何好处"那条线——MobileNet 与译出的 LSTM 两条链
    也在同一侧。期望值 1,536 字节，仍留作普通数组。

    没有输入需要发射：整个解码器都是常量、词也是，所以链不给任何缓冲区，被走到的是执行器的"零输入"路径。
    """
    if chain == "minimindq8":
        # The per-channel int8 variant: **one** shape (the prompt pass), because what this chain
        # answers is "the same graph with quantised weights walks to the same numbers on the
        # target", and the decode path would answer a second question with the same two blobs.
        #
        # 逐通道 int8 变体：**一种**形状（整段），因为这条链回答的是"同一张图、量化后的权重，
        # 在目标端走到同一批数上"，解码路径会用同样两份 blob 去回答另一个问题。
        prefix = "kat_minimind_q8"
        fixture = ROOT / "test_package/resources" / "kat" / "minimind_q8"
        run([sys.executable, PREP / "emit_blob_image.py", "--segment", "--name", prefix + "_blob",
             fixture / "model.blob", GENERATED / (prefix + "_blob.h")])
        data = pathlib.Path(fixture / "expect.f32").read_bytes()
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(GENERATED / (prefix + "_expect.h")).write_text(
            f"/* Generated by run_kat.py from {fixture.name}/expect.f32; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {prefix}_expect_bytes[] = {{{body}}};\n"
            f"#define {prefix.upper()}_EXPECT_LEN {len(data)}u\n")
        return

    profile = "nano" if chain == "minimindnano" else "tiny"
    suffix = "" if profile == "tiny" else "_" + profile
    fixture = ROOT / "test_package/resources" / "kat" / ("minimind_blob" + suffix)
    decode = ROOT / "test_package/resources" / "kat" / ("minimind_decode" + suffix)
    prefix = "kat_minimind_nano" if profile == "nano" else "kat_minimind"
    run([sys.executable, PREP / "emit_blob_image.py", "--segment", "--name", prefix + "_blob",
         fixture / "model.blob", GENERATED / (prefix + "_blob.h")])
    # The second shape, from the same generator: three decode steps over a persistent cache. Both
    # leaves travel because the chain asserts both -- and the decode leaf's expected numbers are
    # the prompt pass's own first three rows, so a mismatch there names one of two graphs.
    #
    # 第二种形状，同一个生成器发的：三步解码走一份持久缓存。两个叶子都要带上，因为链两个都断言
    # ——而解码叶子的期望值就是整段自己的前三行，那里不一致能点名两张图之一。
    run([sys.executable, PREP / "emit_blob_image.py", "--segment", "--name", prefix + "_decode_blob",
         decode / "model.blob", GENERATED / (prefix + "_decode_blob.h")])

    def raw_header(source, name, out):
        data = pathlib.Path(source).read_bytes()
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(out).write_text(
            f"/* Generated by run_kat.py from {pathlib.Path(source).name}; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {name}[] = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n")

    raw_header(fixture / "expect.f32", prefix + "_expect_bytes", GENERATED / (prefix + "_expect.h"))
    raw_header(decode / "expect.f32", prefix + "_decode_expect_bytes",
               GENERATED / (prefix + "_decode_expect.h"))


def emit_transconv_headers():
    """The transpose-convolution fixture's three arrays, from its one committed fixture.

    The blob is 500 B, so it travels as a plain C array; the input and the expectation are smaller
    still. The expectation is `emit_transconv_blob.py`'s reference -- computed from the input's side
    before any executor ran -- and every weight is a small integer, so the chain compares bytes
    rather than a tolerance.

    blob 只有 500 B，所以作为普通 C 数组旅行；输入与期望更小。期望值是 `emit_transconv_blob.py` 那份
    参考——在任何执行器跑起来之前、从输入侧算出来的——而每个权重都是小整数，所以链比的是**字节**而不是
    容差。
    """
    fixture = ROOT / "test_package/resources/kat/transconv"
    run([sys.executable, PREP / "emit_blob_image.py", "--name", "kat_transconv_blob",
         fixture / "model.blob", GENERATED / "kat_transconv_blob.h"])

    def raw_header(source, name, out):
        data = pathlib.Path(source).read_bytes()
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(out).write_text(
            f"/* Generated by run_kat.py from {pathlib.Path(source).name}; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {name}[] = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n")

    raw_header(fixture / "input.f32", "kat_transconv_input_bytes", GENERATED / "kat_transconv_input.h")
    raw_header(fixture / "expect.f32", "kat_transconv_expect_bytes", GENERATED / "kat_transconv_expect.h")


def emit_detector_headers():
    """The detector's blob as an `.incbin` segment, its input and its expectation as arrays.

    The blob is 26.6 KiB, past the line where spelling bytes as text buys anything, so it takes the
    same route as MobileNet's and the decoder's. The input is 3,072 bytes and the expectation is
    1,792 floats (7,168 bytes) as `boxes` followed by `scores` -- the order the `output` declaration
    gives, so the array's layout is the declaration's and not a convention invented here.

    blob 26.6 KiB，已经过了"把字节拼成文本还有任何好处"那条线，所以走与 MobileNet、解码器相同的
    路。输入是 3,072 字节，期望值是 1,792 个 float（7,168 字节），按 `boxes` 再接 `scores`——正是
    `output` 声明给的顺序，于是这个数组的布局是声明的布局，而不是这里发明的一个约定。
    """
    fixture = ROOT / "test_package/resources/kat/detector"
    for needed in ("detector.blob", "image.f32", "image_nhwc.f32", "boxes.f32", "scores.f32",
                   "expect_nhwc.f32"):
        if not (fixture / needed).is_file():
            raise SystemExit(f"run_kat: {fixture / needed} is missing; run "
                             f".github/project/qa/prep/emit_detector_case.py")
    run([sys.executable, PREP / "emit_blob_image.py", "--segment", "--name", "kat_detector_blob",
         fixture / "detector.blob", GENERATED / "kat_detector_blob.h"])

    def bytes_header(data, name, out):
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(out).write_text(
            f"/* Generated by run_kat.py from the detector fixture; do not edit. */\n"
            "#pragma once\n"
            # Aligned, because both arrays are read as `const float *`: an unsigned-char array has
            # an alignment of one, and a misaligned float load on Cortex-M is a fault rather than a
            # slow read.
            #
            # 必须对齐，因为两个数组都按 `const float *` 读：unsigned char 数组的对齐是 1，而
            # Cortex-M 上未对齐的 float 读取是异常而不是慢读。
            f"static const unsigned char {name}[] __attribute__((aligned(8))) = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n")

    # `image_nhwc.f32` and not `image.f32`: the chain hands these bytes to the executor, and the
    # executor's caller fills the slot in the layout the blob declares. The host test uses the NCHW
    # file precisely so that its permutation is *written down*; the target has no room for that and
    # a real caller never needed it.
    #
    # 用 `image_nhwc.f32` 而不是 `image.f32`：链把这些字节交给执行器，而执行器的调用方按 blob 声明
    # 的布局填槽。宿主用例用 NCHW 那份，正是为了把那次置换**写下来**；目标端没有空间做这件事，而
    # 真实调用方从来不需要它。
    bytes_header((fixture / "image_nhwc.f32").read_bytes(), "kat_detector_input_bytes",
                 GENERATED / "kat_detector_input.h")
    # `expect_nhwc.f32`, not the pair of ONNX-order files: the executor writes its slots in the blob's
    # layout, so the bytes to compare against have to be in that layout too. Comparing them against
    # the ONNX-order pair is what the *host* test does, and it permutes on purpose -- on the target
    # there is nothing to permute with.
    #
    # 用 `expect_nhwc.f32` 而不是那两份 ONNX 顺序的文件：执行器按 blob 的布局写槽，所以要对比的字节
    # 也必须是那个布局。拿它们去比 ONNX 顺序的那一对是**宿主**用例做的事，而它是故意做置换的——目标端
    # 没有任何东西可以用来置换。
    bytes_header((fixture / "expect_nhwc.f32").read_bytes(), "kat_detector_expect_bytes",
                 GENERATED / "kat_detector_expect.h")


def emit_detector_i8_headers():
    """The quantised detector's three arrays: blob, quantised input, and the step the answer needs.

    The blob takes the `.incbin` route (11.5 KiB). The input is **already quantised** here, with the
    step the blob records for its input slot, because the target has no float image to convert -- and
    doing the conversion here means the same round-to-nearest rule the host test uses, stated once.

    The expectation is **not** produced here: it is the fp32 chain's `kat_detector_expect_bytes`,
    i.e. ONNX Runtime's answer to the float graph. Holding a quantised artefact to the float answer
    with a two-step tolerance is a statement about the quantisation; holding it to our own int8 output
    would only be a statement about two implementations agreeing.

    blob 走 `.incbin`（11.5 KiB）。输入在**这里**就量化好，用的是 blob 给自己输入槽记的步长，因为目标
    端没有浮点图可以换算——而在这里换算，意味着与宿主用例同一条就近舍入规则，且只写一次。

    期望值**不**在这里产生：它是 fp32 链的 `kat_detector_expect_bytes`，即 ONNX Runtime 给浮点图的
    答案。用两步容差把量化产物对齐浮点答案，是关于量化的一句陈述；对齐我们自己的 int8 输出，只说明两份
    实现一致。
    """
    emit_detector_headers()          # the expectation this chain compares against
    fixture = ROOT / "test_package/resources/kat/detector"
    run([sys.executable, PREP / "emit_blob_image.py", "--segment", "--name", "kat_detector_i8_blob",
         fixture / "detector_i8.blob", GENERATED / "kat_detector_i8_blob.h"])

    sys.path.insert(0, str(PREP))
    import blobfmt  # noqa: PLC0415 -- the prep directory is only importable after the path insert

    _version, _nodes, _slots, slots = blobfmt.walk_slots((fixture / "detector_i8.blob").read_bytes())
    by_name = {slot["name"]: slot for slot in slots}
    in_step = by_name["image"]["quant"]["scale"]
    in_zero = by_name["image"]["quant"]["zero_point"]
    out_step = by_name["permute"]["quant"]["scale"]
    out_zero = by_name["permute"]["quant"]["zero_point"]

    raw = (fixture / "image_nhwc.f32").read_bytes()
    quantised = bytearray()
    for offset in range(0, len(raw), 4):
        value = struct.unpack("<f", raw[offset:offset + 4])[0]
        scaled = int(round(value / in_step)) + in_zero
        quantised.append(max(-127, min(127, scaled)) & 0xFF)

    body = ",".join(str(byte) for byte in quantised)
    (GENERATED / "kat_detector_i8_input.h").write_text(
        "/* Generated by run_kat.py from the detector fixture; do not edit. */\n"
        "#pragma once\n"
        f"#define KAT_DETECTOR_I8_OUT_SCALE {out_step:.9f}f\n"
        f"#define KAT_DETECTOR_I8_OUT_ZERO {out_zero}\n"
        f"static const unsigned char kat_detector_i8_input_bytes[] = {{{body}}};\n"
        f"#define KAT_DETECTOR_I8_INPUT_LEN {len(quantised)}u\n")


def emit_detector_tflite_headers():
    """The **imported** detector's three arrays: its blob, its input, and TFLite's own answer.

    Nothing here is derived: the blob is the committed `detector_tflite_i8.blob` (written by
    `emit_detector_int8_import_case.py`, which calls the importer and edits nothing), the input is
    its `image_i8.bin` (already quantised with the model's step, zero point -1), and the expectation
    is its `expect_boxes_i8.bin` -- what TFLite's interpreter answered on that input. Deriving any
    of them here would put a second producer between the model and the verdict.

    这里什么都不推导：blob 是已提交的 `detector_tflite_i8.blob`（由
    `emit_detector_int8_import_case.py` 写下，它只调用导入器、不改任何字节），输入是它的
    `image_i8.bin`（已按模型的步长量化，零点 -1），期望是它的 `expect_boxes_i8.bin`——TFLite
    解释器在那个输入上给出的答案。在这里推导其中任何一个，都等于在模型与判定之间加第二个生产者。
    """
    fixture = ROOT / "test_package/resources/kat/detector"
    run([sys.executable, PREP / "emit_blob_image.py", "--segment", "--name",
         "kat_detector_tflite_blob", fixture / "detector_tflite_i8.blob",
         GENERATED / "kat_detector_tflite_blob.h"])
    for source, name, target in (
            ("image_i8.bin", "kat_detector_tflite_input_bytes", "kat_detector_tflite_input.h"),
            ("expect_boxes_i8.bin", "kat_detector_tflite_expect_bytes",
             "kat_detector_tflite_expect.h")):
        data = (fixture / source).read_bytes()
        body = ",".join(str(byte) for byte in data)
        (GENERATED / target).write_text(
            f"/* Generated by run_kat.py from {source}; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {name}[] = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n",
            encoding="utf-8")


def emit_nms_headers():
    """The NMS fixture's two arrays: the 448 B blob and its int32 expectation.

    The expectation is `emit_nms_blob.py`'s reference -- three indices and a count -- and it is
    int32, so the chain compares it with `memcmp` and no tolerance appears anywhere.

    NMS 夹具的两个数组：448 B 的 blob 与其 int32 期望值。期望值是 `emit_nms_blob.py` 那份参考——三个
    下标加一个计数——而且是 int32，所以链用 `memcmp` 比它，全流程不出现任何容差。
    """
    fixture = ROOT / "test_package/resources/kat/nms_kat"
    run([sys.executable, PREP / "emit_blob_image.py", "--name", "kat_nms_blob",
         fixture / "nms.bin", GENERATED / "kat_nms_blob.h"])

    # The expectation comes from the **fixture** and not from the chain's own host run: that file is
    # `tflite_expect.bin`, which `emit_nms_tflite_oracle.py` filled by running TFLite's own
    # `NON_MAX_SUPPRESSION_V4`. Baking the chain's own output here instead would make every target
    # agree with the host build of the same code and prove nothing about TFLite.
    #
    # 期望值来自**夹具**而不是链自己的宿主运行：那份文件是 `tflite_expect.bin`，由
    # `emit_nms_tflite_oracle.py` 跑 TFLite 自己的 `NON_MAX_SUPPRESSION_V4` 填出来。把链自己的输出
    # 烘进去，会让每个目标与同一份代码的宿主构建一致，而对 TFLite 什么都证明不了。
    data = (fixture / "expect.bin").read_bytes()
    body = ",".join(str(byte) for byte in data)
    (GENERATED / "kat_nms_expect.h").write_text(
        "/* Generated by run_kat.py from the fixture's expect.bin; do not edit. */\n"
        "#pragma once\n"
        f"static const unsigned char kat_nms_expect_bytes[] = {{{body}}};\n"
        f"#define KAT_NMS_EXPECT_LEN {len(data)}u\n")


def emit_svdf_headers():
    """The SVDF fixture's five arrays, from its one committed fixture.

    Two inputs and two expectations, because the second call is the evidence: it can only be right
    if the first one advanced the state the blob carries as an operand.

    两个输入、两个期望值，因为第二次调用才是证据：只有第一次推进了 blob 作为操作数携带的状态，它才可能对。
    """
    fixture = ROOT / "test_package/resources/kat/svdf"
    run([sys.executable, PREP / "emit_blob_image.py", "--name", "kat_svdf_blob",
         fixture / "model.blob", GENERATED / "kat_svdf_blob.h"])

    def raw_header(source, name, out):
        data = pathlib.Path(source).read_bytes()
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(out).write_text(
            f"/* Generated by run_kat.py from {pathlib.Path(source).name}; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {name}[] = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n")

    for stem in ("input0", "input1", "expect0", "expect1"):
        raw_header(fixture / f"{stem}.f32", f"kat_svdf_{stem}_bytes", GENERATED / f"kat_svdf_{stem}.h")


def emit_kvdecode_headers():
    """The decode fixture's four arrays, from its one committed fixture.

    The blob is 2 KB, so it travels as a plain C array. The expectation is `emit_kvdecode_blob.py`'s
    `double` reference -- a causal attention written from the definition, before any executor ran --
    and the chain compares against it with a tolerance because `expf` is a libm call.

    blob 只有 2 KB，所以作为普通 C 数组旅行。期望值是 `emit_kvdecode_blob.py` 那份 `double` 参考——
    从定义出发写的因果注意力，在任何执行器跑起来之前——而链按容差与它相比，因为 `expf` 是 libm 调用。
    """
    fixture = ROOT / "test_package/resources/kat/kvdecode"
    run([sys.executable, PREP / "emit_blob_image.py", "--name", "kat_kvdecode_blob",
         fixture / "model.blob", GENERATED / "kat_kvdecode_blob.h"])

    def raw_header(source, name, out):
        data = pathlib.Path(source).read_bytes()
        body = ",".join(str(byte) for byte in data)
        pathlib.Path(out).write_text(
            f"/* Generated by run_kat.py from {pathlib.Path(source).name}; do not edit. */\n"
            "#pragma once\n"
            f"static const unsigned char {name}[] = {{{body}}};\n"
            f"#define {name.upper()}_LEN {len(data)}u\n")

    raw_header(fixture / "input.f32", "kat_kvdecode_input_bytes", GENERATED / "kat_kvdecode_input.h")
    raw_header(fixture / "expect.f32", "kat_kvdecode_expect_bytes", GENERATED / "kat_kvdecode_expect.h")


def emit_k2m_blob_header():
    """Generate the MobileNet blob, then its `.incbin` object and its size header.

    The model is generated rather than committed: it is 1.4 MB of reproducible LCG weights,
    and a checked-in binary of that size would be an artifact nobody can review. Two steps,
    one source -- `emit_mobilenet_blob.py` writes `model.blob`, and everything the targets
    see is derived from that file.

    模型是生成的，不进仓：它是 1.4 MB 可复现的 LCG 权重，把这么大的二进制提交进去等于放了
    一个没人能 review 的产物。两步、一个来源——`emit_mobilenet_blob.py` 写出 `model.blob`，
    目标看到的东西全部从那个文件派生。
    """
    override = os.environ.get("INFRINFER_K2M_BLOB")
    if override:
        # The chain is data-driven -- input size, arena and hash all come from whatever blob is
        # emitted -- so a real, imported MobileNetV3 runs through exactly the same code path as
        # the synthetic one. The blob is named by the environment because it is 2 MB of weights
        # produced by a machine-level export, not something to commit or to rebuild silently.
        #
        # 这条链是数据驱动的——输入尺寸、arena、哈希全部来自实际发射的那个 blob——所以真实的、导入
        # 来的 MobileNetV3 与合成网走的是同一条代码路径。blob 由环境变量指定，因为那是 2 MB 权重、
        # 由机器级导出产生，既不该入库也不该被悄悄重建。
        model = pathlib.Path(override).expanduser().resolve()
        if not model.is_file():
            raise SystemExit(f"run_kat: INFRINFER_K2M_BLOB names {model}, which is not a file")
        print(f"[run_kat] k2m uses the imported blob {model} "
              f"({model.stat().st_size} B)", flush=True)
    else:
        model = BUILD / "mobilenet" / "model.blob"
        run([sys.executable, PREP / "emit_mobilenet_blob.py",
             "--width", "0.25", "--res", "96", "--write", "--out", str(model.parent)])
    run([sys.executable, PREP / "emit_blob_image.py", "--segment",
         "--name", "kat_k2m_blob", model, GENERATED / "kat_k2m_blob.h"])


def build_host_emit(cc, chain):
    out = BUILD / f"{chain}_emit"
    emit_fixture_headers(chain)
    # `-DKAT_EMIT` is what selects the emitter `main`. Without it this step compiled the
    # *check* binary, ran it, and appeared to work only because a `<chain>_expected.bin`
    # from an earlier run happened to be lying around -- i.e. step 1 of 4 was a no-op and
    # a model that changed numerically would have left the baked header stale while every
    # target kept passing against it (found 2026-11-27, gaps G-100).
    #
    # The objects go to their own directory: emit and check builds differ by one macro,
    # and object files are named by source, so sharing a directory makes the second build
    # silently overwrite the first.
    #
    # `-DKAT_EMIT` 才决定选哪个 `main`。没有它，这一步编出的是**校验**二进制，跑一下也
    # "成功"——只因为上一次留下的 `<chain>_expected.bin` 还躺在旁边。也就是说四步里的
    # 第一步其实什么都没做，而一个数值上变了的模型会让烘进去的头部过期，同时所有目标继续
    # 对着它通过（2026-11-27 发现，gaps G-100）。对象要放进自己的目录：两个构建只差一个
    # 宏，而对象名按源文件命名，共用一个目录就是让后一个悄悄覆盖前一个。
    objects = objects_for(chain, cc, cxx_for(cc), BUILD / f"{chain}_emit_objs", ["-DKAT_EMIT"])
    link = cxx_for(cc) if chain in CHAINS_NEEDING_CPP else cc
    run([link, "-O2", *SANITIZE_FLAGS, *TRIM_LINK, *objects, "-lm", "-o", out])
    blob = BUILD / f"{chain}_expected.bin"
    run([out, blob])
    # No fixture cross-check for `detector`, and that is not an omission: it is a self-comparing
    # chain, so the emitter writes a **zero-length** `KATR` by design (the expectation is not ours
    # to bake -- the chain read `kat_detector_expect_bytes` and compared all 1,792 numbers itself).
    # The host leg's evidence is therefore the driver's verdict above: exit 0 means every number was
    # within `1e-5` of the fixture, and a disagreement would carry its index.
    #
    # `detector` 没有夹具交叉核对，这不是遗漏：它是自比对链，所以发射器按设计写出**零长度**的
    # `KATR`（期望不归我们去烘焙——链读了 `kat_detector_expect_bytes` 并自己比完了 1,792 个数）。
    # 于是宿主那一腿的证据就是上面那个驱动的判定：退出 0 表示每个数都在夹具的 `1e-5` 之内，而一旦
    # 不一致，退出码会带出它的下标。
    if chain == "nms":
        # The emitter writes a `KATR` container (magic, u32 count, then the checked bytes), so the
        # comparison is against its payload -- the first check caught the container and looked like a
        # disagreement with the fixture when the sixteen bytes inside were identical.
        #
        # 发射器写的是 `KATR` 容器（magic、u32 计数、然后是校验字节），所以比的是它的载荷——第一版
        # 检查比到了容器上，看起来是与夹具不一致，而里面那十六个字节其实一模一样。
        emitted = blob.read_bytes()
        fixture = ROOT / "test_package/resources/kat/nms_kat/expect.bin"
        if emitted[:4] != b"KATR" or emitted[8:] != fixture.read_bytes():
            raise SystemExit(f"run_kat: the nms chain's host output disagrees with the fixture's "
                             f"expectation: {emitted.hex()} vs {fixture.read_bytes().hex()}")
    return blob


def emit_header(blob, chain):
    header = GENERATED / f"kat_{chain}_image.h"
    run([sys.executable, PREP / "emit_kat_image.py", blob, header,
         "--id", CHAIN_IDS[chain]])
    return header


def build_host_check(cc, chain, tier_pin=None):
    out = BUILD / f"{chain}_host_check"
    objects = objects_for(chain, cc, cxx_for(cc), BUILD, tier_pin_flags(tier_pin))
    link = cxx_for(cc) if chain in CHAINS_NEEDING_CPP else cc
    run([link, "-O2", *SANITIZE_FLAGS, *TRIM_LINK, *objects, "-lm", "-o", out])
    done = subprocess.run([str(out)], capture_output=True, text=True)
    print(f"[run_kat] host check ({chain}) -> exit {done.returncode}", flush=True)
    if done.returncode != 0:
        if done.stderr:
            print(done.stderr[-2000:], file=sys.stderr)
        raise SystemExit(f"run_kat: host KAT {chain} failed with {done.returncode}")


def arm_ld_for(board, out_ld):
    """The M-profile image must sit where the model's reset vector points.

    AN505 (M33) resets into a 32K SRAM window at 0x10000000 and keeps its 4M RAM
    at 0x00400000; every other board is happy with vectors at 0x0 and RAM at
    0x20000000 (all measured). Rather than a second linker script, rewrite the
    two MEMORY lines from the board profile.
    """
    text = (HERE.parent / "qemu/smoke/arm/smoke.ld").read_text(encoding="utf-8")
    ld = board.get("ld", {})
    flash = ld.get("flash")
    ram = ld.get("ram")
    if flash:
        text = text.replace("FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 4M",
                            f"FLASH (rx)  : ORIGIN = {flash['origin']}, LENGTH = {flash['length']}")
    if ram:
        text = text.replace("RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 4M",
                            f"RAM   (rwx) : ORIGIN = {ram['origin']}, LENGTH = {ram['length']}")
    out_ld.write_text(text, encoding="utf-8")
    return out_ld


def runner_for(board):
    """Which runner executes this board's image: the emulator is a field, not a directory.

    A board profile names its `backend` (`qemu` by default, `renode` for the vendor-board
track).
    Both runners take the same three arguments -- board, image, label -- so the choice is one
    path lookup and the chain code above stays backend-blind.

    板型自己声明 `backend`（默认 `qemu`，厂商板轨道用 `renode`）。两个 runner 收同样的三个参数
    （板型名、镜像、标签），所以这只是一次路径查找，上层链代码与后端无关。
    """
    return HERE.parent / board.get("backend", "qemu") / "run_kat.py"


def board_arch(board):
    """`arm` or `riscv`, whichever toolchain builds this board's image.

    QEMU profiles carry it implicitly in the binary name (`qemu-system-arm`); a Renode
profile
    has no QEMU binary at all, so it states it. One helper so the build code asks the question
    once instead of every call site guessing from a field that may not exist.

    QEMU 板型把架构隐含在二进制名里（`qemu-system-arm`）；Renode 板型根本没有 QEMU 二进制，所以它
    显式写出来。一个助手函数，让构建代码只问一次，而不是每个调用点各猜一遍。
    """
    if board.get("arch"):
        return board["arch"]
    return "arm" if board["qemu"].endswith("arm") else "riscv"


def chain_ceiling(board):
    """The chains this board's memory actually holds, or None for "not declared".

    Checked before the build, not after: a board that cannot hold a chain fails to link, and a
    linker error reads like a defect in the chain. Declaring the ceiling turns it into a named
    skip with a number in it (`chains_why`), which is the honest form -- the Zolertia Firefly
    overflows k2's `.bss` by 30,924 bytes on 32K of RAM (measured).

    在构建之前检查而不是之后：装不下某条链的板子会链接失败，而链接错误读起来像链有缺陷。把上限
    声明出来会变成一条带数字的具名跳过（`chains_why`）——这才是诚实形态：Zolertia Firefly 的
    32K RAM 让 k2 的 `.bss` 溢出 30,924 字节（实测）。
    """
    return board.get("chains")


def tier_pin_flags(tier):
    """`-DKAT_TIER=...` for a bench image, and nothing at all for the reference.

    The empty list is the load-bearing part: every existing run keeps building exactly what it built
    before, so asking for a tier is purely additive. The pin lands in the checker and the target images
    but never in the emitter, which is what makes the comparison meaningful -- the golden is produced at
    the reference and an F1 image has to reproduce it, not re-derive its own truth.
    """
    return [] if not tier else [f"-DKAT_TIER=INFR_TIER_{tier.upper()}"]


def build_target(board_name, chain, gcc_arm, gcc_rv, variant=None, tier=None, tier_pin=None,
                 extra_sources=(), extra_libs=()):
    board = load_board(board_name)
    vid = variant["id"] if variant else "base"
    tag = f"{chain}_{board_name.replace('-', '_')}_{vid}" if variant else f"{chain}_{board_name.replace('-', '_')}"
    vflags = list(variant.get("flags", [])) if variant else []
    vflags = [*vflags, *tier_pin_flags(tier_pin)]
    base_opt = board.get("opt", "-O2")
    opt = variant.get("opt", base_opt) if variant else base_opt
    cc = gcc_arm if gcc_arm is not None else gcc_rv
    # A tier build is one (board, tier) pair, so its objects go to their own directory: every tier
    # has a `register.c`, and a shared directory would have one overwrite the other.
    out_dir = BUILD / f"{chain}_{tier}" if tier else BUILD
    out_dir.mkdir(parents=True, exist_ok=True)
    if tier:
        spec = load_board(board_name).get("tier", {})
        vflags = [*vflags, *spec.get("flags", [])]
    if board.get("mode") == "userspace":
        # Linux userspace: the C runtime does the startup, so there is no linker
        # script, no `_start` and no semihosting. `-static` makes the ELF
        # self-contained, which is what lets qemu-user run it without a `-L` sysroot
        # (measured: without it the run needs the target's glibc, which we do not
        # stage). The exit status of the process is the verdict, exactly as on the
        # host.
        #
        # Linux 用户态：启动由 C 运行时完成，所以没有链接脚本、没有 `_start`、没有半主机。
        # `-static` 让 ELF 自包含，qemu-user 才能不带 `-L` sysroot 跑（实测：动态链接就需要
        # 目标端 glibc，而这一步没铺）。进程退出码就是判定，与宿主一致。
        elf = BUILD / f"{tag}.elf"
        emit_fixture_headers(chain)
        # `cc` (already resolved as "gcc_arm if present else gcc_rv" at the top of this function)
        # rather than `gcc_arm`: a userspace board may be RISC-V, and it then has no ARM compiler
        # at all. Measured 2026-12-07: naming `gcc_arm` here handed `None` to the compiler and the
        # error was `FileNotFoundError: 'None'`, which reads like a missing toolchain.
        #
        # 用 `cc`（本函数开头已解析成"有 gcc_arm 就用它、否则 gcc_rv"），而不是 `gcc_arm`：
        # userspace 板型也可能是 RISC-V，那时它根本没有 ARM 编译器。2026-12-07 实测：这里写
        # `gcc_arm` 会把 `None` 交给编译器，报错是 `FileNotFoundError: 'None'`，读起来像
        # 工具链没装。
        objects = objects_for(chain, cc, cxx_for(cc), out_dir, vflags, opt, tier=tier,
                              extra_sources=extra_sources)
        link = cxx_for(cc) if chain in CHAINS_NEEDING_CPP else cc
        run([link, "-static", opt, *vflags, *TRIM_LINK, *objects, *extra_libs, "-lm", "-o", elf])
        check_artifact(cc, elf, variant.get("asserts") if variant else None, objects)
        return elf
    if board_arch(board) == "arm":
        ld = arm_ld_for(board, BUILD / f"{tag}.ld")
        elf = BUILD / f"{tag}.elf"
        emit_fixture_headers(chain)
        target_flags = [f"-mcpu={board['cpu']}", "-mthumb", *vflags]
        objects = objects_for(chain, gcc_arm, cxx_for(gcc_arm), out_dir, target_flags, opt, tier=tier,
                              extra_sources=extra_sources)
        link = cxx_for(gcc_arm) if chain in CHAINS_NEEDING_CPP else gcc_arm
        run([link, *target_flags, opt, "-nostartfiles", "--specs=nosys.specs",
             *TRIM_LINK, "-T", ld, *objects, *extra_libs, "-lm", "-o", elf])
        image = BUILD / f"{tag}.bin"
        run([gcc_arm.parent / "arm-none-eabi-objcopy", "-O", "binary", elf, image])
        check_artifact(cc, elf, variant.get("asserts") if variant else None, objects)
        # QEMU loads the raw binary with `-kernel`; Renode wants the ELF, because it derives
        # the reset state (PC/SP) from the vector table it can see in the ELF headers. Loading
        # the raw image at the flash base instead was tried and does not start the program:
        # the machine comes up and never reaches the exit (measured). Same objects, same
        # linker script, two containers -- so the bytes under test are identical either way.
        #
        # QEMU 用 `-kernel` 装裸二进制；Renode 要 ELF，因为它从 ELF 头里看得见的向量表推出复位
        # 状态（PC/SP）。曾试过把裸镜像按 flash 基址 LoadBinary：机器起来了但程序从没跑到出口
        # （实测）。同一批对象、同一个链接脚本、两种容器——被测字节两边相同。
        return elf if board.get("backend") == "renode" else image
    elf = BUILD / f"{tag}.elf"
    emit_fixture_headers(chain)
    rv_spec = load_board(board_name).get("tier", {}) if tier else {}
    rv_flags = [f"-march={rv_spec.get('march', board['march'])}",
                f"-mabi={rv_spec.get('mabi', board['mabi'])}", "-mcmodel=medany", *vflags]
    objects = objects_for(chain, gcc_rv, cxx_for(gcc_rv), out_dir, rv_flags, opt, tier=tier,
                          extra_sources=extra_sources)
    link = cxx_for(gcc_rv) if chain in CHAINS_NEEDING_CPP else gcc_rv
    run([link, *rv_flags, opt, "-nostartfiles", "-T", HERE / "kat_rv.ld",
         *TRIM_LINK, "-Wl,-e,_start", *objects, *extra_libs, "-lm", "-o", elf])
    check_artifact(cc, elf, variant.get("asserts") if variant else None, objects)
    return elf


def board_compilers(board):
    """The two compilers this board needs, or `SystemExit` naming the one that is missing.

    One helper because the probe and the runner must agree about what "runnable here" means: a
    second copy of this if/elif would let `--available` say yes while the run says no, which is
    exactly the kind of check-that-cannot-fail this repository keeps finding.

    一个助手函数，因为探测与运行必须对"这里跑得动吗"给出同一个答案：把这段 if/elif 抄第二份，
    就会出现探测说可以、运行说不行的情形——正是本仓反复抓到的"不可能失败的检查"。

    Userspace is not an ARM-only shape (`rv64-linux` is a static RV64 Linux ELF), and any RISC-V
    triplet can appear, bare-metal or Linux. Both distinctions are the same ones the inline code
    made; they live here now.

    用户态不是 ARM 专有形态（`rv64-linux` 是静态 RV64 Linux ELF），RISC-V 的 triplet 裸机与
    Linux 都可能出现。这两条区分与原先内联的写法一致，只是现在只有一个出处。
    """
    toolchain = board["toolchain"]
    probe = toolchain["version_probe"]
    if board.get("mode") == "userspace":
        if str(toolchain["triplet"]).startswith("riscv"):
            return None, tool_for("RV_ELF_BIN", "rv-*", f"{toolchain['triplet']}-gcc", probe)
        return tool_for("ARM_LINUX_BIN", "arm-t*", f"{toolchain['triplet']}-gcc", probe), None
    if str(toolchain["triplet"]).startswith("riscv"):
        return None, tool_for("RV_ELF_BIN", "rv-*", f"{toolchain['triplet']}-gcc", probe)
    return tool_for("ARM_EABI_BIN", "arm-*", "arm-none-eabi-gcc", probe), None


def board_runnable(board):
    """`(True, "")` when this board's compilers and runner are both here, else `(False, why)`."""
    try:
        board_compilers(board)
    except SystemExit as exc:
        return False, str(exc)
    runner = board.get("qemu")
    if board.get("backend", "qemu") != "qemu":
        explicit = os.environ.get("RENODE_BIN")
        if explicit:
            if not pathlib.Path(explicit).is_file():
                return False, f"RENODE_BIN={explicit} does not exist"
            return True, ""
        cache = pathlib.Path.home() / ".cache" / "renode"
        if cache.is_dir() and sorted(cache.glob("renode_*/renode")):
            return True, ""
        if shutil.which("renode") is None:
            return False, "renode is not on PATH (set RENODE_BIN or unpack under ~/.cache/renode)"
        return True, ""
    if runner is None or shutil.which(runner) is None:
        return False, f"{runner} is not on PATH"
    return True, ""


def run_chain(chain, boards, cc, use_variants=True, tier_pin=None, count_instructions=False):
    print(f"[run_kat] === {chain} ({CHAIN_IDS[chain]}) ===", flush=True)
    if chain == "k2m":
        kept = [name for name in boards if name in K2M_BOARDS]
        if not kept:
            print(f"[run_kat] k2m: no FPU MCU in this board selection, nothing to run", flush=True)
            return []
        if len(kept) != len(boards):
            print(f"[run_kat] k2m: restricted to {', '.join(kept)} (see K2M_BOARDS)", flush=True)
        boards = kept
    if chain == "detector":
        # Measured from the fixture, not guessed: 26.6 KiB of blob (flash), 78 KiB of arena and a
        # 7 KiB result in `.bss` (RAM). One profile in the sweep declares 32 KiB of flash, so it
        # cannot host this image; the two unconstrained QEMU MCUs can. Stating which board cannot
        # is the point -- the alternative is shrinking the model until every profile agrees, which
        # answers a question nobody asked and hides the memory row this chain exists to report.
        #
        # 从夹具量出来的，不是猜的：26.6 KiB 的 blob（flash），78 KiB 的 arena 与 7 KiB 的结果在
        # `.bss`（RAM）。全量里有一个板型声明 32 KiB flash，装不下这张镜像；两块没有声明的 QEMU MCU
        # 装得下。说清哪块板装不下才是重点——另一种做法是把模型缩到所有板型都点头，那既回答了没人问
        # 的问题，又把这条链存在就是为了交的内存行藏了起来。
        small = [name for name in boards
                 if flash_bytes(name) is not None and flash_bytes(name) < DETECTOR_MIN_FLASH_BYTES]
        for name in small:
            print(f"[run_kat] detector: skipping {name} -- it declares "
                  f"{flash_bytes(name) // 1024} KB of flash and the blob alone is "
                  f"{DETECTOR_BLOB_BYTES // 1024} KB", flush=True)
        boards = [name for name in boards if name not in small]
        if not boards:
            print("[run_kat] detector: no board in this selection can hold the blob", flush=True)
            return []
    if chain == "minimind":
        small = [name for name in boards
                 if flash_bytes(name) is not None and flash_bytes(name) < MINIMIND_MIN_FLASH_BYTES]
        if small:
            for name in small:
                print(f"[run_kat] minimind: skipping {name} -- it declares "
                      f"{flash_bytes(name) // 1024} KB of flash and the two blobs are "
                      f"{MINIMIND_BLOBS_BYTES // 1024} KB before any code", flush=True)
        boards = [name for name in boards if name not in small]
        if not boards:
            print("[run_kat] minimind: no board in this selection can hold the pair", flush=True)
            return []
    print(f"[run_kat] {chain} 1/4 host emit", flush=True)
    blob = build_host_emit(cc, chain)
    print(f"[run_kat] {chain} 2/4 emit image header", flush=True)
    emit_header(blob, chain)
    print(f"[run_kat] {chain} 3/4 host check", flush=True)
    build_host_check(cc, chain, tier_pin)

    print(f"[run_kat] {chain} 4/4 targets", flush=True)
    failures = []
    for board_name in boards:
        board = load_board(board_name)
        ceiling = chain_ceiling(board)
        if ceiling is not None and chain not in ceiling:
            print(f"[run_kat] SKIP {board_name}: {chain} exceeds this board's memory "
                  f"({board.get('chains_why', 'no reason recorded')})", flush=True)
            continue
        gcc_arm, gcc_rv = board_compilers(board)
        for variant in (variants_of(board) if use_variants else [None]):
            cell = board_name if variant is None else f"{board_name}:{variant['id']}"
            try:
                image = build_target(board_name, chain, gcc_arm, gcc_rv, variant, tier_pin=tier_pin)
            except subprocess.CalledProcessError as exc:
                print(f"[run_kat] BUILD FAILED {chain}/{cell} (rc={exc.returncode})",
                      file=sys.stderr)
                failures.append(cell)
                continue
            except RuntimeError as exc:
                print(f"[run_kat] ARTIFACT FAILED {chain}/{cell}: {exc}", file=sys.stderr)
                failures.append(cell)
                continue
            # The flag has to reach the **runner**; threading it through `run_chain` alone let a
            # run print PASS and silently skip the count. Measured: `--count-instructions` on k1
            # produced no INSTR line until this line was added.
            #
            # 开关必须传到 **runner**；只把它穿进 `run_chain` 会让运行打印 PASS 却悄悄不计数。
            # 实测：`--count-instructions` 跑 k1 时在补上这一行之前没有任何 INSTR 行。
            runner_args = ["--count-instructions"] if count_instructions else []
            done = subprocess.run([sys.executable, str(runner_for(board)),
                                   board_name, str(image), cell, "--chain", chain, *runner_args])
            if done.returncode != 0:
                failures.append(cell)
    return failures


def run_k3(boards, cc, use_variants=True):
    """k3: no expectation stage -- the chain compares the tier row against the scalar row.

    The other chains bake an expectation on the host and compare bytes on the target, which assumes
    the host is the reference. Here the reference is the scalar row **on the same target**, so an
    expectation would be meaningless, and the verdict is the exit code:

        0            every generated cell agreed
        12           a cell the matrix calls `done` was not registered for the tier
        20..27       the first disagreeing cell index (+20, capped at 7)

    A board profile that declares no tier is skipped with its reason printed: the ARMv7-A baseline,
    for example, has no NEON at all, and the claim lives in its `neon-vfpv4` variant.
    """
    print(f"[run_kat] === k3 ({CHAIN_IDS['k3']}) ===", flush=True)
    failures = []
    for board_name in boards:
        board = load_board(board_name)
        ceiling = chain_ceiling(board)
        if ceiling is not None and "k3" not in ceiling:
            print(f"[run_kat] k3 SKIP {board_name}: not declared for this board "
                  f"({board.get('chains_why', 'no reason recorded')})", flush=True)
            continue
        spec = board.get("tier")
        if not spec:
            print(f"[run_kat] k3 SKIP {board_name}: the profile declares no tier", flush=True)
            continue
        tier = spec["name"]
        run([sys.executable, PREP / "emit_k3_cells.py", MATRIX, tier,
             TIER_CELLS_HEADER])
        toolchain = board["toolchain"]
        probe = toolchain["version_probe"]
        if board.get("mode") == "userspace":
            # Userspace is not an ARM-only shape: `rv64-linux` is a statically linked RV64
            # Linux ELF under qemu-user, and its compiler comes from the same house recipe's
            # Linux package. Before this, every userspace board was resolved with the ARM
            # glob and the ARM env var, so a RISC-V userspace board failed with "no
            # riscv64-buildroot-linux-gnu-gcc in the Conan cache" while the binary was there.
            #
            # userspace 不是 ARM 专有形态：`rv64-linux` 是 qemu-user 下的静态 RV64 Linux ELF，
            # 编译器来自同一份 house 配方的 Linux 包。此前每个 userspace 板型都用 ARM 的 glob
            # 与 ARM 的环境变量解析，于是 RISC-V userspace 板型报“缓存里没有那个 gcc”——
            # 而二进制就在缓存里。
            if str(toolchain["triplet"]).startswith("riscv"):
                gcc_arm, gcc_rv = None, tool_for("RV_ELF_BIN", "rv-*",
                                                 f"{toolchain['triplet']}-gcc", probe)
            else:
                gcc_arm, gcc_rv = tool_for("ARM_LINUX_BIN", "arm-t*",
                                           f"{toolchain['triplet']}-gcc", probe), None
        elif str(toolchain["triplet"]).startswith("riscv"):
            # Any RISC-V triplet, not just the baremetal one: the same house recipe ships a
            # Linux package (`riscv64-buildroot-linux-gnu`), and a board profile names the
            # triplet it wants. Hard-coding `riscv-none-elf` here meant every Linux RISC-V
            # cell fell into the ARM branch and got the ARM compiler -- a wrong-compiler
            # failure that reads like a broken board (fixed 2026-12-07, S5.5).
            #
            # 任何 RISC-V triplet，不只是裸机那个：同一份 house 配方还产一个 Linux 包
            # （`riscv64-buildroot-linux-gnu`），由板型点名要哪个。这里写死 `riscv-none-elf`
            # 会让每个 Linux RISC-V 板型落进 ARM 分支、拿到 ARM 编译器——那种错看起来
            # 像板子坏了（2026-12-07 修，S5.5）。
            gcc_arm, gcc_rv = None, tool_for("RV_ELF_BIN", "rv-*",
                                             f'{toolchain["triplet"]}-gcc', probe)
        else:
            gcc_arm, gcc_rv = tool_for("ARM_EABI_BIN", "arm-*", "arm-none-eabi-gcc", probe), None
        # `claims` is the whole rule: a build either claims the tier or it does not. The skip is
        # printed with the profile's reason, because "no measurement here" and "measured green"
        # must never look the same in a log.
        claims = spec.get("claims", ["base"])
        for variant in (variants_of(board) if use_variants else [None]):
            vid = variant["id"] if variant else "base"
            cell = f"{board_name}:{vid}"
            if vid not in claims:
                print(f"[run_kat] k3 SKIP {cell}: {spec.get('skip_why', 'this build does not claim the tier')}",
                      flush=True)
                continue
            try:
                image = build_target(board_name, "k3", gcc_arm, gcc_rv, variant, tier=tier)
            except subprocess.CalledProcessError as exc:
                print(f"[run_kat] BUILD FAILED k3/{cell} (rc={exc.returncode})", file=sys.stderr)
                failures.append(cell)
                continue
            except RuntimeError as exc:
                print(f"[run_kat] ARTIFACT FAILED k3/{cell}: {exc}", file=sys.stderr)
                failures.append(cell)
                continue
            # `--qemu-arg=-cpu` rather than `--qemu-arg -cpu`: argparse reads a leading dash as a
            # flag and refuses the value (it did, and the run died as a usage error).
            qemu_extra = [f"--qemu-arg={arg}" for arg in spec.get("qemu_args", [])]
            done = subprocess.run([sys.executable, str(runner_for(board)),
                                   board_name, str(image), cell, "--tier", tier, "--chain", "k3",
                                   *qemu_extra])
            if done.returncode != 0:
                failures.append(cell)
    return failures

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default=None,
                    help="select a metadata.json build profile and pass its defines/id/hash to "
                         "host and target builds")
    ap.add_argument("--define", action="append", default=[],
                    help="extra -DNAME=VALUE applied after profile defines (for parameter grids)")
    ap.add_argument("--chain", choices=["k0", "k1", "k2", "k2m", "k2i8", "helloi8", "lstmreal",
                                       "transconv", "svdf", "kvdecode", "minimind", "minimindnano",
                                       "minimindq8", "nms",
                                       "detector", "detector_i8", "detector_tflite", "k3",
                                       "k4", "k5", "k6", "k7", "k8", "fci4", "fp16blocks",
                                       "profile", "both", "all"],
                    default="both")
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"))
    ap.add_argument("--boards", nargs="*", default=None,
                    help="board stems to run (default: every board profile)")
    ap.add_argument("--skip-targets", action="store_true", help="host pipeline only")
    # Instruction counting is an observation on the image the chain already built and already
    # judged: the verdict stays the exit code, and the count is printed beside it. Off by default
    # because it runs every target twice more under `-d exec -singlestep`.
    #
    # 指令计数是对**已构建、已判定**的那个镜像的观测：判定仍是退出码，计数印在旁边。默认关闭，
    # 因为它要把每个目标再跑两遍 `-d exec -singlestep`。
    ap.add_argument("--count-instructions", action="store_true",
                    help="also print each target's instruction count (two runs, must agree)")
    ap.add_argument("--no-variants", action="store_true",
                    help="skip the per-board compile-option variants")
    ap.add_argument("--stack-usage", action="store_true",
                    help="compile objects with -fstack-usage and emit .su records beside them")
    ap.add_argument("--sanitize", action="store_true",
                    help="host-only ASan+UBSan pipeline (requires --skip-targets)")
    # A probe, because CI has to be able to ask "can this leg run here" without a second copy of
    # the answer. The exit code is the answer and the reason is printed, so a leg that silently
    # passes on a fresh runner cannot happen: the caller either gets 0 (run it) or 3 (say why).
    #
    # 一个探测，因为 CI 需要在不抄第二份判断的前提下问"这条腿在这里跑得动吗"。退出码是答案、
    # 理由是打印出来的，所以"在全新 runner 上悄悄通过"不会发生：调用方要么拿到 0（去跑），
    # 要么拿到 3（并说明原因）。
    ap.add_argument("--available", action="store_true",
                    help="report whether the selected boards' compilers and runners are present "
                         "(exit 0 = runnable, 3 = not)")
    ap.add_argument("--tier", default=None, choices=["scalar", "autovec", "x86", "arm_neon", "arm_m",
                                                        "rvv", "vendor"],
                    help="certify this tier instead of the reference: the checker and target images pin "
                         "it with -DKAT_TIER, the golden is still emitted at scalar, so a pass means "
                         "this tier reproduces the reference bit for bit")
    args = ap.parse_args()
    if args.stack_usage:
        STACK_USAGE_FLAGS.append("-fstack-usage")
    if args.sanitize:
        if not args.skip_targets:
            raise SystemExit("run_kat: --sanitize is host-only; pass --skip-targets")
        SANITIZE_FLAGS.extend(["-fsanitize=address,undefined", "-fno-omit-frame-pointer"])

    if args.profile:
        project_dir = str(ROOT / ".github" / "project")
        if project_dir not in sys.path:
            sys.path.insert(0, project_dir)
        import profile_gate  # noqa: E402  (sibling project helper, loaded lazily)
        problems, resolved = profile_gate.check_profiles(ROOT)
        if problems:
            raise SystemExit("run_kat: profile data is invalid:\n  " + "\n  ".join(problems))
        effective = resolved.get(args.profile)
        if effective is None:
            raise SystemExit(f"run_kat: unknown build profile '{args.profile}'")
        metadata = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
        raw = metadata.get("build_profiles") or {}
        chain = []
        current = args.profile
        while isinstance(current, str):
            chain.append(current)
            entry = raw.get(current) or {}
            current = entry.get("extends")
        defines = {}
        for name in reversed(chain):
            entry = raw.get(name) or {}
            for key, value in (entry.get("defines") or {}).items():
                if isinstance(value, bool):
                    defines[key] = "1" if value else "0"
                elif isinstance(value, (int, float)):
                    defines[key] = str(value)
                else:
                    defines[key] = f'"{value}"'
        for define in args.define:
            name, sep, value = define.partition("=")
            if not name:
                raise SystemExit("run_kat: --define needs NAME[=VALUE]")
            defines[name] = value if sep else "1"
        PROFILE_FLAGS.extend(f"-D{name}={value}" for name, value in sorted(defines.items()))
        PROFILE_FLAGS.append(f'-DHET_PROFILE_ID="{effective["id"]}"')
        PROFILE_FLAGS.append(f'-DHET_PROFILE_HASH="{effective["effective_sha256"]}"')
        budgets = effective.get("budgets") or {}
        features = effective.get("features") or {}
        backends = ",".join(str(item) for item in features.get("backends", ["scalar"]))
        isa = ",".join(str(item) for item in features.get("isa", []))
        PROFILE_FLAGS.extend([
            f"-DKAT_PROFILE_EXPECT_ARENA_BYTES={int(budgets.get('arena_bytes', 0))}U",
            f"-DKAT_PROFILE_EXPECT_STACK_BYTES={int(budgets.get('stack_bytes', 0))}U",
            f"-DKAT_PROFILE_EXPECT_FLASH_BYTES={int(budgets.get('flash_bytes', 0))}U",
            f"-DKAT_PROFILE_EXPECT_TIER={json.dumps(str(features.get('tier', 'scalar')))}",
            f"-DKAT_PROFILE_EXPECT_BACKENDS={json.dumps(backends)}",
            f"-DKAT_PROFILE_EXPECT_ISA={json.dumps(isa)}",
            f"-DKAT_PROFILE_EXPECT_VLEN_BITS={int(features.get('vlen', 0))}U",
        ])
    else:
        for define in args.define:
            PROFILE_FLAGS.append(f"-D{define}")

    BUILD.mkdir(parents=True, exist_ok=True)
    GENERATED.mkdir(parents=True, exist_ok=True)

    # `all` has to mean all of them: it was `k0/k1/k2/k2m/k3` long enough that `k2i8` landed and never
    # ran in a sweep, and `k4` would have repeated that. The list is written out rather than derived
    # from CHAIN_SOURCES because `both` is a real historical alias for the two scalar chains.
    #
    # `all` 必须真的是全部：它长期是 `k0/k1/k2/k2m/k3`，于是 `k2i8` 落地后从没在任何一次全量里跑过，
    # 而 `k4` 会重复这件事。这里写全而不是从 CHAIN_SOURCES 派生，是因为 `both` 是两条 scalar 链的
    # 历史别名。
    chains = {"both": ["k0", "k1"],
              "all": ["k0", "k1", "k2", "k2i8", "helloi8", "lstmreal", "transconv", "svdf", "kvdecode", "fci4",
            "minimind", "minimindnano", "minimindq8", "nms", "detector", "detector_i8",
            "detector_tflite",
                      "k2m", "k3", "k4", "k5", "k6", "k7", "k8", "fp16blocks"]}.get(
                          args.chain, [args.chain])
    # Two tracks, and only one of them is the default. The vendor-board profiles
    # (`backend: renode`) need a Renode install, which the QEMU sweep must not
    # silently start depending on: a defaulted sweep that fails because a second
    # emulator is missing reads as "the code broke". So the default is the QEMU
    # boards, and the second track is asked for by name -- with a line saying so,
    # because a board set that shrinks without a word is the same defect as one
    # that grows.
    #
    # 两条轨道，只有一条是默认。厂商板板型（`backend: renode`）需要装 Renode，而
    # QEMU 全量不能悄悄开始依赖它：默认全量因"第二个模拟器没装"而失败，读起来像
    # "代码坏了"。所以默认只跑 QEMU 板型，第二条轨道按名字点，并且打印一行说明
    # ——板集无声变小与无声变大是同一种缺陷。
    every_board = sorted(path.stem for path in BOARDS.glob("*.json"))
    qemu_boards = [stem for stem in every_board
                   if json.loads((BOARDS / f"{stem}.json").read_text(encoding="utf-8")).get("backend", "qemu") == "qemu"]
    if args.boards:
        boards = args.boards
    else:
        boards = qemu_boards
        skipped = [stem for stem in every_board if stem not in qemu_boards]
        if skipped:
            print(f"[run_kat] vendor-board track not selected: {', '.join(skipped)} "
                  f"(pass --boards to run it; needs Renode)", flush=True)

    if args.available:
        worst = 0
        for board_name in boards:
            board = load_board(board_name)
            ok, why = board_runnable(board)
            print(f"[run_kat] {'OK' if ok else 'UNAVAILABLE'} {board_name}"
                  f"{'' if ok else ': ' + why}", flush=True)
            if not ok:
                worst = 3
        return worst

    all_failures = {}
    for chain in chains:
        if chain in TIER_CHAINS:
            if args.skip_targets:
                print(f"[run_kat] {chain}: tier parity needs a target; nothing to do on the host "
                      f"(the x86 tier runs its parity cases in `conan create`)", flush=True)
                continue
            failures = run_k3(boards, args.cc, use_variants=not args.no_variants)
            if failures:
                all_failures[chain] = failures
            continue
        if args.skip_targets:
            print(f"[run_kat] {chain}: host pipeline only", flush=True)
            blob = build_host_emit(args.cc, chain)
            emit_header(blob, chain)
            build_host_check(args.cc, chain, args.tier)
            continue
        # The two lines below used to sit **inside** the `skip_targets` block, after its `continue`:
        # dead on that path and unbound everywhere else, so every `--chain` run ended in
        # `UnboundLocalError: failures`. Found while wiring `detector_i8`; a runner that cannot run a
        # chain is a gate that cannot fail.
        #
        # 下面两行原先在 `skip_targets` 块**里面**、且在它的 `continue` 之后：那条路上是死代码、其余
        # 路上则未定义，于是每次 `--chain` 都以 `UnboundLocalError: failures` 收场。接 `detector_i8`
        # 时发现的；一条跑不了链的运行器，就是一道不可能变红的闸。
        failures = run_chain(chain, boards, args.cc, use_variants=not args.no_variants,
                             tier_pin=args.tier, count_instructions=args.count_instructions)
        if failures:
            all_failures[chain] = failures

    if all_failures:
        for chain, failed in all_failures.items():
            print(f"[run_kat] FAILED {chain}: {', '.join(failed)}", file=sys.stderr)
        return 1
    if args.skip_targets:
        print("[run_kat] all chains pass on host only (targets skipped)")
    else:
        print(f"[run_kat] all chains pass on host + {len(boards)} QEMU targets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
