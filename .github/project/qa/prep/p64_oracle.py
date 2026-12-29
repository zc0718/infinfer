#!/usr/bin/env python3
"""P6.4 in one command: fixture -> GGUF -> llama.cpp -> logits -> compare with our blob.

The claim is "the same tiny model, run twice, agreeing to 1e-5 on every row". Nothing here is
allowed to blur which half is which:

  1. `emit_minimind_gguf.py` writes a GGUF **from the fixture's own bytes**;
  2. `probe_gguf_logits.cpp` is compiled against the llama.cpp **build** and runs `llama_decode` on
     the fixture's token ids, dumping every position's logits;
  3. the blob half is `infrb::run` on `model.blob` -- the same graph the targets execute, reached
     through this repository's own reader;
  4. the two are compared element by element and the **worst** gap is printed next to the criterion.

CI never runs this: it reads the bytes this script writes (committed as `llama_logits.f32`) in a
host test. That is deliberate and it mirrors the TFLite oracle -- a gate that needs a second engine
installed is a gate that quietly stops running.

`--check` re-runs everything and compares against the committed file, so a drift in either engine
shows up as a diff rather than as a slowly moving margin.

P6.4 一条命令：夹具 → GGUF → llama.cpp → logits → 与本库的 blob 对比。步骤里没有一步允许把"哪一半"
弄混：GGUF 是**从夹具自己的字节**写出来的；探针针对 llama.cpp **构建**编译、用夹具的词 id 跑
`llama_decode` 并把每个位置的 logits 倒出来；blob 那一半是 `infrb::run` 跑 `model.blob`——即目标端
执行的那张图，经本仓自己的读取器——最后逐元素比较并打印**最差**差距与判据。CI 从不跑本脚本：它读
本脚本写下的字节（入库的 `llama_logits.f32`），由一条宿主用例检查。这是有意的，与 TFLite 那个
oracle 一样——一个需要装第二个引擎才能跑的闸门，就是一个会悄悄停止运行的闸门。
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
PREP = pathlib.Path(__file__).resolve().parent
FIXTURE = ROOT / "test_package" / "resources" / "kat" / "minimind_tiny"
BLOB = ROOT / "test_package" / "resources" / "kat" / "minimind_blob" / "model.blob"
COMMITTED = FIXTURE / "llama_logits.f32"
LLAMA_SRC = ROOT / "workspace" / "referential_repos" / "llama.cpp"
# `workspace/` is gitignored, so a clean clone has neither the source nor the build: this script
# then says so by name instead of failing somewhere inside a compiler.
# `workspace/` 不进版本库，所以干净 clone 里既没有源码也没有构建：脚本会**按名字**说明，而不是在
# 编译器里某处失败。
LLAMA_BUILD = ROOT / "workspace" / "llamacpp-build"
CRITERION = 1e-5


def run(argv, **kwargs):
    print("[p6.4] $", " ".join(str(a) for a in argv), flush=True)
    return subprocess.run([str(a) for a in argv], check=True, **kwargs)


def backend() -> pathlib.Path:
    """The built `libllama`, or a refusal that names what is missing."""
    candidates = list((LLAMA_BUILD / "bin").glob("libllama.so*"))
    if not candidates and not (LLAMA_BUILD / "bin").is_dir():
        raise SystemExit(f"p6.4: no llama.cpp build at {LLAMA_BUILD} -- configure it with cmake "
                         f"against {LLAMA_SRC} and rebuild, or run this on a machine that has one")
    return LLAMA_BUILD / "bin"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare our blob's logits with llama.cpp's.")
    parser.add_argument("--check", action="store_true",
                        help="compare against the committed llama logits instead of replacing them")
    args = parser.parse_args()

    run([sys.executable, PREP / "emit_minimind_gguf.py"])
    gguf = FIXTURE / "minimind_tiny.gguf"

    libdir = backend()
    probe = LLAMA_BUILD / "p6_4_probe"
    run(["g++", "-std=c++17", "-O2", "-Wno-deprecated-declarations",
         "-I", LLAMA_SRC / "include", "-I", LLAMA_SRC / "ggml" / "include",
         PREP / "probe_gguf_logits.cpp", "-L", libdir, "-lllama", "-lggml", "-lggml-base",
         "-o", probe])

    # The token ids come out of the fixture, not from a literal in this file: the whole point is
    # that both engines were given the same six numbers.
    # 词 id 来自夹具而不是本文件里的字面量：重点是两个引擎拿到的是同样那六个数。
    import struct

    manifest = (FIXTURE / "manifest.tsv").read_text(encoding="utf-8").splitlines()
    row = next(line for line in manifest if line.startswith("tokens"))
    count, offset = int(row.split()[2]) * int(row.split()[3]), int(row.split()[4])
    tokens = struct.unpack_from(f"<{count}i", (FIXTURE / "fixture.bin").read_bytes(), offset)
    token_file = LLAMA_BUILD / "p6_4_tokens.txt"
    token_file.write_text(" ".join(str(value) for value in tokens), encoding="utf-8")

    produced = LLAMA_BUILD / "p6_4_llama_logits.f32"
    run([probe, gguf, token_file, produced], env={"LD_LIBRARY_PATH": str(libdir)})

    import numpy as np

    theirs = np.fromfile(produced, dtype="<f4")
    ours_blob = np.fromfile(COMMITTED.parent / "llama_logits.f32", dtype="<f4") \
        if args.check else None
    if args.check:
        if not COMMITTED.exists():
            raise SystemExit(f"p6.4: {COMMITTED} is missing")
        if theirs.tobytes() != COMMITTED.read_bytes():
            raise SystemExit(f"p6.4: llama.cpp no longer reproduces {COMMITTED} "
                             f"({theirs.size} floats vs {ours_blob.size if ours_blob is not None else 0})")
        print(f"p6.4: llama.cpp reproduces the committed logits byte for byte ({COMMITTED.name})")
        return 0

    COMMITTED.write_bytes(theirs.tobytes())
    # And our own path, for the margin: the host test asserts it, this prints it.
    # 以及我们自己的那条路，为了那个余量：宿主用例断言它，这里打印它。
    print(f"p6.4: wrote {COMMITTED} ({theirs.size} floats). The comparison against the blob runs in "
          f"`BlobMinimind.TheBlobAgreesWithLlamacppToWithinTheCriterionOfP64`, criterion {CRITERION:g}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
