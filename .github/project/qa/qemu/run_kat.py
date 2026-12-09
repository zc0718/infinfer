#!/usr/bin/env python3
"""Run one KAT image on one board profile.

Exit codes: 0 = the target exited with 0 (pass); non-zero = fail/timeout.
Board profiles live in ./boards/*.json and carry the machine, the QEMU binary,
the load kind (raw bin for M-profile, ELF elsewhere) and the exit protocol.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOARDS = HERE.parent / "boards"


def load_board(name):
    path = BOARDS / f"{name}.json"
    if not path.is_file():
        raise SystemExit(f"run_kat: unknown board '{name}' (no {path})")
    return json.loads(path.read_text(encoding="utf-8"))


def qemu_argv(board, image, extra=()):
    if board.get("mode") == "userspace":
        # User-mode emulation runs the ELF directly: no machine, no loader, no
        # semihosting. The process exit status is the verdict, same as on the host.
        #
        # 用户态模拟直接执行 ELF：没有 machine/loader/半主机；进程退出码即判定，与宿主一致。
        #
        # `-cpu` is not optional for a number that will be compared against a vendor payload.
        # Without it qemu answers `-cpu max`, whose feature set (i8mm, SVE2, ...) no A55 or A76
        # has; a library that selects microkernels at run time then picks a path the board cannot
        # execute, and the opponent measures 1.5x faster than it can possibly be. Measured on this
        # tree: XNNPACK f32 conv 3.09M instructions on `max` against 4.70M on `cortex-a55`, qs8
        # conv 0.79M against 1.21M. Our own code is unaffected because it is built
        # `-march=armv8-a`, but the *comparison* is not, and the comparison is what gets quoted.
        #
        # 要和厂商载荷比较的数字里 `-cpu` 不是可选项。不给它，qemu 会答 `-cpu max`，它那套特性
        # （i8mm、SVE2……）任何 A55/A76 都没有；运行期选微内核的库于是选到板子上根本执行不了的路，
        # 对手被量快 1.5 倍。本树实测：XNNPACK f32 卷积 3.09M（max）对 4.70M（cortex-a55），
        # qs8 卷积 0.79M 对 1.21M。我们自己的代码不受影响（`-march=armv8-a`），但**比较**受影响，
        # 而被引用出去的就是那个比较。
        argv = [board["qemu"]]
        if board.get("cpu"):
            argv += ["-cpu", board["cpu"]]
        # `extra` carries the board's own additions: qemu-user needs `-cpu` to turn on an
        # extension the host profile does not model by default (RVV on rv64-virt is exactly
        # that case, measured: the default `-cpu rv64` has misa.V clear and traps every vector
        # instruction).
        #
        # `extra` 带的是板型自己的附加项：qemu-user 需要 `-cpu` 才能打开宿主 profile 默认不建模的
        # 扩展（rv64-virt 的 RVV 正是这种情况，实测：默认 `-cpu rv64` 的 misa.V 为 0，每条向量
        # 指令都陷入）。
        return [*argv, *extra, image]
    argv = [board["qemu"], "-M", board["machine"], "-nographic", "-monitor", "none"]
    argv += [*extra]
    if board.get("serial_none", True):
        argv += ["-serial", "none"]
    if board["load"] == "raw":
        argv += ["-kernel", image]
    elif board["load"] == "loader":
        # Raw image placed by address: -kernel for these machines always loads at
        # the model's own base, so a board whose reset vector is elsewhere (AN505
        # fetches from 0x10000000) must use the generic loader instead.
        argv += ["-device", f"loader,file={image},addr={board['load_addr']},force-raw=on"]
    else:
        argv += ["-bios", "none", "-kernel", image]
    if board["exit"] == "semihost-sys-exit":
        argv += ["-semihosting-config", "enable=on,target=native"]
    return argv


def count_instructions(board, image, label, args):
    """Run the image twice more under `-d exec -singlestep` and print the count.

    Two runs, not one: an instruction count that is not reproducible is not a measurement, and the
    only way to see that is to run it again. A mismatch is an error with both numbers in it, not an
    average.

    跑两次而不是一次：不可复现的指令数不是测量，而看见这件事的唯一办法就是再跑一次。不一致是
    带两个数字的报错，不是取平均。
    """
    import tempfile

    counts = []
    for _ in range(2):
        argv = qemu_argv(board, image, [*args.qemu_arg, "-d", "exec", "-singlestep"])
        handle = tempfile.NamedTemporaryFile(prefix="infr_kat_trace_", suffix=".log", delete=False)
        handle.close()
        try:
            with open(handle.name, "w", encoding="utf-8") as sink:
                subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=sink,
                               timeout=board.get("timeout_s", 20) * 30, check=False)
            with open(handle.name, encoding="utf-8", errors="replace") as source:
                counts.append(sum(1 for line in source if line.startswith("Trace")))
        finally:
            Path(handle.name).unlink(missing_ok=True)
    if counts[0] != counts[1]:
        print(f"[run_kat] INSTR {label}: {counts[0]} vs {counts[1]} -- NOT REPRODUCIBLE",
              file=sys.stderr)
        return 1
    print(f"[run_kat] INSTR {label} {counts[0]}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", help="board profile name (file stem in ./boards)")
    parser.add_argument("image", help="path to the .bin (raw boards) or .elf image")
    parser.add_argument("label", nargs="?", default=None,
                        help="display name for the run (board:variant); defaults to the board id")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--qemu-arg", action="append", default=[], metavar="ARG",
                        help="extra argument for qemu (repeatable), for a capability the "
                             "board profile does not model by default")
    parser.add_argument("--tier", default=None,
                        help="the kernel tier this image compares (k3); printed in the verdict so "
                             "a pass says which tier passed")
    # `run_kat.py --chain` has always passed this through, and the vendor-board runner has always
    # accepted it -- this runner did not, so every QEMU chain run since the two were split died on
    # "unrecognized arguments" instead of on the image. Accepted and echoed here for the same
    # reason `--tier` is: a pass line should say what passed.
    #
    # `run_kat.py --chain` 一直在传这个参数，厂商板 runner 也一直收 —— 只有本 runner 不收，于是
    # 两者拆开之后的每一次 QEMU 链运行都死在 "unrecognized arguments" 上，而不是死在镜像上。
    # 在这里接受并回显，理由与 `--tier` 相同：PASS 那一行应当说清通过的是什么。
    parser.add_argument("--chain", default=None,
                        help="the chain this image runs; printed in the verdict")
    # Counting is an **observation added to the same image**, not a second way to build it: the
    # pass/fail verdict stays the exit code, and the count is printed beside it. `-d exec
    # -singlestep` makes qemu log one line per executed instruction, so the trace file has to be
    # unique per run -- a fixed path let two concurrent sessions append to one file once, and the
    # counts jumped between 306,761 and 2,029,916 (gaps G-509).
    #
    # 计数是**加在同一个镜像上的观测量**，不是第二种构建方式：判定仍是退出码，计数印在它旁边。
    # `-d exec -singlestep` 让 qemu 每条执行的指令写一行，所以 trace 文件必须每次唯一——固定路径
    # 曾经让两个并发会话写进同一个文件，指令数在 306,761 与 2,029,916 之间跳（gaps G-509）。
    parser.add_argument("--count-instructions", action="store_true",
                        help="also run twice with -d exec -singlestep and print the instruction "
                             "count; refuses to report a count that is not reproducible")
    args = parser.parse_args()

    board = load_board(args.board)
    image = Path(args.image)
    if not image.is_file():
        raise SystemExit(f"run_kat: image not found: {image}")

    label = args.label or board["id"]
    argv = qemu_argv(board, str(image), args.qemu_arg)
    if args.verbose:
        print(f"[run_kat] {label}: {' '.join(argv)}", flush=True)
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=board.get("timeout_s", 20))
    except subprocess.TimeoutExpired:
        print(f"[run_kat] FAIL {label}: timeout after {board.get('timeout_s', 20)} s", file=sys.stderr)
        return 1
    if done.returncode == 0:
        what = f" {args.chain}" if args.chain else ""
        print(f"[run_kat] PASS {label}{what}")
        if args.count_instructions:
            return count_instructions(board, str(image), label, args)
        return 0
    print(f"[run_kat] FAIL {label}: qemu exit {done.returncode}", file=sys.stderr)
    for stream, text in (("stdout", done.stdout), ("stderr", done.stderr)):
        tail = "\n".join(text.strip().splitlines()[-5:])
        if tail:
            print(f"[run_kat] {stream} tail:\n{tail}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
