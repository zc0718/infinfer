#!/usr/bin/env python3
"""Run one KAT image on one *vendor board* model, driven through Renode.

The QEMU runner answers "does this code compute the same thing on that ISA?" on a
generic machine. This one answers a different question: **does the same image run
on a board somebody can buy** -- with that board's flash base, RAM size, clock
tree and peripherals -- and does it still agree with the baked expectation? That
is the half of board evidence a generic machine model cannot give, and it is the
reason the track exists at all.

What it does not answer, and must never be read as answering: throughput. Renode
is not cycle accurate. A number produced here is a count of instructions or a
virtual duration, not a time on silicon (plan page 5.2 uses exactly that, and the
claim ladder keeps it at level 3 -- `claim_gate.py` C10 refuses a performance
number below level 5).

Two verdict channels, both measured on this tree:

  arm    semihosting `bkpt 0xAB` SYS_EXIT, the same protocol `kat_driver.c`
         already uses for QEMU. Renode reports it as
         `cpu.semihosting: Program exited with reason N(0xN)` -- but only when
         the platform registers `CPU.SemihostingHandler`; without it Renode
         prints `Semihosting handler is not registered; R0=0x18 R1=0x7` and
         keeps running, so a KAT looks hung instead of failed. Every platform
         description in ./platforms/ adds that one line and nothing else.
  riscv  the SiFive test finisher word at 0x100000. Renode has no such device, so
         the platform maps a page there and the value is read back over the
         monitor -- an exact number instead of a log line to be interpreted.

The monitor is driven over telnet because command output has to be *read*: in
`--plain -e` mode Renode discards it, and `echo` never reaches stdout (both
measured). `emulation RunFor` is used without `start`, because `start` followed by
RunFor is rejected with "this action is not available when emulation is already
started".

Exit codes: 0 = the program exited 0 on the board model; 1 = failed, timed out, or
the tool is missing (never a silent pass).
"""

import argparse
import json
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
QA = HERE.parent
BOARDS = QA / "boards"
PLATFORMS = HERE / "platforms"

EXIT_RE = re.compile(r"Program exited with reason (\d+)\(0x([0-9a-fA-F]+)\)")
# `kat_driver.c` uses SYS_EXIT_EXTENDED (0x20): a two-word block whose reason is
# ADP_Stopped_ApplicationExit and whose subcode carries the verdict. Renode prints that form
# differently from a plain SYS_EXIT -- `reason ADP_Stopped_ApplicationExit(0x20026) and return
# code N` -- so both shapes are matched and the number that reaches the caller is the code in
# both cases. Measured: k0 on the F407 model reports the second form with return code 0, while
# a hand-written SYS_EXIT probe reports the first with reason 7.
#
# `kat_driver.c` 用的是 SYS_EXIT_EXTENDED（0x20）：两字块，reason 是
# ADP_Stopped_ApplicationExit、subcode 携带判定。Renode 对这种形态的打印与朴素 SYS_EXIT 不同
# ——`reason ADP_Stopped_ApplicationExit(0x20026) and return code N`——所以两种形态都匹配，交给
# 调用方的在两种情况下都是判定码。实测：k0 在 F407 模型上报第二种、return code 0，而手写的
# SYS_EXIT 探针报第一种、reason 7。
EXIT_LONG_RE = re.compile(r"Program exited with reason \S+\(0x[0-9a-fA-F]+\) and return code (\d+)")
FINISHER_MAGIC = 0x5555


def semihost_exit(text):
    """The last exit code Renode reported, in either printing form, or None."""
    codes = EXIT_RE.findall(text)
    if codes:
        return int(codes[-1][0])
    long_form = EXIT_LONG_RE.findall(text)
    if long_form:
        return int(long_form[-1])
    return None


def load_board(name):
    path = BOARDS / f"{name}.json"
    if not path.is_file():
        raise SystemExit(f"run_kat(renode): unknown board '{name}' (no {path})")
    return json.loads(path.read_text(encoding="utf-8"))


def find_renode():
    """The launcher, in the order a developer would expect it.

    `RENODE_BIN` wins so a CI or a second install can be pointed at explicitly;
    then the portable cache this repository's audit already used; then whatever
    is on PATH. A missing tool raises rather than skipping -- a board that was
    asked for explicitly and did not run is a failure, not a pass.

    `RENODE_BIN` 优先（CI 或第二份安装可以显式指向）；其次是本仓审计用过的那份
    portable 缓存；最后才是 PATH。工具缺失时**抛错而不是跳过**——显式点名的板型没跑
    就是失败，不是通过。
    """
    explicit = os.environ.get("RENODE_BIN")
    if explicit:
        if not pathlib.Path(explicit).is_file():
            raise SystemExit(f"run_kat(renode): RENODE_BIN={explicit} does not exist")
        return explicit
    cache = pathlib.Path.home() / ".cache/renode"
    if cache.is_dir():
        found = sorted(cache.glob("renode_*/renode"))
        if found:
            return str(found[-1])
    for candidate in ("renode",):
        path = shutil.which(candidate)
        if path:
            return str(path)
        local = pathlib.Path("/usr/local/bin") / candidate
        if local.is_file():
            return str(local)
    raise SystemExit(
        "run_kat(renode): no Renode launcher found (set RENODE_BIN, or unpack a portable "
        "release into ~/.cache/renode/). The kat-renode track is local-only on purpose."
    )


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Monitor:
    """A tiny telnet client for Renode's monitor, with prompt-based waiting."""

    def __init__(self, port, machine, timeout=30.0):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            try:
                self.sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                break
            except OSError as exc:  # the monitor is not listening yet
                last = exc
                time.sleep(0.2)
        else:
            raise RuntimeError(f"run_kat(renode): monitor never came up on port {port} ({last})")
        self.sock.settimeout(5.0)
        self.machine = machine
        self._drain()

    def _drain(self):
        out = ""
        try:
            while True:
                chunk = self.sock.recv(65536)
                if not chunk:
                    break
                out += chunk.decode("utf-8", "replace")
        except socket.timeout:
            pass
        return out

    def read_until_prompt(self, timeout=30.0):
        """Read until the `(machine)` prompt appears; the banner prompt differs, so match both."""
        deadline = time.time() + timeout
        out = ""
        while time.time() < deadline:
            self.sock.settimeout(0.5)
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                break
            out += chunk.decode("utf-8", "replace")
            if out.rstrip().endswith(")") and f"({self.machine})" in out:
                break
        return out

    def cmd(self, text, timeout=30.0):
        self.sock.sendall((text + "\n").encode())
        return self.read_until_prompt(timeout)

    def close(self):
        try:
            self.sock.sendall(b"quit\n")
            self.sock.close()
        except OSError:
            pass


def run(board, image, label, verbose=False):
    platform = PLATFORMS / f"{board['platform']}.repl"
    if not platform.is_file():
        raise SystemExit(f"run_kat(renode): missing platform description {platform}")
    launcher = find_renode()
    port = free_port()
    machine = "kat"
    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    argv = [launcher, "--disable-xwt", "--plain", "-P", str(port)]
    if verbose:
        print(f"[run_kat:renode] {label}: {' '.join(argv)} (platform {platform.name})", flush=True)
    process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, text=True)

    verdict = None
    detail = ""
    try:
        monitor = Monitor(port, machine)
        monitor.cmd('mach create "%s"' % machine)
        out = monitor.cmd(f"machine LoadPlatformDescription @{platform}")
        if "There was an error" in out:
            raise RuntimeError(f"platform description rejected: {out.strip()}")
        out = monitor.cmd(f"sysbus LoadELF @{image}")
        if "There was an error" in out:
            raise RuntimeError(f"image rejected: {out.strip()}")
        timeout_s = board.get("timeout_s", 120)
        out = monitor.cmd('emulation RunFor "00:00:02"', timeout=timeout_s)
        if "There was an error" in out:
            raise RuntimeError(f"emulation failed: {out.strip()}")

        if board.get("exit") == "finisher":
            address = board.get("finisher", "0x100000")
            out = monitor.cmd(f"sysbus ReadDoubleWord {address}")
            words = re.findall(r"0x([0-9a-fA-F]{8})", out)
            if not words:
                raise RuntimeError(f"no value read back from {address}: {out.strip()}")
            value = int(words[-1], 16)
            if (value & 0xFFFF) != FINISHER_MAGIC:
                raise RuntimeError(
                    f"finisher word at {address} is 0x{value:08x}, magic 0x{FINISHER_MAGIC:04x} "
                    f"absent -- the program never reached kat_exit"
                )
            verdict = value >> 16
            detail = f"finisher 0x{value:08x}"
        else:
            # The exit line goes to Renode's log, which is block-buffered when it is not a
            # terminal: reading the file the instant RunFor returns can be a beat too early
            # (measured -- the same run shows the line a moment later). So poll to a deadline
            # instead of reading once; a program that really never exited still fails, it just
            # fails after the wait rather than on a race.
            #
            # 退出行写进 Renode 的日志，而日志在非终端下是块缓冲的：RunFor 一返回就读文件可能早
            # 了一拍（实测：同一次运行稍后才出现该行）。所以按截止时间轮询而不是只读一次；真的
            # 没跑到的程序仍然失败，只是失败在等待之后，而不是失败在一场竞态上。
            deadline = time.time() + min(30, board.get("timeout_s", 120))
            verdict = None
            while time.time() < deadline:
                text = pathlib.Path(log.name).read_text(encoding="utf-8", errors="replace")
                verdict = semihost_exit(text)
                if verdict is not None:
                    break
                time.sleep(0.2)
            if verdict is None:
                text = pathlib.Path(log.name).read_text(encoding="utf-8", errors="replace")
                hint = ""
                if "Semihosting handler is not registered" in text:
                    hint = (" -- the platform description does not register "
                            "CPU.SemihostingHandler, so there is no referee")
                raise RuntimeError(f"no semihosting exit in the log{hint}")
            detail = f"semihosting exit {verdict}"
        monitor.close()
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        log.close()

    if verdict == 0:
        print(f"[run_kat:renode] PASS {label} ({detail}, {board.get('vendor_board', '?')})")
        return 0
    print(f"[run_kat:renode] FAIL {label}: {detail}, board {board.get('vendor_board', '?')}",
          file=sys.stderr)
    tail = "\n".join(
        pathlib.Path(log.name).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-8:]
    )
    if tail:
        print(f"[run_kat:renode] log tail:\n{tail}", file=sys.stderr)
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("board", help="board profile name (file stem in ../boards)")
    parser.add_argument("image", help="path to the ELF image")
    parser.add_argument("label", nargs="?", default=None, help="display name for the run")
    parser.add_argument("--tier", default=None, help="kernel tier this image compares (k3)")
    parser.add_argument("--chain", default=None,
                        help="chain id, so a board can declare which chains its RAM holds")
    parser.add_argument("--qemu-arg", action="append", default=[], metavar="ARG",
                        help="accepted for interface parity with the QEMU runner and ignored: "
                             "a Renode board declares its ISA in the platform description")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    board = load_board(args.board)
    if board.get("backend") != "renode":
        raise SystemExit(f"run_kat(renode): board '{args.board}' is not a renode profile")
    allowed = board.get("chains")
    if allowed is not None and args.chain and args.chain not in allowed:
        # A board can be too small for a chain. Saying so is a fact about the part; running it
        # anyway produces a linker error that reads like a defect in the chain. The `chains`
        # field is that fact, and this is where it is enforced rather than remembered.
        #
        # 板子可能装不下某条链。说出来是关于器件的事实；照跑只会得到一个看起来像链有缺陷的链接
        # 错误。`chains` 字段就是这条事实，这里负责执行它，而不是靠人记。
        print(f"[run_kat:renode] SKIP {args.label or board['id']}: {args.chain} not declared "
              f"for this board ({board.get('chains_why', 'no reason recorded')})")
        return 0
    image = pathlib.Path(args.image)
    if not image.is_file():
        raise SystemExit(f"run_kat(renode): image not found: {image}")

    label = args.label or board["id"]
    try:
        return run(board, image, label, args.verbose)
    except RuntimeError as exc:
        print(f"[run_kat:renode] FAIL {label}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
