#!/usr/bin/env bash
# The heavy checks, run **here** instead of in CI.
#
# `toolchains.json:heavy_checks` declares each one, `toolchain_gate` T5 keeps the declaration
# located and `ci_policy` Y5 keeps the online workflows and `ci.sh` out of them: the project-gates
# job has no Conan cache, no house cross toolchain and no qemu, so running these there would be red
# for reasons that have nothing to do with the tree. The consequence -- and the reason this file
# exists -- is that a heavy check nothing runs is the same disease as a gate nobody runs. On
# 2026-12-10 a genuine wrap in the int8 requantisation lived for a day in `main` because the k3
# parity chain had no caller (gaps G-636).
#
# So: one entry point, on the machine that owns the toolchains, that the owner runs before a
# release and that **cannot pass quietly**. Two rules follow from that and are enforced below:
#
#   1. Ask the runner whether it can run here (`run_kat.py --available`) and stop with its reason
#      when it cannot. A leg that prints "skipped" and exits 0 on a machine without a toolchain is
#      a leg nobody has run.
#   2. Exit non-zero the moment one leg fails, and say which.
#
# 重活在这里跑，不在 CI 里跑。
#
# `toolchains.json:heavy_checks` 一一声明它们，`toolchain_gate` T5 让声明有归属，`ci_policy` Y5
# 让在线工作流与 `ci.sh` 远离它们：工程门禁那个作业里没有 Conan 缓存、没有本仓交叉工具链、也没
# 有 qemu，在那里跑只会因为与代码无关的原因变红。**代价**——也是本文件存在的理由——是「没人跑的
# 重活」与「没人跑的门禁」是同一种病：2026-12-10，int8 再量化里一处真的回绕在主干上活了一天，
# 因为 k3 一致性链没有任何调用者（gaps G-636）。
#
# 所以：一个入口，在拥有工具链的机器上，发版前由业主跑，而且**不允许悄悄通过**。下面守住两条：
#
#   1. 先问运行器「这里跑得动吗」（`run_kat.py --available`），跑不动就带着它给的理由停下。
#      一台没有工具链的机器打印一句"跳过"然后退出 0，就是一条谁也没跑过的腿。
#   2. 任何一条腿红了就立刻非零退出，并点名是哪一条。
#
# Usage / 用法:
#   bash .github/project/qa/heavy.sh            # every leg this file knows
#   bash .github/project/qa/heavy.sh k3         # just one leg
#   bash .github/project/qa/heavy.sh --list     # name them and stop

set -u

cd "$(dirname "$0")/../../.." || exit 3

RUN_KAT="python3 .github/project/qa/kat/run_kat.py"
# The Linux legs are the two the project actually ships for (`aarch64-linux`, `armv7hf-linux`) and
# they are the ones the parity chain can run on any box with the Conan toolchain and qemu-user.
# The Cortex-M and RISC-V boards are separate legs with their own declarations; adding one here is
# one line, and it belongs here rather than in a second script.
#
# 这两条 Linux 腿是本工程真正出货的腿，也是任何一台有 Conan 工具链与 qemu-user 的机器都能跑的一
# 致性腿。Cortex-M 与 RISC-V 板型是各自声明的另外几条腿；要加就加一行，而且该加在这里，不是第二
# 个脚本里。
LEG_NAMES="tier-parity"

leg_tier_parity() {
    # The probe first: it is the runner's own answer to "can this here", so this file does not
    # repeat the toolchain glob and cannot drift from it.
    #
    # 先探测：那是运行器自己对"这里跑得动吗"的回答，所以本文件重复不了一份会漂走的工具链 glob。
    if ! ${RUN_KAT} --chain k3 --tier arm_neon --boards aarch64-linux armv7hf-linux --available; then
        echo "[heavy] SKIP tier-parity: the toolchains or qemu this leg needs are not here" >&2
        echo "[heavy]            (the probe above says which one; nothing was measured)" >&2
        return 3
    fi
    ${RUN_KAT} --chain k3 --tier arm_neon --boards aarch64-linux armv7hf-linux
}

case "${1:-}" in
    --list)
        for name in ${LEG_NAMES}; do echo "${name}"; done
        exit 0
        ;;
esac

selected="${1:-}"
status=0
for name in ${LEG_NAMES}; do
    if [ -n "${selected}" ] && [ "${selected}" != "${name}" ]; then
        continue
    fi
    echo "--- heavy/${name}"
    case "${name}" in
        tier-parity)
            leg_tier_parity
            rc=$?
            ;;
        *)
            echo "[heavy] ${name}: no leg is wired for this name" >&2
            rc=3
            ;;
    esac
    if [ ${rc} -ne 0 ]; then
        echo "[heavy] FAIL ${name} (rc=${rc})" >&2
        status=${rc}
        break
    fi
    echo "[heavy] PASS ${name}"
done

if [ -n "${selected}" ] && [ "${selected}" != "tier-parity" ]; then
    echo "[heavy] unknown leg '${selected}'; known: ${LEG_NAMES}" >&2
    status=3
fi

exit ${status}
