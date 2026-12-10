---
name: het-preflight
description: 'Pre-release gate for this template (quality, tests/coverage, docs, audit, version). Use when: pre-release check / release gate / can we release / run before release. 发版前检查门：质量、测试覆盖率、文档、审计、版本号全流程门禁。'
license: Apache-2.0
argument-hint: "Target version (optional) / 目标版本（可选）"
user-invocable: true
---

# N7 · het-preflight — Pre-Release Gate（发版前检查门）

> For developers: fixed gate before `(:package:):` release — all green, then release. 发版前把门禁逐项过一遍，全绿才发。

## Gate Checklist（门禁清单，按顺序执行）

| # | Check（检查） | How（执行方式） | Pass（通过标准） |
|---|------|------|------|
| 1 | Code quality | local clang-tidy + clang-format (see `het-quality` S4) | no warning (WarningsAsErrors) |
| 2 | Tests + coverage | `conan create . -s build_type=Debug` (with `activate_code_coverage`) | all pass; every `[coverage] …` line is `ok` against `metadata.coverage.floors.<RUNNER_OS>` |
| 2b | **Heavy checks**（本机重活：一致性链 / 上板 / 指令计数） | `bash .github/project/qa/heavy.sh`（`--list` 看全部腿；清单的唯一来源是 `toolchains.json:heavy_checks`） | **rc=0**。**rc=3 是「这台机器没有那条腿」**（缺交叉工具链 / qemu / CMSIS-NN 源码），必须**照实写出缺什么**，不许当成通过——`ci.sh` 与在线工作流被 Y5 禁止跑这些，所以发版前是它们唯一的执行时机 |
| 3 | Docs | `python ./docs/build.py` | no error, en/zh pages |
| 4 | Audit | `het-audit` (N6) | no blocking issues |
| 5 | Version | confirm semantic-release will bump as expected (feat→minor/fix→patch/BREAKING→major) | matches plan |
| 6 | metadata switches | `workflow_triggers.release=true` (the switch is permission; the release gitmoji is intent) | ready |

## After the Gate（门禁通过后）

1. Commit with proper prefixes (see `het-commit` N5); for release add the release gitmoji. 规范提交 + 带发布 emoji。
2. Hand over to `het-release` (S2): semantic-release generates CHANGELOG.md, rewrites metadata version, tags and releases. 交给 S2。

## Quick Script（本地快速跑一遍）

```bash
# 1) quality（门禁实现只有一份：.github/misc/gates.py）
python3 .github/misc/gates.py all
# 2) board contract + template-name leakage
python3 .github/misc/gates.py board
python3 .github/misc/gates.py neutral
# 2) tests + coverage
conan create . -s build_type=Debug --build=missing
# 2b) heavy checks (rc=3 = this machine lacks the leg; say which, never treat as pass)
bash .github/project/qa/heavy.sh
# 3) docs
python ./docs/build.py
# 4) audit → het-audit (N6)
```

> Shell note: `gates.py` and `conan` are cross-platform (`python` is `python3` on Linux); the docs chain needs
> Doxygen/Sphinx. On Windows run it in WSL, Git Bash or the `.devcontainer/`. 门禁与 conan 跨平台；文档链需要工具链。

## Failure Handling（失败处理）

- Any red check → route to its skill (quality/build/docs/audit), fix, re-run this gate. 定位到对应技能修复后重跑。
- Version not as expected → check recent commit prefixes. 检查最近提交前缀。

