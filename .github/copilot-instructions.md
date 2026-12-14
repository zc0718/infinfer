# infinfer — agent 工作须知

- 先读 `workspace/KICKOFF.md`，再读 `workspace/PLAN-2026-11-25.md` §2（不变量）与 §8（执行规约）。
- 每个任务完成前必须跑**与 CI 相同的两条命令**，都绿才算完：
  - `PATH=$HOME/.venvs/foc-tools/bin:$PATH python3 .github/misc/gates.py all`（format / tidy / guard，模板拥有）
  - `bash .github/project/ci.sh`（41 道项目门禁 + **每道门禁自己的 `--selftest`** + 生成文档面；这正是 CI 的 project-gates job 跑的那份脚本）
  外加：新门禁能演示变红 + `gaps.md` 增行。
  两条都要跑的理由：2026-12-14 之前本地只跑第一条，于是 `gates all` 绿而 CI 红。当时往 `gates.py`（**模板文件**）里加了一个 `selftest` 子命令想补上这一半，结果 `scaffold_gate` 记了一笔未申报的分叉——把"本地尺子"直接换成"CI 的尺子"之后，这类分歧没有了来源。
- 硬禁止：`include/` 下出现架构头或厂商头；kernel 签名出现 shape/stride；用 `#define` 裁剪算子；新增顶层目录。
