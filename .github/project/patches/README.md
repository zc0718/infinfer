# `scaffold-forks.patch` —— 给上游与本项目评审者的说明

> **Revision.** This document describes the patch as of `md5=7164bb1c…`, which answers **fourteen**
> rounds of upstream review. **Round 14 (`md5=7164bb1c…`, 2026-12-18).** The coverage reconcile script
> now counts only translation-unit suffixes (`.c`, `.cpp`, `.cc`, `.cxx`): LLVM coverage reports
> header/`.inc` paths under `src/` on macOS while gcov does not, so two correct legs failed on a
> spurious unit-set difference. No new fork; tolerance_budget stays 9. Round 5 settled `libm` as a platform default and derived the component
> edges from `metadata.json`; **round 6** (`07aaa0a4…`, then `46f94928…` after round 7) is a correctness pass over that work and it
> changed four things: the orchestrator step now **falls back** to the template's own check when a
> project ships no gate (N14 -- the previous hunk pointed unconditionally at a project-owned file,
> which would have turned every upstream consumer's CI red); the edge derivation asks `TYPE` before
> `LENGTH`, so a scalar value is skipped instead of aborting configure, and the recipe now refuses a
> scalar outright so one key has one shape (N16); the CMake variables lost this project's `INFR_`
> prefix for the template's `HET_` (N17); and the platform claim about `libm` was **too strong** and
> is corrected (N18) together with a self-contradicting budget paragraph (N19). N15 stays a
> documentation obligation, not a code change: the workflow now reads a repository variable, which
> upstream must define. Round 5 had also withdrawn the `tolerance_budget` raise -- the budget went
> back to **8**. Round 4 rewrote the `CMakeLists.txt` hunk; rounds 1-3 are in §8.1/§8.4/§8.5.
> **Round 13 (`md5=d62879ee…`, 2026-12-18).** Re-derived after adding generic metadata-driven
> `default_build_profile`/`build_profiles` support to `conanfile.py`, `CMakeLists.txt` and
> `metadata.schema.json` (profile option, extends/hash, `HET_BUILD_PROFILE_*`/defines/CMake flags
> and PUBLIC target definitions), and after the target-profile / host-compiler guard in
> `conanfile.py` (a profile referencing a board/toolchain must not be compiled by x86_64 host).
> All three files were already tolerated; `tolerance_budget` stays **9** and no new path was added.
> **Round 12 (`md5=d312ba6b…`, 2026-12-11).** The patch was **re-derived** from `v0.3.11` file by
> file (`diff -u` upstream vs tree for every tolerated path) instead of hand-edited, so every hunk's
> line numbers moved; that is the only reason this revision exists. Two decisions rode along.
> **One: the rule stopped naming this project's package.** The `CMakeLists.txt` hunk used to install
> `api/infinfer_import` by name; it now installs **every `*.py` under `api/`** beside the module when
> `enable_python_bindings` is on, keeping the relative directory. A template cannot carry a
> downstream's package name, and a companion package that ships without its `.py` half is a module
> the caller cannot use. **Two: no new tolerance.** A pending attempt had added
> `test_package/CMakeLists.txt` as a tenth tolerated path (raising `tolerance_budget` 9 → 10) to put
> one directory on the python consumer's `PYTHONPATH`; that line now lives in
> `test_package/test/python/test_python_bindings.py`, which the template does not own, so the entry
> is gone and the budget stays **9**.
>
> **Round 8 (withdrawn text kept for the record, `md5=f40e3cf9…`)** added one hunk and raised the
> budget **8 → 9**, and the two facts were one decision: the Security job's ETL header install
> indexed `[0]` of the requirements it filtered, so a project whose `conandata.yml` names no `etl/`
> requirement died on `IndexError` **before any gate ran** — measured: that leg failed in setup on
> every push that triggered it. The template ships its sample libraries as optional, so this is a
> template defect, not a private fact: the toolchain step directly above already installs only what
> its mapping names, and the new hunk makes this step as tolerant as that one (§3.8). The round-5
> raise was withdrawn because it bought room for *this project's* facts in a template file; this one
> buys a fix any consumer needs, and it is the only way in: the file is hash-pinned and cannot be
> edited without a declared fork.
>
> **Round 9 (2026-12-08, `md5=57e38dcc…`)** is a review-response pass with **no new fork and no
> budget change**, and it fixes four things the round-8 patch had wrong. **N24**: the branch-coverage
> hunk told `genhtml` nothing on lcov 2.x on the claim that "2.x reads the records by default" — it
> does not: `/etc/lcovrc` ships `branch_coverage = 0`, so the renderer read the records and drew
> none. Reproduced on 2.0-1 (the apt version on `ubuntu-latest`): the same tracefile renders
> `lines/functions` alone without the flag and `branches=4 hit=1` with it. The renderer now returns
> the collector's flags, with the reason written down (§3.2(e)). **N25**: the branch-coverage hunks
> had **no documentation at all** — §3.2 now explains why all four stages need the switch, why the
> two majors spell it differently, what breaks silently at each stage, and what changes for an
> adopter (the `branches` field stops being `0/0`); §3.2's hunk count is corrected to 5 and the item
> joins the adoption list in §6. **N23** (carried from round 8): §3.7 described the
> `ci-orchestrator.yml` hunk as "1 line" when it has always been an 11-line `if/then/else`
> fallback — corrected. **N26**: §3.3's budget sentence still read as present tense "8, exhausted"
> while §1/§2/§7 and `scaffold.json` say 9 — corrected in place. The reviewer's P3 (guard a missing
> `requirements:` key) is **not applied, on purpose**, and §3.8 says why: a Conan-managed
> `conandata.yml` always carries that key, and the sibling step above runs first and would fail on
> the same shape, so a lone guard would buy nothing while making two adjacent steps disagree about
> the same file — the very defect §3.8 exists to fix.
>
> **Round 10 (2026-12-08, `md5=aae192fe…`)** is a two-item response and closes the round-9
> thread. **N27**: round 9's N23–N26 had no §8.x disposition table, so §8.8 and §8.9 now carry
> them — the information was never missing, only the structure. **P3, reversed**: round 9 declined
> the `d['requirements']` guard because guarding only the ETL step would leave two adjacent steps
> disagreeing about the same file; round 10 applied it to **both** (`Install toolchain` and `Install
> ETL headers`), which is what makes the guard reachable instead of dead code — reprising the §3.8
> argument in the other direction. No new fork, no budget change, and the nine files still
> reverse-apply to the pinned upstream bytes.
>
> **Round 10 on CI (2026-12-08, `md5=35b6c4ac…`)** is the first run in which the macOS leg reached
> the coverage step, and it found the **other half** of N24. Turning branch *reading* on also turns
> on the validation of what is read, and the tracefile arriving at `genhtml` was merged under the
> collector's tolerance `inconsistent` -- so the same record the collector was told to warn about
> became a hard error in the renderer: `ERROR: (corrupt) unable to read trace file …: (inconsistent)
> "graph_exec.cpp":65: line is not hit but at least one branch on line has been evaluated`, exit 1,
> and the whole `test()` method failed over one artefact's annotation. The renderer now inherits the
> collector's tolerance (`_genhtml_ignore_errors`) instead of the two disagreeing about the same
> bytes (§3.2(f)). The condition itself is not ours to fix -- a line can carry branch regions while
> its line count is 0 when its body is instantiated per translation unit -- and dropping the
> tolerance from the *collector* to match the renderer would fail on data this recipe has read for
> its whole life. No new fork, no budget change, nine files still reverse-apply to the pinned bytes;
>
> **Round 11 (2026-12-08, `md5=b20acd8f…`)** answers the review's question about `-lm` and it
> **reverses round 5**. Round 5 made `m` a platform default and wrote it into two template files;
> round 11 separates the two facts that version had merged -- "Unix keeps libm out of the C runtime"
> is a *platform* fact, "this library needs libm" is a *project* fact -- and the template may know
> only the first. The mechanism (`metadata.json:system_libs.<component>.<selector>` with the
> selectors `all|unix|linux|macos|windows|baremetal`, three readers, absent means none) now lives in
> the template, the declaration `{"c": {"unix": ["m"]}}` lives in **this project's** `metadata.json`,
> and both template files lost their hardcoded `m`. The one behaviour change is Android, where the
> two carriers used to disagree (CMake added `m`, the recipe did not) and now both do. Evidence is a
> new gate, `syslibs_gate.py`: the shipped collection block is sliced out of `CMakeLists.txt` and the
> shipped recipe helpers are extracted from `conanfile.py`, then run in a **pure C** link pair --
> without the declaration `undefined reference to tanhf`, with it `-lm` on the link line -- because
> the template's own `c_api_validation` hook forces the C++ driver, where libstdc++ supplies libm and
> the probe would prove nothing (§3.1(e), §3.3, §3.4(c)). Round 11 also reclassifies two things as
> fork-only rather than adoption candidates (§6) and corrects the lcov 1.x explanation in §3.2(f).
>
> **English abstract.** This repository is built on the `fcpp` library template (v0.3.11). A
> handful of files belong to the template rather than to this library, and we had to change nine of
> them. Instead of scattering those edits across the working tree, every one of them is collected
> in the single patch next to this file, and each tolerated file is registered in
> `../scaffold.json` with a reason and an exit condition. This document explains **what each hunk
> does, why it exists, what breaks without it, and how to verify the claim** — so that a reviewer
> who cannot read a unified diff as prose can still review it. The patch is bilingual in its
> comments; this file is the narrative around them. Nothing here is generated prose: every
> "measured" line below is a number or a filename that came out of an actual run.

本文写给两类读者：

- **上游 `fcpp` 的维护者**：判断这些改动里哪些应该被模板直接吸收（第 6 节给了建议顺序）。
- **本项目的评审者**：理解每个 hunk 的动机、代价和验证方式，而不是只看到"文件不一样了"。

---

## 1. 为什么是"一个 patch"，而不是散落的改动

这个仓库从模板分叉而来。分叉之后有两个真实需求同时存在：

1. **上游升级要能动**：模板发新版本时，我们要能回答"我们额外改了什么"，并且把这些改动
   重新落回去。
2. **差异要可评审**：差异如果散在工作区里，评审者看到的就是"某一天这些文件不在原位了"，
   而不是"为什么改、改了多大、怎么撤销"。

所以约定是：**脚手架面上的一切改动，必须能被 `patches/scaffold-forks.patch` 一个文件完整描述**，
且每个被容忍的文件在 `scaffold.json:tolerated` 里有一条登记（`why` 说明理由，`exit` 说明
什么条件下这条登记可以删掉）。当前预算 `tolerance_budget = 9`，已用 9 条——**预算满不是问题，
预算悄悄变大才是**，所以它是一条门禁（G4）。第 5 轮曾一度把它抬到 9，同日又**退回 8**：
本轮没有新增分叉（只改写了已有的 `CMakeLists.txt` 分叉、补齐了两条一直没被描述的 workflow），
而多出来的那一格恰好是让“把本项目的事实写进模板文件”变得无代价的那一格——见 §3.1(e) 的更正。

## 2. 哪些文件属于"脚手架面"

`../scaffold-paths.txt` 用 glob 定义模板自己拥有的面。可以粗分为：

| 归属 | 例子 | 改了要不要进 patch |
| --- | --- | --- |
| 模板面（脚手架） | `conanfile.py`、`CMakeLists.txt`、`test_package/conanfile.py`、`metadata.schema.json`、`Codegen-Starter.txt`、workflow | **要**，并且要登记 |
| 本库自有 | `include/`、`src/`、`api/`、`metadata.json`、`.github/project/**`、`.github/skills/**` | 不用 |

这条分界的意义：patch 里**只**出现模板文件，所以它的体积代表"我们对模板做了什么"，而不是
"这个库有多大"。本文第 5 节列出的东西是刻意**不**在 patch 里的。

### 一条自查规则：模板面上不许出现本项目的事实（第 5 轮加）

判据只有一句：**把每个 hunk 原样搬到另一个项目，它是否依然成立。** 不成立就说明那条 hunk 里
混进了私域事实。机械自查（在仓库根目录跑）：

```bash
grep -nE '^\+.*(cmsis|xnnpack|infinfer|HeT|hetai|libinfinfer|INFR_|\.github/project/|20[0-9][0-9]-[0-9][0-9]-[0-9][0-9])' \
  .github/project/patches/scaffold-forks.patch \
  | grep -vE '\.github/project/scaffold_gate\.py'
```

第二条 `grep -v` 是**唯一允许的例外**，由一个第 7 轮复审发现：把 `.github/project/` 加进模式之后，
`ci-orchestrator.yml` 里那个回退探针 `[ -f .github/project/scaffold_gate.py ]` 会被自己命中。那两行
**不是私域事实而是通用接入点**（任何项目都可以自带门禁），所以按名字过滤掉；过滤表**只能增加
这两行的名字**——如果哪一天需要再过滤别的东西，那就是一条新的私域泄漏，不是例外。

第 5 轮用它抓到三处，已逐个改掉：

| 位置 | 原来是 | 现在是 |
| --- | --- | --- |
| `conanfile.py:package_info()` | `system_libs = ["m"]` + 八行讲本项目 `exp{/}tanh` 的注释 | **平台默认**（Unix 的 `libm` 惯例），项目一个字都不用写；为什么不做成 metadata 键见 §3.1(e) |
| `test_package/conanfile.py` | ``conan remove "cmsis-nn/*"`` 与一个构建日期 | 占位符 ``conan remove "<the optional backend>/*"``，日期删掉 |
| `CMakeLists.txt` | 注释里写 `libinfinfer_c.a`、`infr_backend_fc_i8`、366 个测试 | 只说"C 归档排在 C++ 归档之前""只在加载时暴露" |

剩下唯一能命中的是 `.github/workflows/hetai-package-matrix.yml`——那个文件名**是模板自己的**，
不是本项目起的名字，改不动也不该改。（第 7 轮补充：模式里的 `.github/project/` 会命中
`ci-orchestrator.yml` 的回退探针，上面那条 `grep -v` 就是为此而加。）

## 3. 逐文件、逐事由说明

下面每条都按同一个格式写：**改了什么 → 为什么 → 不改会怎样 → 证据**。

### 3.1 `conanfile.py`（10 处）

#### (a) `_OPTIONAL_DEPS` + 由 metadata 生成的 `options` / `default_options`

- **改了什么**：新增模块级常量 `_OPTIONAL_DEPS = _metadata.get('optional_dependencies') or {}`；
  `options` 与 `default_options` 由这张表的 `option.name` / `option.default` 生成。
- **为什么**：一个"条件依赖"要同时回答两个问题——**什么时候要它**（开关）和**要它做什么**
  （链接目标、编译宏、来源）。模板原本把这两个问题拆在两个地方（`conandata.yml` 里无条件
  声明，`metadata.json` 里记开关），于是"关掉开关后依赖还在"这类不一致只能靠人盯。
  现在是**一条**记录：`metadata.json:optional_dependencies.<pkg>`。
- **不改会怎样**：新增一个可选后端时，用户必须同时改 `conandata.yml`、`conanfile.py`、
  `CMakeLists.txt`——三个人为步骤，三处都可能忘。这正是模板要消灭的那类决策。
- **证据**：关掉开关时，`conan graph info` 里**没有** `cmsis-nn` 节点；`-o "&:with_cmsis_nn=True"`
  时它出现并被链接。**读者只有一个**：`conanfile.py` 把一条记录变成需求、CMake 目标和宏
  （宏经 `CMakeToolchain.preprocessor_definitions` 注入）。测试包不再自己要求它——被测包的
  CMake 配置已经把目标带过来了（见 3.2）；`CMakeLists.txt` 完全不读这张表。

#### (b) `_optional_state()` / `_define_flags()` / `_validate_optional_options()`

- **改了什么**：前者把"这个包现在要不要"算成一件事，并在此包 `source: local` 时输出一条警告；
  后者把 `option.defines`（宏名→值）渲染成 `-DNAME=value`，空值渲染成裸 `-DNAME`。
- **为什么**：开关的判定必须**只有一处实现**。判断写第二遍，就会出现"打包时为真、测试时为假"
  这种只在某个配置下才现形的分叉。
- **生成出来的选项名要检查**：`_validate_optional_options()` 拒绝与 `shared`/`fPIC` 撞名，以及两个
  包用同一个开关名——`options.update()` 会静默覆盖前者、把后者合成一个。
- **不该怎么用它（一条实测教训）**：不要在 `requirements()` 里读 `self.dependencies`。
  Conan 的生成器依赖视图会被这次读取**清空**，表现是 `find_package(GTest)` 找不到
  `*Config.cmake`——一个和函数名毫无关系的错误。`_optional_state()` 因此**只读 metadata**，
  代码里有注释钉住这一点。

#### (c) `requirements()` / `_preparing_deps_links()` / `generate()` 三处按同一规则裁剪

- **改了什么**：依赖声明、CMake 链接行、编译宏三处，都用 `_optional_state()` 判断，开关关时
  一律不出现。
- **为什么**：漏掉任意一处，"关掉"就只是半关——最常见的是宏还在、库没了，编译通过但链接失败；
  或者库在、宏不在，代码走错分支却没有任何提示。
- **证据**：三腿实测——默认（无后端）/ 打开但有厂商包但无 float 路径 / 打开且带 float 路径，
  三种配置各自自洽。
- **作用域变了，要说出来**：`preprocessor_definitions` 生成的是 `add_compile_definitions`，因而
  作用于该工程**所有**目标（`_c`、`_cpp`、pybind 模块、测试），而上一版只给 `${LIB_NAME}_c` 加。
  这是想要的方向（C++ 侧看到同一个宏），但它确实是行为变化。同名的宏**值不同**则由配方拒绝
  （`_validate_optional_options`），不再靠字典顺序静默覆盖。

#### (d) `package_id()` 里对可选依赖显式 `full_package_mode()`

- **改了什么**：遍历 `optional_dependencies`，对图里存在的依赖调用
  `self.info.requires[name].full_package_mode()`。
- **为什么**：Conan 2 默认只把依赖的**版本**放进本包的 package id（minor 模式），所以依赖
  **换了构建配置**不会给我们发新 id。对可选后端这个沉默很贵：厂商的 `f32` 开关决定我们自己的
  翻译单元编进什么，旧 id 会让缓存产物永久代表旧配置。
- **不改会怎样**：打开厂商开关后拿回旧二进制，适配器静默地继续回答"未实现"，没有任何错误。
- **证据（实测）**：同一份 graph 里，厂商 id 随 `f32` 变化（`0f99…` → `8436…`），我们的 id
  **不变**（`c458…`）；加上这行之后变成 `edb8…` / `39b1…`，随配置分裂。

#### (e) `libm`：从“平台默认”改成 `system_libs` 通道（第 5 轮立、第 11 轮推翻重做）

- **事实**：`libm` 不是 Conan 包（`conan search m/*` 在 conancenter 上是 0 条），也不是任何厂商库
  的子模块；它是 **glibc 的数学库**——`/usr/lib/x86_64-linux-gnu/libm.so` 是 `libc6-dev` 装的
  ld script，`expf`/`tanhf` 在里面（`libc.so.6` 里只有 GLIBC_2.27 之后的转接项）。macOS 折进
  libSystem，Windows 折进 CRT——所以 `m` 只在 Unix 存在。
- **为什么必须有人说**：实测——一个只调 `tanhf`/`expf` 的静态归档，`cc main.c -lthat_archive`
  报 `undefined reference to tanhf`；加 `-lm` 才过。所以包不声明它，就不能被任何不恰好链了
  GTest（其 imported target 带 `-lm`）的工程链接。
- **四版改法，前三版都被否了**：
  1. `if self.settings.os != "Windows": system_libs = ["m"]` + 八行讲本项目 `exp/tanh` 的注释——
     **私域事实写进模板**。换一个不用数学库的项目就是多余声明，平台判断也留在配方里。
  2. `metadata.json: system_libs = {"c": {"Linux": ["m"]}}`——**人不可读**。`metadata.json` 是项目
     自己要改的文件，写 `m` 等于要求使用者知道链接器约定 + Conan 的 `settings.os` 词表；知道的
     人觉得多此一举，不知道的人根本写不出来。
  3. **第 5 轮：当作平台默认写进模板**（`if(UNIX AND NOT APPLE) … PUBLIC m)` + 配方里
     `system_libs = ["m"]`），理由是“Unix 把 libm 分出来是平台事实”。
  4. **第 11 轮：机制进模板，数据进项目**（现在）。第 3 版被推翻的理由是它混淆了两件事——
     “Unix 把 libm 分出去”是**平台事实**，“**这个库**要不要 libm”是**项目事实**；模板可以知道
     前者，不能替项目决定后者。它在两处上暴露：一个不调数学函数的项目白拿 `-lm`；一个需要
     `pthread`/`dl`/`ws2_32` 的项目**没有通道**，只能再去改模板。而且两个载体对 Android 的判断
     不一致（CMake 加、配方不加）。
- **现在的形状**（`metadata.json:system_libs`，顶层键，与 `dependencies` 平级）：

  ```json
  "system_libs": { "c": { "unix": ["m"] } }
  ```

  组件键 `c|cpp`、选择器 `all|unix|linux|macos|windows|baremetal`、值是**链接名**（`m`、
  `pthread`、`ws2_32`，不写 `-l`、不写路径）。**键不存在 = 不加任何系统库**，所以模板自己的
  `metadata.json` 一个字不改、`-lm` 的声明只在采用方的数据里。
- **三个读者、一份事实**：schema 查形状（未知组件/选择器/空名直接拒），`CMakeLists.txt` 收集后
  挂到 `_c`/`_cpp`（`PUBLIC`，因为它是声明到达树内构建与 `install(EXPORT)` 的唯一路径），配方在
  `package_info()` 里把同一批名字写进 `cpp_info.components[...].system_libs`（CMakeDeps 只读
  `cpp_info`、不读导出的 config）——**两个载体，一份数据**，取代了第 3 版那个“两处常量”。
- **选择器语义两边同义**：`unix` = 非 Apple 的 Unix（CMake `UNIX AND NOT APPLE`；Conan
  `Linux/FreeBSD/SunOS/Android`）。与第 3 版相比**唯一的行为变化是 Android**：以前 CMake 加、
  配方不加，现在两边都加（bionic 提供 libm，`-lm` 是无害的兼容写法）；一边加一边不加才是缺陷。
- **证据（新门禁 `syslibs_gate.py`，进 `ci.sh`）**：不是“跑一遍 conan create”，而是一对
  **纯 C** 链接——同一个调用 `tanhf` 的翻译单元，不声明时 `undefined reference to tanhf`（红），
  声明时链接行出现 `-lm` 且构建成功（绿）；块与配方方法都是**从出货文件里抽出来执行**的，不是
  另写一份。另查“模板两个文件里不许出现库名”与“项目的 `metadata.json` 必须是那条声明”。
  模板自带的 `c_api_validation.c` 钩子**不能**当证据：它强制 `LINKER_LANGUAGE CXX`，libstdc++
  会把 libm 传进去，于是声明是否生效它都能链接。
- **边界**：本通道只收“链接名”。需要完整路径/原始 flag 的项目用 CMake 自己的机制，不塞进来；
  `compile_options`/`link_options` 本轮不做，将来若做可复用同一套选择器，但先有真实需求再设计。

### 3.2 `test_package/conanfile.py`（6 处 hunk，6 条说明）

#### (a) `_slot_name()`：覆盖率的 `.gcda`/`.gcno` 按**对象目录**哈希分槽

- **改了什么**：模板按 basename 把每个 `.gcda`/`.gcno` 平铺进一个目录；现在按对象所在目录的
  哈希开子目录，两个文件仍成对同目录（gcov 的匹配前提）。
- **为什么**：**不同 tier 的同名源文件会互相覆盖**。本库有 `src/kernel/scalar/fc.c` 和
  `src/kernel/x86/fc.c`，平铺后总有一个从报告里消失，且没有任何诊断——覆盖率数字会安静地变低，
  而不是报错。
- **证据**：上游评审用真实 `gcc --coverage` + `lcov` 复现：平铺后 `SF:` 只剩一条，分槽后两条都在。

#### (b) 覆盖率收集循环改用 `_slot_name()`

即 (a) 的落地点，两行变四行。

#### (c) 测试包不再从 `conandata.yml` 重复要求可选依赖

`requirements()` 里那个 `for req in conandata["requirements"]` 循环把 **根** `conandata.yml` 的每一条
都加进测试包的图，其中就包括 `cmsis-nn/8.0.0`——一个默认开关为 `off` 的可选后端。于是**默认腿**
也需要一个它根本不用的包：缓存里没有那份额外配方的机器，`conan create` 在**依赖解析**阶段就失败，
连普通构建都做不了。这与上一节是同一条原则（一条需求只要一个主人），只是位置从链接行挪到了需求
列表。

- **为什么现在才发现**：自 2026-11-27 起 CI 的 Build 作业从未真正执行过（Project Gates 先红），
  而本地缓存里恰好一直有那份额外配方。2026-11-30 推送后 Build **第一次**跑起来，红在这条上。
- **本地复现**：`conan remove "cmsis-nn/*" --confirm` 之后 `conan create` 复现同一条
  `cmsis-nn/8.0.0 ... not resolved`。
- **验证**：清空后默认腿 `conan create -c user.het:run_tests=False` **通过**（此时 `cmsis-nn` 配方数
  为 0）；用 `package_sources.py` 放回本地配方后，开的那腿 **211/211**。

#### (d) 同一个 hunk 里：那段过滤按**同一个大小写规则**匹配

两侧都 `strip().lower()`，与配方里的 `_optional_state()` 逐字一致；`metadata.schema.json` 的
`optional_dependencies` 描述里也写下了这条规则。

- **为什么**：上一版只做了 `req.split("/")[0] in _optional`——**区分大小写**。配方在
  `_optional_state()` 里把两边都小写，所以 `ZZOPT` 与 `zzopt` 对配方是同一个包、对测试包是两个
  包。上游复审（N12）造了这个组合：默认腿重新回到 `not resolved`，(c) 的修复被同一个键的另一种
  写法原样绕开。
- **一个包只能有一种"同名"**：这条规则原本只活在 `_optional_state()` 里，是**隐含**的；把它写进
  schema 描述之后，"同名"有了唯一的说明位置，两个读取点都指向它。

#### (e) 分支覆盖率：四个环节都要同一个开关，包括**渲染器**（第 9 轮补的说明）

- **改了什么**：新增 `_lcov_major()` / `_lcov_branch_flags()` / `_genhtml_branch_flags()` 三个
  小函数，并接到 `lcov --capture`、`lcov -a`（合并）、`lcov --extract`（过滤）、`genhtml`（渲染）
  四处。多个小函数、四个调用点，因为**缺任何一处都是静默丢数据**。
- **为什么**：`geninfo` 默认**不记录**分支（`BRDA` 一条都不写），于是一个从 tracefile 里
  `sum(BRH/BRF)` 的收集器永远报 `0/0`——这是模板原有行为，没人发现是因为分母是零、比率不缺。
  而分支数据是**唯一没有任何东西会替你产生**的那类字段：行/函数命中由编译器自己写进 gcda，
  分支却要靠开关。
- **为什么四个环节都要**：实测（lcov 2.0-1）——`capture` 不带 flag 得 `BRDA: 0`；`-a` 不带 flag
  **会把已经采到的 4 条 `BRDA` 丢掉**；`--extract` 同理。所以不是只有采集一趟要，是整条链都
  要。
- **两种拼法不是兼容别名那么简单**：2.x 把键改名为 `branch_coverage`，1.x 叫
  `lcov_branch_coverage`。所以这两个函数都去问**装着的那个 major**，而不是二选一写死。
- **第 9 轮抓到的错（N24）**：`_genhtml_branch_flags()` 原本对 2.x 返回 `[]`，注释写“2.x 默认
  读记录”。**这条推理错了**：`/etc/lcovrc` 出厂就是 `branch_coverage = 0`，所以 `genhtml` 读得到
  记录却一条都不渲染。修正后它**与采集侧返回同一个 flag**，并在 docstring 里写明“写记录和读记录
  在 2.x 里是同一个键”——这正是 `_render_html_report` 要避免的那种“两个产物说两件事”：
  `coverage_summary.json` 有 `branches`，HTML 却没有那一行。
- **验证（可复算）**：同一份 tracefile（`BRDA: 4`）

  | `genhtml` 调用 | 输出 |
  |---|---|
  | 不带 flag | `lines=2 hit=2 functions=2 hit=2`（**无 branches 行**） |
  | `--rc branch_coverage=1` | `… branches=4 hit=1`，报告里 `branches......: 25.0% (1 of 4 branches)` |

  Ubuntu 24.04（`ubuntu-latest`）的 apt lcov 就是 2.0-1，所以这条在 CI 上会真实发生。
- **对采纳方的行为变化**：`coverage_summary.json` 的 `branches` 从 `0/0` 变成真实值，HTML 报
  告多一行；任何把“分支覆盖必须为 0”当基线的下游判据会红。这是**内容变化**而不是格式变化，
  所以它进了 §6 的采纳清单。

#### (f) 渲染器继承采集侧的容错：一段“采集宽、渲染严”的错配（第 10 轮 CI 抓到）

- **改了什么**：新增 `_genhtml_ignore_errors()`，2.x 返回 `['--ignore-errors', _lcov_ignore_errors()]`
  （即 `mismatch,source,inconsistent`），1.x 返回 `[]`（空——理由见下）。接到 `genhtml` 调用上。
- **为什么**：把分支**读**打开，也把对读到内容的**校验**打开了。而送进渲染器的 tracefile 是
  在采集侧的 `inconsistent` 容错下**合并**出来的，于是同一条记录在 `lcov` 那里是警告、在
  `genhtml` 那里是错误。实测（`macos-latest`，即这条腿第一次跑到覆盖率那一步）：

  ```
  genhtml: ERROR: (corrupt) unable to read trace file '.../coverage_test.merged.info':
                genhtml: ERROR: (inconsistent) ".../src/runtime/graph_exec.cpp":65:
                line is not hit but at least one branch on line has been evaluated.
  ```

  退出码 1，整个 `test()` 方法因为**一个产物的注解**而失败。
- **为什么不修数据、也不收紧采集侧**：这个条件是真的，但不是本项目能修的——一行可以带着分支区域
  而**行计数为 0**，当这一行的函数体在每个编译单元各实例化一份时（匿名命名空间里的 `static`
  辅助函数，macOS 的 clang 就是这么发）。只剩两条路：让渲染器容忍，或让采集器别容忍。后一条会
  让**采集**在它这整段生命里一直正常读取的数据上失败，而渲染器只是展示层——所以选前者，一个流水线
  只留一种容错。
- **为什么不连 `corrupt` 一起忽略**：`corrupt` 是“**读不进 tracefile**”那一类，忽略它等于把真正的
  不可读降级成警告，报告可能是空的而 CI 照样绿。这里只需忽略被包在里面的 `inconsistent`：本地
  实测（lcov 2.0-1）`--ignore-errors mismatch,source,inconsistent` 被接受且 `rc=0`，而
  `--ignore-errors bogusclass` 被拒（`rc=255`）——所以“被接受”这件事本身是有信息量的。
- **为什么 1.x 空着**：1.x 的类别表里**没有 `inconsistent` 这个名字**，它的 `genhtml` 也没有这条
  一致性检查，所以它既不是踩到这条的那一腿，也不可能接受这个类别名（传进去会被当成未知参数）。
  **第 11 轮更正**：这里原来写的是“1.x 从来不读分支记录”，那是推错了一格——记录读不读与这条检查
  存不存在是两件事，真实原因是后者。
- **残留**：本机只有 lcov 2.0-1，**1.x 的真实行为仍未验证**；这一条与 §3.2(e) 的 1.x 现状是同一个
  未闭合项，不是新增的。

#### 曾经有过、现在**删掉**的那一处：可选依赖的链接行

上一版在这里按 metadata 的**文件默认值**决定要不要把可选依赖加进测试可执行文件的链接行。上游
评审指出这条路径与 `-o` 无关（C13），并且生产路径里它要么是死的、要么会在
`default: on` + `-o …=False` 时留住一个被测包已经丢掉的需求。**结论是删掉，而不是修**：被测包
自己的 CMake 配置已经把它需要的目标带过来了，一条需求只要一个主人。

- **实测**：删掉之后两腿都链接成功（**205/205**，开/关各一次），厂商档与后端用例在开的那腿上
  是 `Passed` 而不是 `Skipped`。上一版之所以看起来"需要"这段，是因为**另一个 bug**：我们给
  配方加了第二个 `configure()`，把原来那个整个遮住了，于是 C 组件的兼容处理和组件图校验都没跑
  （见 8.3 的附注）。

### 3.3 `CMakeLists.txt`——上一版整份移除，第 4 轮因**另一个**理由加回两行

> **第 4 轮的补充（2026-12-04）**：本节记录的是把"C 裸 CMake 按 metadata 注入宏"整段删掉的那次
> 移除，理由与结论都仍然成立——那段代码是不可实现的死代码。
>
> **第 5 轮（同日）把第 4 轮那个 hunk 改写成"从 metadata 推导"**，于是它不再是"我们替模板写下
> 一个结论"，而是"把本来就有的事实接上"。第 4 轮写的是**结论**（`_cpp` 依赖 `_c`）：接口目标把
> C 归档排在 C++ 之前，Python 模块的链接行就成了 `libinfinfer_c.a … libinfinfer_cpp.a`，需要
> `infr_backend_fc_i8` 的 C++ 目标文件在定义它的归档被扫过之后才进来；共享库链接期允许未定义
> 符号，所以模块能建、**只在 `import` 时**报 `undefined symbol`——366 个可执行测试全绿，红的是
> `python_bindings`。
>
> 第 5 轮追到**来源**：这条边 `metadata.json:component_requires` 早就声明了，
> `conanfile.py:package_info()` 也早就照着它给下游消费者建了组件依赖（实测：CMakeDeps 生成的
> `infinfer-debug-x86_64-data.cmake` 里 `…_cpp_DEPENDENCIES_DEBUG` 的末尾就是
> `infinfer::infinfer_c`，聚合的 `infinfer_LIBS_DEBUG` 是 `infinfer_cpp infinfer_c`），只有
> `CMakeLists.txt` 不知道这张表存在。**同一个契约两处事实源，手写的那一处漂了**——这才是根因；
> 未定义符号只是它的第一个可见症状。
>
> **改法**：`LENGTH` 取 `component_requires` 的键数、`MEMBER` 逐个取键名、再对每个键取它的边列表，
> 把每条边声明成目标依赖 `target_link_libraries(${component} PUBLIC ${dep})`。上游那行
> `target_link_libraries(${LIB_NAME} INTERFACE ${LIB_NAME}_c ${LIB_NAME}_cpp)` **逐字节保留**，
> hunk 因此是**纯新增**（增 43 行、删 0 行）；顺序不再由名单决定：边成为目标依赖后 CMake 自己
> 排序，实测模块的 `link.txt` 是 `libinfinfer_cpp.a` 在 `libinfinfer_c.a` 之前。组件名同样不写死
> （`MEMBER` 枚举），所以增删一条边就只是改 metadata。
> **红/绿对照**（同一段代码，只差 metadata）：两个静态归档 + 一个接口目标的最小工程里，声明边时
> 链接通过（`libp_cpp.a libp_c.a`，运行输出 8）；把 `component_requires` 换成 `{}` 之后
> `undefined reference to 'c_sym'`（`libp_c.a libp_cpp.a`）。
> **退出条件**：上游模板自己从 metadata 推导组件边时删掉本条目；如果上游只是手写
> `_cpp PUBLIC _c`，hunk 能缩成一行，但**会漂的那处第二事实源还在**。
> **代价**：第 4 轮时容忍条目数**不变（当时仍是 8）**、`tolerance_budget` 保持 **8（用尽）**——
> 第 5 轮曾把它抬到 9，同日又退回：那轮没有新增分叉，而多出来的一格恰好是让"把本项目事实写进
> 模板"变得无代价的那一格，见 §3.1(e)。（**现在时更正，第 9 轮**：预算**已是 9**——第 8 轮为
> ETL 修复真加了一条登记，见 §3.8；那一次与第 5 轮回退的理由不冲突，两者都写在 §1。）


上一版在这里加了一段"裸 CMake 也按 metadata 注入宏"的代码，用的是
`string(JSON … KEYS …)`。**CMake 没有 `KEYS` 这个模式**；更糟的是那段代码用了
`ERROR_VARIABLE`，于是它配置阶段不报错、也什么都不定义，是一段**静默的死代码**——而它在我方
CI 里永远走不到（我们总经过 Conan）。

- **实测（两版 CMake 都一样）**：
  `string(JSON names ERROR_VARIABLE err KEYS "${M}" "optional_dependencies")`
  在 3.28.3 与项目钉住的 4.2.3 上都返回
  `got an invalid mode 'KEYS', expected one of GET, TYPE, MEMBER, LENGTH, REMOVE, SET, EQUAL`。
- **修法**：整段删除，改为在配方里用 `CMakeToolchain.preprocessor_definitions` 注入；于是
  **`CMakeLists.txt` 与上游逐字节相同，不再是 fork 的一部分**（patch 从 6 个文件缩到 5 个）。
- **关于"改用 `LENGTH`+`MEMBER` 枚举"**：第 1 轮复审建议这条路，我们在上一版答复里说它"不可
  实现"——**那句话是错的，已撤回**。`MEMBER` 的参数是**索引**，返回该索引处的成员名，配合
  `LENGTH` 确实能枚举对象键（本机 3.28.3 实测输出见 §8.2）。**结论不变、理由改掉**：我们选择
  工具链注入，是因为它更简单（没有第二套来源、header-only 也生效、构建文件一个字都不用改），
  而不是因为 CMake 做不到。

#### 第 11 轮新增：`system_libs` 的收集块与两处注入

- **收集块放在 `if(IS_HEADER)` 之前**，于是两个分支看到同一对变量；它用 `LENGTH`+`MEMBER` 枚举
  组件与选择器（就是上面那段被撤回的“不可实现”论证里说能做的写法），未知组件/未知选择器/
  非数组/空名各自 `message(WARNING)` 后跳过——**裸 CMake 不漏声明**，这正是当初那段死代码缺的
  性质：它静默，所以以为自己生效了。
- **两处注入**：普通分支挂到 `_c`/`_cpp`（`PUBLIC`），头文件-only 分支把两个 bucket 都挂到
  INTERFACE 目标。两处必须不一样（头文件-only 没有组件目标可挂），但读的是同一对变量。
- **删掉了什么**：`if(UNIX AND NOT APPLE) target_link_libraries(${LIB_NAME}_c PUBLIC m)` 及其
  “platform default”注释。删的不是 `m`，是“模板替项目决定”这件事（§3.1(e) 四版比较）。
- **红/绿对照**（同一份数据、只差声明；由 `syslibs_gate.py` 在 `ci.sh` 里跑）：

  | 探针 | 声明 | 结果 |
  |---|---|---|
  | 静态组件 + 纯 C 链接 | `{"c": {"unix": ["m"]}}` | 链接行 `['-lm']`，构建成功 |
  | 同一 TU | 无 | `undefined reference to tanhf` |
  | 头文件-only + 纯 C 链接 | `{"c": {"unix": ["m"]}}` | 链接行 `['-lm']`，构建成功 |
  | 同一 TU | 无 | `undefined reference to tanhf` |

- **为什么必须是纯 C 链接**：C++ 链接器会经 libstdc++ 把 libm 带进来，于是“能链接”什么都不证明
  ——模板自带的 `c_api_validation.c` 钩子正好强制 `LINKER_LANGUAGE CXX`，所以它不能当这个证据。

### 3.4 `.github/misc/metadata.schema.json`（4 处）

#### (a) `optional_dependencies` 的结构

- 每个包：`option{name, default: on|off, defines}`、`targets[]`、`source: conancenter|local`、
  可选 `bucket: c|cpp`。
- schema 里写明了那条**互斥规则**：一个包出现在 `optional_dependencies` 或 `dependencies`，
  **不能同时出现在两处**——否则"关掉开关"就会变成"关掉一半"。
- **为什么**：schema 负责**结构**（缺字段、多余字段、枚举值）。**跨表互斥**写不进 JSON Schema
  —— 它没有"这个键不出现在那个兄弟对象里"的表达 —— 所以那条规则由**配方**
  （`_validate_optional_options`，随 patch 一起走）拒绝，本仓再在 `deps_gate` 的 **D9** 里做同一
  道检查作为第二把锁。上一版 README 说"schema 是这条规则被机器检查的位置"，那句话是错的，已改正。

#### (b) `coverage.platform_scopes`

- 按 runner 的操作系统名列出"只有某些平台会编译/插桩的路径前缀"。
- **为什么**：`src/kernel/x86/` 只在 Linux 有、`src/kernel/arm_neon/` 只在 macOS 有，所以两腿的
  翻译单元集合**按构造**就不同。reconciler 若做"单边相减"，会把差异算成缺失。
- **证据（实测）**：`src/kernel/x86/register.c` 是可移植文件、两腿都编，却在单边相减下显示为
  "只有 macOS 有"；改成**两腿对称排除**后，共享集合相等，且每个被排除的前缀都会打印出来。

#### (c) `system_libs`（第 11 轮）

- 顶层 `system_libs` 属性：组件只允许 `c`/`cpp`，选择器只允许六种，值是非空字符串数组；
  `additionalProperties: false` 三层都开，所以 `"z"`、`"solaris"`、`"m"`（非数组）、`[""]` 直接
  被 schema 拒。
- **为什么这也归 schema**：它是一个**新键**，而这份 schema 是 `additionalProperties: false` 的
  ——不在这里声明，采用方写它就过不了校验（和 §3.4(a) 同一个理由）。
- **描述里写了两件事**：缺省 = 不链任何系统库；名字是平台自己的链接名（`m`/`pthread`/`ws2_32`），
  不是 `-l` 也不是路径。

### 3.5 `.github/misc/Codegen-Starter.txt`（1 处）

- **改了什么**：追加三节蓝图（`[DEPENDENCIES: TWO SOURCES]`、`[CONDITIONAL DEPENDENCIES]`，以及
  第 11 轮的 `[SYSTEM LIBRARIES]`）。第三节写数据形状、选择器表、“absent = none”、“写链接名不写
  `-l`/路径”，并举一个 `{"c": {"unix": ["m"]}}` 的例子——但**不往模板自身的 `metadata.json`
  里放这个例子**，那会变成“模板替项目声明”。
- **为什么**：这个文件是"新项目照抄的提示词"。契约只写在这一个仓库里，下一个项目就会重新发明
  一遍；写进蓝图，规则才会被复制。
- **注意**：它描述的是**规则**，不是本库的具体依赖清单，所以对上游是通用的；上一版把这两节
  追加在 `END OF PROMPT` 哨兵**之后**（按文件自己的用法会被截断），并且引用了 fork 私有的
  `package_sources.py`/`package-sources.json` 路径——两处都已改（C14）。

### 3.6 `.github/workflows/full-test-automation.yml`（1 处）

- **改了什么**：reconcile job 先稀疏检出 `metadata.json`，然后**对称地**把
  `coverage.platform_scopes` 从每条腿里排除，再比较翻译单元集合。
- **为什么**：见 3.4(b)。另外，判断"哪些前缀属于平台相关"必须来自 `metadata.json`（事实源），
  不能写在 workflow 里——写死之后，新增一个 tier 就会重新出现同类误判。
- **证据**：以两份真实 `coverage_summary.json` 离线重放：14 条路径被排除（13 个文件 + 其目录），
  两腿共享集合相等。上游评审又用三组夹具独立复现了"scoped 差异通过、真实差异仍红"。
- **一处必须写明的代价**：对称排除意味着**被排除前缀内部的真实分歧永远看不见**。这是为了多
  架构模板刻意接受的取舍，不是遗漏；没有声明 `platform_scopes` 的项目行为完全不变。
- **一处上一版做错的地方**：新增的 `actions/checkout` 步骤用了 `sparse-checkout: metadata.json`
  而没关 cone 模式。cone 模式下 `git sparse-checkout set <一个文件>` 会直接失败（
  `'metadata.json' 不是目录`），reconcile 作业根本到不了比较那一步。已加
  `sparse-checkout-cone-mode: false`，并把版本对齐到该文件其它位置用的 `@v7`（C11）。

### 3.7 两个 workflow 文件（第 5 轮补进 patch，各 1 处）

这两条登记（`ci-orchestrator.yml`、`hetai-package-matrix.yml`）从加进 `tolerated` 那天起就**一直
不在 patch 里**，而 G6 对此是盲的：`undo_patch` 只复制 patch 自己列出的文件，没被列出的文件根本
不进比对，于是"容忍了、但 patch 没描述"这种状态可以一直绿着。第 5 轮既把两个 hunk 补进来，也把
这条盲区堵上（见 §4 的补记）。

- `.github/workflows/ci-orchestrator.yml`（**11 行 `if/then/else`，不是 1 行**——第 9 轮更正）：
  第一个 job 调 `.github/project/scaffold_gate.py` 而不是上游的 `.github/misc/scaffold_check.py`。
  上游那份检查不接受任何声明的分叉，本项目只要有一条登记就永久红，而永久红等于没门禁。**但
  无条件指向项目自有文件会让模板的每一个使用者都坏掉**，所以落地形式是回退探针：项目自带门禁
  就用它，素树继续用模板的检查。这条在第 5 轮写作"1 行"，而实际 hunk 一直是一次 `-` 加十一次
  `+`——不是实现变了，是这段描述从来没对过（N23，第 8 轮提出、第 9 轮修）。
- `.github/workflows/hetai-package-matrix.yml`（2 行改 + 2 行注）：`HETAI_PLAN_ROOT` 原本写死成
  上游作者本机的 `/home/fcpp/WorkProject/Plan`（IDENTITY_LEAK，gaps G-24），改为
  `${{ vars.HETAI_PLAN_ROOT }}`，与同文件另两个环境变量取值的来源一致。
- **验证**：把 patch 反打到它列出的全部 9 个文件上，9 个都逐字节等于上游（`patch -R -p1` 后逐个
  `cmp`，全 OK；第 8 轮加入 `security-linters.yml` 时重做过这一轮）。

### 3.8 `.github/workflows/security-linters.yml`（第 8 轮，1 处 hunk）

**改了什么**：`Install ETL headers` 那一步原本这样取版本号——

```python
[r for r in d['requirements'] if r.startswith('etl/')][0].split('/')[1]
```

——一旦 `conandata.yml` 里没有 `etl/` 条目，这个列表是空的，`[0]` 抛 `IndexError`，整条腿在
**任何门禁开跑之前**就死了。改成先取列表、空了就把版本置空，并加一个 `if [ -z ... ]` 守卫：没有
声明就打印一行、`exit 0`，`ETL_INC` 保持未设置。

**为什么**：模板自带四个示例库（`cpptest` / `ctest` / `doctest` / `etl`），它们是**可选**的；
一个消费者项目合法地可以一个都不要，那时 `conandata.yml` 里也不会有 `etl/`。而**同一个 job 的上
一步**（`Install toolchain`）本来就是这么写的——它按映射只为**声明过的**依赖装系统包，没声明就是
空集。所以这不是"某项目的要求"，是"同一条流水线里两步的容错程度不一致"。

**不改会怎样**：`conandata.yml` 没有 `etl/` 的项目，Security 这条腿 100% 红在 setup 步，
**clang-tidy 一行都没跑**——红的是脚手架自己的假设，不是被检查的树。

**证据（可复算）**：

- 本仓实测：该腿在 `fa90859`、`4e3dad4` 两次 push 上都是 `IndexError: list index out of range`
  （见这两个 commit 的 Actions 日志），而 `gates.py tidy` 在 `ETL_INC` 未设置时全绿——即 ETL 头
  对这门检查不是必需的。
- 反向可还性：`patch -R -p1` 之后 `cmp` 与上游钉住的 sha256 逐字节相同（G6 每次跑都在验这件事）。

**给上游的采纳建议**：直接吸收，且**与示例库解耦**——即使模板继续带示例库，这一步也不该假设
依赖一定存在。相邻那一步的写法就是现成的范式。

**第 9 轮评审的 P3：先拒后收，落成"两步一起改"（第 10 轮）**。评审建议把
`d['requirements']` 换成 `d.get('requirements') or []`，理由是"本意就是 depend 声明可以没有，那
整键缺失也不该炸"。

第 9 轮我们**拒了**，理由写在这里：`conandata.yml` 是 Conan 自己写出来并维护的文件，
`requirements:` 键在它里面总是存在；而且同一个 job 的**上一步**（`Install toolchain`）用的是同一种
硬下标、并且先执行，真缺这个键时它会先死——给这一步单独加守卫，只会让相邻两步对同一个文件抱不同
的假设，**正是本节要修的那种不一致**。

第 10 轮把同一条推理反过来用：既然"不一致"是症结，那就**两步一起改**，守卫立刻变得可达而不是死
代码。两处都是一行：

```python
reqs    = yaml.safe_load(open('conandata.yml')).get('requirements') or []   # Install toolchain
m       = [r for r in d.get('requirements') or [] if r.startswith('etl/')]  # Install ETL headers
```

所以本节现在有**两个 hunk**：一处是"没有 `etl/` 就跳过下载"，一处是"整键缺失等价于空列表"。前者
修的是**载荷**（这一趟该装什么），后者修的是**读法**（这个文件可以有几种形状）——评审把它们编号成
P3 是对的，但它们是同一件事的两半，分开落地就会退回第 9 轮说的那种不一致。

## 4. 一次真实的事故，以及它带来的第 6 条门禁

修 3.1(d) 那次，我们改了 `conanfile.py` 却**没有**让 patch 反映它：重建 patch 时用了
"把旧 patch 反打到**工作区**文件上"来推断上游，而工作区文件已经含着新改动，于是"推断出的上游"
本身就带着它们——重建结果与旧 patch 逐字节相同，往返测试和门禁都绿。

根因不是手滑，是**门禁少问了一句**：原先的规则只问"这个文件是否和上游不同、这个不同是否被
允许"，从不问"这个不同是否被 patch 描述"。现在补上 **G6**：

> 把 patch 反打到某个被容忍的文件上，结果必须**逐字节等于上游**。

- 红证明：把 patch 换回缺 17 行的旧版，G6 当场报
  `622 行对 605 行，部分字节在树里而不在任何 patch 里`。
- 绿证明：换回完整版即绿；`--selftest` 另有 9 个夹具，其中两个专测 G6 的正反两面。

**第 5 轮补记——G6 自己也漏过一处**：上面的判据只在"文件出现在 patch 里"时才生效，因为
`undo_patch` 只复制 patch 列出的文件。于是**一个既被容忍、又在 patch 里一个字都没有的文件，对
G6 完全隐形**——正是这次事故同一类失败的另一半。在真树上量到：`ci-orchestrator.yml` 与
`hetai-package-matrix.yml` 两条登记指着这个 patch，而 patch 里没有它们的 hunk，G1–G7 全绿。
现在的规则是：**登记了 `patch` 的被容忍文件，必须被那个 patch 点名**。

- 红证明：把那两个 hunk 从 patch 里摘掉（其余不动），门禁立刻报两条
  `tolerated and pointed at … but that patch names no hunk for it`；换回来即绿。
- 夹具：`--selftest` 新增一条“被容忍但 patch 未点名”，与原有的“描述了但描述不全”并列，现在是
  **12 个夹具**。

**给上游的一句话**：一条契约如果没有门禁直接问它本身，那"门禁全绿"只等于"被检查的那几条成立"。

## 5. 刻意**不**在 patch 里的东西

- 本库的所有代码：`include/`、`src/`、`api/`、测试。
- 事实源 `metadata.json` 以及 `.github/project/**`（门禁、QA、技能）。
- `.gitignore` 的条目（例如生成的 `stress/main.cpp`）。
- 版本号与发布配置（由 semantic-release 驱动）。

如果评审时发现某个"模板文件"的行为改动不在本 patch 里，那是一个缺陷，请当作缺陷报。

## 6. 给上游的采纳建议（按收益/风险排序）

1. **`optional_dependencies` 单表**（3.1(a)–(c)、3.4(a)）：它把"条件依赖"从三处人工同步
   变成一处数据，任何人都会碰到。
2. **覆盖率分槽**（3.2(a)(b)）：任何多 tier 的模板都会踩到同名源文件互相覆盖，且失败是安静的。
3. **reconciler 对称排除**（3.4(b)、3.6）：任何跨平台插桩的模板都需要它。
4. **`package_id` 折叠可选依赖**（3.1(d)）：只影响带可选二进制依赖的项目，但踩到时的症状
   （"开关打开了却还是旧行为"）极难诊断。
5. **蓝图两节**（3.5）：纯文档，零风险。
6. **`component_requires` 从 metadata 推导**（3.3 第 5 轮）：无键时零行为，修的是"同一契约两处
   事实源"，而模板自己的 schema 已经声明了这个键、配方也已经消费它，只有 CMake 不知道。
7. **`system_libs` 通道**（3.1(e)、3.3、3.4(c)，第 11 轮）：模板只提供“怎么把数据变成链接”，
   项目在自己的 `metadata.json` 里说“要不要 `m`、在哪个平台要”。缺省零行为，所以上游自己的
   `metadata.json` 一个字不用改；而任何需要 `pthread`/`dl`/`ws2_32` 的项目从此有通道，不用再改
   模板。取代了第 5 轮的“平台默认”提议（§3.1(e) 写了为什么那个版本站不住）。
8. **`[ -f .github/project/scaffold_gate.py ]` 回退**（3.7）：它把一个项目接入点变成通用写法——
   自带门禁的项目用自己的，素树继续用模板的。第 6 轮 N14 就是因为缺这个回退：无条件指向项目自有
   文件会让模板的每个使用者都坏掉。
9. **ETL 头安装的容错**（3.8，第 8 轮）：一个不带 `etl/` 依赖的项目今天会让 Security 这条腿在
   **setup 步**就死（`IndexError`），门禁一行都没跑；而**同一个 job 的上一步**本来就只为声明过的
   依赖装包。修法 4 行，与示例库解耦。任何删掉（或从不使用）模板示例库的项目都会踩。
10. **分支覆盖率采集与渲染**（3.2(e)，第 9 轮）：模板今天报 `branches 0/0` 不是"没有分支"，是
   **从没采集**。四个环节（capture / merge / extract / genhtml）各差一个 flag，缺任何一处都是
   静默丢数据；两种 lcov major 的键名不同，所以按 major 问。**采纳方需要知道的行为变化**：
   `coverage_summary.json` 的 `branches` 会从 `0/0` 变成真实值，HTML 报告多一行——把
   "分支覆盖必须为 0"当基线的下游判据会红。

**不建议上游采纳**：`hetai-package-matrix.yml` 的变量化只对**定义了 `HETAI_PLAN_ROOT` 仓库变量**
的仓库成立；采纳时必须同时写入仓库变量并写进文档，否则是从"能用但泄漏个人路径"变成"不能用"。
**纯 fork 记录、不属于模板**：其它 `tolerated` 条目里属于本项目自己的策略选择，以及两项第 11 轮
重新归类的东西——① `ci-orchestrator.yml` 里调 `.github/project/` 私有门禁的那个接入点：回退写法
（N14）值得上游采纳，但**要不要有私有门禁**是项目自己的事，不进模板；② `hetai` 变量同理。
这两项不列在采纳清单里，只作为“本项目为什么动过这个文件”的记录。

## 7. 评审者三步验证

```bash
# 1) patch 能否干净地反向应用（说明它描述的就是当前树）
mkdir /tmp/review && cd /tmp/review
for f in $(grep '^--- a/' <repo>/.github/project/patches/scaffold-forks.patch | sed 's|^--- a/||'); do
  mkdir -p "$(dirname "$f")" && cp "<repo>/$f" "$f"
done
patch -R -p1 -i <repo>/.github/project/patches/scaffold-forks.patch   # 应无失败 hunk

# 2) 门禁自检：每条规则都能在自己的夹具上失败
python3 .github/project/scaffold_gate.py --selftest

# 3) 真树审计：G1-G6 全过
python3 .github/project/scaffold_gate.py
```

第 3 步的输出会给出两件事：匹配上游的文件数，以及已登记的容忍条目数（当前 74 / 9）。

## 8. 上游评审的处理（C1–C16）

上游对 `md5=1e90f704…` 那一版做了逐条评审，编号 C1–C16，并为每条给了复现步骤。**本节的用途
不是复述报告，而是记录"哪条改了、改在哪、以及哪条如果照字面执行会把我们堵住"**——两个项目接线
时上下文必然缺失，评审者看不到本仓私有的门禁与决策记录，所以凡是"按建议做会做不成"的地方，都
必须在这里说清楚，而不是等着下一次 review 再吵一遍。

### 8.1 逐条处置

| 编号 | 判定 | 处置 |
|---|---|---|
| C1 patch 正/反向可应用 | 成立 | 不变 |
| C2 patch 完整描述 delta | 成立 | 不变（保持单一 patch + 逐字节往返） |
| C3 schema 对上游 metadata 零破坏 | 成立 | 不变 |
| C4 schema 拒绝非法条目 | 成立 | 不变 |
| C5 同一包出现在两张表能被机器拦住 | **不成立** | 规则由**配方**拒绝（随 patch 走；schema 表达不了跨键约束），本仓 `deps_gate` **D9** 是第二把锁 |
| C6 裸 CMake 按 `default` 注入宏 | **不成立** | 整段删除；改用 `CMakeToolchain.preprocessor_definitions`，`CMakeLists.txt` 退出 patch —— 详见 8.2 |
| C7 `COMPILE_DEFINES` 优先 | 成立 | 该变量随之消失（不再有两套来源） |
| C8 平铺覆盖率会丢同名 TU | 成立 | 不变（评审用真实 gcov+lcov 复现） |
| C9 `full_package_mode` 让 id 分裂 | 成立 | 不变 |
| C10 reconciler 对称排除行为正确 | 成立 | 不变；并在 3.6 写明"被排除区内的分歧不可见"这一代价 |
| C11 `sparse-checkout: metadata.json` 会失败 | **不成立** | 已加 `sparse-checkout-cone-mode: false`，并对齐 `@v7` |
| C12 字段缺席时对上游零影响 | 成立 | 不变 |
| C13 test_package 与 recipe "同一条规则" | **不成立** | 该段**删除**（不是修）；理由与实测见 3.2 |
| C14 Codegen 两节位置与私有引用 | 不成立 | 已挪到哨兵之前，并去掉 fork 私有路径 |
| C15 `source: local` 警告只打一次 | 不成立 | 已改为每包一次 |
| C16 `package_id` 与 `_optional_state` 大小写语义不一致 | 不成立 | 已统一为大小写不敏感匹配 |
| P2 选项名撞名/保留字 | 有效 | 新增 `_validate_optional_options()`，在 `configure()` 里失败 |
| P2 `COMPILE_DEFINES` 全局名 | 有效 | 随 C6 的删除一起消失 |

**本轮改动量**：文件 6 → 5（`CMakeLists.txt` 整份退出）；容忍条目 8 → 7；`tolerance_budget`
保持 8 不涨。

**第 4 轮改动量（2026-12-04）**：文件 5 → 6；容忍条目 7 → 8；`tolerance_budget` 仍是 8（**用尽**，
这是最后一次可以在不抬头预算的前提下新增条目的机会）。新增的是一个 hunk、两行代码，见 §3.3 的
第 4 轮补充。

### 8.2 一处**我们自己说错了**的论证（已撤回，且不构成阻塞）

第 1 轮复审对 C6 的建议是"改用 `LENGTH` + `MEMBER` 枚举对象键"。我们在上一版答复里写了
"CMake 没有这个能力、照办会被卡住"——**这是错的**，第 2 轮复审给出的实测是对的：

```text
$ cmake -P …            # 3.28.3
string(JSON _n LENGTH "${M}" o)                 # -> count=2
string(JSON _k MEMBER "${M}" o 0)               # -> key[0]=a
```

`MEMBER` 的参数是**索引**并返回成员名，所以 `LENGTH` + `MEMBER` 足够枚举对象键（该能力自
CMake 3.19 起就有）。**结论保留、理由改掉**：我们仍然选择删除那段构建文件逻辑并改由
`CMakeToolchain.preprocessor_definitions` 注入，因为

1. 宏只有一个来源（metadata → 配方 → 工具链），构建文件不再需要解析 JSON；
2. header-only 分支也天然生效；
3. `CMakeLists.txt` 因此与上游逐字节相同，可以从 patch 里整个去掉。

**这不是阻塞点**：如果上游更希望在构建文件里读 metadata，`LENGTH`+`MEMBER` 的写法是可行的，
本仓不反对被这样合入——只是我们自己选了更小的面。上一版把它写成"无法照办"，把一个偏好说成了
事实，这是应当道歉的那类错误。

### 8.3 本仓私有、评审看不到的部分（不构成阻塞，但请知悉）

- `scaffold_gate.py` 的 G1–G6、`deps_gate` D1–D9、`census/registry/isa/coverage` 等 20 余条
  门禁都在 `.github/project/**`，**不在 patch 里**，评审者无法运行。报告第 3 节把它们标为
  "无法核验"是准确的，不是失误。
- 其中与本次评审直接相关的两条：**G6**（反打 patch 必须逐字节回到上游——它在本轮重建 patch
  时抓住了"基线取错"），以及 **D9**（C5 在 fork 内的第二把锁，含正反两个夹具）。
- 评审者若要在本仓内自证，用第 7 节的三步验证即可；它不依赖任何私有依赖。
- **附注（3.2 提到的那个 bug）**：本轮中途我们给配方加过第二个 `configure()`，Python 的类定义
  让后者**整个遮住**前者，于是 `_make_c_compatible()` 与 `_component_requires()` 都没执行，
  表现是测试可执行文件链接不到 C 库符号。已合并进既有的那一个 `configure()`；现在全树只有一个。
  它与本 patch 无关——patch 里从来没有第二个 `configure()`——但它解释了当时"看起来需要测试包
  自己要求可选依赖"的假象。

### 8.4 第 2 轮复审（N1–N7）

| 编号 | 判定 | 处置 |
|---|---|---|
| **N1** `package_id()` 的大写/小写匹配永远不成立（C9 回归） | **成立，P0** | 根因是 `self.info.requires` 的键是 `Requirement` 对象，`str()` 形如「名字/版本, Traits: ...」，与包名比永不相等。改成 `_req.ref.name`。**并新增门禁 `pid_pin_gate.py`**：翻转依赖自己的选项，我们的 id **必须**变——只读代码的检查会放过坏版本（自检证明坏写法红、好写法绿；真树红证明已做） |
| N2 "CMake 没有枚举键的能力" | **成立，我说错了** | §8.2 与 3.3 重写：`LENGTH`+`MEMBER` 确实能枚举（3.28.3 实测），结论保留但理由改为"我们选了更简单的工具链注入" |
| N3 空值 define 从裸 `-DNAME` 变成 `-DNAME=` | 成立 | 空值按 `1` 注入（预处理语义等价于裸定义），schema 与 `_define_flags` 的说明同步 |
| N4 契约文本仍说 test_package/CMakeLists 读这张表 | 成立 | schema description、Codegen 蓝图、README 3.1(a) 三处改为"读者只有 `conanfile.py`"；跨表互斥移进 `_validate_optional_options()`，随 patch 走 |
| N5 `preprocessor_definitions` 作用于所有目标 | 成立 | 3.1(c) 写明这是行为变化；两个可选后端定义同名宏而值不同 ⇒ 配方拒绝 |
| N6 README 内部引用失真 | 成立 | 3.2 的指向改为 §8.3 附注；§6 的编号按新版重排 |
| N7 蓝图对"两个来源"的表述含糊 | 成立 | 改为"可选本地包进 `optional_dependencies` + `source: local`；非可选的本地包走模板既有流程，不进本表" |

**关于"是否阻塞"**：第 2 轮的唯一 P0 是 N1，已修并被新门禁守住。N2 是我方论证错误——上游建议**可行**，我们只是选了更小的面，因此这里不再存在"按上游做会卡住"的情形；§8.2 的阻塞措辞相应撤销。

### 8.5 第 3 轮复审（N8–N10）

第 3 轮把 N1–N7 全部判为闭环，另提三处残留，均已修：

| 编号 | 判定 | 处置 |
|---|---|---|
| **N10** 互斥校验大小写敏感，可被绕开 | **成立，P2** | 两侧都转小写（与 `_optional_state` 一致），错误信息仍用原样拼写。AST 抽取实测：`ZLIB` vs `zlib` 从"放行"变成 `RAISE`；精确同名、重复开关名、保留字、宏值不同仍全部 `RAISE`；同值不同开关名与"空值 vs 1"仍 `PASS` |
| N8 `conanfile.py` 模块注释仍说 test package / CMake 读这张表 | 成立 | 改为"配方是**唯一**读者；测试包与构建文件只看到效果（需求、CMake 目标、宏）" |
| N9 README 对互斥规则的执行者有两种说法 | 成立 | 3.4(a)、§8.1 C5、§8.3 统一为"配方拒绝（随 patch 走）+ D9 是第二把锁" |

**至此上游没有剩余阻塞项。**

### 8.6 第 6 轮复审（N14–N19，2026-12-04）

| # | 级别 | 处置 |
|---|---|---|
| N14 | P0 | **接受，改为通用写法。** 上一版把 `scaffold-check` 无条件指向 `.github/project/scaffold_gate.py`，而这个路径不在 patch 里——上游应用后第一个作业就找不到文件，controller 及之后全部 `needs: scaffold-check`，整条 CI 停摆。现在写成 `if [ -f .github/project/scaffold_gate.py ]; then …gate…; else …scaffold_check.py…; fi`：自带门禁的项目用自己的，素树行为与上游逐字节等价。复审指出的"这条 hunk 过不了搬运测试"因此不再成立 |
| N15 | P2 | **接受为文档义务，不是代码改动。** 变量化去掉了作者本机路径（正确），但 `HETAI_PLAN_ROOT` 被当作**路径前缀**用；变量为空时路径变成 `/templates/...`，`:fire:` 路线必红。已写进 §6"不建议上游单独采纳"：采纳必须同时定义仓库变量并记录 |
| N16 | P2 | **接受，两侧都改，但只在一处判形状。** CMake 侧先 `TYPE` 判 `ARRAY` 再 `LENGTH`（裸 CMake 树选择跳过而不是中止）；配方侧 `_component_requires()` 对非列表直接 `ConanInvalidConfiguration`，因为 schema 写的就是数组，而"schema 无效但配方容忍"的写法在 CMake 开始读这个键之后会**在 configure 阶段炸**。一个契约一处实现：配方判形状，CMake 只防御 |
| N17 | P3 | **接受。** `INFR_*` 是本项目前缀（与 `INFR_WITH_CMSIS_NN` 同源），模板自己的前缀是 `HET_`（见 `HET_CMAKE_MIN`）。全部改成 `HET_EDGE_*`，并把 `INFR_` 与 `.github/project/` 加入 §2 的自查 grep |
| N18 | P3 | **接受，原话过强已更正。** 两处载体覆盖的平台集并不相同（`UNIX AND NOT APPLE` vs `Linux/FreeBSD/SunOS`）。在模板支持矩阵上一致；Android 上 CMake 会加、配方不加，但 bionic 把数学函数放在 libc、`-lm` 也被接受，实际无害 |
| N19 | P3 | **接受，口径已统一。** 三处都写成"预算 8，用尽；第 5 轮曾抬到 9，同日退回" |

复审同时指出 §6 的采纳顺序没列本轮的 CMake/libm 与两个 workflow —— 已补第 6、7、8 项，并新增一段"不建议上游单独采纳"与"纯 fork 记录"的区分。

**未采纳的建议（并说明理由）**：`libm` 在 header-only 项目上"顺手用 `not is_header` 收窄"。`package_info()`
里两个组件本来就只在非 header-only 时才有意义，而 `system_libs` 挂在组件上；给 header-only 项目多一条
`-lm` 是无害的多余，收窄则需要引入一个只在 header-only 时才有意义的条件——**用一处条件换一处无害冗余，
不划算**。若上游认为值得，再改。

### 8.7 第 7 轮复审（N20–N22，2026-12-04）

| # | 级别 | 处置 |
|---|---|---|
| N20 | P3 | **接受。** `### 8.6` 原来插在 `## 6` 与 `## 7` 之间，已移到文件末尾、位于 §8.5 之后 |
| N21 | P3 | **接受，改成机械过滤 + 单条例外。** 把 `.github/project/` 加进自查模式之后，`ci-orchestrator.yml` 的回退探针会被自己命中——规则打自己。现在命令尾部加 `| grep -vE '\.github/project/scaffold_gate\.py'`，并写明这是**唯一允许的例外**：那两行是通用接入点（任何项目都可以自带门禁），不是私域事实；过滤表只允许增加这两个文件名，需要过滤别的就是新的泄漏 |
| N22 | P3 | **接受。** 裸 CMake 遇到非数组值原来**静默跳过**，正是这套改动要消灭的"声明了却没生效"。现在 `message(WARNING "component_requires.<comp> is a <type>, not an array; the edge is ignored …")` 再 `continue()`。同一轮把配方错误消息里的建议值从写死的 `['{self.name}_c']` 改成引用原值 `['{_to}']`——写 `_cpp` 边的用户不会被误导到 `_c` |

复查后的自查 grep 只剩 `+++ b/.github/workflows/hetai-package-matrix.yml` 一行，即模板自己的文件名。

### 8.8 第 9 轮复审（N23–N26 + P3，2026-12-08）

| # | 级别 | 处置 |
|---|---|---|
| N23 | P3（carry-over） | **接受。** §3.7 把 `ci-orchestrator.yml` 的 hunk 描述成"1 行"，而它一直是一次 `-` 加十一次 `+` 的 `if/then/else` 回退——**不是实现变了，是这段描述从来没对过**。已按实际内容改写 |
| N24 | P2 | **接受，先复现再改。** `_genhtml_branch_flags()` 对 lcov 2.x 返回 `[]`，注释理由"2.x 默认读记录"是错的：`/etc/lcovrc:280` 出厂 `branch_coverage = 0`，渲染器**读得到记录、一条都不画**。同一份 `BRDA:4` 的 tracefile，不带队 → `lines/functions` 两项；带队 → `branches=4 hit=1`（25.0%）。现在它返回采集侧同一个 flag，docstring 写明"写记录与读记录在 2.x 是同一个键" |
| N25 | P2 | **接受。** lcov 改动此前**零文档**。新增 §3.2(e)：四个环节各差一个 flag、两个丢失点（`-a`/`--extract` 会丢掉已采到的记录）、两种 major 键名不同、N24 的错因、以及**采纳方要知道的行为变化**（`branches` 从 `0/0` 变真实值）；§3.2 标题改为"5 处 hunk，5 条说明"；§6 采纳清单新增第 10 项 |
| N26 | P3 | **接受。** §3.3 那句预算是第 4 轮的历史记录却用现在时写"8（用尽）"，与 §1/§2/§7 的 9 冲突。已改为"当时仍是 8"并注明第 8 轮的抬升 |
| P3 | P3 | **第 9 轮拒、第 10 轮收。** 理由见 §3.8：单独给 ETL 那一步加守卫会让相邻两步对同一文件抱不同假设；**两步一起改**后守卫才可达。最终两个 hunk 都在 |

### 8.9 第 10 轮复审（N27，2026-12-08）

| # | 级别 | 处置 |
|---|---|---|
| N27 | P3 | **接受。** §8 的惯例是每轮复审一个子节，而第 9 轮的 N23–N26 处置只写在修订头与正文里。本节与 §8.8 就是补上的那张表 |
| （复验） | — | 第 10 轮确认 N23–N26 全部闭环、未发现新的功能性问题；本轮唯一实质改动是把 §8.8 里 P3 的"不采纳"改成"两步一起改"的落地形态 |

### 8.10 第 10 轮的 CI 验收（2026-12-08，`md5=35b6c4ac…`）

| # | 来源 | 处置 |
|---|---|---|
| C1 | **macOS 腿** | **接受并修。** 第 10 轮首次跑到 macOS 的覆盖率那一步就红：`genhtml: ERROR: (corrupt) … : (inconsistent) "graph_exec.cpp":65: line is not hit but at least one branch on line has been evaluated`。这是 N24 的**另一半**——打开分支**读取**也打开了校验，而 tracefile 是采集侧在 `inconsistent` 容错下合并出来的。已让渲染器继承采集侧的容错（§3.2(f)），并说明为什么不连 `corrupt` 一起忽略 |
| C2 | **commitlint** | **接受并修。** 首次推送的提交标题 136 字符，撞 `subject-max-length: 100` / `header-max-length: 120`，于是 Build / Cross Compile / Documentation / Security 四条腿**全被跳过**。改写为 77 字符后重推。教训：**门禁红之前先看红的是哪一关**，标题超长会让一份本来绿的改动看起来像"什么都没跑" |
| C3 | 其余 17 条腿 | 全绿，其中包括**从未在本代码路径上跑过**的两条：`Cross Compile (arm-linux-a53)`、`Cross Compile (mcu-m4)`，以及三个平台的 Build |

### 8.11 第 11 轮复审（`-lm` 的另一条形态，2026-12-08，`md5=b20acd8f…`）

| # | 复审条目 | 处置 |
|---|---|---|
| R1 | `-lm` 从模板拿掉；机制进模板、数据进项目 | **接受，且这是本轮的主体。** 第 5 轮的“平台默认”被推翻，理由写在 §3.1(e)：模板可以知道“Unix 把 libm 分出去”，不能替项目决定“这个库要不要 libm”。两个模板文件里的硬编码 `m` 已删，声明只在本项目的 `metadata.json` |
| R2 | 六个选择器 + `unix` 含 Android | **接受。** 选择器表与两边映射写在 §3.1(e)；**唯一行为变化是 Android**（原来 CMake 加、配方不加），现在两边都加，并在同一节写明为什么“一边加一边不加”才是缺陷 |
| R3 | 三个读者、一份数据 | **接受。** schema / `CMakeLists.txt` / 配方各一处，§3.4(c)、§3.3 第 11 轮节、§3.1(e) 分别记录；`syslibs_gate.py` 断言“模板两个文件里不许出现库名”，所以第四个读者出现时会红 |
| R4 | P1-6 纯 C 消费者探针 | **接受，但换了落点。** 模板自带的 `c_api_validation.c` 钩子强制 `LINKER_LANGUAGE CXX`，libstdc++ 会把 libm 传进去——用它做证据等于什么都没证明。改为 `.github/project/syslibs_gate.py`（进 `ci.sh`）：把**出货的**收集块从 `CMakeLists.txt` 切出来、把**出货的**配方方法用 `ast` 抽出来执行，再跑一对纯 C 链接（无声明 → `undefined reference to tanhf`；有声明 → 链接行 `-lm` 且构建成功），头文件-only 分支同样一对 |
| R5 | P2-1 README §3.1(e) 改写 | **接受。** 已从“为什么不在 metadata.json 里”改写成“四版比较 + 通道说明”，并保留前三版被否的理由（那是这份文档最有价值的部分） |
| R6 | P2-2 蓝图加 `[SYSTEM LIBRARIES]` | **接受。** 见 §3.5；例子只写在文档代码块里，**不进模板自己的 `metadata.json`**——那会变成“模板替项目声明” |
| R7 | P2-3 patch 三分 A/B/C | **本轮不采纳，记下理由。** 这动的是 `scaffold_gate` 的契约（现在是“单 patch 反向应用”）与 `scaffold.json` 里 9 条 `tolerated` 的 `patch` 字段；和本轮“语义变更”混在一起会让复审同时读两件事。作为独立一轮做，前置条件写清楚：`G6` 要支持多 patch，`G7` 要为每份 patch 各钉一个 md5 |
| R8 | P2-3 gate hook / `hetai` 移出采纳清单 | **接受。** §6 末尾已改成“这两项是 fork 记录，不是采纳候选”；回退写法（N14）仍建议上游采纳，但“要不要有私有门禁”是项目自己的事 |
| R9 | P2-3 lcov 1.x docstring 更正 | **接受。** §3.2(f) 已改为“1.x 没有 `inconsistent` 这个类别、其 `genhtml` 也没有这条检查”，并注明原来那句“1.x 从不读分支记录”是推错了一格 |
| R10 | P3 文档示例 + 收集块的脚本级测试 | **部分接受。** 示例进了蓝图与 §3.1(e)；脚本级测试已由 `syslibs_gate.py` 覆盖（头文件-only 与静态组件各一对红/绿），但复审提的**六类警告矩阵**还没进 gate——留在 `workspace/audit/gaps.md` 的待办里，不假装做了 |

**本轮未上机的部分（如实记录）**：`linux` 选择器在真实 `project()` 里测过，`macos`/`windows`/
`baremetal` 的谓词是 CMake 标准变量（`Darwin`/`WIN32`/`Generic`），本机没有对应工具链可跑，属于
“按定义正确、未上机”；Conan 侧的七个 `settings.os` 值不依赖宿主，已逐格实测。
