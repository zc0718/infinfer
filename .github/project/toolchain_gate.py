#!/usr/bin/env python3
"""Project-owned toolchain rules: one foundation, or a named debt.

G-46 exists because the same tree was being built by two different compilers:
the KAT matrix resolved everything from the Conan cache (arm-toolchain /
rv-toolchain), while the template's cross-compile job apt-installed
`gcc-aarch64-linux-gnu` and `gcc-arm-none-eabi`. Nothing was red, and the two
sets of evidence were not comparable - the failure mode is silent, which is why
it is a gate and not a paragraph.

  T1 nothing on the surface we own names a third-party toolchain. Our own
     scripts must resolve compilers from the declared house packages, by version
     probe, the way `.github/project/qa/kat/run_kat.py` does.
  T2 every debt entry carries `path`, `contains`, `why` and `exit`. Debt that is
     not written down with a removal condition becomes folklore, and the next
     person "fixes" it by adding another compiler.
  T3 every debt entry is still accurate: the literal it names is still present.
     A declaration that outlives the code it describes is worse than none - it
     reads as current while pointing at nothing.
  T4 every board profile names a declared house package and a triplet that
     package actually provides. A board is itself a claim (the m33 cell cost a
     day to a profile that was wrong), so it has to agree with the toolchain
     table instead of inventing a compiler.
  T5 the heavy checks that CI cannot run are still declared *and located*: a
     command, the profiles it needs, where it runs, and why not in CI. A heavy
     check that only exists in someone's shell history is the same disease as a
     gate nobody runs.
  T7 admission is decided by open-ecosystem position: every package that may
     build us states licence and how it is obtained, every rejection states what
     adopting it would cost, and each rejection names the literals T1 enforces.
  T8 every `<triplet>-gcc` we name is one a house package provides. T1 is a
     deny-list and a deny-list cannot cover a family: three differently named
     RISC-V compilers and the house name from a foreign install all passed it
     (measured 2026-12-04).
  T9 `tool_sources` agrees with `house`: every toolchain entry names a house
     package and every binary it lists is one that package provides. The table
     used to be read by nothing, and it had already drifted once (P0.6).
  T10 the version is data: each house package declares `version_probe`, each
     board repeats it exactly, and no file on our surface names a house package
     at a different version.
  T11 the declared probe runs for an environment **override** too. Measured
     2026-12-04: `ARM_EABI_BIN` pointed at any binary was accepted without a
     probe, so the version pin was one env var away from being fiction. Static
     scans cannot see environment variables, so this rule runs the resolver.

`--selftest` proves each rule fails on its own fixture.

项目自己的工具链规则：只允许一套地基，或者把债务写清楚。

G-46 的由来是同一棵树被两套编译器构建：KAT 矩阵全部从 Conan 缓存解析
（arm-toolchain / rv-toolchain），而模板的交叉编译 job 用 apt 装
`gcc-aarch64-linux-gnu` 与 `gcc-arm-none-eabi`。当时没有一条门禁是红的，而两套证据
根本不可比——这种失败是静默的，所以它必须是一条门禁，而不是一段话。

  T1 我们自己拥有的面上不得出现第三方工具链的名字；自有脚本必须像
     `.github/project/qa/kat/run_kat.py` 那样，按声明的版本探针从 house 包解析。
  T2 每条债务都要写 `path` / `contains` / `why` / `exit`；没有退出条件的债务会变成
     口口相传，下一个人只会再加一个编译器来"修复"它。
  T3 每条债务仍然成立：它点名的字面量还在文件里。比代码活得久的声明比没有更糟——
     它看起来是最新的，却指着空处。

`--selftest` 用各自的 fixture 证明每条规则都会红。
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(".github/project/toolchains.json")
# The manifest holds the forbidden names as data, and this file holds them as
# fixture text; scanning either would make the gate report itself.
SELF_NAMES = {"toolchains.json", "toolchain_gate.py"}


def load_manifest(root):
    with (Path(root) / MANIFEST).open(encoding="utf-8") as handle:
        return json.load(handle)


def iter_surface_files(root, manifest):
    """Every text file on the surface we own, minus generated build output."""
    root = Path(root)
    skip = [root / entry["path"] for entry in manifest.get("skip_dirs", [])
            if isinstance(entry, dict) and entry.get("path")]
    suffixes = tuple(manifest.get("text_suffixes", []))
    for surface in manifest.get("owned_surface", []):
        base = root / surface
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.name in SELF_NAMES:
                continue
            if any(str(path).startswith(str(directory)) for directory in skip):
                continue
            if suffixes and path.suffix not in suffixes:
                continue
            yield path


def rule_owned_surface(root, manifest):
    """T1: our own files resolve compilers from the house packages only."""
    problems = []
    names = manifest.get("third_party", [])
    for path in iter_surface_files(root, manifest):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:  # unreadable is a problem, not a skip
            problems.append(f"T1 {path}: cannot read ({exc})")
            continue
        for name in names:
            if name in text:
                problems.append(
                    f"T1 {path}: names the third-party compiler '{name}'; "
                    f"resolve it from the house packages instead")
    return problems


def rule_declarations(root, manifest):
    """T2: a debt entry without a reason and an exit is folklore."""
    problems = []
    for index, entry in enumerate(manifest.get("debt", [])):
        for field in ("path", "contains", "why", "exit"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(
                    f"T2 debt[{index}] ({entry.get('path', '?')}): "
                    f"missing or empty '{field}'")
    # An exemption from the scan needs a reason too: an unexplained skip is how a
    # rule quietly stops covering the one directory that mattered.
    # 扫描豁免也需要理由：来路不明的 skip 会让规则悄悄漏掉那个真正重要的目录。
    for index, entry in enumerate(manifest.get("skip_dirs", [])):
        if not isinstance(entry, dict):
            problems.append(f"T2 skip[{index}]: expected an object with path/why")
            continue
        for field in ("path", "why"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(
                    f"T2 skip[{index}] ({entry.get('path', '?')}): "
                    f"missing or empty '{field}'")
    return problems


def rule_debt_is_current(root, manifest):
    """T3: the drift a debt entry describes must still be there."""
    problems = []
    root = Path(root)
    for index, entry in enumerate(manifest.get("debt", [])):
        relative = entry.get("path")
        needle = entry.get("contains")
        if not relative or not needle:
            continue  # T2 already reported it
        path = root / relative
        if not path.is_file():
            problems.append(
                f"T3 debt[{index}]: '{relative}' no longer exists; "
                f"drop the entry or fix the path")
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if needle not in text:
            problems.append(
                f"T3 debt[{index}]: '{relative}' no longer contains "
                f"'{needle}'; the declaration is stale, re-check the drift")
    return problems


def rule_boards_agree(root, manifest):
    """T4: every board names a declared house package and one of its targets."""
    problems = []
    root = Path(root)
    boards_dir = root / manifest.get("boards_dir", "")
    if not boards_dir or not boards_dir.is_dir():
        return problems  # a tree without board profiles has nothing to agree on
    house = manifest.get("house", {})
    for path in sorted(boards_dir.glob("*.json")):
        try:
            board = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"T4 {path.name}: cannot read ({exc})")
            continue
        toolchain = board.get("toolchain") or {}
        package = toolchain.get("package")
        triplet = toolchain.get("triplet")
        if package not in house:
            problems.append(
                f"T4 {path.name}: toolchain.package '{package}' is not a declared "
                f"house package")
            continue
        targets = house[package].get("targets", [])
        if triplet not in targets:
            problems.append(
                f"T4 {path.name}: triplet '{triplet}' is not one of "
                f"{package}'s targets {targets}")
    return problems


def rule_heavy_checks(root, manifest):
    """T5: what CI cannot run must still say where it runs and why not."""
    problems = []
    for index, entry in enumerate(manifest.get("heavy_checks", [])):
        if not isinstance(entry, dict):
            problems.append(f"T5 heavy[{index}]: expected an object")
            continue
        for field in ("id", "command", "runs_from", "why_not_in_ci"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(
                    f"T5 heavy[{index}] ({entry.get('id', '?')}): "
                    f"missing or empty '{field}'")
        profiles = entry.get("profiles")
        if not isinstance(profiles, list) or not profiles:
            problems.append(
                f"T5 heavy[{index}] ({entry.get('id', '?')}): "
                f"missing or empty 'profiles'")
    return problems


def rule_build_shape(root):
    """T6 (PLAN `gate/build`): the build shape the metadata declares is the one CMake sets.

    `metadata.build_cstd` / `build_cppstd` / `cmake_version` are read by the recipe and by CI, while
    `CMakeLists.txt` states the same three things to CMake. Nothing compared them, and the failure is
    quiet in both directions: a tree that builds as C11 while the metadata says otherwise breaks only
    on the day someone trusts the metadata.
    """
    problems = []
    meta_path = Path(root) / "metadata.json"
    cmake_path = Path(root) / "CMakeLists.txt"
    if not meta_path.is_file() or not cmake_path.is_file():
        return problems
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cmake = cmake_path.read_text(encoding="utf-8")

    # The template does not hard-code the standard: `CMakeLists.txt` reads `build_cstd` out of
    # metadata.json itself (`string(JSON BUILD_CSTD ...)`) and passes `${BUILD_CSTD}` to the
    # targets. So the rule is not "two literals must match" -- that version of it compared a
    # quantity with no second copy and could never fail. What can fail is the wiring: a build that
    # hard-codes a different number, or one that stops reading the metadata field at all.
    for field, var, prop in (("build_cstd", "BUILD_CSTD", "C_STANDARD"),
                             ("build_cppstd", "BUILD_CPPSTD", "CXX_STANDARD")):
        declared = str(meta.get(field, "")).strip()
        if not declared:
            continue
        wired = f'"{field}"' in cmake and "${" + var + "}" in cmake
        literal = re.search(rf"{prop}\s+(\d+)\b", cmake)
        if not wired:
            if not literal:
                problems.append(
                    f"T6 metadata.{field} is {declared} but CMakeLists.txt neither reads it nor sets "
                    f"{prop} to a number -- the field is not connected to the build")
            elif literal.group(1) != declared:
                problems.append(
                    f"T6 metadata.{field} is {declared} but CMakeLists.txt hard-codes {prop} "
                    f"{literal.group(1)} -- one of the two is fiction")

    # `metadata.cmake_version` is the CMake the *recipe installs* (conanfile.py: build_requires
    # cmake/{_cmake}), not the minimum `CMakeLists.txt` demands. The two are different quantities
    # with names that look alike, which this rule found by being wrong first: it compared them for
    # equality and reported a real-looking defect that was not one. What does have to hold is that
    # the installed CMake is new enough for the declared build.
    installed = str(meta.get("cmake_version", "")).strip()
    match = re.search(r"cmake_minimum_required\s*\(\s*VERSION\s+([\d.]+)", cmake)
    if installed and match:

        def as_tuple(text):
            return tuple(int(part) for part in re.findall(r"\d+", text))

        if as_tuple(installed) < as_tuple(match.group(1)):
            problems.append(
                f"T6 the recipe installs cmake/{installed} but CMakeLists.txt requires "
                f"{match.group(1)} -- the build tool the recipe pins cannot configure this tree")
    return problems


#: Any `<triplet>-gcc` (with an optional `-<version>` suffix) on the surface we own. T8's point
#: is that this is a *family*: the three names that slipped past a deny-list on 2026-12-04 all
#: match it and none of them were listed anywhere.
BINARY_RE = re.compile(r"\b([a-z0-9][a-z0-9_]*(?:-[a-z0-9_.]+){1,4}-gcc(?:-[0-9][0-9.]*)?)\b")


def house_binaries(manifest):
    """The binaries the declared house packages provide: `<target>-gcc` for every target."""
    return {f"{target}-gcc"
            for entry in (manifest.get("house") or {}).values()
            for target in entry.get("targets", [])}


def rule_binary_names(root, manifest):
    """T8: every cross compiler we name must be one a house package provides.

    T1 is a deny-list of names, and a deny-list cannot cover a family. Measured 2026-12-04 against
    the manifest as it stood: `riscv-none-embed-gcc`, `riscv32-unknown-elf-gcc` and
    `riscv64-elf-gcc` all passed T1, and so did the **house name resolved from a foreign
    install** -- because a name is not a toolchain. The allow-list closes the family without
    enumerating its members, and it is derived from `house[*].targets` rather than written down
    a second time.

    T1 是名字黑名单，而黑名单盖不住一个**家族**。2026-12-04 对着当时的 manifest 实测：
    `riscv-none-embed-gcc`、`riscv32-unknown-elf-gcc`、`riscv64-elf-gcc` 全部通过 T1，
    **house 名字从外来的安装里解析出来**也通过——因为名字不是工具链。白名单不用枚举成员就能
    封住整个家族，而且它从 `house[*].targets` 派生，不是第二份手写清单。
    """
    allowed = house_binaries(manifest)
    fixtures = {entry.get("binary") for entry in manifest.get("fixture_binaries", [])
                if isinstance(entry, dict)}
    problems = []
    for path in iter_surface_files(root, manifest):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            problems.append(f"T8 {path}: cannot read ({exc})")
            continue
        for token in sorted(set(BINARY_RE.findall(text))):
            if token in allowed or token in fixtures:
                continue
            problems.append(
                f"T8 {path}: names the cross compiler '{token}', which no house package "
                f"provides (house: {', '.join(sorted(allowed))}); resolve it from a house "
                f"package or declare it in fixture_binaries with a reason")
    return problems


def rule_tool_sources(root, manifest):
    """T9: `tool_sources` must agree with `house`, because nothing used to read it.

    P0.6 recorded the defect this rule exists for: `tool_sources[rv-toolchain].provides` said the
    binary was one name while the package actually ships another, and no rule noticed -- the
    declaration was documentation, and documentation with nothing reading it drifts. Every
    toolchain entry must name a house package, and every binary it lists must be one that package
    provides; a house package with no entry is an orphan nobody can obtain.

    P0.6 记下过这条规则要防的缺陷：`tool_sources[rv-toolchain].provides` 写的二进制名与实际包
    提供的不一致，而没有任何规则发现——那份声明是文档，没有读者的文档会漂。每条 toolchain 条目
    必须指名一个 house 包，它列的每个二进制都必须是那个包提供的；没有条目的 house 包是
    谁也不知道怎么获取的孤儿。
    """
    house = manifest.get("house") or {}
    by_name = {package.split("/")[0]: package for package in house}
    problems = []
    named = set()
    for index, entry in enumerate(manifest.get("tool_sources") or []):
        if not isinstance(entry, dict):
            problems.append(f"T9 tool_sources[{index}]: expected an object")
            continue
        for field in ("name", "kind", "obtain", "used_by", "if_absent"):
            value = entry.get(field)
            # `used_by` is a list in this file and a sentence would do as well: what the rule
            # requires is that the answer exists, not what shape it is written in.
            # `used_by` 在本文件里是列表，写成一句话也行：规则要求的是“这个答案存在”，不是它的形状。
            filled = (bool(value) if isinstance(value, list)
                      else isinstance(value, str) and bool(value.strip()))
            if not filled:
                problems.append(f"T9 tool_sources[{index}] ({entry.get('name', '?')}): "
                                f"missing or empty '{field}'")
        name = entry.get("name")
        if entry.get("kind") != "toolchain":
            continue
        named.add(name)
        if name not in by_name:
            problems.append(f"T9 tool_sources[{index}]: '{name}' is not a house package")
            continue
        targets = set(house[by_name[name]].get("targets", []))
        for binary in entry.get("provides") or []:
            triplet = binary[:-len("-gcc")] if binary.endswith("-gcc") else binary
            if triplet not in targets:
                problems.append(
                    f"T9 tool_sources[{index}] ({name}): claims to provide '{binary}', but "
                    f"{by_name[name]} provides {sorted(t + '-gcc' for t in targets)}")
    for package in house:
        if package.split("/")[0] not in named:
            problems.append(f"T9 house[{package}]: no tool_sources entry says how it is obtained")
    return problems


def rule_versions(root, manifest):
    """T10: the version is data, and no other version may be named.

    The version lived only in a label and in prose. `rv-toolchain/14.3.rel1` ships a compiler that
    reports 14.2.0, and that disagreement was recorded in `resolved_by` -- where nothing read it.
    Two things have to hold: every house package declares the probe that identifies it, every board
    repeats that exact probe, and no file on the surface we own may name a house package at a
    *different* version (the compat train is a plan decision, not a string somebody types).

    版本只活在标签和散文里。`rv-toolchain/14.3.rel1` 发的编译器报 14.2.0，而这处不一致只记在
    `resolved_by` 里——没人读它。三件事必须成立：每个 house 包声明识别自己的探针；每块板型重复
    那个确切的值；我方表面上不许有任何文件把 house 包写成**别的版本**（兼容 train 是计划决定，
    不是谁随手敲的字符串）。
    """
    problems = []
    house = manifest.get("house") or {}
    for package, entry in house.items():
        probe = entry.get("version_probe")
        # A string covers every target of the package; an object gives one probe per triplet,
        # which one recipe shipping two compilers needs (`rv-toolchain/14.3.rel1` ships an xpack
        # that reports 14.2.0 and a Buildroot one that reports 14.3.0).
        # 字符串表示该包的所有目标共用；对象表示按 triplet 各一个探针——一份配方发两个编译器时
        # 就需要它（`rv-toolchain/14.3.rel1` 的 xpack 报 14.2.0，Buildroot 报 14.3.0）。
        if isinstance(probe, dict):
            missing = [target for target in entry.get("targets", [])
                       if not str(probe.get(target) or "").strip()]
            if missing:
                problems.append(f"T10 house[{package}]: version_probe has no entry for "
                                f"{', '.join(missing)}")
        elif not str(probe or "").strip():
            problems.append(f"T10 house[{package}]: no version_probe -- a package whose version "
                            f"lives only in its label is how a 14.3.rel1 label reported 14.2.0 "
                            f"with nothing red")
    boards_dir = Path(root) / (manifest.get("boards_dir") or "")
    if manifest.get("boards_dir") and boards_dir.is_dir():
        for path in sorted(boards_dir.glob("*.json")):
            try:
                board = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # T4 reports unreadable boards
            toolchain = board.get("toolchain") or {}
            package = toolchain.get("package")
            if package not in house:
                continue  # T4 reports it
            declared = house[package].get("version_probe")
            want = declared.get(toolchain.get("triplet")) if isinstance(declared, dict) else declared
            got = toolchain.get("version_probe")
            if got != want:
                problems.append(
                    f"T10 {path.name}: toolchain.version_probe is {got!r} but house[{package}] "
                    f"declares {want!r}; the board would accept a compiler the package does not name")
    versions = {package.split("/")[0]: package.split("/", 1)[1] for package in house}
    for path in iter_surface_files(root, manifest):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name, declared in versions.items():
            for other in sorted(set(re.findall(re.escape(name) + r"/([0-9][0-9A-Za-z.\-]*)", text))):
                if other != declared:
                    problems.append(
                        f"T10 {path}: names {name}/{other}, but the declared house package is "
                        f"{name}/{declared}; a different train is a plan change, not a literal")
    return problems


def rule_resolver_probes(root):
    """T11: the declared probe must run for an override, not only for a cache hit.

    Measured 2026-12-04: with the env override set, `find_tool` returned the binary without
    probing it, so a declared probe of "99.9" was accepted from a compiler that reports 11.3.1.
    The whole point of the probe is that "this number came from the pinned train" cannot be
    falsified by an environment variable -- and a static text scan can never see an env var, so
    the rule has to *run* the resolver.

    The fixture has both directions on purpose: a compiler that reports the wrong version must be
    refused **and** one that reports the right version must be accepted. A rule that only asserts
    the refusal would pass on a resolver that refuses everything.

    2026-12-04 实测：设上环境 override 后 `find_tool` 直接返回二进制、根本不探，于是声明探针
    "99.9" 被一个报 11.3.1 的编译器接受了。“这个数来自钉住的 train”不能被一个环境变量推翻——
    而静态文本扫描永远看不见环境变量，所以这条规则必须**运行**解析器。夹具两个方向都有：报错
    版本必须被拒，**且**报对版本必须被接受——只断言拒绝的规则，会在一个“什么都拒”的解析器上
    通过。
    """
    module_path = Path(root) / ".github/project/qa/kat/run_kat.py"
    if not module_path.is_file():
        return []  # a fixture that does not carry the resolver has nothing to check
    if os.name != "posix":
        print("[toolchain_gate] T11 SKIP: the fixture compilers are shell scripts (POSIX only)")
        return []
    spec = importlib.util.spec_from_file_location("toolchain_gate_resolver", module_path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 -- an unloadable resolver is a problem, not a skip
        return [f"T11 {module_path}: cannot import the resolver ({exc})"]
    if not hasattr(module, "find_tool"):
        return [f"T11 {module_path}: has no find_tool to check"]

    def fake_compiler(directory, reported):
        directory.mkdir(parents=True, exist_ok=True)
        binary = directory / "arm-none-eabi-gcc"
        binary.write_text(f"#!/bin/sh\necho 'arm-none-eabi-gcc (fixture) {reported}'\n",
                          encoding="utf-8")
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        return directory

    problems = []
    env_name = "INFR_TOOLCHAIN_GATE_PROBE"
    previous = os.environ.get(env_name)
    with tempfile.TemporaryDirectory(prefix="toolchain-probe-") as tmp:
        wrong = fake_compiler(Path(tmp) / "wrong", "9.9.9")
        right = fake_compiler(Path(tmp) / "right", "11.3.1")
        try:
            os.environ[env_name] = str(wrong)
            try:
                module.find_tool(env_name, "arm-*", "arm-none-eabi-gcc", "11.3")
                problems.append(
                    "T11 the resolver accepted an override that reports 9.9.9 for a declared "
                    "probe of 11.3: the version pin can be bypassed with an environment variable")
            except SystemExit:
                pass
            os.environ[env_name] = str(right)
            try:
                module.find_tool(env_name, "arm-*", "arm-none-eabi-gcc", "11.3")
            except SystemExit as exc:
                problems.append(
                    f"T11 the resolver refused an override that reports the declared version: {exc}")
        finally:
            if previous is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = previous
    return problems


def rule_engineering_scope(root, manifest):
    """T7: admission is decided by open-ecosystem position, and the decision is data.

    The tree was GCC-only as a *fact* but not as a *rule*: nothing said why a commercial
    toolchain is out, so the next person could add an MDK project file and meet no objection.
    T7 turns the positioning into four checks:

      T7a every package that may build us appears in `open_scope` -- a compiler without a
          written licence and acquisition path is an unexamined decision, not an open one.
      T7b every `open_scope` entry states `licence`, `obtained_by` and `why`. "Open" that
          cannot name its licence and how you install it is a feeling.
      T7c every `rejected` entry states `licence`, `cost` and `why`: what adopting it would
          take, because that is the sentence a future contributor has to delete first.
      T7d each `rejected` entry names the literals T1 bans (`t1_names`), and those literals
          really are in `third_party`. A rejection the scanner does not enforce is decoration.

    T7 存在的理由：树里「只有 GCC」是**事实**却不是**规则**——没有任何一句解释为什么闭源工具不行，于是`"`下一个人加一份 MDK 工程文件不会撞到任何东西。四条判据把定位变成可检查的：T7a 能构建我们的包必须在 open_scope 里；T7b open 条目要写出 licence 与怎么装到手上；T7c rejected 条目要写出采用它的**代价**（那是后来者必须先删掉的那句话）；T7d 每条拒绝都要点名 T1 真正会抓的字面量——一个扫描器不执行的拒绝只是装饰。
    """
    problems = []
    open_scope = (manifest.get("open_scope") or {}).get("entries") or []
    rejected = (manifest.get("rejected") or {}).get("entries") or []
    third_party = set(manifest.get("third_party") or [])

    open_ids = set()
    for index, entry in enumerate(open_scope):
        if not isinstance(entry, dict):
            problems.append(f"T7b open_scope[{index}]: expected an object")
            continue
        for field in ("id", "licence", "obtained_by", "why"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(
                    f"T7b open_scope[{index}] ({entry.get('id', '?')}): missing or empty "
                    f"'{field}' -- an open toolchain has to name its licence and how it is "
                    f"obtained, or 'open' is a feeling")
        if isinstance(entry.get("id"), str) and entry["id"].strip():
            open_ids.add(entry["id"].strip())

    # T7a: the packages that actually build us are the ones the scope has to account for.
    for package in sorted(manifest.get("house") or {}):
        name = package.split("/")[0]
        if name not in open_ids:
            problems.append(
                f"T7a house[{package}]: builds this project but '{name}' is not in "
                f"open_scope -- a compiler may only build us if its openness is written down")

    for index, entry in enumerate(rejected):
        if not isinstance(entry, dict):
            problems.append(f"T7c rejected[{index}]: expected an object")
            continue
        for field in ("name", "licence", "cost", "why"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(
                    f"T7c rejected[{index}] ({entry.get('name', '?')}): missing or empty "
                    f"'{field}' -- a rejection without a cost is a preference")
        literals = entry.get("t1_names")
        if not isinstance(literals, list) or not literals:
            problems.append(
                f"T7d rejected[{index}] ({entry.get('name', '?')}): missing 't1_names' -- the "
                f"literals T1 must catch, otherwise the rejection is not enforced anywhere")
            continue
        for literal in literals:
            if literal not in third_party:
                problems.append(
                    f"T7d rejected[{index}] ({entry.get('name', '?')}): '{literal}' is not in "
                    f"third_party -- T1 would let it back into our scripts")
    return problems


def check(root):
    manifest = load_manifest(root)
    return (rule_owned_surface(root, manifest)
            + rule_declarations(root, manifest)
            + rule_debt_is_current(root, manifest)
            + rule_boards_agree(root, manifest)
            + rule_heavy_checks(root, manifest)
            + rule_build_shape(root)
            + rule_engineering_scope(root, manifest)
            + rule_binary_names(root, manifest)
            + rule_tool_sources(root, manifest)
            + rule_versions(root, manifest)
            + rule_resolver_probes(root))


def _fixture(root, manifest, surface_file, surface_text, debt_file=None,
             debt_text=None, board_text=None, extra=None):
    """Lay out a miniature tree: a manifest, one owned file, one debt file, plus `extra`."""
    root = Path(root)
    (root / ".github/project").mkdir(parents=True, exist_ok=True)
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pairs = [(surface_file, surface_text), (debt_file, debt_text)]
    boards_dir = manifest.get("boards_dir")
    if boards_dir and board_text is not None:
        pairs.append((f"{boards_dir}/fixture.json", board_text))
    for relative, text in pairs + list((extra or {}).items()):
        if relative is None or text is None:
            continue
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def selftest():
    good_board = ('{"toolchain": {"package": "arm-toolchain/11.3.rel1", '
                  '"triplet": "arm-none-eabi", "version_probe": "11.3"}}')
    base_manifest = {
        "house": {"arm-toolchain/11.3.rel1": {"targets": ["arm-none-eabi"],
                                              "version_probe": "11.3"}},
        # Built from fragments so this file never contains the literal it bans.
        "third_party": ["aarch64-linux-" + "gnu-gcc", "closed-cc"],
        "fixture_binaries": [{"binary": "no-such-gcc", "why": "a fixture"}],
        "tool_sources": [{
            "name": "arm-toolchain", "kind": "toolchain", "obtain": "conan cache",
            "provides": ["arm-none-eabi-gcc"], "used_by": ["the fixtures"],
            "if_absent": "the checks skip with this reason",
        }],
        "owned_surface": ["workspace"],
        "skip_dirs": [],
        "text_suffixes": [".py"],
        "open_scope": {"entries": [{
            "id": "arm-toolchain", "licence": "GPL-3.0-or-later with the GCC RLE",
            "obtained_by": "conan cache", "why": "the fixtures' foundation",
        }]},
        "rejected": {"entries": [{
            "name": "Closed Workbench",
            "licence": "commercial",
            "cost": "a per-seat licence",
            "why": "closed tools cannot be the admission path of a portable library",
            "t1_names": ["closed-cc"],
        }]},
        "boards_dir": "workspace/boards",
        "heavy_checks": [{
            "id": "cross-build",
            "command": "conan create . -pr:h {profile}",
            "profiles": ["armv8"],
            "runs_from": "preflight",
            "why_not_in_ci": "no conan on the gates job",
        }],
        "debt": [{
            "path": ".github/workflows/ci.yml",
            "contains": "apt-" + "compiler",
            "why": "template-owned",
            "exit": "authorised scaffold edit",
        }],
    }
    cases = []

    def case(name, expected, manifest=None, surface="import os\n",
             debt="apt-compiler\n", board=good_board, extra=None):
        return (name, expected, manifest or base_manifest, surface, debt, board, extra)

    cases.append(case("clean tree is green", None))
    cases.append(case(
        "an owned file naming a third-party compiler is red", "T1 ",
        surface="CC = 'aarch64-linux-" + "gnu-gcc'\n"))
    cases.append(case(
        "a debt entry without an exit is red", "T2 ",
        manifest={**base_manifest, "debt": [{
            "path": ".github/workflows/ci.yml",
            "contains": "apt-" + "compiler",
            "why": "template-owned",
            "exit": "",
        }]}))
    cases.append(case(
        "a stale debt entry is red", "T3 ", debt="nothing relevant here\n"))
    cases.append(case(
        "a scan exemption without a reason is red", "T2 ",
        manifest={**base_manifest, "skip_dirs": [{"path": "workspace/build"}]}))
    cases.append(case(
        "a board naming an undeclared toolchain is red", "T4 ",
        board='{"toolchain": {"package": "apt:gcc", "triplet": "arm-none-eabi"}}'))
    cases.append(case(
        "a board naming a triplet its package does not provide is red", "T4 ",
        board='{"toolchain": {"package": "arm-toolchain/11.3.rel1", '
              '"triplet": "riscv-none-elf"}}'))
    cases.append(case(
        "T6 a C standard the build hard-codes differently", "T6 ",
        extra={"metadata.json": '{"build_cstd": "99"}',
               "CMakeLists.txt": "set(CMAKE_C_STANDARD 11)\n"}))
    cases.append(case(
        "T6 a metadata standard the build never reads", "T6 ",
        extra={"metadata.json": '{"build_cstd": "11"}',
               "CMakeLists.txt": "set(CMAKE_POSITION_INDEPENDENT_CODE ON)\n"}))
    cases.append(case(
        "T7a a house package whose openness is unwritten is red", "T7a ",
        manifest={**base_manifest, "house": {"mystery-toolchain/1.0": {"targets": ["arm-none-eabi"]}}}))
    cases.append(case(
        "T7b an open entry that does not say how it is obtained is red", "T7b ",
        manifest={**base_manifest, "open_scope": {"entries": [{
            "id": "arm-toolchain", "licence": "GPL-3.0-or-later", "obtained_by": "",
            "why": "foundation"}]}}))
    cases.append(case(
        "T7c a rejection without a cost is red", "T7c ",
        manifest={**base_manifest, "rejected": {"entries": [{
            "name": "Closed Workbench", "licence": "commercial", "cost": "",
            "why": "closed", "t1_names": ["closed-cc"]}]}}))
    cases.append(case(
        "T7d a rejection T1 cannot enforce is red", "T7d ",
        manifest={**base_manifest, "rejected": {"entries": [{
            "name": "Closed Workbench", "licence": "commercial", "cost": "a seat",
            "why": "closed", "t1_names": ["never-scanned"]}]}}))
    cases.append(case(
        "a heavy check without a location is red", "T5 ",
        manifest={**base_manifest, "heavy_checks": [{
            "id": "cross-build", "command": "conan create .",
            "profiles": ["armv8"], "runs_from": "",
            "why_not_in_ci": "no conan in CI",
        }]}))
    # --- T8-T11: the family holes measured on 2026-12-04 -------------------------------
    cases.append(case(
        "T8 a differently named RISC-V compiler is red", "T8 ",
        surface='CC = "riscv-none-embed-gcc"\n'))
    cases.append(case(
        "T8 a house binary is allowed", None,
        surface='CC = "arm-none-eabi-gcc"\n'))
    cases.append(case(
        "T8 a declared fixture binary is allowed", None,
        surface='CC = "no-such-gcc"\n'))
    cases.append(case(
        "T9 tool_sources claiming a binary the package does not provide is red", "T9 ",
        manifest={**base_manifest, "tool_sources": [{
            "name": "arm-toolchain", "kind": "toolchain", "obtain": "conan cache",
            "provides": ["riscv-none-elf-gcc"], "used_by": ["x"], "if_absent": "y",
        }]}))
    cases.append(case(
        "T9 a house package nobody can obtain is red", "T9 ",
        manifest={**base_manifest, "tool_sources": []}))
    cases.append(case(
        "T10 a house package with no version probe is red", "T10 ",
        manifest={**base_manifest, "house": {"arm-toolchain/11.3.rel1": {
            "targets": ["arm-none-eabi"]}}}))
    cases.append(case(
        "T10 a board that does not repeat the package's probe is red", "T10 ",
        board='{"toolchain": {"package": "arm-toolchain/11.3.rel1", '
              '"triplet": "arm-none-eabi", "version_probe": "12.3"}}'))
    cases.append(case(
        "T10 naming a house package at another version is red", "T10 ",
        surface='PKG = "arm-toolchain/12.3.rel1"\n'))
    cases.append(case(
        "T11 a resolver that trusts an override without probing is red", "T11 ",
        extra={"metadata.json": "{}",
               ".github/project/qa/kat/run_kat.py":
                   "import os\n"
                   "import pathlib\n\n\n"
                   "def find_tool(env_name, pattern, binary, probe):\n"
                   "    override = os.environ.get(env_name)\n"
                   "    if override:\n"
                   "        candidate = pathlib.Path(override) / binary\n"
                   "        if candidate.is_file():\n"
                   "            return candidate\n"
                   "    raise SystemExit('no toolchain')\n"}))

    failures = 0
    for name, expected, manifest, surface, debt, board, extra in cases:
        temp = tempfile.mkdtemp(prefix="toolchain-selftest-")
        try:
            _fixture(temp, manifest, "workspace/app/tool.py", surface,
                     ".github/workflows/ci.yml", debt, board, extra)
            problems = check(temp)
            if expected is None:
                if problems:
                    print(f"[toolchain:selftest] FAIL: {name} -> {problems}",
                          file=sys.stderr)
                    failures += 1
            elif not any(problem.startswith(expected) for problem in problems):
                print(f"[toolchain:selftest] FAIL: {name} expected {expected!r}, "
                      f"got {problems}", file=sys.stderr)
                failures += 1
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    if failures:
        print(f"[toolchain:selftest] FAIL ({failures} case(s))", file=sys.stderr)
        return 1
    print(f"[toolchain:selftest] {len(cases)} case(s) behave as specified")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true",
                        help="prove each rule fails on its own fixture")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    problems = check(ROOT)
    if problems:
        print(f"[toolchain_gate] FAIL ({len(problems)} problem(s))")
        for problem in problems:
            print(f"::error:: {problem}")
        return 1
    manifest = load_manifest(ROOT)
    print(f"[toolchain_gate] OK ({len(manifest.get('house', {}))} house "
          f"toolchain(s), {len(manifest.get('debt', []))} declared debt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
