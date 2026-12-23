#!/usr/bin/env python3
"""P1 -- a dependency's own configuration must reach our package id.

**Why this gate exists.** `package_id()` has to pin every optional dependency with
`full_package_mode()`, because Conan keeps only the dependency's *version* in our id by default: a
dependency rebuilt with a different configuration would otherwise keep serving the old binary, and
a switched-on vendor path would stay silently off. That call is easy to break in a way nothing
notices -- the keys of `self.info.requires` are `Requirement` objects whose `str()` is
`"name/version, Traits: ..."`, so matching `str(key)` against a package name **never** matches and
the pin silently stops happening. That regression happened once (upstream review round 2, finding
N1) and was invisible to every other check.

So the rule is behavioural, not textual: **flip the dependency's option, and our id must change.**
A gate that reads the code would have passed the broken version.

P1 存在的理由：`package_id()` 必须给每个可选依赖 pin 上 `full_package_mode()`，因为 Conan 默认只把
依赖的**版本**放进我们的 id——依赖换了构建配置就会继续供给旧二进制，打开的后端路径会静默地仍是关的。
这个调用有一种"坏了没人发现"的写法：`self.info.requires` 的键是 `Requirement` 对象，其 `str()`
是「名字/版本, Traits: ...」，拿它和包名比较**永不相等**，pin 就静默消失。这种回归真的发生过一次
（上游第 2 轮复审 N1），而其他检查全都看不见。

所以规则是**行为**而不是文本：**把依赖的选项翻一下，我们的 id 必须变。**只读代码的门禁会放过坏版本。

Usage: ``python3 .github/project/pid_pin_gate.py`` / ``--selftest``.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]

GOOD_APP = """from conan import ConanFile


class App(ConanFile):
    name = "app"
    version = "1.0"
    settings = "os", "compiler", "build_type", "arch"
    requires = "dep/1.0"

    def package_id(self):
        keys = {"dep"}
        for req, info in self.info.requires.items():
            if str(req.ref.name).lower() in keys:
                info.full_package_mode()
"""

BROKEN_APP = """from conan import ConanFile


class App(ConanFile):
    name = "app"
    version = "1.0"
    settings = "os", "compiler", "build_type", "arch"
    requires = "dep/1.0"

    def package_id(self):
        # The exact shape that silently never matches: `str(Requirement)` is not the package name.
        keys = {"dep"}
        for req, info in self.info.requires.items():
            if str(req).lower() in keys:
                info.full_package_mode()
"""

DEP = """from conan import ConanFile


class Dep(ConanFile):
    name = "dep"
    version = "1.0"
    settings = "os", "compiler", "build_type", "arch"
    options = {"f32": [True, False]}
    default_options = {"f32": False}
"""


def _conan():
    return shutil.which("conan")


def _run(cmd, cwd):
    env = dict(os.environ)
    env.setdefault("CONAN_NON_INTERACTIVE", "1")
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)


def package_ids(workdir, prefix, option_args):
    """The ids this graph gives the package whose reference starts with `prefix`."""
    cmd = [_conan(), "graph", "info", ".", "-pr:b=default", "-pr:h=default", "-s", "build_type=Debug"]
    cmd += option_args + ["--format=json"]
    # Package ids only need the graph, not binary lookup on a remote; trying the cache first keeps
    # this gate deterministic when a configured remote wants credentials. Fall back to the normal
    # resolution when a recipe itself is not cached.
    # package_id 只需要图而不需要远端二进制查询；先查缓存可避免远端要凭据时门禁变红，
    # 配方本身不在缓存时再退回正常解析。
    done = _run(cmd + ["-nr"], workdir)
    if done.returncode != 0:
        done = _run(cmd, workdir)
    if done.returncode != 0:
        return None, (done.stderr or done.stdout).strip().splitlines()[-1][:300]
    try:
        graph = json.loads(done.stdout)["graph"]["nodes"]
    except (ValueError, KeyError) as exc:
        return None, f"cannot read the graph json ({exc})"
    for node in graph.values():
        if str(node.get("ref", "")).startswith(prefix):
            return node.get("package_id"), None
    return None, f"'{prefix}' is not in the graph"


def check(workdir, prefix, low, high):
    """Do the two option settings give two different ids? Returns a problem string or ''."""
    first, error = package_ids(workdir, prefix, low)
    if error:
        return f"P1 cannot compute the first id: {error}"
    second, error = package_ids(workdir, prefix, high)
    if error:
        return f"P1 cannot compute the second id: {error}"
    if not first or not second:
        return f"P1 the graph gave no id for '{prefix}' ({first!r}, {second!r})"
    if first == second:
        return (
            f"P1 '{prefix}' keeps the same package id {first[:12]} when the dependency's own option "
            "changes -- the optional dependency is not pinned into our id, so a rebuilt dependency "
            "keeps serving the old binary (the failure mode this pin exists to prevent)"
        )
    return ""


def audit():
    if not _conan():
        print("[pid_pin] SKIP conan is not on PATH, so no graph can be computed")
        return 0
    problems = []
    if (ROOT / "metadata.json").is_file() and (ROOT / "conanfile.py").is_file():
        dependent = None
        try:
            meta = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
            dependent = next(iter((meta.get("optional_dependencies") or {})), None)
        except (OSError, ValueError):
            dependent = None
        if dependent is None:
            print("[pid_pin] SKIP this project declares no optional dependency, so the pin has nothing to hold")
            return 0
        problem = check(
            ROOT,
            "infinfer/",
            ["-o", "&:" + _option_name(dependent) + "=True", "-o", f"{dependent}/*:f32=False"],
            ["-o", "&:" + _option_name(dependent) + "=True", "-o", f"{dependent}/*:f32=True"],
        )
        if problem:
            problems.append(problem)
    for problem in problems:
        print(f"[pid_pin] {problem}")
    print(f"[pid_pin] {'FAIL' if problems else 'OK'} ({len(problems)} problem(s))")
    return 0 if not problems else 1


def _option_name(package):
    meta = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
    return str((meta["optional_dependencies"][package].get("option") or {}).get("name") or "")


def selftest():
    """Two fixture trees: the pinning shape must differ, the silent shape must not."""
    if not _conan():
        print("[pid_pin:selftest] SKIP conan is not on PATH")
        return 0
    failures = 0
    with tempfile.TemporaryDirectory(prefix="pid-pin-selftest-") as workdir:
        base = pathlib.Path(workdir)
        (base / "dep").mkdir()
        (base / "dep/conanfile.py").write_text(DEP, encoding="utf-8")
        exported = _run([_conan(), "export", "dep", "--version", "1.0"], base)
        if exported.returncode != 0:
            print(f"[pid_pin:selftest] SKIP cannot export the fixture dependency: {exported.stderr.strip()[:200]}")
            return 0
        for name, body, expect_problem in (("good", GOOD_APP, False), ("broken", BROKEN_APP, True)):
            app = base / name
            app.mkdir()
            (app / "conanfile.py").write_text(body, encoding="utf-8")
            problem = check(app, "app/", ["-o", "dep/*:f32=False"], ["-o", "dep/*:f32=True"])
            if bool(problem) == expect_problem:
                verdict = "is red" if expect_problem else "is green"
                print(f"[pid_pin:selftest] PASS a {name} pin {verdict}")
            else:
                failures += 1
                print(f"[pid_pin:selftest] FAIL the {name} fixture did not behave as specified: {problem!r}")
    print(f"[pid_pin:selftest] {'OK' if not failures else 'FAIL'} ({failures} failure(s))")
    return 0 if not failures else 1


def main(argv):
    if "--selftest" in argv:
        return selftest()
    return audit()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
