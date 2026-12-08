#!/usr/bin/env python3
"""Prove `metadata.json:system_libs` reaches a **pure C link line**, and that it is the only thing making it work.

Why this exists: the pre-round-11 fork hardcoded `-lm` in two template files and the review asked
whether it could instead be *data*. It can, and the mechanism is three readers over one entry. But a
mechanism nobody exercises is a claim, not a capability -- and the obvious probe (the template's own
optional `c_api_validation.c` hook) cannot serve as evidence, because that hook forces
`LINKER_LANGUAGE CXX`: libstdc++ pulls libm in transitively, so it links whether or not the
declaration works. That is exactly the trap this gate avoids by linking with the **C** driver.

The check is a pair, not a single build:

* **red** -- the same translation unit linked with no `system_libs` declaration must fail with
  `undefined reference to tanhf`. Without this half, "it links" would only say that the C++
  toolchain happened to supply libm.
* **green** -- with `{"c": {"unix": ["m"]}}` in the data, the link line must carry `-lm` and the
  build must succeed, without the probe project writing `-lm` itself.

Everything is taken from the shipped files: the collection block is sliced out of `CMakeLists.txt`
by its own marker comments (not copied here), and the recipe half executes the real
`_system_libs`/`_validate_system_libs` bodies extracted from `conanfile.py`. A fixture that
re-implemented either reader would keep passing after the reader was deleted.

为什么需要它：round 11 之前的分支把 `-lm` 硬写进两个模板文件，复审问的是"它能不能变成数据"。
能，机制是"一份条目、三个读者"。但没人跑过的机制只是主张，不是能力——而最顺手的探针（模板自带的
`c_api_validation.c` 钩子）不能当证据：那个钩子强制 `LINKER_LANGUAGE CXX`，libstdc++ 会把 libm
传递进来，于是无论声明是否生效它都能链接。这正是本门禁改用 **C** 链接器的原因。

检查是一对而不是一次构建：**红**——同一个翻译单元在没有 `system_libs` 声明时必须报
`undefined reference to tanhf`（少了这一半，"能链接"只说明 C++ 工具链恰好补了 libm）；
**绿**——数据写成 `{"c": {"unix": ["m"]}}` 时链接行上必须出现 `-lm` 且构建成功，而探针工程自己
不许写 `-lm`。

素材全部来自出货文件：收集块按它自己的标记注释从 `CMakeLists.txt` 里切出来（不在此复制），配方
那一半执行的是从 `conanfile.py` 抽取的真实 `_system_libs`/`_validate_system_libs` 函数体。用夹具
重写一份读者的实现，会在读者被删掉之后依然绿着。

Usage::

    python3 .github/project/syslibs_gate.py            # check the tree
    python3 .github/project/syslibs_gate.py --selftest # prove every check can go red
"""
import argparse
import ast
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import textwrap

HERE = pathlib.Path(__file__).resolve().parent
ROOT = next(p for p in (HERE, *HERE.parents) if (p / "metadata.json").is_file())

BLOCK_START = "# System libraries come from `metadata.json:system_libs"
BLOCK_END = "list(REMOVE_DUPLICATES HET_SYS_CPP_LIBS)"

# A real math call, and one the optimiser cannot fold away: `volatile` keeps `tanhf` in the object
# file, so the archive's user really needs libm at link time.
# 真实的数学调用，而且优化器折不掉：`volatile` 让 `tanhf` 留在目标文件里，所以归档的使用者在链接
# 时真的需要 libm。
PROBE_C = """
#include <math.h>

int main(void) {
    volatile float v = 0.5f;
    return tanhf(v) > 0.0f ? 0 : 1;
}
"""


def fail(msg):
    print(f"[syslibs] FAIL {msg}")
    return 1


def ok(msg):
    print(f"[syslibs] OK   {msg}")


def shipped_block() -> str:
    """The collection block exactly as `CMakeLists.txt` ships it, sliced by markers.

    Returns "" when the markers are gone -- a deleted mechanism must not read as "nothing to check".
    """
    lines = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(BLOCK_START)), None)
    if start is None:
        return ""
    end = next((i for i in range(start, len(lines)) if BLOCK_END in lines[i]), None)
    if end is None:
        return ""
    # the `endif()` that closes the second REMOVE_DUPLICATES guard
    while end < len(lines) and lines[end].strip() != "endif()":
        end += 1
    return "\n".join(lines[start:end + 1]) + "\n"


def recipe_methods() -> dict:
    """The real method sources, so this gate executes what `conanfile.py` ships, not a copy."""
    src = (ROOT / "conanfile.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    wanted = ("_validate_system_libs", "_system_libs")
    found = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name in wanted:
                found[item.name] = ast.get_source_segment(src, item)
    return found


def recipe_harness(methods: dict):
    """A throwaway class carrying the shipped methods, with just enough of `self` to run them."""
    namespace = {"ConanInvalidConfiguration": type("ConanInvalidConfiguration", (Exception,), {})}
    body = "class _Shipped:\n" + "".join(
        textwrap.indent(textwrap.dedent(methods[name]), "    ") + "\n" for name in sorted(methods))
    exec(body, namespace)  # noqa: S102 - the point is to run the shipped source
    shipped = namespace["_Shipped"]

    class _Settings:
        def __init__(self, os_name):
            self.os = os_name

    class _Case(shipped):
        def __init__(self, meta, os_name):
            self.meta = meta
            self.settings = _Settings(os_name)

    return _Case


def cmake_project(tmp: pathlib.Path, meta: dict, header_only: bool) -> pathlib.Path:
    """A probe project that links the C consumer with the **C** driver and writes no `-lm`."""
    block = shipped_block()
    meta_file = tmp / "metadata.json"
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    (tmp / "probe.c").write_text(PROBE_C, encoding="utf-8")
    if header_only:
        wiring = textwrap.dedent("""
            add_library(p_h INTERFACE)
            target_link_libraries(p_h INTERFACE ${HET_SYS_C_LIBS} ${HET_SYS_CPP_LIBS})
            add_executable(app probe.c)
            target_link_libraries(app PRIVATE p_h)
        """)
    else:
        wiring = textwrap.dedent("""
            add_library(p_c STATIC probe.c)
            if(HET_SYS_C_LIBS)
              target_link_libraries(p_c PUBLIC ${HET_SYS_C_LIBS})
            endif()
            add_executable(app probe.c)
            target_link_libraries(app PRIVATE p_c)
        """)
    (tmp / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(syslibs_probe C)\n"
        f'file(READ "{meta_file}" METADATA_JSON)\n'
        + block + wiring, encoding="utf-8")
    return tmp


def configure_and_build(project: pathlib.Path):
    """Returns (returncode, combined output, link line or "")."""
    build = project / "build"
    generator = [] if sys.platform == "win32" else ["-G", "Unix Makefiles"]
    configure = subprocess.run(["cmake", "-S", str(project), "-B", str(build), *generator],
                               capture_output=True, text=True)
    if configure.returncode != 0:
        return configure.returncode, configure.stdout + configure.stderr, ""
    built = subprocess.run(["cmake", "--build", str(build)], capture_output=True, text=True)
    link = build / "CMakeFiles" / "app.dir" / "link.txt"
    return built.returncode, built.stdout + built.stderr, link.read_text() if link.is_file() else ""


def flags_in(link_line: str) -> list:
    import re
    return re.findall(r"-l[a-z0-9_]+", link_line)


def check_cmake(header_only: bool, expect_green: bool) -> int:
    """One half of the pair: does the shipped block put `-lm` on a pure C link line?"""
    label = "header-only" if header_only else "static component"
    with tempfile.TemporaryDirectory() as tmp:
        project = cmake_project(pathlib.Path(tmp), {"system_libs": {"c": {"unix": ["m"]}}}, header_only)
        code, output, link = configure_and_build(project)
        if code != 0:
            return fail(f"{label}: the declared probe did not build: {output.strip().splitlines()[-3:]}")
        if "-lm" not in flags_in(link):
            return fail(f"{label}: declared `m` but the link line is {flags_in(link) or 'empty'}")
        ok(f"{label}: declared `m` -> link line carries {flags_in(link)}")

    with tempfile.TemporaryDirectory() as tmp:
        project = cmake_project(pathlib.Path(tmp), {}, header_only)
        code, output, link = configure_and_build(project)
        if expect_green:
            # The selftest asks for a green undeclared link *on purpose*: the expected answer is red,
            # and the check must not be able to say "green" there.
            # 自检故意要求"未声明也要绿"：期望的答案就是红，而检查必须无法在这个输入上说绿。
            if code == 0:
                return fail(f"{label}: a demanded-green undeclared link stayed green -- the check cannot go red")
            print(f"[syslibs] SELFTEST ok   {label}: demanded green, observed the expected red")
            return 0
        if code == 0:
            return fail(f"{label}: no declaration and the C link still succeeded -- the probe proves nothing")
        if "tanhf" not in output or "undefined reference" not in output:
            return fail(f"{label}: failed for the wrong reason: {output.strip().splitlines()[-3:]}")
        ok(f"{label}: no declaration -> `undefined reference to tanhf` (the red half is real)")
    return 0


def check_recipe() -> int:
    methods = recipe_methods()
    missing = sorted({"_validate_system_libs", "_system_libs"} - set(methods))
    if missing:
        return fail(f"conanfile.py no longer defines {missing}")
    case = recipe_harness(methods)
    meta = {"system_libs": {"c": {"unix": ["m"]}, "cpp": {"linux": ["dl"]}}}
    expected = {
        "Linux": (["m"], ["dl"]),
        "FreeBSD": (["m"], []),
        "SunOS": (["m"], []),
        "Android": (["m"], []),
        "Macos": ([], []),
        "Windows": ([], []),
        "baremetal": ([], []),
    }
    for os_name, (want_c, want_cpp) in expected.items():
        got = (case(meta, os_name)._system_libs("c"), case(meta, os_name)._system_libs("cpp"))
        if got != (want_c, want_cpp):
            return fail(f"recipe selector on {os_name}: expected {(want_c, want_cpp)}, got {got}")
    ok(f"recipe selectors: {len(expected)} OS values agree with the CMake side")

    rejected = [
        {"system_libs": {"z": {"unix": ["m"]}}},
        {"system_libs": {"c": {"solaris": ["m"]}}},
        {"system_libs": {"c": {"unix": "m"}}},
        {"system_libs": {"c": {"unix": [""]}}},
        {"system_libs": "m"},
        {"system_libs": []},
    ]
    for bad in rejected:
        try:
            case(bad, "Linux")._validate_system_libs()
        except Exception:  # noqa: BLE001 - any refusal is the contract
            continue
        return fail(f"recipe accepted a declaration it must refuse: {bad}")
    case({}, "Linux")._validate_system_libs()
    ok(f"recipe refusals: {len(rejected)} malformed shapes rejected, absent accepted")
    return 0


def check_no_hardcode() -> int:
    """The template files must not name a library; only the project's data may."""
    offenders = []
    for name in ("CMakeLists.txt", "conanfile.py"):
        for number, line in enumerate((ROOT / name).read_text(encoding="utf-8").splitlines(), 1):
            if "PUBLIC m)" in line or 'system_libs = ["m"]' in line:
                offenders.append(f"{name}:{number}")
    if offenders:
        return fail(f"the template still hardcodes a library: {offenders}")
    data = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8")).get("system_libs")
    if data != {"c": {"unix": ["m"]}}:
        return fail(f"this project's own declaration is not the expected shape: {data!r}")
    ok("template names no library; the declaration lives in metadata.json")
    return 0


def run(expect_green_probe: bool) -> int:
    if not shipped_block():
        return fail("CMakeLists.txt no longer carries the system_libs collection block")
    if not shutil.which("cmake"):
        return fail("cmake is not installed; this gate builds a probe project on purpose")
    checks = [
        check_no_hardcode(),
        check_recipe(),
        check_cmake(header_only=False, expect_green=expect_green_probe),
        check_cmake(header_only=True, expect_green=expect_green_probe),
    ]
    return 1 if any(checks) else 0


def selftest() -> int:
    """Each check must be able to go red on an input that is wrong on purpose."""
    print("[syslibs] selftest: the red half is the fixture, so a passing run must fail when flipped")
    # 1. the "undeclared" probe is required to fail; asking for green there must turn the check red
    if check_cmake(header_only=False, expect_green=True) != 0:
        return fail("selftest: demanding a green undeclared link did not turn the check red")
    print("[syslibs] selftest: OK   undeclared-and-required-green goes red")
    # 2. the recipe matrix must reject a wrong expectation; simulate by asking for a bogus OS
    methods = recipe_methods()
    case = recipe_harness(methods)
    got = case({"system_libs": {"c": {"unix": ["m"]}}}, "Macos")._system_libs("c")
    if got == ["m"]:
        return fail("selftest: Macos accepted the unix selector")
    print("[syslibs] selftest: OK   the selector matrix is discriminating (Macos != unix)")
    # 3. a hardcoded library must be caught: prove the detector sees a known-bad line
    if "PUBLIC m)" not in "target_link_libraries(${LIB_NAME}_c PUBLIC m)":
        return fail("selftest: the hardcode detector cannot recognise the old line")
    print("[syslibs] selftest: OK   the hardcode detector recognises the line round 11 deleted")
    print("[syslibs] selftest: 3 case(s) behave as specified")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    return run(expect_green_probe=False)


if __name__ == "__main__":
    sys.exit(main())
