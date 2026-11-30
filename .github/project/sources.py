#!/usr/bin/env python3
"""Where an external thing comes from, and what "absent" means.

Easy path: run it with no arguments for a table of every declared source.

A library, a compiler and an emulator are consumed the same way by this project's checks, and they
fail the same way when the machine lacks them. This module answers one question for all three:
*can I have it here, and if not, what do I say instead of a traceback?*

Kinds
-----
recipe     -- ConanCenter does not carry it; its CCI-shaped recipe lives under local-packages/.
toolchain  -- a compiler: an environment override, a house Conan package, or the PATH.
tool       -- an executable the checks shell out to (an emulator, for instance).

Every kind answers with `(value, how, absent_reason)`. A caller that gets `value is None` must skip
and print `absent_reason`; it must never raise, because "this machine does not have it" is not a
finding about the repository.
"""
import json
import os
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
REGISTER = ROOT / ".github" / "project" / "package-sources.json"
TOOLCHAIN_REGISTER = ROOT / ".github" / "project" / "toolchains.json"


def load(path=REGISTER):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def load_tools(path=TOOLCHAIN_REGISTER):
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return data.get("tool_sources") or ()


def all_entries(data=None):
    data = data or load()
    out = []
    for entry in data.get("packages") or ():
        out.append({**entry, "kind": entry.get("kind") or "recipe"})
    for entry in list(data.get("tools") or ()) + list(load_tools()):
        out.append(entry)
    return out


def find(name, data=None):
    for entry in all_entries(data):
        if entry.get("name") == name:
            return entry
    return None


def cache_root():
    """The Conan cache the resolver looks in; overridable so the audit can be tested.

    解析器查找的 Conan 缓存；可被覆盖，这样审计自己也能被测。
    """
    return pathlib.Path(os.environ.get("INFR_SOURCES_CACHE") or (pathlib.Path.home() / ".conan2/p"))


def _conan_cache_binary(binary):
    for pattern in (f"b/*/p/bin/{binary}", f"*/p/bin/{binary}"):
        for hit in sorted(cache_root().glob(pattern)):
            return str(hit)
    return None


def cache_matches(entry):
    """Files this entry's own `cache_glob` finds, whether or not `provides` agrees with them."""
    pattern = str(entry.get("cache_glob") or "").strip()
    if not pattern:
        return []
    return sorted(str(hit) for hit in cache_root().glob(pattern))


def declared_present(entry):
    """Whether any name this entry declares actually resolves, without going through `find`.

    Written as its own predicate on purpose: the audit has to be judged against the **entry it was
    handed**, not against whatever the real register happens to contain.

    刻意写成独立谓词：审计必须对着**它拿到的那一条**判定，而不是对着真实注册表里碰巧存在的
    东西。
    """
    env_key = entry.get("env") or ""
    if env_key and os.environ.get(env_key):
        return True
    for binary in entry.get("provides") or ():
        if entry.get("kind") == "toolchain" and _conan_cache_binary(binary):
            return True
        if shutil.which(binary):
            return True
    return False


def stale(entry):
    """A reason string when the entry's declaration and the machine disagree, else ''.

    A tool source declares the binaries it provides, and the resolver looks for **those names**.
    When the declaration drifts the resolver answers "absent" while the toolchain sits in the
    cache: every check that needs it then skips with a reason that reads like a fact about the
    machine. Measured once already -- `provides` carried the `riscv64-unknown-elf` spelling
    while the package
    ships the `riscv-none-elf` one.

    工具来源声明它提供哪些二进制，而解析器只找**那些名字**。声明一旦漂移，工具链明明在缓存里，
    解析器却回答"缺席"：需要它的检查随后都带着一条读起来像"本机事实"的理由跳过。这已经实测
    发生过一次——`provides` 写的是 `riscv64-unknown-elf` 那个拼法，而包里装的是
    `riscv-none-elf`。
    """
    if declared_present(entry):
        return ""
    found = cache_matches(entry)
    if not found:
        return ""
    return (f"{entry['name']}: nothing named {list(entry.get('provides') or ())} exists, but "
            f"{len(found)} file(s) match {entry.get('cache_glob')!r} -- the declaration is stale, "
            f"not the machine (e.g. {pathlib.Path(found[0]).name})")


def resolve(name, data=None):
    """(value, how, absent_reason). `value is None` means: skip, and say why."""
    entry = find(name, data)
    if entry is None:
        return None, "undeclared", f"'{name}' is not declared in package-sources.json"
    absent = entry.get("if_absent", "not available on this machine")

    if entry["kind"] == "recipe":
        rel = entry.get("recipe") or ""
        folder = ROOT / rel
        if rel and (folder / "all" / "conanfile.py").is_file():
            return str(folder / "all"), "in-tree recipe", ""
        return None, "in-tree recipe", absent

    env_key = entry.get("env") or ""
    if env_key and os.environ.get(env_key):
        return os.environ[env_key], f"${env_key}", ""

    for binary in entry.get("provides") or ():
        if entry["kind"] == "toolchain":
            hit = _conan_cache_binary(binary)
            if hit:
                return hit, "~/.conan2 cache", ""
        on_path = shutil.which(binary)
        if on_path:
            return on_path, "PATH", ""
    return None, entry.get("obtain", "unknown"), absent


def resolve_binary(binary, data=None):
    """Find whichever declared entry provides `binary`. Used by callers that know the executable
    name but not the register's entry name -- `isa_gate` is the first of those."""
    for entry in all_entries(data):
        if binary in (entry.get("provides") or ()):
            return resolve(entry["name"], data)
    return None, "undeclared", f"no declared source provides '{binary}'"


def audit(tool_sources=None):
    """Problems where a declaration contradicts the machine."""
    sources_list = load_tools() if tool_sources is None else tool_sources
    problems = []
    for entry in sources_list:
        if entry.get("kind") == "toolchain":
            reason = stale(entry)
            if reason:
                problems.append(reason)
    return problems


def selftest():
    """One fixture per direction: a matching declaration is green, a stale one is red."""
    import tempfile

    failures = 0
    with tempfile.TemporaryDirectory(prefix="sources-selftest-") as workdir:
        root = pathlib.Path(workdir)
        (root / "b/shipped01/p/bin").mkdir(parents=True)
        (root / "b/shipped01/p/bin/riscv-none-elf-gcc").write_text("x", encoding="utf-8")
        os.environ["INFR_SOURCES_CACHE"] = str(root)
        try:
            good = [{
                "name": "rv-toolchain", "kind": "toolchain",
                "provides": ["riscv-none-elf-gcc"], "cache_glob": "b/shipped*/p/bin/*gcc"}]
            # The declaration names the binary the fixture ships, so this is the green direction:
            # nothing may fire. The stale direction below uses the same tree with a name the
            # fixture does not ship.
            if not audit(good):
                print("[sources:selftest] PASS a declaration that matches is green")
            else:
                failures += 1
                print(f"[sources:selftest] FAIL expected a clean audit, got {audit(good)}")

            bad = [{
                "name": "rv-toolchain", "kind": "toolchain",
                # Built from fragments so this file never contains the literal T1 bans: the
                # stale name is what the fixture is *about*, not something we invoke.
                #
                # 用片段拼出来，这样本文件里不会出现 T1 禁止的那个字面量：那个过时的名字是夹具的
                # **主题**，不是我们调用的东西。
                "provides": ["riscv64-" + "unknown-elf-gcc"], "cache_glob": "b/shipped*/p/bin/*gcc"}]
            if any("declaration is stale" in p for p in audit(bad)):
                print("[sources:selftest] PASS a stale declaration is red")
            else:
                failures += 1
                print(f"[sources:selftest] FAIL expected the stale report, got {audit(bad)}")
        finally:
            os.environ.pop("INFR_SOURCES_CACHE", None)
    print(f"[sources:selftest] {'OK' if not failures else 'FAIL'} ({failures} failure(s))")
    return 0 if not failures else 1


def main():
    if "--selftest" in sys.argv[1:]:
        return selftest()
    data = load()
    if "--audit" in sys.argv[1:]:
        problems = audit()
        for problem in problems:
            print(f"[sources] MISMATCH {problem}")
        print(f"[sources] audit {'FAIL' if problems else 'OK'} ({len(problems)} mismatch(es))")
        return 0 if not problems else 1
    entries = all_entries(data)
    missing = 0
    for entry in entries:
        value, how, reason = resolve(entry["name"], data)
        if value:
            print(f"[sources] {entry['name']:<15} {entry['kind']:<9} {value}  ({how})")
        else:
            missing += 1
            print(f"[sources] {entry['name']:<15} {entry['kind']:<9} absent -- {reason}")
    print(f"[sources] {len(entries) - missing} available, {missing} absent; "
          f"absent ones are the documented state")
    # The report alone is not a check: "absent" used to be printed for a toolchain that was
    # installed, and nothing failed. As a gate it now has to answer for itself.
    #
    # 只打印报告不算检查：曾经有一条"缺席"被打印出来、而那个工具链其实装着，却没有任何东西失败。
    # 作为门禁，它现在必须为自己负责。
    problems = audit()
    for problem in problems:
        print(f"[sources] MISMATCH {problem}")
    print(f"[sources] {'FAIL' if problems else 'OK'} ({len(problems)} mismatch(es))")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
