from conan import ConanFile
from conan.errors import ConanInvalidConfiguration
from conan.tools.cmake import CMakeToolchain, CMake, CMakeDeps, cmake_layout
from conan.tools.build import cross_building
from conan.tools.scm import Version
from typing import Literal
from pathlib import Path
import yaml
import json
import hashlib
import os
import shutil
import subprocess
import tempfile
sep = os.path.sep
_get_root_path_list = (lambda : (Path(__file__).__str__()).split(sep)[:-1])


white_list = {f'<{_}>' for _ in ['algorithm', 'array', 'chrono', 'cmath', 'functional', 'memory', 'optional',
                                 'string', 'string_view', 'utility', 'vector', 'deque', 'forward_list', 'list',
                                 'map', 'queue', 'set', 'stack', 'unordered_map', 'unordered_set', 'atomic',
                                 'thread', 'mutex', 'future', 'iostream', 'fstream', 'sstream', 'format', 'ranges',
                                 'mdspan', 'flat_map', 'flat_set']}
_is_valid_import = (lambda x, c: x.startswith('#include ') and x[9:].strip() in c)
conan_targets = {
    'Eigen3::Eigen': 'eigen::eigen',
    'ZLIB::ZLIB': 'zlib::zlib',
    'Catch2::Catch2': 'catch2::catch2'
}

# CMake below 4.2 cannot name the newest Visual Studio generator, so an MSVC host dies at configure.
CMAKE_MSVC_FLOOR = '4.2'

# Module annotation / include-guard literals (extracted to avoid drift).
METADATA_FILENAME = 'metadata.json'
TAG_EXPORTER = '@exporter'
TAG_ATTACHER = '@attacher'
GUARD_IFDEF = '#ifdef __cplusplus\n'
GUARD_ENDIF = '#endif\n'


def _get_root_path() -> str:
    return sep.join(_get_root_path_list())


def _inherit_root_metadata():
    with open(_get_root_path() + sep + METADATA_FILENAME, 'r', encoding='utf-8') as f:
        _meta = json.load(f)
    return _meta


_metadata = _inherit_root_metadata()

# Build profiles are metadata-driven and generic: the template only understands the
# fields below. Project-specific structure, if any, stays under `metadata` and is
# included in the profile hash but never interpreted here.
_BUILD_PROFILE_FIELDS = {"extends", "defines", "cflags", "cxxflags", "cmake_variables", "metadata"}


def _build_profile_scalar_text(value, field):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        if ";" in value or "\n" in value or "\r" in value:
            raise ConanInvalidConfiguration(
                f"build_profiles {field} string values must not contain ';' or newlines")
        return value
    raise ConanInvalidConfiguration(
        f"build_profiles {field} values must be strings, numbers or booleans")


def _merge_build_profile_values(base, child):
    merged = dict(base)
    for key, value in child.items():
        if key in ("cflags", "cxxflags") and isinstance(value, list):
            previous = merged.get(key)
            merged[key] = list(previous) + list(value) if isinstance(previous, list) else list(value)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_build_profile_values(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_build_profile(metadata, selected):
    profiles = metadata.get("build_profiles") or {}
    if not profiles:
        if selected:
            raise ConanInvalidConfiguration(
                f"build_profile '{selected}' is not defined in metadata.json build_profiles")
        return None
    if not selected:
        return None
    chain = []
    cursor = selected
    while cursor:
        if cursor in chain:
            raise ConanInvalidConfiguration(
                f"build_profiles cycle involving '{cursor}': {' -> '.join(chain + [cursor])}")
        entry = profiles.get(cursor)
        if not isinstance(entry, dict):
            raise ConanInvalidConfiguration(
                f"build_profile '{cursor}' is not defined in metadata.json build_profiles")
        unknown = set(entry) - _BUILD_PROFILE_FIELDS
        if unknown:
            raise ConanInvalidConfiguration(
                f"build_profiles '{cursor}' has unknown fields: {sorted(unknown)}")
        chain.append(cursor)
        parent = entry.get("extends")
        if parent is not None and (not isinstance(parent, str) or not parent):
            raise ConanInvalidConfiguration(
                f"build_profiles '{cursor}' extends must be a non-empty profile id or null")
        cursor = parent
    merged = {}
    for profile_id in reversed(chain):
        payload = {key: value for key, value in profiles[profile_id].items() if key != "extends"}
        merged = _merge_build_profile_values(merged, payload)
    defines = merged.get("defines", {})
    if not isinstance(defines, dict):
        raise ConanInvalidConfiguration("build_profiles defines must be an object")
    for name, value in defines.items():
        if not isinstance(name, str) or not name:
            raise ConanInvalidConfiguration("build_profiles defines keys must be non-empty strings")
        _build_profile_scalar_text(value, f"defines.{name}")
    cmake_variables = merged.get("cmake_variables", {})
    if not isinstance(cmake_variables, dict):
        raise ConanInvalidConfiguration("build_profiles cmake_variables must be an object")
    for name, value in cmake_variables.items():
        if not isinstance(name, str) or not name:
            raise ConanInvalidConfiguration(
                "build_profiles cmake_variables keys must be non-empty strings")
        _build_profile_scalar_text(value, f"cmake_variables.{name}")
    for field in ("cflags", "cxxflags"):
        flags = merged.get(field, [])
        if not isinstance(flags, list) or any(not isinstance(flag, str) for flag in flags):
            raise ConanInvalidConfiguration(f"build_profiles {field} must be an array of strings")
    identity = {"id": selected, "profile": merged}
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    return {
        "id": selected,
        "hash": digest,
        "defines": dict(defines),
        "cflags": list(merged.get("cflags", [])),
        "cxxflags": list(merged.get("cxxflags", [])),
        "cmake_variables": dict(cmake_variables),
        "metadata": dict(merged.get("metadata", {})) if isinstance(merged.get("metadata"), dict) else {},
    }


def _normalize_build_profiles(metadata):
    raw = metadata.get("build_profiles", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConanInvalidConfiguration("metadata.json build_profiles must be an object")
    default = metadata.get("default_build_profile", "")
    if default is None:
        default = ""
    if not isinstance(default, str):
        raise ConanInvalidConfiguration("metadata.json default_build_profile must be a string")
    if default and default not in raw:
        raise ConanInvalidConfiguration(
            f"metadata.json default_build_profile '{default}' is not in build_profiles")
    normalized = {}
    for name, entry in raw.items():
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ConanInvalidConfiguration(
                "metadata.json build_profiles keys must be non-empty strings without outer whitespace")
        if not isinstance(entry, dict):
            raise ConanInvalidConfiguration(f"build_profiles '{name}' must be an object")
        normalized[name] = entry
    probe = {"build_profiles": normalized}
    for name in sorted(normalized):
        _resolve_build_profile(probe, name)
    return normalized, default


_BUILD_PROFILES, _DEFAULT_BUILD_PROFILE = _normalize_build_profiles(_metadata)


def _get_export_objects(x: list[str], tag: Literal['@exporter', '@attacher'] = TAG_EXPORTER) -> list[str]:
    # Global objects are separated by two blank lines (repo convention)
    _cache = (''.join(x)).split('\n\n')
    _export_objs = [_ for _ in _cache if tag in _]

    container = []
    for _obj in _export_objs:
        _obj = [_ for _ in _obj.split('\n') if _ != '']
        _res, _ptr = list(_obj), False
        for i, (_v1, _v2) in enumerate(zip(_obj, _res)):
            if _v1.startswith(f' * {tag}'):
                _ptr = True
            if _v1.startswith(' */') and _ptr:
                _res[i] = _v2 + '\nexport '
                _ptr = False
        _res = '\n'.join([_ for _ in _res if not _.startswith(f' * {tag}')])
        if tag == TAG_EXPORTER:
            _res = _res.replace('export \n','export ')
        else:  # @attacher
            _res = _res.replace('export \n', '')
        container.append(_res)

    return container


def _source_file_loader(txt: str) -> list[str]:
    with open(txt, 'r', encoding='utf-8') as f:
        _tmp = f.readlines()
    return _tmp


def _load_file(x: str) -> str:
    with open(x, 'r', encoding='utf-8') as f:
        res = f.readlines()
    return ''.join(res)


def _pragma_in_import(x: list[str]) -> tuple[bool, int]:
    # return the pragma once line in conan import wrapper, as its index if exists (-1 if not)
    _has_pragma, _idx = False, -1
    for i, _l in enumerate(x):
        if _l.startswith('#pragma once'):
            _has_pragma = True
            _idx = i
        if _l.strip() == '// Conan::ImportEnd':
            break
    return _has_pragma, _idx


# A conditional dependency is declared as data, one entry per package in
# `metadata.json:optional_dependencies`: the option that owns it (name, the state a fresh checkout
# starts in, the markers the C sources see), the CMake targets to link, and where its recipe comes
# from. One entry therefore answers both "when" and "what", and the recipe is its **only** reader:
# the test package and the build files see the *effect* (a requirement, a CMake target, a macro)
# and never the table, so no second place can match a name against it and drift.
_OPTIONAL_DEPS = _metadata.get('optional_dependencies') or {}


class PackageRecipe(ConanFile):

    # header-only packages must not advertise a compiled-library identity
    package_type = "header-library" if _metadata.get('is_header') else "library"

    # Binary configuration
    settings = "os", "compiler", "build_type", "arch"
    options = {"shared": [True, False], "fPIC": [True, False]}
    options.update({_spec['option']['name']: [True, False] for _spec in _OPTIONAL_DEPS.values()})
    default_options = {"shared": _metadata.get('is_shared'), "fPIC": True}  # inherit from config
    default_options.update({_spec['option']['name']: _spec['option']['default'] == 'on'
                            for _spec in _OPTIONAL_DEPS.values()})
    if _BUILD_PROFILES:
        options = {**options, "build_profile": [""] + sorted(_BUILD_PROFILES)}
        default_options = {**default_options, "build_profile": _DEFAULT_BUILD_PROFILE}

    # Sources live beside this recipe; api/* rides along so the pybind11 module is part of the package.
    exports_sources = ["CMakeLists.txt", "src/*", "include/*", "api/*", METADATA_FILENAME, "LICENSE"]
    exports = ["conandata.yml", METADATA_FILENAME, "LICENSE"]

    generators = "VirtualBuildEnv", "VirtualRunEnv"
    conandata, meta, headers, sources, license_full_text , importable_modules = [None for _ in range(6)]

    def init(self):
        """Parse conandata, metadata and license, then derive the package metadata used by the generators."""
        conandata_path = Path(self.recipe_folder) / "conandata.yml"
        metadata_path = Path(self.recipe_folder) / METADATA_FILENAME
        license_path = Path(self.recipe_folder) / "LICENSE"

        # Explicit utf-8: the locale default is cp1252/cp936 on Windows and cannot decode the Chinese comments here.
        self.conandata = yaml.safe_load(conandata_path.read_text(encoding='utf-8'))
        self.meta = yaml.safe_load(metadata_path.read_text(encoding='utf-8'))

        # Required attributes
        self.name, self.version = self.meta.get('name'), self.meta.get('version')

        # Optional attributes
        self.license_full_text = _load_file(license_path.__str__())
        self.topics = tuple(self.meta.get('topics'))
        for k in ['license', 'url', 'homepage', 'description', 'authors', 'maintainers']:
            self.__setattr__(k, self.meta.get(k))

        # Modules processing
        self.headers, self.sources, self.importable_modules = None, None, self._determine_importable_modules()
        self._modules_preprocessing()

    def _file_detector(self, folder: str, obj: list[str], retarget: Path = None) -> list[tuple[str, str]]:
        entry = Path(self.recipe_folder) / folder if retarget is None else retarget / folder
        res = []
        for _obj in obj:
            res.extend(list(entry.rglob(f"*.{_obj}")))
        _tmp = [(os.path.dirname(str(file)), os.path.basename(str(file))) for file in res]
        return _tmp

    def _modules_preprocessing(self):

        # clear generated modules
        _m_files = self._file_detector("src", ["ixx", "cppm", ])
        for (k, v) in _m_files:
            _rm_file = k + sep + v
            if os.path.exists(_rm_file):
                os.remove(_rm_file)

        # regenerated module files
        if self.meta.get("generate_modules_inplace"):

            self.headers = self._file_detector("include", ["hpp", ])
            self.sources = self._file_detector("src", ["cpp", ])
            _suffix = 'ixx' if os.name == 'nt' else 'cppm'

            for (k, v) in self.sources:
                _src = v.split('.')
                _mod_name = _src[0]

                _hpp_content = _source_file_loader(k.replace('src', 'include') + sep + _mod_name + '.hpp')
                _hpp_intro, _hpp_inc, _hpp_split, _hpp_extra, _hpp_obj = self._module_elements(_hpp_content,
                                                                                               _mod_name)

                _cpp_content = _source_file_loader(k + sep + v)
                _cpp_intro, _cpp_inc, _cpp_split, _cpp_extra, _cpp_obj = self._module_elements(_cpp_content,
                                                                                               _mod_name)

                # merge export items in hpp or cpp
                _m_intro, _m_split = _hpp_intro, _hpp_split  # follow the hpp nomenclature
                _m_inc = [_ for _ in set(_hpp_inc).union(set(_cpp_inc)) if not _.startswith('// Conan::Escape')]
                _m_inc = [_ for _ in _m_inc if not _.startswith('#pragma once')]
                _m_inc = [_ for _ in _m_inc if f'{_mod_name}.hpp' not in _]  # escape self include
                _m_extra = list(set(_hpp_extra).union(set(_cpp_extra)))
                _m_obj = ['\n'] + '@@'.join(_hpp_obj + _cpp_obj).replace('@@', '\n\n\n').split('\n')

                _m_full = _m_intro + _m_inc + _m_split + _m_extra + _m_obj
                with open(k + sep + _mod_name + f'.{_suffix}', 'w', encoding='utf-8') as f:
                    f.write('\n'.join(_m_full))

    def _determine_importable_modules(self):
        _tmp = [f'<{_}>' for _ in self.meta.get('std_modules') if f'<{_}>' in white_list]
        return _tmp + ['"' + _ + '.hpp";' for _ in self.meta.get("user_modules")]

    def build_requirements(self):
        # escape: HET_CMAKE_BUILD_REQUIRE=none keeps the cmake on PATH, a version pins another
        _override = (os.environ.get('HET_CMAKE_BUILD_REQUIRE') or '').strip()
        if _override.lower() == 'none':
            return
        _cmake = _override or self.meta.get('cmake_version')
        # fail here with the fix, rather than inside CMake with a generator name it never heard of
        if str(self.settings.get_safe('compiler')) == 'msvc' and Version(_cmake) < Version(CMAKE_MSVC_FLOOR):
            raise ConanInvalidConfiguration(
                f"cmake/{_cmake} cannot name the Visual Studio generator Conan picks for "
                f"msvc/{self.settings.get_safe('compiler.version')}: CMake {CMAKE_MSVC_FLOOR}+ is required. "
                f"Raise metadata.json 'cmake_version', or set HET_CMAKE_BUILD_REQUIRE to a newer version.")
        self.build_requires(f"cmake/{_cmake}")

    def config_options(self):
        if self.settings.os == "Windows":
            self.options.rm_safe("fPIC")

    def configure(self):
        if self.options.shared:
            self.options.rm_safe("fPIC")

        supported_compilers = {"gcc", "msvc", "clang", "apple-clang", }  # no support for 'Visual Studio' in Conan1.0
        if self.settings.compiler.__str__() in supported_compilers:
            _build_std = self.meta.get("build_cppstd")
            _build_std = "17" if _build_std not in {"17", "20", "23"} else _build_std  # fallback to C++17
            self.settings.compiler.cppstd = _build_std

        self._make_c_compatible()
        self._component_requires()  # fail fast on a bad component graph instead of at package_info time
        self._validate_optional_options()
        self._validate_system_libs()  # same reason: a malformed declaration must not reach a link line
        _profile = self._resolved_build_profile()  # fail fast on a bad profile chain or option
        self._validate_profile_target(_profile)

    def _validate_optional_options(self):
        """Generated options must not collide with the ones this recipe already declares, nor
        with each other: `options.update()` would otherwise overwrite `shared`, or fold two
        backends that picked the same switch name into one.

        生成的选项不得与本配方已有的选项冲突、也不得彼此冲突：否则 `options.update()` 会覆盖
        `shared`，或把两个选了同一个开关名的后端合并成一个。
        """
        _reserved = {'shared', 'fPIC'}
        if _BUILD_PROFILES:
            _reserved.add('build_profile')
        _seen = {}
        for _key, _spec in _OPTIONAL_DEPS.items():
            _option = str(_spec['option']['name'])
            if _option in _reserved:
                raise ConanInvalidConfiguration(
                    f'optional_dependencies.{_key}.option.name is "{_option}", which this recipe '
                    'already declares -- pick another switch name')
            if _option in _seen:
                raise ConanInvalidConfiguration(
                    f'optional_dependencies.{_key} and .{_seen[_option]} both name their option '
                    f'"{_option}" -- one switch would own two dependencies')
            _seen[_option] = _key

        # One package, one table. The schema can describe this but cannot check it (JSON Schema has
        # no "this key is absent from that sibling object"), and a private gate would not travel
        # with the patch, so the recipe refuses it where every consumer can see it.
        #
        # 一个包只属于一张表。schema 能描述却查不了它（JSON Schema 没有「这个键不出现在那个兄弟对象
        # 里」的表达），而私有门禁不会随 patch 走，于是由配方在人人可见的地方拒绝。
        _unconditional = {}
        for _bucket in (self.meta.get("dependencies") or {}).values():
            if isinstance(_bucket, dict):
                for _name in _bucket:
                    _unconditional[str(_name).lower()] = str(_name)
        for _key in _OPTIONAL_DEPS:
            # Lowercased on both sides, exactly like `_optional_state`: a duplicate spelled in
            # another case would otherwise pass here and then be matched (and skipped) there --
            # the "half off" state this rule exists to prevent.
            #
            # 两侧都转小写，与 `_optional_state` 完全一致：换一种大小写的重复声明会在这里放行、却在
            # 那里被匹配到（并被跳过）——正是这条规则要防的"关掉一半"。
            if str(_key).lower() in _unconditional:
                raise ConanInvalidConfiguration(
                    f'metadata.json declares "{_key}" in both the dependency buckets and '
                    "optional_dependencies -- keep one, and let the option own it")

        # Two optional backends that define the same macro with different values would silently keep
        # the last one written: the toolchain applies them in dict order.
        #
        # 两个可选后端定义同名宏、值却不同时，后写的会静默覆盖前者：工具链按字典顺序应用它们。
        _define_owner = {}
        for _key, _spec in _OPTIONAL_DEPS.items():
            for _name, _value in (_spec["option"].get("defines") or {}).items():
                _resolved = str(_value) if str(_value) else "1"
                if _name in _define_owner and _define_owner[_name][0] != _resolved:
                    raise ConanInvalidConfiguration(
                        f"optional_dependencies.{_key} and .{_define_owner[_name][1]} both define "
                        f"{_name} with different values ({_resolved} vs {_define_owner[_name][0]})")
                _define_owner[_name] = (_resolved, _key)

    def _make_c_compatible(self):
        _c_hs = self._file_detector('include', ['h', ], retarget=Path(self.recipe_folder).parent / 'es')
        for (k, v) in _c_hs:
            _f = k + sep + v
            with open(_f, 'r', encoding='utf-8') as f:
                _org_text = f.readlines()
            _has_pragma, _idx = _pragma_in_import(_org_text)
            if _has_pragma:
                _start = ['#pragma once\n', GUARD_IFDEF, 'extern "C" {\n', GUARD_ENDIF]
            else:
                _start = [GUARD_IFDEF, 'extern "C" {\n', GUARD_ENDIF]
            _inner_text = ['    ' + l for i, l in enumerate(_org_text) if i != _idx]
            _end = [GUARD_IFDEF, '}\n', GUARD_ENDIF]
            _new_text = _start + _inner_text + _end

            with open(_f, 'w', encoding='utf-8') as f:
                f.write(''.join(_new_text))

    def _coverage_enabled(self):
        """Whether this run instruments the library; `-c user.het:run_tests=False` narrows metadata for one run."""
        if not self.conf.get('user.het:run_tests', default=True, check_type=bool):
            return False
        return bool(self.meta.get("activate_code_coverage"))

    def _selected_build_profile(self):
        selected = self.options.get_safe("build_profile")
        return "" if selected is None else str(selected)

    def _resolved_build_profile(self):
        return _resolve_build_profile(self.meta, self._selected_build_profile())

    def _validate_profile_target(self, profile):
        """Refuse to compile a target-board profile with the host x86_64 compiler.

        A profile that references an ARM/RISC-V board states a target fact; compiling it with the
        host compiler would produce evidence that looks like a board build but is a host-native
        build with different struct layouts and capacities.  The allowed host exception is the
        default/x86_64 profile; target profiles must be selected with the house cross toolchain
        settings instead.

        拒绝用宿主 x86_64 编译器编译引用 ARM/RISC-V 板型的 profile。板型 profile 是目标事实；
        用宿主编译器编出来的证据看起来像板级构建，实际上是另一套布局/容量的本机构建。允许的
        宿主例外是 default/x86_64 profile；目标 profile 必须用 house 交叉工具链设置选择。
        """
        metadata = profile.get("metadata") if isinstance(profile, dict) else None
        refs = metadata.get("refs") if isinstance(metadata, dict) else None
        if not isinstance(refs, dict):
            return
        board_id = refs.get("board")
        toolchain_id = refs.get("toolchain")
        has_target_ref = isinstance(board_id, str) and bool(board_id)
        if not has_target_ref and not (isinstance(toolchain_id, str) and bool(toolchain_id)):
            return
        host_native = str(self.settings.os) == "Linux" and str(self.settings.arch) == "x86_64"
        if host_native:
            raise ConanInvalidConfiguration(
                f"build profile '{profile.get('id', '?')}' references target board "
                f"'{board_id or '?'}' / toolchain '{toolchain_id or '?'}'; do not compile it "
                "with the x86_64 host compiler -- select the house "
                "arm-toolchain/rv-toolchain cross settings instead")

    def _test_dependencies_enabled(self):
        return bool(self.meta.get("trigger_tests"))

    def _python_bindings_enabled(self):
        return bool(self.meta.get("enable_python_bindings"))

    def _optional_state(self, package):
        """None when `package` is unconditional, else whether the option that owns it is on.

        The option's own value is the answer: `default_options` was generated from
        `option.default`, so a `-o <name>=...` run has already replaced the file's choice.
        """
        _key, _spec = next(((_k, _v) for _k, _v in _OPTIONAL_DEPS.items()
                            if _k.lower() == package.lower()), (None, None))
        if _spec is None:
            return None
        _state = str(self.options.get_safe(_spec['option']['name'])).strip() == 'True'
        if _state and str(_spec.get('source') or 'conancenter').lower() == 'local':
            # Once per package, not once per call: this method is consulted from `requirements()`,
            # from the link-line builder and from the define builder, so a per-call warning said
            # the same thing three times in one build.
            #
            # 每个包说一次，而不是每次调用说一次：本方法会被 `requirements()`、链接行构建和宏构建
            # 各问一遍，逐次输出等于同一次构建里把同一句话说三遍。
            _warned = getattr(self, '_warned_local', None)
            if _warned is None:
                _warned = set()
                self._warned_local = _warned
            if _key not in _warned:
                _warned.add(_key)
                self.output.warning(
                    f'{package} is declared local (`optional_dependencies.{package}.source`), '
                    'so this configuration resolves only where its recipe is available')
        return _state

    @staticmethod
    def _define_flags(spec):
        """`option.defines` reads as macro name to value; an empty value emits a bare -DNAME."""
        return [f'{_name}={_value}' if str(_value) != '' else str(_name)
                for _name, _value in (spec['option'].get('defines') or {}).items()]

    def _baremetal_whitelist(self):
        """Lowercase set: ConanCenter only moved to lowercase names in 2026 H1, so `OpenCV/4.x.x` is legitimate."""
        return {str(_name).lower() for _name in (self.meta.get('baremetal_white_list') or ())}

    def requirements(self):
        _whitelist = self._baremetal_whitelist()
        for req in self.conandata.get('requirements'):
            _pkg = req.split('/')[0]
            if cross_building(self) and self.settings.os == "baremetal":
                if _pkg.lower() not in _whitelist:
                    continue
            if _pkg == 'gtest':
                continue
            if _pkg == 'pybind11' and (not self._python_bindings_enabled() or cross_building(self)):
                continue
            if self._optional_state(_pkg) is False:
                continue
            self.requires(req)

    def layout(self):
        cmake_layout(self)

    def generate(self):
        tc = CMakeToolchain(self)
        tc.variables['C_DEPS'], tc.variables['CPP_DEPS'] = self._preparing_deps_links()
        tc.variables['ENABLE_COVERAGE'] = self._coverage_enabled()
        # Injected through the toolchain, not through a variable the project's CMakeLists has to
        # read: `string(JSON ...)` cannot enumerate an object's keys (measured on CMake 3.28.3 and
        # on the 4.2.3 this project pins -- both answer `invalid mode 'KEYS'`), so a build file
        # that tried would be dead code that configures cleanly and defines nothing. The toolchain
        # route needs no build-file change at all.
        #
        # 通过工具链注入，而不是通过一个需要项目自己的 CMakeLists 去读的变量：`string(JSON ...)`
        # 无法枚举对象的键（在 CMake 3.28.3 与项目钉住的 4.2.3 上都实测，两版都回
        # `invalid mode 'KEYS'`），于是尝试这样做的构建文件会是"配置阶段不报错、却什么宏都不定义"
        # 的死代码。工具链这条路完全不需要改构建文件。
        for _name, _spec in _OPTIONAL_DEPS.items():
            if self._optional_state(_name) is False:
                continue
            for _flag in self._define_flags(_spec):
                _key, _sep, _value = _flag.partition('=')
                # An empty value keeps the meaning the metadata documents -- a bare define, i.e.
                # `1` to the preprocessor. Conan writes `-DNAME=` for an empty string, and that is
                # **not** the same thing: `#if NAME` fails to compile under `NAME=` (measured).
                #
                # 空值保持 metadata 文档承诺的含义——裸定义，即预处理眼里的 `1`。Conan 对空字符串写
                # 的是 `-DNAME=`，那**不是**同一件事：实测 `#if NAME` 在 `NAME=` 下编译失败。
                tc.preprocessor_definitions[_key] = _value if _value else "1"

        profile = self._resolved_build_profile()
        if profile:
            tc.variables['HET_BUILD_PROFILE_ID'] = profile["id"]
            tc.variables['HET_BUILD_PROFILE_HASH'] = profile["hash"]
            tc.variables['HET_BUILD_PROFILE_DEFINES'] = ";".join(
                f"{name}={_build_profile_scalar_text(value, f'defines.{name}')}"
                for name, value in profile["defines"].items()
            )
            tc.extra_cflags.extend(profile["cflags"])
            tc.extra_cxxflags.extend(profile["cxxflags"])
            for name, value in profile["cmake_variables"].items():
                tc.variables[name] = value

        if cross_building(self) and self.settings.os == "baremetal":  # cross build to MCU
            tc.variables["CMAKE_TRY_COMPILE_TARGET_TYPE"] = "STATIC_LIBRARY"
        
        tc.generate()
        deps = CMakeDeps(self)
        deps.generate()

    def _preparing_deps_links(self):
        _common, _c, _cpp, _infra = [self.meta.get('dependencies').get(_) for _ in ['common', 'c', 'cpp', 'infra']]
        _c = {k: v if k not in _common.keys() else list(set(v).union(set(_common.get(k)))) for k, v in _c.items()}
        _cpp = {k: v if k not in _common.keys() else list(set(v).union(set(_common.get(k)))) for k, v in _cpp.items()}

        # An optional dependency joins the bucket it names only while its option is on. It is
        # declared in `optional_dependencies` and nowhere in `dependencies`, so turning the
        # option off needs no removal step: the entry was never there.
        for _name, _spec in _OPTIONAL_DEPS.items():
            if self._optional_state(_name) is False:
                continue
            _bucket = {'c': _c, 'cpp': _cpp}.get(str(_spec.get('bucket') or 'c'), _c)
            _bucket[_name] = list(_spec.get('targets') or [])

        if cross_building(self) and self.settings.os == 'baremetal':
            _whitelist = self._baremetal_whitelist()
            _c, _cpp, _common, _infra = [{k: v for k, v in z.items() if k.lower() in _whitelist}
                                         for z in [_c, _cpp, _common, _infra]]
        else:
            _infra.pop("GTest", None)
            if not self._python_bindings_enabled() or cross_building(self):
                _infra.pop("pybind11", None)

        _infra_deps = [f"{k}@{' '.join(v)}" for k, v in _infra.items()]
        _c_deps = [f"{k}@{' '.join(v)}" for k, v in {**_common, **_c}.items()]
        _cpp_deps = [f"{k}@{' '.join(v)}" for k, v in {**_common, **_cpp}.items()]
        return _c_deps, list(set(_cpp_deps).union(set(_infra_deps)))

    def _component_requires(self):
        # Extra edges between the generated components, declared in metadata.json as {from: [to]}.
        _known = {f"{self.name}_c", f"{self.name}_cpp"}
        _edges = self.meta.get("component_requires") or {}
        if _edges and self.meta.get("is_header"):
            raise ConanInvalidConfiguration(
                "component_requires must stay empty when is_header=true: "
                "a header-only package has no component libraries")
        _normalized = {}
        for _from, _to in _edges.items():
            # A list, never a bare string: the schema says array, and a scalar used to be tolerated
            # here only because nothing else read the key. CMakeLists.txt now derives these edges
            # too, and two readers of one key must not disagree about its shape -- so the shape is
            # enforced once, here, where the error can name the offender.
            #
            # 必须是列表，不能是裸字符串：schema 写的就是数组；以前容忍标量，只是因为没别的东西读这个
            # 键。现在 CMakeLists.txt 也推导这些边，一个键的两个读者不能对它的形状有分歧——所以形状
            # 只在这里判一次，错误还能点出是谁写错了。
            if not isinstance(_to, list):
                raise ConanInvalidConfiguration(
                    f"component_requires: '{_from}' must be a list of component names, not "
                    f"{type(_to).__name__}; write ['{_to}'] instead of '{_to}'")
            _targets = _to
            if _from not in _known or not _targets or any(_t not in _known or _t == _from for _t in _targets):
                raise ConanInvalidConfiguration(
                    f"component_requires: invalid edge '{_from}' -> {_to}; known components are {sorted(_known)}")
            _normalized[_from] = _targets
        # Conan reports a component cycle much later and less clearly, so reject it while configuring.
        for _from, _targets in _normalized.items():
            for _to in _targets:
                if _from in _normalized.get(_to, []):
                    raise ConanInvalidConfiguration(
                        f"component_requires: cycle between '{_from}' and '{_to}'; "
                        "declare exactly one direction")
        return _normalized

    def _validate_system_libs(self):
        """The shape of `system_libs` is enforced once, here: a known component, a known selector,
        and a list of non-empty names.

        The schema says the same thing; this is the check a tree that never runs the schema gate
        still gets, and it can name the offending key. Measured on this repository: all five
        rejections below name the exact cell, which a `jsonschema` message does not.

        形状只在这里判一次：已知组件、已知选择器、非空名字数组。schema 说的是同一件事，这里是
        “从不跑 schema 门禁的树”也能拿到的检查，而且能点出是哪个格子。
        """
        _components = {"c", "cpp"}
        _selectors = {"all", "unix", "linux", "macos", "windows", "baremetal"}
        _raw = self.meta.get("system_libs")
        if _raw is None:
            return
        if not isinstance(_raw, dict):
            raise ConanInvalidConfiguration(
                "system_libs must be an object of component -> {selector: [names]}")
        for _comp, _spec in _raw.items():
            if _comp not in _components:
                raise ConanInvalidConfiguration(
                    f"system_libs.{_comp}: known components are {sorted(_components)}")
            if not isinstance(_spec, dict):
                raise ConanInvalidConfiguration(
                    f"system_libs.{_comp} must be an object of selector -> [names]")
            for _sel, _names in _spec.items():
                if _sel not in _selectors:
                    raise ConanInvalidConfiguration(
                        f"system_libs.{_comp}.{_sel}: known selectors are {sorted(_selectors)}")
                if not isinstance(_names, list) or any(not str(_n).strip() for _n in _names):
                    raise ConanInvalidConfiguration(
                        f"system_libs.{_comp}.{_sel} must be a list of non-empty names")

    def _system_libs(self, component):
        """Names from `metadata.json:system_libs.<component>` for the current configuration.

        One entry answers both 'which platform' (the selector) and 'which names' (the array);
        this only filters. `unix` is this template's alias for the non-Apple Unix C runtime --
        the same set CMake matches with `UNIX AND NOT APPLE` -- so the two carriers cannot
        disagree about a platform; the other selectors are the exact platform.

        `unix` 是模板对“非 Apple 的 Unix C 运行库”的别名（与 CMake 侧的 `UNIX AND NOT APPLE`
        同一个集合），其余选择器就是精确平台。两个载体因此不会对“哪个平台”有分歧。
        """
        _spec = (self.meta.get("system_libs") or {}).get(component) or {}
        _os = str(self.settings.os)
        _active = {"all"}
        if _os in ("Linux", "FreeBSD", "SunOS", "Android"):
            _active.add("unix")
        _alias = {"Linux": "linux", "Macos": "macos", "Windows": "windows",
                  "baremetal": "baremetal"}.get(_os)
        if _alias:
            _active.add(_alias)
        _libs = []
        for _sel, _names in _spec.items():
            if _sel in _active:
                for _name in _names:
                    if _name not in _libs:
                        _libs.append(_name)
        return _libs

    def package_id(self):
        # Fold tools.build:cflags/cxxflags into package_id so each MCU ABI gets its own binary
        for key in ("tools.build:cflags", "tools.build:cxxflags"):
            value = self.conf.get(key, default=None)
            if value:
                self.info.conf.define(key, str(value))
        # A dependency contributes only its *version* to our id by default, so a dependency
        # rebuilt with a different configuration would keep serving the old binary. For the
        # optional backends that silence is expensive: their configuration decides what our own
        # translation units compile (the vendor's float switch gates the body of the adapter), so
        # the stale binary would answer "not implemented" for the new configuration -- measured:
        # the ids stayed equal while the vendor's changed, and a switched-on float path silently
        # stayed off.
        #
        # 依赖默认只把**版本**放进我们的 id，于是依赖换了构建配置仍会继续供给旧二进制。对可选
        # 后端这个沉默很贵：它们的配置决定我们自己翻译单元编进什么（厂商的 float 开关决定适配
        # 器函数体的有无），旧二进制会对着新配置一直回答"未实现"——这是量出来的：我们的 id 不
        # 变而厂商的变了，打开 float 路径后它静默地仍是关的。
        # Matched case-insensitively, exactly like `_optional_state`: the metadata key and the
        # Conan requirement name are allowed to differ in case, and a direct index would then miss
        # silently -- leaving the very staleness this block exists to prevent.
        #
        # 大小写不敏感匹配，与 `_optional_state` 完全一致：元数据键与 Conan 需求名允许大小写不同，
        # 直接索引会静默漏掉——而那正是这段代码存在的理由。
        _optional_keys = {str(_k).lower() for _k in _OPTIONAL_DEPS}
        for _req, _req_info in self.info.requires.items():
            # `_req` is a `Requirement`, whose `__str__` is "name/version, Traits: ..." -- a
            # string comparison against the package name silently never matches, which is the
            # exact failure this block exists to prevent. Measured on Conan 2.25.2:
            # `str(req)` starts with "dep/1.0, Traits: ...", while `req.ref.name` is "dep".
            #
            # `_req` 是 `Requirement`，它的 `__str__` 是「名字/版本, Traits: ...」——拿它去和包名比
            # 会**永远不相等**，而这正是这段代码要防的那种静默失效。Conan 2.25.2 实测：
            # `str(req)` 以「dep/1.0, Traits: ...」开头，而 `req.ref.name` 是「dep」。
            if str(_req.ref.name).lower() in _optional_keys:
                _req_info.full_package_mode()


    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()
        self._validate_built_archives()

    def _validate_built_archives(self):
        # escape Linux/baremetal, two cross-compilation cases (Mach-O/PE have neither readelf nor ELF attributes)
        _non_elf_os = {"Macos", "iOS", "watchOS", "tvOS", "Windows"}
        if str(self.settings.os) in _non_elf_os:
            self.output.info(
                f"[compat:SKIP] os={self.settings.os}: ELF attribute validation "
                "is not applicable (Mach-O/PE target)"
            )
            return

        archive_names = [f"lib{self.name}_c.a", f"lib{self.name}_cpp.a"]
        build_dir = Path(self.build_folder)

        readelf_path = self._find_binutil("readelf")
        ar_path = self._find_binutil("ar")

        reports = []
        failures = []

        for archive_name in archive_names:
            archive_path = build_dir / archive_name
            if not archive_path.exists():
                continue

            report = self._inspect_archive(archive_path, ar_path, readelf_path)
            reports.append(report)

            verdict = self._evaluate_archive_compatibility(report)
            report["verdict"] = verdict
            if not verdict["ok"]:
                failures.append((archive_path, verdict))

        report_path = build_dir / "compatibility_report.json"
        report_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        self.output.info(f"Compatibility report written: {report_path}")

        for report in reports:
            verdict = report["verdict"]
            status = "PASS" if verdict["ok"] else "FAIL"
            self.output.info(
                f"[compat:{status}] {report['archive']} target={verdict['target']} sample={report['sample_object']}"
            )
            self.output.info(f"  attrs: {report['attributes']}")
            self.output.info(f"  summary: {verdict['summary']}")

        if failures:
            details = [f"{path.name}: {verdict['summary']}" for path, verdict in failures]
            raise RuntimeError("Archive compatibility validation failed: " + " | ".join(details))

    def _find_binutil(self, name: str) -> str:
        compiler_conf = self.conf.get("tools.build:compiler_executables", default={}, check_type=dict)
        compiler_path = compiler_conf.get("c") if compiler_conf else None

        candidates = []
        if compiler_path:
            compiler_bin = Path(compiler_path)
            bin_dir = compiler_bin.parent
            prefix = compiler_bin.name
            if prefix.endswith("gcc"):
                prefix = prefix[:-3]
            candidates.append(str(bin_dir / f"{prefix}{name}"))

        resolved = next((candidate for candidate in candidates if Path(candidate).exists()), None)
        if resolved:
            return resolved

        path_tool = shutil.which(name)
        if path_tool:
            return path_tool

        prefixed = shutil.which(f"arm-none-eabi-{name}")
        if prefixed:
            return prefixed

        raise RuntimeError(f"Unable to locate binutil: {name}")

    def _inspect_archive(self, archive_path: Path, ar_path: str, readelf_path: str) -> dict:
        with tempfile.TemporaryDirectory(prefix="smt-compat-") as temp_dir:
            subprocess.run([ar_path, "x", str(archive_path)], cwd=temp_dir, check=True, capture_output=True, text=True)
            members = sorted(Path(temp_dir).glob("*.obj"))
            if not members:
                members = sorted(Path(temp_dir).iterdir())
            if not members:
                raise RuntimeError(f"Archive has no members: {archive_path}")

            sample = self._select_representative_member(members)
            attrs = self._read_elf_attributes(sample, readelf_path)

        return {
            "archive": archive_path.name,
            "sample_object": sample.name,
            "attributes": attrs,
        }

    def _select_representative_member(self, members: list[Path]) -> Path:
        for member in members:
            if "CompilerId" not in member.name:
                return member
        return members[0]

    def _read_elf_attributes(self, obj_path: Path, readelf_path: str) -> dict:
        result = subprocess.run(
            [readelf_path, "-A", str(obj_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        attrs = {}
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line.startswith("Tag_"):
                continue
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            attrs[key.strip()] = value.strip().strip('"')
        return attrs

    def _evaluate_archive_compatibility(self, report: dict) -> dict:
        target_os = str(self.settings.os)
        target_arch = str(self.settings.arch)
        attrs = report["attributes"]

        target = f"{target_os}/{target_arch}"
        if target_os != "baremetal":
            return {
                "ok": True,
                "target": target,
                "summary": "Non-baremetal target: attributes recorded, no MCU ISA restriction enforced.",
            }

        cpu_arch = attrs.get("Tag_CPU_arch", "unknown")
        thumb_isa = attrs.get("Tag_THUMB_ISA_use", "")
        arm_isa = attrs.get("Tag_ARM_ISA_use", "No")
        cpu_arch_profile = attrs.get("Tag_CPU_arch_profile", "")

        expected = {
            "armv6": {"v6-M", "v6S-M"},
            "armv7": {"v7-M", "v7E-M"},
            "armv8_32": {"v8-M.baseline", "v8-M.mainline"},
        }.get(target_arch, set())

        # GCC 11+ may drop the -M suffix from Tag_CPU_arch; both spellings are valid
        expected_bases = {tag.split("-M")[0].split(".")[0] for tag in expected}
        arch_ok = (not expected) or (cpu_arch in expected) or (
            cpu_arch in expected_bases and cpu_arch_profile == "Microcontroller"
        )

        problems = []
        if not arch_ok:
            problems.append(f"Tag_CPU_arch={cpu_arch} not in expected {sorted(expected)}")

        if arm_isa.lower() in {"yes", "1", "true"}:
            problems.append("ARM ISA is enabled, but baremetal Cortex-M targets require Thumb code")

        # v6/v7 report "Thumb-1"/"Thumb-2"; v8-M (Cortex-M23/M33) reports a boolean "Yes"
        if thumb_isa.lower() not in {"yes", "1", "true"} and "Thumb" not in thumb_isa:
            problems.append("Thumb ISA attribute is missing")

        ok = not problems
        if ok:
            summary = f"Archive is compatible with {target}; CPU arch={cpu_arch}, Thumb={thumb_isa}."
        else:
            summary = "; ".join(problems)

        return {
            "ok": ok,
            "target": target,
            "summary": summary,
        }

    def _remove_customized_doc_command(self, tags: list[str] = None):  # maybe no use anymore

        if tags is None:
            tags = [TAG_EXPORTER, TAG_ATTACHER]

        _cpp = self._file_detector('src', ['cpp', ], retarget=Path(self.recipe_folder).parent / 'es')
        _hpp = self._file_detector('include', ['hpp', ], retarget=Path(self.recipe_folder).parent / 'es')

        for (k, v) in (_cpp + _hpp):
            _f = k + sep + v
            with open(_f, 'r', encoding='utf-8') as f:
                _file = f.readlines()
            with open(_f, 'w', encoding='utf-8') as w:
                w.write(''.join(_ for _ in _file if not any(_.startswith(f' * {tag}') for tag in tags)))


    def _module_elements(self, x: list[str], m_name: str):
        # transforms: <lib> -> import <lib>; "lib.hpp" -> import "lib.hpp"

        _flag, _is_import_lines, _splitter = 1, [], 0
        for i, _l in enumerate(x):
            _is_import_lines.append(_flag)
            if _l.strip() == '// Conan::ImportEnd':
                _flag = 0
                _splitter = i + 1

        _import_context = [l for i, l in zip(_is_import_lines, x) if i]
        _other_context = [l for i, l in zip(_is_import_lines, x) if not i]

        _tmp = ['// Conan::Escape ' + _ if _is_valid_import(_, self.importable_modules) else _ for _
                in _import_context[1:-1]]
        _extra = ['import ' + _.split('#include ')[-1].strip() + ';\n' for _ in _tmp if
                  _.startswith('// Conan::Escape ')]
        _intro, _split = ['module;\n', ], [f'export module {m_name};\n', ]

        # drop '\n' in import lines
        _intro, _tmp, _split, _extra = ([_.strip() for _ in _intro], [_.strip() for _ in _tmp],
                                        [_.strip() for _ in _split], [_.strip() for _ in _extra])

        return (_intro, _tmp, _split, _extra, _get_export_objects(_other_context, TAG_EXPORTER) +
                _get_export_objects(_other_context, TAG_ATTACHER))

    def package(self):
        cmake = CMake(self)
        cmake.install()

        report_path = Path(self.build_folder) / "compatibility_report.json"
        if report_path.exists():
            dst = Path(self.package_folder) / "share" / self.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(report_path, dst / report_path.name)

    def package_info(self):
        self.cpp_info.libs = [self.name]
        _c, _cpp = self._preparing_deps_links()

        self.cpp_info.components[f"{self.name}_c"].libs = [f"{self.name}_c"]
        self.cpp_info.components[f"{self.name}_c"].requires = [[_t := _.split('@')[1],
                                                                conan_targets[_t] if _t in conan_targets
                                                                else _t][-1] for _ in _c]
        self.cpp_info.components[f"{self.name}_cpp"].libs = [f"{self.name}_cpp"]
        self.cpp_info.components[f"{self.name}_cpp"].requires = [[_t := _.split('@')[1],
                                                                  conan_targets[_t] if _t in conan_targets
                                                                  else _t][-1] for _ in _cpp]
        # System libraries come from `metadata.json:system_libs.<component>` -- the project says
        # which platform and which linker names. Without this the package is unlinkable by anyone
        # who does not happen to link GTest, whose imported target carries `-lm` and hid the gap.
        # `CMakeLists.txt` links the same entry for the in-tree build and the exported config; this
        # is the Conan-consumer carrier (CMakeDeps reads cpp_info, never the exported config).
        #
        # 系统库来自 `metadata.json:system_libs.<component>`——项目说平台与链接名。少了这一句，
        # 不恰好链了 GTest（其 imported target 带 `-lm`）的人就会拿到一个链不起来的包。
        # `CMakeLists.txt` 把同一个条目链给树内构建与导出配置；这里是 Conan 消费者的载体。
        for _component, _libs in (("c", self._system_libs("c")),
                                  ("cpp", self._system_libs("cpp"))):
            if _libs:
                self.cpp_info.components[f"{self.name}_{_component}"].system_libs = _libs
        # A component may need another component: the edge belongs to the project, not to the recipe.
        for _from, _to in self._component_requires().items():
            self.cpp_info.components[_from].requires += _to

        profile = self._resolved_build_profile()
        if profile:
            definitions = [
                f"{name}={_build_profile_scalar_text(value, f'defines.{name}')}"
                for name, value in profile["defines"].items()
            ]
            definitions.extend([
                f'HET_PROFILE_ID="{profile["id"]}"',
                f'HET_PROFILE_HASH="{profile["hash"]}"',
            ])
            self.cpp_info.defines.extend(definitions)
            for component_name in (f"{self.name}_c", f"{self.name}_cpp"):
                if component_name in self.cpp_info.components:
                    self.cpp_info.components[component_name].defines.extend(definitions)

    @staticmethod
    def _call_syntax_suggestion():
        _content = """
        ============================= Syntax Guide =============================
        1.force 2 blank lines to distinguish global objects;
        2.Use // Conan::ImportStart and // Conan::ImportEnd in beginning,
          wrapping #include lines;
        3.generate_modules_inplace is true in metadata.json can automatically,
          generate modules (ixx, cppm) files;
        4.std_modules and user_modules in metadata.json affect import lines,
        5.std_modules make #include <stdlib> to import <stdlib>; in the right
          order, when 3. is satisfied;
        6.user_modules make #include <usrlib.hpp> to import <usrlib.hpp> in
          the right order, when 3. is satisfied;
        7.multi-lined doxygen /** ... */ with @exporter inside, will export
          associated global object (see 1.) into generated modules;
        8.multi-lined doxygen /** ... */ with @attacher inside, will attach
          associated global object (see 1.) into generated modules;
        9.suffix .h and .c for C; then .hpp and .cpp for C++;
        ============================= Guide Over =============================', 
        """
        print(*_content, sep='\n')
