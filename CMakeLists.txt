# Downstream contract: CI baseline is 3.28; an older host may lower the floor; the default path is unchanged.
if(DEFINED HET_CMAKE_MIN)
  cmake_minimum_required(VERSION ${HET_CMAKE_MIN})
else()
  cmake_minimum_required(VERSION 3.28)
endif()
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/metadata.json" METADATA_JSON)
string(JSON PROJECT_NAME_VALUE ERROR_VARIABLE json_error GET "${METADATA_JSON}" "name")
string(JSON TARGET_NAMESPACE_VALUE ERROR_VARIABLE json_error GET "${METADATA_JSON}" "target")
string(JSON PROJECT_VERSION_VALUE ERROR_VARIABLE json_error GET "${METADATA_JSON}" "version")
string(JSON BUILD_CPPSTD ERROR_VARIABLE json_error GET "${METADATA_JSON}" "build_cppstd")
string(JSON BUILD_CSTD ERROR_VARIABLE json_error GET "${METADATA_JSON}" "build_cstd")
string(JSON IS_SHARED ERROR_VARIABLE json_error GET "${METADATA_JSON}" "is_shared")
string(JSON IS_HEADER ERROR_VARIABLE json_error GET "${METADATA_JSON}" "is_header")
string(JSON STD_MODULES ERROR_VARIABLE json_error GET "${METADATA_JSON}" "std_modules")
string(JSON ENABLE_PYBIND ERROR_VARIABLE json_error GET "${METADATA_JSON}" "enable_python_bindings")
set(LIB_NAME "${PROJECT_NAME_VALUE}")
if(NOT TARGET_NAMESPACE_VALUE STREQUAL "auto")
    set(PROJECT_NAMESPACE "${TARGET_NAMESPACE_VALUE}")
else()
    set(PROJECT_NAMESPACE "${LIB_NAME}")
endif()
project(${LIB_NAME} LANGUAGES C CXX)

# Coverage is decided once per build and injected by the recipe; it must be read after
# project(), which is when the Conan toolchain that carries it is processed. An instrumented
# library cannot be linked by an uninstrumented consumer, so the two must never disagree.
# Coverage is injected after project(); never mix instrumented and plain consumers; metadata.json is the default.
if(NOT DEFINED ENABLE_COVERAGE)
    string(JSON ENABLE_COVERAGE ERROR_VARIABLE json_error GET "${METADATA_JSON}" "activate_code_coverage")
endif()


function(parse_conan_deps INPUT_VAR OUTPUT_VAR)

    set(INPUT_STR "${${INPUT_VAR}}")

    string(REPLACE "[" "" CLEANED_STR "${INPUT_STR}")
    string(REPLACE "]" "" CLEANED_STR "${CLEANED_STR}")
    string(REPLACE "'" "" CLEANED_STR "${CLEANED_STR}")

    string(REPLACE ", " ";" LIST_ITEMS "${CLEANED_STR}")

    set(RESULT_LIST "")

    foreach(ITEM IN LISTS LIST_ITEMS)
        list(APPEND RESULT_LIST "${ITEM}")
    endforeach()

    set("${OUTPUT_VAR}" "${RESULT_LIST}" PARENT_SCOPE)
endfunction()


function(split_conan_dependency INPUT_STR PACKAGE_NAME TARGETS)

    if(NOT DEFINED ${INPUT_STR} OR "${${INPUT_STR}}" STREQUAL "")
        message(FATAL_ERROR "Input string is empty or undefined")
    endif()

    string(FIND "${${INPUT_STR}}" "@" AT_POS)
    if(AT_POS EQUAL -1)
        message(FATAL_ERROR "Input string does not contain '@': ${${INPUT_STR}}")
    endif()

    string(SUBSTRING "${${INPUT_STR}}" 0 ${AT_POS} PACKAGE_NAME_RAW)

    math(EXPR AFTER_AT_START "${AT_POS} + 1")
    string(SUBSTRING "${${INPUT_STR}}" ${AFTER_AT_START} -1 TARGETS_RAW)

    set("${PACKAGE_NAME}" "${PACKAGE_NAME_RAW}" PARENT_SCOPE)
    set("${TARGETS}" "${TARGETS_RAW}" PARENT_SCOPE)
endfunction()


# Build-profile definitions come from the Conan toolchain as generic variables. Keep them
# PUBLIC/INTERFACE so installed targets carry the same profile view as the library itself.
function(het_apply_build_profile target visibility)
    if(DEFINED HET_BUILD_PROFILE_DEFINES AND NOT "${HET_BUILD_PROFILE_DEFINES}" STREQUAL "")
        foreach(_het_define IN LISTS HET_BUILD_PROFILE_DEFINES)
            if(NOT _het_define STREQUAL "")
                target_compile_definitions(${target} ${visibility} "${_het_define}")
            endif()
        endforeach()
    endif()
    if(DEFINED HET_BUILD_PROFILE_ID AND NOT "${HET_BUILD_PROFILE_ID}" STREQUAL "")
        target_compile_definitions(${target} ${visibility} "HET_PROFILE_ID=\"${HET_BUILD_PROFILE_ID}\"")
    endif()
    if(DEFINED HET_BUILD_PROFILE_HASH AND NOT "${HET_BUILD_PROFILE_HASH}" STREQUAL "")
        target_compile_definitions(${target} ${visibility} "HET_PROFILE_HASH=\"${HET_BUILD_PROFILE_HASH}\"")
    endif()
endfunction()


# GLOB_RECURSE has no PATHS keyword, so build "<root>/<pattern>" to recurse inside that directory only.
function(collect_files out_var root)
    set(_globs "")
    foreach(_pattern IN LISTS ARGN)
        list(APPEND _globs "${root}/${_pattern}")
    endforeach()
    file(GLOB_RECURSE _found
            LIST_DIRECTORIES false
            CONFIGURE_DEPENDS
            ${_globs}
    )
    set(${out_var} "${_found}" PARENT_SCOPE)
endfunction()


# install(FILES) drops the relative directory, so a nested public header would be flattened.
function(install_header_tree headers component)
    foreach(_header IN LISTS headers)
        file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}/include" "${_header}")
        get_filename_component(_rel_dir "${_rel}" DIRECTORY)
        if(_rel_dir)
            install(FILES "${_header}" DESTINATION "include/${_rel_dir}" COMPONENT ${component})
        else()
            install(FILES "${_header}" DESTINATION include COMPONENT ${component})
        endif()
    endforeach()
endfunction()


# define file search mode (can be adjusted according to the project structure)
set(C_HEADER_PATTERNS "*.h")
set(CPP_HEADER_PATTERNS "*.hpp")
set(C_SOURCE_PATTERNS "*.c")
set(CPP_SOURCE_PATTERNS "*.cpp")
set(MODULE_PATTERNS "*.ixx" "*.cppm")


# auto file collection
collect_files(C_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/include" ${C_HEADER_PATTERNS})
collect_files(CPP_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/include" ${CPP_HEADER_PATTERNS})
collect_files(C_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src" ${C_SOURCE_PATTERNS})
collect_files(CPP_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src" ${CPP_SOURCE_PATTERNS})
collect_files(MODULE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/src" ${MODULE_PATTERNS})


# System libraries come from `metadata.json:system_libs.<component>.<selector>`: the project says
# which platform and which linker names, the template only links them. Absent means none, so a
# project that never calls a math function does not get `-lm`. The selectors are this template's
# own vocabulary -- all | unix (the non-Apple Unix C runtime, i.e. CMake's `UNIX AND NOT APPLE`) |
# linux | macos (Darwin) | windows | baremetal (CMAKE_SYSTEM_NAME=Generic, the Conan baremetal
# setting) -- and the recipe maps the same six words onto Conan's `settings.os`, so one entry
# answers both questions a build file used to answer in two places.
#
# system_libs 读自 `metadata.json:system_libs.<component>.<selector>`：项目说平台与链接名，模板只负责
# 链接。缺省就是不链，所以不用数学函数的项目不会白拿 `-lm`。选择器是模板自己的词表（all | unix |
# linux | macos | windows | baremetal），配方把同样六个词接到 Conan 的 `settings.os` 上——一条记录
# 同时回答“哪个平台”和“哪些名字”，而这正是以前要写在两个构建文件里的那两件事。
set(HET_SYS_C_LIBS "")
set(HET_SYS_CPP_LIBS "")
string(JSON HET_SYS_ROOT_TYPE ERROR_VARIABLE HET_SYS_ROOT_ERROR TYPE "${METADATA_JSON}" system_libs)
if(NOT HET_SYS_ROOT_TYPE STREQUAL "OBJECT" AND NOT HET_SYS_ROOT_TYPE MATCHES "NOTFOUND$")
  # present but not an object: a declaration that cannot work must not be silent.
  message(WARNING "system_libs is a ${HET_SYS_ROOT_TYPE}, not an object; ignored")
elseif(HET_SYS_ROOT_TYPE STREQUAL "OBJECT")
  string(JSON HET_SYS_COUNT LENGTH "${METADATA_JSON}" system_libs)
  if(HET_SYS_COUNT GREATER 0)
    math(EXPR HET_SYS_COMP_LAST "${HET_SYS_COUNT} - 1")
    foreach(HET_SYS_COMP_INDEX RANGE 0 ${HET_SYS_COMP_LAST})
      string(JSON HET_SYS_COMP MEMBER "${METADATA_JSON}" system_libs ${HET_SYS_COMP_INDEX})
      if(NOT HET_SYS_COMP STREQUAL "c" AND NOT HET_SYS_COMP STREQUAL "cpp")
        message(WARNING "system_libs.${HET_SYS_COMP}: known components are c, cpp; ignored")
        continue()
      endif()
      string(JSON HET_SYS_COMP_TYPE ERROR_VARIABLE HET_SYS_COMP_ERROR TYPE
              "${METADATA_JSON}" system_libs "${HET_SYS_COMP}")
      if(NOT HET_SYS_COMP_TYPE STREQUAL "OBJECT")
        message(WARNING "system_libs.${HET_SYS_COMP} is a ${HET_SYS_COMP_TYPE}, not an object; ignored")
        continue()
      endif()
      string(JSON HET_SYS_SEL_COUNT LENGTH "${METADATA_JSON}" system_libs "${HET_SYS_COMP}")
      if(HET_SYS_SEL_COUNT GREATER 0)
        math(EXPR HET_SYS_SEL_LAST "${HET_SYS_SEL_COUNT} - 1")
        foreach(HET_SYS_SEL_INDEX RANGE 0 ${HET_SYS_SEL_LAST})
          string(JSON HET_SYS_SEL MEMBER "${METADATA_JSON}" system_libs "${HET_SYS_COMP}" ${HET_SYS_SEL_INDEX})
          set(HET_SYS_MATCH FALSE)
          if(HET_SYS_SEL STREQUAL "all")
            set(HET_SYS_MATCH TRUE)
          elseif(HET_SYS_SEL STREQUAL "unix")
            if(UNIX AND NOT APPLE)
              set(HET_SYS_MATCH TRUE)
            endif()
          elseif(HET_SYS_SEL STREQUAL "linux")
            if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
              set(HET_SYS_MATCH TRUE)
            endif()
          elseif(HET_SYS_SEL STREQUAL "macos")
            if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
              set(HET_SYS_MATCH TRUE)
            endif()
          elseif(HET_SYS_SEL STREQUAL "windows")
            if(WIN32)
              set(HET_SYS_MATCH TRUE)
            endif()
          elseif(HET_SYS_SEL STREQUAL "baremetal")
            if(CMAKE_SYSTEM_NAME STREQUAL "Generic")
              set(HET_SYS_MATCH TRUE)
            endif()
          else()
            message(WARNING "system_libs.${HET_SYS_COMP}.${HET_SYS_SEL}: unknown selector; expected all|unix|linux|macos|windows|baremetal")
          endif()
          if(HET_SYS_MATCH)
            string(JSON HET_SYS_SEL_TYPE ERROR_VARIABLE HET_SYS_SEL_ERROR TYPE
                    "${METADATA_JSON}" system_libs "${HET_SYS_COMP}" "${HET_SYS_SEL}")
            if(NOT HET_SYS_SEL_TYPE STREQUAL "ARRAY")
              message(WARNING "system_libs.${HET_SYS_COMP}.${HET_SYS_SEL} is a ${HET_SYS_SEL_TYPE}, not an array; ignored")
              continue()
            endif()
            string(JSON HET_SYS_LIB_COUNT LENGTH "${METADATA_JSON}" system_libs "${HET_SYS_COMP}" "${HET_SYS_SEL}")
            if(HET_SYS_LIB_COUNT GREATER 0)
              math(EXPR HET_SYS_LIB_LAST "${HET_SYS_LIB_COUNT} - 1")
              foreach(HET_SYS_LIB_INDEX RANGE 0 ${HET_SYS_LIB_LAST})
                string(JSON HET_SYS_LIB GET "${METADATA_JSON}" system_libs "${HET_SYS_COMP}" "${HET_SYS_SEL}" ${HET_SYS_LIB_INDEX})
                if(HET_SYS_LIB STREQUAL "")
                  message(WARNING "system_libs.${HET_SYS_COMP}.${HET_SYS_SEL}[${HET_SYS_LIB_INDEX}] is empty; ignored")
                elseif(HET_SYS_COMP STREQUAL "c")
                  list(APPEND HET_SYS_C_LIBS ${HET_SYS_LIB})
                else()
                  list(APPEND HET_SYS_CPP_LIBS ${HET_SYS_LIB})
                endif()
              endforeach()
            endif()
          endif()
        endforeach()
      endif()
    endforeach()
  endif()
endif()
# `all` and `unix` can both name the same library on Linux; one `-lm` is the intent.
if(HET_SYS_C_LIBS)
  list(REMOVE_DUPLICATES HET_SYS_C_LIBS)
endif()
if(HET_SYS_CPP_LIBS)
  list(REMOVE_DUPLICATES HET_SYS_CPP_LIBS)
endif()


if(IS_HEADER AND ENABLE_PYBIND)
  message(FATAL_ERROR "enable_python_bindings needs compiled sources; header-only (is_header=true) has none")
endif()

if(IS_HEADER)  # header-only package

  add_library(${LIB_NAME} INTERFACE)

  target_include_directories(${LIB_NAME} INTERFACE
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<INSTALL_INTERFACE:include>
  )

  # the only thing a header-only package can enforce on its consumers is the standard
  target_compile_features(${LIB_NAME} INTERFACE cxx_std_${BUILD_CPPSTD})
  het_apply_build_profile(${LIB_NAME} INTERFACE)

  # A header-only package has no component libraries, so both buckets land on the interface target.
  # It is the same data and the same selectors; only the target that carries the link line differs.
  if(HET_SYS_C_LIBS OR HET_SYS_CPP_LIBS)
    target_link_libraries(${LIB_NAME} INTERFACE ${HET_SYS_C_LIBS} ${HET_SYS_CPP_LIBS})
  endif()

  # A header-only package ships no TU, so one probe TU per public header proves it compiles for this toolchain.
  set(HEADER_PROBE_DIR "${CMAKE_CURRENT_BINARY_DIR}/header_probe")
  file(MAKE_DIRECTORY "${HEADER_PROBE_DIR}")
  set(HEADER_PROBES "")
  foreach(HEADER IN LISTS CPP_HEADERS C_HEADERS)
    file(RELATIVE_PATH HEADER_REL "${CMAKE_CURRENT_SOURCE_DIR}/include" "${HEADER}")
    if(HEADER MATCHES "\\.hpp$")
      set(HEADER_SUFFIX ".cpp")
    else()
      set(HEADER_SUFFIX ".c")
    endif()
    string(REPLACE "/" "_" HEADER_FLAT "${HEADER_REL}")
    set(HEADER_PROBE "${HEADER_PROBE_DIR}/probe_${HEADER_FLAT}${HEADER_SUFFIX}")
    file(WRITE "${HEADER_PROBE}" "#include \"${HEADER_REL}\"\n")
    list(APPEND HEADER_PROBES "${HEADER_PROBE}")
  endforeach()

  if(HEADER_PROBES)
    add_library(${LIB_NAME}_header_probe OBJECT ${HEADER_PROBES})
    target_link_libraries(${LIB_NAME}_header_probe PRIVATE ${LIB_NAME})
    # MSVC needs the explicit standard: _Generic is invisible in its default C mode
    set_target_properties(${LIB_NAME}_header_probe PROPERTIES
            C_STANDARD ${BUILD_CSTD}
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
            CXX_STANDARD ${BUILD_CPPSTD}
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
    )
  endif()

  if(NOT CPP_DEPS STREQUAL "[]")
      parse_conan_deps(CPP_DEPS PARSED_CPP_DEPS)
      foreach (CPP_ITEM IN LISTS PARSED_CPP_DEPS)
          split_conan_dependency(CPP_ITEM CPP_PKG_NAME CPP_PKG_TARGETS)
          find_package(${CPP_PKG_NAME} REQUIRED)
          # an INTERFACE library only accepts the INTERFACE keyword here
          target_link_libraries(${LIB_NAME} INTERFACE ${CPP_PKG_TARGETS})
      endforeach ()
  endif()


else()  # general package

  if(WIN32)
      if(IS_SHARED)
          set(IS_SHARED OFF)
          message(WARNING "Shared build is not supported on Windows! use static instead")
      endif()
  endif()

  if(IS_SHARED)
      set(BUILD_TYPE "SHARED")
  else()
      set(BUILD_TYPE "STATIC")
  endif()

  # CMake rejects a library target with no sources, so a single-language project gets a placeholder TU.
  if(NOT C_SOURCES)
      set(_c_placeholder "${CMAKE_CURRENT_BINARY_DIR}/generated/${LIB_NAME}_c_placeholder.c")
      file(WRITE "${_c_placeholder}" "/* placeholder TU: this component has no sources */\ntypedef int library_component_placeholder;\n")
      list(APPEND C_SOURCES "${_c_placeholder}")
  endif()
  if(NOT CPP_SOURCES AND NOT MODULE_FILES)
      set(_cpp_placeholder "${CMAKE_CURRENT_BINARY_DIR}/generated/${LIB_NAME}_cpp_placeholder.cpp")
      file(WRITE "${_cpp_placeholder}" "/* placeholder TU: this component has no sources */\nstruct library_component_placeholder {};\n")
      list(APPEND CPP_SOURCES "${_cpp_placeholder}")
  endif()

  # dynamically create lib targets
  add_library(${LIB_NAME}_c ${BUILD_TYPE} ${C_SOURCES})
  add_library(${LIB_NAME}_cpp ${BUILD_TYPE} ${CPP_SOURCES} ${MODULE_FILES})
  add_library(${LIB_NAME} INTERFACE)

  if(NOT C_DEPS STREQUAL "[]")
      parse_conan_deps(C_DEPS PARSED_C_DEPS)
      foreach (C_ITEM IN LISTS PARSED_C_DEPS)
          split_conan_dependency(C_ITEM C_PKG_NAME C_PKG_TARGETS)
          find_package(${C_PKG_NAME} REQUIRED)
          target_link_libraries(${LIB_NAME}_c PUBLIC ${C_PKG_TARGETS})
      endforeach ()
  endif()

  if(NOT CPP_DEPS STREQUAL "[]")
      parse_conan_deps(CPP_DEPS PARSED_CPP_DEPS)
      foreach (CPP_ITEM IN LISTS PARSED_CPP_DEPS)
          split_conan_dependency(CPP_ITEM CPP_PKG_NAME CPP_PKG_TARGETS)
          find_package(${CPP_PKG_NAME} REQUIRED)
          target_link_libraries(${LIB_NAME}_cpp PUBLIC ${CPP_PKG_TARGETS})
      endforeach()
  endif()

  # Component dependency edges are read from `metadata.json:component_requires` -- the same key the
  # recipe already honours in `package_info()`. Spelling the two libraries out here is a second copy
  # of that fact, and a second copy can drift: with `_c` listed first, a link line put the C archive
  # **before** the C++ one, so an object in the C++ archive that referenced a C symbol was pulled in
  # after the archive defining it had already been scanned. It surfaced only at load time, because
  # a shared object tolerates undefined symbols when it is linked and every executable test
  # happened to reference enough C symbols first.
  #
  # Neither the component names nor the edges are restated below: `LENGTH`/`MEMBER` walk the map, so
  # adding or removing an edge is a metadata-only change. An absent key means no edges, which is the
  # upstream behaviour, and the interface list keeps upstream's own order -- once the edge is a
  # target dependency CMake orders the archives itself, so that order no longer carries meaning.
  #
  # 组件之间的依赖边读自 `metadata.json:component_requires`——配方在 `package_info()` 里用的就是同一个
  # 键。在这里手写两个库等于把同一件事说了第二遍，而第二遍会漂：`_c` 列在前面时，链接行把 C 归档排在
  # C++ 归档**之前**，于是 C++ 归档里某个引用 C 符号的目标文件，在定义它的归档被扫过之后才进来。
  # 它只在加载时暴露，因为共享库链接期允许未定义符号，而每个可执行测试恰好都先引用到了足够的 C 符号。
  #
  # 组件名与边都不在下面复述：用 `LENGTH`/`MEMBER` 遍历那张表，增删一条边就只是改 metadata。键缺失
  # 表示没有边，即上游行为；接口列表保持上游自己的顺序——边一旦成为目标依赖，CMake 自己会排序，
  # 那个顺序不再携带含义。
  string(JSON HET_EDGE_COMPONENT_COUNT ERROR_VARIABLE HET_EDGE_COMPONENT_ERROR
          LENGTH "${METADATA_JSON}" component_requires)
  if(NOT HET_EDGE_COMPONENT_COUNT MATCHES "^[0-9]+$")
    # no component edges declared: nothing to derive. 未声明组件边：无可推导。
    set(HET_EDGE_COMPONENT_COUNT 0)
  endif()
  if(HET_EDGE_COMPONENT_COUNT GREATER 0)
    math(EXPR HET_EDGE_COMPONENT_LAST "${HET_EDGE_COMPONENT_COUNT} - 1")
    foreach(HET_EDGE_COMPONENT_INDEX RANGE 0 ${HET_EDGE_COMPONENT_LAST})
      string(JSON HET_EDGE_COMPONENT MEMBER "${METADATA_JSON}" component_requires ${HET_EDGE_COMPONENT_INDEX})
      # The value must be an array. The recipe refuses anything else while configuring, so a Conan
      # build never reaches this line with a scalar; the guard is for a bare-CMake tree that never
      # went through the recipe, and it warns and skips rather than aborting -- a derived link edge
      # is not worth failing a whole configuration over, but a declaration that silently does
      # nothing is the failure class this whole derivation exists to remove.
      #
      # 值必须是数组。配方在 configure 阶段就会拒绝别的写法，所以走 Conan 的构建到不了这行；
      # 这个守卫是给"没经过配方"的裸 CMake 树的，它**警告后跳过**而不是中止——一条推导出来的链接边
      # 不值得让整个配置失败，但一个"声明了却静默无效"的写法，正是这套推导要消灭的失败类别。
      string(JSON HET_EDGE_TYPE ERROR_VARIABLE HET_EDGE_TYPE_ERROR TYPE
              "${METADATA_JSON}" component_requires "${HET_EDGE_COMPONENT}")
      if(NOT HET_EDGE_TYPE STREQUAL "ARRAY")
        message(WARNING
                "component_requires.${HET_EDGE_COMPONENT} is a ${HET_EDGE_TYPE}, not an array; "
                "the edge is ignored. This tree never went through conanfile.py, which rejects the "
                "same shape -- the warning exists so a declaration that does nothing is not silent.")
        continue()
      endif()
      string(JSON HET_EDGE_COUNT LENGTH "${METADATA_JSON}" component_requires "${HET_EDGE_COMPONENT}")
      if(HET_EDGE_COUNT GREATER 0)
        math(EXPR HET_EDGE_LAST "${HET_EDGE_COUNT} - 1")
        foreach(HET_EDGE_INDEX RANGE 0 ${HET_EDGE_LAST})
          string(JSON HET_EDGE_DEP GET "${METADATA_JSON}" component_requires "${HET_EDGE_COMPONENT}" ${HET_EDGE_INDEX})
          target_link_libraries(${HET_EDGE_COMPONENT} PUBLIC ${HET_EDGE_DEP})
        endforeach()
      endif()
    endforeach()
  endif()

  # `PUBLIC` and not `PRIVATE`: this line is the only way the declared names reach the in-tree
  # build and the `install(EXPORT)` config, exactly as it did when `m` was written here by hand.
  # The recipe sets `cpp_info.components[...].system_libs` from the same `metadata.json` entry for
  # Conan consumers, which read cpp_info and never the exported config -- two carriers, one fact.
  #
  # 用 `PUBLIC` 而不是 `PRIVATE`：这一行是声明的库名到达树内构建与 `install(EXPORT)` 配置的唯一路径，
  # 与当初手写 `m` 时完全一样。配方把同一个 `metadata.json` 条目写进
  # `cpp_info.components[...].system_libs` 供 Conan 消费者使用（CMakeDeps 只读 cpp_info，不读导出的
  # 配置）——两个载体，一份事实。
  if(HET_SYS_C_LIBS)
      target_link_libraries(${LIB_NAME}_c PUBLIC ${HET_SYS_C_LIBS})
  endif()
  if(HET_SYS_CPP_LIBS)
      target_link_libraries(${LIB_NAME}_cpp PUBLIC ${HET_SYS_CPP_LIBS})
  endif()

  target_link_libraries(${LIB_NAME} INTERFACE ${LIB_NAME}_c ${LIB_NAME}_cpp)

  if(WIN32)
      set(LIB_CXX_PREFIX "")
  else()
      set(LIB_CXX_PREFIX "lib")
  endif()

  set_target_properties(${LIB_NAME}_c PROPERTIES
          C_STANDARD ${BUILD_CSTD}
          C_STANDARD_REQUIRED ON
          C_EXTENSIONS OFF
          PREFIX "${LIB_CXX_PREFIX}"
          OUTPUT_NAME "${LIB_NAME}_c"
  )

  set_target_properties(${LIB_NAME}_cpp PROPERTIES
          CXX_STANDARD ${BUILD_CPPSTD}
          CXX_STANDARD_REQUIRED ON
          CXX_EXTENSIONS OFF
          PREFIX "${LIB_CXX_PREFIX}"
          OUTPUT_NAME "${LIB_NAME}_cpp"
  )

  target_include_directories(${LIB_NAME}_c PUBLIC
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<INSTALL_INTERFACE:include>
  )

  target_include_directories(${LIB_NAME}_cpp PUBLIC
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<INSTALL_INTERFACE:include>
  )

  het_apply_build_profile(${LIB_NAME}_c PUBLIC)
  het_apply_build_profile(${LIB_NAME}_cpp PUBLIC)


  # 交叉编译（MCU 裸机 / Linux 目标板）没有 libgcov 运行时，插桩会导致 __gcov_init/__gcov_exit 等符号未定义；覆盖率只对本机测试构建生效。
  if(ENABLE_COVERAGE AND NOT CMAKE_CROSSCOMPILING)
      if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
          set(COVERAGE_FLAGS "--coverage" "-O0" "-g")
          set(LINK_FLAGS "--coverage")
      elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
          set(COVERAGE_FLAGS "-fprofile-instr-generate" "-fcoverage-mapping" "-O0" "-g")
          # -fprofile-instr-generate is a driver flag: the LLVM runtime is linked only with the flag on the link line.
          set(LINK_FLAGS "-fprofile-instr-generate")
      else()
          message(FATAL_ERROR "Code coverage not support for compiler: ${CMAKE_CXX_COMPILER_ID}")
      endif()


      target_compile_options(${LIB_NAME}_c PRIVATE ${COVERAGE_FLAGS})
      target_compile_options(${LIB_NAME}_cpp PRIVATE ${COVERAGE_FLAGS})

      # Applies to GNU (--coverage) and Clang (-fprofile-instr-generate) alike.
      if(LINK_FLAGS)
          target_link_options(${LIB_NAME}_c PRIVATE ${LINK_FLAGS})
          target_link_options(${LIB_NAME}_cpp PRIVATE ${LINK_FLAGS})
      endif()

  endif()


  # module features are fully activated in C++23 or greater
  if(BUILD_CPPSTD VERSION_GREATER_EQUAL 23)

      set_source_files_properties(${MODULE_FILES} PROPERTIES LANGUAGE CXX)

      if(MSVC)
          list(FILTER MODULE_FILES INCLUDE REGEX "\\.ixx$")
      else()
          list(FILTER MODULE_FILES INCLUDE REGEX "\\.cppm$")
      endif()

      if(MSVC)

          target_compile_options(${LIB_NAME}_cpp PRIVATE
                  "$<$<VERSION_GREATER_EQUAL:${BUILD_CPPSTD},23>:/std:c++latest>"
                  "$<$<VERSION_LESS:${BUILD_CPPSTD},23>:/std:c++${BUILD_CPPSTD}>"
          )

          set(MODULE_INTERFACE_FILES "")
          foreach(file IN LISTS MODULE_FILES)
              if(file MATCHES "\\.ixx$")
                  list(APPEND MODULE_INTERFACE_FILES ${file})
              endif()
          endforeach()
          set_source_files_properties(${MODULE_INTERFACE_FILES} PROPERTIES COMPILE_OPTIONS "/interface")

      elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")

          target_compile_options(${LIB_NAME}_cpp PRIVATE
                  -fmodules-ts
                  $<$<CXX_COMPILER_ID:Clang>:-fimplicit-module-maps>
          )

          if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND STD_MODULES)

              separate_arguments(STD_MODULES_LIST NATIVE_COMMAND "${STD_MODULES}")
              set(GCM_CACHE_DIR "${CMAKE_BINARY_DIR}/gcm.cache")
              file(MAKE_DIRECTORY ${GCM_CACHE_DIR})

              set(STD_GCM_FILES)
              foreach(module IN LISTS STD_MODULES_LIST)
                  add_custom_command(
                          OUTPUT "${GCM_CACHE_DIR}/${module}.gcm"
                          COMMAND ${CMAKE_CXX_COMPILER}
                          -fmodules-ts
                          -x c++-system-header
                          ${module}
                          COMMENT "Pre-compiling system module: ${module}"
                          VERBATIM
                  )
                  list(APPEND STD_GCM_FILES "${GCM_CACHE_DIR}/${module}.gcm")
              endforeach()

              add_custom_target(precompile_std_modules ALL DEPENDS ${STD_GCM_FILES})
              add_dependencies(${LIB_NAME}_cpp precompile_std_modules)

              target_compile_options(${LIB_NAME}_cpp PRIVATE
                      "-fmodules-cache-path=${GCM_CACHE_DIR}"
              )
          endif()

      endif()

  else()
      message(STATUS "C++ standard ${BUILD_CPPSTD} < 23, disabling module support")
  endif()

  if(ENABLE_PYBIND AND CMAKE_CROSSCOMPILING)
    # A pybind11 module needs the host CPython to build and import, which a cross toolchain lacks.
    message(STATUS "Python bindings skipped: cross-compiling for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}")
  elseif(ENABLE_PYBIND)
    set(PYTHON_MODULE_NAME "${LIB_NAME}_python")

    find_package(pybind11 CONFIG REQUIRED)
    set(PYTHON_BINDINGS_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/api/python_bindings.cpp")

    if(NOT EXISTS "${PYTHON_BINDINGS_SOURCE}")
      message(FATAL_ERROR "Python bindings enabled but source file missing: ${PYTHON_BINDINGS_SOURCE}")
    endif()

    set(PY_TARGET_INTERNAL "${LIB_NAME}_py_internal")
    pybind11_add_module(${PY_TARGET_INTERNAL} ${PYTHON_BINDINGS_SOURCE})
    target_link_libraries(${PY_TARGET_INTERNAL} PRIVATE ${LIB_NAME})

    # Under coverage the module links instrumented archives and needs the coverage runtime too.
    if(ENABLE_COVERAGE AND NOT CMAKE_CROSSCOMPILING AND LINK_FLAGS)
      target_link_options(${PY_TARGET_INTERNAL} PRIVATE ${LINK_FLAGS})
    endif()

    set_target_properties(${PY_TARGET_INTERNAL} PROPERTIES
      OUTPUT_NAME "${PYTHON_MODULE_NAME}"
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )

    install(TARGETS ${PY_TARGET_INTERNAL}
      LIBRARY DESTINATION lib
      COMPONENT python_bindings
    )

    # A python companion package, if the project has one, ships with the bindings: the metadata knob
    # says the module belongs in the deliverable, and a module whose `.py` half is missing from the
    # package is a module the caller cannot use. The rule names **no** package -- every `.py` under
    # `api/` is installed beside the module with its relative directory kept -- so a downstream
    # decides its own layout and this file stays the template's, not one project's.
    #
    # 如果项目有 **Python 伴随包**，它随绑定一起发：metadata 里的开关说模块属于交付物，而少了
    # `.py` 那一半的模块是调用方用不了的模块。这条规则**不点名任何包**——`api/` 下每个 `.py`
    # 按相对目录装到模块旁边——于是下游自己决定布局，而这个文件保持模板身份而不是某一个项目的。
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/api")
      install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/api/"
        DESTINATION lib
        COMPONENT python_bindings
        FILES_MATCHING PATTERN "*.py"
      )
    endif()

    message(STATUS "Python module '${PYTHON_MODULE_NAME}' will be built")
  else()
    message(STATUS "Python bindings disabled")
  endif()

  if(SHARED_MSG)
      message(STATUS "${SHARED_MSG} use static instead!")
  endif()

endif()


# install targets
if(IS_HEADER)
  set(INSTALL_TARGETS ${LIB_NAME})
else()
  set(INSTALL_TARGETS ${LIB_NAME}_c ${LIB_NAME}_cpp ${LIB_NAME})
endif()

install(TARGETS ${INSTALL_TARGETS}
        EXPORT ${LIB_NAME}Targets
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin
)

# Public headers keep their tree: a flat include/ installs as before, a nested one keeps its relative path.
install_header_tree("${C_HEADERS}" c_headers)

install_header_tree("${CPP_HEADERS}" cpp_headers)

install(EXPORT ${LIB_NAME}Targets
        FILE ${LIB_NAME}Config.cmake
        NAMESPACE ${PROJECT_NAMESPACE}::
        DESTINATION lib/cmake/${LIB_NAME}
)
