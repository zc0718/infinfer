cmake_minimum_required(VERSION 3.28)
project(PackageTest C CXX)

# CMake turns an imported target's include dirs into -isystem, and LLVM coverage silently
# drops system headers: a header-only library would then report zero code. Consumer-only.
set(CMAKE_NO_SYSTEM_FROM_IMPORTED TRUE)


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


function(link_to_resources EXECUTE_FILE)
  if(DEFINED RESOURCES_PATH)
    string(REPLACE "\\" "/" RESOURCES_PATH "${RESOURCES_PATH}")
    target_compile_definitions(${EXECUTE_FILE} PRIVATE RESOURCES_PATH="${RESOURCES_PATH}")
  endif()
endfunction()


# One place decides what "--coverage" means, so every consumer instruments and links identically.
function(apply_coverage_flags TARGET_NAME)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
        set(COVERAGE_FLAGS "--coverage" "-O0" "-g")
        set(LINK_FLAGS "--coverage")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(COVERAGE_FLAGS "-fprofile-instr-generate" "-fcoverage-mapping" "-O0" "-g")
        set(LINK_FLAGS "-fprofile-instr-generate")
    else()
        message(FATAL_ERROR "Code coverage not support for compiler: ${CMAKE_CXX_COMPILER_ID}")
    endif()

    target_compile_options(${TARGET_NAME} PRIVATE ${COVERAGE_FLAGS})
    if(LINK_FLAGS)
        target_link_options(${TARGET_NAME} PRIVATE ${LINK_FLAGS})
    endif()
endfunction()


function(apply_unit_coverage U_NAME U_FILE)
    find_package(GTest REQUIRED)
    add_executable(${U_NAME} ${U_FILE})
    link_to_resources(${U_NAME})
    target_link_libraries(${U_NAME} PRIVATE ${MAIN_LIB_TARGET} GTest::gtest)
    gtest_discover_tests(${U_NAME})

    apply_coverage_flags(${U_NAME})
endfunction()


function(enable_main_coverage)
    find_package(GTest REQUIRED)
    include(GoogleTest)

    target_link_libraries(main PRIVATE GTest::gtest)
    enable_testing()
    gtest_discover_tests(main)

    apply_coverage_flags(main)
endfunction()


add_executable(main main.cpp)
link_to_resources(main)


if(TRIGGER_TESTS AND ENABLE_COVERAGE)
    enable_main_coverage()
endif()

if(NOT CXX_DEPS STREQUAL "[]")
    parse_conan_deps(CXX_DEPS PARSED_CXX_DEPS)
    foreach (CXX_ITEM IN LISTS PARSED_CXX_DEPS)
        split_conan_dependency(CXX_ITEM CXX_PKG_NAME CXX_PKG_TARGETS)
        find_package(${CXX_PKG_NAME} REQUIRED)
        target_link_libraries(main PRIVATE ${CXX_PKG_TARGETS})
    endforeach ()
endif()

target_include_directories(main PRIVATE ${${LIB_NAME}_INCLUDE_DIRS})

if(TRIGGER_TESTS)
    find_package(${LIB_NAME} REQUIRED)
    find_package(GTest REQUIRED)
    include(GoogleTest)
    enable_testing()

    # OPTIONAL pure-C consumer: add c_api_validation.c only when a C header is implemented by a C++ core.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/c_api_validation.c")
        message(STATUS "[test] pure-C consumer found: c_api_validation.c "
                       "(linked with the CXX linker; see the U8 note in the repo docs)")
        add_executable(c_api_validation c_api_validation.c)
        set_target_properties(c_api_validation PROPERTIES LINKER_LANGUAGE CXX)
        target_link_libraries(c_api_validation PRIVATE ${MAIN_LIB_TARGET})
        # Strict ISO C: a GNU extension leaking from a public .h fails here, not in a customer build.
        if(NOT MSVC)
            target_compile_options(c_api_validation PRIVATE -pedantic -Wall -Wextra -Werror)
        endif()
        if(ENABLE_COVERAGE)
            apply_coverage_flags(c_api_validation)
        endif()
        add_test(NAME c_api_validation COMMAND c_api_validation)
    endif()

    # OPTIONAL python consumer: runs only when the package really ships a <name>_python module.
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/python/test_python_bindings.py")
      set(PY_CONSUMER_MODULE_DIR "")
      if(${LIB_NAME}_INCLUDE_DIRS)
        list(GET ${LIB_NAME}_INCLUDE_DIRS 0 PY_CONSUMER_INCLUDE)
        get_filename_component(PY_CONSUMER_PACKAGE "${PY_CONSUMER_INCLUDE}" DIRECTORY)
        if(EXISTS "${PY_CONSUMER_PACKAGE}/lib")
          set(PY_CONSUMER_MODULE_DIR "${PY_CONSUMER_PACKAGE}/lib")
        endif()
      endif()
      file(GLOB PY_CONSUMER_MODULES
           "${PY_CONSUMER_MODULE_DIR}/${LIB_NAME}_python*.so"
           "${PY_CONSUMER_MODULE_DIR}/${LIB_NAME}_python*.pyd")
      if(PY_CONSUMER_MODULES)
        # The module's ABI tag names the only interpreter that can import it.
        list(GET PY_CONSUMER_MODULES 0 PY_CONSUMER_MODULE)
        get_filename_component(PY_CONSUMER_MODULE_NAME "${PY_CONSUMER_MODULE}" NAME)
        set(PY_CONSUMER_INTERPRETER "")
        if(PY_CONSUMER_MODULE_NAME MATCHES "cpython-([0-9])([0-9]+)")
          set(PY_CONSUMER_PY "python${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
        elseif(PY_CONSUMER_MODULE_NAME MATCHES "cp([0-9])([0-9]+)")
          set(PY_CONSUMER_PY "python${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
        endif()
        if(DEFINED PY_CONSUMER_PY)
          unset(PY_CONSUMER_PY_PATH CACHE)
          find_program(PY_CONSUMER_PY_PATH NAMES ${PY_CONSUMER_PY})
          if(PY_CONSUMER_PY_PATH)
            set(PY_CONSUMER_INTERPRETER "${PY_CONSUMER_PY_PATH}")
          else()
            message(STATUS "[test] package ships a ${PY_CONSUMER_PY} module; no interpreter on PATH: consumer skipped")
          endif()
        elseif(DEFINED Python_EXECUTABLE)
          set(PY_CONSUMER_INTERPRETER "${Python_EXECUTABLE}")
        else()
          find_package(Python3 COMPONENTS Interpreter REQUIRED)
          set(PY_CONSUMER_INTERPRETER "${Python3_EXECUTABLE}")
        endif()
        if(PY_CONSUMER_INTERPRETER)
          message(STATUS "[test] pybind11 module found: running the python consumer under ${PY_CONSUMER_INTERPRETER}")
          add_test(NAME python_bindings
                   COMMAND ${PY_CONSUMER_INTERPRETER} "${CMAKE_CURRENT_SOURCE_DIR}/test/python/test_python_bindings.py")
          # The conversion entry points are a lazy trampoline into `python/infinfer_import`, which
          # ships beside the module rather than inside it: the importer needs `onnx`, and a C++
          # module that linked it would make every `.infr` consumer pay for a file format they never
          # read. Both directories are on the path so the consumer can exercise that route.
          #
          # 转换入口是对 `python/infinfer_import` 的惰性跳板，那个包随模块一起发货、但不塞进模块：
          # 导入器需要 `onnx`，而一个链了它的 C++ 模块会让每个 `.infr` 消费者为一个他永远不读的
          # 文件格式付钱。两个目录都在路径上，消费者才能走那条路。
          set_tests_properties(python_bindings PROPERTIES
                               ENVIRONMENT "PYTHONPATH=${PY_CONSUMER_MODULE_DIR}:${CMAKE_CURRENT_SOURCE_DIR}/../python")
        endif()
      else()
        message(STATUS "[test] no pybind11 module in the package: python consumer skipped")
      endif()
    endif()
    
    if(NOT ENABLE_COVERAGE)
      file(GLOB_RECURSE TEST_SOURCES_S "test/stress/*.cpp")
      add_executable(stress_tests ${TEST_SOURCES_S})
      link_to_resources(stress_tests)
      target_link_libraries(stress_tests PRIVATE ${MAIN_LIB_TARGET} GTest::gtest)
      gtest_discover_tests(stress_tests)
    endif()

    file(GLOB_RECURSE TEST_SOURCES_U "test/unit/*.cpp")
    if(NOT ENABLE_COVERAGE)
        add_executable(unit_tests ${TEST_SOURCES_U})
        link_to_resources(unit_tests)
        target_link_libraries(unit_tests PRIVATE ${MAIN_LIB_TARGET} GTest::gtest)
        gtest_discover_tests(unit_tests)
    else()
        foreach(U_SOURCE IN LISTS TEST_SOURCES_U)
            get_filename_component(U_NAME ${U_SOURCE} NAME_WE)
            string(SUBSTRING ${U_NAME} 0 5 U_NAME_PREFIX)
            if(U_NAME_PREFIX STREQUAL "ucov_")
                apply_unit_coverage(${U_NAME} ${U_SOURCE})
            endif()
        endforeach()
    endif()
endif()
