# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

# Run from the checkout: pixi run cmake -P test/cmake/duckdb_free/test.cmake
cmake_minimum_required(VERSION 3.30.4)
find_program(ninja NAMES ninja REQUIRED)
set(CXX "$ENV{CXX}")
if(NOT CXX)
  set(CXX c++)
endif()
set(CHECKER "${CMAKE_CURRENT_LIST_DIR}/check_headers.cmake")
string(RANDOM LENGTH 12 run)
get_filename_component(
  work "${CMAKE_CURRENT_LIST_DIR}/../../../build/duckdb free-${run}" ABSOLUTE)
message(STATUS "DuckDB header fixtures: ${work}")

# Write a file beneath the scratch directory.
function(write name contents)
  file(WRITE "${work}/${name}" "${contents}")
endfunction()
write("vendored [sdk]/src/include/duckdb.h" "#define REVISION_ONE 1\n")
write("vendored [sdk]/src/include/duckdb.hpp" "#define REVISION_ONE 1\n")
write("vendored [sdk]/src/include/duckdb_v2.h" "#define REVISION_ONE 1\n")
write("bundled revision/src/include/duckdb_v2.h" "#define REVISION_TWO 1\n")
write("sdk headers/allowed.hpp" "#pragma once\n")
write("sdk headers/sirius/duckdb.h" "#pragma once\n")
write("sdk headers/sirius/duckdb.hpp" "#pragma once\n")
write(
  build.ninja
  "rule compile
  command = ${CXX} -MD -MF $out.d -isystem \"sdk headers\" -c $in -o $out
  depfile = $out.d
  deps = gcc
build test$ object.o: compile test.cpp
build second$ object.o: compile second.cpp
")

# Compile a source into a fresh Ninja dependency record.
function(compile source)
  write(test.cpp "${source}")
  # Force a fresh record without depending on filesystem timestamp resolution.
  file(REMOVE "${work}/test object.o")
  execute_process(
    COMMAND "${ninja}" "test object.o" ${ARGN}
    WORKING_DIRECTORY "${work}" COMMAND_ERROR_IS_FATAL ANY
    OUTPUT_QUIET)
endfunction()

# Expect success, or a rejection containing every listed diagnostic fragment.
function(check expected)
  set(objects "test object.o")
  if(ARGN)
    set(objects "${ARGN}")
  endif()
  execute_process(
    COMMAND
      "${CMAKE_COMMAND}" "-DNINJA=${ninja}"
      "-DROOTS=vendored [sdk];${work}/bundled revision"
      "-DINCLUDES=sdk headers;${work}/sdk headers" "-DOBJECTS=${objects}" -P
      "${CHECKER}"
    WORKING_DIRECTORY "${work}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)
  string(REGEX REPLACE "[ \t\r\n]+" " " diagnostic "${output}${error}")
  if(expected STREQUAL "accepted")
    if(NOT result STREQUAL "0")
      message(FATAL_ERROR "Expected acceptance: ${diagnostic}")
    endif()
  else()
    if(NOT result STREQUAL "1")
      message(FATAL_ERROR "Expected exit 1, got ${result}: ${diagnostic}")
    endif()
    foreach(fragment IN LISTS expected)
      string(FIND "${diagnostic}" "${fragment}" position)
      if(position EQUAL -1)
        message(FATAL_ERROR "Missing '${fragment}': ${diagnostic}")
      endif()
    endforeach()
  endif()
  message(STATUS "Passed: ${expected}")
endfunction()

compile(
  "#include <allowed.hpp>\n#include <sirius/duckdb.h>\n#include <sirius/duckdb.hpp>\n"
)
check(accepted)
foreach(header IN ITEMS duckdb/common.hpp duckdb.hpp)
  write("sdk headers/${header}" "#pragma once\n")
  write("sdk headers/allowed.hpp" "#include <${header}>\n")
  compile("#include <allowed.hpp>\n")
  check("includes DuckDB:;sdk headers/${header}")
endforeach()
foreach(root IN ITEMS "vendored [sdk]" "bundled revision")
  write("${root}/private.hpp" "#pragma once\n")
  compile("#include \"${root}/private.hpp\"\n")
  check("includes DuckDB:;${root}/private.hpp")
  file(READ "${work}/${root}/src/include/duckdb_v2.h" contents)
  write("sdk headers/vendor/duckdb_v2.h" "${contents}")
  compile("#include <vendor/duckdb_v2.h>\n")
  check("includes DuckDB:;vendor/duckdb_v2.h")
endforeach()
file(CREATE_LINK "${work}/vendored [sdk]/private.hpp"
     "${work}/sdk headers/alias.hpp" SYMBOLIC)
compile("#include <alias.hpp>\n")
check("includes DuckDB:;sdk headers/alias.hpp")
write("dependency/duckdb.h" "#pragma once\n")
write("dependency/duckdb/types.hpp" "#pragma once\n")
compile("#include \"dependency/duckdb/types.hpp\"\n")
check("includes DuckDB:;dependency/duckdb/types.hpp")
file(REMOVE "${work}/dependency/duckdb.h")
file(MAKE_DIRECTORY "${work}/dependency/duckdb.h")
check(accepted)
write("second.cpp" "#include <duckdb.hpp>\n")
compile("#include <duckdb.hpp>\n" "second object.o")
check(
  "test object.o includes DuckDB:;second object.o includes DuckDB:;duckdb.hpp"
  "${work}/test object.o" "${work}/second object.o")
compile("#include <sirius/duckdb.hpp>\n")
file(REMOVE "${work}/sdk headers/sirius/duckdb.hpp")
check("missing compiler input;sirius/duckdb.hpp")
compile("int fixture;\n")
file(REMOVE "${work}/test object.o")
check("missing or stale compiler dependencies;test object.o")
compile("int fixture;\n")
file(REMOVE "${work}/.ninja_deps")
check("missing or stale compiler dependencies;test object.o")
file(REMOVE_RECURSE "${work}")
