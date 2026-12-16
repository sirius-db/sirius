# Checks how the Sirius package handles a cuDF older than its static component
# needs, from the root of a Sirius checkout:
#
# cmake -P test/cmake/static_cudf_version/test.cmake
cmake_minimum_required(VERSION 3.30.4)

set(sirius "${CMAKE_CURRENT_LIST_DIR}/../../..")
include(CMakePackageConfigHelpers)
string(RANDOM LENGTH 8 run)
set(work "${sirius}/build/static-cudf-version-test-${run}")
set(too_old "Sirius requires cuDF 26.12 or newer, found 26.10.0")

# Stand-ins for the dependencies found before cuDF, and a cuDF that is too old.
file(WRITE "${work}/deps/CUDAToolkitConfig.cmake" "")
file(WRITE "${work}/deps/ThreadsConfig.cmake" "")
file(WRITE "${work}/deps/cudf/cudf-config.cmake" "")
file(WRITE "${work}/deps/cudf/cudf-config-version.cmake"
     "set(PACKAGE_VERSION 26.10.0)\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n")

# Writes a package with the static component, and the shared library if <shared>
# is true. Including the static targets fails the test.
function(write_package dir shared)
  set(CMAKE_INSTALL_PREFIX "${dir}")
  set(SIRIUS_THIRD_PARTY_INSTALL_DIR "${dir}")
  configure_package_config_file(
    "${sirius}/cmake/sirius-config.cmake.in" "${dir}/sirius-config.cmake"
    INSTALL_DESTINATION "${dir}"
    PATH_VARS SIRIUS_THIRD_PARTY_INSTALL_DIR)
  file(COPY "${sirius}/cmake/sirius-static-dependencies.cmake"
       DESTINATION "${dir}")
  file(WRITE "${dir}/sirius-duckdb-revision.cmake" "")
  if(shared)
    file(
      WRITE "${dir}/sirius-targets.cmake"
      "if(NOT TARGET sirius::sirius)\n  add_library(sirius::sirius INTERFACE IMPORTED)\nendif()\n"
    )
  endif()
  file(WRITE "${dir}/sirius-static-targets.cmake"
       "message(FATAL_ERROR \"imported the static targets\")\n")
  file(WRITE "${dir}/sirius-static-targetsCorrosion.cmake" "")
endfunction()
write_package("${work}/static-only" FALSE)
write_package("${work}/shared-and-static" TRUE)

# Finds the package in <package> with <ARGN> as find_package arguments.
# <expected> is the regex the configure output must match, and a configure
# succeeds unless <expected> is the cuDF diagnostic.
function(check name expected package)
  string(MAKE_C_IDENTIFIER "${name}" id)
  set(source "${work}/consumer-${id}")
  list(JOIN ARGN " " arguments)
  file(
    WRITE "${source}/CMakeLists.txt"
    "cmake_minimum_required(VERSION 3.30.4)
project(consumer LANGUAGES NONE)
set(CMAKE_FIND_PACKAGE_PREFER_CONFIG ON)
find_package(sirius ${arguments})
message(STATUS \"sirius_FOUND=\${sirius_FOUND}\")
")
  execute_process(
    COMMAND
      "${CMAKE_COMMAND}" -S "${source}" -B "${source}/build"
      "-Dsirius_DIR=${work}/${package}" "-DCUDAToolkit_DIR=${work}/deps"
      "-DThreads_DIR=${work}/deps" "-Dcudf_DIR=${work}/deps/cudf"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE output)
  set(failed FALSE)
  if(NOT output MATCHES "${expected}")
    set(failed TRUE)
  elseif(expected STREQUAL too_old AND result EQUAL 0)
    set(failed TRUE)
  elseif(NOT expected STREQUAL too_old AND NOT result EQUAL 0)
    set(failed TRUE)
  endif()
  if(failed)
    message(
      FATAL_ERROR
        "${name}: expected '${expected}', exit ${result}, output:\n${output}")
  endif()
  message(STATUS "${name}: ok")
endfunction()

check("static only, required component" "${too_old}" static-only REQUIRED
      COMPONENTS static)
check("static only, quiet component" "sirius_FOUND=0" static-only QUIET
      COMPONENTS static)
check("static only, no component" "${too_old}" static-only REQUIRED)
check("static only, quiet" "sirius_FOUND=0" static-only QUIET)
check("shared, optional component" "sirius_FOUND=1" shared-and-static REQUIRED
      OPTIONAL_COMPONENTS static)
check("shared, quiet component" "sirius_FOUND=0" shared-and-static QUIET
      COMPONENTS static)

file(REMOVE_RECURSE "${work}")
