# Dependencies
find_package(cudf REQUIRED CONFIG)
if(cudf_VERSION VERSION_LESS 26.12)
  message(
    FATAL_ERROR "Sirius requires cuDF 26.12 or newer, found ${cudf_VERSION}")
endif()
find_package(raft REQUIRED CONFIG) # raft must be found before cuvs
find_package(cuvs REQUIRED CONFIG)
find_package(spdlog REQUIRED CONFIG)
find_package(yaml-cpp REQUIRED CONFIG)
# CRoaring is the reference for Iceberg Puffin deletion vectors (portable
# Roaring) and the library duckdb-iceberg decodes them with. The Sirius reader
# parses the format itself; the unit tests check it against CRoaring.
find_package(roaring REQUIRED CONFIG)
find_package(absl REQUIRED CONFIG)
find_package(utf8proc REQUIRED CONFIG)
find_package(PkgConfig REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(ZLIB REQUIRED)
if(VCPKG_BUILD)
  find_package(nixl 1.5.2 EXACT CONFIG REQUIRED)
else()
  include(${CMAKE_CURRENT_LIST_DIR}/sirius-nixl-build.cmake)
endif()

# The static vcpkg build only exports cuvs::cuvs_static; shared cuvs packages
# already provide cuvs::cuvs. Provide the canonical name when it is missing so
# both build paths link cuvs::cuvs the same way below.
if(NOT TARGET cuvs::cuvs)
  add_library(cuvs::cuvs INTERFACE IMPORTED)
  set_target_properties(cuvs::cuvs PROPERTIES INTERFACE_LINK_LIBRARIES
                                              cuvs::cuvs_static)
endif()

# Static NVRTC (vcpkg overlay port). Statically linking the runtime JIT compiler
# keeps libnvrtc.so out of the distributed extension's runtime dependencies.
# Like cuco/nvcomp, this is gated on the vcpkg build: the overlay port provides
# the nvrtc::nvrtc_static target, which simpatico links instead of CUDA::nvrtc
# (see src/compression/simpatico_codegen/CMakeLists.txt). Other builds use
# CUDA::nvrtc for the toolkit's shared library.
if(VCPKG_BUILD)
  find_package(nvrtc CONFIG REQUIRED)
  find_package(nvjitlink CONFIG REQUIRED)
  # FindCUDAToolkit also adds nvJitLink through cuSPARSE's link interface.
  foreach(target CUDA::cusparse CUDA::cusparse_static)
    if(TARGET ${target})
      get_target_property(_cusparse_links ${target} INTERFACE_LINK_LIBRARIES)
      if(_cusparse_links)
        list(TRANSFORM _cusparse_links REPLACE "^CUDA::nvJitLink(_static)?$"
                                               "nvjitlink::nvjitlink_static")
        set_target_properties(${target} PROPERTIES INTERFACE_LINK_LIBRARIES
                                                   "${_cusparse_links}")
      endif()
    endif()
  endforeach()
endif()

# --- cuCollections (cuco) --- #

# libcudf no longer ships its bundled copy. Use an installed cuco package when
# one is found (the vcpkg overlay port, or one the caller provides); otherwise
# fetch the commit cudf is built against. Either way cuco is header-only and
# exposed as cuco::cuco (CCCL comes from cudf).
if(VCPKG_BUILD)
  find_package(cuco CONFIG REQUIRED)
else()
  include(FetchContent)
  set(_cuco_ref 9f69f1f17c1c45a2dc4038c29a26dc42dee9847f)
  FetchContent_Declare(
    cuco
    URL https://github.com/NVIDIA/cuCollections/archive/${_cuco_ref}.tar.gz
    URL_HASH
      SHA256=16e015751eb4a7e7d7c1fa784f0e162395bfaafff89767eae5df393e6bd3d85d
    SOURCE_SUBDIR do-not-build FIND_PACKAGE_ARGS CONFIG)
  FetchContent_MakeAvailable(cuco)
  # The fetched sources are not configured, so define the header-only target.
  if(NOT TARGET cuco::cuco)
    add_library(cuco::cuco INTERFACE IMPORTED)
    set_target_properties(cuco::cuco PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
                                                "${cuco_SOURCE_DIR}/include")
    set(SIRIUS_CUCO_SOURCE_DIR "${cuco_SOURCE_DIR}")
    if(NOT FETCHCONTENT_SOURCE_DIR_CUCO)
      set(SIRIUS_CUCO_SOURCE_REF "${_cuco_ref}")
    endif()
  endif()
endif()

if(VCPKG_BUILD)
  set(_sirius_pkg_config_path "$ENV{PKG_CONFIG_PATH}")
  set(ENV{PKG_CONFIG_PATH}
      "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/lib/pkgconfig:${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/share/pkgconfig:$ENV{PKG_CONFIG_PATH}"
  )
endif()
pkg_check_modules(LIBURING REQUIRED IMPORTED_TARGET liburing)
# The engine no longer calls libcurl (cuCascade's REST transport is io_uring
# based); only the S3 test fixture uploader (test/cpp/utils/s3_backend.cpp)
# does.
if(SIRIUS_BUILD_TESTS)
  if(VCPKG_BUILD)
    # The CMake target includes curl's private static dependencies.
    find_package(CURL CONFIG REQUIRED)
    set(SIRIUS_CURL_TARGET CURL::libcurl)
  else()
    pkg_check_modules(CURL REQUIRED IMPORTED_TARGET libcurl)
    set(SIRIUS_CURL_TARGET PkgConfig::CURL)
  endif()
endif()

if(VCPKG_BUILD)
  set(ENV{PKG_CONFIG_PATH} "${_sirius_pkg_config_path}")
endif()

# Scope dependency options without changing the caller's cache.
block()
set(CUCASCADE_BUILD_TESTS OFF)
set(CUCASCADE_BUILD_BENCHMARKS OFF)
set(CUCASCADE_BUILD_SHARED_LIBS OFF)
set(CUCASCADE_BUILD_STATIC_LIBS ON)
set(CUCASCADE_BUILD_CUDF ON)
set(CUCASCADE_WARNINGS_AS_ERRORS OFF)
# cuCascade io's swappable third-party backends are pointed at the copies Sirius
# already links so both sides of the boundary share one ABI: exec::invocable is
# absl::AnyInvocable (Sirius's type) and moodycamel is duckdb's vendored fork
# (namespace duckdb_moodycamel, target from sirius-duckdb-provider.cmake).
set(CUCASCADE_BUILD_IO ON)
set(CUCASCADE_USE_ABSEIL_INVOCABLE ON)
set(CUCASCADE_MOODYCAMEL_TARGET duckdb::moodycamel)
set(CUCASCADE_MOODYCAMEL_NAMESPACE duckdb_moodycamel)
add_subdirectory(cucascade "${CMAKE_BINARY_DIR}/cucascade" EXCLUDE_FROM_ALL)
endblock()
# cuCascade has no C++ modules; scanning breaks older compiler caches.
# cucascade_io_objects exists only when CUCASCADE_BUILD_IO is ON.
foreach(target cucascade_objects cucascade_cudf_objects
               cucascade_topology_discovery_objects cucascade_io_objects)
  if(TARGET ${target})
    set_target_properties(${target} PROPERTIES CXX_SCAN_FOR_MODULES OFF)
  endif()
endforeach()
foreach(target cucascade_objects cucascade_cudf_objects cucascade_io_objects)
  if(TARGET ${target})
    target_compile_definitions(${target} PRIVATE CCCL_DISABLE_WARPSPEED_SCAN)
  endif()
endforeach()
# Topology discovery gets NVTX only from CUDA::nvtx3, i.e. the toolkit include
# directory. Split toolkits (e.g. conda) install the headers elsewhere. Remove
# once cuCascade looks them up itself.
find_path(SIRIUS_NVTX3_INCLUDE_DIR nvtx3/nvtx3.hpp
          HINTS ${CUDAToolkit_INCLUDE_DIRS})
if(SIRIUS_NVTX3_INCLUDE_DIR)
  target_include_directories(cucascade_topology_discovery_objects SYSTEM
                             PRIVATE "${SIRIUS_NVTX3_INCLUDE_DIR}")
endif()

# Name of the NVTX domain every Sirius range is published into. Derived from the
# project name so it has a single authoritative source; simpatico turns it into
# the SIRIUS_NVTX_DOMAIN_NAME compile definition both include trees consume.
set(SIRIUS_NVTX_DOMAIN_NAME "${PROJECT_NAME}")

# Meld's execution units in place of a pipeline's operators (src/meld). All of
# Meld, not just the decoders Simpatico takes, so it turns Simpatico's Meld
# decoders on as well, which then link the MeldDecoderCompiler built here rather
# than building their own. Off by default; the default pixi environment has the
# MLIR and Arrow it needs.
option(SIRIUS_ENABLE_MELD_UNITS "Run pipelines through Meld's execution units"
       OFF)
# Meld's source tree, by default the meld submodule; name another checkout to
# build against it.
set(SIMPATICO_MELD_SOURCE_DIR
    "${PROJECT_SOURCE_DIR}/meld"
    CACHE PATH "Meld's source tree, for SIMPATICO_ENABLE_MELD")
# Sirius is built and tested against the Meld commit the meld submodule names. A
# checkout that does not contain it is refused; a later one is built with a
# warning.
option(
  SIRIUS_MELD_COMMIT_CHECK
  "Refuse a Meld checkout that does not contain the meld submodule's commit" ON)
if(SIRIUS_ENABLE_MELD_UNITS)
  if(NOT EXISTS "${SIMPATICO_MELD_SOURCE_DIR}/CMakeLists.txt")
    message(
      FATAL_ERROR
        "SIRIUS_ENABLE_MELD_UNITS needs SIMPATICO_MELD_SOURCE_DIR to name Meld's "
        "source tree; '${SIMPATICO_MELD_SOURCE_DIR}' is not one. Check out the "
        "meld submodule: git submodule update --init --depth=1 meld")
  endif()
  if(SIRIUS_MELD_COMMIT_CHECK)
    find_package(Git QUIET)
    set(SIRIUS_MELD_COMMIT "")
    set(_meld_head "")
    if(Git_FOUND)
      # The submodule's entry in the index: "160000 <commit> 0<TAB>meld".
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${PROJECT_SOURCE_DIR}" ls-files --stage
                -- meld
        OUTPUT_VARIABLE _meld_entry
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(_meld_entry MATCHES "^160000 ([0-9a-f]+) ")
        set(SIRIUS_MELD_COMMIT "${CMAKE_MATCH_1}")
      endif()
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${SIMPATICO_MELD_SOURCE_DIR}" rev-parse
                HEAD
        OUTPUT_VARIABLE _meld_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _meld_head_result
        ERROR_QUIET)
      if(NOT _meld_head_result EQUAL 0)
        set(_meld_head "")
      endif()
    endif()
    if(SIRIUS_MELD_COMMIT STREQUAL "")
      message(
        WARNING
          "Sirius: cannot tell which Meld commit the meld submodule names, so "
          "${SIMPATICO_MELD_SOURCE_DIR} is not checked against it")
    elseif(_meld_head STREQUAL "")
      message(
        WARNING
          "Sirius: cannot tell which Meld commit ${SIMPATICO_MELD_SOURCE_DIR} "
          "is; Sirius is pinned to ${SIRIUS_MELD_COMMIT}")
    elseif(NOT _meld_head STREQUAL SIRIUS_MELD_COMMIT)
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${SIMPATICO_MELD_SOURCE_DIR}" merge-base
                --is-ancestor "${SIRIUS_MELD_COMMIT}" HEAD
        RESULT_VARIABLE _meld_contains_pin
        ERROR_QUIET)
      if(NOT _meld_contains_pin EQUAL 0)
        message(
          FATAL_ERROR
            "Sirius is pinned to Meld ${SIRIUS_MELD_COMMIT}, which the checkout "
            "in ${SIMPATICO_MELD_SOURCE_DIR}, at ${_meld_head}, does not contain. "
            "Check it out there (git submodule update meld, for the submodule), "
            "or configure with -DSIRIUS_MELD_COMMIT_CHECK=OFF.")
      endif()
      message(
        WARNING
          "Sirius: Meld in ${SIMPATICO_MELD_SOURCE_DIR} is at ${_meld_head}, "
          "past the ${SIRIUS_MELD_COMMIT} Sirius is pinned to")
    endif()
  endif()
  set(SIMPATICO_ENABLE_MELD
      ON
      CACHE BOOL "Build Meld's decoders beside the NVRTC JIT" FORCE)
  block(PROPAGATE SIRIUS_MELD_INCLUDE_DIRS)
  # Meld is C++20, and the 17 cached for DuckDB would otherwise win over it.
  set(CMAKE_CXX_STANDARD 20)
  set(MELD_INCLUDE_TESTS OFF)
  set(MELD_BUILD_APPS OFF)
  add_subdirectory("${SIMPATICO_MELD_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/meld"
                   EXCLUDE_FROM_ALL)
  # Meld names its headers, and MLIR's, for the whole of its tree rather than
  # for its targets.
  get_directory_property(
    SIRIUS_MELD_INCLUDE_DIRS DIRECTORY "${SIMPATICO_MELD_SOURCE_DIR}"
                                       INCLUDE_DIRECTORIES)
  # The group table over a key range a batch is known to span, which Meld ships
  # beside its libraries rather than in them, and which reads Meld's headers
  # through that tree's directories too.
  add_subdirectory("${SIMPATICO_MELD_SOURCE_DIR}/apps/meld-group-range"
                   "${CMAKE_BINARY_DIR}/meld-group-range" EXCLUDE_FROM_ALL)
  target_include_directories(MeldGroupRange SYSTEM
                             PRIVATE ${SIRIUS_MELD_INCLUDE_DIRS})
  endblock()
  message(
    STATUS "Sirius: Meld's execution units from ${SIMPATICO_MELD_SOURCE_DIR}")
endif()

# Simpatico GPU compression engine Tests disabled here — run them via the
# standalone simpatico_codegen build. Benchmark harness
# (compress_with_plan_benchmark) is built by default.
add_subdirectory(src/compression/simpatico_codegen
                 "${CMAKE_BINARY_DIR}/simpatico_codegen" EXCLUDE_FROM_ALL)

if(VCPKG_BUILD)
  # cucascade's topology discovery gained rmm includes (NUMA capacity
  # detection), so it needs the same vcpkg-over-toolkit include priority as
  # sirius's own rapids consumers: without it GCC drops the duplicated vcpkg -I
  # in favor of the later -isystem, the CUDA toolkit's CCCL wins the search
  # order, and CUDA 12's bundled CCCL (< 3.3) trips rmm's version check. Only
  # the object target compiles TUs; the static wrapper just links the objects.
  if(TARGET cucascade_topology_discovery_objects)
    set_target_properties(cucascade_topology_discovery_objects
                          PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
    target_include_directories(cucascade_topology_discovery_objects BEFORE
                               PRIVATE ${_VCPKG_INC})
  endif()
endif()

add_subdirectory(rust)
