find_package(Catch2 3 REQUIRED CONFIG)

if(CMAKE_GENERATOR STREQUAL "Ninja")
  add_subdirectory(test/cmake/duckdb_free)
endif()

# BFD scans archives in link order, exposing missing plan-builder linker roots.
add_executable(c_substrait_consumer EXCLUDE_FROM_ALL
               test/cmake/installed_consumer/substrait.c)
target_include_directories(c_substrait_consumer PRIVATE test/cpp/plan)
target_link_libraries(c_substrait_consumer PRIVATE sirius_core)
set_target_properties(
  c_substrait_consumer
  PROPERTIES C_STANDARD 99
             C_STANDARD_REQUIRED ON
             C_EXTENSIONS OFF
             LINKER_LANGUAGE CXX
             LINKER_TYPE BFD)

add_executable(sirius_unittest ${TEST_SOURCES} src/sirius_extension_entry.cpp
                               test/cpp/utils/sirius_extension_loader.cpp)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND SIRIUS_ENABLE_PAIMON_SDK)
  target_sources(sirius_unittest
                 PRIVATE test/cpp/integration/test_paimon_e2e.cpp)
  # Only the planner probes for legacy SDKs. Standalone qualification uses the
  # pinned descriptor SDK and must still build the oracle.
  if(NOT DEFINED SIRIUS_PAIMON_SPLIT_DESCRIPTOR
     OR SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
    target_sources(sirius_unittest
                   PRIVATE test/cpp/scan/test_paimon_sdk_oracle.cpp)
  endif()
  if(SIRIUS_PAIMON_SPLIT_DESCRIPTOR
     AND SIRIUS_PAIMON_NATIVE_SCAN
     AND SIRIUS_PAIMON_DV
     AND SIRIUS_PAIMON_MOR)
    target_sources(sirius_unittest
                   PRIVATE test/cpp/scan/test_paimon_read_plan.cpp)
  endif()
endif()
# Stock SDK tests can run independently of the native planner.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND SIRIUS_ENABLE_PAIMON_SDK
   AND NOT TARGET Paimon::paimon_shared)
  find_package(Paimon CONFIG REQUIRED)
  target_link_libraries(sirius_unittest Paimon::paimon_shared)
  target_compile_definitions(
    sirius_unittest
    PRIVATE
      SIRIUS_PAIMON_LOCAL_MODULE="$<TARGET_FILE:Paimon::paimon_local_file_system_shared>"
      SIRIUS_PAIMON_AVRO_MODULE="$<TARGET_FILE:Paimon::paimon_avro_file_format_shared>"
      SIRIUS_PAIMON_PARQUET_MODULE="$<TARGET_FILE:Paimon::paimon_parquet_file_format_shared>"
  )
endif()
# Export DuckDB's host API for third-party extensions such as Iceberg.
set_target_properties(sirius_unittest PROPERTIES ENABLE_EXPORTS ON)
# Load Sirius in a DuckDB-only host to avoid a second embedded engine copy.
add_executable(sirius_extension_host test/cpp/utils/duckdb_extension_host.cpp)
target_link_libraries(sirius_extension_host PRIVATE Catch2::Catch2WithMain
                                                    sirius::duckdb_dependency)
sirius_link_duckdb_extensions(sirius_extension_host PRIVATE)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(sirius_extension_host
                 PRIVATE test/cpp/integration/test_paimon_signed_cpu.cpp)
endif()
target_include_directories(sirius_extension_host
                           PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/test/cpp")
target_compile_definitions(
  sirius_extension_host
  PRIVATE SIRIUS_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(
  sirius_extension_host
  PROPERTIES ENABLE_EXPORTS ON
             CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")
add_dependencies(sirius_unittest sirius_extension_host)

# Compile the public API test separately so engine tests remain C++20.
add_library(
  sirius_public_api_test OBJECT
  test/cpp/config/test_context_config.cpp
  test/cpp/config/test_public_arrow_includes.cpp
  test/cpp/config/test_public_context.cpp
  test/cpp/config/public_arrow_reader.c
  test/cpp/object_store_scope/test_cpp_object_store.cpp
  test/cpp/plan/test_cpp_substrait.cpp
  test/cpp/plan/substrait.c)
target_compile_features(sirius_public_api_test PRIVATE cxx_std_23)
target_compile_definitions(sirius_public_api_test
                           PRIVATE CCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER)
set_target_properties(
  sirius_public_api_test
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             C_STANDARD 99
             C_STANDARD_REQUIRED ON
             C_EXTENSIONS OFF)
target_include_directories(
  sirius_public_api_test BEFORE
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test/cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
          ${SIRIUS_DUCKDB_SOURCE_DIR}/src/include)
target_link_libraries(sirius_public_api_test PRIVATE sirius_core Catch2::Catch2)
if(VCPKG_BUILD)
  set_target_properties(sirius_public_api_test
                        PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  target_include_directories(sirius_public_api_test BEFORE
                             PRIVATE ${_VCPKG_INC})
endif()
target_sources(sirius_unittest PRIVATE $<TARGET_OBJECTS:sirius_public_api_test>)

# Test variant of the connector registry: the same translation unit compiled
# with the test-connector override seam. Linking the object ahead of sirius_core
# keeps the archive's production object out of the test executable; production
# libraries never see the seam.
add_library(sirius_connector_registry_test OBJECT
            src/planner/connector_registry.cpp)
target_compile_definitions(
  sirius_connector_registry_test
  PRIVATE SIRIUS_TEST_CONNECTOR_OVERRIDES
          CCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER)
set_target_properties(
  sirius_connector_registry_test
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON)
target_include_directories(
  sirius_connector_registry_test BEFORE
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(sirius_connector_registry_test PRIVATE sirius_core
                                                             duckdb_static)
if(VCPKG_BUILD)
  set_target_properties(sirius_connector_registry_test
                        PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  target_include_directories(sirius_connector_registry_test BEFORE
                             PRIVATE ${_VCPKG_INC})
endif()
target_sources(sirius_unittest
               PRIVATE $<TARGET_OBJECTS:sirius_connector_registry_test>)
target_compile_definitions(sirius_unittest
                           PRIVATE SIRIUS_TEST_CONNECTOR_OVERRIDES)

# Compile the pin driver with a calling-thread-only staging failure hook for
# regression tests. Production libraries keep the hook-free archive object.
add_library(sirius_pin_table_test OBJECT src/pin_table.cpp)
target_compile_definitions(
  sirius_pin_table_test
  PRIVATE SIRIUS_TEST_PIN_STAGING_OVERRIDES CCCL_DISABLE_WARPSPEED_SCAN
          CCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER)
set_target_properties(
  sirius_pin_table_test
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON)
target_include_directories(
  sirius_pin_table_test BEFORE
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
          ${CMAKE_CURRENT_SOURCE_DIR}/src/compression/simpatico_codegen/src)
target_link_libraries(sirius_pin_table_test PRIVATE sirius_core duckdb_static)
if(VCPKG_BUILD)
  set_target_properties(sirius_pin_table_test PROPERTIES NO_SYSTEM_FROM_IMPORTED
                                                         ON)
  target_include_directories(sirius_pin_table_test BEFORE PRIVATE ${_VCPKG_INC})
endif()
target_sources(sirius_unittest PRIVATE $<TARGET_OBJECTS:sirius_pin_table_test>)
target_compile_definitions(sirius_unittest
                           PRIVATE SIRIUS_TEST_PIN_STAGING_OVERRIDES)

if(VCPKG_BUILD)
  set_target_properties(sirius_unittest PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  target_include_directories(sirius_unittest BEFORE PRIVATE ${_VCPKG_INC})
endif()

# Prefer our Catch2 compatibility header over package-provided shims.
target_include_directories(
  sirius_unittest BEFORE
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/test/cpp>)

target_include_directories(
  sirius_unittest
  PRIVATE
    ${SIRIUS_DUCKDB_SOURCE_DIR}/test/include
    ${SIRIUS_DUCKDB_SOURCE_DIR}/third_party/catch
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/compression/simpatico_codegen/src>
)

if(SIRIUS_ENABLE_MELD_UNITS)
  target_sources(
    sirius_unittest
    PRIVATE test/cpp/meld/test_meld_plan_writer.cpp
            test/cpp/meld/test_meld_unit.cpp
            test/cpp/meld/test_meld_units_integration.cpp
            test/cpp/meld/test_meld_units_tpch.cpp)
endif()

target_link_libraries(
  sirius_unittest
  sirius_core
  duckdb_static
  ZLIB::ZLIB
  Catch2::Catch2
  ${SIRIUS_CURL_TARGET}
  ${CMAKE_DL_LIBS})

target_include_directories(
  sirius_unittest BEFORE
  PRIVATE ${SIRIUS_SUBSTRAIT_DIR}/src/include
          ${SIRIUS_SUBSTRAIT_DIR}/third_party
          ${SIRIUS_SUBSTRAIT_DIR}/third_party/substrait)

sirius_link_duckdb_extensions(sirius_unittest)

# A fresh-process helper for NVTX startup tests. A shared test context can cache
# domain handles and mask first-domain capture bugs.
add_executable(sirius_nvtx_startup test/telemetry/nvtx_startup.cpp)
target_link_libraries(sirius_nvtx_startup sirius_core duckdb_static ZLIB::ZLIB)
target_sources(
  sirius_nvtx_startup PRIVATE src/sirius_extension_entry.cpp
                              test/cpp/utils/sirius_extension_loader.cpp)
target_include_directories(
  sirius_nvtx_startup
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)
target_link_options(sirius_nvtx_startup PRIVATE
                    "LINKER:--allow-multiple-definition")
set_target_properties(
  sirius_nvtx_startup
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")
add_dependencies(sirius_unittest sirius_nvtx_startup)

# DuckDB unity builds emit strong symbols for static constexpr members that
# conflict with inline definitions from headers included in test files. Observe
# the actual wait point in handoff tests without changing production code.
target_link_options(
  sirius_unittest PRIVATE "LINKER:--allow-multiple-definition"
  "LINKER:--wrap=cudaEventSynchronize" "LINKER:--wrap=cudaStreamSynchronize")

# CUDA fault injection is isolated from the ordinary unit-test executable: an
# armed fault must never intercept unrelated test teardown synchronization.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(
    sirius_cuda_fault_test
    test/cpp/operator/test_dynamic_filter_readiness_fault.cpp
    test/cpp/operator/test_dynamic_filter_replica_cuda_fault.cpp
    test/cpp/memory/test_device_transfer_fault.cpp
    test/cpp/scan/test_arrow_discard_fault.cpp
    test/cpp/compression/test_compressed_cross_gpu_fault.cpp
    test/cpp/scan_manager/test_memory_prefetcher_health.cpp
    test/cpp/expression_evaluator/test_nvrtc_lifetime_fault.cpp
    test/cpp/operator/test_dynamic_filter_accumulation_fault.cpp
    test/cpp/exec/test_shutdown_device_selection_fault.cpp
    test/cpp/utils/cuda_status_fault.cpp
    test/cpp/utils/test_cuda_status_fault.cpp
    src/sirius_extension_entry.cpp
    test/cpp/utils/sirius_extension_loader.cpp)
  target_include_directories(
    sirius_cuda_fault_test BEFORE
    PRIVATE $<TARGET_PROPERTY:sirius_unittest,INCLUDE_DIRECTORIES>)
  target_compile_definitions(
    sirius_cuda_fault_test
    PRIVATE $<TARGET_PROPERTY:sirius_unittest,COMPILE_DEFINITIONS>)
  target_link_libraries(
    sirius_cuda_fault_test
    PRIVATE sirius_core duckdb_static ZLIB::ZLIB Catch2::Catch2WithMain
            ${SIRIUS_CURL_TARGET} ${CMAKE_DL_LIBS})
  sirius_link_duckdb_extensions(sirius_cuda_fault_test PRIVATE)
  # Wrap device_copy_batch::enqueue at the Sirius boundary: cuDF dispatches its
  # CUDA batch call from its shared library.
  target_link_options(
    sirius_cuda_fault_test
    PRIVATE
    "LINKER:--allow-multiple-definition"
    "LINKER:--wrap=cudaStreamWaitEvent"
    "LINKER:--wrap=cudaDeviceSynchronize"
    "LINKER:--wrap=cudaSetDevice"
    "LINKER:--wrap=cudaEventSynchronize"
    "LINKER:--wrap=cudaMemPoolGetAccess"
    "LINKER:--wrap=cudaMemcpyAsync"
    "LINKER:--wrap=cudaMemcpyBatchAsync"
    "LINKER:--wrap=cudaStreamSynchronize"
    "LINKER:--wrap=cudaStreamQuery"
    "LINKER:--wrap=cuLaunchKernel"
    "LINKER:--wrap=_ZN9cucascade6memory21exclusive_stream_pool14acquire_streamENS1_21stream_acquire_policyE"
    "LINKER:--wrap=cudaMemcpyPeerAsync"
    "LINKER:--wrap=_ZNK6sirius4cuda17device_copy_batch7enqueueEN4cuda3__410stream_refE"
    "LINKER:--wrap=cudaEventRecord"
    "LINKER:--wrap=cudaEventCreateWithFlags")
  set_target_properties(
    sirius_cuda_fault_test
    PROPERTIES ENABLE_EXPORTS ON
               CXX_SCAN_FOR_MODULES OFF
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")
  if(VCPKG_BUILD)
    set_target_properties(sirius_cuda_fault_test
                          PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
    target_include_directories(sirius_cuda_fault_test BEFORE
                               PRIVATE ${_VCPKG_INC})
  endif()
  add_dependencies(sirius_unittest sirius_cuda_fault_test)
endif()

# Isolated host allocation tests preload this helper in a child process.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_library(sirius_host_allocation_fault SHARED EXCLUDE_FROM_ALL
              test/cpp/utils/dynamic_filter_host_allocation_fault.cpp)
  target_link_libraries(sirius_host_allocation_fault PRIVATE ${CMAKE_DL_LIBS})
  set_target_properties(
    sirius_host_allocation_fault
    PROPERTIES CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               CXX_SCAN_FOR_MODULES OFF)
  add_dependencies(sirius_unittest sirius_host_allocation_fault)
endif()

set_target_properties(
  sirius_unittest
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")

target_compile_definitions(
  sirius_unittest
  PRIVATE
    CCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER
    $<BUILD_INTERFACE:SIRIUS_DEFAULT_LOG_DIR="${CMAKE_BINARY_DIR}/log">
    $<BUILD_INTERFACE:SIRIUS_UNITTEST_LOG_DIR="${CMAKE_CURRENT_BINARY_DIR}/test/cpp/log">
    $<BUILD_INTERFACE:SIRIUS_PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}">)

# -----------------------------------------------------------------------------
# sirius_distributed_unittest — the tests a change to distributed execution is
# checked with, as a binary of their own: a header edit then compiles about 60
# test objects and not all of sirius_unittest. A test file joins when one of its
# cases carries one of the tags below or it provides shared test coverage.
# -----------------------------------------------------------------------------
set(_distributed_test_sources
    test/cpp/utils/handoff_wait.cpp
    test/cpp/config/test_public_execution_internal.cpp
    test/cpp/unittest.cpp
    test/cpp/utils/pipeline_conversion_test_utils.cpp
    test/cpp/utils/s3_backend.cpp
    test/cpp/utils/sirius_test_env.cpp
    test/cpp/utils/utils.cpp)
foreach(_source IN LISTS TEST_SOURCES)
  file(
    STRINGS ${PROJECT_SOURCE_DIR}/${_source} _tagged
    LIMIT_COUNT 1
    REGEX "\\[(topology_config|config|exchange|planner)\\]")
  if(_tagged)
    list(APPEND _distributed_test_sources ${_source})
  endif()
endforeach()
list(REMOVE_DUPLICATES _distributed_test_sources)
add_executable(
  sirius_distributed_unittest EXCLUDE_FROM_ALL
  ${_distributed_test_sources}
  src/sirius_extension_entry.cpp
  test/cpp/utils/sirius_extension_loader.cpp
  $<TARGET_OBJECTS:sirius_public_api_test>
  $<TARGET_OBJECTS:sirius_connector_registry_test>
  $<TARGET_OBJECTS:sirius_pin_table_test>)
target_include_directories(
  sirius_distributed_unittest
  PRIVATE $<TARGET_PROPERTY:sirius_unittest,INCLUDE_DIRECTORIES>)
target_compile_definitions(
  sirius_distributed_unittest
  PRIVATE $<TARGET_PROPERTY:sirius_unittest,COMPILE_DEFINITIONS>)
target_link_libraries(
  sirius_distributed_unittest
  PRIVATE sirius_core duckdb_static ZLIB::ZLIB Catch2::Catch2
          ${SIRIUS_CURL_TARGET} ${CMAKE_DL_LIBS})
sirius_link_duckdb_extensions(sirius_distributed_unittest PRIVATE)
target_link_options(sirius_distributed_unittest PRIVATE
                    $<TARGET_PROPERTY:sirius_unittest,LINK_OPTIONS>)
set_target_properties(
  sirius_distributed_unittest
  PROPERTIES ENABLE_EXPORTS ON
             CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")
if(VCPKG_BUILD)
  set_target_properties(sirius_distributed_unittest
                        PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
endif()

# -----------------------------------------------------------------------------
# test/io/parquet_benchmark — standalone benchmark binary for
# cucascade::io::datasource
# -----------------------------------------------------------------------------
add_executable(parquet_benchmark test/io/parquet_benchmark.cpp)

target_compile_definitions(parquet_benchmark
                           PRIVATE CCCL_IGNORE_DEPRECATED_STREAM_REF_HEADER)

if(VCPKG_BUILD)
  set_target_properties(parquet_benchmark PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  target_include_directories(parquet_benchmark BEFORE PRIVATE ${_VCPKG_INC})
endif()

target_include_directories(
  parquet_benchmark
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(
  parquet_benchmark
  sirius_core
  duckdb_static
  cudf::cudf
  rmm::rmm
  spdlog::spdlog
  cuCascade::cucascade
  cuCascade::cucascade_cudf
  cuCascade::cucascade_io
  PkgConfig::LIBURING)
sirius_link_duckdb_extensions(parquet_benchmark)

target_link_options(parquet_benchmark PRIVATE
                    "LINKER:--allow-multiple-definition")

set_target_properties(
  parquet_benchmark
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/io")

# -----------------------------------------------------------------------------
# test/io/prefetch_benchmark — plain read_parquet vs. prefetch-then-read
# -----------------------------------------------------------------------------
add_executable(prefetch_benchmark test/io/prefetch_benchmark.cpp)

if(VCPKG_BUILD)
  set_target_properties(prefetch_benchmark PROPERTIES NO_SYSTEM_FROM_IMPORTED
                                                      ON)
  target_include_directories(prefetch_benchmark BEFORE PRIVATE ${_VCPKG_INC})
endif()

target_include_directories(
  prefetch_benchmark
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(
  prefetch_benchmark
  sirius_core
  duckdb_static
  cudf::cudf
  rmm::rmm
  spdlog::spdlog
  cuCascade::cucascade
  cuCascade::cucascade_cudf
  cuCascade::cucascade_io
  PkgConfig::LIBURING)
sirius_link_duckdb_extensions(prefetch_benchmark)

target_link_options(prefetch_benchmark PRIVATE
                    "LINKER:--allow-multiple-definition")

set_target_properties(
  prefetch_benchmark
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/io")

# -----------------------------------------------------------------------------
# test/io/prefetch_hybrid_scan_benchmark — read_parquet vs. direct-to-device
# hybrid scan
# -----------------------------------------------------------------------------
add_executable(prefetch_hybrid_scan_benchmark
               test/io/prefetch_hybrid_scan_benchmark.cpp)

if(VCPKG_BUILD)
  set_target_properties(prefetch_hybrid_scan_benchmark
                        PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  target_include_directories(prefetch_hybrid_scan_benchmark BEFORE
                             PRIVATE ${_VCPKG_INC})
endif()

target_include_directories(
  prefetch_hybrid_scan_benchmark
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(
  prefetch_hybrid_scan_benchmark
  sirius_core
  duckdb_static
  cudf::cudf
  rmm::rmm
  spdlog::spdlog
  cuCascade::cucascade
  cuCascade::cucascade_cudf
  cuCascade::cucascade_io
  PkgConfig::LIBURING)
sirius_link_duckdb_extensions(prefetch_hybrid_scan_benchmark)

target_link_options(prefetch_hybrid_scan_benchmark PRIVATE
                    "LINKER:--allow-multiple-definition")

set_target_properties(
  prefetch_hybrid_scan_benchmark
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/io")

# -----------------------------------------------------------------------------
# test/io/columnar_parquet_poc — per-column IO/decode pipelining
# -----------------------------------------------------------------------------
add_executable(columnar_parquet_poc test/io/columnar_parquet_poc.cpp)

if(VCPKG_BUILD)
  set_target_properties(columnar_parquet_poc PROPERTIES NO_SYSTEM_FROM_IMPORTED
                                                        ON)
  target_include_directories(columnar_parquet_poc BEFORE PRIVATE ${_VCPKG_INC})
endif()

target_include_directories(
  columnar_parquet_poc
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(
  columnar_parquet_poc
  sirius_core
  duckdb_static
  cudf::cudf
  rmm::rmm
  spdlog::spdlog
  cuCascade::cucascade
  cuCascade::cucascade_cudf
  cuCascade::cucascade_io
  PkgConfig::LIBURING)
sirius_link_duckdb_extensions(columnar_parquet_poc)

target_link_options(columnar_parquet_poc PRIVATE
                    "LINKER:--allow-multiple-definition")

set_target_properties(
  columnar_parquet_poc
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/io")

# -----------------------------------------------------------------------------
# test/io/retirer_benchmark — cuda_event_completion_poll vs. event + retire
# threads
# -----------------------------------------------------------------------------
add_executable(retirer_benchmark test/io/retirer_benchmark.cpp)

if(VCPKG_BUILD)
  set_target_properties(retirer_benchmark PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  target_include_directories(retirer_benchmark BEFORE PRIVATE ${_VCPKG_INC})
endif()

target_include_directories(
  retirer_benchmark
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(
  retirer_benchmark
  sirius_core
  duckdb_static
  cudf::cudf
  rmm::rmm
  spdlog::spdlog
  cuCascade::cucascade
  cuCascade::cucascade_cudf
  cuCascade::cucascade_io
  PkgConfig::LIBURING)
sirius_link_duckdb_extensions(retirer_benchmark)

target_link_options(retirer_benchmark PRIVATE
                    "LINKER:--allow-multiple-definition")

set_target_properties(
  retirer_benchmark
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/io")

# -----------------------------------------------------------------------------
# test/io/s3_throughput_test — raw S3 read throughput via REST reactor, no
# parquet decoding
# -----------------------------------------------------------------------------
add_executable(s3_throughput_test test/io/s3_throughput_test.cpp)

if(VCPKG_BUILD)
  set_target_properties(s3_throughput_test PROPERTIES NO_SYSTEM_FROM_IMPORTED
                                                      ON)
  target_include_directories(s3_throughput_test BEFORE PRIVATE ${_VCPKG_INC})
endif()

target_include_directories(
  s3_throughput_test
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(
  s3_throughput_test
  sirius_core
  duckdb_static
  cudf::cudf
  rmm::rmm
  spdlog::spdlog
  cuCascade::cucascade
  cuCascade::cucascade_cudf
  cuCascade::cucascade_io
  PkgConfig::LIBURING)
sirius_link_duckdb_extensions(s3_throughput_test)

target_link_options(s3_throughput_test PRIVATE
                    "LINKER:--allow-multiple-definition")

set_target_properties(
  s3_throughput_test
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/io")

# -----------------------------------------------------------------------------
# test/io/s3_autotune_throughput_bench — connection / GET sizing model vs.
# measured S3 throughput
# -----------------------------------------------------------------------------
add_executable(s3_autotune_throughput_bench
               test/io/s3_autotune_throughput_bench.cpp)

if(VCPKG_BUILD)
  set_target_properties(s3_autotune_throughput_bench
                        PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  target_include_directories(s3_autotune_throughput_bench BEFORE
                             PRIVATE ${_VCPKG_INC})
endif()

target_include_directories(
  s3_autotune_throughput_bench
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(
  s3_autotune_throughput_bench
  sirius_core
  duckdb_static
  cudf::cudf
  rmm::rmm
  spdlog::spdlog
  cuCascade::cucascade
  cuCascade::cucascade_cudf
  cuCascade::cucascade_io
  PkgConfig::LIBURING)
sirius_link_duckdb_extensions(s3_autotune_throughput_bench)

target_link_options(s3_autotune_throughput_bench PRIVATE
                    "LINKER:--allow-multiple-definition")

set_target_properties(
  s3_autotune_throughput_bench
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/io")

# -----------------------------------------------------------------------------
# test/io/range_prefetch_benchmark — raw byte-range reads, no parquet decoding
# -----------------------------------------------------------------------------
add_executable(range_prefetch_benchmark test/io/range_prefetch_benchmark.cpp)

if(VCPKG_BUILD)
  set_target_properties(range_prefetch_benchmark
                        PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
  target_include_directories(range_prefetch_benchmark BEFORE
                             PRIVATE ${_VCPKG_INC})
endif()

target_include_directories(
  range_prefetch_benchmark
  PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
          $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)

target_link_libraries(
  range_prefetch_benchmark
  sirius_core
  duckdb_static
  cudf::cudf
  rmm::rmm
  spdlog::spdlog
  cuCascade::cucascade
  cuCascade::cucascade_cudf
  cuCascade::cucascade_io
  PkgConfig::LIBURING)
sirius_link_duckdb_extensions(range_prefetch_benchmark)

target_link_options(range_prefetch_benchmark PRIVATE
                    "LINKER:--allow-multiple-definition")

set_target_properties(
  range_prefetch_benchmark
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/io")

# Construction uses only host-side libraries; exercise the production sources on
# CPU CI.
find_package(Threads REQUIRED)
add_library(sirius_cpp_plan_test OBJECT test/cpp/plan/test_cpp_plan.cpp)
target_compile_features(sirius_cpp_plan_test PRIVATE cxx_std_23)
set_target_properties(sirius_cpp_plan_test PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_include_directories(sirius_cpp_plan_test PRIVATE include)
target_link_libraries(sirius_cpp_plan_test PRIVATE Catch2::Catch2)

add_executable(sirius_plan_unittest test/cpp/plan/test_c_api_plan.cpp)
target_sources(sirius_plan_unittest
               PRIVATE $<TARGET_OBJECTS:sirius_cpp_plan_test>)
target_include_directories(sirius_plan_unittest PRIVATE include src)
target_link_libraries(
  sirius_plan_unittest PRIVATE Catch2::Catch2WithMain Threads::Threads
                               sirius_plan_builder)
set_target_properties(
  sirius_plan_unittest
  PROPERTIES CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CXX_SCAN_FOR_MODULES OFF
             RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")

# The test defines the object-store C functions, and the few context and plan
# functions the shared error conversion needs, to record what the C++ wrappers
# pass; no production source may be linked.
add_executable(sirius_object_store_cpp_abi_unittest
               test/cpp/object_store_scope/test_cpp_object_store_abi.cpp)
target_compile_features(sirius_object_store_cpp_abi_unittest PRIVATE cxx_std_23)
target_include_directories(sirius_object_store_cpp_abi_unittest PRIVATE include)
target_link_libraries(sirius_object_store_cpp_abi_unittest
                      PRIVATE Catch2::Catch2WithMain Threads::Threads)
set_target_properties(
  sirius_object_store_cpp_abi_unittest
  PROPERTIES CXX_SCAN_FOR_MODULES OFF RUNTIME_OUTPUT_DIRECTORY
                                      "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")
# The test replaces operator new, which the static ThreadSanitizer runtime of
# Clang defines as well; link the shared runtime there.
string(TOUPPER "${CMAKE_BUILD_TYPE}" _sirius_build_type)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
   AND "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_sirius_build_type}}" MATCHES
       "-fsanitize=([^ ]*,)?thread")
  execute_process(
    COMMAND ${CMAKE_CXX_COMPILER} -print-runtime-dir
    OUTPUT_VARIABLE _sirius_clang_runtime_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  target_link_options(sirius_object_store_cpp_abi_unittest PRIVATE
                      -shared-libsan)
  set_property(
    TARGET sirius_object_store_cpp_abi_unittest
    APPEND
    PROPERTY BUILD_RPATH "${_sirius_clang_runtime_dir}")
endif()

# Cargo links by library name. Isolate the host-only plan ABI from the engine.
add_library(sirius_rust_plan_test_library SHARED EXCLUDE_FROM_ALL
            $<TARGET_OBJECTS:sirius_plan_builder>)
target_link_libraries(sirius_rust_plan_test_library
                      PRIVATE ${SIRIUS_PLAN_BUILDER_LIBRARIES})
set_target_properties(
  sirius_rust_plan_test_library
  PROPERTIES CXX_SCAN_FOR_MODULES OFF
             OUTPUT_NAME sirius
             LIBRARY_OUTPUT_DIRECTORY
             "${CMAKE_CURRENT_BINARY_DIR}/test/rust-plan")

# Export cleanup/ordering tests need neither a CUDA driver nor a DuckDB runtime.
add_executable(
  sirius_parquet_session_test src/output/parquet_session.cpp
                              test/cpp/output/test_parquet_session.cpp)
target_compile_features(sirius_parquet_session_test PRIVATE cxx_std_20)
set_target_properties(sirius_parquet_session_test
                      PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_include_directories(
  sirius_parquet_session_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                                      ${CMAKE_CURRENT_SOURCE_DIR}/test/cpp)
target_link_libraries(sirius_parquet_session_test PRIVATE Catch2::Catch2WithMain
                                                          pthread)

# Compiles the embedded NVRTC device runtime with NVRTC and the generated
# kernels' options. NVRTC needs no CUDA driver.
set(_nvrtc_optional_fragment_names)
foreach(_fragment IN LISTS _nvrtc_device_runtime_optional_fragments)
  get_filename_component(_name "${_fragment}" NAME_WE)
  list(APPEND _nvrtc_optional_fragment_names "${_name}")
endforeach()
list(JOIN _nvrtc_optional_fragment_names "," _nvrtc_optional_fragment_names)
add_executable(
  sirius_nvrtc_device_runtime_test
  "${_nvrtc_device_runtime_out}"
  test/cpp/expression_evaluator/test_nvrtc_device_runtime_compile.cpp)
add_dependencies(sirius_nvrtc_device_runtime_test
                 sirius_nvrtc_device_runtime_source)
# Built with the unit tests, which is what `make` builds.
add_dependencies(sirius_unittest sirius_nvrtc_device_runtime_test)
target_compile_features(sirius_nvrtc_device_runtime_test PRIVATE cxx_std_20)
set_target_properties(
  sirius_nvrtc_device_runtime_test
  PROPERTIES CXX_SCAN_FOR_MODULES OFF RUNTIME_OUTPUT_DIRECTORY
                                      "${CMAKE_CURRENT_BINARY_DIR}/test/cpp")
target_compile_definitions(
  sirius_nvrtc_device_runtime_test
  PRIVATE "SIRIUS_NVRTC_OPTIONAL_FRAGMENTS=${_nvrtc_optional_fragment_names}")
target_include_directories(
  sirius_nvrtc_device_runtime_test
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/test/cpp
          ${CMAKE_CURRENT_SOURCE_DIR}/src/compression/simpatico_codegen/src)
if(TARGET nvrtc::nvrtc_static)
  target_link_libraries(sirius_nvrtc_device_runtime_test
                        PRIVATE nvrtc::nvrtc_static)
else()
  target_link_libraries(sirius_nvrtc_device_runtime_test PRIVATE CUDA::nvrtc)
endif()
target_link_libraries(sirius_nvrtc_device_runtime_test
                      PRIVATE Catch2::Catch2WithMain)
