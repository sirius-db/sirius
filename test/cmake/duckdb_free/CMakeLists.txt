# Add sources and their package targets as they shed DuckDB. Remove this
# temporary check when CI builds and links all of libsirius without DuckDB
# (#2545).
add_library(
  sirius_duckdb_free_objects OBJECT
  EXCLUDE_FROM_ALL
  logical_type.cpp
  numeric_narrowing.cpp
  plan_snapshot.cpp
  query_id.cpp
  size_arithmetic.cpp
  window_frame.cpp
  ${PROJECT_SOURCE_DIR}/src/expression/aggregate_id.cpp
  ${PROJECT_SOURCE_DIR}/src/expression/function_id.cpp
  ${PROJECT_SOURCE_DIR}/src/output/parquet_session.cpp
  ${PROJECT_SOURCE_DIR}/src/helper/timestamp_semantics.cpp)
target_compile_features(sirius_duckdb_free_objects PRIVATE cxx_std_20)
set_target_properties(sirius_duckdb_free_objects PROPERTIES CXX_SCAN_FOR_MODULES
                                                            OFF UNITY_BUILD OFF)
target_include_directories(sirius_duckdb_free_objects
                           PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(sirius_duckdb_free_objects PRIVATE cudf::cudf rmm::rmm)

add_custom_target(
  check-duckdb-free
  COMMAND
    "${CMAKE_COMMAND}" "-DNINJA=${CMAKE_MAKE_PROGRAM}"
    "-DROOTS=${SIRIUS_DUCKDB_SOURCE_DIR};${PROJECT_SOURCE_DIR}/duckdb;${PROJECT_SOURCE_DIR}/sirius-duckdb/duckdb;${PROJECT_BINARY_DIR}/duckdb"
    "-DINCLUDES=$<TARGET_PROPERTY:sirius_duckdb_free_objects,INCLUDE_DIRECTORIES>;${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES}"
    "-DOBJECTS=$<TARGET_OBJECTS:sirius_duckdb_free_objects>" -P
    "${CMAKE_CURRENT_SOURCE_DIR}/check_headers.cmake"
  DEPENDS sirius_duckdb_free_objects
  WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
  VERBATIM)
