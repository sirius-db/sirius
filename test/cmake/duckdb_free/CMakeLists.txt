find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Add engine sources and their package targets here as they shed DuckDB.
add_library(
  sirius_duckdb_free_objects OBJECT
  EXCLUDE_FROM_ALL logical_type.cpp
  ${PROJECT_SOURCE_DIR}/src/output/parquet_session.cpp
  ${PROJECT_SOURCE_DIR}/src/helper/timestamp_semantics.cpp)
target_compile_features(sirius_duckdb_free_objects PRIVATE cxx_std_20)
set_target_properties(sirius_duckdb_free_objects PROPERTIES CXX_SCAN_FOR_MODULES
                                                            OFF)
target_include_directories(sirius_duckdb_free_objects
                           PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(sirius_duckdb_free_objects PRIVATE cudf::cudf rmm::rmm)

add_custom_target(
  check-duckdb-free
  COMMAND
    Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/check_headers.py --ninja
    ${CMAKE_MAKE_PROGRAM} --duckdb-root ${SIRIUS_DUCKDB_SOURCE_DIR}
    --duckdb-root ${PROJECT_SOURCE_DIR}/duckdb --duckdb-root
    ${PROJECT_SOURCE_DIR}/sirius-duckdb/duckdb --duckdb-root
    ${PROJECT_BINARY_DIR}/duckdb $<TARGET_OBJECTS:sirius_duckdb_free_objects>
    --include-dirs
    "$<TARGET_PROPERTY:sirius_duckdb_free_objects,INCLUDE_DIRECTORIES>"
    ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES}
  DEPENDS sirius_duckdb_free_objects
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
  COMMAND_EXPAND_LISTS VERBATIM)
