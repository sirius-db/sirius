# DuckDB configures the pinned provider and applies its host patches.
if(SIRIUS_DUCKLAKE_SOURCE_DIR)
  set(_ducklake_source "${SIRIUS_DUCKLAKE_SOURCE_DIR}")
else()
  get_target_property(_ducklake_source ducklake_loadable_extension SOURCE_DIR)
endif()
sirius_duckdb_revision("${_ducklake_source}" _ducklake_revision)
if(NOT _ducklake_revision STREQUAL "08089b16dc8a18ce04abb6efd87e25cb4d64803a"
   OR NOT SIRIUS_DUCKDB_SOURCE_REVISION STREQUAL
      "8d78114e90a53823803660bf821f6073ac87da8c")
  message(
    FATAL_ERROR "DuckLake private bridge source/host ABI is not qualified")
endif()
file(GLOB _ducklake_patches
     "${SIRIUS_DUCKDB_SOURCE_DIR}/.github/patches/extensions/ducklake/*.patch")
if(NOT _ducklake_patches)
  message(FATAL_ERROR "DuckLake host compatibility patches are missing")
endif()
# Use the same context matching as DuckDB's extension patch script.
find_program(_ducklake_patch_tool patch REQUIRED)
foreach(_patch IN LISTS _ducklake_patches)
  execute_process(
    COMMAND "${_ducklake_patch_tool}" -p1 --reverse --dry-run --force -i
            "${_patch}"
    WORKING_DIRECTORY "${_ducklake_source}"
    OUTPUT_QUIET COMMAND_ERROR_IS_FATAL ANY)
endforeach()
set_property(
  SOURCE "${PROJECT_SOURCE_DIR}/src/ducklake/binding_bridge.cpp"
         "${PROJECT_SOURCE_DIR}/src/ducklake/provider_api.cpp" TARGET_DIRECTORY
         sirius_objects
  APPEND
  PROPERTY INCLUDE_DIRECTORIES "${_ducklake_source}/src/include")
target_link_libraries(sirius_shared PRIVATE ${CMAKE_DL_LIBS})
target_link_libraries(sirius_core PRIVATE ${CMAKE_DL_LIBS})

install(
  FILES "${_ducklake_source}/LICENSE"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/sirius/ducklake"
  COMPONENT sirius_library)
