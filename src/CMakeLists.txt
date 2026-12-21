# Direct embedders register the adapter's profiler functions through libsirius.
set_source_files_properties(
  "${CMAKE_CURRENT_SOURCE_DIR}/sirius_extension.cpp" TARGET_DIRECTORY
  sirius_objects
  PROPERTIES INCLUDE_DIRECTORIES
             "${CMAKE_CURRENT_SOURCE_DIR}/../sirius-duckdb/src/profiler")
target_sources(
  sirius_objects
  PRIVATE ../sirius-duckdb/src/profiler/profiler_functions.cpp
          c_api/config.cpp
          c_api/context.cpp
          c_api/execution.cpp
          c_api/object_store_config.cpp
          c_api/object_store_registry.cpp
          c_api/prepare.cpp
          c_api/substrait.cpp
          config.cpp
          config_loading.cpp
          debug_utils.cpp
          pin_table.cpp
          output/host_arrow_export.cpp
          output/parquet_session.cpp
          output/parquet_writer.cpp
          sirius_config.cpp
          sirius_context.cpp
          sirius_engine.cpp
          sirius_extension.cpp
          sirius_ffi.cpp
          sirius_interface.cpp
          sirius_sql_rewrite.cpp)

add_subdirectory(compression)
add_subdirectory(config)
add_subdirectory(creator)
add_subdirectory(cuda)
add_subdirectory(data)
add_subdirectory(downgrade)
add_subdirectory(event)
add_subdirectory(exchange)
add_subdirectory(exec)
add_subdirectory(expression)
add_subdirectory(expression_evaluator)
add_subdirectory(helper)
add_subdirectory(io)
add_subdirectory(late_mat)
add_subdirectory(log)
add_subdirectory(meld)
add_subdirectory(memory)
add_subdirectory(object_store_scope)
add_subdirectory(op)
add_subdirectory(parallel)
add_subdirectory(pipeline)
add_subdirectory(planner)
add_subdirectory(scan_manager)
add_subdirectory(telemetry)
add_subdirectory(transparent)
add_subdirectory(util)
add_subdirectory(vss)
