# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.30.4)

if(NOT OBJECTS OR NOT ROOTS)
  message(
    FATAL_ERROR "The DuckDB header check requires objects and source roots")
endif()

foreach(root IN LISTS ROOTS)
  if(IS_DIRECTORY "${root}")
    file(REAL_PATH "${root}" real)
    list(APPEND source_dirs "${real}")
  endif()
endforeach()
foreach(dir IN LISTS INCLUDES)
  if(IS_DIRECTORY "${dir}")
    file(REAL_PATH "${dir}" real)
    list(APPEND include_dirs "${real}")
  endif()
endforeach()

function(is_duckdb_header path result)
  # Return on the first match. Otherwise clear the result after all checks.
  set(${result}
      TRUE
      PARENT_SCOPE)
  foreach(root IN LISTS source_dirs)
    cmake_path(IS_PREFIX root "${path}" contained)
    if(contained)
      return()
    endif()
  endforeach()

  cmake_path(GET path FILENAME name)
  cmake_path(GET path PARENT_PATH dir)
  if(name MATCHES "^duckdb.*[.]h")
    foreach(root IN LISTS source_dirs)
      set(ref "${root}/src/include/${name}")
      if(NOT EXISTS "${ref}" OR IS_DIRECTORY "${ref}")
        continue()
      endif()
      cmake_path(GET dir FILENAME basename)
      if(dir IN_LIST include_dirs OR basename STREQUAL "include")
        return()
      endif()
      # Private copies can share a basename with unrelated wrappers.
      if(NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
        message(
          FATAL_ERROR "${path}: missing compiler input; rebuild the object")
      endif()
      file(SHA256 "${path}" actual)
      file(SHA256 "${ref}" expected)
      if(actual STREQUAL expected)
        return()
      endif()
    endforeach()
  endif()

  if(path MATCHES "/duckdb/")
    while(TRUE)
      cmake_path(GET dir FILENAME dirname)
      cmake_path(GET dir PARENT_PATH parent)
      if(dirname STREQUAL "duckdb")
        cmake_path(GET parent FILENAME prefix)
        if(parent IN_LIST include_dirs
           OR prefix STREQUAL "include"
           OR (EXISTS "${parent}/duckdb.h" AND NOT IS_DIRECTORY
                                               "${parent}/duckdb.h"))
          return()
        endif()
      endif()
      if(dir STREQUAL parent)
        break()
      endif()
      set(dir "${parent}")
    endwhile()
  endif()
  set(${result}
      FALSE
      PARENT_SCOPE)
endfunction()

foreach(object IN LISTS OBJECTS)
  cmake_path(ABSOLUTE_PATH object NORMALIZE)
  cmake_path(RELATIVE_PATH object BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  # Ninja also succeeds for unknown objects. Require a current, nonempty record.
  # Dry-run mode avoids compacting the outer build's Ninja logs.
  execute_process(COMMAND "${NINJA}" -n -t deps "${object}"
                          COMMAND_ERROR_IS_FATAL ANY OUTPUT_VARIABLE record)
  string(FIND "${record}" "\n" newline)
  string(SUBSTRING "${record}" 0 ${newline} summary)
  string(FIND "${summary}" "${object}: #deps " start)
  if(NOT start EQUAL 0
     OR NOT summary MATCHES "[(]VALID[)]$"
     OR NOT record MATCHES "\n    [^\n]")
    message(
      FATAL_ERROR
        "${object}: missing or stale compiler dependencies; rebuild the object")
  endif()
  # A dependency path may contain CMake list delimiters. Read one line at a
  # time.
  math(EXPR offset "${newline} + 1")
  string(SUBSTRING "${record}" ${offset} -1 record)
  while(record MATCHES "^    ")
    string(FIND "${record}" "\n" newline)
    math(EXPR length "${newline} - 4")
    string(SUBSTRING "${record}" 4 ${length} header)
    cmake_path(ABSOLUTE_PATH header OUTPUT_VARIABLE path)
    is_duckdb_header("${path}" found)
    if(NOT found AND EXISTS "${path}")
      file(REAL_PATH "${path}" resolved)
      if(NOT path STREQUAL resolved)
        is_duckdb_header("${resolved}" found)
      endif()
    endif()
    if(found)
      message(SEND_ERROR "${object} includes DuckDB: ${header}")
      break()
    endif()
    math(EXPR offset "${newline} + 1")
    string(SUBSTRING "${record}" ${offset} -1 record)
  endwhile()
endforeach()
