# =============================================================================
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not
# use this file except in compliance with the License. You may obtain a copy of
# the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/sirius-third-party-component.cmake")
if(POLICY CMP0174)
  cmake_policy(SET CMP0174 NEW)
endif()

# sirius_rust_third_party_components(<dir> CARGO <cargo> MANIFEST_PATH <toml>
# PACKAGE <crate> TARGET <triple>)
#
# Writes one component per crate linked into PACKAGE for TARGET: normal
# dependencies only, without proc-macros or build scripts, and without the path
# crates of this repository.
function(sirius_rust_third_party_components dir)
  cmake_parse_arguments(PARSE_ARGV 1 arg ""
                        "CARGO;MANIFEST_PATH;PACKAGE;TARGET" "")
  get_filename_component(manifest_path "${arg_MANIFEST_PATH}" ABSOLUTE)
  cmake_path(GET manifest_path PARENT_PATH manifest_dir)
  # Cargo reports the actual paths, including those from source replacement. Run
  # from the manifest directory so Cargo also finds the workspace config.
  execute_process(
    COMMAND "${arg_CARGO}" metadata --format-version 1 --locked --manifest-path
            "${manifest_path}" --filter-platform "${arg_TARGET}"
    WORKING_DIRECTORY "${manifest_dir}"
    OUTPUT_VARIABLE metadata
    ERROR_VARIABLE metadata_error
    RESULT_VARIABLE metadata_result)
  if(NOT metadata_result EQUAL 0)
    message(
      FATAL_ERROR "cargo metadata failed for ${arg_PACKAGE}:\n${metadata_error}"
    )
  endif()
  # Use tree for the selected package's runtime dependencies. The metadata graph
  # resolves features across the workspace, including unrelated crates.
  execute_process(
    COMMAND
      "${arg_CARGO}" tree --locked --offline --manifest-path "${manifest_path}"
      --package "${arg_PACKAGE}" --target "${arg_TARGET}" --edges
      normal,no-proc-macro --prefix none --format "{p}"
    WORKING_DIRECTORY "${manifest_dir}"
    OUTPUT_VARIABLE tree
    ERROR_VARIABLE tree_error
    RESULT_VARIABLE tree_result)
  if(NOT tree_result EQUAL 0)
    message(FATAL_ERROR "cargo tree failed for ${arg_PACKAGE}:\n${tree_error}")
  endif()

  string(REPLACE "\n" ";" lines "${tree}")
  set(selected)
  foreach(line IN LISTS lines)
    string(REGEX REPLACE " \\(\\*\\)$" "" line "${line}")
    if(line STREQUAL "" OR line MATCHES " \\(/.*\\)$")
      continue()
    endif()
    # The tree abbreviates Git revisions. Join by name, version and Git URL,
    # then check the recorded prefix against the full revision from metadata.
    if(line MATCHES "^(.+) \\(([^#]+)#([0-9a-f]+)\\)$")
      set(line "${CMAKE_MATCH_1} (${CMAKE_MATCH_2})")
      set("git_revision_${line}" "${CMAKE_MATCH_3}")
    endif()
    list(APPEND selected "${line}")
  endforeach()
  list(REMOVE_DUPLICATES selected)

  file(REMOVE_RECURSE "${dir}")
  set(unmatched ${selected})
  set(license_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../licenses")
  string(JSON packages GET "${metadata}" packages)
  string(JSON package_count LENGTH "${packages}")
  math(EXPR last_package "${package_count} - 1")
  foreach(index RANGE 0 ${last_package})
    string(JSON package GET "${packages}" ${index})
    string(JSON source GET "${package}" source)
    if(NOT source)
      continue()
    endif()
    string(JSON name GET "${package}" name)
    string(JSON version GET "${package}" version)
    set(component "rust-${name}-${version}")
    set(tree_entry "${name} v${version}")
    set(repository "")
    if(source MATCHES "^git\\+([^#]+)#([0-9a-f]+)$")
      set(git_url "${CMAKE_MATCH_1}")
      set(revision "${CMAKE_MATCH_2}")
      string(APPEND tree_entry " (${git_url})")
      string(REGEX REPLACE "\\?.*$" "" repository "${git_url}")
    endif()
    if(NOT tree_entry IN_LIST selected)
      continue()
    endif()
    if(NOT tree_entry IN_LIST unmatched)
      message(FATAL_ERROR "Ambiguous cargo metadata for ${tree_entry}")
    endif()
    list(REMOVE_ITEM unmatched "${tree_entry}")
    if(repository)
      set(short_revision "${git_revision_${tree_entry}}")
      string(FIND "${revision}" "${short_revision}" revision_start)
      if(NOT revision_start EQUAL 0)
        message(FATAL_ERROR "Cargo metadata revision differs for ${tree_entry}")
      endif()
      set(version "${version} (${short_revision})")
    endif()

    string(JSON crate_manifest GET "${package}" manifest_path)
    cmake_path(GET crate_manifest PARENT_PATH crate_dir)
    string(JSON license GET "${package}" license)
    string(JSON license_file GET "${package}" license_file)
    string(JSON homepage GET "${package}" repository)
    if(repository AND NOT homepage)
      string(REGEX REPLACE "\\.git$" "" homepage "${repository}")
    endif()
    if(NOT license AND repository STREQUAL
                       "https://github.com/rapidsai/quent.git")
      set(license "Apache-2.0")
    endif()
    if(NOT license)
      message(FATAL_ERROR "Crate ${name} declares no license")
    endif()
    set(files)
    set(license_file_name "")
    if(license_file)
      cmake_path(ABSOLUTE_PATH license_file BASE_DIRECTORY "${crate_dir}"
                 NORMALIZE)
      # Vendoring can leave a Git crate's relative path pointing outside the
      # copied crate, where it could resolve to the consuming project's license.
      cmake_path(IS_PREFIX crate_dir "${license_file}" NORMALIZE
                 license_in_crate)
      if(license_in_crate)
        cmake_path(GET license_file FILENAME license_file_name)
        list(APPEND files "${license_file}")
      endif()
    endif()
    file(
      GLOB candidates
      LIST_DIRECTORIES false
      "${crate_dir}/*")
    foreach(candidate IN LISTS candidates)
      cmake_path(GET candidate FILENAME file_name)
      string(TOUPPER "${file_name}" upper)
      if(upper MATCHES "^(LICEN[CS]E|COPYING|COPYRIGHT|NOTICE|UNLICENSE)"
         AND NOT file_name STREQUAL license_file_name)
        list(APPEND files "${candidate}")
      endif()
    endforeach()
    list(SORT files)
    if(NOT files)
      # Cargo vendor omits Quent's checkout-root license when copying crates.
      if(repository STREQUAL "https://github.com/rapidsai/quent.git")
        set(files "${license_dir}/quent/LICENSE")
      elseif(name STREQUAL "nvtx-sys")
        set(files "${license_dir}/nvtx/LICENSE.txt")
      endif()
    endif()
    set(note)
    if(NOT files)
      set(note
          "The ${name} crate is distributed under ${license} but its package includes no license file; see ${homepage}."
      )
    endif()
    sirius_third_party_component(
      "${dir}/${component}"
      NAME
      "${name} (Rust crate)"
      VERSION
      "${version}"
      LICENSE
      "${license}"
      HOMEPAGE
      "${homepage}"
      FILES
      ${files}
      NOTE
      "${note}")
  endforeach()
  if(unmatched)
    list(JOIN unmatched ", " missing)
    message(
      FATAL_ERROR "Cargo metadata has no resolved packages for: ${missing}")
  endif()
endfunction()
