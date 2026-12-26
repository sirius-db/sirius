# =============================================================================
# Copyright 2025, Sirius Contributors.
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

cmake_minimum_required(VERSION 3.30.4 FATAL_ERROR)

project(
  sirius
  VERSION 0.0.0
  LANGUAGES C CXX CUDA)

include(GNUInstallDirs)
option(SIRIUS_BUILD_SHARED "Build the shared Sirius library" ON)
option(SIRIUS_BUILD_STATIC "Build the static Sirius library" OFF)
if(SIRIUS_BUILD_STATIC AND NOT VCPKG_BUILD)
  message(
    FATAL_ERROR "The installed static package requires vcpkg dependencies")
endif()
if(NOT SIRIUS_BUILD_SHARED AND NOT SIRIUS_BUILD_STATIC)
  message(FATAL_ERROR "Enable at least one Sirius library output")
endif()
option(SIRIUS_BUILD_TESTS "Build Sirius C++ tests" OFF)
option(
  SIRIUS_DISTRIBUTION_DEFAULTS
  "Default to DuckDB logging, no Quent telemetry and no distributed settings, for released extensions"
  OFF)
option(
  SIRIUS_DEVELOPER_MODE
  "Developer mode: the effective configuration Sirius writes includes developer-only settings"
  OFF)

# Optional features
option(ENABLE_STREAM_CHECK
       "Enable stream check library for debugging default stream usage" OFF)

if(VCPKG_BUILD)
  set(_VCPKG_INC "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/include")
endif()

include(cmake/sirius-duckdb-provider.cmake)

include(cmake/sirius-dependencies.cmake)

add_library(sirius_objects OBJECT)
# Optional Paimon C++ SDK components, default OFF. ON builds the bound-snapshot
# planner and its [paimon_append_plan] Catch2 tests. It does not enable SQL
# routing or GPU reads. Point Paimon_DIR at one SDK installation and use its
# headers and shared libraries together. If the SDK ships
# split_read_descriptor.h, CMake locates Arrow C headers (set
# SIRIUS_PAIMON_ARROW_INCLUDE_DIR if they are not found) and compile-checks the
# C++20 SplitReadDescriptorBuilder, MergeSpec::UseLookupMerge(), optional
# RowSelection::bitmap, FileReadDescriptor and SpecialFieldIds declarations
# before enabling SIRIUS_PAIMON_SPLIT_DESCRIPTOR (an incompatible header fails
# the configure step).
option(SIRIUS_ENABLE_PAIMON_SDK
       "Build Paimon SDK components (does not enable SQL routing)" OFF)
set(SIRIUS_PAIMON_SPLIT_DESCRIPTOR OFF)
if(SIRIUS_ENABLE_PAIMON_SDK)
  find_package(Paimon CONFIG REQUIRED)
  get_target_property(_paimon_headers Paimon::paimon_shared
                      INTERFACE_INCLUDE_DIRECTORIES)
  if(_paimon_headers MATCHES "[$]<")
    message(
      FATAL_ERROR
        "Paimon SDK detection requires concrete installed include directories")
  endif()
  set(_paimon_descriptor_header "")
  foreach(dir IN LISTS _paimon_headers)
    if(EXISTS "${dir}/paimon/table/source/split_read_descriptor.h")
      set(_paimon_descriptor_header
          "${dir}/paimon/table/source/split_read_descriptor.h")
      break()
    endif()
  endforeach()
  if(_paimon_descriptor_header)
    find_path(SIRIUS_PAIMON_ARROW_INCLUDE_DIR arrow/c/abi.h REQUIRED)
    include(CheckCXXSourceCompiles)
    unset(_sirius_paimon_descriptor_api_ok CACHE)
    block()
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_REQUIRED_INCLUDES ${_paimon_headers}
                                "${SIRIUS_PAIMON_ARROW_INCLUDE_DIR}")
    set(CMAKE_REQUIRED_DEFINITIONS "")
    set(CMAKE_REQUIRED_FLAGS "")
    set(CMAKE_REQUIRED_LIBRARIES "")
    set(CMAKE_REQUIRED_LINK_OPTIONS "")
    check_cxx_source_compiles(
      "
      #if defined(__GNUC__) || defined(__clang__)
      #pragma GCC diagnostic push
      #pragma GCC diagnostic ignored \"-Wunused-parameter\"
      #endif
      #include <arrow/c/abi.h>
      #include <paimon/table/source/split_read_descriptor.h>
      #include <paimon/utils/special_field_ids.h>
      #if defined(__GNUC__) || defined(__clang__)
      #pragma GCC diagnostic pop
      #endif
      #include <memory>
      #include <optional>
      #include <string>
      #include <type_traits>
      #include <vector>

      int sirius_paimon_descriptor_api_probe(
        std::unique_ptr<paimon::ReadContext> ctx,
        std::shared_ptr<paimon::Split> const& split,
        paimon::FileReaderCapabilities const& caps,
        paimon::MergeSpec const& spec,
        paimon::FileReadDescriptor const& file)
      {
        auto builder = paimon::SplitReadDescriptorBuilder::Create(std::move(ctx));
        auto desc = builder.value()->Build(split, caps);
        auto const& d = desc.value();
        paimon::SplitReadDescriptor::ReadType read_type = d.GetReadType();
        paimon::Result<std::unique_ptr<::ArrowSchema>> read_schema = d.GetReadSchema();
        std::vector<paimon::PartitionValue> const& parts = d.Partition();
        std::vector<paimon::FileReadDescriptor> const& files = d.Files();
        paimon::MergeReadInfo const* merge_info = d.GetMergeReadInfo();

        paimon::MergeEngine engine = spec.GetMergeEngine();
        paimon::Result<std::unique_ptr<::ArrowSchema>> pk_schema = spec.GetPrimaryKeySchema();
        paimon::Result<std::unique_ptr<::ArrowSchema>> seq_schema = spec.GetSequenceFieldSchema();
        paimon::SortOrder sort_order = spec.GetSequenceFieldSortOrder();
        bool ignore_del = spec.IgnoreDelete();
        bool lookup = spec.UseLookupMerge();
        bool has_dv = spec.HasDeletionVector();

        static_assert(std::is_same_v<decltype(paimon::RowSelection::bitmap),
                                     std::optional<paimon::RoaringBitmap64>>);
        paimon::SimpleDataFileMeta const& meta = file.FileMeta();
        std::string const& fmt = file.FileFormat();
        paimon::Result<std::unique_ptr<::ArrowSchema>> schema = file.GetFileReadSchema();
        std::vector<paimon::FieldReadInfo> const& mapping = file.FieldMapping();
        paimon::Predicate const* pred = file.GetPushDownPredicate();
        paimon::Result<paimon::RowSelection> selection = file.ReadRowSelection();
        (void)read_type;
        (void)read_schema;
        (void)parts;
        (void)files;
        (void)merge_info;
        (void)engine;
        (void)pk_schema;
        (void)seq_schema;
        (void)sort_order;
        (void)ignore_del;
        (void)lookup;
        (void)has_dv;
        (void)meta;
        (void)fmt;
        (void)schema;
        (void)mapping;
        (void)pred;
        (void)selection;
        static_assert(paimon::SpecialFieldIds::SEQUENCE_NUMBER >
                        paimon::SpecialFieldIds::VALUE_KIND &&
                      paimon::SpecialFieldIds::VALUE_KIND >
                        paimon::SpecialFieldIds::SYSTEM_FIELD_ID_START);
        return 0;
      }
      int main() { return 0; }
      "
      _sirius_paimon_descriptor_api_ok)
    endblock()
    if(NOT _sirius_paimon_descriptor_api_ok)
      message(
        FATAL_ERROR
          "Incompatible Paimon split_read_descriptor.h at ${_paimon_descriptor_header}: failed C++20 SplitReadDescriptor API compile check"
      )
    endif()
    set(SIRIUS_PAIMON_SPLIT_DESCRIPTOR ON)
    target_compile_definitions(sirius_objects
                               PRIVATE SIRIUS_PAIMON_SPLIT_DESCRIPTOR=1)
  endif()
endif()

add_subdirectory(src)

include(cmake/sirius-nvrtc-device-runtime.cmake)
include(cmake/sirius-substrait.cmake)

include(cmake/sirius-targets.cmake)

if(SIRIUS_ENABLE_PAIMON_SDK)
  include(cmake/sirius-paimon.cmake)
endif()

include(cmake/sirius-third-party.cmake)

include(cmake/sirius-install.cmake)

if(ENABLE_STREAM_CHECK)
  message(
    STATUS "Stream check library will be built (loaded dynamically at runtime)")
  add_subdirectory(utils/stream_check)
else()
  message(
    STATUS
      "Stream check library will not be built (runtime loading will gracefully fail)"
  )
endif()

if(SIRIUS_BUILD_TESTS)
  include(cmake/sirius-test-sources.cmake)
  include(cmake/sirius-tests.cmake)
  include(cmake/sirius-tpch-havoc.cmake)
endif()
