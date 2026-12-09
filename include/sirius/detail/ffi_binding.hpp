/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * What the Rust binding of `sirius/ffi.hpp` needs beyond that API. It is not part of the API:
 * nothing here is for a host, and it may change with the binding.
 */

#pragma once

#include "sirius/ffi.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace sirius::ffi::detail {

/// One declaration of a scan, built by the constructor the declaring calls of a Fragment use
/// and never declared: it shows what a declaration is normalized to. It has no Context and does
/// not depend on `lake_scan.enabled`; it checks construction only, as the calls of the same
/// names on a Fragment do, and reports through a LakeStatus as they do. A call that fails,
/// one that is refused for its order included, leaves the draft failed: every later call fails.
class SIRIUS_FFI_EXPORT LakeScanDraft {
 public:
  LakeScanDraft();
  ~LakeScanDraft();
  LakeScanDraft(const LakeScanDraft&)            = delete;
  LakeScanDraft& operator=(const LakeScanDraft&) = delete;

  void begin(std::uint8_t profile,
             std::uint32_t profile_version,
             std::string_view selector,
             std::string_view label,
             LakeStatus& status);
  void add_column(std::string_view name,
                  std::uint8_t type,
                  bool nullable,
                  bool has_field_id,
                  std::int32_t field_id,
                  std::uint8_t missing,
                  LakeStatus& status);
  [[nodiscard]] std::uint32_t add_delete_file(std::uint8_t kind,
                                              std::string_view location,
                                              std::uint64_t size,
                                              bool has_version,
                                              std::uint8_t version_kind,
                                              std::string_view version,
                                              LakeStatus& status);
  void add_file(std::string_view location,
                std::uint64_t size,
                bool has_version,
                std::uint8_t version_kind,
                std::string_view version,
                bool ranged,
                std::span<const std::uint64_t> range_starts,
                std::span<const std::uint64_t> range_lengths,
                bool has_row_count,
                std::uint64_t row_count,
                std::string_view delete_key,
                std::uint8_t visibility,
                std::span<const std::uint32_t> delete_refs,
                LakeStatus& status);
  void end(LakeStatus& status);

  /// @name The ended declaration
  /// Files are in the order they were added. The ranges of a file are sorted, with adjacent
  /// ranges merged. Before end() there are no files. @throws std::out_of_range on a bad index.
  /// @{
  [[nodiscard]] std::size_t file_count() const;
  [[nodiscard]] bool file_ranged(std::size_t file) const;
  [[nodiscard]] std::size_t file_range_count(std::size_t file) const;
  [[nodiscard]] std::uint64_t file_range_start(std::size_t file, std::size_t range) const;
  [[nodiscard]] std::uint64_t file_range_length(std::size_t file, std::size_t range) const;
  [[nodiscard]] std::span<const std::uint32_t> file_delete_refs(std::size_t file) const;
  /// The size of the declaration's canonical identity.
  [[nodiscard]] std::uint64_t identity_bytes() const;
  /// @}

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] SIRIUS_FFI_EXPORT std::unique_ptr<LakeScanDraft> make_lake_scan_draft();

/// What scan_add_file() checks of a file on the caller's memory, but for the values of its byte
/// ranges, and without adding the file: for a caller that has to copy its own lists into the
/// two slices scan_add_file() takes, and must not copy what would be refused. `files` is how
/// many files the scan has so far; `ranges` and `delete_refs` are the counts of the file's byte
/// ranges and delete references. Fails as scan_add_file() does.
SIRIUS_FFI_EXPORT void check_lake_file(std::size_t files,
                                       std::string_view location,
                                       std::uint64_t size,
                                       bool has_version,
                                       std::uint8_t version_kind,
                                       std::string_view version,
                                       bool ranged,
                                       std::size_t ranges,
                                       std::string_view delete_key,
                                       std::uint8_t visibility,
                                       std::size_t delete_refs,
                                       LakeStatus& status);

/// What scan_add_file() checks of one byte range of a file of `size` bytes, with the range
/// given before it when there is one. Fails as scan_add_file() does.
SIRIUS_FFI_EXPORT void check_lake_file_range(std::uint64_t size,
                                             std::uint64_t start,
                                             std::uint64_t length,
                                             bool has_previous,
                                             std::uint64_t previous_start,
                                             std::uint64_t previous_end,
                                             LakeStatus& status);

}  // namespace sirius::ffi::detail
