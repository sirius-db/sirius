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

#pragma once

#include "helper/logical_type.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op::scan::lake {

enum class profile : std::uint8_t { parquet_files, iceberg };
enum class file_format : std::uint8_t { parquet };
enum class missing_policy : std::uint8_t { required, null_if_absent };
enum class version_kind : std::uint8_t { strong_etag, object_version_id };
enum class delete_kind : std::uint8_t { position, equality, deletion_vector };
enum class visibility : std::uint8_t { not_declared, proved_empty, listed };

struct object_version {
  version_kind kind = version_kind::strong_etag;
  std::string value;
};

/// The bytes [start, start + length).
struct byte_range {
  std::uint64_t start  = 0;
  std::uint64_t length = 0;
};

struct column {
  std::string name;
  sirius::logical_type type;
  bool nullable          = true;
  std::int32_t field_id  = 0;  ///< 0 = none. The iceberg profile requires a unique positive id.
  missing_policy missing = missing_policy::required;
};

struct delete_file {
  delete_kind kind = delete_kind::position;
  std::string location;
  std::uint64_t size = 0;  ///< The exact expected size.
  std::optional<object_version> version;
};

struct data_file {
  std::string location;
  std::uint64_t size = 0;  ///< The exact expected size.
  std::optional<object_version> version;
  std::optional<std::vector<byte_range>> ranges;  ///< Absent = the whole file.
  std::optional<std::uint64_t> row_count;         ///< Advisory; not part of the identity.
  std::string delete_key;                         ///< Empty = location.
  lake::visibility visibility = visibility::not_declared;
  std::vector<std::uint32_t> deletes;  ///< Indices returned by add_delete_file.
};

struct header {
  std::uint32_t version         = 1;
  lake::profile profile         = profile::parquet_files;
  std::uint32_t profile_version = 1;
  file_format format            = file_format::parquet;
  std::string selector;  ///< Part of the identity when set.
  std::string label;     ///< Diagnostic; not part of the identity.
};

/// The key a position delete names this file by: delete_key, or location when that is empty.
[[nodiscard]] std::string_view effective_delete_key(data_file const& file) noexcept;

/// A complete declaration of one scan: what to read, never how to reach it. Built by
/// request_builder; only whole-object move assignment can replace a non-const instance.
class request {
 public:
  request(request&&) noexcept        = default;
  request(request const&)            = delete;
  request& operator=(request const&) = delete;

  request& operator=(request&& other) noexcept
  {
    // Moving a short string into a long one can retain the old allocation.
    // Swap the buffers along with the charge for their capacities.
    using std::swap;
    swap(_header.version, other._header.version);
    swap(_header.profile, other._header.profile);
    swap(_header.profile_version, other._header.profile_version);
    swap(_header.format, other._header.format);
    swap(_header.selector, other._header.selector);
    swap(_header.label, other._header.label);
    swap(_columns, other._columns);
    swap(_files, other._files);
    swap(_deletes, other._deletes);
    swap(_identity_bytes, other._identity_bytes);
    swap(_charged_bytes, other._charged_bytes);
    return *this;
  }

  [[nodiscard]] lake::header const& header() const noexcept { return _header; }
  /// In declared order.
  [[nodiscard]] std::span<column const> columns() const noexcept { return _columns; }
  /// In the order of addition. The ranges of a file are sorted, with adjacent ranges merged.
  [[nodiscard]] std::span<data_file const> files() const noexcept { return _files; }
  /// In the order of addition.
  [[nodiscard]] std::span<delete_file const> delete_files() const noexcept { return _deletes; }
  /// The size of the canonical identity, computed without building it.
  [[nodiscard]] std::uint64_t identity_bytes() const noexcept { return _identity_bytes; }
  /// What the request keeps, by capacity, plus identity_bytes().
  [[nodiscard]] std::uint64_t charged_bytes() const noexcept { return _charged_bytes; }

 private:
  friend class request_builder;
  friend std::shared_ptr<request const> copy_request(request const& source);
  request() = default;
  request(lake::header&& head,
          std::vector<column>&& columns,
          std::vector<data_file>&& files,
          std::vector<delete_file>&& deletes,
          std::uint64_t identity_bytes,
          std::uint64_t charged_bytes) noexcept
    : _header(std::move(head)),
      _columns(std::move(columns)),
      _files(std::move(files)),
      _deletes(std::move(deletes)),
      _identity_bytes(identity_bytes),
      _charged_bytes(charged_bytes)
  {
  }

  lake::header _header;
  std::vector<column> _columns;
  std::vector<data_file> _files;
  std::vector<delete_file> _deletes;
  std::uint64_t _identity_bytes = 0;
  std::uint64_t _charged_bytes  = 0;
};

/// The complete, versioned encoding of the declared read: exactly identity_bytes() long. Two
/// requests with equal identities declare the same read. Defined for every built request,
/// whether or not it passes validation. File order, reference order, labels and advisory row
/// counts are not part of it.
[[nodiscard]] std::vector<std::byte> canonical_identity(request const& request);

/// An independent immutable copy with no writable alias, charged for its own capacities.
[[nodiscard]] std::shared_ptr<request const> copy_request(request const& source);

/// Collects a declaration. A call that refuses its argument throws lake_scan_error in phase
/// construction, leaves the argument untouched and the builder usable. A bound of the grammar
/// is checked by the call itself, before anything of the argument is retained. It copies
/// accepted values, so that modifying the caller's arguments cannot change the built request.
class request_builder {
 public:
  request_builder()                                      = default;
  request_builder(request_builder&&) noexcept            = default;
  request_builder& operator=(request_builder&&) noexcept = default;
  request_builder(request_builder const&)                = delete;
  request_builder& operator=(request_builder const&)     = delete;

  void set_header(lake::header&& header);
  void add_column(column&& column);
  /// Returns the index data files refer to.
  [[nodiscard]] std::uint32_t add_delete_file(delete_file&& file);
  void add_file(data_file&& file);
  /// Checks the declaration as a whole. The builder is to be discarded after a refusal.
  [[nodiscard]] request build() &&;

 private:
  lake::header _header;
  std::vector<column> _columns;
  std::vector<data_file> _files;
  std::vector<delete_file> _deletes;
};

}  // namespace sirius::op::scan::lake
