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

#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace sirius::op::scan::lake {

enum class outcome_class : std::uint8_t { invalid, unsupported, failed, cancelled };

/// Where an outcome arose.
enum class phase : std::uint8_t {
  construction = 1,
  validation   = 2,
  preparation  = 3,
  execution    = 4
};

/// Every reason belongs to exactly one class.
enum class reason : std::uint16_t {
  lake_structural_limit = 1,
  lake_invalid_field,
  lake_invalid_schema,
  lake_invalid_range,
  lake_duplicate_file,
  lake_invalid_reference,
  lake_invalid_visibility,
  lake_request_version,
  lake_profile_version,
  lake_profile,
  lake_column_type,
  lake_missing_policy,
  lake_position_deletes,
  lake_range_with_positional_deletes,
  lake_equality_deletes,
  lake_deletion_vectors,
  lake_request_limit,
  lake_statement_limit,
  lake_allocation,
  lake_internal,
  lake_scan_undeclared,
  lake_duplicate_scan,
  lake_store_unconfigured,
  lake_location_scheme,
  lake_version_local,
  lake_missing_evidence,
  lake_object_size,
  lake_file_schema,
  lake_data_corrupt,
  lake_physical_encoding,
  lake_certificate_mismatch,
  lake_opened_identity,
  lake_executor,
  lake_prepared_statement,
  lake_location_out_of_scope,
  lake_location_unmatchable,
  lake_route_unavailable,
  lake_version_weak_validator,
  lake_version_id_unserved,
  lake_object_version,
  lake_object_changed,
  lake_credentials,
  lake_io,
  lake_cancelled,
  lake_disabled,
  lake_reserved_read,
  lake_occurrence,
  lake_call_order,
  lake_namespace_collision,
  lake_commit,
  lake_export,
  lake_arrow_import,
  lake_arrow_drain,
  lake_runtime_unavailable,
  lake_position_budget,
  lake_reservation_denied,
  lake_position_file_format,
  lake_position_file_corrupt,
  lake_position_file_schema,
  lake_position_null_path,
  lake_position_null_pos,
  lake_position_negative,
  lake_position_bounds,
  lake_preparation_shape,
};

[[nodiscard]] outcome_class class_of(reason) noexcept;
/// The enumerator's spelling.
[[nodiscard]] std::string_view reason_name(reason) noexcept;
/// Every reason once.
[[nodiscard]] std::span<reason const> all_reasons() noexcept;
/// How many reasons there are: they are numbered from 1 without a gap.
inline constexpr std::size_t reason_count =
  static_cast<std::size_t>(reason::lake_preparation_shape);

struct outcome {
  outcome_class cls;
  lake::reason reason;
  lake::phase phase;
  std::string detail;  ///< For people; may be empty.
};

/// What the builder and the validators throw. Its class follows from its reason. Raising one
/// needs no successful allocation and nothing set up beforehand.
class lake_scan_error : public std::exception {
 public:
  /// Never throws: when the detail cannot be kept, what() is the reason's name.
  lake_scan_error(lake::reason reason, lake::phase phase, std::string const& detail = {}) noexcept;
  lake_scan_error(lake::reason reason, lake::phase phase, char const* detail) noexcept;

  [[nodiscard]] char const* what() const noexcept override;
  [[nodiscard]] outcome_class cls() const noexcept { return class_of(_reason); }
  [[nodiscard]] lake::reason reason() const noexcept { return _reason; }
  /// The phase in which it arose.
  [[nodiscard]] lake::phase phase() const noexcept { return _phase; }

 private:
  lake::reason _reason;
  lake::phase _phase;
  std::shared_ptr<std::string const> _detail;  // Shared, so that copying the error cannot throw.
};

/// A lake_scan_error keeps its class, reason and phase; std::bad_alloc is lake_allocation and
/// anything else, a null pointer included, lake_internal, at the observed phase. The detail is
/// empty when it cannot be copied.
[[nodiscard]] outcome classify(std::exception_ptr error, phase observed) noexcept;

}  // namespace sirius::op::scan::lake
