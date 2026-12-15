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

#include "op/scan/lake/lake_scan_outcome.hpp"

#include <array>
#include <memory>
#include <new>
#include <string>

namespace sirius::op::scan::lake {

namespace {

struct catalog_entry {
  reason value;
  outcome_class cls;
  std::string_view name;
};

#define SIRIUS_LAKE_REASON(r, c) \
  catalog_entry { reason::r, outcome_class::c, #r }
constexpr std::array catalog{
  SIRIUS_LAKE_REASON(lake_structural_limit, invalid),
  SIRIUS_LAKE_REASON(lake_invalid_field, invalid),
  SIRIUS_LAKE_REASON(lake_invalid_schema, invalid),
  SIRIUS_LAKE_REASON(lake_invalid_range, invalid),
  SIRIUS_LAKE_REASON(lake_duplicate_file, invalid),
  SIRIUS_LAKE_REASON(lake_invalid_reference, invalid),
  SIRIUS_LAKE_REASON(lake_invalid_visibility, invalid),
  SIRIUS_LAKE_REASON(lake_request_version, unsupported),
  SIRIUS_LAKE_REASON(lake_profile_version, unsupported),
  SIRIUS_LAKE_REASON(lake_profile, unsupported),
  SIRIUS_LAKE_REASON(lake_column_type, unsupported),
  SIRIUS_LAKE_REASON(lake_missing_policy, unsupported),
  SIRIUS_LAKE_REASON(lake_position_deletes, unsupported),
  SIRIUS_LAKE_REASON(lake_range_with_positional_deletes, unsupported),
  SIRIUS_LAKE_REASON(lake_equality_deletes, unsupported),
  SIRIUS_LAKE_REASON(lake_deletion_vectors, unsupported),
  SIRIUS_LAKE_REASON(lake_request_limit, unsupported),
  SIRIUS_LAKE_REASON(lake_statement_limit, unsupported),
  SIRIUS_LAKE_REASON(lake_allocation, failed),
  SIRIUS_LAKE_REASON(lake_internal, failed),
  SIRIUS_LAKE_REASON(lake_scan_undeclared, invalid),
  SIRIUS_LAKE_REASON(lake_duplicate_scan, invalid),
  SIRIUS_LAKE_REASON(lake_store_unconfigured, unsupported),
  SIRIUS_LAKE_REASON(lake_location_scheme, unsupported),
  SIRIUS_LAKE_REASON(lake_version_local, unsupported),
  SIRIUS_LAKE_REASON(lake_missing_evidence, unsupported),
  SIRIUS_LAKE_REASON(lake_object_size, failed),
  SIRIUS_LAKE_REASON(lake_file_schema, failed),
  SIRIUS_LAKE_REASON(lake_data_corrupt, failed),
  SIRIUS_LAKE_REASON(lake_physical_encoding, failed),
  SIRIUS_LAKE_REASON(lake_certificate_mismatch, failed),
  SIRIUS_LAKE_REASON(lake_opened_identity, failed),
  SIRIUS_LAKE_REASON(lake_executor, failed),
  SIRIUS_LAKE_REASON(lake_prepared_statement, unsupported),
  SIRIUS_LAKE_REASON(lake_location_out_of_scope, unsupported),
  SIRIUS_LAKE_REASON(lake_location_unmatchable, unsupported),
  SIRIUS_LAKE_REASON(lake_route_unavailable, unsupported),
  SIRIUS_LAKE_REASON(lake_version_weak_validator, unsupported),
  SIRIUS_LAKE_REASON(lake_version_id_unserved, unsupported),
  SIRIUS_LAKE_REASON(lake_object_version, failed),
  SIRIUS_LAKE_REASON(lake_object_changed, failed),
  SIRIUS_LAKE_REASON(lake_credentials, failed),
  SIRIUS_LAKE_REASON(lake_io, failed),
  SIRIUS_LAKE_REASON(lake_cancelled, cancelled),
  SIRIUS_LAKE_REASON(lake_disabled, unsupported),
  SIRIUS_LAKE_REASON(lake_reserved_read, invalid),
  SIRIUS_LAKE_REASON(lake_occurrence, invalid),
  SIRIUS_LAKE_REASON(lake_call_order, invalid),
  SIRIUS_LAKE_REASON(lake_namespace_collision, failed),
  SIRIUS_LAKE_REASON(lake_commit, failed),
  SIRIUS_LAKE_REASON(lake_export, failed),
  SIRIUS_LAKE_REASON(lake_arrow_import, failed),
  SIRIUS_LAKE_REASON(lake_arrow_drain, failed),
  SIRIUS_LAKE_REASON(lake_runtime_unavailable, failed),
  SIRIUS_LAKE_REASON(lake_position_budget, unsupported),
  SIRIUS_LAKE_REASON(lake_reservation_denied, failed),
  SIRIUS_LAKE_REASON(lake_position_file_format, failed),
  SIRIUS_LAKE_REASON(lake_position_file_corrupt, failed),
  SIRIUS_LAKE_REASON(lake_position_file_schema, failed),
  SIRIUS_LAKE_REASON(lake_position_null_path, failed),
  SIRIUS_LAKE_REASON(lake_position_null_pos, failed),
  SIRIUS_LAKE_REASON(lake_position_negative, failed),
  SIRIUS_LAKE_REASON(lake_position_bounds, failed),
  SIRIUS_LAKE_REASON(lake_preparation_shape, unsupported),
};
#undef SIRIUS_LAKE_REASON
// The catalog lists every reason, and reason_count is its last number.
static_assert(catalog.size() == reason_count);

constexpr auto reasons = [] {
  std::array<reason, catalog.size()> values{};
  for (std::size_t i = 0; i < catalog.size(); ++i)
    values[i] = catalog[i].value;
  return values;
}();

catalog_entry const* find(reason value) noexcept
{
  for (auto const& entry : catalog)
    if (entry.value == value) return &entry;
  return nullptr;
}

std::shared_ptr<std::string const> kept(char const* detail) noexcept
{
  if (!detail || !*detail) return nullptr;
  try {
    return std::make_shared<std::string const>(detail);
  } catch (...) {
    return nullptr;
  }
}

}  // namespace

outcome_class class_of(reason value) noexcept
{
  auto const* entry = find(value);
  return entry ? entry->cls : outcome_class::failed;
}

std::string_view reason_name(reason value) noexcept
{
  auto const* entry = find(value);
  return entry ? entry->name : std::string_view{"lake_internal"};
}

std::span<reason const> all_reasons() noexcept { return reasons; }

lake_scan_error::lake_scan_error(lake::reason reason,
                                 lake::phase phase,
                                 std::string const& detail) noexcept
  : _reason(reason), _phase(phase), _detail(kept(detail.c_str()))
{
}

lake_scan_error::lake_scan_error(lake::reason reason,
                                 lake::phase phase,
                                 char const* detail) noexcept
  : _reason(reason), _phase(phase), _detail(kept(detail))
{
}

char const* lake_scan_error::what() const noexcept
{
  return _detail ? _detail->c_str() : reason_name(_reason).data();
}

outcome classify(std::exception_ptr error, phase observed) noexcept
{
  outcome result{outcome_class::failed, reason::lake_internal, observed, {}};
  if (!error) return result;
  try {
    std::rethrow_exception(error);
  } catch (lake_scan_error const& e) {
    result.cls    = e.cls();
    result.reason = e.reason();
    result.phase  = e.phase();
    try {
      result.detail = e.what();
    } catch (...) {
      result.detail.clear();
    }
  } catch (std::bad_alloc const&) {
    result.reason = reason::lake_allocation;
  } catch (...) {
  }
  return result;
}

}  // namespace sirius::op::scan::lake
