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

#include "op/scan/lake/lake_scan_validation.hpp"

#include "op/scan/lake/lake_scan_outcome.hpp"

namespace sirius::op::scan::lake {

namespace {

[[noreturn]] void refuse(reason why, char const* what)
{
  throw lake_scan_error(why, phase::validation, what);
}

/// The flat types both profiles read in grammar version 1.
bool readable(sirius::logical_type const& type) noexcept
{
  switch (type.id()) {
    case sirius::type_id::BOOLEAN:
    case sirius::type_id::TINYINT:
    case sirius::type_id::SMALLINT:
    case sirius::type_id::INTEGER:
    case sirius::type_id::BIGINT:
    case sirius::type_id::UTINYINT:
    case sirius::type_id::USMALLINT:
    case sirius::type_id::UINTEGER:
    case sirius::type_id::UBIGINT:
    case sirius::type_id::FLOAT:
    case sirius::type_id::DOUBLE:
    case sirius::type_id::VARCHAR: return true;
    default: return false;
  }
}

struct totals {
  detail::checked_total files;
  detail::checked_total delete_files;
  detail::checked_total ranges;
  detail::checked_total associations;
  detail::checked_total columns;
  detail::checked_total bytes;
};

void count(totals& sum, request const& request) noexcept
{
  sum.files.add(request.files().size());
  sum.delete_files.add(request.delete_files().size());
  sum.columns.add(request.columns().size());
  sum.bytes.add(request.charged_bytes());
  for (auto const& file : request.files()) {
    if (file.ranges) sum.ranges.add(file.ranges->size());
    sum.associations.add(file.deletes.size());
  }
}

}  // namespace

void validate(request const& request, lake_limits const& limits, lake_capabilities const& serves)
{
  auto const& head = request.header();
  if (head.version != 1) refuse(reason::lake_request_version, "request version is not 1");
  if (head.profile_version != 1) refuse(reason::lake_profile_version, "profile version is not 1");
  auto const iceberg = head.profile == profile::iceberg;
  if (iceberg && !serves.iceberg) refuse(reason::lake_profile, "the iceberg profile is not served");

  for (auto const& column : request.columns()) {
    if (!readable(column.type)) refuse(reason::lake_column_type, "column type is not read");
    if (!iceberg && column.missing == missing_policy::null_if_absent)
      refuse(reason::lake_missing_policy, "null_if_absent needs the iceberg profile");
  }

  bool position = false;
  for (auto const& file : request.delete_files()) {
    if (file.kind == delete_kind::equality)
      refuse(reason::lake_equality_deletes, "equality deletes are not read");
    if (file.kind == delete_kind::deletion_vector)
      refuse(reason::lake_deletion_vectors, "deletion vectors are not read");
    position = true;
  }
  if (position && !serves.position_deletes)
    refuse(reason::lake_position_deletes, "position deletes are not applied");
  if (!(serves.position_deletes && serves.ranged_position_deletes)) {
    for (auto const& file : request.files())
      if (file.ranges && !file.deletes.empty())
        refuse(reason::lake_range_with_positional_deletes,
               "a ranged file with position deletes is not read");
  }

  totals sum;
  count(sum, request);
  if (sum.files.exceeds(limits.request_files) ||
      sum.delete_files.exceeds(limits.request_delete_files) ||
      sum.ranges.exceeds(limits.request_ranges) ||
      sum.associations.exceeds(limits.request_associations) ||
      sum.columns.exceeds(limits.request_columns))
    refuse(reason::lake_request_limit, "the request is beyond a limit of this build");
}

void validate_statement(std::span<request const* const> requests, lake_limits const& limits)
{
  totals sum;
  for (auto const* request : requests)
    count(sum, *request);
  if (sum.files.exceeds(limits.statement_files) ||
      sum.delete_files.exceeds(limits.statement_delete_files) ||
      sum.ranges.exceeds(limits.statement_ranges) ||
      sum.associations.exceeds(limits.statement_associations) ||
      sum.columns.exceeds(limits.statement_columns) || sum.bytes.exceeds(limits.statement_bytes))
    refuse(reason::lake_statement_limit, "the statement is beyond a limit of this build");
}

}  // namespace sirius::op::scan::lake
