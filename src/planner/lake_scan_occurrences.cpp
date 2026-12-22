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

#include "planner/lake_scan_occurrences.hpp"

#include "helper/type_conversions.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "planner/lake_scan_source.hpp"
#include "transparent/read_view_registry.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sirius::planner {

namespace {

bool matches_types(duckdb::vector<logical_type> const& actual,
                   duckdb::vector<duckdb::LogicalType> const& expected)
{
  return std::equal(actual.begin(),
                    actual.end(),
                    expected.begin(),
                    expected.end(),
                    [](auto const& type, auto const& bound) { return type == from_duckdb(bound); });
}

}  // namespace

bool matches_lake_reader(const op::scan::bound_table_scan& contract,
                         const op::scan::parquet_ingestible_table_info& info)
{
  auto const& columns = contract.columns;
  if (info.contract_id != contract.contract_id ||
      info.physical_contract.contract_id != contract.contract_id ||
      info.physical_contract.view != contract.view || !contract.view || !contract.view->identity ||
      info.names != contract.view->identity->bound_names ||
      info.bound_types != contract.view->identity->bound_types ||
      !matches_types(info.returned_types, info.bound_types) ||
      info.column_ids != columns.column_ids || info.table_filters ||
      info.projected_output_count != contract.output_types.size() ||
      info.projection_ids.size() != contract.output_types.size()) {
    return false;
  }
  if (!columns.projection_ids.empty()) return info.projection_ids == columns.projection_ids;
  for (std::size_t i = 0; i < info.projection_ids.size(); ++i) {
    if (info.projection_ids[i] != i) return false;
  }
  return true;
}

namespace {

using op::SiriusPhysicalOperatorType;

[[nodiscard]] bool occurrence_of(op::sirius_physical_operator const& node, lake_occurrence& out)
{
  auto const refuse = [] {
    throw op::scan::lake::lake_scan_error(op::scan::lake::reason::lake_occurrence,
                                          op::scan::lake::phase::validation,
                                          "the source does not match its scan contract");
  };
  op::scan::parquet_ingestible_table_info const* info = nullptr;
  if (node.type == SiriusPhysicalOperatorType::GPU_SCAN) {
    auto const& scan = node.Cast<op::scan::sirius_gpu_scan_operator>();
    info             = dynamic_cast<op::scan::parquet_ingestible_table_info const*>(
      &scan.get_ingestible().table_info());
    if (!info || !info->declared) return false;
    out = {info->declared->binding, scan.read_views(), scan.contract_id(), false};
  } else if (node.type == SiriusPhysicalOperatorType::GPU_VALUES) {
    auto const& values = node.Cast<op::sirius_physical_gpu_values>();
    if (!values.lake_declaration() && !values.read_views()) return false;
    out = {values.lake_declaration(), values.read_views(), values.contract_id(), true};
  } else {
    return false;
  }
  if (!out.read_views) refuse();
  op::scan::bound_table_scan const* contract = nullptr;
  try {
    contract = &out.read_views->entry(out.contract_id).contract;
  } catch (std::runtime_error const&) {
    refuse();
  }
  if (!matches_types(node.get_types(), contract->output_types) ||
      (info && (info->read_views != out.read_views || !matches_lake_reader(*contract, *info)))) {
    refuse();
  }
  return true;
}

void collect(op::sirius_physical_operator const& node, std::vector<lake_occurrence>& out)
{
  if (lake_occurrence found; occurrence_of(node, found)) out.push_back(std::move(found));
  for (auto const& child : node.get_children())
    collect(child.get(), out);
}

}  // namespace

std::string lake_scan_table_name(std::uint64_t scan_id)
{
  return std::string(k_lake_scan_function) + "_" + std::to_string(scan_id);
}

namespace {

/// Whether @p name is of the reserved family: the marker function's name, or that name followed
/// by an underscore, in any letter case. @p spelled is whether it has the marker's own letters.
[[nodiscard]] bool reserved_part(std::string_view name, bool& spelled) noexcept
{
  std::string_view const marker = k_lake_scan_function;
  if (name.size() < marker.size()) return false;
  spelled = true;
  for (std::size_t i = 0; i < marker.size(); ++i) {
    auto const c     = name[i];
    auto const lower = c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c;
    if (lower != marker[i]) return false;
    spelled = spelled && name[i] == marker[i];
  }
  return name.size() == marker.size() || name[marker.size()] == '_';
}

}  // namespace

lake_named_read classify_lake_read(std::span<std::string const> names) noexcept
{
  bool reserved = false;
  bool spelled  = false;
  for (auto const& part : names) {
    bool part_spelled = false;
    if (reserved_part(part, part_spelled)) {
      reserved = true;
      spelled  = part_spelled;
    }
  }
  if (!reserved) return {};
  lake_named_read read{lake_read_form::forbidden, 0};
  std::string_view const marker = k_lake_scan_function;
  if (names.size() != 1 || !spelled || names.front().size() <= marker.size() + 1) return read;
  // The decimal digits of an id from 0 to INT64_MAX, without a sign or a leading zero.
  auto const digits = std::string_view(names.front()).substr(marker.size() + 1);
  if (digits.size() > 19 || (digits.size() > 1 && digits.front() == '0')) return read;
  std::uint64_t id = 0;
  for (char const digit : digits) {
    if (digit < '0' || digit > '9') return read;
    id = id * 10 + static_cast<std::uint64_t>(digit - '0');
  }
  if (id > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return read;
  return {lake_read_form::exact, id};
}

bool states_declared_type(named_column_type stated, sirius::logical_type const& declared) noexcept
{
  switch (declared.id()) {
    case sirius::type_id::BOOLEAN: return stated == named_column_type::boolean;
    case sirius::type_id::TINYINT: return stated == named_column_type::i8;
    case sirius::type_id::SMALLINT: return stated == named_column_type::i16;
    case sirius::type_id::INTEGER: return stated == named_column_type::i32;
    case sirius::type_id::BIGINT: return stated == named_column_type::i64;
    case sirius::type_id::FLOAT: return stated == named_column_type::fp32;
    case sirius::type_id::DOUBLE: return stated == named_column_type::fp64;
    case sirius::type_id::VARCHAR: return stated == named_column_type::string;
    default: return false;
  }
}

std::vector<lake_occurrence> collect_lake_occurrences(op::sirius_physical_operator const& plan)
{
  std::vector<lake_occurrence> found;
  collect(plan, found);
  return found;
}

bool replace_lake_occurrence(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                             std::uint64_t generation,
                             std::int64_t scan_id)
{
  if (!plan) return false;
  if (lake_occurrence found; occurrence_of(*plan, found) && found.declaration &&
                             found.declaration->entry.generation == generation &&
                             found.declaration->entry.scan_id == scan_id) {
    auto types = plan->get_types();
    plan       = duckdb::make_uniq<op::sirius_physical_gpu_values>(std::move(types), 0, false);
    return true;
  }
  for (auto& child : plan->children) {
    if (replace_lake_occurrence(child, generation, scan_id)) return true;
  }
  return false;
}

}  // namespace sirius::planner
