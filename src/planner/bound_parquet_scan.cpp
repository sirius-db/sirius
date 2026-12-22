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

#include "planner/bound_parquet_scan.hpp"

#include "helper/type_conversions.hpp"
#include "op/scan/dynamic_filter_merge.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/scan/table_scan/bound_read_view.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "planner/gpu_scan_leaf.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"
#include "transparent/read_view_registry.hpp"

#include <duckdb/common/types/column/column_data_collection.hpp>

#include <algorithm>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace sirius::planner {
namespace {

constexpr char const* k_source_name = "sirius_bound_parquet_scan";
constexpr char const* k_profile     = "sirius.bound_parquet_scan.v1";

using byte_range = std::pair<std::uint64_t, std::uint64_t>;

bool readable_type(sirius::logical_type const& type)
{
  using T = sirius::type_id;
  switch (type.id()) {
    case T::BOOLEAN:
    case T::TINYINT:
    case T::SMALLINT:
    case T::INTEGER:
    case T::BIGINT:
    case T::UTINYINT:
    case T::USMALLINT:
    case T::UINTEGER:
    case T::UBIGINT:
    case T::FLOAT:
    case T::DOUBLE:
    case T::DATE:
    case T::VARCHAR: return true;
    default: return false;
  }
}

}  // namespace

void validate_bound_parquet_scan(bound_parquet_scan const& scan)
{
  if (scan.columns.empty()) { throw invalid_input_exception("bound scan declares no column"); }
  std::unordered_set<std::string> names;
  for (std::size_t c = 0; c < scan.columns.size(); ++c) {
    auto const& name = scan.columns[c].name;
    auto const which = "bound scan column " + std::to_string(c);
    if (name.empty()) { throw invalid_input_exception(which + " has an empty name"); }
    if (!names.insert(name).second) {
      throw invalid_input_exception(which + " repeats the name '" + name + "'");
    }
  }
  for (auto const& column : scan.columns) {
    if (!readable_type(column.type)) {
      throw not_implemented_exception("bound scan column '" + column.name + "' has type " +
                                      column.type.to_string() + ", which it does not read");
    }
  }
  if (scan.output.empty()) { throw invalid_input_exception("bound scan outputs no column"); }
  std::unordered_set<std::size_t> outputs;
  for (std::size_t o = 0; o < scan.output.size(); ++o) {
    auto const position = scan.output[o];
    auto const which    = "bound scan output " + std::to_string(o);
    if (position >= scan.columns.size()) {
      throw invalid_input_exception(which + " names column " + std::to_string(position) +
                                    ", which the description does not have");
    }
    if (!outputs.insert(position).second) {
      throw invalid_input_exception(which + " repeats column " + std::to_string(position));
    }
  }
  std::unordered_set<std::string> paths;
  for (std::size_t f = 0; f < scan.files.size(); ++f) {
    auto const& file = scan.files[f];
    auto const which = "bound scan file " + std::to_string(f);
    if (file.path.empty()) { throw invalid_input_exception(which + " has an empty path"); }
    if (file.path.find('\0') != std::string::npos) {
      throw invalid_input_exception(which + " has a path that holds a NUL");
    }
    if (!paths.insert(file.path).second) {
      throw invalid_input_exception(which + " repeats the path of an earlier file");
    }
    if (file.path.front() != '/') {
      throw not_implemented_exception("bound scan reads absolute local paths only");
    }
    auto ranges = file.ranges;
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t previous_end = 0;
    for (auto const& [start, length] : ranges) {
      auto const range = " (" + std::to_string(start) + ", " + std::to_string(length) + ")";
      if (length == 0) {
        throw invalid_input_exception(which + " has an empty byte range" + range);
      }
      if (length > std::numeric_limits<std::uint64_t>::max() - start) {
        throw invalid_input_exception(which + " has a byte range" + range + " that overflows");
      }
      if (start < previous_end) {
        throw invalid_input_exception(which + " has a byte range" + range +
                                      " that overlaps an earlier one");
      }
      previous_end = start + length;
    }
  }
}

namespace {

void append_field(std::string& text, std::string_view value)
{
  text += std::to_string(value.size());
  text += ':';
  text += value;
}

// Files in bytewise path order, each with its ranges by start, so the text ties every range to
// its path and does not depend on the order of the description. Empty when all files are whole.
std::string range_selector(std::vector<bound_parquet_file> const& files)
{
  if (std::all_of(files.begin(), files.end(), [](auto const& f) { return f.ranges.empty(); })) {
    return {};
  }
  std::vector<bound_parquet_file const*> ordered;
  for (auto const& file : files) {
    ordered.push_back(&file);
  }
  std::sort(ordered.begin(), ordered.end(), [](auto* a, auto* b) { return a->path < b->path; });
  std::string text = "sirius.bound-ranges.1";
  for (auto const* file : ordered) {
    append_field(text, file->path);
    auto ranges = file->ranges;
    std::sort(ranges.begin(), ranges.end());
    text += ranges.empty() ? "w" : "r" + std::to_string(ranges.size());
    for (auto const& [start, length] : ranges) {
      text += ',' + std::to_string(start) + '+' + std::to_string(length);
    }
    text += ';';
  }
  return text;
}

// The read view of a description. Registers nothing and opens no file.
std::shared_ptr<op::scan::bound_read_view const> read_view_of(bound_parquet_scan const& scan)
{
  using namespace op::scan;
  bound_read_identity identity;
  identity.source = {k_source_name, source_kind::parquet_local, k_profile};
  for (auto const& column : scan.columns) {
    identity.bound_names.push_back(column.name);
    identity.bound_types.push_back(sirius::to_duckdb(column.type));
  }
  std::vector<std::string> paths;
  for (auto const& file : scan.files) {
    paths.push_back(file.path);
  }
  identity.data_view = file_inventory{static_cast<uint32_t>(scan.files.size())};
  identity.selector  = range_selector(scan.files);

  bound_read_view view;
  view.replay_policy = {
    k_source_name, transparent::byte_source_class::local_file, false, "bound scan"};
  view.identity = make_bound_read_identity(std::move(identity), paths);
  return std::make_shared<bound_read_view const>(std::move(view));
}

// The Parquet table info of a description, without a contract: the leaf assembly binds one.
std::unique_ptr<op::scan::parquet_ingestible_table_info> table_info_of(
  bound_parquet_scan const& scan,
  std::shared_ptr<transparent::read_view_registry> read_views,
  operator_params const& params)
{
  auto info = std::make_unique<op::scan::parquet_ingestible_table_info>();
  for (auto const& column : scan.columns) {
    info->names.push_back(column.name);
    info->returned_types.push_back(column.type);
    info->declared_nullable.push_back(column.nullable);
  }
  for (auto const& file : scan.files) {
    info->resolved_file_paths.push_back(file.path);
    info->resolved_file_ranges.push_back(file.ranges);
  }
  // A non-empty projection makes the reader resolve every file by the declared names; a full,
  // in-order scan without one returns the file's own columns.
  for (std::size_t i = 0; i < scan.output.size(); ++i) {
    info->column_ids.emplace_back(scan.output[i]);
    info->projection_ids.push_back(i);
  }
  info->projected_output_count   = scan.output.size();
  info->approximate_batch_size   = params.scan_task_batch_size;
  info->read_views               = std::move(read_views);
  info->validate_declared_schema = true;
  info->cached_rows_allowed      = false;
  return info;
}

}  // namespace

duckdb::unique_ptr<op::sirius_physical_operator> make_bound_parquet_scan(
  bound_parquet_scan description,
  bound_scan_planning const& planning,
  operator_params const& params,
  duckdb::SiriusContext* runtime)
{
  using namespace op::scan;
  if (!planning.read_views) {
    throw invalid_input_exception("bound scan has no read-view registry");
  }
  validate_bound_parquet_scan(description);
  auto const& provenance = planning.provenance;
  if (!description.files.empty() &&
      (provenance.window_id ? *provenance.window_id == 0 : provenance.finalize_generation == 0)) {
    throw invalid_input_exception("bound scan has no planning generation or window");
  }

  gpu_scan_leaf_spec spec;
  for (auto const position : description.output) {
    spec.types.push_back(description.columns[position].type);
    spec.duckdb_types.push_back(sirius::to_duckdb(description.columns[position].type));
  }
  if (description.files.empty()) {
    auto schema = duckdb::make_uniq<duckdb::ColumnDataCollection>(
      duckdb::Allocator::DefaultAllocator(), spec.duckdb_types);
    return duckdb::make_uniq<op::sirius_physical_gpu_values>(
      spec.types, 0, duckdb::optionally_owned_ptr<duckdb::ColumnDataCollection>(std::move(schema)));
  }

  auto info = table_info_of(description, planning.read_views, params);
  column_requirements columns;
  columns.column_ids     = info->column_ids;
  columns.projection_ids = info->projection_ids;

  predicate_contract predicates;
  predicates.pushdown_mode =
    std::to_string(static_cast<uint8_t>(dynamic_filter_apply_mode::MEMBERSHIP_MASKS_ONLY));
  spec.contract_id = allocate_scan_contract(*planning.read_views,
                                            planning.provenance.window_id,
                                            planning.provenance.finalize_generation,
                                            planning.scan_node_id,
                                            read_view_of(description),
                                            std::move(columns),
                                            std::move(predicates),
                                            {materializer_kind::parquet, k_profile},
                                            spec.duckdb_types);
  certification_result verdict;
  verdict.verdict      = eligibility_verdict::supported;
  verdict.later_checks = check_bit(later_check::footer_per_file) |
                         check_bit(later_check::profile_per_file) |
                         check_bit(later_check::schema_per_file);
  planning.read_views->record_verdict(spec.contract_id, verdict);

  spec.read_views            = planning.read_views;
  spec.host_export_available = planning.provenance.host_export_available;
  return assemble_parquet_scan_leaf(
    std::move(info), spec, params, dynamic_filter_apply_mode::MEMBERSHIP_MASKS_ONLY, runtime);
}

}  // namespace sirius::planner
