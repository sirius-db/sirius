/*
 * Copyright 2025, Sirius Contributors.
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

#include "planner/gpu_admission.hpp"

#include "log/logging.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "op/sirius_physical_streaming_source.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "transparent/parquet_footer_statistics.hpp"

#include <cucascade/memory/memory_space.hpp>
#include <duckdb/common/column_index.hpp>
#include <duckdb/common/error_data.hpp>
#include <duckdb/common/exception.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/storage/statistics/base_statistics.hpp>
#include <duckdb/storage/statistics/node_statistics.hpp>
#include <duckdb/storage/statistics/string_stats.hpp>

#include <algorithm>
#include <exception>
#include <new>
#include <string>
#include <vector>

namespace sirius::planner {

namespace {

/// Visit every operator reachable from @p node whose type @p wanted accepts. The descent is
/// the one for_each_gpu_scan documents.
void for_each_operator_of(const op::sirius_physical_operator& node,
                          absl::FunctionRef<bool(op::SiriusPhysicalOperatorType)> wanted,
                          absl::FunctionRef<void(const op::sirius_physical_operator&)> visit)
{
  if (wanted(node.type)) { visit(node); }

  for (auto& child : node.children) {
    if (child) { for_each_operator_of(*child, wanted, visit); }
  }

  if (node.type == op::SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    auto& rc = node.Cast<op::sirius_physical_result_collector>();
    for_each_operator_of(rc.plan, wanted, visit);
  }
}

}  // namespace

void for_each_gpu_scan(const op::sirius_physical_operator& node,
                       absl::FunctionRef<void(const op::sirius_physical_operator&)> visit)
{
  for_each_operator_of(
    node,
    [](op::SiriusPhysicalOperatorType type) {
      return type == op::SiriusPhysicalOperatorType::GPU_SCAN;
    },
    visit);
}

void collect_gpu_scans(const op::sirius_physical_operator& node,
                       std::vector<const op::sirius_physical_operator*>& out)
{
  for_each_gpu_scan(node,
                    [&out](const op::sirius_physical_operator& scan) { out.push_back(&scan); });
}

void collect_admission_inputs(const op::sirius_physical_operator& node,
                              std::vector<const op::sirius_physical_operator*>& out)
{
  for_each_operator_of(
    node,
    [](op::SiriusPhysicalOperatorType type) {
      return type == op::SiriusPhysicalOperatorType::GPU_SCAN ||
             type == op::SiriusPhysicalOperatorType::STREAMING_SOURCE;
    },
    [&out](const op::sirius_physical_operator& input) { out.push_back(&input); });
}

namespace {

/// Whether admission can plan around the failure of a statistics callback, sizing the scan
/// without what the callback would have said. Not a cancelled query, not a failed allocation, and
/// not DuckDB's internal and fatal errors: those are not statements about the statistics, and the
/// caller rethrows them.
bool can_plan_without(std::exception const& error)
{
  // By type first: DuckDB recognizes std::bad_alloc by its message alone, which a derived
  // allocation failure (RMM's, for one) does not share.
  if (dynamic_cast<std::bad_alloc const*>(&error) != nullptr) { return false; }
  auto const type = duckdb::ErrorData(error).Type();
  return type != duckdb::ExceptionType::INTERRUPT && type != duckdb::ExceptionType::OUT_OF_MEMORY &&
         type != duckdb::ExceptionType::INTERNAL && type != duckdb::ExceptionType::FATAL;
}

/// The table column behind output column @p output_idx of @p scan, or nullopt for virtual
/// columns (row id, file name) and out-of-range indices.
std::optional<duckdb::column_t> table_column_of_output(const op::sirius_physical_table_scan& scan,
                                                       std::size_t output_idx)
{
  if (!scan.projection_ids.empty() && output_idx >= scan.projection_ids.size()) {
    return std::nullopt;
  }
  auto const idx = scan.projection_ids.empty() ? output_idx : scan.projection_ids[output_idx];
  if (idx >= scan.column_ids.size()) { return std::nullopt; }
  auto const& column = scan.column_ids[idx];
  if (column.IsVirtualColumn()) { return std::nullopt; }
  return column.GetPrimaryIndex();
}

/// The table columns the scan reads only to evaluate pushed-down filters: the projection entries
/// the planner appended behind the scan's own output (`projected_output_count`). Empty when the
/// scan has no explicit projection, since it then outputs every column it reads.
std::vector<duckdb::column_t> filter_only_table_columns(const op::sirius_physical_table_scan& scan)
{
  std::vector<duckdb::column_t> columns;
  // A scan built without the planner's count of its output columns cannot tell the two apart.
  if (scan.projected_output_count != scan.types.size()) { return columns; }
  for (auto i = scan.projected_output_count; i < scan.projection_ids.size(); ++i) {
    auto const idx = scan.projection_ids[i];
    if (idx >= scan.column_ids.size() || scan.column_ids[idx].IsVirtualColumn()) { continue; }
    auto const column = scan.column_ids[idx].GetPrimaryIndex();
    if (column < scan.returned_types.size()) { columns.push_back(column); }
  }
  return columns;
}

}  // namespace

namespace detail {

std::optional<uint64_t> reported_row_count(const duckdb::NodeStatistics& stats)
{
  std::optional<uint64_t> rows;
  if (stats.has_max_cardinality) { rows = stats.max_cardinality; }
  if (stats.has_estimated_cardinality) {
    rows = std::max(rows.value_or(0), static_cast<uint64_t>(stats.estimated_cardinality));
  }
  return rows;
}

// A Parquet scan answers here too, although the plan Sirius converts is a copy whose bind data
// has no open file (`copy_logical_plan`): the bind data keeps the row count of the file DuckDB
// opened at bind, and DuckDB estimates the scan from it
// (`TableFunctionMultiFileWrapper::GetCardinality`: that count times the number of files left).
// It is an estimate of the unfiltered rows, not a count, even for one file, and it is the
// fallback for a Parquet scan the footer pass did not cover.
//
// Zero is not a count to size from: it is what a callback returns for a provably empty scan and
// what it can return when it has nothing to count, and admission treats a scan of zero rows as
// unsized either way (total_scan_bytes).
std::optional<uint64_t> table_function_row_count(duckdb::ClientContext& context,
                                                 const duckdb::BoundTableFunction& function,
                                                 const duckdb::FunctionData* bind_data)
{
  if (function.cardinality == nullptr || bind_data == nullptr) { return std::nullopt; }
  try {
    auto stats = function.cardinality(context, bind_data);
    if (!stats) { return std::nullopt; }
    auto const rows = reported_row_count(*stats);
    if (rows.value_or(0) == 0) { return std::nullopt; }
    return rows;
  } catch (std::exception const& e) {
    if (!can_plan_without(e)) { throw; }
    SIRIUS_LOG_DEBUG("gpu_admission: cardinality callback of {} threw: {}",
                     function.GetName().GetIdentifierName(),
                     e.what());
  }
  return std::nullopt;
}

std::optional<uint64_t> table_function_max_string_bytes(duckdb::ClientContext& context,
                                                        const duckdb::BoundTableFunction& function,
                                                        const duckdb::FunctionData* bind_data,
                                                        duckdb::column_t column)
{
  if (bind_data == nullptr) { return std::nullopt; }
  if (function.statistics_extended == nullptr && function.statistics == nullptr) {
    return std::nullopt;
  }
  try {
    duckdb::unique_ptr<duckdb::BaseStatistics> stats;
    if (function.statistics_extended != nullptr) {
      duckdb::TableFunctionGetStatisticsInput input(bind_data, duckdb::ColumnIndex(column));
      stats = function.statistics_extended(context, input);
    } else {
      stats = function.statistics(context, bind_data, column);
    }
    // The string accessors read the statistics' string payload unchecked, so the kind is checked
    // here: a column of another type has numeric or nested statistics.
    if (stats && stats->GetStatsType() == duckdb::StatisticsType::STRING_STATS &&
        duckdb::StringStats::HasMaxStringLength(*stats)) {
      return static_cast<uint64_t>(duckdb::StringStats::MaxStringLength(*stats));
    }
  } catch (std::exception const& e) {
    if (!can_plan_without(e)) { throw; }
    SIRIUS_LOG_DEBUG("gpu_admission: statistics callback of {} threw for column {}: {}",
                     function.GetName().GetIdentifierName(),
                     column,
                     e.what());
  }
  return std::nullopt;
}

}  // namespace detail

op::scan::scan_admission_hint derive_scan_admission_hint(duckdb::ClientContext& context,
                                                         const op::sirius_physical_table_scan& scan,
                                                         uint64_t avg_var_bytes)
{
  op::scan::scan_admission_hint hint;
  // A Parquet scan's files were counted from their footers before DuckDB optimized the plan,
  // where the footer statistics pass covered the scan: `parquet_footer_statistics` on and no more
  // uncached footers than its read limits allow. That count is exact. Any other Parquet scan has
  // the callback's estimate (see detail::table_function_row_count).
  auto const function_name = scan.function.GetName().GetIdentifierName();
  auto const footer_rows = transparent::parquet_scan_row_count(function_name, scan.bind_data.get());
  hint.unfiltered_rows   = footer_rows.has_value() ? std::optional<uint64_t>{*footer_rows}
                                                   : detail::table_function_row_count(
                                                     context, scan.function, scan.bind_data.get());
  hint.column_widths.assign(scan.types.size(), std::nullopt);

  // String sizes come from the same footer pass, summed over every file of the scan; they exist
  // only where the row count does.
  auto const footer_sizes =
    transparent::parquet_scan_string_sizes(function_name, scan.bind_data.get());
  // Bytes per row of table column `column`, read as `type`, where a source states one.
  auto const width_of = [&](duckdb::column_t column,
                            sirius::logical_type const& type) -> std::optional<uint64_t> {
    if (column < footer_sizes.size() && footer_rows.has_value()) {
      // For a scalar string only. The rows of the files and row groups that state no size keep
      // the configured average.
      if (auto const width = footer_string_width(type,
                                                 footer_sizes[column].bytes,
                                                 footer_sizes[column].rows,
                                                 *footer_rows,
                                                 avg_var_bytes)) {
        return width;
      }
    }
    if (!type.is_varchar()) { return std::nullopt; }
    // Upper bound: every string fits, plus cuDF's 4-byte offset per row.
    auto const longest =
      detail::table_function_max_string_bytes(context, scan.function, scan.bind_data.get(), column);
    return longest.has_value() ? std::optional<uint64_t>{*longest + 4} : std::nullopt;
  };
  for (std::size_t i = 0; i < scan.types.size(); ++i) {
    if (auto const column = table_column_of_output(scan, i)) {
      hint.column_widths[i] = width_of(*column, scan.types[i]);
    }
  }
  for (auto const column : filter_only_table_columns(scan)) {
    auto const& type = scan.returned_types[column];
    hint.filter_only_columns.push_back({type, width_of(column, type)});
  }
  // One line per scan, so a run can show which source each estimate came from and, when the
  // unfiltered row count is missing, whether the callback or the bind data was absent.
  SIRIUS_LOG_DEBUG(
    "gpu_admission: scan of {} (cardinality callback {}, bind data {}): unfiltered rows {} ({}), "
    "{} of {} output and {} of {} filter-only column width(s) known",
    function_name,
    scan.function.cardinality != nullptr ? "present" : "absent",
    scan.bind_data != nullptr ? "present" : "absent",
    hint.unfiltered_rows.has_value() ? std::to_string(*hint.unfiltered_rows) : "unknown",
    footer_rows.has_value()            ? "from Parquet footers"
    : hint.unfiltered_rows.has_value() ? "from the cardinality callback"
                                       : "no source",
    std::ranges::count_if(hint.column_widths, [](auto const& width) { return width.has_value(); }),
    hint.column_widths.size(),
    std::ranges::count_if(hint.filter_only_columns,
                          [](auto const& column) { return column.width.has_value(); }),
    hint.filter_only_columns.size());
  return hint;
}

std::vector<int> runtime_gpu_ids(duckdb::SiriusContext& runtime)
{
  std::vector<int> gpu_ids;
  for (auto const* space :
       runtime.get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU)) {
    if (space != nullptr) { gpu_ids.push_back(space->get_device_id()); }
  }
  std::ranges::sort(gpu_ids);
  gpu_ids.erase(std::unique(gpu_ids.begin(), gpu_ids.end()), gpu_ids.end());
  return gpu_ids;
}

std::vector<int> admission_candidate_gpu_ids(duckdb::SiriusContext& runtime)
{
  return apply_gpu_cap(runtime_gpu_ids(runtime), runtime.get_config().gpus_per_query());
}

std::vector<int> admissible_gpu_ids(duckdb::SiriusContext& runtime)
{
  return runtime.get_config().gpu_placement() == gpu_placement_policy::prefix
           ? admission_candidate_gpu_ids(runtime)
           : runtime_gpu_ids(runtime);
}

std::vector<int> admitted_gpu_ids(const op::sirius_physical_operator& plan,
                                  std::vector<int> gpu_ids,
                                  const operator_params& op_params)
{
  auto const bpg    = op_params.admission_bytes_per_gpu;
  auto const n_gpus = static_cast<int>(gpu_ids.size());
  // On a single GPU the estimate cannot change the allocation, so it is computed only when DEBUG
  // logging is on: the `[gpu_alloc] estimated` line is how the estimate is checked against real
  // scan sizes, and single-GPU hosts are where that check usually runs. The plan generator
  // collected the scans' admission hints under the same condition.
  if (!admission_estimate_needed(
        bpg, gpu_ids.size(), sirius::log::get_sink()->should_log(sirius::log::level::debug))) {
    return gpu_ids;
  }

  std::vector<const op::sirius_physical_operator*> inputs;
  collect_admission_inputs(plan, inputs);
  std::vector<scan_estimate> estimates;
  estimates.reserve(inputs.size());
  std::size_t scans                   = 0;
  std::size_t scans_with_table_rows   = 0;
  std::size_t scans_with_known_widths = 0;
  std::size_t streams                 = 0;
  std::size_t streams_measured        = 0;
  std::size_t streams_with_rows       = 0;
  op::scan::scan_admission_hint const no_hint{};
  for (auto const* input : inputs) {
    if (input->type == op::SiriusPhysicalOperatorType::STREAMING_SOURCE) {
      auto const& stream = input->Cast<op::sirius_physical_streaming_source>();
      ++streams;
      // A closed stream already holds every batch it will deliver, and each batch states its
      // size: count those bytes instead of estimating them. That is every stream of a fragment,
      // which runs only once its inputs are closed.
      if (auto const held = stream.closed_input_bytes()) {
        ++streams_measured;
        estimates.push_back({.measured_bytes = *held});
        continue;
      }
      // Still open: the declared count is all there is. A stream read has no projection or
      // filter pushdown, so every declared column arrives.
      if (stream.declared_rows().has_value()) { ++streams_with_rows; }
      estimates.push_back(
        {stream_admission_row_count(static_cast<uint64_t>(input->estimated_cardinality),
                                    stream.declared_rows()),
         estimate_bytes_per_row(input->types, op_params.avg_variable_column_bytes)});
      continue;
    }
    // The plan generator stamped each GPU scan with the table function's unfiltered row count
    // and any column widths its source could state (see scan_admission_hint). Rows never drop
    // below the planner estimate; widths only replace the configured variable-width average.
    // The hint also lists the columns the scan reads only for pushed-down filters, which it
    // decodes but does not output.
    ++scans;
    auto const* gpu_scan = dynamic_cast<const op::scan::sirius_gpu_scan_operator*>(input);
    auto const& hint     = gpu_scan != nullptr ? gpu_scan->admission_hint() : no_hint;
    if (hint.unfiltered_rows.has_value()) { ++scans_with_table_rows; }
    if (std::ranges::any_of(hint.column_widths,
                            [](auto const& width) { return width.has_value(); }) ||
        std::ranges::any_of(hint.filter_only_columns,
                            [](auto const& column) { return column.width.has_value(); })) {
      ++scans_with_known_widths;
    }

    auto const rows = admission_row_count(static_cast<uint64_t>(input->estimated_cardinality),
                                          hint.unfiltered_rows);
    auto const bytes_per_row =
      scan_bytes_per_row(input->types, hint, op_params.avg_variable_column_bytes);
    estimates.push_back({rows, bytes_per_row});
  }

  // nullopt means at least one input carried no usable row estimate; admit the full capped
  // fleet rather than size the query from what is left.
  auto const total_bytes = total_scan_bytes(estimates);
  if (!total_bytes.has_value()) {
    SIRIUS_LOG_DEBUG(
      "[gpu_alloc] not estimated: no input, or an input without a row count, among {} scan(s) "
      "and {} streaming source(s), {} of them closed and {} open with a declared row count -> "
      "all {} GPU(s)",
      scans,
      streams,
      streams_measured,
      streams_with_rows,
      n_gpus);
    return gpu_ids;
  }

  auto const k = gpu_count_for_bytes(*total_bytes, bpg, n_gpus);
  // Named only when present, so the line keeps one format for plans without streams.
  auto const stream_note =
    streams == 0 ? std::string{} : " and " + std::to_string(streams) + " streaming source(s)";
  if (n_gpus > 1) {
    SIRIUS_LOG_INFO("[gpu_alloc] estimated {} MiB over {} scan(s){} -> {} of {} GPU(s)",
                    *total_bytes / (1024 * 1024),
                    scans,
                    stream_note,
                    k,
                    n_gpus);
  } else {
    // Nothing was decided: the same line, as a diagnostic.
    SIRIUS_LOG_DEBUG("[gpu_alloc] estimated {} MiB over {} scan(s){} -> {} of {} GPU(s)",
                     *total_bytes / (1024 * 1024),
                     scans,
                     stream_note,
                     k,
                     n_gpus);
  }
  SIRIUS_LOG_DEBUG(
    "[gpu_alloc] estimate sources: {} of {} scan(s) sized from the table's unfiltered row count, "
    "{} with column widths from Parquet footers or table statistics; {} of {} streaming "
    "source(s) sized from the bytes they hold, the rest from their declared row count",
    scans_with_table_rows,
    scans,
    scans_with_known_widths,
    streams_measured,
    streams);
  if (static_cast<int>(gpu_ids.size()) > k) { gpu_ids.resize(static_cast<size_t>(k)); }
  return gpu_ids;
}

bool admission_estimate_needed(duckdb::ClientContext& context)
{
  if (!context.registered_state) { return false; }
  auto const sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  // No GPU memory spaces exist before the runtime is initialized, and no query runs on it.
  if (!sirius_ctx || !sirius_ctx->is_initialized()) { return false; }
  // This runs for every statement the optimizer sees, so the setting is read without creating
  // the session's overrides.
  auto const bytes_per_gpu =
    duckdb::current_operator_option(context, &sirius::operator_params::admission_bytes_per_gpu)
      .value_or(0);
  // Off is the common case: answer it before looking at the GPUs.
  if (bytes_per_gpu == 0) { return false; }
  return admission_estimate_needed(bytes_per_gpu,
                                   admission_candidate_gpu_ids(*sirius_ctx).size(),
                                   sirius::log::get_sink()->should_log(sirius::log::level::debug));
}

}  // namespace sirius::planner
