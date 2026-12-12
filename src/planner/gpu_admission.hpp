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

#pragma once

#include "helper/logical_type.hpp"
#include "op/scan/scan_admission_hint.hpp"

#include <absl/functional/function_ref.h>
#include <duckdb/function/table_function.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace duckdb {
class ClientContext;
class NodeStatistics;
class SiriusContext;
}  // namespace duckdb

namespace sirius {
struct operator_params;
}  // namespace sirius

namespace sirius::op {
class sirius_physical_operator;
class sirius_physical_table_scan;
}  // namespace sirius::op

namespace sirius::planner {

/**
 * @brief Visit every GPU_SCAN operator reachable from @p node.
 *
 * Mirrors sirius_physical_plan_generator::set_parent_ops, the canonical full-tree descent.
 * RESULT_COLLECTOR holds its child in `plan`, outside `children[]`; missing it under-counts
 * scans and admits too few GPUs.
 * Allocates nothing, so cleanup paths that must not fail can use it.
 */
void for_each_gpu_scan(const op::sirius_physical_operator& node,
                       absl::FunctionRef<void(const op::sirius_physical_operator&)> visit);

/// @brief Collect every GPU_SCAN operator reachable from @p node, in visit order.
void collect_gpu_scans(const op::sirius_physical_operator& node,
                       std::vector<const op::sirius_physical_operator*>& out);

/**
 * @brief Collect the operators GPU admission sizes a plan from, in visit order: every GPU_SCAN
 * and every STREAMING_SOURCE reachable from @p node, by the same descent as for_each_gpu_scan.
 * Each input is one leaf: a fragment has no scan for the rows it receives as a stream.
 */
void collect_admission_inputs(const op::sirius_physical_operator& node,
                              std::vector<const op::sirius_physical_operator*>& out);

/**
 * @brief Narrow an active-GPU list to the first @p cap entries.
 *
 * @p cap is `topology.gpus_per_query`; 0, negative (rejected at config load), or a value
 * at or above the list size all mean "no cap", so asking for more GPUs than exist yields
 * every GPU rather than failing. Taking a prefix of the sorted list is stable and
 * reproducible but not NUMA-aware — a future allocator should prefer GPUs sharing a NUMA
 * domain over ids 0..k-1.
 */
inline std::vector<int> apply_gpu_cap(std::vector<int> gpu_ids, int cap)
{
  if (cap > 0 && static_cast<std::size_t>(cap) < gpu_ids.size()) {
    gpu_ids.resize(static_cast<std::size_t>(cap));
  }
  return gpu_ids;
}

/**
 * @brief Estimated GPU bytes per row of one column of type @p type.
 *
 * Fixed-width types defer to logical_type::fixed_width_byte_size(), which already tracks the
 * cuDF carrier each one lands in. A fixed-size ARRAY costs a 4-byte list offset per row plus
 * `array_size` elements, each sized by this same rule; the native decoder budgets an ARRAY
 * column by calling this (`op::scan::estimate_decoded_bytes_budget`), so the two cannot drift.
 * Every other variable-width type, and an ARRAY that records no element type or size, has no
 * static width and costs @p avg_var_bytes. Saturates instead of wrapping.
 *
 * Read outside admission too: the kept-side size check of a RIGHT SEMI / RIGHT ANTI join
 * (sirius_plan_comparison_join.cpp) and the distributed planner's broadcast estimate
 * (distributed_plan.cpp) both size rows with estimate_bytes_per_row, whatever
 * `admission_bytes_per_gpu` is.
 */
inline uint64_t column_bytes_per_row(const sirius::logical_type& type, uint64_t avg_var_bytes)
{
  constexpr auto k_max        = std::numeric_limits<uint64_t>::max();
  constexpr uint64_t k_offset = 4;
  if (type.is_fixed_width()) { return uint64_t{type.fixed_width_byte_size()}; }
  if (!type.is_array() || !type.has_child() || type.array_size() == 0) { return avg_var_bytes; }
  auto const element  = column_bytes_per_row(type.array_child(), avg_var_bytes);
  auto const elements = uint64_t{type.array_size()};
  if (element != 0 && elements > (k_max - k_offset) / element) { return k_max; }
  return k_offset + elements * element;
}

/**
 * @brief Estimated GPU bytes per row for a projected column list: the sum of
 * column_bytes_per_row over @p types.
 *
 * Reads *logical* types, so it misses the narrower physical carriers compressed
 * materialization can install, over-charging those columns and biasing admission upward.
 */
inline uint64_t estimate_bytes_per_row(const std::vector<sirius::logical_type>& types,
                                       uint64_t avg_var_bytes)
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  uint64_t total       = 0;
  for (const auto& t : types) {
    auto const width = column_bytes_per_row(t, avg_var_bytes);
    // A wide enough avg_var_bytes wraps the row width to something small, which reads as a
    // tiny query and admits it onto one GPU. Saturate, as the scan totals do.
    if (total > k_max - width) { return k_max; }
    total += width;
  }
  return total;
}

/**
 * @brief column_bytes_per_row with the width a source could supply.
 * @p known_width replaces the estimate when it is set and the column is not fixed-width.
 * Fixed-width columns keep their cuDF carrier width, which is exact; a Parquet footer's encoded
 * size would only under-count those.
 */
inline uint64_t column_bytes_per_row(const sirius::logical_type& type,
                                     uint64_t avg_var_bytes,
                                     std::optional<uint64_t> known_width)
{
  if (known_width.has_value() && !type.is_fixed_width()) { return *known_width; }
  return column_bytes_per_row(type, avg_var_bytes);
}

/**
 * @brief estimate_bytes_per_row with per-column widths where a source could supply them.
 * `known_widths[i]` is the known width of output column i (column_bytes_per_row). Shorter
 * @p known_widths vectors leave the remaining columns on the estimate.
 */
inline uint64_t estimate_bytes_per_row(const std::vector<sirius::logical_type>& types,
                                       uint64_t avg_var_bytes,
                                       const std::vector<std::optional<uint64_t>>& known_widths)
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  uint64_t total       = 0;
  for (std::size_t i = 0; i < types.size(); ++i) {
    auto const width = column_bytes_per_row(
      types[i], avg_var_bytes, i < known_widths.size() ? known_widths[i] : std::nullopt);
    if (total > k_max - width) { return k_max; }
    total += width;
  }
  return total;
}

/**
 * @brief Bytes per row a scan decodes: its output columns plus the columns it reads only to
 * evaluate pushed-down filters (`hint.filter_only_columns`), each sized as by
 * estimate_bytes_per_row with the hint's widths. Saturates instead of wrapping.
 */
inline uint64_t scan_bytes_per_row(const std::vector<sirius::logical_type>& output_types,
                                   const op::scan::scan_admission_hint& hint,
                                   uint64_t avg_var_bytes)
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  uint64_t total       = estimate_bytes_per_row(output_types, avg_var_bytes, hint.column_widths);
  for (const auto& column : hint.filter_only_columns) {
    auto const width = column_bytes_per_row(column.type, avg_var_bytes, column.width);
    if (total > k_max - width) { return k_max; }
    total += width;
  }
  return total;
}

/**
 * @brief Bytes per row of a string column of @p total_rows rows whose source states the decoded
 * size of only @p known_rows of them (@p known_bytes, offsets excluded).
 *
 * The known rows cost their bytes plus cuDF's four-byte offset each; the rest cost
 * @p avg_var_bytes each, so one file or row group without size statistics does not discard what
 * the others state. Rounded up. nullopt when no row is known or the sum overflows: the column
 * then keeps @p avg_var_bytes for every row.
 */
inline std::optional<uint64_t> blended_string_width(uint64_t known_bytes,
                                                    uint64_t known_rows,
                                                    uint64_t total_rows,
                                                    uint64_t avg_var_bytes)
{
  constexpr auto k_max        = std::numeric_limits<uint64_t>::max();
  constexpr uint64_t k_offset = 4;
  if (known_rows == 0) { return std::nullopt; }
  total_rows              = std::max(total_rows, known_rows);
  auto const unknown_rows = total_rows - known_rows;
  if (known_rows > k_max / k_offset) { return std::nullopt; }
  uint64_t bytes = known_rows * k_offset;
  if (known_bytes > k_max - bytes) { return std::nullopt; }
  bytes += known_bytes;
  if (avg_var_bytes != 0 && unknown_rows > (k_max - bytes) / avg_var_bytes) { return std::nullopt; }
  bytes += unknown_rows * avg_var_bytes;
  return bytes / total_rows + (bytes % total_rows != 0);
}

/**
 * @brief blended_string_width for a column the scan reads as @p type, from the decoded
 * byte-array size its Parquet footers state; nullopt unless the type is a scalar VARCHAR.
 *
 * The sizes are those of the files that hold the column as a `VARCHAR`
 * (`transparent::detail::parquet_string_sizes`), but the scan reads every file as the type it
 * bound, which can come from another file: a `LIST<VARCHAR>` needs list offsets as well as string
 * offsets, and a fixed-width type has its own width. So the scan's type decides too, and any
 * other type keeps what it had.
 */
inline std::optional<uint64_t> footer_string_width(const sirius::logical_type& type,
                                                   uint64_t known_bytes,
                                                   uint64_t known_rows,
                                                   uint64_t total_rows,
                                                   uint64_t avg_var_bytes)
{
  if (!type.is_varchar()) { return std::nullopt; }
  return blended_string_width(known_bytes, known_rows, total_rows, avg_var_bytes);
}

/**
 * @brief The row count admission sizes a scan from: the planner's filtered estimate, raised to
 * the table function's unfiltered count when that is known and larger.
 * Under-estimating rows puts a large query on too few GPUs; over-estimating only keeps today's
 * allocation. The planner's filter selectivity under-counts TPC-H range and LIKE filters by
 * 4-5x, so the unfiltered count is the safer floor.
 */
inline uint64_t admission_row_count(uint64_t planner_rows, std::optional<uint64_t> unfiltered_rows)
{
  return unfiltered_rows.has_value() ? std::max(planner_rows, *unfiltered_rows) : planner_rows;
}

/**
 * @brief The row count admission sizes a STREAMING_SOURCE from while the stream is still open:
 * the count the fragment declared for it (`sirius_physical_streaming_source::declared_rows`),
 * or 0 when it declared none.
 *
 * A closed stream is not sized from a row count at all: every batch is already queued, and
 * admission adds up their bytes (`sirius_physical_streaming_source::closed_input_bytes`). No
 * caller admits a fragment before its inputs close today (`exec::streaming_fragment::run()`
 * refuses an open input), so this is the rule for one that starts earlier.
 *
 * DuckDB plans an undeclared stream as one row, so @p planner_rows alone would size it as
 * empty. Zero makes the plan unsized instead (total_scan_bytes), which keeps every candidate
 * GPU; a count declared as 0 does the same. A declared count is raised to @p planner_rows as a
 * scan's is (admission_row_count).
 */
inline uint64_t stream_admission_row_count(uint64_t planner_rows,
                                           std::optional<uint64_t> declared_rows)
{
  return declared_rows.has_value() ? admission_row_count(planner_rows, declared_rows) : 0;
}

/**
 * @brief Add `rows * bytes_per_row` to @p running, saturating instead of wrapping.
 *
 * estimated_cardinality is a planner estimate with no bound, and a wrapped total would read
 * as a small query — admitting the largest onto one GPU. Saturate and let
 * gpu_count_for_bytes clamp to the full fleet instead.
 */
inline uint64_t accumulate_scan_bytes(uint64_t running, uint64_t rows, uint64_t bytes_per_row)
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  if (rows == 0 || bytes_per_row == 0) { return running; }
  if (rows > k_max / bytes_per_row) { return k_max; }
  auto const scan_bytes = rows * bytes_per_row;
  if (running > k_max - scan_bytes) { return k_max; }
  return running + scan_bytes;
}

/**
 * @brief Whether this process's GPUs can keep its part of a RIGHT_SEMI / RIGHT_ANTI kept side.
 *
 * @p kept_bytes estimates the whole kept side. A distributed plan hash-exchanges that side, so
 * each of the @p workers keeps one share of it; one process alone keeps all of it.
 * @p budget_bytes is the residency budget of this process's GPUs.
 */
inline bool kept_side_fits(uint64_t kept_bytes, std::size_t workers, uint64_t budget_bytes)
{
  return kept_bytes / std::max<std::size_t>(1, workers) < budget_bytes;
}

/**
 * @brief Rows of a scan that a filter keeps which holds one column from @p low to @p high, both
 * included, where the column's values run from @p min to @p max and are spread evenly.
 */
inline uint64_t rows_in_value_range(
  uint64_t scan_rows, __int128 min, __int128 max, __int128 low, __int128 high)
{
  low  = std::max(low, min);
  high = std::min(high, max);
  if (high < low) { return 0; }
  // Exact ceiling division. The bounds come from columns of at most 64 bits, so each width is at
  // most 2^64 and the product fits in 128 bits; the kept width is at most the whole, so the result
  // is at most scan_rows. A double would round a count near 2^64 up to a value no uint64_t holds.
  auto const kept  = static_cast<unsigned __int128>(high - low + 1);
  auto const whole = static_cast<unsigned __int128>(max - min + 1);
  return static_cast<uint64_t>((static_cast<unsigned __int128>(scan_rows) * kept + whole - 1) /
                               whole);
}

/// Size of one input of the plan, a GPU scan or a streaming source: a row count and per-row
/// width to estimate it from, or the bytes that were counted.
struct scan_estimate {
  uint64_t rows          = 0;
  uint64_t bytes_per_row = 0;
  /// Set for an input whose bytes were counted, not estimated: a closed streaming source
  /// (`sirius_physical_streaming_source::closed_input_bytes`). The input is exactly this many
  /// bytes, zero included, and `rows` and `bytes_per_row` are not read.
  std::optional<uint64_t> measured_bytes{};
};

/**
 * @brief Total projected bytes the plan's inputs bring in (what its scans decode and its
 * streaming sources hold), or nullopt when the plan cannot be sized.
 *
 * Zero rows is ambiguous — provably empty, or simply unestimated — and the two want
 * opposite treatments. Sirius already reads it as "cannot size" (sirius_physical_sort_sample
 * gates on `estimated_cardinality > 0`), so follow that: one unsized input, or no inputs at
 * all, makes the whole estimate unavailable and admission keeps the full capped fleet
 * rather than sizing from partial information. A measured input is never ambiguous: it adds
 * its bytes, and one that holds nothing adds nothing.
 */
inline std::optional<uint64_t> total_scan_bytes(const std::vector<scan_estimate>& scans)
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  if (scans.empty()) { return std::nullopt; }
  uint64_t total = 0;
  for (auto const& s : scans) {
    if (s.measured_bytes.has_value()) {
      total = *s.measured_bytes > k_max - total ? k_max : total + *s.measured_bytes;
      continue;
    }
    if (s.rows == 0) { return std::nullopt; }
    total = accumulate_scan_bytes(total, s.rows, s.bytes_per_row);
  }
  return total;
}

/**
 * @brief Smallest GPU count that keeps @p total_bytes under @p bytes_per_gpu per GPU.
 *
 * Result is clamped to [1, @p n_gpus]: a query always gets at least one GPU and never
 * more than are available. Returns @p n_gpus when @p bytes_per_gpu is 0 (estimation
 * disabled) or when @p total_bytes is 0 (nothing to size against).
 */
inline int gpu_count_for_bytes(uint64_t total_bytes, uint64_t bytes_per_gpu, int n_gpus)
{
  if (bytes_per_gpu == 0 || total_bytes == 0 || n_gpus <= 1) { return std::max(n_gpus, 1); }
  // 1 + (x-1)/y rather than (x+y-1)/y: the latter wraps once x nears UINT64_MAX, and a
  // wrapped quotient narrowed to int can go negative and clamp down to a single GPU —
  // admitting the largest queries onto the least hardware. Clamp in 64-bit before narrowing.
  auto const required = 1ULL + (total_bytes - 1) / bytes_per_gpu;
  return static_cast<int>(std::min<uint64_t>(required, static_cast<uint64_t>(n_gpus)));
}

/// @brief Every GPU of @p runtime: one id per GPU memory space, ascending.
[[nodiscard]] std::vector<int> runtime_gpu_ids(duckdb::SiriusContext& runtime);

/// @brief The GPUs a query can be admitted to: runtime_gpu_ids capped by
/// `topology.gpus_per_query` (apply_gpu_cap). The engine admits from this list and the plan
/// generator decides from its size whether to collect admission hints, so the two agree.
[[nodiscard]] std::vector<int> admission_candidate_gpu_ids(duckdb::SiriusContext& runtime);

/**
 * @brief Whether admission sizes a query at all, and so whether the per-scan facts it sizes from
 * are worth collecting at plan time.
 *
 * It does when `admission_bytes_per_gpu` is non-zero and the estimate can narrow the query's GPU
 * set, which takes more than one candidate GPU. With a single GPU the estimate decides nothing;
 * it is computed only for its DEBUG log line, which is how an estimate is checked against real
 * scan sizes on a single-GPU host.
 */
inline bool admission_estimate_needed(uint64_t bytes_per_gpu,
                                      std::size_t n_gpus,
                                      bool debug_logging)
{
  return bytes_per_gpu != 0 && (n_gpus > 1 || (n_gpus == 1 && debug_logging));
}

/// @brief admission_estimate_needed for a query planned in @p context: its
/// `admission_bytes_per_gpu`, the GPUs `topology.gpus_per_query` leaves it, and whether DEBUG
/// logging is on. False when Sirius is not registered on the connection.
[[nodiscard]] bool admission_estimate_needed(duckdb::ClientContext& context);

/**
 * @brief The GPUs the query of @p plan is admitted with: a prefix of @p gpu_ids, its candidates
 * (admission_candidate_gpu_ids).
 *
 * A non-zero `admission_bytes_per_gpu` narrows the candidates to the smallest count that keeps the
 * plan's estimated input bytes under it per GPU (gpu_count_for_bytes). The estimate reads each GPU
 * scan's planner row count, output types and admission hint. A streaming source that is closed
 * adds the bytes of the batches it holds, which is its real size; one still open adds its
 * declared row count times the widths of its column types (stream_admission_row_count). Every
 * candidate is kept when the setting is `0`, when the plan cannot be sized (total_scan_bytes: an
 * input without a row count, such as an open stream whose fragment declared none), or on a
 * single GPU, where the estimate is only logged at DEBUG.
 */
[[nodiscard]] std::vector<int> admitted_gpu_ids(const op::sirius_physical_operator& plan,
                                                std::vector<int> gpu_ids,
                                                const operator_params& op_params);

namespace detail {
// Metadata-only helpers shared with admission regression tests.
std::optional<uint64_t> reported_row_count(const duckdb::NodeStatistics& stats);

/// The row count the `cardinality` callback of @p function reports, before filters; nullopt when
/// the function has no such callback or no bind data, the callback reports nothing or zero rows,
/// or it fails with an ordinary error. A cancelled query, a failed allocation and DuckDB's
/// internal and fatal errors propagate.
std::optional<uint64_t> table_function_row_count(duckdb::ClientContext& context,
                                                 const duckdb::BoundTableFunction& function,
                                                 const duckdb::FunctionData* bind_data);

/// The longest string, in bytes, that the statistics of @p function report for table column
/// @p column; nullopt when the function has no statistics callback, the column's statistics are
/// not string statistics or state no maximum length, or the callback fails with an ordinary
/// error. A cancelled query, a failed allocation and DuckDB's internal and fatal errors
/// propagate. Asks `statistics_extended` first: DuckDB tables (`seq_scan`) register only that one.
std::optional<uint64_t> table_function_max_string_bytes(duckdb::ClientContext& context,
                                                        const duckdb::BoundTableFunction& function,
                                                        const duckdb::FunctionData* bind_data,
                                                        duckdb::column_t column);
}  // namespace detail

/**
 * @brief Derive a GPU scan's admission hint from its DuckDB table function while the plan
 *        generator still holds the function and bind data.
 *
 * Rows, before any filter: for a Parquet scan, the sum of its files' footer row counts
 * (`transparent::parquet_scan_row_count`, present when the footer statistics pass covered the
 * scan); otherwise the table function's `cardinality` callback (`TableScanCardinality` for
 * DuckDB tables, and DuckDB's own estimate for a Parquet scan the footer pass did not cover). A
 * count of zero from the callback is read as unknown, since a callback can report zero for a
 * count it does not have. A footer total is exact and is kept, zero included.
 *
 * Widths, for scalar VARCHAR columns only: for a Parquet scan, the decoded byte-array sizes its
 * footers state (`transparent::parquet_scan_string_sizes`) plus the 4-byte offset word, with
 * @p avg_var_bytes for the rows of the files and row groups that state none
 * (footer_string_width); otherwise the maximum string length in the table function's statistics
 * (`statistics_extended`, or `statistics` where that is the only callback) plus the offset.
 * Unknown widths, and nested columns, retain the configured average. The columns the scan reads
 * only for pushed-down filters are listed with their widths.
 *
 * A callback that fails with an ordinary error leaves its fact unknown. A cancelled query, a
 * failed allocation and DuckDB's internal and fatal errors propagate.
 */
op::scan::scan_admission_hint derive_scan_admission_hint(duckdb::ClientContext& context,
                                                         const op::sirius_physical_table_scan& scan,
                                                         uint64_t avg_var_bytes);

}  // namespace sirius::planner
