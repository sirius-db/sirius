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

// sirius
#include <helper/logical_type.hpp>
#include <op/scan/hive_partition.hpp>
#include <op/scan/owning_table_view.hpp>

// duckdb
#include <duckdb/common/column_index.hpp>
#include <duckdb/common/constants.hpp>
#include <duckdb/common/multi_file/multi_file_data.hpp>
#include <duckdb/common/types.hpp>
#include <duckdb/common/vector.hpp>
#include <duckdb/planner/expression.hpp>
#include <duckdb/planner/table_filter.hpp>

// cudf
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

// standard library
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace sirius::op::scan {

/// Materialized data roles and ordered output slots, resolved when the scan plan is built.
struct scan_column_layout {
  /// DELETE_KEY: read only so a delete keyed on VALUES (an Iceberg equality delete) can match
  /// rows; dropped with the other non-output columns. Kept apart from FILTER_ONLY because a
  /// filter-only column may be replaced by a predicate's BOOL8 answer, and a key must keep its
  /// values. A key that is also filtered on is DELETE_KEY; one that is also output is OUTPUT.
  enum class data_role : std::uint8_t { OUTPUT, FILTER_ONLY, ROW_COUNT_CARRIER, DELETE_KEY };
  std::vector<data_role> data_roles;               ///< One role per reader data column, in D order.
  std::vector<std::size_t> output_data_positions;  ///< M slots, in output order.
  std::vector<std::size_t> materialized_primary_indices;  ///< M order, including virtuals.
  std::optional<std::size_t> output_prefix_width;         ///< No promise when unset.
  bool output_is_identity = false;
};

/**
 * @brief Canonical plan for a parquet-style scan.
 *
 * Built once by the scan operator from DuckDB planner inputs (column_ids,
 * projection_ids, names, returned_types, partition_indices). All downstream
 * consumers — reader column projection, filter-expression building, hive
 * injection, post-filter output assembly — read from this single structure
 * instead of maintaining parallel vectors.
 *
 * The scan plan maps the following spaces (R additionally contains optional
 * cuDF provenance columns before the physical D suffix):
 *   P = primary index       (position in DuckDB's full schema @c names / @c returned_types)
 *   C = column_ids position (position in the operator's @c column_ids list)
 *   D = physical position   (position in the reader's physical suffix, after hive removal)
 *   M = materialized pos.   (D followed by synthesized parquet virtual columns)
 *
 * Hive-partition columns live in P-space but are not in the parquet file, so
 * they never appear in D-space. They are injected post-read into the final
 * output in the order column_ids expects. Also, pure filter columns live in D-space
 * but are not in the final output layout, so they are dropped after filter evaluation.
 */
struct scan_plan {
  /// ROW_ID and LAST_UPDATED_SEQUENCE_NUMBER are the row-lineage columns of an Iceberg V3 table.
  enum class parquet_virtual_column_kind : std::uint8_t {
    FILENAME,
    FILE_INDEX,
    FILE_ROW_NUMBER,
    ROW_ID,
    LAST_UPDATED_SEQUENCE_NUMBER
  };
  /// True for a kind computed from a row's position in its file.
  static constexpr bool reads_row_position(parquet_virtual_column_kind kind)
  {
    return kind == parquet_virtual_column_kind::FILE_ROW_NUMBER ||
           kind == parquet_virtual_column_kind::ROW_ID;
  }
  static constexpr bool is_row_lineage(parquet_virtual_column_kind kind)
  {
    return kind == parquet_virtual_column_kind::ROW_ID ||
           kind == parquet_virtual_column_kind::LAST_UPDATED_SEQUENCE_NUMBER;
  }

  /// A user-visible column synthesized from per-row parquet provenance.
  struct virtual_column {
    duckdb::column_t column_id;
    std::string name;
    sirius::logical_type type;
    parquet_virtual_column_kind kind;
    std::size_t materialized_idx;  ///< M = D.size() + virtual ordinal
  };

  /// A column produced by the parquet reader, in batch order.
  struct data_column {
    std::size_t primary_idx;  ///< P — index into the DuckDB schema
    std::string name;         ///< parquet column name
  };

  /// A column that is constant over a file and is injected after read: from the file path, or NULL
  /// for a column that the file marks as always NULL.
  struct partition_column {
    std::size_t primary_idx;    ///< P — index into the DuckDB schema
    std::string name;           ///< partition key name (e.g. "year")
    sirius::logical_type type;  ///< DuckDB type for the cudf scalar factory
    bool always_null = false;   ///< NULL in every row; has no value in the file path
  };

  /// One entry per final output column, in the order DuckDB expects.
  struct output_entry {
    enum source_t : std::uint8_t { DATA, PARTITION };
    source_t source;
    std::size_t idx;  ///< M position (if DATA) or partition_columns index (if PARTITION)
  };

  /// Columns read from parquet, in D order.
  std::vector<data_column> data_columns;

  /// Partition columns injected post-read.
  std::vector<partition_column> partition_columns;

  /// User-visible parquet virtual columns, in synthesis/M-space order.
  std::vector<virtual_column> virtual_columns;

  /// Final output layout. Length equals the scan operator's @c types.size().
  std::vector<output_entry> output_layout;
  scan_column_layout columns;

  /// C → M map; partitions and unmaterialized columns have no entry.
  std::vector<std::optional<std::size_t>> batch_position_by_column_id;

  /// Primary indices of hive-partition columns. Supplied to
  /// @c convert_table_filters_to_expression so those filters are dropped
  /// from pushdown (they aren't in the parquet file).
  std::unordered_set<std::size_t> partition_primary_indices;

  /// True iff the reader needs explicit column projection — set when the planner
  /// pruned or reordered columns (non-empty @c projection_ids, OR a pruned /
  /// reordered @c column_ids subset even when @c projection_ids is empty — the
  /// no-projection-pushdown @c sirius_read_parquet case; see
  /// @c column_ids_need_reader_projection) or when hive-partition columns must be
  /// dropped from the physical read. When false, the reader's natural "read
  /// everything in column_ids order" output already matches what the pipeline
  /// expects, and the scan can skip @c set_column_names and per-file name-based
  /// leaf resolution.
  bool needs_reader_projection = false;
  /// D index of the row-count carrier a column-less scan reads instead of its
  /// natural batch (see build_scan_plan). Unset when the scan reads real
  /// columns or when no fixed-width column was available.
  std::optional<std::size_t> carrier_batch_index;

  //===--------------------------------------------------------------------===//
  // Convenience views
  //===--------------------------------------------------------------------===//

  [[nodiscard]] bool has_partitions() const { return !partition_columns.empty(); }
  [[nodiscard]] bool has_user_virtual_columns() const { return !virtual_columns.empty(); }

  /// True iff the scan is producing a strict subset / reordering of the file's
  /// columns — i.e. the reader must be told which columns to read.
  [[nodiscard]] bool is_projected() const;

  /// Names of data columns in D order. Used for @c reader_options.set_column_names
  /// and as the D-indexed resolver for AST filter translation.
  [[nodiscard]] std::vector<std::string> data_column_names() const;

  /// Resolve a D-space index to a parquet column name, for use as the AST
  /// translator's name resolver.
  [[nodiscard]] std::string batch_column_name(duckdb::idx_t batch_position) const;

  /// D positions read only for pushed-down table filters.
  [[nodiscard]] std::unordered_set<std::size_t> filter_only_batch_positions() const;
  /// D positions read only as value-delete keys.
  [[nodiscard]] std::unordered_set<std::size_t> delete_key_batch_positions() const;
  /// D positions absent from the output, including a row-count carrier.
  [[nodiscard]] std::unordered_set<std::size_t> non_output_batch_positions() const;
};

/// Bound virtual-column metadata, kept separate from the physical schema.
struct bound_virtual_column {
  duckdb::column_t column_id;
  std::string name;
  sirius::logical_type type;
  /// Present for legacy options, whose columns use ordinary schema positions.
  std::optional<scan_plan::parquet_virtual_column_kind> kind;
};

//===--------------------------------------------------------------------===//
// Output assembly — free functions
//===--------------------------------------------------------------------===//

/// True when the reader's natural batch needs to be reshaped to match the plan's
/// final output layout — i.e. when @ref assemble_scan_output should be called.
///
/// Returns @c false in two short-circuit cases where the reader's output flows
/// through to the pipeline unchanged:
///   1. @c output_layout is empty (SELECT count(*) — emitting a 0-column table
///      would erase the row count downstream count-style aggregations consume).
///   2. The plan is a trivial identity: no partitions, and @c output_layout
///      covers @c data_columns 1:1 in order.
[[nodiscard]] bool needs_output_assembly(scan_plan const& plan);

/// How many leading materialized (M-space) columns the output reads: one past the largest @c DATA
/// index in @c output_layout, whatever the entries' order, duplicates, or virtual columns. Nullopt
/// when @c output_layout has no @c DATA entry (SELECT count(*), a partition-only output, or a
/// row-count carrier scan).
[[nodiscard]] std::optional<std::size_t> output_prefix_width(scan_plan const& plan) noexcept;

/// True when the output is exactly the leading reader data columns in order: no partitions, a
/// non-empty @c output_layout no longer than @c data_columns (so no synthesized virtual column),
/// and output column k is @c DATA(k) for every k. Unlike @ref needs_output_assembly, materialized
/// columns past that prefix (pure-filter columns) may follow.
[[nodiscard]] bool output_is_leading_prefix(scan_plan const& plan) noexcept;

/// Select the materialized (M-space) @p positions of @p table, in order.
///
/// Without repeated positions the result is a non-owning selection of @p table. Otherwise it is
/// owned: each repeat of an earlier position is copied before the selected columns are released, so
/// a failed copy leaves @p table owning the source that submitted copies read.
///
/// @param table      The batch to select from (consumed unless a copy fails).
/// @param positions  Positions in the currently-exposed view of @p table, in output order.
/// @param stream     CUDA stream for the copies.
/// @param mr         Resource for copied and released columns.
[[nodiscard]] owning_table_view select_scan_columns(owning_table_view&& table,
                                                    std::span<std::size_t const> positions,
                                                    ::cuda::stream_ref stream,
                                                    ::cuda::mr::device_resource_ref mr);

/// Reshape the materialized M-order batch to the plan's output layout.
///
/// Input DATA indexes are materialized M-space positions: reader columns followed by synthesized
/// parquet virtual columns. With no partitions, a unique projection/reordering is expressed as a
/// non-owning @ref owning_table_view selection; duplicate output entries allocate copies after the
/// first occurrence. With partitions, the reader batch is materialized and rebuilt, moving unique
/// DATA columns out, copying duplicate DATA outputs, and synthesizing constant PARTITION columns
/// from @p partition_values.
///
/// Returns @p table unchanged when @c output_layout is empty (SELECT count(*) —
/// emitting a 0-column table would erase the row count downstream aggregations
/// consume).
///
/// @param table             The materialized M-order batch to reshape (consumed).
/// @param plan              The scan plan describing the layout.
/// @param partition_values  Partition values for this split, in
///                          @c partition_columns order. Empty when the plan has
///                          no partition columns.
/// @param stream            CUDA stream for any GPU work (scalar-backed column
///                          construction on the partition path).
/// @param mr                Resource for released, copied, and constructed output columns.
[[nodiscard]] owning_table_view assemble_scan_output(
  scan_plan const& plan,
  owning_table_view&& table,
  std::vector<std::string> const& partition_values,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

/// Materialized-batch (M-space) positions of the output DATA columns, in @c output_layout order.
/// Empty when @c output_layout has no DATA entries (SELECT count(*) or a partition-only output), in
/// which case the caller gathers all columns instead.
/// @param plan  The scan plan describing the layout.
[[nodiscard]] std::vector<cudf::size_type> output_data_positions(scan_plan const& plan);

/// Build a scan_plan from DuckDB planner inputs. See @c scan_plan for semantics.
///
/// @param column_ids          Column ids exposed by the table function.
/// @param projection_ids      Indices into column_ids that the planner projects
///                            (first @c projected_output_count entries are outputs;
///                             remaining entries are pure-filter columns that
///                             must be read for filter evaluation but not emitted).
///                            Empty = read everything in column_ids order.
/// @param names               DuckDB schema column names.
/// @param returned_types      DuckDB schema column types.
/// @param projected_output_count   The scan operator's types.size() — used to split
///                            projection_ids into output vs pure-filter.
/// @param delete_key_primary_indices  Schema indices of value-delete keys. A non-output data
///                            column among them takes the DELETE_KEY role instead of FILTER_ONLY.
///                            They must already be reachable through @p projection_ids.
/// @param partition_indices   Hive partition indices advertised by the bind data.
///                            TODO: other partition indices may need to be supported for other
///                            formats.
/// @param always_null_primary_indices  Schema indices of columns that the files mark as always
///                            NULL (logical type UNKNOWN). They are not read: cuDF decodes one to
///                            a string column whose offsets it leaves uninitialized.
scan_plan build_scan_plan(duckdb::vector<duckdb::ColumnIndex> const& column_ids,
                          duckdb::vector<duckdb::idx_t> const& projection_ids,
                          duckdb::vector<std::string> const& names,
                          duckdb::vector<sirius::logical_type> const& returned_types,
                          std::size_t projected_output_count,
                          duckdb::vector<duckdb::HivePartitioningIndex> const& partition_indices,
                          std::vector<bound_virtual_column> const& virtual_columns = {},
                          bool allow_metadata_only                                 = false,
                          std::span<std::size_t const> delete_key_primary_indices  = {},
                          std::span<std::size_t const> always_null_primary_indices = {});

/// True when @p column_ids is a pruned or reordered subset of the full schema (of
/// size @p full_schema_size) — a non-identity projection the cuDF reader must
/// honor by name even when @c projection_ids is empty (the case for
/// @c sirius_read_parquet, which DuckDB plans without projection pushdown, so the
/// reader would otherwise return the full file width and the plan would assemble
/// the wrong columns by compacted position). False for an empty or virtual-only
/// @p column_ids (@c count(*) — no real column to project by; @c build_scan_plan
/// gives such scans a row-count carrier) and for a full-identity @c SELECT * read.
/// @c build_scan_plan (to set
/// @c needs_reader_projection) and the parquet ingestible (to enforce the
/// column-names invariant) share this so their contracts agree.
[[nodiscard]] bool column_ids_need_reader_projection(
  duckdb::vector<duckdb::ColumnIndex> const& column_ids, std::size_t full_schema_size);

}  // namespace sirius::op::scan
