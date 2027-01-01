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

// sirius
#include <absl/functional/function_ref.h>
#include <helper/logical_type.hpp>
#include <memory/size_arithmetic.hpp>
#include <op/scan/field_id_mapping.hpp>
#include <op/scan/gpu_ingestible.hpp>
#include <op/scan/row_group_metadata.hpp>  // row_group_slice + hybrid_scan_reader
#include <op/scan/scan_plan.hpp>
#include <op/scan/table_scan/parquet_physical_profile.hpp>
#include <sirius_config.hpp>

// duckdb
#include <duckdb/common/column_index.hpp>
#include <duckdb/common/multi_file/multi_file_data.hpp>
#include <duckdb/common/types.hpp>
#include <duckdb/common/vector.hpp>
#include <duckdb/planner/expression.hpp>
#include <duckdb/planner/table_filter.hpp>

// cudf
#include <cudf/io/parquet.hpp>
#include <cudf/io/text/byte_range_info.hpp>

// standard library
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::op::scan::lake {
struct bound_declaration;
struct scan_observer;
class statement_report;
}  // namespace sirius::op::scan::lake
namespace sirius::scan_manager {
class sirius_scan_manager;
}  // namespace sirius::scan_manager
namespace sirius::transparent {
class read_view_registry;
}

namespace sirius::op {
class sirius_dynamic_filter_set;
class dynamic_filter_snapshot;
}  // namespace sirius::op

namespace sirius::op::scan {

//===----------------------------------------------------------------------===//
// parquet_ingestible_table_info
//===----------------------------------------------------------------------===//
/// Observers need the backend actually selected, not the one requested.
class selected_backends {
 public:
  void record(std::string_view path, std::string_view endpoint)
  {
    std::lock_guard lock(_mutex);
    _endpoints.insert_or_assign(std::string(path), std::string(endpoint));
  }
  /// The endpoint last selected for @p path; nullopt when no backend was selected for it.
  [[nodiscard]] std::optional<std::string> of(std::string_view path) const
  {
    std::lock_guard lock(_mutex);
    auto const found = _endpoints.find(path);
    if (found == _endpoints.end()) return std::nullopt;
    return found->second;
  }

 private:
  mutable std::mutex _mutex;
  std::map<std::string, std::string, std::less<>> _endpoints;
};

/// Parallel to resolved_file_paths. The binding owns the original names, tags and endpoints
/// even if the host retires the generation before the last split finishes.
struct declared_read {
  std::vector<std::uint64_t> file_bytes;
  std::shared_ptr<lake::scan_observer> observer;
  std::shared_ptr<lake::statement_report> report;
  std::shared_ptr<lake::bound_declaration const> binding;
  std::vector<std::string_view> strong_tags;
  std::vector<std::string_view> locations;
  std::vector<std::string_view> endpoints;
  std::stop_token stop;
  std::shared_ptr<selected_backends> selected;

  void check_stop() const;

  [[nodiscard]] std::string_view strong_tag_of(std::size_t file) const noexcept
  {
    return file < strong_tags.size() ? strong_tags[file] : std::string_view{};
  }
  [[nodiscard]] std::string_view location_of(std::size_t file) const noexcept
  {
    return file < locations.size() ? locations[file] : std::string_view{};
  }
  [[nodiscard]] std::string_view endpoint_of(std::size_t file) const noexcept
  {
    return file < endpoints.size() ? endpoints[file] : std::string_view{};
  }
};

/// Records context failures, replacing an unbound path or a failed route with a lake error.
/// Typed control signals remain the caller's to propagate.
void note_io_context_failure(declared_read const& declared,
                             bool routed,
                             std::exception_ptr failure);

[[noreturn]] void rethrow_io_context_failure(declared_read const& declared,
                                             bool routed,
                                             std::exception_ptr failure);

/// Allocate fixed, typed failure signals before issuing remote work.
void prepare_remote_read_errors();

/// The opener and the checks use the same handle. The callable is never retained.
std::shared_ptr<cucascade::io::datasource> open_declared_file(
  declared_read const& declared,
  std::size_t index,
  std::string_view path,
  absl::FunctionRef<std::shared_ptr<cucascade::io::datasource>()> open,
  std::stop_token task_stop = {});

/**
 * @brief Parquet scan description; factory for @c parquet_gpu_ingestible.
 */
class parquet_ingestible_table_info : public ingestible_table_info {
 public:
  /// Adapter-owned hook for per-file mapping preparation.  The shared Parquet core supplies
  /// only the verified footer, identity, and semantic requirements; the adapter decides how
  /// those requirements become an immutable mapping.  A null hook keeps the built-in
  /// iceberg_flat_v1 compiler as the compatibility path.
  using field_mapping_preparer =
    std::function<std::shared_ptr<field_id_mapping const>(std::shared_ptr<parquet_metadata const>,
                                                          std::string const&,
                                                          materialization_program,
                                                          std::vector<field_requirement>)>;

  duckdb::vector<duckdb::LogicalType> bound_types;      // Full nested bind schema, in P-space.
  std::optional<iceberg_table_schema> physical_schema;  // Populated by the S3 Iceberg lowering.
  // iceberg_flat_v1 rules exported from trusted DuckDB binding, in P-space.
  std::optional<std::vector<field_requirement>> field_mapping_requirements;
  field_mapping_preparer prepare_field_mapping;
  std::unordered_set<std::string> files_without_partition_values;
  bound_table_scan physical_contract;
  leaf_set semantic_columns;
  duckdb::vector<sirius::logical_type> returned_types;
  std::vector<std::string> resolved_file_paths;
  /// Per-file byte ranges `[start, start+length)`, parallel to @ref resolved_file_paths. An
  /// empty outer vector means every file is read whole; so does an empty list, or one holding
  /// a `(0,0)` range, for one file. A ranged file reads only the row groups whose start offset
  /// falls inside one of its ranges (see parquet_byte_range.hpp) — the mechanism behind
  /// distributed byte-range splits, where N ranges of one file must read every row exactly
  /// once across scan instances. One file keeps one entry even when this scan owns several of
  /// its ranges: the bound read view requires one entry per bound file.
  std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>> resolved_file_ranges;
  /// Parallel to @ref resolved_file_paths when the scan reads a row-lineage column, else empty.
  /// A file without an entry has no first row id: its rows read NULL, whatever it stores.
  std::vector<std::optional<file_row_lineage>> resolved_file_lineage;
  /// The size each file had when a distributed split cut its ranges, parallel to
  /// @ref resolved_file_paths; empty when no split sized the files. Every worker cut from the
  /// same sizes, so a file of another size at read time is not the file the split was made for.
  std::vector<std::uint64_t> resolved_file_bytes;
  /// Indices in the distributed scan's original file list, parallel to resolved_file_paths.
  /// Splits of one occurrence share an index. Repeated paths have distinct indices.
  std::vector<std::size_t> distributed_file_indices;

  /// Sets this scan's files and byte ranges, with sizes and original indices for distributed
  /// splits. A Substrait scan supplies its own ranges without distributed indices.
  void set_splits(std::vector<std::string> files,
                  std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>> ranges,
                  std::vector<std::uint64_t> bytes = {},
                  std::vector<std::size_t> indices = {})
  {
    resolved_file_paths      = std::move(files);
    resolved_file_ranges     = std::move(ranges);
    resolved_file_bytes      = std::move(bytes);
    distributed_file_indices = std::move(indices);
  }
  duckdb::vector<duckdb::ColumnIndex> column_ids;
  duckdb::vector<duckdb::idx_t> projection_ids;
  duckdb::vector<std::string> names;
  duckdb::unique_ptr<duckdb::TableFilterSet> table_filters;
  duckdb::vector<duckdb::HivePartitioningIndex> partition_indices;
  std::vector<bound_virtual_column> virtual_columns;
  /// Sirius-side dynamic join filters published by a build-side hash join. Null when none are
  /// wired. The ingestible uses AST-capable filters for row-group pruning; the downstream
  /// dynamic-filter operator applies membership filters post-decode.
  std::shared_ptr<sirius::op::sirius_dynamic_filter_set> sirius_dynamic_filters;
  /// Query-local contract registry. After read-view comparison it exposes the physical
  /// original's evidence record without copying it or issuing planning-time I/O.
  std::shared_ptr<sirius::transparent::read_view_registry> read_views;

  /// Target decoded column-buffer budget for one data-batch split. Consumed
  /// only by parquet_batch_coalescer when it bundles files / chunks row groups —
  /// the ingestible's metadata scan operates one file at a time and does no batching.
  std::size_t approximate_batch_size = sirius::config::DEFAULT_SCAN_TASK_BATCH_SIZE;
  std::size_t projected_output_count = 0;
  /// Schema (P-space) indices of value-delete keys, already reachable through @ref column_ids
  /// and @ref projection_ids. The plan gives those the query does not output the DELETE_KEY role.
  std::vector<std::size_t> delete_key_primary_indices;
  /// The bound schema is a caller's declaration, not what a binder read from the files: every
  /// file is checked against all of it at open, whether or not a column is read.
  bool validate_declared_schema = false;
  /// Optional P-space nullability contract for a declared schema.
  std::vector<uint8_t> declared_nullable;
  /// A pinned table is matched by file set and column names; it knows neither the scan's byte
  /// ranges nor a declared type.
  bool cached_rows_allowed = true;
  /// Only Lake scans carry a declaration here. A bound Parquet scan also checks its schema.
  std::shared_ptr<declared_read const> declared;
  /// Output ordinals the plan carries as DICTIONARY32. The reader then returns dictionary columns
  /// (it can only do so for every flat string column at once); the scan core decodes the others.
  std::vector<std::size_t> dictionary_outputs;

  parquet_ingestible_table_info() = default;

  bool allows_cached_rows() const override { return cached_rows_allowed; }

  /// True when file @p index is read whole (no ranges, or a `(0,0)` range among them).
  [[nodiscard]] bool reads_whole_file(std::size_t index) const
  {
    if (index >= resolved_file_ranges.size()) { return true; }
    auto const& ranges = resolved_file_ranges[index];
    return ranges.empty() || std::any_of(ranges.begin(), ranges.end(), [](auto const& range) {
             return range.first == 0 && range.second == 0;
           });
  }

  /// True when the scan reads every row group of file @p index: the file is read whole, or one
  /// of its ranges starts at 0 and spans the size the split was cut from.
  [[nodiscard]] bool covers_whole_file(std::size_t index) const
  {
    if (reads_whole_file(index)) { return true; }
    if (index >= resolved_file_bytes.size()) { return false; }
    return std::any_of(resolved_file_ranges[index].begin(),
                       resolved_file_ranges[index].end(),
                       [&](auto const& range) {
                         return range.first == 0 && range.second >= resolved_file_bytes[index];
                       });
  }

  /// True when any file is read through byte ranges rather than whole.
  [[nodiscard]] bool has_byte_ranges() const
  {
    for (std::size_t i = 0; i < resolved_file_ranges.size(); ++i) {
      if (!reads_whole_file(i)) { return true; }
    }
    return false;
  }

  [[nodiscard]] std::span<std::string const> column_names() const override { return names; }

  [[nodiscard]] std::span<std::string const> file_paths() const override
  {
    return std::span<std::string const>(resolved_file_paths.data(), resolved_file_paths.size());
  }

  [[nodiscard]] std::string display_name() const override
  {
    return resolved_file_paths.empty() ? "<unknown>" : resolved_file_paths.front();
  }

  [[nodiscard]] bool has_requested_user_virtual_columns() const;
};

/// Canonical identity form for a parquet file path so pinned-cache matching
/// (@ref cache_entry_info::can_serve_with_columns, a raw set-equality on
/// resolved_file_paths) is independent of spelling: relative vs absolute,
/// redundant '/', './..', 'file://', and symlinks all collapse. Remote URIs
/// (scheme://) pass through. Apply ONLY at the cache-identity boundary
/// (cache_entry_info): resolved_file_paths on the bind info stay as bound, so
/// Hive partition parsing reads the original path and is not confused by a
/// symlink-resolved 'key=value' directory segment.
[[nodiscard]] std::string canonical_scan_file_path(std::string const& raw);

/// In-place @ref canonical_scan_file_path over a resolved-file-path vector.
void canonicalize_scan_file_paths(std::vector<std::string>& paths);

struct filename_column_size_estimate {
  std::size_t output_bytes;
  std::size_t working_bytes;
};

/// Size the repeated filename column, temporary pointer/length pairs, and the
/// scalar's device character buffer. Empty columns need no device allocation.
/// Uses the active cuDF large-string settings and saturates on overflow.
[[nodiscard]] filename_column_size_estimate estimate_filename_column_size(std::size_t rows,
                                                                          std::size_t path_bytes);

/// Physical source semantics are independent of reader provenance requests.
enum class parquet_source_kind { PLAIN_PARQUET, ICEBERG };
enum class parquet_read_mode { READER, METADATA_ONLY };

//===----------------------------------------------------------------------===//
// parquet_split_info
//===----------------------------------------------------------------------===//
/**
 * @brief Per-split scan metadata for a parquet row-group batch.
 *
 * One emitted by @c parquet_gpu_ingestible::next_split_provider for each
 * row-group partition. Carries everything @c materialize_table needs to
 * issue the read: the byte-range slices (with their per-file ioctx +
 * io_object), the shared reader options (column projection / filter
 * pushdown), the canonical scan plan, and the per-batch pushdown safety
 * flag.
 */
class parquet_split_info : public scan_info {
 public:
  explicit parquet_split_info(std::vector<fadvise_entry> hints, std::stop_token prefetch_stop = {})
    : scan_info(std::move(hints), std::move(prefetch_stop))
  {
  }

  /// The column-chunk byte ranges this split reads, one vector per entry of
  /// @c rg_slices (empty for a slice with no metadata or no row groups).
  ///
  /// Computed once by the coalescer, which already walks them to build this
  /// split's fadvise hints, and handed over here so materialization can reuse
  /// them: each computation builds a @c hybrid_scan_reader and walks the
  /// footer's row groups, which is far from free on a many-row-group file.
  [[nodiscard]] std::span<std::vector<cudf::io::text::byte_range_info> const>
  column_chunk_byte_ranges() const
  {
    return _column_chunk_ranges;
  }

  void set_column_chunk_byte_ranges(
    std::vector<std::vector<cudf::io::text::byte_range_info>> ranges)
  {
    _column_chunk_ranges = std::move(ranges);
  }

  /// Row-group slices for this batch — possibly across multiple parquet
  /// files when the per-file row groups don't fill the byte budget.
  std::vector<row_group_slice> rg_slices;
  parquet_source_kind source_kind = parquet_source_kind::PLAIN_PARQUET;
  parquet_read_mode read_mode     = parquet_read_mode::READER;
  /// Shared parquet_reader_options (column projection, filter pushdown
  /// when AST translation succeeded). Shared across every split emitted
  /// by the same batch.
  std::shared_ptr<cudf::io::parquet_reader_options> reader_options;
  std::shared_ptr<field_id_mapping const> field_mapping;
  /// Canonical scan_plan for the table, shared across every split of
  /// this ingestible.
  std::shared_ptr<scan_plan const> plan;
  /// When true, @c materialize_table MUST NOT call @c set_filter on its
  /// reader options; the parquet file has a FLBA-decimal column whose
  /// row-group stats cudf cannot compare against an AST literal. The
  /// filter still applies post-decode via @c expression_evaluator.
  bool disable_filter_pushdown = false;
  // Delete matching for qualified virtual-column scans. Without virtual columns,
  // Iceberg retains unfiltered input runs and applies deletes before predicates.
  bool requires_row_positions = false;
  // Reader decisions are fixed when the coalescer emits this split. Dynamic
  // eligibility is subsequently restricted to the task device, never refreshed.
  bool static_reader_filter_ready = false;
  std::shared_ptr<sirius::op::dynamic_filter_snapshot const> position_filter_snapshot;
  std::size_t unfiltered_working_bytes = 0;

  [[nodiscard]] bool position_reader_filter_available(
    std::optional<int> device = std::nullopt) const noexcept;
  [[nodiscard]] bool reader_filter_disabled(int device) const noexcept
  {
    return disable_filter_pushdown ||
           (requires_row_positions && !position_reader_filter_available(device));
  }
  /// Hive partition values for this split, in @c scan_plan::partition_columns
  /// order. Empty when the plan has no partition columns. Kept on the split so
  /// @ref materialize_table can call @c assemble_scan_output inline on the
  /// reader-side pushdown path and emit @c filter_state::ROW_FILTERED_AND_PROJECTED.
  std::vector<std::string> partition_values;
  /// Whether the scan plan needs post-decode assembly (hive partition
  /// injection or column reordering). Mirrors @c needs_output_assembly(*plan).
  bool needs_assembly = false;

  [[nodiscard]] std::size_t estimated_bytes() const noexcept override
  {
    std::size_t total = 0;
    for (auto const& s : rg_slices) {
      total = memory::saturating_add(total, s.estimated_output_bytes);
    }
    return total;
  }

  [[nodiscard]] std::size_t estimated_working_set_bytes() const noexcept override
  {
    return position_working_set_bytes(std::nullopt);
  }

  [[nodiscard]] std::size_t estimated_working_set_bytes_for_device(
    int device) const noexcept override
  {
    return position_working_set_bytes(device);
  }

  [[nodiscard]] std::size_t position_working_set_bytes(std::optional<int> device) const noexcept
  {
    if ((requires_row_positions && !position_reader_filter_available(device)) ||
        (!requires_row_positions && unfiltered_working_bytes))
      return unfiltered_working_bytes;
    std::size_t total = 0;
    for (auto const& s : rg_slices) {
      total = memory::saturating_add(total, s.estimated_decode_working_bytes);
    }
    return total;
  }

  // Keep the additive charge from file preparation until the split is consumed.
  // Device-specific reader decisions affect execution workspace only, never the
  // preparation input registered in the coordinator ledger.
  [[nodiscard]] std::size_t preparation_bytes() const noexcept override
  {
    std::size_t total = 0;
    for (auto const& s : rg_slices) {
      total = memory::saturating_add(total, s.estimated_decode_working_bytes);
    }
    return total;
  }

 private:
  /// Parallel to @c rg_slices. See @ref column_chunk_byte_ranges.
  std::vector<std::vector<cudf::io::text::byte_range_info>> _column_chunk_ranges;
};

//===----------------------------------------------------------------------===//
// parquet_file_scan_info
//===----------------------------------------------------------------------===//
/**
 * @brief Per-file metadata unit emitted by @ref next_split_provider.
 *
 * Each metadata-scan task processes exactly one parquet file: it reads the
 * footer, prunes row groups against the filter, and records per-row-group byte
 * accounting. The result is one @c parquet_file_scan_info. File batching and
 * row-group chunking by byte budget are then performed downstream by
 * @c parquet_batch_coalescer, which coalesces these into @c parquet_split_info
 * data batches. The shared @c reader_options and @c scan_plan live on the
 * ingestible and are stamped onto the emitted splits by the coalescer.
 */
class parquet_file_scan_info : public scan_info {
 public:
  /// A single pruned row group with the byte accounting the coalescer chunks on.
  /// @c output_bytes estimates the decoded size of projected data columns before
  /// row filtering, while @c decode_working_bytes also includes columns decoded
  /// only for filtering. Fixed-width columns contribute row_count x cuDF
  /// decoded width plus validity; VARCHAR uses the parquet decoded BYTE_ARRAY
  /// statistic (@c SizeStatistics, or the encoded size when the writer omitted it)
  /// plus offsets and validity. See @c rg_contribution in parquet_gpu_ingestible.cpp.
  /// Scans with no projected data column use decoded read columns as their
  /// nonzero execution-history basis.
  struct row_group_entry {
    cudf::size_type index;
    std::size_t output_bytes;
    std::size_t decode_working_bytes;
    std::size_t compressed_bytes;
    int64_t num_rows;
    // Virtual routes retain their preparation charge, but can omit the extra
    // deletion-position workspace when no reader predicate is committed.
    std::optional<std::size_t> unfiltered_working_bytes;
    // A file may span several splits; only selected groups with deletes need
    // hidden reader positions. Other groups still budget for a possible merge.
    bool requires_row_positions = false;
  };

  /// Parsed footer metadata for this file.
  std::shared_ptr<cudf::io::parquet::FileMetaData const> file_metadata;
  std::vector<uint8_t> original_schema;
  std::string arrow_schema;
  /// File path (also the datasource cache key).
  std::string file_path;
  /// Stable position in DuckDB's bound file list.
  std::size_t file_index = 0;
  /// Pre-built datasource for this file, reused by @c materialize_table. May be
  /// null for local paths no sirius backend claims.
  std::shared_ptr<cucascade::io::datasource> datasource;
  /// Pruned row groups for this file, in file order, with byte accounting.
  std::vector<row_group_entry> row_groups;
  /// Per-file reader options. These differ from the plan defaults when the
  /// row-count carrier column is unavailable in a schema-evolved file.
  std::shared_ptr<cudf::io::parquet_reader_options> reader_options;
  std::shared_ptr<field_id_mapping const> field_mapping;
  /// Hive partition values for this file, in @c scan_plan::partition_columns
  /// order. Empty when the plan has no partition columns.
  std::vector<std::string> partition_values;
  /// When true, this file has an FLBA-decimal column whose row-group stats cudf
  /// cannot compare against an AST literal — reader-side pushdown must be
  /// disabled for any split that includes it.
  bool disable_filter_pushdown = false;
  /// Adapter-owned identity of a value-based visibility rule (for Iceberg: the equality-delete
  /// groups that apply). The coalescer keeps files whose values differ out of one batch.
  std::shared_ptr<void const> visibility_class;
  /// The scan reads a row-lineage column this file stores. The reader takes such a file by
  /// column index and alone, so the coalescer gives it batches of its own.
  bool stores_row_lineage = false;
  // Set by the core only for a qualified Iceberg virtual-column route/expression.
  bool position_filter_eligible   = false;
  bool requires_row_positions     = false;
  bool static_reader_filter_ready = false;
  /// No projected carrier was resolved (for example an empty footer). Reader mode
  /// retains the natural-schema fallback if neither a per-file virtual-scan
  /// carrier nor the bind-selected carrier is available. Metadata-only mode does
  /// not decode a carrier.
  bool carrier_unavailable = false;

  [[nodiscard]] std::size_t estimated_bytes() const noexcept override
  {
    std::size_t total = 0;
    for (auto const& rg : row_groups) {
      total = memory::saturating_add(total, rg.output_bytes);
    }
    return total;
  }

  [[nodiscard]] std::size_t estimated_working_set_bytes() const noexcept override
  {
    std::size_t total = 0;
    for (auto const& rg : row_groups) {
      total = memory::saturating_add(total, rg.decode_working_bytes);
    }
    return total;
  }
};

/// A top-level `<col> IS [NOT] NULL` conjunct, recorded so the row groups it
/// excludes can still be pruned from the parquet null_count statistic even
/// though cuDF's stats filter cannot evaluate the predicate itself.
struct null_prune_predicate {
  duckdb::idx_t batch_index;  ///< index into the scan's batch column order
  bool expects_null;          ///< true for IS NULL, false for IS NOT NULL
};

//===----------------------------------------------------------------------===//
// parquet_gpu_ingestible
//===----------------------------------------------------------------------===//
/**
 * @brief Concrete @c gpu_ingestible for parquet sources.
 *
 * Owns the shared scan plan, reader options, and coalesced filter expression.
 * @ref next_split_provider hands out one file at a time: each metadata-scan task
 * reads that file's footer, prunes its row groups, and emits a single
 * @c parquet_file_scan_info. File bundling and row-group chunking by byte budget
 * are handled downstream by @c parquet_batch_coalescer (@ref create_batch_coalescer),
 * which coalesces the per-file units into @c parquet_split_info data batches.
 *
 * @ref materialize_table is the per-split read + filter step; it also assembles
 * hive-partition output inline (it owns the per-split partition values).
 * @ref post_filter_and_project applies a pending filter and non-partition
 * projection.
 */

}  // namespace sirius::op::scan
