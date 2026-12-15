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

#include "duckdb/planner/table_filter.hpp"
#include "duckdb_table_identity.hpp"
#include "event/query_event_publisher.hpp"
#include "exec/scoped_dispatcher.hpp"
#include "exec/thread_pool.hpp"
#include "io/bulk_read.hpp"
#include "io/scoped_object_store_configs.hpp"
#include "late_mat/column_origin.hpp"
#include "op/scan/gpu_ingestible_types.hpp"
#include "pin_snapshot_identity.hpp"
#include "pin_table.hpp"
#include "pipeline/completion_handler.hpp"
#include "scan_manager/config.hpp"
#include "scan_manager/duckdb_mvcc_metadata.hpp"
#include "scan_manager/host_pin_placement.hpp"
#include "scan_manager/insert_delta_job.hpp"
#include "scan_manager/load_balancing_scan_batch_coalescer.hpp"
#include "scan_manager/memory_prefetcher.hpp"
#include "scan_manager/metadata_placement.hpp"
#include "scan_manager/mvcc_mask_cache.hpp"
#include "scan_manager/mvcc_mask_job.hpp"
#include "scan_manager/pinned_chunk_stats.hpp"
#include "scan_manager/preparation_coordinator.hpp"
#include "scan_manager/readahead_scan_manager.hpp"
#include "scan_manager/split_provider.hpp"
#include "scan_manager/uring_gauges_sampler.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>

#include <compression/compressed_representation.hpp>
#include <cucascade/cudf/datasource.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/rest/s3/list_parser.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb/common/column_index.hpp>
#include <duckdb/common/types.hpp>
#include <duckdb/common/vector.hpp>
#include <duckdb/storage/statistics/base_statistics.hpp>
#include <duckdb/storage/storage_lock.hpp>
#include <op/scan/dynamic_filter_merge.hpp>

namespace cucascade::memory {
class fixed_size_host_memory_resource;
}  // namespace cucascade::memory

#include <atomic>
#include <concepts>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace cucascade::memory {
class memory_reservation_manager;
class topology_index;
struct system_topology_info;
}  // namespace cucascade::memory

namespace sirius::memory {
using cucascade::memory::topology_index;
}  // namespace sirius::memory

namespace cucascade::io {
class ioctx;
namespace rest {
class rest_ioctx;
}  // namespace rest
}  // namespace cucascade::io

namespace sirius::op::scan {
class sirius_gpu_scan_operator;
class gpu_ingestible;
struct physical_check_counters;
}  // namespace sirius::op::scan

namespace sirius::scan_manager {
class preparation_ledger;
class load_balancing_scan_batch_coalescer;
}  // namespace sirius::scan_manager

namespace sirius::planner {
class query;
}  // namespace sirius::planner

namespace sirius::telemetry {
struct batch_telemetry_info;
}  // namespace sirius::telemetry

namespace sirius::scan_manager {

/// The backend's name, for log lines and exception text.
[[nodiscard]] char const* to_string(cucascade::io::io_context_type type) noexcept;

/// Lightweight descriptor of a pinned table's cache identity + column layout,
/// stored on @ref pinned_entry in place of the read-side ingestible_table_info.
/// Captures only what serving needs — the table's identity (parquet file set OR
/// duckdb catalog/schema/table name), the cached columns (by primary/storage
/// index), and their names (aligned with @c column_ids) for the GPU gather — and
/// owns the match logic that @ref sirius_scan_manager::try_match_cached_entry consults.
class cache_entry_info {
 public:
  std::vector<std::string> resolved_file_paths;  ///< parquet identity (file set)
  std::string catalog_name;                      ///< duckdb identity: catalog (attach alias)
  std::string schema_name;                       ///< duckdb identity: schema
  std::string table_name;                        ///< duckdb identity: table
  /// Catalog object id plus storage identity: DROP/CREATE changes the former;
  /// ALTER that rewrites values or column layout changes the latter.
  sirius::duckdb_table_identity table_identity;
  duckdb::vector<duckdb::ColumnIndex> column_ids;  ///< cached columns, by primary index
  std::vector<std::string> names;                  ///< aligned with column_ids; gather keys

  /// Build the cache descriptor from a read-side ingestible_table_info (parquet
  /// or duckdb-native): captures the format's identity, the kept @c column_ids,
  /// and the @c column_ids-aligned column names.
  [[nodiscard]] static cache_entry_info from(const op::scan::ingestible_table_info& info);

  /// Gather projection (positions into @c column_ids) that lets this cached entry
  /// serve @p other — matching identity (same parquet file set / same duckdb
  /// catalog.schema.table) AND a superset of @p other's requested columns. The projection
  /// reproduces @p other's requested column order. Empty when this entry cannot
  /// serve @p other (different format, identity, or a missing column).
  [[nodiscard]] std::vector<std::size_t> can_serve_with_columns(
    const op::scan::ingestible_table_info& other) const;

  /// Duckdb-identity check shared by can_serve_with_columns and the plan-time
  /// MVCC guards — one matcher, so the probe and prepare can never disagree.
  /// Qualified name AND catalog/storage identity. False for parquet
  /// entries (empty table_name).
  [[nodiscard]] bool matches_duckdb_table(std::string_view catalog,
                                          std::string_view schema,
                                          std::string_view table,
                                          sirius::duckdb_table_identity const& identity) const;

  /// Match only the qualified name. Used to find superseded pins, not cache hits.
  [[nodiscard]] bool matches_duckdb_table_name(std::string_view catalog,
                                               std::string_view schema,
                                               std::string_view table) const;

  /// Whether both entries cache the same DuckDB table incarnation or parquet
  /// file set. Identity-less entries never match.
  [[nodiscard]] bool same_source_as(const cache_entry_info& other) const;

  /// Parquet-identity check shared by can_serve_with_columns and the plan-time
  /// residency gate — one matcher, so the probe and prepare can never disagree.
  /// Same file set irrespective of order (both sides sorted, byte-exact compare).
  /// False for duckdb entries (empty resolved_file_paths) and for an empty @p files.
  [[nodiscard]] bool matches_parquet_files(std::span<std::string const> files) const;

  /// Column-superset gather over @p requested_ids (requested order): for each
  /// requested column, its position within the cached @c column_ids. Empty
  /// when the cache cannot serve — a requested rowid/virtual/empty/
  /// field-identifier column (never cached), or a primary index absent from
  /// the cached set.
  [[nodiscard]] std::vector<std::size_t> column_projection_for(
    duckdb::vector<duckdb::ColumnIndex> const& requested_ids) const;

  /// As above, for a scan whose files name its columns @p scan_names (the scan's schema by
  /// primary index, under the files' own names and not a query's aliases). A Parquet file is known
  /// by its path and a column by its position, so a file replaced since the pin may hold another
  /// column at a requested position: the result is also empty unless the scan knows each requested
  /// column by the name the pin holds it under. A DuckDB table's pin is matched by table identity
  /// and needs no such check.
  [[nodiscard]] std::vector<std::size_t> column_projection_for(
    duckdb::vector<duckdb::ColumnIndex> const& requested_ids,
    duckdb::vector<std::string> const& scan_names) const;

  /// Column names in @c column_ids order — the keys @c data_batches_by_column uses.
  [[nodiscard]] const std::vector<std::string>& column_names() const { return names; }
};

/// Facts are constructed with the data and published in the same registry transaction.
struct pinned_entry_metadata {
  std::optional<duckdb_mvcc_metadata> mvcc;
  // Proofs describe incoming data. Merges apply them only to columns actually stored.
  std::vector<std::string> proven_unique_columns;
  // Usefulness hints for the incoming cached columns, independent of the proofs above.
  std::vector<std::string> declared_unique_columns;
};

/**
 * @brief A single pinned-table entry, keyed by table name in the scan_manager.
 *
 * Stores the column projection captured at pin time (so the scan side knows
 * which columns the user pinned) along with the data batches making up the
 * pinned table. The vector may be empty until splits are populated.
 */
using pin_validation = op::scan::pin_validation;

struct pinned_entry {
  /// Identity of this materialization, independent of the source table's identity.
  /// ANN indexes must match it before using row positions from their build snapshot.
  std::shared_ptr<const pin_snapshot_identity> snapshot_identity{
    std::make_shared<const pin_snapshot_identity>()};

  // Pin-time evidence only. Query-dependent checks belong to the provider.
  pin_validation::check identity_evidence{true, false};
  pin_validation::check layout_evidence{true, false};
  /// Cache identity + column layout for this pinned table. Drives the cache-hit
  /// match (@ref cache_entry_info::can_serve_with_columns) and the per-column
  /// gather; replaces the heavyweight read-side ingestible_table_info.
  cache_entry_info cache_info;

  /// GPU-tier storage: one chunk vector per pinned column name. Populated by
  /// @ref sirius_scan_manager::insert_pinned_entry. Empty when @ref tier is HOST.
  std::unordered_map<std::string, std::vector<std::shared_ptr<cudf::column>>>
    data_batches_by_column;
  /// Per-chunk memory space placement. Parallel to the inner vectors of
  /// data_batches_by_column: chunk_memory_spaces[i] is the memory_space*
  /// for every column's chunk at index i. All columns at chunk index i
  /// share the same memory_space because they came from the same
  /// coalesced batch.
  std::vector<cucascade::memory::memory_space*> chunk_memory_spaces;
  /// HOST-tier storage: one chunk per emitted batch in emission order, each
  /// holding all pinned columns. Every element is either a
  /// cucascade::host_data_representation (uncompressed) or a
  /// sirius::compressed_host_representation (Simpatico-compressed) — a single
  /// pinned table may mix the two, since compression is decided per chunk. The
  /// cached provider dispatches on the concrete type per chunk (slice() for the
  /// uncompressed form, select_columns() for the compressed form). Populated by
  /// @ref insert_pinned_entry_host.
  std::vector<std::shared_ptr<cucascade::idata_representation>> host_chunks;
  /// GPU-tier compression-enabled storage: one @ref device_pin_chunk per emitted
  /// batch, in emission order. Each chunk is either Simpatico-compressed (served
  /// as a compressed_device_representation, decompressed on demand) or
  /// uncompressed (served directly as a gpu_table_representation) — a single pin
  /// may interleave the two, since compression is decided per chunk. The cached
  /// provider dispatches on the populated form per chunk. Populated by
  /// @ref insert_pinned_entry_device. Takes priority over data_batches_by_column
  /// (the plain, non-compression GPU pin path) when non-empty.
  std::vector<sirius::device_pin_chunk> device_chunks;
  /// Chunk-major stored-column metadata, positional with the cached data:
  /// column_storage[c][i] records the carrier, pin-time native mapping, and
  /// narrowing marker for cached column i in chunk c. Recorded by the pin driver
  /// at the moment of storage; insertion requires a matrix covering every chunk
  /// and column and cross-checks recorded carriers against
  /// uncompressed storage. An empty matrix reads as all-native — a legitimate
  /// state for a zero-chunk or hand-built entry, which is why the serving
  /// validator still accepts it. The plan-time narrowing folds and the
  /// serve-time conversion sizing read this matrix and never introspect storage.
  sirius::pinned_column_storage_matrix column_storage;
  /// Tier the pinned data resides in. Drives which storage member above is used
  /// and which fetch path the cached provider takes.
  cucascade::memory::Tier tier{cucascade::memory::Tier::GPU};
  /// Representative memory space of a HOST-tier or device-chunked GPU entry,
  /// including zero-chunk entries. The HOST MVCC path expands it per chunk.
  /// Column-major GPU entries leave it null and use chunk_memory_spaces instead.
  cucascade::memory::memory_space* memory_space{nullptr};
  /// Total rows across pinned chunks. Re-insertion merges only when this and the
  /// cache identity match.
  std::size_t num_rows{0};
  /// Zone-map sidecar: pin-time DuckDB types + per-chunk min/max statistics,
  /// positional with cache_info.column_ids. Absent (never prunes) when the
  /// capture was statless or degraded; see @ref pinned_zone_maps for the
  /// invariant and merge semantics.
  pinned_zone_maps zone_maps;
  /// Late-mat uniqueness proof, positional with @c cache_info.column_ids: true =
  /// the column's values were proven distinct across the whole pinned table at
  /// pin time (see @c late_mat::unique_probe). A false — or an empty vector —
  /// means UNKNOWN, never "known duplicated": the fact only ever unlocks an
  /// optimization, so absence must cost speed, not correctness. Attached by
  /// insertion metadata, BY NAME, because the merge
  /// path appends columns and a positional attach would then describe the wrong
  /// ones.
  std::vector<bool> proven_unique_columns;
  /// Sorted, distinct column names declared independently unique for dynamic-filter usefulness
  /// only. These are not correctness proofs for late materialization, distinct joins, or
  /// deduplication.
  std::vector<std::string> declared_unique_columns;
  /// Generation-checked handle for late materialization. It points weakly back
  /// to this exact entry, so an unpin/replacement hides it from new queries
  /// without revoking a query that already co-owns it. Null unless the late-mat
  /// gate is on.
  std::shared_ptr<late_mat::pin_entry_handle> late_mat_handle;
  /// MVCC snapshot metadata for duckdb-native pins, attached by
  /// insertion metadata before publication. nullptr
  /// for parquet pins (immutable sources need no visibility reconciliation).
  std::unique_ptr<duckdb_mvcc_metadata> mvcc;
  /// Version-keyed cache of the last keep-mask set: a query at an unchanged table version
  /// reuses it instead of re-running the capture+fill walk. Lazily created, reset on
  /// unpin/re-pin, null for parquet pins. Mutable because this is a logically const cache:
  /// the slot is read and published under the pin-table lock, and the cache contents have
  /// their own mutex.
  mutable std::shared_ptr<mvcc_mask_version_cache> mvcc_mask_cache;
};

/// Validate that @p entry can serve @p selected_columns (positions into
/// @c entry.cache_info.column_ids) without truncation. GPU tier: every
/// selected column must be present in @c data_batches_by_column with exactly
/// n_chunks non-null chunks, and @c chunk_memory_spaces must cover every chunk
/// with non-null spaces. HOST tier: every host chunk must be non-null.
/// Zero-chunk entries are legitimate and pass. Throws std::runtime_error
/// naming the offending column/condition.
///
/// Serve-time defense against malformed entries: the cached serving loop reads
/// a nullptr batch as end-of-stream, so a column with fewer chunks (or a null
/// chunk) would silently end the scan early — fewer rows than requested, no
/// error. @ref sirius_scan_manager::try_match_cached_entry calls this before
/// recording the assignment; on a throw it tries the next entry, and the scan
/// reads disk only when no entry can serve it.
void validate_pinned_entry_for_serving(pinned_entry const& entry,
                                       std::span<std::size_t const> selected_columns);

/// Validate the shape of @p matrix alone: it must hold @p expected_chunks rows of
/// @p expected_columns cells each. @p allow_empty admits the empty matrix, which reads as
/// all-native — @ref validate_pinned_entry_for_serving passes true because a zero-chunk or
/// hand-built entry is legitimately empty, while insertion passes false because the pin driver
/// always records coverage. @p context prefixes the thrown message so the caller is named.
/// Throws std::invalid_argument.
void validate_column_storage_shape(sirius::pinned_column_storage_matrix const& matrix,
                                   std::size_t expected_chunks,
                                   std::size_t expected_columns,
                                   std::string_view context,
                                   bool allow_empty);

/// Report a recorded carrier that contradicts the type storage actually holds. The single throw
/// site of @ref validate_recorded_column_storage's cross-check; declared here only because that
/// validator is a template.
[[noreturn]] void throw_recorded_carrier_mismatch(std::string_view context,
                                                  std::size_t chunk_idx,
                                                  std::size_t column_idx,
                                                  cudf::data_type recorded,
                                                  cudf::data_type stored);

/// Validate @p matrix against the storage about to be cached: it must cover every chunk and every
/// cached column, and every recorded carrier must equal the stored type wherever storage can
/// report one. @p stored_type answers (chunk, column) with the stored column's cuDF type, or
/// `std::nullopt` when the form is opaque — a Simpatico-compressed chunk, whose recorded carrier is
/// correct by construction (the pin driver recorded exactly what compress_with_plan received) and
/// whose end-to-end defense is serve-time normalization. Also `std::nullopt` for a chunk or column
/// the storage does not hold, which the cross-check simply skips. Throws std::invalid_argument.
template <std::invocable<std::size_t, std::size_t> StoredType>
  requires std::same_as<std::invoke_result_t<StoredType, std::size_t, std::size_t>,
                        std::optional<cudf::data_type>>
void validate_recorded_column_storage(sirius::pinned_column_storage_matrix const& matrix,
                                      std::size_t expected_chunks,
                                      std::size_t expected_columns,
                                      std::string_view context,
                                      StoredType const& stored_type)
{
  validate_column_storage_shape(
    matrix, expected_chunks, expected_columns, context, /*allow_empty=*/false);
  for (std::size_t chunk_idx = 0; chunk_idx < matrix.size(); ++chunk_idx) {
    for (std::size_t column_idx = 0; column_idx < matrix[chunk_idx].size(); ++column_idx) {
      auto const stored = stored_type(chunk_idx, column_idx);
      if (!stored) { continue; }
      if (matrix[chunk_idx][column_idx].carrier != *stored) {
        throw_recorded_carrier_mismatch(
          context, chunk_idx, column_idx, matrix[chunk_idx][column_idx].carrier, *stored);
      }
    }
  }
}

/// True when @p entry's storage metadata shows the cached column at @p entry_position (a position
/// into cache_info.column_ids) narrowed in every chunk. False for an empty matrix, a zero-chunk
/// entry, or an out-of-range position. `pinned_column_narrow_carrier` uses this in the plan-time
/// residency gate: a passing column needs at most a same-family widening per chunk; a failing
/// column stays native instead of requiring per-query range verification and downcasts.
[[nodiscard]] bool pinned_column_narrowed_in_all_chunks(pinned_entry const& entry,
                                                        std::size_t entry_position);

/**
 * @brief Derives the widest validated narrow carrier recorded for a cached column.
 *
 * Reads only @p entry's column-storage metadata. Returns no target unless @p entry_position is
 * covered by the cached-column identity and every chunk marks the column narrowed, records
 * @p native_type as its pin-time native type, and records a strict same-family narrowing of that
 * type. Chunks narrower than the returned target widen when served.
 *
 * Call only while @p entry is protected from concurrent pin or unpin; this function does not
 * retain it.
 *
 * @param entry Pinned entry to inspect.
 * @param entry_position Position in `entry.cache_info.column_ids`.
 * @param native_type Current scan's native cuDF type.
 * @return Widest valid recorded carrier, or `std::nullopt`.
 */
[[nodiscard]] std::optional<cudf::data_type> pinned_column_narrow_carrier(
  pinned_entry const& entry, std::size_t entry_position, cudf::data_type native_type);

/// Whether late materialization can restore the nulls of the pinned column at
/// @p column_position: its gather shape carries validity through, or the pin
/// proves the column holds none. A compressed chunk carrying no blob answers
/// neither, so a pin with one is refused. Deferral admission asks this of every
/// column a primary bundle or a rider defers.
[[nodiscard]] bool pinned_column_nulls_restorable(pinned_entry const& entry,
                                                  std::size_t column_position);

/// True when some chunk of @p entry is Simpatico-compressed and stores the cached column at
/// @p entry_position with a string `dictionary` value root whose keys take at most
/// @p max_keys_bytes, so that chunk can decode it straight to a DICTIONARY32 carrier. The other
/// chunks decode it to STRING, which a carrier's consumers accept. Either tier qualifies.
[[nodiscard]] bool pinned_column_dictionary_carriable(pinned_entry const& entry,
                                                      std::size_t entry_position,
                                                      std::size_t max_keys_bytes);

/// True when every column of @p column_ids that @p entry carries still maps, in
/// every chunk, to the pin-time native cuDF type @p returned_types declares. A
/// column the entry lacks is skipped (coverage is checked separately) and an
/// empty column-storage matrix passes. Shared by the plan-time MVCC guard and
/// the lookup below.
[[nodiscard]] bool pinned_native_types_match_columns(
  pinned_entry const& entry,
  duckdb::vector<duckdb::ColumnIndex> const& column_ids,
  duckdb::vector<duckdb::LogicalType> const& returned_types);

/**
 * @brief Cache-serve-time survivor plan for one cached scan.
 */
struct cached_scan_plan {
  std::vector<std::size_t> survivor_chunk_indices;  ///< indices of chunks that survived pruning
  std::size_t pruned{0};
};

/// Build the cached-serving databatch_provider for @p entry over
/// @p selected_columns (positions into @c entry.cache_info.column_ids, in the
/// scan's materialized order). @p plan lists the zone-map survivor chunks the
/// provider serves (the identity plan when nothing was pruned). @p mvcc_masks
/// is the provider's own copy of the per-chunk MVCC keep-mask set, paired with
/// each chunk it yields (slot i masks chunk i; a default slot — or an empty
/// set, the parquet-pin case — serves the chunk unmasked). @p normalization_targets
/// is the scan's carrier targets in output order
/// (@c sirius_gpu_scan_operator::normalization_targets); served slot k is output
/// column k, so a slot past the end is a pure-filter column that reaches no
/// target. Together with @p has_physical_overrides it decides which columns each
/// served chunk reports as converting, and how many destination bytes that
/// conversion allocates. Declared here so the chunk↔mask pairing and the
/// conversion sizing are unit-testable; the provider type itself stays internal
/// to the scan manager.
/// @p pushdown_req is the scan's filter as a decompressor can use it, parallel
/// to @p selected_columns: a GPU-tier compressed chunk may answer an equality/IN
/// filter off its dictionary (the column then arrives as the boolean answer) and
/// may drop rows against the ranges while decoding, handing back an
/// already-filtered batch. See @c sirius::pushdown_request; an empty request
/// (the default) leaves every chunk decoding unfiltered.
/// @p consumer is shared with the scan and its immediate dynamic-filter endpoint.
/// It selects memberships for each compressed chunk through its decode bindings;
/// an empty map attaches none. Each returned batch carries its own attachment history.
///
/// The attaches compose with @p mvcc_masks PER CHUNK: a masked slot also gets the mask
/// itself (set_visibility_mask), so the decode compacts to visible survivors; a default
/// slot gets the pushdown alone.
///
/// The provider CO-OWNS @p entry for its whole life: it reads the entry's chunks on every
/// get_next_batch, and with concurrent queries another connection may unpin (or replace)
/// the entry mid-scan. Shared ownership is what keeps that from dangling — an unpin drops
/// the scan manager's map slot, and the data dies only once the last serving provider does.
std::unique_ptr<databatch_provider> make_provider_for_pinned_entry(
  std::shared_ptr<pinned_entry const> entry,
  std::span<std::size_t const> selected_columns,
  cached_scan_plan plan,
  const telemetry::batch_telemetry_info& telemetry_info,
  mvcc_chunk_mask_set mvcc_masks                              = {},
  std::vector<insert_delta_split> delta_splits                = {},
  std::vector<cudf::data_type> normalization_targets          = {},
  bool has_physical_overrides                                 = false,
  sirius::pushdown_request pushdown_req                       = {},
  std::shared_ptr<op::scan::dynamic_filter_consumer> consumer = nullptr);

/**
 * @brief Build the survivor plan for serving @p entry to a scan into @p requiested_column_ids with
 * @p table_filters applied. A chunk is pruned when any usable filter proves it empty against the
 * pinned entry's zone-map statistics.
 */
[[nodiscard]] cached_scan_plan build_cached_scan_plan(
  pinned_entry const& entry,
  duckdb::TableFilterSet const* table_filters,
  duckdb::vector<duckdb::ColumnIndex> const* requested_column_ids);

/**
 * @brief Bind-time result of @ref sirius_scan_manager::describe_parquet.
 *
 * Carries the column types and names a parquet file's footer yields, ready to
 * be copied into a DuckDB table function's bind out-parameters, plus the total
 * object size in bytes.
 */
struct parquet_bind_result {
  duckdb::vector<duckdb::LogicalType> return_types;
  duckdb::vector<std::string> names;
  std::size_t object_size{0};
  std::size_t total_num_rows{0};
};

/**
 * @brief Manages scan-side preparation for a query.
 *
 * The scan manager owns a configurable-size thread pool shared by every query, and holds
 * per-query scan state keyed by query id (see @c query_scan_manager_state) so concurrent
 * queries prepare, run and tear down independently.
 */
class sirius_scan_manager {
  friend struct scan_manager_query_test;

 public:
  /**
   * @brief Construct a new scan manager.
   *
   * The scan_manager owns a default ioctx for local paths (@c uring_ioctx with
   * backend=native, @c cufile_ioctx with backend=cufile), built by the
   * @c cucascade::io::io_context_registry from @p config, plus the backends other
   * paths route to (e.g. the REST ioctx for @c s3://), built lazily on first use.
   * Each ioctx carries its own prefetching cache when @c cache.mode is @c cucs.
   *
   * @throws std::runtime_error when the default ioctx cannot be built; the message
   *         names the most likely cause.
   *
   * @param config Scan-manager configuration (thread pool, IO backend, cache).
   * @param reservation_manager Memory reservation manager for GPU memory.
   * @param topology_index Hardware GPU/NUMA topology index.  Drives round-robin
   *        GPU assignment for scans and is forwarded to the prefetching cache.
   */
  sirius_scan_manager(sirius::exec::query_lifecycle_registry& lifecycle,
                      const scan_manager_config& config,
                      cucascade::memory::memory_reservation_manager& reservation_manager,
                      std::shared_ptr<const sirius::memory::topology_index> topology_index,
                      std::shared_ptr<op::scan::physical_check_counters> physical_counters = {});

  ~sirius_scan_manager();

  // Non-copyable and non-movable
  sirius_scan_manager(const sirius_scan_manager&)            = delete;
  sirius_scan_manager& operator=(const sirius_scan_manager&) = delete;
  sirius_scan_manager(sirius_scan_manager&&)                 = delete;
  sirius_scan_manager& operator=(sirius_scan_manager&&)      = delete;

  using ingestible_table_info = op::scan::ingestible_table_info;

  using s3_config_snapshot = sirius::io::scoped_object_store_configs::snapshot;

  /// Install the immutable S3 configuration resolved for @p path on the
  /// client thread while binding a query. Matching scans and LIST/glob calls
  /// reuse this snapshot; subsequent replacement affects only future lookups.
  /// Returns the snapshot now serving @p path, for a read that must open with it.
  std::optional<s3_config_snapshot> install_s3_config(std::string_view path,
                                                      cucascade::io::object_store_config config);

  /// \brief Prepare per-scan state for the given query.
  ///
  /// Walks @p query 's pipelines in scan-operator order. For each GPU parquet
  /// scan source, the factory builds a split_provider from the operator's
  /// scan_info, installs a fresh split_connector on the operator, and stores
  /// the provider in the per-query state. Preparation is armed here; after GPU
  /// consumers start, execute runs it on the same query owner. Cached providers
  /// continue to run on the existing worker executor. Consumers (the
  /// gpu scan operators) block in split_connector::get_next_split until splits
  /// arrive or the connector is closed, so no separate wake-up channel is
  /// needed.
  ///
  /// Registers a NEW per-query state entry keyed by @p query 's id; it does NOT touch any
  /// other query's entry. Call reset(query_id) when the query finishes. A query with no GPU
  /// scan operators registers no active scan work or readahead subscription, regardless of
  /// an explicit readahead budget: no advertised backend can make use of it.
  ///
  /// @param query                           The query whose scan operators must be prepared.
  /// @param enable_pinned_zone_map_pruning  Per-query snapshot of the serve-side pruning flag (the
  ///                                        manager's _config is a construction-time copy, so SET
  ///                                        changes must be forwarded per query by the caller).
  ///                                        Consulted by try_assign_cached_entries when building
  ///                                        the survivor plan.
  /// @param allocated_gpu_ids GPU IDs allocated to this query (from
  ///        SiriusContext::compute_allocated_gpu_ids). Scan splits are
  ///        distributed round-robin across this subset instead of all GPUs.
  void prepare_for_query(const sirius::planner::query& query,
                         bool enable_pinned_zone_map_pruning,
                         const std::vector<int>& allocated_gpu_ids,
                         std::shared_ptr<pipeline::completion_handler> completion = nullptr,
                         std::function<bool()> interrupted                        = {});
  // Called by execute after task_scheduler starts the GPU consumers.
  void start_preparation(sirius::query_id_t);
  // Wait on the query owner, servicing provider requests between completion checks.
  // The callback returns true on cancellation or throws on runtime failure.
  // Does not retire the attempt; success and failure both use the existing quiesce path.
  void await_query_completion(sirius::query_id_t,
                              std::future<void>&,
                              std::function<bool()> interrupted = {});
  void close_preparation(sirius::query_id_t, stop_reason) noexcept;
  void release_footer_hold_for_testing(uint64_t file_number)
  {
    if (auto completion = _execution_completion.load())
      completion->release_footer_for_testing(file_number);
  }
  bool wait_for_preparation_error_for_testing(std::chrono::milliseconds timeout)
  {
    auto completion = _execution_completion.load();
    return completion && completion->wait_for_error_for_testing(timeout);
  }
  bool wait_for_publication_for_testing(std::chrono::milliseconds timeout)
  {
    auto completion = _execution_completion.load();
    return completion && completion->wait_for_publication_for_testing(timeout);
  }

  /// \brief Drop everything held for @p query_id: stop and join its scan work, then destroy
  ///        its providers and coalescer. Other queries are untouched. No-op for an unknown id.
  ///
  /// Blocking — waits out this query's in-flight reads. The wait happens OUTSIDE the state
  /// mutex, so another connection's prepare_for_query is never parked behind it.
  // Stop producers while retaining providers/buffers until downstream retirement.
  void quiesce(sirius::query_id_t query_id);
  void finish_preparation(sirius::query_id_t query_id) noexcept;
  void reset(sirius::query_id_t query_id);

  /// Drain and drop this query's scan work while retaining checkpoint protection.
  /// Used after mandatory cleanup fails, when releasing storage leases is unsafe.
  void drain_query(sirius::query_id_t query_id);

  /// \brief Drop every query's state. Teardown only (stop(), the destructor, and the
  ///        failed-query backstop).
  void reset_all();

  /// \brief Number of registered queries that have GPU scan work. Observability and tests.
  [[nodiscard]] std::size_t num_active_queries() const noexcept;

  /// Host-pin placement persists across maintenance calls, query resets and unpins.
  host_pin_placement& get_host_pin_placement() noexcept { return _host_pin_placement; }

  /// \brief Drop every ioctx's prefetching cache and build a fresh one.
  ///
  /// Every cached chunk is released and the file entries go with them, so the
  /// next query starts from an empty cache rather than one carrying the last
  /// query's residency and counters.  That is the point of it: a benchmark run
  /// that wants each iteration to pay its own IO cannot get there by waiting,
  /// because the cache holds what it holds until something evicts it.
  ///
  /// A no-op for any context the configuration or the backend does not give a
  /// cache to -- @c cache.mode other than @c cucs, or a backend that cannot
  /// serve vector host reads.  Such a context has nothing to drop and nothing
  /// to rebuild, and this leaves it exactly as it was rather than teaching it
  /// to cache.
  ///
  /// NOT safe against a running query: dropping a cache frees the chunk buffers
  /// live @c cache_handle instances point at.  The caller is responsible
  /// for excluding execution -- through the extension this runs under a
  /// @c SiriusContext::SlotGuard, which is what makes it safe there.
  ///
  /// Drops every @ref pin_parquet_ranges pin, with a warning naming them: those
  /// pins ARE chunks in the cache being destroyed, so none of them can survive
  /// this and a registry still listing them would be lying.  Re-pin afterwards.
  void reset_caches();

  /// Test-only: the next @ref reset_caches throws @p error after it destroys the
  /// default local context's cache and before it builds the new one, as a failed
  /// rebuild would. Set only while no reset can run.
  void fail_next_reset_for_testing(std::exception_ptr error) { _reset_fault = std::move(error); }

  /// Test-only: @p probe is called with the name of each pinned entry a scan is about to be
  /// served from, where a malformed entry would throw. A probe that throws makes that entry fail
  /// to serve, which fails the query if the entry is an MVCC pin. Set only while no query runs.
  void probe_pin_serving_for_testing(std::function<void(std::string_view)> probe)
  {
    _serve_probe = std::move(probe);
  }

  /// Retain a checkpoint key until this execution window is reset. Pinning may hold
  /// keys without registering scan providers, so their lifetime is tracked separately.
  void acquire_checkpoint_key(sirius::query_id_t query_id, duckdb::AttachedDatabase& database);
  [[nodiscard]] bool holds_checkpoint_key(duckdb::AttachedDatabase const& database) const noexcept;
  /// Query-local check for transaction-start ordering; never borrows another window's key.
  [[nodiscard]] bool holds_checkpoint_key(sirius::query_id_t query_id,
                                          duckdb::AttachedDatabase const& database) const noexcept;
  [[nodiscard]] bool holds_any_checkpoint_key() const noexcept;
  [[nodiscard]] std::size_t checkpoint_key_count() const noexcept;
  [[nodiscard]] std::size_t checkpoint_key_count(sirius::query_id_t query_id) const noexcept;

  /// \brief Start the worker thread pool. Idempotent.
  void start();

  /// \brief Stop the worker thread pool and the driver. Idempotent.
  void stop();

  /// \brief Pin (or extend) the GPU-tier entry for a table.
  ///
  /// Releases the columns of each input @p data_tables into the entry's per-column
  /// map, keyed by the column names carried in @p cache_info (the i-th column of
  /// every table is appended to @c data_batches_by_column[cache_info.column_names()[i]]).
  /// Tables become empty after this call.
  ///
  /// Re-insert semantics (keyed by @p name):
  ///   - If no entry exists for @p name, a fresh one is created.
  ///   - If a nonempty device-chunked GPU entry exists, replace it with the raw
  ///     column-major result, including when automatic compression falls back to raw.
  ///   - For other entries with the same source and row count, new columns are merged
  ///     and duplicates dropped. Only column-major GPU entries support this merge;
  ///     host entries and empty device-chunked entries are rejected. Chunk placement
  ///     must also match. Rejection preserves the published entry; UNPIN first to
  ///     change these incompatible storage formats.
  ///   - If the source differs, including a recreated table with the same name, the
  ///     existing entry is replaced.
  ///   - If row counts differ, the existing entry is dropped and replaced. (An
  ///     n_rows-capped "partial" pin therefore never merges with a full pin of the
  ///     same table, since their row counts differ.)
  ///   - Zone-map types/statistics mirror the data decisions: kept when a merge
  ///     drops duplicate columns, appended for new columns that received chunks,
  ///     and degraded to statless when the union column set cannot stay
  ///     positionally aligned (data serving is unaffected).
  ///
  /// \param name                  Table name key.
  /// \param cache_info            Cache identity (parquet file set or duckdb
  ///                              catalog.schema.table) plus the cached columns by
  ///                              primary index and their @c column_ids-aligned names;
  ///                              drives later cache-hit matching and the per-column gather.
  /// \param data_tables           Cudf tables produced by chunked reads, one per chunk
  ///                              (may be empty). Each table's column count MUST equal
  ///                              the number of columns described by @p cache_info.
  /// \param chunk_memory_spaces   Per-chunk memory space placement; size MUST equal
  ///                              data_tables.size() (the value at index i is shared by
  ///                              all columns at chunk i).
  /// \param column_types          Pin-time DuckDB type of each cached column, positional
  ///                              with @p cache_info's column_ids; empty pins statless.
  /// \param chunk_stats           Per-chunk zone-map stats (chunk_stats[c][i] = column i
  ///                              of chunk c, as compute_pinned_chunk_stats emits).
  /// \param column_storage        Chunk-major stored-column metadata as the pin driver
  ///                              recorded it; must cover every chunk and cached column. A
  ///                              recorded carrier that contradicts a stored column type throws.
  /// \return The names of the columns whose data this call actually STORED. On the replace
  ///         path that is every column; on the merge path it is only the newly added ones —
  ///         a column already cached keeps its previous chunks and the incoming ones are
  ///         dropped, so anything derived from this materialization (uniqueness verdicts,
  ///         say) describes data that never entered the cache. Insertion filters the supplied
  ///         uniqueness proofs to this set before publishing the new generation.
  [[nodiscard]] std::vector<std::string> insert_pinned_entry(
    const std::string& name,
    cache_entry_info cache_info,
    std::vector<std::unique_ptr<cudf::table>> data_tables,
    std::vector<cucascade::memory::memory_space*> chunk_memory_spaces,
    duckdb::vector<duckdb::LogicalType> column_types,
    std::vector<std::vector<duckdb::unique_ptr<duckdb::BaseStatistics>>> chunk_stats,
    sirius::pinned_column_storage_matrix column_storage,
    pinned_entry_metadata metadata = {});

  /// \brief Pin the host-tier entry for a table.
  ///
  /// Each entry in @p host_chunks describes one batch's worth of pinned data
  /// (covering all pinned columns), in emission order. A chunk is either a
  /// cucascade::host_data_representation (uncompressed) or a
  /// sirius::compressed_host_representation (Simpatico-compressed); a single pin
  /// may mix the two, since compression is decided per chunk. The cached provider
  /// built from this entry projects each chunk by column index at scan time,
  /// dispatching on the concrete type. This path always REPLACES any existing
  /// entry for @p name — there is no per-column merge analog to the GPU path
  /// because the chunk-vs-column dimensions are flipped (each chunk already holds
  /// every column).
  ///
  /// \param name          Table name key.
  /// \param cache_info    Cache identity plus the cached columns and their
  ///                      @c column_ids-aligned names (the i-th column in each
  ///                      chunk corresponds to @c cache_info.column_names()[i]);
  ///                      drives cache-hit matching.
  /// \param host_chunks   One representation per emitted batch (uncompressed or
  ///                      compressed).
  /// \param memory_space  Representative host memory space the chunks reside in
  ///                      (metadata only; each chunk carries its own per-GPU
  ///                      NUMA-local memory_space).
  /// \param column_types  Pin-time DuckDB type of each cached column, positional
  ///                      with @p cache_info's column_ids; empty pins statless.
  /// \param chunk_stats   Per-chunk zone-map stats (chunk_stats[c][i] = column i of chunk c, as
  ///                      compute_pinned_chunk_stats emits).
  /// \param column_storage Chunk-major stored-column metadata as the pin driver recorded it;
  ///                      must cover every chunk and cached column. A recorded carrier that
  ///                      contradicts an uncompressed chunk's stored type throws; a compressed
  ///                      chunk's types are unreadable here, so its cells are trusted.
  void insert_pinned_entry_host(
    const std::string& name,
    cache_entry_info cache_info,
    std::vector<std::shared_ptr<cucascade::idata_representation>> host_chunks,
    cucascade::memory::memory_space& memory_space,
    duckdb::vector<duckdb::LogicalType> column_types,
    std::vector<std::vector<duckdb::unique_ptr<duckdb::BaseStatistics>>> chunk_stats,
    sirius::pinned_column_storage_matrix column_storage,
    pinned_entry_metadata metadata = {});

  /// \brief Pin the entry for a table on the GPU tier from a compression-enabled pin.
  ///
  /// Each entry in @p chunks is one emitted batch, in emission order, holding all
  /// pinned columns — either Simpatico-compressed (decompressed on demand at scan
  /// time) or uncompressed (served directly); a single pin may interleave the two.
  /// The cached provider prefers @c device_chunks over @c data_batches_by_column
  /// when non-empty. Always REPLACES any existing entry for @p name — there is no
  /// per-column merge analog (each chunk already holds every column).
  ///
  /// \param name          Table name key.
  /// \param cache_info    Cache identity plus the cached columns and their
  ///                      @c column_ids-aligned names.
  /// \param chunks        One @ref device_pin_chunk per batch (compressed or not).
  /// \param memory_space  Representative GPU memory space (metadata only).
  /// \param column_storage Chunk-major stored-column metadata as the pin driver recorded it;
  ///                      must cover every chunk and cached column. A recorded carrier that
  ///                      contradicts an uncompressed chunk's stored type throws; a compressed
  ///                      chunk's types are unreadable here, so its cells are trusted.
  /// \param column_types Pin-time DuckDB column types for optional zone-map capture.
  /// \param chunk_stats  Captured native statistics, indexed by chunk and cached column.
  void insert_pinned_entry_device(
    const std::string& name,
    cache_entry_info cache_info,
    std::vector<sirius::device_pin_chunk> chunks,
    cucascade::memory::memory_space& memory_space,
    sirius::pinned_column_storage_matrix column_storage,
    pinned_entry_metadata metadata                                                   = {},
    duckdb::vector<duckdb::LogicalType> column_types                                 = {},
    std::vector<std::vector<duckdb::unique_ptr<duckdb::BaseStatistics>>> chunk_stats = {});

  /// \brief Remove the pinned entry for @p name. No-op if absent.
  void remove_pinned_entry(const std::string& name);

  /// \brief Counter bumped by every mutation of the pinned-entry registry.
  ///
  /// Pin-derived decisions baked into a physical plan (deferred metadata walks,
  /// compressed-materialization sidecars, the cache-or-CPU refusals) are only valid for the
  /// registry state they were built against. A plan built in one lifecycle-slot window and
  /// executed in a later one must re-check this: pin and unpin take the slot, so they cannot
  /// interleave with a window, but they can land between two. Read and compare inside the
  /// window that will use the plan.
  [[nodiscard]] std::uint64_t pin_registry_epoch() const noexcept
  {
    return _pin_registry_epoch.load(std::memory_order_acquire);
  }

  /// TEST-ONLY: told each time a scan that is not bound to its routes asks this manager for the
  /// I/O context of one of its paths, before the request is decided. An empty function removes
  /// it.
  void observe_io_context_requests_for_testing(std::function<void(std::string_view path)> observer);

  /// TEST-ONLY: move the epoch without touching the registry, to simulate a pin or unpin
  /// landing in the gap between a plan's finalize window and its execution window (a real but
  /// microsecond-wide race that a single-threaded test cannot schedule).
  void bump_pin_registry_epoch_for_testing() noexcept { bump_pin_registry_epoch(); }

  /// TEST-ONLY: how many names currently hold retained parquet-tier datasources. Nothing else
  /// records such a pin, so this is the only way to observe that @ref reset_caches dropped one.
  [[nodiscard]] std::size_t pinned_parquet_count_for_testing() const noexcept
  {
    return _pinned_parquet_sources.size();
  }

  /// TEST-ONLY: whether @ref prepare_for_query built a readahead for the current query.  The
  /// manager is otherwise only reachable through the pipelines it was handed to, so this is the
  /// only way to observe that a zero budget left it unbuilt rather than built and idle.
  [[nodiscard]] bool has_readahead_for_testing() const noexcept;

  /// Visit every pinned entry under the pin-table lock. The visitor runs WHILE the lock is
  /// held, so it must be quick and must not call back into the scan manager. The reference
  /// it receives is only guaranteed for the duration of the call — a visitor that stashes
  /// the address for later use is racing any concurrent unpin.
  void visit_pinned_entries(
    const std::function<bool(std::string_view, const pinned_entry&)>& visitor) const;

  /// The pinned entry whose duckdb identity matches catalog.schema.table at
  /// catalog/storage identity @p table_identity, or nullptr.
  /// OWNING: the returned shared_ptr keeps the entry alive for as long as the caller holds
  /// it, so a concurrent unpin on another connection cannot pull it out from under the
  /// plan-time MVCC guards that read it. When one table is pinned under two names with
  /// different column sets, @p requested_ids and @p returned_types apply the plan-time
  /// guard's own two gates: prefer an entry that covers the scan and whose pin-time native
  /// types still match, then one that only covers, then the first identity match. Never
  /// null where one identity match exists — that would read as an unpinned table.
  [[nodiscard]] std::shared_ptr<const pinned_entry> find_pinned_entry_for_duckdb_table(
    std::string_view catalog_name,
    std::string_view schema_name,
    std::string_view table_name,
    sirius::duckdb_table_identity const& table_identity,
    duckdb::vector<duckdb::ColumnIndex> const* requested_ids  = nullptr,
    duckdb::vector<duckdb::LogicalType> const* returned_types = nullptr) const;

  /// Find a same-name pin for an older table incarnation: same qualified name,
  /// different catalog object id or rewritten storage. Used to report a superseded
  /// pin, never to serve.
  [[nodiscard]] std::optional<std::string> pinned_entry_name_for_superseded_duckdb_table(
    std::string_view catalog_name,
    std::string_view schema_name,
    std::string_view table_name,
    sirius::duckdb_table_identity const& table_identity) const;

  /// The pinned entry whose parquet identity matches @p resolved_file_paths
  /// (cache_entry_info::matches_parquet_files), or nullptr. OWNING: the returned
  /// shared_ptr keeps the entry alive while the plan-time residency gate reads
  /// it, even if another connection concurrently unpins it. First match wins if
  /// one file set was pinned under two names.
  /// Read by the plan-time compressed-materialization residency gate.
  [[nodiscard]] std::shared_ptr<const pinned_entry> find_pinned_entry_for_parquet_files(
    std::span<std::string const> resolved_file_paths) const;

  /// Every pinned entry whose parquet identity matches @p resolved_file_paths, in registry
  /// order. OWNING, like find_pinned_entry_for_parquet_files. One file set may be pinned under
  /// several names with different column sets, and the serve-time matcher may use any of them.
  [[nodiscard]] std::vector<std::shared_ptr<const pinned_entry>>
  find_pinned_entries_for_parquet_files(std::span<std::string const> resolved_file_paths) const;

  /// @p planned, when set, is the S3 configuration to open with instead of the path's current one.
  parquet_bind_result describe_parquet(std::string const& uri,
                                       s3_config_snapshot const* planned = nullptr);

  /// \brief Pin @p file_paths' column-chunk bytes into the prefetching cache.
  ///
  /// The pin is the cache itself: the selected columns' chunks are inserted,
  /// staged and read, and the ordinary scan path then finds them resident and
  /// serves from them. Nothing is decoded and nothing is materialised on the
  /// GPU, which is what separates this from the gpu/host tiers.
  ///
  /// Residency is held by keeping each file's @c cucascade::io::datasource -- and so its
  /// @c cache_handle -- alive under @p name until @ref remove_pinned_entry
  /// drops it. That is load-bearing rather than incidental: the evictor only
  /// considers a request's chunks once its consumer is disposed, so a live
  /// handle keeps them out of the evictor's and the idle reclaim's sweeps.
  ///
  /// Residency is still best-effort: under HOST memory pressure, a HOST downgrade
  /// executor's forced reclaim (@c reclaim_mode::forced) also takes subscribed chunks
  /// above the prefetch reservation, whatever the eviction settings. The pin stays
  /// registered and later scans re-read the missing ranges from storage. The gpu and
  /// host tiers hold their own memory and are not subject to it.
  ///
  /// Does not survive @ref reset_caches: that destroys the cache holding the
  /// chunks, so it drops these datasources (and warns) rather than leave a pin
  /// on the books with nothing behind it.
  ///
  /// @param cols  columns to pin, or all of them when unset.
  /// @return bytes of column-chunk data requested across every file.
  /// @throws std::runtime_error when the configuration gives this backend no
  ///         prefetching cache -- there is nowhere to pin to, and silently
  ///         doing nothing would read as a successful pin.
  std::size_t pin_parquet_ranges(std::string const& name,
                                 std::vector<std::string> const& file_paths,
                                 std::optional<std::vector<std::string>> const& cols);

  /// \brief Process-wide ioctx used to mint @c cucascade::io::datasource instances.
  ///        Holds the configured local @c uring_ioctx or @c cufile_ioctx.
  [[nodiscard]] cucascade::io::ioctx* io_ctx() const noexcept { return _io_ctx.get(); }

  /// \brief Shared ownership of the process-wide ioctx (see @ref io_ctx), for callers
  ///        that open datasources on it: every datasource co-owns its ioctx.
  [[nodiscard]] std::shared_ptr<cucascade::io::ioctx> shared_io_ctx() const noexcept
  {
    return _io_ctx;
  }

  /// The context that serves @p path, for a caller that opens datasources on it itself; null
  /// when no backend supports the path. @p planned as in @ref create_datasource.
  [[nodiscard]] std::shared_ptr<cucascade::io::ioctx> io_ctx_for(
    std::string_view path, s3_config_snapshot const* planned = nullptr)
  {
    return ioctx_for_path(path, planned);
  }

  /// Aggregate metadata-cache diagnostics across the default and routed ioctxs.
  [[nodiscard]] cucascade::io::cache::metadata_store::counters metadata_cache_statistics() const;

  /// Where the readahead subscribes for execution events.  Set once at startup;
  /// the readahead itself is per-query, so it registers and unregisters around
  /// its own lifetime rather than this one.
  void set_query_event_publisher(sirius::event::query_event_publisher& publisher)
  {
    _query_event_publisher = publisher.shared_from_this();
  }

  /// @p planned, when set, is the S3 configuration to open with instead of the path's current one.
  [[nodiscard]] std::shared_ptr<cucascade::io::datasource> create_datasource(
    std::string_view path,
    cucascade::io::open_hint hint     = cucascade::io::open_hint::generic,
    s3_config_snapshot const* planned = nullptr);

  /// \brief Stream ListObjectsV2 pages for @p s3_prefix_uri ("s3://bucket/prefix")
  ///        to @p sink, one call per page; @p sink returns false to stop early.
  ///        Uses @ref rest_ioctx_for_list (throws a clear error when the REST
  ///        backend is not configured). page_size /
  ///        early-stop semantics are the backend's (@c rest_ioctx::list_objects_paged).
  ///        @p max_scanned unset → the backend's configured cap
  ///        (@c rest.list_max_scanned); a value overrides it.
  ///        @p planned, when set, is the S3 configuration to list with instead of the
  ///        prefix's current one.
  void list_objects_paged(
    std::string const& s3_prefix_uri,
    std::size_t page_size,
    std::function<bool(cucascade::io::rest::s3::list_objects_v2_page const&)> const& sink,
    std::optional<std::size_t> max_scanned = std::nullopt,
    s3_config_snapshot const* planned      = nullptr);

  /// \brief The configured glob-match cap (@c rest.list_max_matches) for the
  ///        backend @p s3_uri routes to — the glob layer bounds its match set
  ///        with it. Throws a clear error for a non-object-store path.
  [[nodiscard]] std::size_t s3_list_max_matches(std::string const& s3_uri,
                                                s3_config_snapshot const* planned = nullptr);

  /// REST contexts the manager keeps for S3 configurations, in use or idle.
  [[nodiscard]] std::size_t rest_context_count() const;

  /// For a reader that may outlive the manager, such as a DuckDB file handle: asks the manager
  /// to drop its idle REST contexts beyond the bound once that reader is gone.
  class idle_rest_context_sweeper {
   public:
    explicit idle_rest_context_sweeper(sirius_scan_manager& manager) noexcept : _manager(&manager)
    {
    }
    /// The caller must hold none of the manager's locks. Does nothing once the manager is gone.
    void sweep() noexcept;

   private:
    friend class sirius_scan_manager;
    /// Called by the manager's destructor; waits for the sweeps in flight.
    void detach() noexcept;

    std::shared_mutex _mtx;
    sirius_scan_manager* _manager;
  };

  [[nodiscard]] std::shared_ptr<idle_rest_context_sweeper> const& idle_rest_sweeper() const noexcept
  {
    return _idle_rest_sweeper;
  }

  /// Resolve only the registered backend type for @p path. This is a planning
  /// query: it does not construct or start an ioctx, open an object, issue a
  /// HEAD, warm a backend, or probe credentials/network.
  [[nodiscard]] std::optional<cucascade::io::io_context_type> planning_io_backend(
    std::string_view path) const;

  /// A sidecar uses its declared REST route or the local backend for its absolute path.
  /// Returns null for an unclaimed local file and throws for an unavailable REST backend.
  std::shared_ptr<cucascade::io::ioctx> ioctx_for_declared_location(
    cucascade::io::object_store_config const* route, std::string_view local_path);

 private:
  /**
   * @brief Everything the scan manager holds on behalf of ONE query.
   *
   * Handed out as a `shared_ptr` keyed by query id: a caller resolves it under the state
   * mutex and uses it outside, so an erase racing a reader cannot pull the state out from
   * under them. The manager's shared members (ioctxs, registry, pinned entries, thread pool)
   * stay outside — they are process-wide and outlive every query.
   *
   * Operator ids restart at 0 for every query, so `metadata_processor`'s slot map (keyed by
   * `scan_op->get_operator_id()`) is unique only *within* an entry; one shared coalescer
   * would let two queries' scans collide on the same slot.
   */
  struct query_scan_manager_state {
    ~query_scan_manager_state() { drain(); }

    explicit query_scan_manager_state(preparation_options options) : preparation(std::move(options))
    {
    }
    query_scan_manager_state(const query_scan_manager_state&)            = delete;
    query_scan_manager_state& operator=(const query_scan_manager_state&) = delete;
    query_scan_manager_state(query_scan_manager_state&&)                 = delete;
    query_scan_manager_state& operator=(query_scan_manager_state&&)      = delete;

    //! Stop and join every task this query put on the shared pool. Idempotent, and safe to
    //! call outside the state mutex — it can block for as long as an in-flight read.
    //! Q drives provider close; external callers wait without excluding Q from drain.
    void drain() noexcept;

    std::mutex execution_mutex;  // Start and retirement serialize around owned execution state.
    bool draining{false};        // Start admission is closed; provider close may still require Q.
    bool drained{false};         // Coordinator, dispatcher and resource teardown have all settled.
    preparation_options const preparation;  // Immutable attempt snapshot.
    uint64_t query_token = 0;
    std::shared_ptr<preparation_ledger> ledger;
    std::shared_ptr<op::scan::physical_check_counters> physical_counters;

    //! A disk-backed scan owns the provider that feeds file metadata into the coalescer.
    //! Construction rejects a null provider so the alternative always represents a runnable
    //! disk scan.
    struct disk_scan {
      explicit disk_scan(std::unique_ptr<split_provider> provider) : provider(std::move(provider))
      {
        if (!this->provider) {
          throw std::invalid_argument("[scan_entry::disk_scan] provider must be non-null");
        }
      }

      std::unique_ptr<split_provider> provider;
    };

    //! A pinned-cache scan has no split_provider: its databatch_provider is owned by the
    //! coalescer slot installed by use_cached_entries_for_pipeline().
    struct cached_scan {};

    using scan_source = std::variant<disk_scan, cached_scan>;

    //! One registered scan operator and exactly one source kind. A vector rather than a map
    //! plus a parallel order vector preserves registration order in one container and makes
    //! the "already registered" guard cover both disk-backed and cached operators.
    struct scan_entry {
      op::scan::sirius_gpu_scan_operator* op;
      scan_source source;
    };
    std::vector<scan_entry> scans;

    //! Per-query snapshot of the serve-side pruning flag; the manager's _config is a
    //! construction-time copy, so SET changes arrive per query via prepare_for_query.
    bool pruning_enabled{true};
    std::vector<int> active_gpu_ids;

    //! One mask computation per distinct pinned entry matched by THIS query (recorded by
    //! try_match_cached_entry, deduped by entry name); run block-in-prepare, then copied
    //! into each provider and cleared. Per-query by nature: two queries over the same entry
    //! see different MVCC snapshots and each needs its own masks.
    std::vector<mvcc_mask_job_request> pending_mvcc_mask_jobs;

    //! One insert-delta job per distinct pinned entry matched by this query, with the same
    //! dedup and lifecycle as the mask jobs above.
    std::vector<insert_delta_job_request> pending_insert_delta_jobs;

    //! Per-query readahead bookkeeping, seeded from this query's prefetching order and
    //! shared with every scan split this query emits.
    std::shared_ptr<readahead_scan_manager> readahead;

    //! Completion state and late-failure injection belong to this query's scans.
    std::shared_ptr<pipeline::completion_handler> completion;

    //! This query's sequencer for opportunistic fadvise calls; gets one pipeline slot per
    //! scan. Its slot map is keyed by operator id, which restarts at 0 per query.
    std::unique_ptr<load_balancing_scan_batch_coalescer> metadata_processor;

    //! This query's background host->GPU upgrader for queued pinned-cache splits (built in
    //! start_metadata_processing when the memory_prefetcher config block enables it, torn
    //! down first in drain(): it holds shared_ptrs to the operators' connectors and must
    //! not convert batches while the rest of the state is torn down).
    std::unique_ptr<memory_prefetcher> prefetcher;

    //! This query's scope for every scan task it puts on the SHARED pool. Declared last so
    //! it is destroyed first after drain(), while the coalescer and providers remain alive.
    //! request_stop() here stops only this query's work; the shared pool and every other
    //! query keep running.
    std::unique_ptr<exec::scoped_dispatcher> dispatcher;
    // Destroyed before the dispatcher; drain has already quiesced the owner loop.
    std::unique_ptr<preparation_coordinator> coordinator;
  };

  std::unique_ptr<preparation_coordinator> make_preparation_coordinator(query_scan_manager_state&);

  /// \brief Register scan sources and arm the completion gate without submitting disk work.
  void start_metadata_processing(query_scan_manager_state& state,
                                 std::function<bool()> interrupted);

  //! Resolve a query's state, or nullptr when it has already been reset.
  [[nodiscard]] std::shared_ptr<query_scan_manager_state> get_query_state(
    sirius::query_id_t query_id) const;

  /// One matched (scan op ← pinned entry) pairing from the cache-match pass.
  /// Provider construction is deferred to after run_mvcc_mask_jobs so each
  /// provider takes its own copy of the entry's completed mask set. The
  /// assignment SHARES READ-ONLY OWNERSHIP of the entry across that gap: the mask and
  /// insert-delta jobs block for as long as their IO takes, and with concurrent
  /// queries another connection may unpin in that window.
  struct cached_assignment {
    op::scan::sirius_gpu_scan_operator* op{nullptr};
    std::shared_ptr<const pinned_entry> entry;
    std::vector<std::size_t> columns;  ///< selected columns, materialized order
    std::string entry_name;            ///< handoff key into the state's pending mask jobs
    cached_scan_plan plan;             ///< zone-map survivor plan, moved into the provider
  };

  /// \brief Match @p op against the pinned entries. On a hit, validates the
  ///        entry for serving, queues the entry's MVCC mask job unless one is
  ///        already pending (a self-join queues ONE job per entry), and
  ///        returns the assignment for the post-mask-run provider handoff.
  ///        Returns nullopt on a miss (the caller then builds the
  ///        disk-reading split_provider for this operator). An entry that
  ///        throws while it is made ready is skipped and the next one tried,
  ///        so the scan reads disk only when no entry can serve it; an MVCC
  ///        entry that throws fails the query.
  ///
  ///        Mask and insert-delta jobs are queued into @p state, and @p state 's
  ///        pruning_enabled decides whether the survivor plan applies zone-map filters. The
  ///        dedup is therefore per-query, which is the point: two concurrent queries over
  ///        the same pinned entry each queue their own job and take their own mask copies.
  [[nodiscard]] std::optional<cached_assignment> try_match_cached_entry(
    op::scan::sirius_gpu_scan_operator* op, query_scan_manager_state& state);

  /// Build and start @p state's host->GPU memory prefetcher when enabled
  /// via the sirius.executor.scan_manager.memory_prefetcher config block (see
  /// memory_prefetcher.hpp). No-op otherwise.
  void maybe_start_memory_prefetcher(query_scan_manager_state& state);

  /// REST contexts taken out of the cache. A context joins its reactors when it is destroyed,
  /// so a list of them is destroyed only after every lock its owner held is released.
  using retired_io_ctxs = std::vector<std::shared_ptr<cucascade::io::ioctx>>;

  /// Resolve the ioctx that should serve @p path (normalized internally, so callers
  /// — including the scan resolver — may pass a raw `file://` / `s3://` URI),
  /// building it once per backend on first use.  Routes by path through the registry
  /// so an `s3://` URI reaches the rest_ioctx even when the local default `_io_ctx`
  /// is uring/cufile.  Returns nullptr when no backend supports the path.
  /// @throws std::invalid_argument for a raw `http://` / `https://` URL (use `s3://`).
  /// Building a REST context may drop idle ones. They go to @p retired when it is set, for a
  /// caller that holds a lock of its own across the call and must destroy them after
  /// releasing it; otherwise they are destroyed before returning, outside the routing locks.
  std::shared_ptr<cucascade::io::ioctx> ioctx_for_path(std::string_view path,
                                                       s3_config_snapshot const* planned = nullptr,
                                                       retired_io_ctxs* retired          = nullptr);

  /// Resolve the ioctx of @p type, building and caching it on first use (the
  /// by-path routing above resolves to a type and then lands here).  Returns
  /// nullptr when the registry cannot build that backend; throws (without caching
  /// the failure) when a built backend fails to start.  A REST context is built
  /// for @p planned when set, else for the S3 configuration @p path maps to now.
  /// @p retired as in @ref ioctx_for_path.
  std::shared_ptr<cucascade::io::ioctx> ioctx_for_type(cucascade::io::io_context_type type,
                                                       std::string_view path             = {},
                                                       s3_config_snapshot const* planned = nullptr,
                                                       retired_io_ctxs* retired          = nullptr);

  /// The contexts one query's scans opened for the S3 configurations its statement planned with.
  struct planned_s3_io_ctxs {
    std::mutex mtx;
    std::unordered_map<std::uint64_t, std::shared_ptr<cucascade::io::ioctx>> by_config;
    /// The context of a route of a scan bound to its routes, with the configuration it was built
    /// from.
    struct route {
      std::shared_ptr<cucascade::io::object_store_config const> config;
      std::shared_ptr<cucascade::io::ioctx> io_ctx;
    };
    /// By the configuration object of the route's entry, which the entry keeps alive. A route
    /// has no id among the configurations of the connection, so it shares no key with
    /// @ref by_config or with the contexts the manager keeps.
    std::unordered_map<cucascade::io::object_store_config const*, route> by_route;
  };

  /// The ioctx for @p path of the scan @p info describes: the one for the S3 configuration its
  /// statement planned with when it recorded one, else the one @p path maps to now. A scan bound
  /// to its routes goes through @ref ioctx_for_bound_scan instead.
  std::shared_ptr<cucascade::io::ioctx> ioctx_for_scan(ingestible_table_info const& info,
                                                       std::string_view path,
                                                       planned_s3_io_ctxs& planned);

  /// The ioctx for @p path of a scan bound to its routes. A path with an entry is served by a
  /// REST context built from that entry for this query. A path without one is served only when
  /// it is an absolute pathname, by a local backend; nullptr when no backend claims that file.
  /// Every request is reported to the scan once it is decided, and a failure is given to the
  /// scan before it leaves.
  /// @throws std::logic_error for a path without an entry that is not a local file
  /// @throws std::runtime_error when no REST backend can be built for an entry
  std::shared_ptr<cucascade::io::ioctx> ioctx_for_bound_scan(ingestible_table_info const& info,
                                                             std::string_view path,
                                                             planned_s3_io_ctxs& planned);

  /// Builds and starts a REST context for @p config, the configuration of a route. The caller
  /// owns it: it is not one of the contexts this manager keeps and is never found among them.
  /// Returns nullptr when the registry cannot build the backend; throws when it fails to start.
  std::shared_ptr<cucascade::io::ioctx> make_route_ioctx(
    cucascade::io::object_store_config const& config);

  /// Why the registry could not build a backend, as far as Sirius can tell.
  struct ioctx_failure {
    std::string cause;              ///< the most likely reason, for the log line and exceptions
    bool by_configuration = false;  ///< absent by configuration (WARN), not broken (ERROR)
  };

  /// The most likely reason the registry could not build a backend of @p type.
  /// cuCascade's factories swallow their exceptions and its logging is compiled
  /// out, so the cause is derived from Sirius's own config and state. @p scoped
  /// is the path-scoped S3 config the build used, or nullptr for the default.
  [[nodiscard]] ioctx_failure explain_ioctx_failure(
    cucascade::io::io_context_type type,
    cucascade::io::object_store_config const* scoped = nullptr) const;

  /// The outcome of one backend construction: the ioctx, or why there is none.
  struct ioctx_build {
    std::shared_ptr<cucascade::io::ioctx> io_ctx;  ///< null when the build failed
    ioctx_failure failure;                         ///< meaningful only when io_ctx is null
  };

  /// Build an ioctx of @p type, logging @ref explain_ioctx_failure when that
  /// returns nullptr and @p explain is set.  Without @p scoped this is
  /// `_ioctx_registry.make_ioctx(type)`; with a path-scoped S3 config the default
  /// config's object store is replaced by @p scoped.  An unconfigured object store
  /// is a WARN, since that is the normal state of a local-only deployment;
  /// anything else is an ERROR.
  [[nodiscard]] ioctx_build make_ioctx_or_explain(
    cucascade::io::io_context_type type,
    cucascade::io::object_store_config const* scoped = nullptr,
    bool explain                                     = true);

  /// Give @p io_ctx a prefetching cache when the configuration and the backend
  /// both allow one, and warn when it could not be built.  Returns whether a cache
  /// was called for (built or not).
  bool init_cache_for(cucascade::io::ioctx& io_ctx);

  /// The REST ioctx, which owns object-store LIST / glob (and serves `s3://` reads).
  /// Returns nullptr when the object store is not configured, i.e. the REST
  /// backend cannot be built. The caller shares ownership for the full LIST so
  /// credential rotation cannot retire the context while a request is in flight.
  std::shared_ptr<cucascade::io::rest::rest_ioctx> rest_ioctx_for_list(
    std::string_view path, s3_config_snapshot const* planned = nullptr);

  exec::query_lifecycle_registry& _query_lifecycle;
  scan_manager_config _config;
  cucascade::memory::memory_reservation_manager& _reservation_manager;
  /// Hardware GPU/NUMA topology, shared with the prefetching cache.  Source of
  /// the GPU id set fed to the round-robin scan-balancing strategy.
  std::shared_ptr<const sirius::memory::topology_index> _topology_index;
  std::shared_ptr<op::scan::physical_check_counters> _physical_counters;
  metadata_placement _metadata_placement;
  std::atomic<size_t> _next_metadata_domain{0};
  exec::static_thread_pool _thread_pool;
  std::shared_ptr<shared_scan_budget> _shared_readahead_budget =
    std::make_shared<shared_scan_budget>();
  // Runtime-wide native capacity; declared before query states so it outlives their leases.
  // Threads start only when an attempt first admits native readers.
  native_reader_executor _native_readers;
  coordinator_pool _coordinators;
  std::shared_ptr<cucascade::io::ioctx> _io_ctx;
  /// Asks for the bulk Parquet read route on `_io_ctx` when it is the cuFile context and
  /// `cufile_bulk_read` resolves to on (see sirius::io::prefers_bulk_read).  Declared after
  /// `_io_ctx`, so it is withdrawn before the context is released.
  sirius::io::bulk_read_registration _cufile_bulk_read;
  /// `[uring_gauges]` DEBUG sampler of `_io_ctx` when it is a uring ioctx (null
  /// otherwise).  Stopped in @ref stop, before any ioctx is released.
  std::unique_ptr<uring_gauges_sampler> _uring_gauges_sampler;
  /// Lazily-built per-backend ioctxs for path-routed datasources (e.g. an s3://
  /// REST context alongside the local `_io_ctx`). Contexts are keyed
  /// by the immutable resolved-config snapshot, not merely by backend type, so
  /// credentials/endpoints can differ by path. `_routed_io_ctxs_build_mtx` serializes construction
  /// (reactor threads + cache allocation happen outside the map mutex), while
  /// `_routed_io_ctxs_mtx` guards only map lookup/insert; drained + torn down
  /// in the dtor.
  std::mutex _routed_io_ctxs_build_mtx;
  /// TEST-ONLY: of observe_io_context_requests_for_testing().
  std::mutex _io_context_request_observer_mtx;
  std::shared_ptr<std::function<void(std::string_view)> const> _io_context_request_observer;
  mutable std::mutex _routed_io_ctxs_mtx;
  sirius::io::scoped_object_store_configs _s3_configs;
  struct routed_ioctx_key {
    cucascade::io::io_context_type type;
    std::uint64_t config_id;
    bool operator==(routed_ioctx_key const&) const = default;
  };
  struct routed_ioctx_key_hash {
    std::size_t operator()(routed_ioctx_key const& key) const noexcept
    {
      auto const type_hash = std::hash<cucascade::io::io_context_type>{}(key.type);
      auto const id_hash   = std::hash<std::uint64_t>{}(key.config_id);
      return type_hash ^ (id_hash + 0x9e3779b9 + (type_hash << 6) + (type_hash >> 2));
    }
  };
  std::unordered_map<routed_ioctx_key, std::shared_ptr<cucascade::io::ioctx>, routed_ioctx_key_hash>
    _routed_io_ctxs;
  /// When each of `_routed_io_ctxs` was last handed out, on `_routed_io_ctx_clock`. Guarded by
  /// `_routed_io_ctxs_mtx`.
  std::unordered_map<routed_ioctx_key, std::uint64_t, routed_ioctx_key_hash>
    _routed_io_ctx_last_use;
  std::uint64_t _routed_io_ctx_clock = 0;
  /// A config whose paths are never planned again keeps its context, so a catalog that vends
  /// new credentials on every load would add one per load. Each holds reactor threads and
  /// connections; a dropped one is rebuilt, on cold connections, when a path of its is opened.
  static constexpr std::size_t kMaxIdleRestContexts = 32;
  /// Moves the least recently used REST contexts that only `_routed_io_ctxs` holds into
  /// @p retired, until `kMaxIdleRestContexts` of them remain. A read holds its context through
  /// its datasource, so none in use is moved.
  ///
  /// Call with `_routed_io_ctxs_mtx` held. @p retired must be declared before every lock the
  /// caller holds, so that it is destroyed after them: a context joins its reactors when it
  /// is destroyed. Room for every context to move is reserved before the first one leaves the
  /// map, so the move cannot fail half way; if that reservation fails, none is moved.
  void detach_idle_rest_contexts(retired_io_ctxs& retired) noexcept;
  /// Drops the idle REST contexts beyond the bound, and destroys them on the calling thread
  /// once the map is unlocked. Called when a query's scans are released (@ref reset), when a
  /// Parquet pin's datasources are dropped, and through @ref idle_rest_context_sweeper by
  /// readers outside the manager; a build detaches them under the locks it already holds.
  void release_idle_rest_contexts() noexcept;
  std::shared_ptr<idle_rest_context_sweeper> _idle_rest_sweeper =
    std::make_shared<idle_rest_context_sweeper>(*this);
  /// Backends that failed to build, keyed like `_routed_io_ctxs`; the value is
  /// `ioctx_failure::by_configuration`.  A failure the configuration explains is
  /// final for that key: a config snapshot is immutable, so a retry could only
  /// fail the same way, and installing a new S3 secret yields a new key.  Any
  /// other failure is retried on the next lookup and only its explanation is
  /// suppressed.  Guarded by `_routed_io_ctxs_build_mtx`.
  std::unordered_map<routed_ioctx_key, bool, routed_ioctx_key_hash> _failed_io_ctxs;
  /// The pin table. Shared across every query and outliving all of them, so entries are
  /// held by shared_ptr rather than by value: a matched scan takes a reference for its
  /// whole duration, and an unpin from another connection drops only the map slot, leaving
  /// the data alive until the last serving provider releases it.
  std::unordered_map<std::string, std::shared_ptr<pinned_entry>> _pinned_entries;
  host_pin_placement _host_pin_placement;
  /// Guards the STRUCTURE of _pinned_entries (lookup/insert/erase) only, never the serving
  /// of an entry — shared ownership covers that. Held only for map manipulation and the
  /// snapshot in try_match_cached_entry, never across match/validate/plan work, so
  /// concurrent prepares do not serialize behind each other.
  mutable std::mutex _pinned_entries_mutex;
  /// Bumped on every exit from a registry-mutating member; see pin_registry_epoch().
  std::atomic<std::uint64_t> _pin_registry_epoch{0};
  void bump_pin_registry_epoch() noexcept
  {
    _pin_registry_epoch.fetch_add(1, std::memory_order_release);
  }
  /// RAII: bumps the epoch when the enclosing scope exits, on EVERY path — normal return, the
  /// same-row-count merge's early return, and a throw. Declared first in every member that
  /// touches _pinned_entries. The failure mode this guards against is asymmetric: a mutation
  /// that escapes without a bump (an erase followed by a throw before the re-insert, a merge
  /// that returned early) lets a stale finalize-validated plan run against a registry it was
  /// not built for, whereas a bump after a throw that mutated nothing costs one plan rebuild.
  class pin_registry_mutation_scope {
   public:
    explicit pin_registry_mutation_scope(sirius_scan_manager& manager) noexcept : _manager(manager)
    {
    }
    ~pin_registry_mutation_scope() { _manager.bump_pin_registry_epoch(); }
    pin_registry_mutation_scope(pin_registry_mutation_scope const&)            = delete;
    pin_registry_mutation_scope& operator=(pin_registry_mutation_scope const&) = delete;

   private:
    sirius_scan_manager& _manager;
  };
  /// Datasources retained by @ref pin_parquet_ranges, keyed by pin name. Holding
  /// them is the pin: each owns the cache_handle whose live consumer keeps
  /// its chunks out of the evictor's reach (but not a forced HOST reclaim's).
  std::unordered_map<std::string, std::vector<std::shared_ptr<cucascade::io::datasource>>>
    _pinned_parquet_sources;
  /// Consumed by the next @ref reset_caches; see @ref fail_next_reset_for_testing.
  std::exception_ptr _reset_fault;
  /// See @ref probe_pin_serving_for_testing. Empty outside tests.
  std::function<void(std::string_view)> _serve_probe;
  /// Source of pin generations. Never 0 — that value means "invalidated", so
  /// an origin holding it can never resolve.
  std::atomic<late_mat::pin_generation_t> _next_pin_generation{1};

  /// Finish building a pinned entry and make it available under @p name.
  /// When late materialization is enabled, give the entry its own handle.
  /// Queries already using the previous entry may continue using it until they finish.
  /// The caller must hold @c _pinned_entries_mutex.
  void publish_pinned_entry(const std::string& name, pinned_entry entry);

  //! One entry per in-flight query. Guarded by _query_states_mutex; the shared_ptr is
  //! resolved under the lock and used outside it, so an erase racing a reader cannot pull
  //! the state out from under them.
  std::map<sirius::query_id_t, std::shared_ptr<query_scan_manager_state>> _query_states;
  mutable std::mutex _query_states_mutex;

  /// Shared with the context, so it outlives every readahead registered with
  /// it.  Never null: seeded with a subscriber-less publisher until the context
  /// hands over its own.
  std::shared_ptr<sirius::event::query_event_publisher> _query_event_publisher{
    std::make_shared<sirius::event::query_event_publisher>()};
  struct checkpoint_lock_entry {
    duckdb::AttachedDatabase* database;
    duckdb::unique_ptr<duckdb::StorageLockKey> key;
    uint64_t query_token = 0;
  };
  void release_checkpoint_keys(sirius::query_id_t query_id);
  std::map<sirius::query_id_t, std::vector<checkpoint_lock_entry>> _checkpoint_locks;
  mutable std::mutex _checkpoint_locks_mutex;
  std::atomic<std::shared_ptr<pipeline::completion_handler>> _execution_completion;

  cucascade::io::io_context_registry _ioctx_registry;
};

/**
 * @brief Reserve the registered cuFile arena of each GPU Sirius reads into for the
 *        default cufile context and for spills through cuCascade's shared cuFile DISK
 *        context, before the GPU memory pools claim the devices.
 *
 * A cuFile reactor's arena is allocated with @c cudaMalloc outside RMM
 * (@c cufile::config::arena_bytes(): @c cufile.lane_bytes for each of
 * @c cufile.read_slots_per_lane read slots and one write slot per lane) and kept for the
 * life of the process.  A context takes it when it starts, which is after the memory
 * manager's pools took their share of each GPU (for the DISK context: at the first
 * spill); called first, this takes the arenas for @p gpu_ids while the memory is still
 * free, and every context on the GPU the arena covers (see @c cufile::reserve_arena) then
 * shares them.  Does nothing unless @c backend is @c cufile or @p spills_through_cufile.
 *
 * The scan reservation is mandatory and throws when it fails.  The spill reservation is
 * optional: it asks for an arena covering the DISK context's shape (cuCascade's default
 * @c cufile::config), which the scan arena already is with the default @c cufile block;
 * when it cannot be had -- or when @c cufile.register_per_slot differs from the DISK
 * context's, since replacing the scan arena would leave the scan context to allocate again
 * after the pools -- a warning is logged and the first spill tries again (and spills
 * through io_uring if that fails too).
 *
 * @param config The scan manager configuration the default context is built from.
 * @param gpu_ids The GPUs Sirius reads into (the default for @c cufile.devices).
 * @param spills_through_cufile Whether a DISK space adopts the shared cuFile context
 *        (it allows GDS and its mount serves GDS: @c cucascade::disk_mount_uses_gds).
 * @param pool_bytes The capacity of each GPU's memory pool, in @p gpu_ids' order, which is
 *        primed whole once the arenas are taken.  The spills' arena is not reserved (nor the
 *        scan arena grown for it) on a GPU whose free memory would then no longer hold its pool.
 */
void reserve_cufile_arenas(scan_manager_config const& config,
                           std::span<int const> gpu_ids,
                           bool spills_through_cufile              = false,
                           std::span<std::size_t const> pool_bytes = {});

}  // namespace sirius::scan_manager
