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

#include "op/scan/lake/lake_scan_outcome.hpp"
#include "op/scan/table_scan/bound_read_view.hpp"
#include "op/scan/table_scan/mapping_rules.hpp"
#include "op/scan/table_scan/materializer_capabilities.hpp"
#include "transparent/replay_admission.hpp"

#include <duckdb/common/column_index.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace cudf::io::parquet {
struct FileMetaData;
enum class Type : int8_t;
struct LogicalType;
}  // namespace cudf::io::parquet
namespace duckdb {
class AttachedDatabase;
}
namespace sirius::scan_manager {
struct scan_envelope;
class reservation_provider;
struct admission_decision;
}  // namespace sirius::scan_manager
namespace cucascade::io {
class datasource;
class io_object_metadata;
}  // namespace cucascade::io

namespace sirius::op::scan {
class scan_info;
struct scan_execution_record;
// Adapter-owned semantic input published by the shared scan preparation path.
// Concrete connectors extend this type; the preparation coordinator only keeps
// the lifetime and never interprets connector-specific payloads.
struct prepared_visibility {
  virtual ~prepared_visibility() = default;
};
}  // namespace sirius::op::scan
namespace sirius::transparent {
class read_view_registry;
}
namespace sirius::op::scan {
using scan_contract_id = uint64_t;
enum class eligibility_verdict : uint8_t { not_evaluated, supported, unsupported, incomplete };

enum class later_check : uint8_t {
  footer_per_file,
  profile_per_file,
  schema_per_file,
  segments_per_range,
  matrix_per_range,
  host_staged,
  key_held
};
using later_check_set = std::bitset<8>;
using validation_set  = std::bitset<8>;
using leaf_set        = std::vector<bool>;
using profile_id      = uint32_t;
struct physical_check_counters;
struct physical_column_profile {
  uint32_t type                  = 0;
  uint64_t data_codecs           = 0;
  uint64_t validity_or_encodings = 0;
  bool type_mismatch             = false;
  uint32_t logical_annotation    = 0;
  uint32_t converted_annotation  = 0;
  int32_t scale                  = 0;
  int32_t precision              = 0;
  uint32_t checked_chunks        = 1;
};
struct physical_profile {
  uint64_t storage_version = 0;
  std::vector<physical_column_profile> columns;
};
// Owned by the query registry (or a direct pin's ingestible); workers append
// under a lock. Certificates carry only fixed-size ids and shared dependencies.
class physical_profile_table {
 public:
  std::shared_ptr<physical_check_counters> counters;
  profile_id add(physical_profile profile)
  {
    std::lock_guard lock(mutex_);
    if (profiles_.size() >= std::numeric_limits<profile_id>::max())
      throw std::overflow_error("physical profile id space exhausted");
    profiles_.push_back(std::move(profile));
    return static_cast<profile_id>(profiles_.size());
  }
  bool contains(profile_id id) const
  {
    std::lock_guard lock(mutex_);
    return id > 0 && id <= profiles_.size();
  }
  physical_profile get(profile_id id) const
  {
    std::lock_guard lock(mutex_);
    if (!id) throw std::out_of_range("unevaluated physical profile");
    return profiles_.at(id - 1);
  }

 private:
  mutable std::mutex mutex_;
  std::vector<physical_profile> profiles_;
};
using parquet_physical_type = cudf::io::parquet::Type;
using parquet_logical_type  = cudf::io::parquet::LogicalType;

[[nodiscard]] inline later_check_set check_bit(later_check check) noexcept
{
  later_check_set bits;
  bits.set(static_cast<std::size_t>(check));
  return bits;
}

enum class type_conversion : uint8_t { none };
struct effective_reader_projection {
  std::vector<uint32_t> projected;
  std::vector<uint32_t> filter;
  std::vector<uint32_t> carrier;
  bool natural_read = false;
  // Reader data-column order (D-space), including filter-only inputs.
  std::vector<std::string> names;
  std::vector<duckdb::LogicalType> bound_types;
};

enum class verdict_reason : uint16_t {
  none,
  iceberg_no_table_path,
  iceberg_table_path_not_string,
  iceberg_table_path_empty,
  iceberg_selector_not_snapshot_id,
  iceberg_moved_paths,
  iceberg_no_snapshot_id,
  iceberg_field_id_gap,
  iceberg_table_schema_no_field_ids,
  iceberg_snapshot_id_not_integer,
  iceberg_equality_deletes,
  iceberg_schema_footers_unreadable,
  iceberg_schema_no_rows,
  iceberg_schema_no_field_ids,
  iceberg_schema_invalid_field_id,
  iceberg_schema_missing_field,
  iceberg_schema_promoted_type,
  iceberg_schema_field_count,
  iceberg_schema_physical_order,
  native_type_128bit,
  native_type_nested,
  native_type_decimal128,
  native_array_element,
  native_array_child,
  native_type_sentinel,
  native_type_unenumerated,
  native_varchar_overflow,
  native_unknown,
  native_block_manager,
  native_encrypted,
  native_storage_version_unqualified,
  native_segment_codec,
  native_validity_codec,
  carrier_missing,
  parquet_encrypted,
  parquet_codec_unsupported,
  parquet_type_unqualified,
  parquet_encryption_evidence_missing,
  budget_time,
  budget_bytes,
  evidence_missing,
  interface_unavailable,
  unknown_function,
  bind_data_mismatch,
  catalog_entry_missing,
  no_trusted_reference,
  callback_mismatch,
  iceberg_puffin_uri_unsupported,
  iceberg_puffin_remote_eager,
  iceberg_delete_corrupt,
  // Equality deletes the GPU path can read in principle but not in this shape.
  iceberg_equality_plan_unproven,    // applicability cannot be proven from the manifests
  iceberg_equality_key_unsupported,  // key is dropped, nested, or of an unsupported type
  iceberg_equality_budget,           // delete set above the plan-time budget
  iceberg_equality_remote,           // a remote delete file has no backend that reads it
  iceberg_equality_file_format,      // a delete file is not Parquet
  iceberg_row_lineage,               // row lineage is read and a data file's is not proved
  iceberg_position_order,            // a position delete cannot be ordered against a data file
  provider_admission_refused
};

struct scan_publication_observation {
  std::map<std::string, uint64_t> readahead_registrations;
  uint64_t prefetcher_conversions = 0;
  std::thread::id execute_owner, preparation_owner, preparation_runner, preparation_publisher;
  uint64_t preparation_runs = 0;
  size_t partial_emissions  = 0;
  std::chrono::microseconds max_residence{0};
};

enum class lake_input_point : uint8_t { resolved_identity, split_schema };

struct physical_check_counters {
  std::array<std::array<std::atomic<uint64_t>, 11>, 3> mapper_refusals{};
  void record_mapper_refusal(rule_set_id rules, refusal_rule rule) noexcept
  {
    mapper_refusals[static_cast<std::size_t>(rules)][static_cast<std::size_t>(rule)].fetch_add(
      1, std::memory_order_relaxed);
  }
  [[nodiscard]] std::array<std::array<uint64_t, 11>, 3> mapper_refusal_snapshot() const noexcept
  {
    std::array<std::array<uint64_t, 11>, 3> result{};
    for (std::size_t i = 0; i < result.size(); ++i)
      for (std::size_t j = 0; j < result[i].size(); ++j)
        result[i][j] = mapper_refusals[i][j].load(std::memory_order_relaxed);
    return result;
  }
  std::atomic<uint64_t> split_flushed_for_schema{0};
  std::atomic<uint64_t> arrow_batches_imported{0}, arrow_rows_imported{0};
  std::atomic<uint64_t> arrow_schema_drift_refusals{0};
  std::atomic<uint64_t> iceberg_manifest_walks{0};
  // Manifests delete discovery reads again: each that lists a position delete, and each data
  // manifest of a spec under which a position delete is stored with a partition tuple.
  std::atomic<uint64_t> iceberg_dv_manifest_reads{0};
  std::atomic<uint64_t> iceberg_delete_payload_loads{0};
  // Data-file entries whose key bounds an equality-delete plan kept, whether or not its read of
  // them then completed.
  std::atomic<uint64_t> iceberg_key_bounds_entries_read{0};
  std::atomic<uint64_t> iceberg_delete_reader_io_failures{0};
  std::atomic<uint64_t> iceberg_delete_identity_failures{0};
  std::atomic<uint64_t> descriptor_mismatches{0};
  std::atomic<uint64_t> iceberg_delete_corrupt_inputs{0};
  std::atomic<uint64_t> iceberg_inventory_bytes_peak{0};
  std::atomic<uint64_t> execution_record_shadow_mismatches{0};
  std::atomic<uint64_t> execution_record_shadow_coverage_added{0};

  // Installed before a test query, cleared only after its workers have joined.
  // true = before footer processing, false = after successful cuDF decode.
  std::function<void(std::string const&, bool)> parquet_phase_for_testing;
  std::function<void(std::string const&, bool)> parquet_metadata_for_testing;
  std::function<bool(std::string const&, lake_input_point)> lake_input_for_testing;
  // Per decoded batch, before any residual filter: reader filter present, output rows.
  std::function<void(bool, uint64_t)> parquet_filter_for_testing;
  std::function<void(bool, scan_execution_record const&)> scan_execution_for_testing;
  std::function<void(std::vector<std::size_t> const&)> scan_residual_for_testing;
  // Actual cuDF prepend requests, independently for row and source index.
  std::function<void(bool, bool)> parquet_positions_for_testing;
  std::function<void()> after_certify_for_testing;
  // Once every scan of the statement is lowered. Lowering is where a scan resolves and records
  // the S3 configuration of its data files, and where Iceberg delete files are read; no scan
  // has opened a data file yet.
  std::function<void()> after_lowering_for_testing;
  std::function<void(std::string const&, bool)> iceberg_dv_phase_for_testing;
  // After a bind, a glob or a file open installed the S3 configuration for its path, before
  // it reads.
  std::function<void(std::string const&)> s3_config_installed_for_testing;
  // Before an equality-delete file is opened.
  std::function<void(std::string const&)> iceberg_equality_open_for_testing;
  // Before an equality-delete plan fetches a chunk of data-file key bounds, with the number of
  // chunks it has fetched. Throwing fails that fetch.
  std::function<void(std::size_t)> iceberg_key_bounds_fetch_for_testing;
  std::function<void(scan_contract_id, bool)> iceberg_preparation_route_for_testing;
  std::function<void(std::string_view, scan_manager::admission_decision const&)>
    iceberg_statement_route_for_testing;
  std::shared_ptr<scan_manager::reservation_provider> preparation_provider_for_testing;
  std::optional<uint64_t> statement_dv_limit_for_testing;
  std::optional<int64_t> statement_equality_limit_for_testing;
  std::optional<std::size_t> equality_files_per_data_file_limit_for_testing;
  std::optional<std::size_t> idle_rest_context_limit_for_testing;
  std::function<void(scan_manager::scan_envelope&)> preparation_envelope_for_testing;
  void parquet_phase(std::string const& file, bool footer) const
  {
    if (track_units && parquet_phase_for_testing) parquet_phase_for_testing(file, footer);
  }
  void parquet_metadata(std::string const& file, bool hit) const
  {
    if (track_units && parquet_metadata_for_testing) parquet_metadata_for_testing(file, hit);
  }

  std::atomic<bool> track_units{false};  // latched when the test process creates its planner
  mutable std::mutex units_mutex;
  std::map<std::string, uint64_t> parquet_reader_calls;
  std::map<std::string, uint64_t> native_decoder_calls;
  // Test-only, keyed by query token so overlapping queries never share an
  // observation. The entry survives scan-manager teardown for the test oracle.
  std::map<uint64_t, scan_publication_observation> publications_by_query;
  void readahead_registration(uint64_t query_token, std::string const& file)
  {
    if (!track_units) return;
    std::lock_guard lock(units_mutex);
    ++publications_by_query[query_token].readahead_registrations[file];
  }
  void prefetcher_conversions(uint64_t query_token, uint64_t count) noexcept
  {
    if (!track_units || count == 0) return;
    try {
      std::lock_guard lock(units_mutex);
      publications_by_query[query_token].prefetcher_conversions += count;
    } catch (...) {  // Observation must not interrupt resource retirement.
    }
  }
  void preparation_finished(uint64_t query_token, scan_publication_observation observation) noexcept
  {
    if (!track_units) return;
    try {
      std::lock_guard lock(units_mutex);
      auto& stored = publications_by_query[query_token];
      observation.readahead_registrations.swap(stored.readahead_registrations);
      observation.prefetcher_conversions = stored.prefetcher_conversions;
      stored                             = std::move(observation);
    } catch (...) {  // Observation must not interrupt resource retirement.
    }
  }
  void reader_call(std::string const& file)
  {
    if (!track_units) return;
    std::lock_guard lock(units_mutex);
    ++parquet_reader_calls[file];
  }
  void decoder_call(std::string const& group)
  {
    if (!track_units) return;
    std::lock_guard lock(units_mutex);
    ++native_decoder_calls[group];
  }
  // Parquet row groups whose footer bounds were compared with a dynamic filter's key range, and
  // those of them left out of a read.
  std::atomic<uint64_t> key_range_row_groups_tested{0};
  std::atomic<uint64_t> key_range_row_groups_skipped{0};
  std::atomic<uint64_t> checks{0};
  std::array<std::atomic<uint64_t>,
             static_cast<std::size_t>(verdict_reason::provider_admission_refused) + 1>
    rejections{};
  std::atomic<uint64_t> type_mismatches{0};
  std::atomic<uint64_t> type_refusals{0};
  std::atomic<uint64_t> metadata_provenance_mismatches{0};
  void record(verdict_reason reason, uint64_t mismatches = 0)
  {
    checks.fetch_add(1, std::memory_order_relaxed);
    type_mismatches.fetch_add(mismatches, std::memory_order_relaxed);
    if (reason != verdict_reason::none)
      rejections[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
    if (reason == verdict_reason::parquet_type_unqualified)
      type_refusals.fetch_add(1, std::memory_order_relaxed);
  }
};

struct certification_cost {
  uint64_t added_time_us              = 0;
  std::size_t added_bytes             = 0;
  std::size_t inherited_capture_bytes = 0;
  uint64_t borrowed_files             = 0;
  uint64_t delete_preparation_time_us = 0;
};

class certification_budget {
 public:
  certification_budget(std::chrono::milliseconds time = std::chrono::milliseconds{50},
                       std::size_t bytes              = 8u << 20,
                       bool test_declines             = false)
    : time_allowance_(time), byte_allowance_(bytes), test_declines_(test_declines)
  {
  }

  void charge(std::chrono::microseconds added, std::size_t added_bytes) noexcept
  {
    auto const time_us      = static_cast<uint64_t>(std::max<int64_t>(0, added.count()));
    consumed_.added_time_us = saturating_add(consumed_.added_time_us, time_us);
    consumed_.added_bytes   = saturating_add(consumed_.added_bytes, added_bytes);
  }

  [[nodiscard]] bool exceeded() const noexcept { return time_exceeded() || bytes_exceeded(); }
  [[nodiscard]] bool time_exceeded() const noexcept
  {
    return consumed_.added_time_us >
           static_cast<uint64_t>(
             std::chrono::duration_cast<std::chrono::microseconds>(time_allowance_).count());
  }
  [[nodiscard]] bool bytes_exceeded() const noexcept
  {
    return consumed_.added_bytes > byte_allowance_;
  }
  [[nodiscard]] bool declines() const noexcept { return test_declines_ && exceeded(); }
  [[nodiscard]] certification_cost consumed() const noexcept { return consumed_; }

 private:
  template <typename T>
  static constexpr T saturating_add(T lhs, T rhs) noexcept
  {
    return rhs > std::numeric_limits<T>::max() - lhs ? std::numeric_limits<T>::max() : lhs + rhs;
  }
  std::chrono::milliseconds time_allowance_;
  std::size_t byte_allowance_;
  bool test_declines_;
  certification_cost consumed_;
};

struct certification_result {
  eligibility_verdict verdict = eligibility_verdict::not_evaluated;
  verdict_reason reason       = verdict_reason::none;
  std::string reason_text;
  later_check_set later_checks;
  certification_cost cost;
  std::optional<uint64_t> storage_version;
  leaf_set semantic_columns;
};

struct pin_validation {
  struct check {
    bool applies = false;
    bool passed  = false;
  };
  check identity, layout, iteration, visibility, structure;
  uint64_t query_token = 0;
};

struct key_held_witness {
  duckdb::AttachedDatabase const* database = nullptr;
  std::string db_path;
  uint64_t query_token = 0;
};

struct scan_verdict_declined : std::runtime_error {
  scan_verdict_declined(std::string text,
                        std::vector<std::pair<scan_contract_id, verdict_reason>> reasons)
    : std::runtime_error(std::move(text)), declined(std::move(reasons))
  {
  }
  std::vector<std::pair<scan_contract_id, verdict_reason>> declined;
};

struct unsupported_physical_input : std::runtime_error {
  unsupported_physical_input(scan_contract_id id,
                             std::string identity,
                             verdict_reason why,
                             std::string text)
    : std::runtime_error(std::move(text)),
      contract(id),
      input_identity(std::move(identity)),
      reason(why)
  {
  }
  scan_contract_id contract;
  std::string input_identity;
  verdict_reason reason;
};

struct certificate_incomplete : std::runtime_error {
  certificate_incomplete(scan_contract_id id, later_check_set absent, std::string text)
    : std::runtime_error(std::move(text)), contract(id), missing(absent)
  {
  }
  scan_contract_id contract;
  later_check_set missing;
};

struct declared_read_error : lake::lake_scan_error {
  declared_read_error(lake::reason why,
                      char const* what,
                      std::optional<transparent::late_failure_cause> cause) noexcept
    : lake::lake_scan_error(why, lake::phase::execution, what), engine_cause(cause)
  {
  }
  std::optional<transparent::late_failure_cause> engine_cause;
};

/// The executor supplies the terminal cause for redacted RMM failures.
struct remote_allocation {};

struct pre_decline {
  eligibility_verdict verdict;
  verdict_reason reason;
  std::string text;
};

// One live equality-delete file that applies to at least one data file.
struct iceberg_equality_delete_file {
  std::string file_path;
  // Field IDs that decide row equality, in manifest order. Never the delete file's column list:
  // a writer may store the whole deleted row.
  std::vector<int32_t> equality_ids;
  int64_t record_count       = 0;
  int64_t file_size_in_bytes = 0;
  // Files with the same scope apply, by data sequence number and partition, to the same data
  // files. Key bounds do not enter it, so files that share keys and scope share a delete group.
  uint32_t scope = 0;
};

// Which equality-delete files apply to which data file, by data sequence number and partition.
struct iceberg_equality_plan {
  std::vector<iceberg_equality_delete_file> files;
  // Every data file of the snapshot, keyed as the manifest wrote its path, to the sorted indices
  // of the `files` that apply and whose recorded key bounds do not rule out a match. A scanned
  // file absent from this map must be refused.
  std::unordered_map<std::string, std::vector<uint32_t>> by_data_file;
  struct key {
    std::size_t primary_index;  // Index into the bound schema (P-space).
    duckdb::LogicalType type;   // Bound type; delete-file key columns are normalized to it.
  };
  // Field ID of every key in any `equality_ids` -> its bound column. Filled by the plan gate.
  std::unordered_map<int32_t, key> keys;
};

// The live metadata rows stay owned by one scan node until Iceberg lowering.
// S3 populates this from the single inventory query.
struct iceberg_delete_inventory {
  struct entry {
    std::string content;
    std::string file_path;
    int64_t manifest_sequence_number = 0;
    std::string file_format;
    std::string manifest_path;
    // Inherited data sequence number. Differs from the manifest's after a manifest rewrite.
    int64_t data_sequence_number = 0;
  };
  std::vector<entry> entries;
  // Present only when the snapshot has live equality deletes and they were planned.
  std::optional<iceberg_equality_plan> equality;
  /// The partition spec the manifest list names for each manifest, when the snapshot has live
  /// position deletes.
  std::unordered_map<std::string, int32_t> manifest_specs;
  /// What iceberg_metadata() read these entries by: a path, or a quoted catalog table name.
  std::string table;
};

/// What an Iceberg V3 data file's manifest entry gives rows that store no lineage of their own.
struct file_row_lineage {
  int64_t first_row_id;     ///< `_row_id` of the file's first row
  int64_t sequence_number;  ///< the file's data sequence number
  bool operator==(file_row_lineage const&) const = default;
};

/// Row lineage of the files of a scan's bound file list, by the path each has there. A file
/// without a first row id has no row lineage and maps to nullopt.
using bound_row_lineage = std::unordered_map<std::string, std::optional<file_row_lineage>>;

struct pre_capture_result {
  std::optional<pre_decline> decline;
  std::optional<iceberg_delete_inventory> inventory;
  // Set by the plan gate for an Iceberg scan that reads a row-lineage column.
  std::optional<bound_row_lineage> row_lineage;
  certification_cost cost;
};

// Read once per planning attempt or per query preparation, never from a metadata/GPU task.
struct test_injections {
  uint64_t certification_delay_ms = 0;
  uint64_t certification_bytes    = 0;
  bool budget_declines            = false;
  bool strip_encryption_evidence  = false;
  bool hold_published_batch       = false;
  std::string scan_verdict;
  std::string iceberg_discovery;
  uint64_t pause_after_certify_ms = 0;
  bool lineage_unmodelled         = false;
  bool invalidate_pin_witness     = false;
  uint64_t hold_footer_index      = 0;
  std::string synthetic_native_segment;
  std::string synthetic_parquet_codec;
  bool fail_on_host_staging_refusal  = false;
  uint64_t gpu_task_oom              = 0;
  uint64_t gpu_task_launch_error     = 0;
  uint64_t gpu_task_retry_limit      = 100;
  uint64_t gpu_task_retry_backoff_ms = 50;
  std::optional<bool> override_read_only;
  bool transaction_mismatch    = false;
  bool interrupt_before_replay = false;
  bool non_rollbackable_state  = false;
};

struct column_requirements {
  duckdb::vector<duckdb::ColumnIndex> column_ids;
  duckdb::vector<duckdb::idx_t> projection_ids;
  bool requires_row_id = false;
  duckdb::vector<duckdb::column_t> virtual_columns;
};
struct predicate_contract {
  std::string static_filter_fingerprint;
  std::string pushdown_mode;
};
struct bound_table_scan {
  std::shared_ptr<physical_profile_table> profiles;
  bool host_export_available = true;
  uint64_t scan_node_id      = 0;
  duckdb::idx_t table_index  = duckdb::DConstants::INVALID_INDEX;
  std::shared_ptr<bound_read_view const> view;
  duckdb::vector<duckdb::LogicalType> output_types;
  column_requirements columns;
  predicate_contract predicates;
  materializer_contract_identity materializer;
  scan_contract_id contract_id = 0;
};
struct split_materializer_certificate {
  scan_contract_id contract_id = 0;
  uint64_t split_id            = 0;
  std::string input_identity;
  profile_id profile = 0;
  validation_set validation;
  std::optional<key_held_witness> key_held;
};
// One immutable approval per file, shared by all emitted slices. Only the
// retained row groups were checked; pruning must not authorize another group.
struct parquet_input_approval {
  std::size_t footer_bytes = 0;
  std::vector<std::size_t> row_groups;
  std::shared_ptr<cucascade::io::io_object_metadata const> metadata_owner;
  std::string object_identity;
};
struct split_dependencies {
  std::shared_ptr<cudf::io::parquet::FileMetaData const> footer;
  std::shared_ptr<cucascade::io::datasource> datasource;
  std::optional<uint64_t> checkpoint_iteration;
  std::shared_ptr<physical_profile_table> profiles;
  std::shared_ptr<parquet_input_approval const> parquet_approval;
  std::shared_ptr<prepared_visibility const> visibility;
};
enum class certificate_evidence_scope : uint8_t { none, binding_correspondence };
struct eligibility_certificate {
  scan_contract_id contract_id              = 0;
  eligibility_verdict verdict               = eligibility_verdict::not_evaluated;
  certificate_evidence_scope evidence_scope = certificate_evidence_scope::none;
  std::string cpu_gpu_view_identity;
  std::string correspondence;
  evidence_depth depth = evidence_depth::path;
  materializer_contract_identity materializer;
  verdict_reason reason = verdict_reason::none;
  std::string reason_text;
  std::optional<uint64_t> storage_version;
  certification_cost cost;
  later_check_set later_checks;
  leaf_set semantic_columns;
};

scan_contract_id allocate_scan_contract(
  transparent::read_view_registry&,
  std::optional<uint64_t> window_id,
  uint64_t finalize_generation,
  uint64_t scan_node_id,
  std::shared_ptr<bound_read_view const>,
  column_requirements,
  predicate_contract,
  materializer_contract_identity,
  duckdb::vector<duckdb::LogicalType> output_types = {},
  duckdb::idx_t table_index                        = duckdb::DConstants::INVALID_INDEX);
bound_table_scan const& contract_of(transparent::read_view_registry const&, scan_contract_id);
// On-demand diagnostic of evidence already attached to a split. Never fetches metadata.
std::string format_split_certificates_for_dump(scan_info const& split);
void validate_split_for_gpu(scan_contract_id expected,
                            later_check_set const& required,
                            std::optional<key_held_witness> const& expected_key,
                            scan_info const& split);
void admit_resident_batch(scan_contract_id expected, pin_validation const&, uint64_t query_token);
}  // namespace sirius::op::scan
