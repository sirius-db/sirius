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
#include <data/batch_properties.hpp>
#include <op/scan/dynamic_filter_merge.hpp>
#include <op/scan/gpu_ingestible.hpp>
#include <op/scan/scan_admission_hint.hpp>
#include <op/scan/table_scan/scan_contract.hpp>
#include <op/sirius_physical_operator.hpp>
#include <op/sirius_physical_operator_type.hpp>

// cudf
#include <cudf/types.hpp>

// standard library
#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace cudf {
class column;
class table;
}  // namespace cudf
namespace sirius::planner {
struct key_range_split;
struct scan_key_order;
struct scan_column_bounds;
}  // namespace sirius::planner

namespace sirius::scan_manager {
class split_connector;
class sirius_scan_manager;
}  // namespace sirius::scan_manager
namespace sirius::transparent {
class read_view_registry;
}

namespace duckdb {
class SiriusContext;
}  // namespace duckdb

namespace sirius::op::scan {
class scan_operator_input;
namespace detail {
struct read_retirement_test_hooks;
}  // namespace detail

//===----------------------------------------------------------------------===//
// sirius_gpu_scan_operator
//===----------------------------------------------------------------------===//
/**
 * @brief Maps a scan's output ordinals to the decoder slots of @p ingestible, for the
 * `dynamic_filter_consumer` the scan shares with its endpoint
 *
 * Decoder slots match output ordinals only when the output assembly of @p ingestible leads with at
 * least @p output_width decoded columns. Otherwise the map is empty, and decodes attach no
 * membership probes.
 */
[[nodiscard]] std::vector<binding> scan_decode_bindings(gpu_ingestible const& ingestible,
                                                        std::size_t output_width);

/**
 * @brief Unified GPU scan source operator.
 *
 * Replaces the per-format @c sirius_gpu_parquet_scan_operator and
 * @c sirius_gpu_duckdb_native_scan_operator. The operator carries no
 * format-specific code: it pulls @c op::operator_data splits from its
 * bound @c split_connector, delegates per-split materialize/post-process
 * work to an installed @c gpu_ingestible, and wraps the result for the
 * downstream pipeline.
 *
 * Lifecycle:
 * 1. The plan generator creates the ingestible and the scan operator.
 * 2. prepare_for_query checks whether a pinned entry can serve the scan.
 * 3. A cache miss uses split_provider. A cache hit uses cached_databatch_provider.
 * 4. Both providers send inputs through the operator's split connector.
 * 5. execute() takes a split's table by transfer when prepare_for_processing converted it for
 *    this query; otherwise it runs the split through materialize_table, offers a borrowed
 *    resident batch to the cached dynamic-filter checkpoint, and gives rows the checkpoint did not
 *    select to post_filter_and_project unless they are already row-filtered and projected.
 *
 * The operator retains the ingestible created by the plan generator.
 */
class sirius_gpu_scan_operator : public sirius_physical_operator {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  static constexpr SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::GPU_SCAN;

  /**
   * @brief Constructs a GPU scan source
   *
   * @throw std::invalid_argument if contract_id is zero
   * @throw sirius::internal_exception if an output type has no native cuDF carrier
   *
   * @param types                  Output column types in plan order.
   * @param estimated_cardinality  Planner-estimated row count.
   * @param ingestible             Per-table source built by the plan generator.
   * @param contract_id            Nonzero identity required for fresh-split validation.
   * @param compressed_materialization_observer  Context providing events for
   *                               narrowing observability; may be null.
   * @param read_views             Registry owning the bound scan contract; may be null
   *                               when bound contract lookup is not needed.
   * @param consumer               Shared with the immediate sirius_physical_dynamic_filter endpoint
   * and created with `scan_decode_bindings` over @p ingestible; null when no endpoint is planned.
   */
  sirius_gpu_scan_operator(duckdb::vector<sirius::logical_type> types,
                           duckdb::idx_t estimated_cardinality,
                           std::shared_ptr<gpu_ingestible> ingestible,
                           scan_contract_id contract_id,
                           duckdb::SiriusContext* compressed_materialization_observer  = nullptr,
                           std::shared_ptr<transparent::read_view_registry> read_views = nullptr,
                           std::shared_ptr<dynamic_filter_consumer> consumer           = nullptr);

  ~sirius_gpu_scan_operator() override;

  /**
   * @brief The consumer shared with the immediate sirius_physical_dynamic_filter endpoint
   *
   * It names the endpoint in the scan's receipts whether or not the decode may use it (see
   * decode_consumer()).
   */
  [[nodiscard]] std::shared_ptr<dynamic_filter_consumer> const& consumer() const noexcept
  {
    return _dynamic_filter_consumer;
  }

  /**
   * @brief The consumer for decode-time membership attachment, or null when the decode may not
   * remove rows
   *
   * Null while a late-materialization deferral is installed on this scan: a deferral addresses
   * whole pinned chunks, and the decode cannot report which rows survive it. Such a scan's rows are
   * filtered by the cached dynamic-filter checkpoint, which reports the survivors' positions, or
   * else by the endpoint after substitution. Valid once `sirius_scan_manager::prepare_for_query`
   * has installed the query's deferrals.
   */
  [[nodiscard]] std::shared_ptr<dynamic_filter_consumer> decode_consumer() const noexcept
  {
    return deferred_output().empty() ? _dynamic_filter_consumer : nullptr;
  }

  /**
   * @brief Whether this scan's borrowed resident splits can reach the cached dynamic-filter
   * checkpoint
   *
   * True when consumer() exists with `consumer_config::cached_placement` enabled and the ingestible
   * can describe a cached view (`gpu_ingestible::can_serve_cached_view`). Unlike
   * decode_consumer(), a late materialization deferral does not change the decision.
   * get_next_task_input_data() stamps it on every split as
   * `scan_operator_input::cached_view_possible`.
   */
  [[nodiscard]] bool cached_view_possible() const noexcept;

  /// Hands the scan's compressed resident batches to the Meld unit above it as they are, to be
  /// decoded where the unit reads them, wherever passes_compressed_batches() allows.
  void pass_compressed_batches() noexcept { _passes_compressed_batches = true; }

  /**
   * @brief Whether a compressed resident batch leaves this scan as it is
   *
   * Only for a Meld unit, and only where the scan has nothing to do to the batch: no filter of its
   * own or from a join, no deferral, no carriers of its own, and output columns that are the ones
   * it materializes, in order.
   */
  [[nodiscard]] bool passes_compressed_batches() const;

  /// The order of @p input's rows at this scan's output, from the pin-time order the provider
  /// served (enable_batch_properties); null when it does not map onto the output columns.
  [[nodiscard]] data::batch_properties_ptr output_ordering(scan_operator_input const& input) const;

  /// The order of @p output on `key_order`'s column when the batch is sorted on it, with its exact
  /// bounds (enable_batch_properties); null otherwise. Synchronizes @p stream.
  [[nodiscard]] data::batch_properties_ptr checked_key_ordering(cudf::table_view const& output,
                                                                ::cuda::stream_ref stream) const;
  /// @p properties with the bounds of `column_bounds` on each column of @p output they hold for.
  [[nodiscard]] data::batch_properties_ptr with_file_bounds(data::batch_properties_ptr properties,
                                                            cudf::table_view const& output) const;

  // -----------------------------
  // Source interface
  // -----------------------------
  bool is_source() const override { return true; }

  std::optional<task_creation_hint> get_next_task_hint() override;
  [[nodiscard]] bool all_ports_empty() override;
  std::unique_ptr<op::operator_data> get_next_task_input_data() override;

  // -----------------------------
  // Execution
  // -----------------------------
  /**
   * @brief Produce a data batch for one split.
   *
   * The input is a @c scan_operator_input holding either scan metadata (fresh read) or a resident
   * batch (pinned-cache hit). A resident table that prepare_for_processing converted for this query
   * is transferred to the output without filtering. Otherwise the split goes through
   * @c gpu_ingestible::materialize_table; a split that
   * `scan_operator_input::cached_checkpoint_possible` admits is then offered to the cached
   * dynamic-filter checkpoint, and @c post_filter_and_project runs on rows the checkpoint did not
   * select unless materialize returned @c filter_state::ROW_FILTERED_AND_PROJECTED.
   *
   * Throws on any other operator_data type (programmer error: the connector
   * carries only @c scan_operator_input).
   */
  std::unique_ptr<op::operator_data> execute(const op::operator_data& input_data,
                                             ::cuda::stream_ref stream) override;

  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const op::input_stats& stats) const override;

  /**
   * @brief Estimate the peak required by a resident scan carrier conversion.
   *
   * The conversion destination coexists with the resident split's working set. Uses the exact
   * destination size when the scan manager supplied one, otherwise the conservative maximum
   * numeric-carrier expansion.
   *
   * @pre @p stats describes a resident scan input with @c needs_carrier_conversion set.
   */
  [[nodiscard]] static std::size_t resident_carrier_conversion_peak_memory_estimate(
    const op::input_stats& stats) noexcept;

  /// Whole-query sum of `scan_info::estimated_bytes()` for all pushed splits, in scan-task
  /// `input_basis` units.
  /// Returns nullopt until discovery closes or if any split lacks an a-priori estimate.
  [[nodiscard]] std::optional<std::size_t> total_source_input_bytes() const override;

  /// @ref pipeline::project_source_output_bytes: planner cardinality times measured post-filter
  /// bytes/row, floored at emitted bytes. Returns nullopt before measurement; used unscaled.
  [[nodiscard]] std::optional<std::size_t> total_source_output_bytes() const override;

  /**
   * @brief Returns the complete carrier schema used to normalize scan output
   *
   * Selects the explicit physical schema when present and the native cuDF schema otherwise.
   * `execute()` uses these targets when normalization is required, while
   * `sirius_scan_manager::prepare_for_query()` uses them to account for resident conversions.
   *
   * @return One carrier target per logical output column, in output order
   */
  [[nodiscard]] std::vector<cudf::data_type> const& normalization_targets() const noexcept
  {
    return has_physical_overrides() ? get_physical_types() : _native_physical_types;
  }

  [[nodiscard]] gpu_ingestible& get_ingestible() const;

  /// Plan-time admission facts (unfiltered row count, known column widths); see
  /// scan_admission_hint. Set once by the plan generator, read by GPU admission before any
  /// pipeline exists. Absent fields fall back to the planner estimate.
  void set_admission_hint(scan_admission_hint hint) { _admission_hint = std::move(hint); }
  [[nodiscard]] scan_admission_hint const& admission_hint() const noexcept
  {
    return _admission_hint;
  }

  [[nodiscard]] bound_table_scan const& scan_contract() const;
  /// Distributed: the key-range split this scan reads its share of (planner/key_range_split.hpp).
  std::shared_ptr<sirius::planner::key_range_split const> key_range;
  /// Parquet: the key column each batch is checked ascending on and, when it is, stamped with
  /// (enable_batch_properties; planner/parquet_scan_stats.hpp).
  std::shared_ptr<sirius::planner::scan_key_order const> key_order;
  /// Bounds on its output columns from the files\' statistics (enable_batch_properties).
  std::shared_ptr<sirius::planner::scan_column_bounds const> column_bounds;

  [[nodiscard]] scan_contract_id contract_id() const noexcept { return _contract_id; }
  [[nodiscard]] std::shared_ptr<transparent::read_view_registry> const& read_views() const noexcept
  {
    return _read_views;
  }

  void set_query_validation(uint64_t token, std::optional<key_held_witness> key)
  {
    _query_token  = token;
    _expected_key = std::move(key);
  }
  [[nodiscard]] uint64_t query_token() const noexcept { return _query_token; }
  [[nodiscard]] duckdb::SiriusContext* certificate_observer() const noexcept
  {
    return _compressed_materialization_observer;
  }
  // @p admit_resident performs the full resident witness check. The dequeue boundary uses it
  // before prepare_for_processing; execute only rechecks the query/contract freshness because the
  // immutable resident witness was already admitted for this input.
  std::optional<split_validation> validate_input(scan_operator_input const& input,
                                                 bool admit_resident) const;

  scan_manager::split_connector& get_split_connector();

  /// Shared handle to the connector, for components (e.g. the memory
  /// prefetcher) that must outlive-safely reference it from a background
  /// thread.
  [[nodiscard]] std::shared_ptr<scan_manager::split_connector> get_shared_split_connector() const
  {
    return _split_connector;
  }

 private:
  uint64_t _query_token = 0;
  std::optional<key_held_witness> _expected_key;
  std::shared_ptr<gpu_ingestible> _ingestible;
  scan_admission_hint _admission_hint;
  std::shared_ptr<transparent::read_view_registry> _read_views;
  scan_contract_id _contract_id = 0;
  std::shared_ptr<scan_manager::split_connector> _split_connector;
  /// Latch for "compacting during decode does not pay off", shared with every
  /// split this operator hands out (see
  /// scan_operator_input::pushdown_selection_unprofitable).
  /// Per-operator so another query's scan of the same pinned entry decides
  /// fresh.
  std::shared_ptr<std::atomic<bool>> _decode_selection_unprofitable =
    std::make_shared<std::atomic<bool>>(false);
  std::shared_ptr<dynamic_filter_consumer> _dynamic_filter_consumer;
  bool _passes_compressed_batches = false;
  /// Non-owning observer. The registered-state shared_ptr owns the context for
  /// at least as long as the query plan; unit-test operators may leave it null.
  duckdb::SiriusContext* _compressed_materialization_observer;
  /// Native cuDF carrier for each logical output column, in output order.
  std::vector<cudf::data_type> _native_physical_types;
  /// Post-filter totals, locked together to provide a consistent bytes/row sample.
  mutable std::mutex _emitted_mutex;
  std::size_t _emitted_bytes{0};
  std::size_t _emitted_rows{0};
};

namespace detail {
/**
 * @brief Borrows the output assembly owners of `sirius_gpu_scan_operator::execute` that
 * `read_retirement_test_hooks` retained after a physically completed injected failure
 *
 * The hooks must outlive these pointers.
 */
struct retained_scan_assembly_storage {
  cudf::table const* output;
  cudf::column const* positions;
};

/// Test access to the scan output assembly that `read_retirement_test_hooks` retained
struct scan_operator_test_access {
  /// Empty when @p hooks retained nothing or a state other than a scan output assembly
  [[nodiscard]] static std::optional<retained_scan_assembly_storage> retained_assembly(
    read_retirement_test_hooks const& hooks) noexcept;
};
}  // namespace detail

}  // namespace sirius::op::scan
