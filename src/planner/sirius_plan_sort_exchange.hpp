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

#include "duckdb/common/unique_ptr.hpp"
#include "op/merge/merge_config.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "sirius_config.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace sirius::planner {

/// Sizing and cut options of the distributed sort built by `build_sort_exchange`.
///
/// Not an aggregate and not default constructible: whether equal keys may be split has no
/// default, so every construction states it.
struct sort_exchange_options {
  /// Default sizing with every sort key used for boundaries, and the given split policy.
  explicit sort_exchange_options(op::split_equal_keys split) : split_equal_keys(split) {}

  /// Bytes SORT_SAMPLE accumulates before it computes the range boundaries.
  uint64_t sort_sample_bytes = config::DEFAULT_SORT_SAMPLE_BYTES;
  /// Target bytes per range. 0 sizes ranges from `max_partition_memory_fraction`.
  uint64_t max_partition_bytes = 0;
  /// Fraction of available GPU memory per range when `max_partition_bytes` is 0.
  double max_partition_memory_fraction = config::DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION;
  /// Number of leading sort keys the range boundaries are sampled and compared on. Unset means
  /// all keys. A count below the number of sort keys requires `split_equal_keys::no`.
  std::optional<std::size_t> boundary_key_count;
  /// Whether rows equal to a range boundary may be split across ranges, independent of
  /// `boundary_key_count`.
  ///
  /// - yes, for a plain ORDER BY: rows equal to a boundary on every sort key may land in
  ///   either adjacent range, which balances a run of equal keys larger than one range.
  /// - no, for a sort that assembles window partitions: rows equal on the boundary keys
  ///   always land in the same range, also when every sort key is a boundary key.
  op::split_equal_keys split_equal_keys;
  /// How MERGE_SORT merges a range. The default merges every range in one step and publishes
  /// it as one batch; the windowed route publishes a range in several chunks, so a chain whose
  /// consumer needs each range whole must keep `one_shot`.
  op::merge::merge_settings merge{.mode = sort_merge_mode::one_shot};
  /// The GPU memory and task concurrency the windows of a windowed merge are sized from. Empty
  /// lets MERGE_SORT take them from the GPU memory space that holds most of a range.
  op::sirius_physical_merge_sort::device_budget_provider device_budget;
  /// The limits of one sorted run when ORDER_BY sorts several input batches together
  /// (`op::make_sort_run_limits`). Empty keeps the local sort per batch, one run per input
  /// batch. With limits the local sort still stays per batch when `sort_runs_coalescible` says
  /// the schema or the sort keys do not allow it.
  std::optional<op::sort_run_limits> run_limits;
  /// Whether runs are also coalesced when a sort key is a string. Large runs of string keys pay
  /// only with the encoded key sort: cuDF's comparison sort gets slower per row as a run grows.
  bool coalesce_string_keys = false;
  /// Whether SORT_SAMPLE derives the target range size from the GPU's memory limit and from the
  /// route `merge` gives the ranges (`op::choose_sort_ranges`). false: `max_partition_bytes`, or
  /// `max_partition_memory_fraction` of the GPU memory free when the boundaries are chosen.
  bool auto_range_sizing = false;
  /// Bytes of sorted runs waiting in SORT_SAMPLE's port at which the pipeline that sorts them is
  /// given no further task. 0 never holds it back.
  std::size_t input_backlog_bytes = 0;

  /// The sizing, the sort_merge_* settings and `coalesce_string_keys` as configured in
  /// @p params, with every sort key used for boundaries. `run_limits`, `auto_range_sizing` and
  /// `input_backlog_bytes` keep their defaults: the caller that wants them sets them.
  static sort_exchange_options from(operator_params const& params, op::split_equal_keys split);
};

/**
 * @brief Whether an ORDER_BY over @p input_types may sort several input batches as one run.
 *
 * Only fixed-width and string columns are concatenated, so a nested column keeps the sort per
 * batch. So does a sort key that is not a plain column, and a string sort key unless
 * @p coalesce_string_keys is set.
 */
[[nodiscard]] bool sort_runs_coalescible(op::sirius_physical_order const& order,
                                         duckdb::vector<logical_type> const& input_types,
                                         bool coalesce_string_keys);

/**
 * @brief Build the distributed sort
 * `MERGE_SORT → SORT_PARTITION → SORT_SAMPLE → SORT_KEY_SAMPLE → ORDER_BY`.
 *
 * ORDER_BY sorts each batch locally, SORT_KEY_SAMPLE keeps evenly spaced key rows of every sorted
 * batch, SORT_SAMPLE picks range boundaries from those key rows, SORT_PARTITION cuts every batch
 * at those boundaries, and MERGE_SORT merges each range after a FULL barrier, by the route
 * `options.merge` allows. SORT_KEY_SAMPLE is a
 * sink, so ORDER_BY and SORT_KEY_SAMPLE run in one pipeline; SORT_SAMPLE is not a sink, so it runs
 * inside the SORT_PARTITION pipeline.
 *
 * With `options.run_limits`, and a schema and keys that allow it, ORDER_BY sorts groups of input
 * batches as one run each. Its input is then ended by a PASSTHROUGH_SINK,
 * `… → ORDER_BY → PASSTHROUGH_SINK → input`, so ORDER_BY starts the pipeline it shares with
 * SORT_KEY_SAMPLE and reads its producer's batches from a port, which is what lets one sort task
 * claim several of them.
 *
 * @p order is modified: its projections and types become the identity over its input so every
 * column reaches SORT_SAMPLE and SORT_PARTITION. A non-identity projection it held is applied by
 * MERGE_SORT instead.
 *
 * @param order The local sort. It must already hold its input as its only child.
 * @param options Range sizing and the boundary key prefix.
 * @return The MERGE_SORT at the root of the chain.
 * @throws std::invalid_argument if @p order has no child, if `options.boundary_key_count` is 0
 * or larger than the number of sort keys, or if it is smaller than that while
 * `options.split_equal_keys` is `yes`.
 */
duckdb::unique_ptr<op::sirius_physical_operator> build_sort_exchange(
  duckdb::unique_ptr<op::sirius_physical_order> order, sort_exchange_options const& options);

}  // namespace sirius::planner
