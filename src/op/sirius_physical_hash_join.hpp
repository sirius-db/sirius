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

#include "cudf/cudf_utils.hpp"
#include "cudf/join/distinct_hash_join.hpp"
#include "cudf/join/filtered_join.hpp"
#include "duckdb/common/value_operations/value_operations.hpp"
#include "duckdb/execution/join_hashtable.hpp"
#include "duckdb/execution/operator/join/perfect_hash_join_executor.hpp"
#include "duckdb/execution/operator/join/physical_comparison_join.hpp"
#include "duckdb/execution/operator/join/physical_join.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/planner/operator/logical_join.hpp"
#include "expression/ast/node.hpp"  // complete sirius::ast::node for join_condition's destructor
#include "expression/join_condition.hpp"
#include "op/dynamic_filter/dynamic_filter_publish_plan.hpp"
#include "op/dynamic_filter/dynamic_filter_publisher.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "op/join/match_tracker.hpp"
#include "op/join_cross_schedule.hpp"
#include "op/partition/partition_sizing.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "pin_snapshot_identity.hpp"
#include "sirius_config.hpp"

#include <cudf/join/hash_join.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_uvector.hpp>

#include <cucascade/memory/memory_space.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sirius {

namespace meld {
class meld_unit;
struct meld_join_table;
}  // namespace meld

namespace pipeline {
class sirius_pipeline;
class sirius_meta_pipeline;
}  // namespace pipeline

namespace op {

class sirius_dynamic_filter_set;

// STANDARD uses cudf APIs where the build and probe is a single operation.
// BUILD_PROBE builds the hash table in one step and then probes it in a separate step, which allows
// for better pipelining with other operators, and allows reusing the hash table. MIXED_JOIN uses
// cudf's mixed_join API for joins with both equality and inequality conditions.
enum class HASH_JOIN_MODE { STANDARD, BUILD_PROBE, MIXED_JOIN };
enum class BUILD_HASH_TABLE_STATE { NOT_BUILT, SCHEDULING, SCHEDULED, BUILT, DESTROYED };

//===----------------------------------------------------------------------===//
// BUILD_PROBE scheduling helpers - BUILD_PROBE keeps one hash table per partition.
//===----------------------------------------------------------------------===//

/// The action the BUILD_PROBE state machine should take next.
enum class build_probe_action {
  schedule_build,  ///< Build the hash table for `partition` (and probe its first batch).
  schedule_probe,  ///< Probe an already-built `partition` with its next probe batch.
  wait_for_build,  ///< No schedulable work; a partition is still awaiting its build batch.
  wait_for_probe,  ///< No schedulable work; awaiting probe batches (or the op is draining).
  none             ///< No partitions exist / all are destroyed.
};

/// A single partition's observable state for the scheduling decision.
struct build_probe_slot_view {
  BUILD_HASH_TABLE_STATE state = BUILD_HASH_TABLE_STATE::NOT_BUILT;
  bool has_build_batch         = false;  ///< The build repo holds this partition's build batch.
  bool has_probe_batch         = false;  ///< The probe repo holds >=1 batch for this partition.
};

struct build_probe_decision {
  build_probe_action action = build_probe_action::none;
  // Set only for schedule_build / schedule_probe — the partition to act on. nullopt for
  // wait_for_build / wait_for_probe / none, which name no partition (the caller waits on the port's
  // single upstream producer, shared by every partition).
  std::optional<std::size_t> partition;
};

/// Decide the next BUILD_PROBE action from a per-partition snapshot. Prefers scheduling a build for
/// the first NOT_BUILT partition that has both its build and a probe batch, then probing the first
/// BUILT partition with probe data; otherwise reports whether it is waiting on build or probe
/// input, or (once @p probe_finished is true and nothing else is outstanding) that the operator is
/// complete. A slot only counts as "waiting on probe" while the probe side could still deliver more
/// data for it -- once probe_finished, a NOT_BUILT build-only orphan or a BUILT-and-drained slot
/// has nothing left to do, whether or not it has been torn down yet (teardown is a resource-release
/// side effect, not a precondition for completion).
[[nodiscard]] build_probe_decision select_build_probe_action(
  std::vector<build_probe_slot_view> const& slots, bool probe_finished);

/// Kept-build (RIGHT_SEMI / RIGHT_ANTI streaming) counterpart of select_build_probe_action. Builds
/// and probes like BUILD_PROBE, but a slot's output is decided only after its whole probe stream,
/// by the task the join's match_tracker makes ready (see close_drained_kept_builds). So a slot
/// stays in flight until that task has destroyed it, also once the probe pipeline has finished.
[[nodiscard]] build_probe_decision select_kept_build_action(
  std::vector<build_probe_slot_view> const& slots);

/// Pure decision for how a PARTITION operator should partition its input for a hash join, folding
/// the natural-count, broadcast-candidacy, and BUILD_PROBE-eligibility logic into one place.
///
/// Only the build side drives broadcast / build-probe, so when `is_build_side` is false (right-
/// family joins are probe-driven) the result is the plain STANDARD-mode natural count.
///
/// MARK joins partition like SEMI joins. A null-propagating MARK's global build facts (any NULL
/// key, any row) are observed while the build is hash-partitioned, before any probe task runs; see
/// sirius_physical_hash_join::observe_partitioned_build_batch. A correlated MARK needs none: see
/// sirius_physical_hash_join::prepared_keys.
///
/// BUILD_PROBE requires measured rows, a full build within cudf::size_type's row limit, and a
/// build-side CONCAT. Two independent bounds charge each GPU for the estimated cuco table (rows x
/// config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW) and decoded resident payload. Broadcast charges
/// the full build; hash partitioning charges rounded-up averages, which do not bound hash skew.
/// Missing rows disable BUILD_PROBE including MARK joins. Right-family, mixed,
/// and full-outer joins remain STANDARD because streaming would over-emit build rows, except a
/// build-driven RIGHT join when `right_may_stream`: it tracks which build rows matched and emits
/// the rest once per partition, so it is never broadcast. Left STANDARD, it keeps each build
/// partition within cudf::size_type's row limit on average, as a kept build does: a join that
/// counts its build matches folds each build partition whole.
///
/// Broadcast candidacy: a build is replicate-worthy when it is below the small-table threshold, OR
/// when it is below `max_broadcast_join_size` AND the probe side is large relative to the build
/// (`estimated_probe_to_build_ratio >= num_gpus * 1.25`) — replicating a medium build avoids
/// shuffling a much larger probe across GPUs.
///
/// `num_gpus` is `active_gpu_ids.size()` (1 when empty). Placement: a broadcast join puts one
/// partition on each GPU; a single-partition BUILD_PROBE join goes to
/// `select_gpu_subset(active_gpu_ids, 1, single_partition_rotation)`, so several small joins in one
/// query spread across GPUs; a single STANDARD partition is unpinned, and multiple partitions
/// use `round_robin` over `active_gpu_ids`. An empty
/// `active_gpu_ids` yields unpinned placements.
///
/// A kept-build join (@p kept_build_streaming) streams its probe, which only BUILD_PROBE does, so
/// it always takes BUILD_PROBE, never broadcast (a replica would see only its GPU's probe rows),
/// and uses the natural partition count when the build exceeds either BUILD_PROBE budget.
///
/// A correlated MARK slot (@p correlated_mark, see sirius_physical_hash_join::mark_is_correlated)
/// can hold three tables over its build rows: the primary filter, the filter over the groups with
/// a NULL IN key, and the filter over every group that the first probe with a NULL IN key builds.
/// It also copies the correlation keys of the NULL-IN-key rows, at most the whole build. The
/// BUILD_PROBE bounds charge three tables per row and the build twice.
[[nodiscard]] partition_strategy compute_hash_join_partition_strategy(
  uint64_t total_bytes,
  std::optional<uint64_t> total_rows,
  bool is_build_side,
  bool build_foldable,
  std::vector<int> const& active_gpu_ids,
  std::size_t single_partition_rotation,
  uint64_t hash_partition_bytes,
  uint64_t max_build_hash_table_bytes,
  uint64_t max_build_probe_resident_bytes,
  uint64_t max_broadcast_join_size,
  duckdb::JoinType join_type,
  HASH_JOIN_MODE join_mode,
  double estimated_probe_to_build_ratio,
  std::optional<uint64_t> resident_bytes = std::nullopt,
  bool kept_build_streaming              = false,
  bool correlated_mark                   = false,
  bool right_may_stream                  = false);

/**
 * @brief Select never-probed build slots that can be reclaimed after the probe producer closes.
 */
[[nodiscard]] std::vector<std::size_t> build_probe_slots_to_reclaim(
  std::vector<build_probe_slot_view> const& slots, bool probe_finished);

/// Per-group NULL facts of one build of a correlated MARK join (see
/// sirius_physical_hash_join::mark_is_correlated): a BUILD_PROBE slot's, or a STANDARD task's.
/// The build's key columns must outlive it.
struct correlated_mark_build {
  /// The build's correlation key columns.
  cudf::table_view group_keys;
  /// Correlation keys of the build rows whose IN key is NULL, and the filter over them; null when
  /// no IN key is NULL.
  std::unique_ptr<cudf::table> null_in_key_group_keys;
  std::unique_ptr<cudf::filtered_join> null_in_key_groups;
  /// The filter over every group, built by the first probe batch with a NULL IN key. Guarded by
  /// groups_mutex.
  std::unique_ptr<cudf::filtered_join> groups;
  std::mutex groups_mutex;
  /// The GPU space that allocates the filters, and that `groups` is leased from, when a slot keeps
  /// this build across tasks (see memory/held_gpu_memory.hpp); null for a STANDARD task's build,
  /// which its task owns.
  cucascade::memory::memory_space* kept_space = nullptr;
};

/// Task input of an INNER or LEFT hash join over the probe rows [probe_begin, probe_end) of its
/// probe batch. A probe batch whose matches exceed one range is joined in several
/// such tasks; see sirius_physical_hash_join::next_probe_range_task.
class hash_join_probe_range_data : public partitioned_operator_data {
 public:
  hash_join_probe_range_data(std::vector<std::shared_ptr<::cucascade::data_batch>> data_batches,
                             std::size_t partition_idx,
                             partition_placement const& placement,
                             cudf::size_type probe_begin,
                             cudf::size_type probe_end)
    : partitioned_operator_data(std::move(data_batches), partition_idx, placement),
      probe_begin(probe_begin),
      probe_end(probe_end)
  {
  }

  hash_join_probe_range_data(std::vector<std::shared_ptr<::cucascade::data_batch>> data_batches,
                             cudf::size_type probe_begin,
                             cudf::size_type probe_end)
    : partitioned_operator_data(std::move(data_batches)),
      probe_begin(probe_begin),
      probe_end(probe_end)
  {
  }

  //! Keeps the probe range; see `pipelineable_operator_data::with_batches_preserving_rows`.
  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const override;

  cudf::size_type probe_begin;
  cudf::size_type probe_end;
};

/// What a task of a hash join that records matches does (see
/// sirius_physical_hash_join::records_matches).
enum class match_task_kind : std::uint8_t {
  /// Joins one build batch with one or more probe batches, returns the matched rows the join
  /// outputs, and records which rows of each preserved side matched.
  pair,
  /// Returns the rows of one batch of a preserved side that no batch of the other side matched.
  last_step,
};

/// Task input of a hash join that records matches: for a pair task, its probe batches followed
/// by the build batch they are joined with; for a last step, the recorded batch alone.
class hash_join_match_task_data : public partitioned_operator_data {
 public:
  /// @param side The side of the batch a last-step task carries; unused by a pair task.
  hash_join_match_task_data(std::vector<std::shared_ptr<::cucascade::data_batch>> batches,
                            std::size_t partition_idx,
                            partition_placement const& placement,
                            match_task_kind kind,
                            join::join_side side = join::join_side::probe)
    : partitioned_operator_data(std::move(batches), partition_idx, placement),
      kind(kind),
      side(side)
  {
  }

  //! Keeps the kind and side; see `pipelineable_operator_data::with_batches_preserving_rows`.
  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const override;

  match_task_kind kind;
  join::join_side side;

 private:
  //! A replacement, which takes its partition from the task input it replaces.
  hash_join_match_task_data(std::vector<std::shared_ptr<::cucascade::data_batch>> batches,
                            match_task_kind kind,
                            join::join_side side)
    : partitioned_operator_data(std::move(batches)), kind(kind), side(side)
  {
  }
};

class sirius_physical_hash_join : public sirius_physical_partition_consumer_operator {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  static constexpr const SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::HASH_JOIN;

  struct join_projection_columns {
    std::vector<cudf::size_type> col_idxs;
    duckdb::vector<sirius::logical_type> col_types;
  };

 public:
  sirius_physical_hash_join(
    duckdb::LogicalOperator& op,
    duckdb::unique_ptr<sirius_physical_operator> left,
    duckdb::unique_ptr<sirius_physical_operator> right,
    duckdb::vector<sirius::join_condition> cond,
    duckdb::JoinType join_type,
    const duckdb::vector<std::size_t>& left_projection_map,
    const duckdb::vector<std::size_t>& right_projection_map,
    duckdb::vector<sirius::logical_type> delim_types,
    std::size_t estimated_cardinality,
    uint64_t max_build_hash_table_bytes             = config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES,
    dynamic_filter_publish_plan dynamic_filter_plan = {},
    uint64_t hash_partition_bytes                   = config::DEFAULT_HASH_PARTITION_BYTES,
    uint64_t max_broadcast_join_size                = config::DEFAULT_MAX_BROADCAST_JOIN_SIZE,
    dynamic_filter_stats* dynamic_filter_stats_sink = {});

  duckdb::vector<sirius::join_condition> conditions;
  //! The types of the join keys
  duckdb::vector<sirius::logical_type> condition_types;
  //! The type of the join
  duckdb::JoinType join_type;

  //! The indices/types of the payload columns
  join_projection_columns payload_columns;
  //! The indices/types of the lhs columns that need to be output
  join_projection_columns lhs_output_columns;
  //! The indices/types of the rhs columns that need to be output
  join_projection_columns rhs_output_columns;

  //! DuckDB's `mark_types` of a MARK join; empty for other join types
  duckdb::vector<sirius::logical_type> delim_types;

  /// When set, answers the rows in place of this join and the filters and projections it absorbed
  /// above it, from each pair of probe and build batches (see meld::place_meld_units). Run
  /// BUILD_PROBE, it builds its table once per partition.
  std::shared_ptr<meld::meld_unit const> meld;

  //! A pin proves uniqueness only for its own snapshot. A proof through a join may rely on
  //! more than one scan, and several snapshots may qualify for each scan.
  struct build_key_pin {
    duckdb::idx_t table_index;
    std::vector<std::weak_ptr<pin_snapshot_identity const>> snapshots;
  };
  std::vector<build_key_pin> unique_build_pins;

  //! Unconditional proofs are active at plan time. Pin proofs start inactive and are checked
  //! at every query preparation, before any join task can use the distinct hash table.
  using scan_pins = std::unordered_map<duckdb::idx_t, std::shared_ptr<pin_snapshot_identity const>>;
  void confirm_unique_build_keys(scan_pins const& serving);
  bool unique_build_keys = false;

  mutable bool unique_probe_keys = false;

  //! When the planner could not *prove* build-key uniqueness, test it at runtime instead (one hash
  //! pass over the build keys) and, if the keys are in fact distinct, take the single-pass
  //! cudf::distinct_hash_join path rather than the general two-pass multiset path. Proving
  //! uniqueness statically needs a declared PRIMARY KEY on a catalog table. Set from
  //! operator_params at planning time.
  bool runtime_distinct_build_probe = config::DEFAULT_ENABLE_RUNTIME_DISTINCT_BUILD_PROBE;

  //! Row-count ratio gate for switching STANDARD-mode MARK joins to cudf::mark_join (build on the
  //! left/output side) instead of filtered_join (build on the right side). Switch when
  //! right_rows >= ratio * left_rows; 0 disables. Set from operator_params at planning time.
  double mark_join_build_switch_ratio = config::DEFAULT_MARK_JOIN_BUILD_SWITCH_RATIO;

  //! Per-GPU cap on the folded build payload a BUILD_PROBE join keeps GPU-resident and
  //! read-only-locked for the lifetime of its probe stream. Set from operator_params at
  //! planning time. 0 disables BUILD_PROBE for all joins including MARK.
  uint64_t max_build_probe_resident_bytes = config::DEFAULT_MAX_BUILD_PROBE_RESIDENT_BYTES;

  void restrict_dynamic_filter_replicas(std::vector<int> const& admitted_gpu_ids)
  {
    _dynamic_filter_session.restrict_replicas_to(admitted_gpu_ids);
  }

  void seal_dynamic_filter_plan() noexcept { _dynamic_filter_session.seal_plan(); }
  void cancel_dynamic_filter_publication() noexcept { _dynamic_filter_session.cancel(); }

  /**
   * @brief The session that publishes this join's dynamic filters, through which the build-side
   * `sirius_physical_partition` accumulates a multi-partition filter.
   */
  [[nodiscard]] dynamic_filter_publication_session& dynamic_filter_session() noexcept
  {
    return _dynamic_filter_session;
  }

  static void build_join_pipelines(pipeline::sirius_pipeline& current,
                                   pipeline::sirius_meta_pipeline& meta_pipeline,
                                   sirius_physical_operator& op);

  //! Whether the execute dispatch has an arm for @p join_type. SINGLE does not;
  //! are_conditions_supported() folds this in so the planner never builds one.
  static bool is_join_type_supported(duckdb::JoinType join_type);

  /**
   * @brief Returns true if the given join type and conditions can be handled by this operator.
   *
   * Requires an executable join type (is_join_type_supported) and at least one equality
   * condition. For mixed joins (equality + inequality), also requires that no column referenced
   * by an equality condition appears in any inequality condition on the same side — cuDF's
   * mixed_join API requires disjoint equality and conditional table columns. A MARK join mixing
   * null-safe keys with another key is supported only as a correlated quantified comparison (see
   * mark_is_correlated).
   *
   * @param join_type Used to exclude MARK joins from null-safe routing.
   * @param delim_key_count Number of correlated columns of a MARK join (DuckDB's `mark_types`),
   * which identifies a correlated quantified comparison.
   */
  static bool are_conditions_supported(duckdb::vector<sirius::join_condition>& conditions,
                                       duckdb::JoinType join_type,
                                       std::size_t delim_key_count = 0);

  /**
   * @brief Whether a MARK join's conditions form a correlated IN / ANY / ALL (see
   * mark_is_correlated): @p delim_key_count null-safe correlation keys, then the IN key under a
   * null-propagating comparison, in DuckDB's positions.
   *
   * @param comparisons The comparison of each join condition, in condition order.
   * @param delim_key_count Number of correlated columns (DuckDB's `mark_types`).
   */
  [[nodiscard]] static bool is_correlated_mark(std::span<sirius::comparison_type const> comparisons,
                                               std::size_t delim_key_count);

  [[nodiscard]] bool is_right_family() const
  {
    return join_type == duckdb::JoinType::RIGHT || join_type == duckdb::JoinType::RIGHT_SEMI ||
           join_type == duckdb::JoinType::RIGHT_ANTI;
  }

  /// RIGHT_SEMI / RIGHT_ANTI keep build rows. A kept-build join builds one hash table per partition
  /// on the build side, streams every probe batch through it while OR-ing per-build-row matched
  /// flags, and emits the matched (SEMI) or unmatched (ANTI) build rows once its probe is done.
  /// Otherwise a RIGHT_SEMI folds its probe side whole per partition, and a RIGHT_ANTI leaves both
  /// sides in batches and records its build matches (see records_build_matches). Set by the planner
  /// before wrapping.
  void set_kept_build_streaming(bool enabled) noexcept { _kept_build_streaming = enabled; }
  [[nodiscard]] bool kept_build_streaming() const noexcept
  {
    return _kept_build_streaming &&
           (join_type == duckdb::JoinType::RIGHT_SEMI || join_type == duckdb::JoinType::RIGHT_ANTI);
  }

  /// An outer join outputs every row of a side it preserves, matched or not: the probe side for
  /// LEFT and ANTI, the build side for RIGHT and RIGHT ANTI, both for FULL OUTER. Such a join
  /// needs neither side of a partition as one batch. It pairs each probe batch with each build
  /// batch, records which rows of a preserved side matched (join::match_tracker), and returns a
  /// batch's unmatched rows once the batch has been paired with the whole other side. SINGLE is
  /// excluded: it keeps one match per probe row, which tasks that run at the same time cannot
  /// agree on. So are SEMI, MARK and RIGHT SEMI, and a RIGHT ANTI that keeps its build. Known
  /// before the join picks its mode, so the planner can ask.
  [[nodiscard]] bool records_probe_matches() const { return records_probe_matches(join_type); }

  /// See records_probe_matches.
  [[nodiscard]] bool records_build_matches() const
  {
    return records_build_matches(join_type, kept_build_streaming());
  }

  /// Whether the join preserves a side it can record matches for. A join that counts its build
  /// matches records counts in place of bits, over a build its CONCAT folds per partition, so
  /// each key's count comes out of one last step.
  [[nodiscard]] bool can_record_matches() const
  {
    return records_probe_matches() || records_build_matches();
  }

  /// The rule behind records_probe_matches, for code that has no join yet.
  [[nodiscard]] static constexpr bool records_probe_matches(duckdb::JoinType type) noexcept
  {
    return type == duckdb::JoinType::LEFT || type == duckdb::JoinType::ANTI ||
           type == duckdb::JoinType::OUTER;
  }

  /// The rule behind records_build_matches, for code that has no join yet.
  [[nodiscard]] static constexpr bool records_build_matches(duckdb::JoinType type,
                                                            bool kept_build_streaming) noexcept
  {
    return type == duckdb::JoinType::RIGHT || type == duckdb::JoinType::OUTER ||
           (type == duckdb::JoinType::RIGHT_ANTI && !kept_build_streaming);
  }

  /// Whether this join runs that way: @ref can_record_matches and no kept hash table, which
  /// needs the build of a partition whole.
  [[nodiscard]] bool records_matches() const
  {
    return can_record_matches() && _join_mode != HASH_JOIN_MODE::BUILD_PROBE;
  }

  /// Whether an unmatched row of a recorded batch comes out with the other side's columns NULL
  /// (LEFT, RIGHT, FULL OUTER). The other joins with a last step return their own rows alone
  /// (ANTI, RIGHT_ANTI, RIGHT_SEMI).
  [[nodiscard]] bool pads_unmatched_rows() const
  {
    return join_type == duckdb::JoinType::LEFT || join_type == duckdb::JoinType::RIGHT ||
           join_type == duckdb::JoinType::OUTER;
  }

  /// Whether the pairs of a partition wait for its build side to be complete. A join that records
  /// probe matches needs that: it declares how many pairs a probe batch has when it issues the
  /// first of them.
  [[nodiscard]] bool pairs_wait_for_build() const
  {
    return records_matches() && records_probe_matches();
  }

  /// Whether a task of a join that records matches can build the table over its build batch once
  /// and probe it with several probe batches. A mixed join has no such table, and RIGHT ANTI
  /// builds on each probe batch.
  [[nodiscard]] bool shares_build_table() const
  {
    return _join_mode != HASH_JOIN_MODE::MIXED_JOIN && join_type != duckdb::JoinType::RIGHT_ANTI;
  }

  /// SINGLE is a LEFT join that keeps one right match per probe row (DuckDB's join for
  /// correlated scalar subqueries). It shares every LEFT path and adds a dedupe at the output
  /// tail. Static so the free gather helpers can use it.
  [[nodiscard]] static bool is_left_like(duckdb::JoinType join_type)
  {
    return join_type == duckdb::JoinType::LEFT || join_type == duckdb::JoinType::SINGLE;
  }
  [[nodiscard]] std::string_view input_port_for(
    sirius_physical_operator const& producer) const override;
  [[nodiscard]] MemoryBarrierType input_barrier_for(
    sirius_physical_operator const& producer) const override;

  void build_pipelines(pipeline::sirius_pipeline& current,
                       pipeline::sirius_meta_pipeline& meta_pipeline) override;

  /// @brief Called by the upstream PARTITION operator to decide how it should partition its input
  /// for this join. Computes the partition count / broadcast flag (via
  /// compute_hash_join_partition_strategy), then applies the join-side side effects atomically
  /// under op_state_mutex: switching to BUILD_PROBE mode (allocating the per-partition build
  /// states), marking broadcast, and pre-sizing the build/probe input repositories. Returns the
  /// decision so the partition can finish its own wiring (e.g. enabling build-side concat_all).
  partition_strategy get_partition_strategy(const partition_sizing_input& in);

  [[nodiscard]] bool publishes_dynamic_filters() const;

  [[nodiscard]] uint64_t max_build_hash_table_bytes() const noexcept
  {
    return _max_build_hash_table_bytes;
  }

  // Publication may claim only a delivery known to contain the whole build.
  void set_build_arrives_whole(bool arrives_whole);

  /// @brief Called by the build-side PARTITION's observer for every build batch it hash-partitions
  /// (before scattering). For a MARK join with null-propagating keys this records, join-wide,
  /// whether the build has any row and whether any build key is NULL, so every partition's marks
  /// follow the global three-valued rule. A correlated MARK records nothing; its rule is per
  /// group. Idempotent, so OOM retries are harmless.
  void observe_partitioned_build_batch(cucascade::read_only_data_batch const& batch);

  /// @brief Records that the build PARTITION carries this join's observer, so a hash-partitioned
  /// MARK build is known to be observed (see observe_partitioned_build_batch).
  void note_build_observer_attached() noexcept
  {
    _build_observer_attached.store(true, std::memory_order_release);
  }

  /// @brief True when this join runs in build-then-probe mode (see `get_partition_strategy`).
  [[nodiscard]] bool is_build_probe_mode();

  std::unique_ptr<operator_data> get_next_task_input_data_for_build_probe();
  std::unique_ptr<operator_data> get_next_task_input_data() override;

  /// A kept-build join holds each partition's build in its slot after the ports drain, so the
  /// operator stays nonempty until every slot has issued its emit task. A streamed RIGHT join stays
  /// nonempty until every partition has emitted its unmatched rows. Pending probe ranges also keep
  /// it nonempty.
  [[nodiscard]] bool all_ports_empty() override;

  /// The task for the next probe range that an earlier task of this join left to later tasks, or
  /// null when none is pending.
  ///
  /// An INNER or LEFT task whose probe batch has more matches than fit in a range joins only its
  /// first range of probe rows and leaves the rest of the batch to one task per range, so no task
  /// holds more than about one range's join indices and output. A range holds the larger of
  /// `hash_partition_bytes` and min_probe_range_bytes of output, so a small partition size does
  /// not split a join into many tasks that each cost more to schedule than to run.
  std::unique_ptr<operator_data> next_probe_range_task();

  static constexpr uint64_t default_min_probe_range_bytes = uint64_t{256} << 20;
  /// Lowers the range floor so that tests can split small joins; restore the default afterwards.
  static void set_min_probe_range_bytes_for_testing(uint64_t bytes);

  /// STANDARD / MIXED_JOIN only. Re-poll both input ports for newly-arrived batch IDs and each
  /// side's per-partition completion, extend `_cross`, enforce the non-INNER whole-side invariant
  /// (the must-be-whole side stays a single concat-folded batch), and free every fully-consumed
  /// batch from its repository. Must be called with op_state_mutex held. Returns the
  /// (probe_finished, build_finished) producer state so the caller can reuse it without
  /// re-querying.
  std::pair<bool, bool> refresh_cross_schedule();

  /// Snapshot each partition's build state and per-partition data availability for the BUILD_PROBE
  /// scheduler (`select_build_probe_action`). Must be called with `op_state_mutex` held.
  std::vector<build_probe_slot_view> snapshot_build_probe_slots();

  /**
   * @brief Release never-probed builds after the probe producer closes.
   *
   * @param probe_finished True if the probe producer has finished.
   * @pre `op_state_mutex` is held, and the probe producer has finished.
   */
  void reclaim_build_only_slots_if_probe_complete(bool probe_finished);

  std::optional<task_creation_hint> get_next_task_hint() override;

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

  /// Nominates the streaming probe port for INNER/LEFT/SEMI/ANTI/MARK joins. Returns nullopt for
  /// RIGHT-family and OUTER joins, which would require build-byte accounting. See
  /// sirius_physical_operator::primary_input_port.
  [[nodiscard]] std::optional<std::string_view> primary_input_port() const override
  {
    if (is_right_family() || join_type == duckdb::JoinType::OUTER) { return std::nullopt; }
    return std::string_view{"default"};
  }

  /// True only in BUILD_PROBE, where each probe batch is popped exactly once and `consumed` is
  /// a plain running total. A cross schedule would need pairing weights, which read high under
  /// skew, so the estimate is withheld there. See
  /// data-size-estimation.md#why-standard-and-mixed_join-are-not-estimated.
  [[nodiscard]] bool probe_bytes_are_unweighted() const
  {
    return _join_mode == HASH_JOIN_MODE::BUILD_PROBE;
  }

  /// Whole-counted probe bytes, or nullopt until the build side is complete — and always nullopt
  /// unless @ref probe_bytes_are_unweighted. Out of line because the check needs `sirius_pipeline`.
  [[nodiscard]] std::optional<std::size_t> consumed_primary_input_bytes() const override;

 protected:
  /// Consumer-owned sizing target; batch-only receivers have no sizing configuration.
  uint64_t _hash_partition_bytes = config::DEFAULT_HASH_PARTITION_BYTES;

  /// Count @p bytes once for a popped probe batch. Takes @ref _probe_bytes_mutex but no batch
  /// lock, so callers may hold a batch lock.
  void note_probe_bytes_counted(uint64_t batch_id, std::size_t bytes);

  // double get_progress(duckdb::ClientContext &context, duckdb::GlobalSourceState &gstate) const
  // override;

  //! Becomes a source when it is an external join
  bool is_source() const override { return true; }

  std::mutex op_state_mutex;
  // STANDARD / MIXED_JOIN partial-barrier schedule: one growable cross-product tracker per
  // partition. Lazily sized to num_partitions on first use. Guarded by op_state_mutex.
  std::vector<partition_cross_schedule> _cross;

  bool is_all_inequality_join = true;

  // Atomic: the size estimator polls probe_bytes_are_unweighted() without op_state_mutex.
  std::atomic<HASH_JOIN_MODE> _join_mode{HASH_JOIN_MODE::STANDARD};
  // Set when a MARK build pipeline finishes without publishing a batch. Probe tasks then emit
  // definite false marks directly, including for NULL probe keys (NULL IN empty is false).
  std::atomic<bool> _mark_build_empty{false};
  uint64_t _max_build_hash_table_bytes = config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES;
  // Maximum build-side bytes eligible for a broadcast join (see get_partition_strategy). Set from
  // operator_params at construction.
  uint64_t _max_broadcast_join_size = config::DEFAULT_MAX_BROADCAST_JOIN_SIZE;
  // The GPU list lives on sirius_physical_partition_consumer_operator (set via set_active_gpu_ids).

  // Broadcast (small build table) BUILD_PROBE join: the build side is replicated to every slot and
  // the probe side is streamed unpartitioned.
  bool _broadcast = false;

  bool _build_arrives_whole = false;

  // Guarded by op_state_mutex.
  bool _build_not_whole_reported = false;

  // Whole-counted BUILD_PROBE and orphan bytes. Relaxed reads may be slightly stale.
  std::atomic<std::size_t> _whole_probe_bytes{0};

  // Deduplicates _whole_probe_bytes. Guarded by _probe_bytes_mutex.
  std::unordered_set<uint64_t> _counted_probe_batch_ids;

  // Lock order: op_state_mutex -> _probe_bytes_mutex. execute() may take this mutex while holding
  // a batch lock; nothing may wait on a batch lock or op_state_mutex while holding it.
  std::mutex _probe_bytes_mutex;

  // Whether any build-side join key column contains a NULL. Used exclusively for MARK join
  // three-valued logic in BUILD_PROBE mode when the build is NOT hash-partitioned (one slot or
  // broadcast), so every slot holds the whole build and all slots agree. Sentinel -1 = unset,
  // 0 = false, 1 = true.
  std::atomic<int> _build_has_null{-1};

  // Set at sizing when a MARK build is hash-partitioned (more than one non-broadcast partition);
  // its marks then use the join-wide observation below. That observation is final before any build
  // batch reaches this join: the build CONCAT folds each partition only after the PARTITION
  // pipeline finishes.
  std::atomic<bool> _mark_build_partitioned{false};
  std::atomic<bool> _partitioned_build_has_rows{false};
  std::atomic<bool> _partitioned_build_has_null{false};
  std::atomic<bool> _build_observer_attached{false};

  /// Global build facts a MARK probe needs: whether a build key is NULL, and whether marks are
  /// definite (all-null-safe keys, or a globally empty build).
  struct mark_null_state {
    bool build_has_null;
    bool marks_are_definite;
  };
  /// Resolves the global MARK null state from this task's own build (@p local_build_has_null,
  /// @p local_build_empty), which is the whole build unless the build is hash-partitioned.
  [[nodiscard]] mark_null_state resolve_mark_null_state(bool local_build_has_null,
                                                        bool local_build_empty) const;
  /// A MARK join whose NULL rule is join-wide: a NULL build key anywhere makes every unmatched
  /// mark NULL. Excludes all-null-safe (definite marks) and correlated (per-group rule) MARKs.
  [[nodiscard]] bool mark_propagates_build_nulls() const
  {
    return join_type == duckdb::JoinType::MARK && !mark_is_null_safe() && !mark_is_correlated();
  }
  /// A null-propagating MARK on a hash-partitioned build: no probe task may run until the whole
  /// build has been observed.
  [[nodiscard]] bool mark_waits_for_whole_build() const
  {
    return mark_propagates_build_nulls() && _mark_build_partitioned.load(std::memory_order_acquire);
  }

  // Per-partition build/probe state for BUILD_PROBE mode. Each partition owns one cuco hash table
  // that lives entirely on one GPU . A partition is built once — its
  // single SCHEDULED build task release-stores BUILT — and then probed by many streamed probe tasks
  // that only read the table. `build_state` is atomic so get_next_task_hint can observe a slot's
  // progress without holding op_state_mutex while execute() flips it.
  struct per_partition_build_state {
    std::atomic<BUILD_HASH_TABLE_STATE> build_state{BUILD_HASH_TABLE_STATE::NOT_BUILT};
    std::unique_ptr<cudf::hash_join> hash_table;  // general path (INNER/LEFT/OUTER)
    std::unique_ptr<cudf::distinct_hash_join>
      distinct_hash_table;  // used instead of hash_table when build keys are proven unique
    std::unique_ptr<cudf::filtered_join>
      filtered_table;  // reusable build-on-right object for MARK/SEMI/ANTI joins
    std::unique_ptr<correlated_mark_build>
      correlated_mark;  // per-group NULL facts of a correlated MARK's build
    std::optional<::cucascade::read_only_data_batch>
      build_table;  // owned build table, to materialize build-side results at probe time
    std::shared_ptr<meld::meld_join_table const>
      meld_table;  // used instead of the tables above when `meld` answers the join
    std::vector<std::unique_ptr<cudf::column>>
      built_table_cast_columns;  // scope holder for columns cast for the build table's lifetime
    int device_id = -1;          // GPU this slot's table was built on; guards teardown frees
    // GPU space the slot's kept memory was allocated in. Its tables are leased from it, and its
    // kept memory is freed through it uncharged (see memory/held_gpu_memory.hpp).
    cucascade::memory::memory_space* kept_space = nullptr;
    // Kept-build joins: the prepared kept keys, over build_table and built_table_cast_columns.
    cudf::table_view kept_keys;
    // Kept-build joins: the folded build batch, which `_matches` records under its id and the
    // slot's last-step task carries as its input.
    std::shared_ptr<cucascade::data_batch> kept_build_batch;
    // A streamed RIGHT join: probe tasks issued for this slot whose execute() has not
    // completed. The emit task waits for zero so it reads every probe batch's flags.
    std::atomic<int> probes_in_flight{0};
    // A streamed RIGHT join emits the build rows no probe batch matched once every probe task of
    // the partition has finished. Probe tasks set `build_matched`; the final task re-reads
    // `build_batch`.
    std::unique_ptr<rmm::device_uvector<std::uint8_t>> build_matched;
    /// In place of `build_matched` when the join counts its build rows' matches.
    std::unique_ptr<rmm::device_uvector<std::int64_t>> build_match_counts;
    std::shared_ptr<cucascade::data_batch> build_batch;
    std::atomic<bool> unmatched_issued{false};
  };
  /// A RIGHT join running BUILD_PROBE: probe batches stream through each partition's resident
  /// build, and a final task per partition emits the unmatched build rows.
  [[nodiscard]] bool streams_right_join() const
  {
    return join_type == duckdb::JoinType::RIGHT && _join_mode == HASH_JOIN_MODE::BUILD_PROBE;
  }
  /// The partition whose unmatched build rows can be emitted now. Requires `op_state_mutex`.
  [[nodiscard]] std::optional<std::size_t> next_unmatched_partition(bool probe_finished);
  /// Whether a streamed RIGHT join still has unmatched rows to emit. Requires `op_state_mutex`.
  [[nodiscard]] bool unmatched_rows_pending() const;
  std::unique_ptr<operator_data> emit_unmatched_build_rows(
    per_partition_build_state& slot,
    std::vector<::cucascade::read_only_data_batch> const& input_batches,
    ::cuda::stream_ref stream);
  /// A zero-row table with the probe side's columns, from which the emit task gathers the NULL
  /// probe columns of the unmatched build rows. The first caller sets it: a probe task from its
  /// batch (@p seen), which keeps the children of nested columns; an emit task that runs before any
  /// probe batch arrived (nullptr) from the probe child's types, which carry no children.
  cudf::table_view probe_schema(cudf::table_view const* seen);
  /// Adds the pairs of one probe batch to per-build-row match counts.
  void count_probe_matches(rmm::device_uvector<std::int64_t>& counts,
                           cudf::table_view const& probe_view,
                           cudf::device_span<cudf::size_type const> probe_rows,
                           cudf::device_span<cudf::size_type const> build_rows,
                           ::cuda::stream_ref stream) const;
  /// `[build key, BIGINT count]` from per-build-row match counts, one row per distinct key.
  std::unique_ptr<cudf::table> build_count_table(rmm::device_uvector<std::int64_t> counts,
                                                 cudf::table_view const& build_view,
                                                 ::cuda::stream_ref stream) const;
  /// Free a streamed RIGHT partition once its unmatched rows are emitted.
  static void release_streamed_slot(per_partition_build_state& slot, ::cuda::stream_ref stream);
  // Sized to num_partitions when BUILD_PROBE is entered (see get_partition_strategy). Elements are
  // non-movable (atomic member), so the vector is default-constructed at the target size and only
  // ever whole-move-assigned — never resized or push_back'd — so element moves are never required.
  std::vector<per_partition_build_state> _partition_build_states;
  //
  // Number of equality conditions after reordering; inequality conditions follow at higher indices.
  std::size_t num_equality_conditions = 0;
  std::vector<cudf::size_type> left_key_col_indices;
  std::vector<cudf::size_type> right_key_col_indices;

  /// Null-matching flag for the equi-keys passed to cuDF joins, cached at
  /// construction (conditions and join_type are fixed thereafter). cuDF applies one
  /// flag to all key columns, so it is EQUAL (null-safe -- NULL matches NULL) only
  /// when EVERY equi-key is IS NOT DISTINCT FROM; a plain `=` key (including a join
  /// that mixes the two kinds) forces UNEQUAL. A MARK join follows the same rule:
  /// all-null-safe keys use EQUAL and emit definite marks (see mark_is_null_safe),
  /// all-plain keys use UNEQUAL and the IN/EXISTS three-valued result logic. A MARK
  /// join *mixing* the two runs only as a correlated quantified comparison, under
  /// EQUAL (see mark_is_correlated); any other mixture is rejected at plan time.
  cudf::null_equality compare_nulls() const { return compare_nulls_; }
  cudf::null_equality compare_nulls_ = cudf::null_equality::UNEQUAL;

  /// A MARK join whose every condition is IS NOT DISTINCT FROM: the predicate is never UNKNOWN,
  /// so every mark is definite and the result carries no null mask.
  [[nodiscard]] bool mark_is_null_safe() const { return mark_is_null_safe_; }
  bool mark_is_null_safe_ = false;

  /// A correlated IN / ANY / ALL: one null-safe correlation key per `delim_types` entry, then the
  /// IN key under `=` or an inequality, as in DuckDB's PhysicalHashJoin::InitializeHashTable. The
  /// build rows sharing a probe row's correlation keys are its group, and the quantifier's rule
  /// applies within it: TRUE on a match, FALSE for an empty group, else NULL if the probe or a
  /// group IN key is NULL. An `=` IN key is a hash key; an inequality one makes this a MIXED_JOIN.
  [[nodiscard]] bool mark_is_correlated() const { return mark_is_correlated_; }
  bool mark_is_correlated_ = false;

  /// SINGLE join: DuckDB's `scalar_subquery_error_on_multiple_rows`. When set, a probe row with
  /// more than one build match is an error, as in DuckDB's hash join; otherwise one match is kept.
  bool single_join_error_on_multiple_rows_ = true;

 public:
  /// Materialize operands through the native evaluator before admission/partition setup.
  /// Idempotent: prepared operands are direct references. Maps hide appended key columns.
  static void materialize_expression_join_keys(duckdb::vector<sirius::join_condition>& conditions,
                                               duckdb::unique_ptr<sirius_physical_operator>& left,
                                               duckdb::unique_ptr<sirius_physical_operator>& right,
                                               duckdb::vector<std::size_t>& left_projection_map,
                                               duckdb::vector<std::size_t>& right_projection_map);

  struct prepared_key {
    cudf::size_type left_index;
    cudf::size_type right_index;
    cudf::data_type type;
    bool hash_key;
  };
  /// The keys both inputs are hash-partitioned on. Includes routed NULL-safe equalities for the
  /// existing partition-routing contract. A correlated MARK lists its correlation keys only, so a
  /// group never spans partitions.
  [[nodiscard]] std::vector<prepared_key> const& prepared_keys() const { return _prepared_keys; }

 protected:
  std::vector<prepared_key> _prepared_keys;
  std::vector<cudf::data_type> _hash_key_types;

  dynamic_filter_publication_session _dynamic_filter_session;
  // Non-owning; SiriusContext outlives the plan.
  dynamic_filter_stats* _dynamic_filter_stats = nullptr;

 public:
  void push_data_batch_partitioned(std::string_view port_id,
                                   std::shared_ptr<::cucascade::data_batch> batch,
                                   std::size_t partition_idx) override;

  [[nodiscard]] dynamic_filter_publish_plan const& dynamic_filter_plan() const noexcept
  {
    return _dynamic_filter_session.plan();
  }

 public:
  //! Lets a build-driven RIGHT join stream its probe through a resident build (BUILD_PROBE).
  [[nodiscard]] bool right_may_stream() const noexcept { return _right_may_stream; }
  void set_right_may_stream(bool value) noexcept { _right_may_stream = value; }

  /// A RIGHT join fused with the COUNT above it that groups on the build key alone: it emits
  /// `[build key, BIGINT count]`, the count of a key with P build rows and M counted matches
  /// being P * M, or P * `unmatched_fill` when M is 0.
  struct build_count_spec {
    cudf::size_type build_key;
    /// COUNT(col)'s argument in the probe input, whose NULLs do not count; nullopt for COUNT(*).
    std::optional<cudf::size_type> probe_value;
    std::int64_t unmatched_fill;
  };
  /// Switches a streamable RIGHT join to counting. Output columns become `output_types`.
  void enable_build_counts(build_count_spec spec,
                           duckdb::vector<sirius::logical_type> output_types);
  [[nodiscard]] std::optional<build_count_spec> const& build_counts() const noexcept
  {
    return _build_counts;
  }

  [[nodiscard]] bool is_mixed_join() const noexcept
  {
    return _join_mode == HASH_JOIN_MODE::MIXED_JOIN;
  }

  [[nodiscard]] bool single_join_error_on_multiple_rows() const
  {
    return single_join_error_on_multiple_rows_;
  }
  void set_single_join_error_on_multiple_rows(bool value) noexcept
  {
    single_join_error_on_multiple_rows_ = value;
  }

  void on_finalize_operator() override;

 protected:
  bool _kept_build_streaming = false;

  /// Kept-build BUILD_PROBE task for one slot: build it (SCHEDULED), then mark the kept rows that
  /// match the probe batch. @p probe_task_id identifies this task among the build's probe tasks
  /// and is the same when the task is retried.
  std::unique_ptr<operator_data> execute_kept_build(
    std::vector<cucascade::read_only_data_batch> const& input_batches,
    per_partition_build_state& slot,
    std::uint64_t probe_task_id,
    ::cuda::stream_ref stream);

  /// Kept-build: once the probe pipeline has finished, tells `_matches` of every slot with no
  /// probe batch left that its probe tasks have all been issued. A build no probe batch reached
  /// is recorded here, with no probe task. Must be called with op_state_mutex held.
  void close_drained_kept_builds();

  /// Kept-build: the last-step task of a slot whose probe tasks have all completed, or nullptr.
  /// Must be called with op_state_mutex held.
  std::unique_ptr<operator_data> next_kept_build_emit_task();

  /// The probe ranges of one probe batch that are still to be issued as tasks.
  struct pending_probe_ranges {
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches;
    std::optional<std::size_t> partition;
    cudf::size_type next_begin = 0;
    std::vector<cudf::size_type> ends;  ///< Exclusive end rows of the remaining ranges.
  };
  /// Guarded by _pending_probe_ranges_mutex, which is taken last and never held while waiting on a
  /// batch lock: execute() adds to it while holding its input batch locks.
  std::vector<pending_probe_ranges> _pending_probe_ranges;
  std::mutex _pending_probe_ranges_mutex;
  [[nodiscard]] bool has_pending_probe_ranges();

  bool _right_may_stream = false;
  std::optional<build_count_spec> _build_counts;
  std::once_flag _probe_schema_once;
  std::unique_ptr<cudf::table> _probe_schema;

  /// Which rows matched, per batch of a preserved side (see records_matches). Has its own lock
  /// and takes no other, so execute() may call it while holding batch locks, which rules out
  /// op_state_mutex there.
  join::match_tracker _matches;

  /// Whether the probe batches of @p c, a partition of a join that records matches, are
  /// recorded. They are not when a LEFT or ANTI join's build side is one batch: the ordinary task
  /// then decides every probe row at once. Asked once the partition's build side is complete.
  [[nodiscard]] bool records_probe_of(partition_cross_schedule const& c) const;

  /// Recorded matches: issue the last-step task of the batch whose pairs completed first. It
  /// takes the batch out of its repository, where the batch stayed spillable until now. Must be
  /// called with op_state_mutex held.
  std::unique_ptr<operator_data> next_last_step_task();

  /// Recorded matches: a pair task (see match_task_kind::pair).
  std::unique_ptr<operator_data> execute_match_pair(
    hash_join_match_task_data const& task,
    std::vector<cucascade::read_only_data_batch> const& input_batches,
    ::cuda::stream_ref stream);

  /// Recorded matches: a last-step task (see match_task_kind::last_step).
  std::unique_ptr<operator_data> execute_last_step(
    hash_join_match_task_data const& task,
    std::vector<cucascade::read_only_data_batch> const& input_batches,
    ::cuda::stream_ref stream);

  /// Sets, in the record of the batch @p batch_id of side @p side on the GPU of @p space, the bit
  /// of every row in @p matched. The first call for a batch makes the bits, @p rows of them.
  void record_matched_rows(join::join_side side,
                           std::uint64_t batch_id,
                           std::size_t rows,
                           cudf::device_span<cudf::size_type const> matched,
                           cucascade::memory::memory_space* space,
                           ::cuda::stream_ref stream);

  /// A join that counts its build matches: adds a pair task's @p counts, one per row of build batch
  /// @p batch_id, to the batch's counts, which the first call allocates in @p space.
  void add_build_counts(std::uint64_t batch_id,
                        rmm::device_uvector<std::int64_t> const& counts,
                        cucascade::memory::memory_space* space,
                        ::cuda::stream_ref stream);

  /// A join that counts its build matches: its output columns, `[build key, count]`, without rows.
  [[nodiscard]] std::unique_ptr<cudf::table> empty_count_table(
    cudf::table_view const& build_view) const;

  /// Zero-row tables with the columns the batches of the probe side and of the build side arrive
  /// with, each taken from the first batch of its side a pair task joins. A last step pads the
  /// other side's columns from one: the operator's types do not say what a LIST column holds.
  std::array<std::shared_ptr<const cudf::table>, 2> _side_schema;
  std::mutex _side_schema_mutex;

  /// Keeps the columns of @p batch, a batch of @p side, as that side's schema, unless one is kept.
  void remember_side_schema(join::join_side side, cudf::table_view const& batch);

  /// The schema kept for @p side. A last step runs after a pair task of its batch, which keeps
  /// both; were none kept, this makes one from the child's types, as far as they describe it.
  [[nodiscard]] std::shared_ptr<const cudf::table> side_schema(join::join_side side);
};

}  // namespace op
}  // namespace sirius
