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

#include "duckdb/execution/physical_operator.hpp"
#include "op/partition/partition_execution_mode.hpp"
#include "op/partition/partition_type.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "op/sirius_physical_top_n.hpp"
#include "sirius_config.hpp"

#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>

namespace duckdb {
class SiriusContext;
}  // namespace duckdb

namespace sirius {
namespace op {

class sirius_physical_partition : public sirius_physical_operator {
 public:
  static constexpr const SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::PARTITION;

  //! `key_source` is the downstream consumer whose keys determine partitioning (HJ join
  //! conditions, HGB/MERGE_GROUP_BY grouping columns). Captured at construction, never
  //! stored — the tree parent is `_parent_op`, stamped later by `set_parent_ops`.
  explicit sirius_physical_partition(
    duckdb::vector<sirius::logical_type> types,
    std::size_t estimated_cardinality,
    sirius_physical_operator* key_source,
    bool is_build                                              = false,
    duckdb::SiriusContext* compressed_materialization_observer = nullptr,
    bool enable_coalesce                                       = false);

  std::string get_name() const override;

  bool is_source() const override;

  bool is_sink() const override;

  void build_pipelines(pipeline::sirius_pipeline& current,
                       pipeline::sirius_meta_pipeline& meta_pipeline) override;

  bool is_build_partition() const;

  void set_drives_partition_count(bool drives) { _drives_partition_count = drives; }

  //! Get the parent operator (e.g., HASH_JOIN for build partition)
  [[nodiscard]] sirius_physical_operator* get_parent_op() const { return _parent_op; }

  [[nodiscard]] sirius_physical_operator* get_sibling_partition_op() const
  {
    return _sibling_partition_op;
  }

  bool has_sibling() const { return _has_sibling_partition_op; }

  void set_sibling_partition_op(sirius_physical_operator* sibling_partition_op)
  {
    _sibling_partition_op = sibling_partition_op;
  }

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         rmm::cuda_stream_view stream) override;

  void sink(const operator_data& input_data, rmm::cuda_stream_view stream) override;

  std::optional<task_creation_hint> get_next_task_hint() override;

  std::unique_ptr<operator_data> get_next_task_input_data() override;

  void set_num_partitions(int num_partitions);

  /// The downstream consumer that decides this partition's count / broadcast strategy (the
  /// HASH_JOIN / NESTED_LOOP_JOIN this partition feeds, or the MERGE_GROUP_BY above a group-by
  /// partition). Distinct from `key_source` (which only supplies partition keys) and from the batch
  /// receiver in `next_port_after_sink` (a CONCAT, for joins). Set at plan time.
  void set_downstream_consumer_op(sirius_physical_operator* consumer)
  {
    _downstream_consumer_op = consumer;
  }

  [[nodiscard]] sirius_physical_operator* get_downstream_consumer_op() const
  {
    return _downstream_consumer_op;
  }

  /// The sorted, deduped device ids of the GPUs the query runs on — identical to the list
  /// task_creator routes partitions across (`_active_gpu_ids[partition_idx % size]`). Used by
  /// broadcast mode to map a probe batch's residence GPU back to its partition slot.
  void set_active_gpu_ids(std::vector<int> active_gpu_ids)
  {
    _active_gpu_ids = std::move(active_gpu_ids);
  }

  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const op::input_stats& stats) const override;

  /// Frozen execution mode. REGULAR before layout resolution, and permanently REGULAR on paths
  /// that bypass the freeze (empty-sizing-side shortcut, no-sibling branch). Takes `lock`.
  [[nodiscard]] partition_execution_mode get_execution_mode() const;

  /// Current input-group byte limit for coalesce claims; 0 when REGULAR. Starts at the following
  /// CONCAT's get_concat_batch_bytes() and only shrinks (OOM halving, floor = 1 byte so a single
  /// batch is always claimable).
  [[nodiscard]] uint64_t get_coalesce_group_limit_bytes() const noexcept;

  /// Monotonic counters (relaxed atomics; always maintained, REGULAR included).
  struct partition_coalesce_stats {
    uint64_t tasks;           ///< execute() calls
    uint64_t input_batches;   ///< original input batches consumed
    uint64_t output_batches;  ///< batches returned by execute()
    uint64_t oom_shrinks;     ///< group-limit halvings after rmm::out_of_memory
  };
  [[nodiscard]] partition_coalesce_stats get_coalesce_stats() const noexcept;

  /// TEST ONLY: set the resolved layout as if the sibling handshake ran, then freeze the mode via
  /// the production freeze_execution_mode_locked(). Throws duckdb::InternalException if called
  /// after the first claim.
  void resolve_layout_for_testing(int num_partitions, bool broadcast);

  /// TEST ONLY: the next `count` COALESCE execute() calls throw rmm::out_of_memory from inside
  /// the guarded partition call (exercises the OOM shrink path deterministically).
  void inject_coalesce_oom_for_testing(uint32_t count) noexcept;

  /// TEST ONLY: override the per-group row bound (default std::numeric_limits<cudf::size_type>
  /// ::max()) so the row limit can be exercised with small batches.
  void set_coalesce_row_limit_for_testing(uint64_t rows);

 protected:
  void on_finalize_operator() override;

 private:
  /// Requires `lock` (and, in production, the sibling's lock). Builds the selector input from own
  /// state and the following CONCATs (partition → concat lock order), stores the frozen mode and,
  /// for COALESCE, the target/limit, and enables sized-batch forwarding on each following CONCAT.
  void freeze_execution_mode_locked();

  /// Requires `lock`. Claims one COALESCE group from the default port's repo (see
  /// plan_coalesce_group_locked) and pops it; nullptr pops are tolerated. Returns nullptr when
  /// nothing is claimable. While the probe side streams (non-FULL port, source pipeline running)
  /// only a complete group is claimed, the same rule as the READY hint, so the task creator's
  /// drain loop stops instead of flushing undersized tails; otherwise the group seeded at the
  /// first batch is claimed, complete or not.
  std::unique_ptr<operator_data> claim_coalesce_group_locked();

  /// Requires `lock`. Probe-side READY condition for COALESCE while upstream streams: a complete
  /// group exists (plan_coalesce_group_locked(false).complete), so hint and claim share one rule.
  [[nodiscard]] bool coalesce_group_ready_locked() const;

  struct coalesce_group_plan {
    std::vector<uint64_t> batch_ids;
    bool complete{false};
  };

  /// Requires `lock`. Plans one group by walking the default repo in order, without popping.
  /// A batch >= target is a complete group by itself. Other batches join the group of their memory
  /// space (tier + device), seeded at that space's first such batch, while Σ bytes <= limit and
  /// Σ rows <= row limit; a group is complete once it reaches the byte limit or the next
  /// same-space batch would overflow either bound. Unreadable batches are skipped.
  ///  - flush == false: returns the first complete group found and stops reading there; returns
  ///    an empty plan when there is none.
  ///  - flush == true: plans only the group seeded at the first batch and returns it, complete or
  ///    not (empty only when no batch is readable).
  [[nodiscard]] coalesce_group_plan plan_coalesce_group_locked(bool flush) const;

  /// COALESCE execute: 1..k inputs → exactly n outputs (index = partition id).
  std::unique_ptr<operator_data> execute_coalesce(const pipelineable_operator_data& input,
                                                  rmm::cuda_stream_view stream);

  /// Narrow-passthrough observer contribution for ONE original input.
  void record_narrow_carrier_columns(const cucascade::read_only_data_batch& input);

  /// Halve the group limit (CAS loop, floor min_coalesce_group_limit_bytes) and count the shrink.
  void shrink_coalesce_group_limit() noexcept;

  void get_partition_keys_and_type(sirius_physical_operator* op, bool is_build = false);

  /// Sum the bytes of all batches waiting on this partition's input port. Fed to the downstream
  /// consumer's get_partition_strategy, which turns it into a partition count.
  uint64_t compute_total_bytes();

  /// The partition slot for a batch residing on `device_id`: its index in `_active_gpu_ids`
  /// (so task_creator routes that slot back to the same GPU). Returns 0 if not found (a
  /// safe fallback that keeps the batch on some valid slot).
  [[nodiscard]] std::size_t slot_for_device(int device_id) const;
  sirius_physical_operator* _sibling_partition_op = nullptr;
  //! The downstream consumer that decides this partition's count / broadcast (see
  //! set_downstream_consumer_op). Always a partition-sizing consumer (HASH_JOIN / NESTED_LOOP_JOIN
  //! / MERGE_GROUP_BY).
  sirius_physical_operator* _downstream_consumer_op = nullptr;
  std::vector<int> _partition_keys;
  /// One entry per partition key. type_id::EMPTY means "hash as-is"; any other id means
  /// cast the key column to this type before hashing.  Used to align hash values when the
  /// two join sides have different physical column types for the same logical key.
  std::vector<cudf::data_type> _partition_key_cast_types;
  std::optional<int> _num_partitions;
  bool _is_build;
  bool _drives_partition_count{false};
  bool _has_sibling_partition_op;
  PartitionType _partition_type;
  /// Sorted, deduped active GPU device ids (see set_active_gpu_ids). Empty when unset / single-GPU.
  std::vector<int> _active_gpu_ids;
  /// Broadcast mode: the build table is small enough to replicate to every GPU instead of
  /// hash-partitioning. Set on BOTH sibling partition ops when the join accepts BUILD_PROBE at
  /// num_gpus partitions. Build side deposits its batch into every slot; probe side deposits each
  /// batch into the slot matching its current GPU. See get_next_task_input_data / sink.
  bool _broadcast{false};
  /// Non-owning observer for the narrow-passthrough counter. The registered-state shared_ptr owns
  /// the context for at least as long as the query plan; unit-test operators may leave it null.
  duckdb::SiriusContext* _compressed_materialization_observer = nullptr;

  /// operator_params::enable_partition_coalesce, captured at construction.
  bool _coalesce_enabled{false};
  /// Written once under `lock` at layout resolution; read unlocked afterwards (same discipline as
  /// _num_partitions).
  partition_execution_mode _execution_mode{partition_execution_mode::REGULAR};
  /// Set under `lock` by the first claim; resolve_layout_for_testing refuses to run after it.
  bool _first_claim_done{false};
  /// Minimum get_concat_batch_bytes() of the following CONCATs (COALESCE only).
  uint64_t _coalesce_target_bytes{0};
  std::atomic<uint64_t> _coalesce_group_limit_bytes{0};
  uint64_t _coalesce_row_limit;
  std::atomic<uint32_t> _injected_oom_count{0};
  std::atomic<uint64_t> _stat_tasks{0};
  std::atomic<uint64_t> _stat_input_batches{0};
  std::atomic<uint64_t> _stat_output_batches{0};
  std::atomic<uint64_t> _stat_oom_shrinks{0};
};

}  // namespace op
}  // namespace sirius
