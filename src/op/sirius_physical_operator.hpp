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
#include "config.hpp"
#include "duckdb/common/common.hpp"
#include "expression_evaluator/query_policy.hpp"
#include "helper/logical_type.hpp"
#include "helper/types.hpp"
#include "late_mat/defer_directive.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/partition_placement.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "sirius/exception.hpp"
#include "telemetry-bridge/gen/quent.hpp"

#include <cudf/types.hpp>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace sirius {

struct expression_query_caches;
struct operator_params;

namespace telemetry {
struct batch_telemetry_info;
}  // namespace telemetry

namespace op {
class sirius_physical_operator;
}  // namespace op

namespace pipeline {
class sirius_pipeline;
class sirius_pipeline_build_state;
class sirius_meta_pipeline;
}  // namespace pipeline
namespace planner {
class sirius_physical_plan_generator;
//! The only writer of the two late-materialization halves; see `deferred_output()`.
bool install_count_deferral(op::sirius_physical_operator& scan,
                            late_mat::deferred_scan_output output);

bool install_rider(op::sirius_physical_operator& scan,
                   op::sirius_physical_operator& port,
                   late_mat::defer_pair pair);

bool install_deferral(op::sirius_physical_operator& scan,
                      op::sirius_physical_operator& port,
                      late_mat::defer_pair pair);
}  // namespace planner
namespace op {

enum class TaskCreationHint { WAITING_FOR_INPUT_DATA, READY };

/**
 * @brief Display name of a memory tier for telemetry attributes.
 */
[[nodiscard]] constexpr const char* tier_display_name(::cucascade::memory::Tier tier)
{
  switch (tier) {
    case ::cucascade::memory::Tier::GPU: return "GPU";
    case ::cucascade::memory::Tier::HOST: return "HOST";
    case ::cucascade::memory::Tier::DISK: return "DISK";
    default: return "UNKNOWN";
  }
}

enum class MemoryBarrierType { PIPELINE, PARTIAL, FULL };

struct task_creation_hint {
  TaskCreationHint hint{TaskCreationHint::WAITING_FOR_INPUT_DATA};
  sirius_physical_operator* producer{nullptr};
};

/// How the task machinery treats batches arriving on one input port of an operator.
/// The default keeps a port's batches materialized on the GPU and its repository at its usual
/// place in the downgrade sweep.
struct port_residency_policy {
  /// false: task inputs built from this port are NOT converted to the GPU by
  /// pipelineable_operator_data::prepare_for_processing (each batch is read-locked in its current
  /// tier and memory space) and are NOT counted by
  /// gpu_pipeline_task::get_estimated_bytes_to_materialize_input. The operator reads them itself.
  bool materialize_inputs_on_gpu{true};
  /// Place of the port's repository in the downgrade sweep of its query: a repository with a
  /// higher value is spilled before every repository with a lower one. 0 = no preference. Read
  /// by pipeline::make_spill_order, which says how it combines with the sweep's own order.
  int32_t downgrade_priority{0};

  friend bool operator==(const port_residency_policy&, const port_residency_policy&) = default;
};

/**
 * @brief Tag identifying the concrete operator_data subclass.
 *
 * Returned by operator_data::get_type() so callers can branch on the runtime
 * type without a dynamic_cast. Each subclass overrides get_type() to return
 * its own value; BASE is the default for the unspecialized base class.
 */
enum class operator_data_type : uint8_t {
  BASE,
  PIPELINEABLE,
  PARTITIONED,
  GPU_SCAN,
  INPUT_FREE,
};

// Describes the task delivering this input, independently of physical batch IDs.
// The executor stamps the actual input before each execute() call. A writer's
// accounting is query-local, so the original task ID needs no query ID here.
struct delivery_metadata {
  std::uint64_t original_task_id = 0;
  std::uint32_t retry_count      = 0;
};

/**
 * @brief Generic base class for operator input/output data.
 *
 * Derived classes define the concrete data representation. Optional delivery
 * metadata describes the task invocation independently of that representation.
 */
class operator_data {
 public:
  operator_data()          = default;
  virtual ~operator_data() = default;

  operator_data(const operator_data&)            = default;
  operator_data& operator=(const operator_data&) = default;
  operator_data(operator_data&&)                 = default;
  operator_data& operator=(operator_data&&)      = default;

  [[nodiscard]] delivery_metadata const* delivery() const noexcept
  {
    return _delivery ? &*_delivery : nullptr;
  }
  void set_delivery(delivery_metadata metadata) noexcept { _delivery = metadata; }

  /// Stop signal for waits inside prepare_for_processing(). The pipeline task binds its query's
  /// execution stop token before preparing; without one those waits block as before.
  void set_preparation_stop(std::stop_token stop) noexcept { _preparation_stop = std::move(stop); }
  [[nodiscard]] std::stop_token const& preparation_stop() const noexcept
  {
    return _preparation_stop;
  }

  /**
   * @brief Identify the concrete subclass at runtime.
   *
   * Subclasses override to return their own operator_data_type. The base
   * implementation returns operator_data_type::BASE.
   */
  [[nodiscard]] virtual operator_data_type get_type() const { return operator_data_type::BASE; }

  /**
   * @brief Whether this operator_data refers to GPU-resident data already paid
   *        for upstream (e.g. a pinned-cache batch). Defaults to false.
   *
   * Used by memory estimation in sirius_gpu_scan_operator to distinguish a
   * pass-through over an already-resident batch from a fresh decode that
   * still needs allocation. Overridden by @c scan_operator_input, which reports
   * true when it holds a resident batch.
   */
  [[nodiscard]] virtual bool is_resident() const noexcept { return false; }

  /**
   * @brief Per-task preparation hook invoked before the operator consumes this data.
   *
   * Called by the pipeline task machinery after the GPU pipeline executor has acquired
   * a memory reservation for the task, and before the operator's execute() runs. This
   * gives the data object a chance to perform any per-task setup that needs to happen
   * in the context of the task's reserved memory space, including:
   *   - Locking (or converting-then-locking) owned data batches into the requested
   *     memory space — see pipelineable_operator_data::prepare_for_processing.
   *   - Capturing the memory space for later use by execute() in operators that
   *     produce output but own no input batches — e.g. source operators such as
   *     parquet_scan_data, which need a target memory space for their output tables
   *     but have no upstream batch to inherit one from.
   *
   * @param requested_memory_space  The memory space associated with the task's
   *                                reservation. Any locking, conversion, or
   *                                allocation performed during preparation should
   *                                target this space. May be nullptr when the
   *                                caller has no target preference, in which case
   *                                implementations should fall back to each batch's
   *                                current space (see pipelineable_operator_data).
   * @param stream                  CUDA stream available for any data-movement
   *                                kernels triggered by preparation.
   * Throws on failure.
   * pipelineable_operator_data rethrows rmm::out_of_memory after logging,
   * and throws sirius::internal_exception for unrecoverable preparation errors.
   *
   * The default implementation is a no-op appropriate for operator_data subclasses
   * that own no data requiring locking and need no per-task setup.
   * Override when either condition changes.
   */
  virtual void prepare_for_processing(
    const ::cucascade::memory::memory_space* requested_memory_space, ::cuda::stream_ref stream) {};

  /**
   * @brief Estimate the uncompressed GPU memory footprint of this data.
   *
   * Used by the reservation system to size memory reservations before a task
   * executes. The default returns 0, which is appropriate for metadata-only
   * subclasses (e.g. parquet_metadata_input). Subclasses that carry or
   * represent GPU-resident data should override to return a meaningful estimate.
   */
  [[nodiscard]] virtual std::size_t get_estimated_size_in_bytes() const { return 0; }

  /**
   * @brief Summarize where this data currently lives, for telemetry.
   *
   * Returns a '+'-joined set of memory tiers in tier order (e.g. "GPU+HOST"),
   * "SOURCE" for fresh reads from a datasource, or "UNKNOWN" when the subclass
   * cannot tell (the default).
   */
  [[nodiscard]] virtual std::string get_origin_tiers() const { return "UNKNOWN"; }

  /**
   * @brief Estimate the transient working set needed to materialize this data.
   *
   * Defaults to the data size. Inputs that materialize additional transient
   * data can override this without changing the execution-history basis.
   */
  [[nodiscard]] virtual std::size_t get_estimated_working_set_size_in_bytes() const
  {
    return get_estimated_size_in_bytes();
  }

  /**
   * @brief Whether a task on this data stays out of the pipeline's memory history.
   *
   * The history predicts a task's peak memory from the size of its input. A task whose peak is
   * set by something else says true: its operators size it with
   * no_history_peak_memory_estimate() each time it runs, and its peak is not recorded for the
   * tasks that follow. Its output still counts toward the pipeline's totals.
   */
  [[nodiscard]] virtual bool exclude_from_memory_history() const noexcept { return false; }

  /**
   * @brief Record the GPU this data should be processed on.
   *
   * Set upstream of task creation when the producer of this data has already
   * chosen a device — e.g. the scan manager round-robins fresh-read scan
   * splits across the available GPUs and stamps the chosen device here. The
   * task creator reads this back via @ref get_preferred_device_id and forwards
   * it onto the pipeline task so the scheduler dispatches the task to that GPU.
   */
  void set_preferred_device_id(int device_id) { _preferred_device_id = device_id; }

  /**
   * @brief The GPU this data was assigned to, or std::nullopt when no producer
   *        expressed a preference (the task creator then falls back to its own
   *        locality heuristics).
   */
  [[nodiscard]] std::optional<int> get_preferred_device_id() const { return _preferred_device_id; }

  /// Lets a task input shrink its own working set before the retry of a task that ran out of GPU
  /// memory. Called by the GPU pipeline executor's reschedule path on the input object that will
  /// be retried; not called when the task ran out of pinned HOST staging, which a smaller GPU
  /// working set does not help. Returns true if it shrank; the retry then keeps the reservation
  /// floor it had before this OOM instead of raising it. A pipelineable input's read-only locks
  /// from prepare_for_processing() are released before the call, so an override may lock, spill
  /// or drop its batches; other holders of a batch may still have it locked. Default: false (the
  /// input never shrinks).
  virtual bool shrink_for_retry() { return false; }

 private:
  // Optional while constructing an input; overwritten for each task invocation,
  // including after row-preserving materialization or a downstream task boundary.
  std::optional<delivery_metadata> _delivery;
  std::stop_token _preparation_stop;
  /// Producer-assigned device preference; nullopt until set_preferred_device_id.
  std::optional<int> _preferred_device_id;
};

/**
 * @brief Operator data carrying data batches for pipeline execution.
 *
 * Holds batch pointers and, once prepared, read-only accessors for the same batches.
 *
 * prepare_for_processing() locks idle batches and stores the result in
 * _prepared. A projected view can keep the readers alive
 * on this thread after remove_read_only_lock() drops the input's reference.
 */
class pipelineable_operator_data : public operator_data {
 public:
  pipelineable_operator_data()
  {
    _data_batches = std::vector<std::shared_ptr<::cucascade::data_batch>>();
  }
  explicit pipelineable_operator_data(
    std::vector<std::shared_ptr<::cucascade::data_batch>> data_batches,
    std::optional<std::size_t> position = std::nullopt)
    : _data_batches(std::move(data_batches)), _position(position)
  {
  }

  /// Logical destination position; may describe a multi-batch merge input.
  [[nodiscard]] std::optional<std::size_t> get_position() const { return _position; }

  /**
   * @brief IDs of the non-null input batches in input order, as constructed.
   *
   * The IDs survive every row-preserving replacement: preparation, which may replace a batch with a
   * cross-GPU clone that has a new ID; `with_batches_preserving_rows`; and task retries, which
   * reuse this object. `dynamic_filter_publication_session` uses them to deduplicate contributions.
   */
  [[nodiscard]] std::vector<std::uint64_t> original_batch_ids() const;

  /**
   * @brief Whether every row of each Parquet row group behind these batches is in one batch.
   *
   * Set by a Parquet scan, whose batches hold whole row groups, and kept by operators that drop
   * rows or columns but never move a row to another batch. A row-preserving replacement keeps it.
   */
  [[nodiscard]] bool whole_row_groups() const noexcept { return _whole_row_groups; }
  void set_whole_row_groups(bool whole) noexcept { _whole_row_groups = whole; }

  /**
   * @brief Returns a new task input of the same type that holds @p batches in place of this one's
   * batches.
   *
   * Late materialization calls this just before an operator runs, to swap each input batch for one
   * with its deferred columns filled in. The rows and their order stay the same, so everything this
   * task input records about those rows still holds, and the new task input keeps it:
   * - its subtype and the subtype's fields, such as a partition index, a scan receipt, or a cross
   *   join slice;
   * - the original batch ID at each position, which dynamic-filter publication uses to drop
   *   duplicate contributions (a batch replaced twice keeps the first ID);
   * - the preferred device.
   *
   * Call it only when each new batch holds the same rows, in the same order, as the batch it
   * replaces. An operator that adds, drops, or reorders rows must build a new plain task input.
   * Subtypes with fields of their own override it to carry those fields over.
   *
   * @param batches One replacement per current batch, at the same position: null exactly where the
   *                current batch is null
   * @return The new task input; this one is unchanged
   * @throws std::invalid_argument if @p batches does not line up with the current batches
   */
  [[nodiscard]] virtual std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const;

  [[nodiscard]] operator_data_type get_type() const override
  {
    return operator_data_type::PIPELINEABLE;
  }

  /**
   * @brief Get idle data batch pointers, lazily populating from read-only batches if needed.
   */
  [[nodiscard]] const std::vector<std::shared_ptr<::cucascade::data_batch>>& get_data_batches()
    const;

  using readers = std::vector<::cucascade::read_only_data_batch>;

  /**
   * @brief Get owning read handles. Copying a prepared handle takes another shared lock.
   * Use read_only_batch_view() to inspect batches already locked by this thread.
   */
  [[nodiscard]] readers get_read_only_batches() const;

  /// An escaping projection shares only this prepared reader on its producer
  /// thread. An idle input instead transfers its transient lock to the view.
  [[nodiscard]] std::shared_ptr<readers::value_type const> share_prepared_reader(
    std::size_t index) const;

  /// Read a non-null output slot. Prefer its own lock, then an alias in the
  /// input. The caller retains any newly acquired readers through GPU completion.
  [[nodiscard]] readers::value_type const& read_output_batch(
    std::size_t index, pipelineable_operator_data const* input, readers& transient) const;

  /// Borrow a prepared reader, or take a temporary lock just for this visit.
  /// Keep original indices for sparse inputs and stop at the first false result.
  template <typename Visit>
  void visit_readers(Visit visit) const
  {
    for (std::size_t i = 0; i < _data_batches.size(); ++i) {
      if (!_data_batches[i]) continue;
      if (!_prepared.empty()) {
        if (!visit(i, prepared_reader(i))) return;
      } else if (!visit(i, _data_batches[i]->to_read_only())) {
        return;
      }
    }
  }

  template <typename Visit>
  void for_each_reader(Visit visit) const
  {
    visit_readers([&](std::size_t, auto const& ro) {
      visit(ro);
      return true;
    });
  }

  /// The returned range borrows the prepared readers or the caller's transient
  /// storage. Do not retain an element reference across promotion of that slot.
  [[nodiscard]] auto read_only_batch_view(readers& transient) const
  {
    if (_prepared.empty()) transient = get_read_only_batches();
    auto const count = _prepared.empty() ? transient.size() : _prepared.size();
    return std::views::iota(std::size_t{0}, count) |
           std::views::transform([this, &transient](std::size_t i) -> readers::value_type const& {
             return _prepared.empty() ? transient[i] : prepared_reader(i);
           });
  }

  /**
   * @brief Forward the same batches in a plain payload, retaining their read locks.
   *
   * Shares prepared read handles, or acquires read handles if this payload is unprepared, before
   * returning. Replacing the input with this output therefore leaves no gap in protection against
   * conversion. The output owns its locks until remove_read_only_lock() or destruction.
   * Both forwarding overloads require dense input and output, like preparation.
   * @param position Logical output position; nullopt discards input ordering.
   */
  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> forward_with_read_only_locks(
    std::optional<std::size_t> position) const;

  /**
   * @brief Output of @p batches, some of which this payload forwards, holding a read handle for
   * each.
   *
   * A forwarded batch keeps this payload's handle, as in the overload above; any other batch (one
   * the operator just produced) gets a new handle.
   */
  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> forward_with_read_only_locks(
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches,
    std::optional<std::size_t> position) const;

  /// Drop this input's reference to the prepared readers.
  void remove_read_only_lock() { _prepared.clear(); }

  /**
   * @brief Lock all data batches for processing in the requested memory space.
   *
   * Iterates over all idle batches and locks (or converts then locks) each one,
   * storing the results in _prepared. Throws sirius::internal_exception
   * if any batch pointer is null or any batch fails to lock. Propagates rmm::out_of_memory.
   */
  void prepare_for_processing(const ::cucascade::memory::memory_space* requested_memory_space,
                              ::cuda::stream_ref stream) override;

  [[nodiscard]] std::size_t get_estimated_size_in_bytes() const override
  {
    std::size_t total = 0;
    for_each_reader([&](auto const& ro) {
      if (!ro.get_data()) { return; }
      total = memory::saturating_add(total, ro.get_data()->get_uncompressed_data_size_in_bytes());
    });
    return total;
  }

  [[nodiscard]] std::string get_origin_tiers() const override
  {
    std::array<bool, static_cast<std::size_t>(::cucascade::memory::Tier::SIZE)> present{};
    for_each_reader([&](auto const& ro) {
      if (!ro.get_data()) { return; }
      auto tier = static_cast<std::size_t>(ro.get_current_tier());
      if (tier < present.size()) { present[tier] = true; }
    });
    std::string result;
    for (std::size_t i = 0; i < present.size(); ++i) {
      if (!present[i]) { continue; }
      if (!result.empty()) { result += '+'; }
      result += tier_display_name(static_cast<::cucascade::memory::Tier>(i));
    }
    return result.empty() ? "UNKNOWN" : result;
  }

  /// Default true. When false, prepare_for_processing locks each batch in its current tier
  /// (no conversion, no cross-GPU clone) and the task's
  /// get_estimated_bytes_to_materialize_input skips it.
  void set_materialize_on_gpu(bool v) noexcept { _materialize_on_gpu = v; }
  [[nodiscard]] bool materializes_on_gpu() const noexcept { return _materialize_on_gpu; }

 protected:
  /**
   * @brief Takes the row identity of @p source, whose batches this payload's batches replace
   * position by position.
   *
   * Copies the preferred device and the materialize flag, and records, for each position whose
   * batch ID differs, the original ID @p source reports for that position. Used by every
   * `with_batches_preserving_rows` implementation, which therefore sets neither itself.
   *
   * @throws std::invalid_argument if the two payloads do not hold non-null batches at the same
   * positions
   */
  void adopt_row_identity(pipelineable_operator_data const& source);

 private:
  /// The original ID of the batch at each position; unspecified where the batch is null.
  [[nodiscard]] std::vector<std::uint64_t> original_ids_by_position() const;

  std::vector<std::shared_ptr<::cucascade::data_batch>> _data_batches;
  std::optional<std::size_t> _position;
  /// (position, original ID) of each batch that a row-preserving replacement swapped for a batch
  /// with another ID; usually empty.
  std::vector<std::pair<std::size_t, std::uint64_t>> _replaced_batch_ids;
  // Empty for idle input. Otherwise all batches are non-null, with one
  // slot at its original index. Only a reader that escapes needs a control block.
  using shared_reader = std::shared_ptr<readers::value_type const>;
  using reader_slot   = std::variant<readers::value_type, shared_reader>;
  mutable std::vector<reader_slot> _prepared;
  [[nodiscard]] readers::value_type const& prepared_reader(std::size_t i) const
  {
    auto const& slot = _prepared[i];
    if (auto* ro = std::get_if<readers::value_type>(&slot)) return *ro;
    return *std::get<shared_reader>(slot);
  }
  [[nodiscard]] std::size_t find_batch(cucascade::data_batch const* batch, std::size_t hint) const;
  bool _whole_row_groups{false};
  /// See set_materialize_on_gpu().
  bool _materialize_on_gpu{true};
};

/// Output of a row router. Each batch has its own destination; omitted empty slices retain IDs.
class routed_operator_data : public pipelineable_operator_data {
 public:
  routed_operator_data(std::vector<std::shared_ptr<cucascade::data_batch>> batches,
                       std::vector<std::size_t> destinations,
                       std::optional<std::size_t> position = std::nullopt)
    : pipelineable_operator_data(std::move(batches), position),
      _destinations(std::move(destinations))
  {
    if (get_data_batches().size() != _destinations.size()) {
      throw std::invalid_argument("routed_operator_data: destination/batch count mismatch");
    }
  }
  [[nodiscard]] std::vector<std::size_t> const& destinations() const { return _destinations; }
  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches) const override
  {
    auto replacement = std::make_unique<routed_operator_data>(std::move(batches), _destinations);
    replacement->adopt_row_identity(*this);
    return replacement;
  }

 private:
  std::vector<std::size_t> _destinations;
};

/**
 * @brief Operator data with partition index for partitioned pipeline execution.
 *
 * Extends pipelineable_operator_data to include partition index information,
 * used by partition-aware operators (partition, concat, etc.).
 */
class partitioned_operator_data : public pipelineable_operator_data {
 public:
  partitioned_operator_data() = default;

  /// Partition `partition_idx` of an exchange placed by `placement`. When the placement pins the
  /// partition to a GPU, that GPU becomes this data's preferred device, so the task creator puts
  /// every task of the partition on it (cuco hash tables must stay on one device).
  /// @throws std::invalid_argument if `partition_idx >= placement.num_partitions()`.
  partitioned_operator_data(std::vector<std::shared_ptr<::cucascade::data_batch>> data_batches,
                            std::size_t partition_idx,
                            partition_placement const& placement,
                            std::optional<std::size_t> position = std::nullopt)
    : pipelineable_operator_data(std::move(data_batches), position), _partition_idx(partition_idx)
  {
    if (partition_idx >= placement.num_partitions()) {
      throw std::invalid_argument("partitioned_operator_data: partition " +
                                  std::to_string(partition_idx) + " is outside a placement of " +
                                  std::to_string(placement.num_partitions()) + " partitions");
    }
    if (auto const device = placement.device_for(partition_idx)) {
      set_preferred_device_id(*device);
    }
  }

  /// Partitioned data with no index and no preferred device: the task creator places the task on
  /// the GPU already holding the data. Used when a consumer produced a single partition, where no
  /// cross-task device agreement is required.
  explicit partitioned_operator_data(
    std::vector<std::shared_ptr<::cucascade::data_batch>> data_batches,
    std::optional<std::size_t> position = std::nullopt)
    : pipelineable_operator_data(std::move(data_batches), position)
  {
  }

  [[nodiscard]] operator_data_type get_type() const override
  {
    return operator_data_type::PARTITIONED;
  }

  /**
   * @brief Get the partition index.
   * @return The partition index, or std::nullopt when this data carries none — which means
   *         "place by data affinity", not "partition 0".
   */
  [[nodiscard]] std::optional<std::size_t> get_partition_idx() const { return _partition_idx; }

  /// Keeps the partition index; see `pipelineable_operator_data::with_batches_preserving_rows`.
  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const override;

 protected:
  /// Takes the row identity and the partition index of @p source.
  void adopt_partition_identity(partitioned_operator_data const& source);

 private:
  std::optional<std::size_t> _partition_idx;
};

/**
 * @brief Input statistics passed to no_history_peak_memory_estimate().
 *
 * Carries the dimensions that operator overrides typically condition on: the
 * number of input batches, the total uncompressed byte count, and the runtime
 * type of the operator_data feeding the task (so overrides can branch on the
 * concrete input shape without a dynamic_cast).
 */
struct input_stats {
  std::size_t num_batches = 0;
  std::size_t bytes       = 0;
  operator_data_type type = operator_data_type::BASE;
  /// Mirrors @ref operator_data::is_resident on the data that fed this task,
  /// captured at stats-build time. Used by sirius_gpu_scan_operator's memory
  /// estimate to skip the decode-expansion factor on already-resident inputs.
  bool resident = false;
  /// Transient working set needed to materialize the input. Defaults to zero
  /// for callers that only provide the historical byte basis.
  std::size_t working_set_bytes = 0;
  /// Whether scan normalization will cast a selected column of the resident scan input.
  bool needs_carrier_conversion = false;
  /// Exact bytes of the destinations those casts allocate (see
  /// scan_operator_input::conversion_destination_bytes). Zero means unknown; the scan estimate
  /// then keeps its conservative maximum-expansion bound.
  std::size_t conversion_destination_bytes = 0;
};

//! sirius_physical_operator is the base class of the physical operators present in the
//! execution plan
class sirius_physical_operator {
 public:
  static constexpr const SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::INVALID;
  //! Sentinel for `operator_id` before `pipeline::assign_operator_ids` numbers the plan.
  //! Operators are constructed without an id so that two queries can build their plans
  //! concurrently; ids are stamped in a single pass once the plan is complete.
  static constexpr size_t invalid_operator_id = std::numeric_limits<size_t>::max();

 public:
  sirius_physical_operator(SiriusPhysicalOperatorType type,
                           duckdb::vector<sirius::logical_type> types,
                           std::size_t estimated_cardinality)
    : type(type), types(std::move(types)), estimated_cardinality(estimated_cardinality)
  {
  }
  sirius_physical_operator() {}
  virtual ~sirius_physical_operator() {}

  //! The physical operator type. Default-initialized to INVALID for the test-only default
  //! ctor — type-dispatch sites (e.g. the pipeline converter's CTE fan-out check) read it
  //! on default-constructed operators, so it must not be indeterminate.
  SiriusPhysicalOperatorType type = SiriusPhysicalOperatorType::INVALID;
  //! The set of children of the operator (operators that feed data _into_ the current operator)
  duckdb::vector<duckdb::unique_ptr<sirius_physical_operator>> children;
  //! The types returned by this physical operator
  duckdb::vector<sirius::logical_type> types;
  //! The estimated cardinality of this physical operator
  std::size_t estimated_cardinality;
  //! The unique ID of this operator within its query. Stamped by
  //! `pipeline::assign_operator_ids` after plan construction completes; read it through
  //! `get_operator_id()`, which rejects the unassigned sentinel.
  size_t operator_id = invalid_operator_id;

  //! Lock for concurrent access to operator state
  std::mutex lock;

 public:
  virtual std::string get_name() const;

  virtual std::string params_to_string() const { return ""; }

  //! What the operator adds to its pipeline's Quent declaration, under its name and id there;
  //! nullopt for nothing.
  [[nodiscard]] virtual std::optional<quent::DynamicAttributes> telemetry_attributes() const
  {
    return std::nullopt;
  }

  virtual std::string to_string() const;

  void print() const;

  virtual duckdb::vector<duckdb::const_reference<sirius_physical_operator>> get_children() const;

  //! Return a vector of the types that will be returned by this operator
  const duckdb::vector<sirius::logical_type>& get_types() const { return types; }

  //! Whether `get_types()` describes the batches returned directly by execute(). Most operators
  //! materialize their declared logical schema. Structural pass-through stages may instead carry
  //! a different runtime schema; those operators must opt out so the task-level diagnostic does
  //! not compare unrelated schemas.
  [[nodiscard]] virtual bool declared_output_schema_is_runtime_schema() const noexcept
  {
    return true;
  }

  //! Return the optional physical output schema. Empty means the native schema derived from
  //! get_types().
  [[nodiscard]] const std::vector<cudf::data_type>& get_physical_types() const noexcept
  {
    return _physical_types;
  }

  [[nodiscard]] bool has_physical_overrides() const noexcept { return !_physical_types.empty(); }

  /// The owning pipeline supplies query policy; standalone operators use fixed defaults.
  [[nodiscard]] expression_query_policy expression_policy() const noexcept;
  [[nodiscard]] const sirius::operator_params& operator_options() const noexcept;

  [[nodiscard]] bool like_swar_fastpath_enabled() const noexcept;

  [[nodiscard]] std::shared_ptr<expression_query_caches const> expression_caches() const noexcept;

  //! Install a complete physical output schema. Callers must supply one entry per logical column;
  //! keeping this invariant local prevents a partial sidecar from silently shifting columns.
  void set_physical_types(std::vector<cudf::data_type> schema)
  {
    if (!schema.empty() && schema.size() != types.size()) {
      throw internal_exception("physical schema width {} does not match logical schema width {}",
                               schema.size(),
                               types.size());
    }
    _physical_types = std::move(schema);
  }

  //! Return the optional per-column alternate carriers. A column with an entry may arrive, batch
  //! by batch, in either its expected carrier or this one. Empty means no column has one.
  [[nodiscard]] const std::vector<std::optional<cudf::data_type>>& get_alternate_physical_types()
    const noexcept
  {
    return _alternate_physical_types;
  }

  //! Whether @p type is the alternate carrier recorded for output column @p column. STRING is the
  //! alternate of every DICTIONARY32 carrier without a record: a dictionary carrier is a hint.
  [[nodiscard]] bool is_alternate_physical_type(std::size_t column,
                                                cudf::data_type type) const noexcept
  {
    if (column < _physical_types.size() &&
        _physical_types[column].id() == cudf::type_id::DICTIONARY32 &&
        type.id() == cudf::type_id::STRING) {
      return true;
    }
    return column < _alternate_physical_types.size() && _alternate_physical_types[column] == type;
  }

  //! Install the per-column alternate carriers, one entry per logical column, or none.
  void set_alternate_physical_types(std::vector<std::optional<cudf::data_type>> schema)
  {
    if (!schema.empty() && schema.size() != types.size()) {
      throw internal_exception(
        "alternate physical schema width {} does not match logical schema width {}",
        schema.size(),
        types.size());
    }
    _alternate_physical_types = std::move(schema);
  }

  //! Get the unique operator ID.
  //! Throws if the plan was not numbered by `pipeline::assign_operator_ids`. An unassigned
  //! id would otherwise silently collide in the operator-id-keyed maps (repositories,
  //! task-creator global states) and mis-route data, so this fails loudly in every build.
  size_t get_operator_id() const
  {
    if (operator_id == invalid_operator_id) {
      throw sirius::internal_exception(
        "sirius_physical_operator::get_operator_id: operator '{}' has no id assigned; "
        "pipeline::assign_operator_ids must run over the plan before execution",
        get_name());
    }
    return operator_id;
  }

  //! Whether this operator has been numbered yet.
  [[nodiscard]] bool has_operator_id() const noexcept { return operator_id != invalid_operator_id; }

  //! Bundle this operator's telemetry attribution (context + producing pipeline)
  //! for passing to the data_batch factories. Returns {nullptr, nil-UUID} if this
  //! operator has no pipeline set.
  [[nodiscard]] telemetry::batch_telemetry_info batch_telemetry() const;

  //! The late-materialization half this operator carries, if any. Both are empty on every
  //! operator unless `enable_late_materialization` is on AND the pair installed; they are written
  //! once, at query prepare, before any task runs, and only read from then on.
  //!
  //! A scan carries the producing half (stop emitting these positions' values) and its port
  //! carries the consuming half (put them back). Stamped only by
  //! `planner::install_deferral`, which writes both or neither — an operator holding one half
  //! alone either loses the data or corrupts a batch that was already correct.
  [[nodiscard]] late_mat::deferred_scan_output const& deferred_output() const noexcept
  {
    return _deferred_output;
  }
  [[nodiscard]] late_mat::port_materialize_directive const& port_directive() const noexcept
  {
    return _port_directive;
  }

  //! This operator's parent in the physical plan tree, or nullptr at the root. Stamped by
  //! `sirius_physical_plan_generator::set_parent_ops` after plan generation completes.
  [[nodiscard]] sirius_physical_operator* get_parent_op() const noexcept { return _parent_op; }

  virtual bool equals(const sirius_physical_operator& other) const { return false; }

  virtual void verify();
  /** @brief Return the receiving port for @p producer; the default is `"default"`. */
  [[nodiscard]] virtual std::string_view input_port_for(
    sirius_physical_operator const& producer) const;

  /**
   * @brief Return the input barrier; the default is FULL except for ORDER_BY and SORT_KEY_SAMPLE
   * producers.
   */
  [[nodiscard]] virtual MemoryBarrierType input_barrier_for(
    sirius_physical_operator const& producer) const;

  /// Override to have an input port's batches left where they lie, or its repository spilled
  /// earlier or later than the others. Read once per port, at materialize_repository_wiring.
  /// Default: {} (materialize on the GPU, priority 0).
  [[nodiscard]] virtual port_residency_policy input_residency_policy(std::string_view port_id) const
  {
    return {};
  }

 public:
  // Operator interface

  /**
   * @brief Estimate peak GPU memory for this operator when no execution history is available.
   *
   * Called by gpu_pipeline_task::get_estimated_reservation_size_info() on the first task
   * execution for a pipeline (before any history records exist). The default is 2× the
   * input bytes, matching the historical fallback. Overrides may return a lower value for
   * operators that are known to be pass-throughs under certain conditions (e.g. concat with
   * a single batch, or partition with a single partition), or a higher value for operators
   * that expand input significantly (e.g. decompressing parquet).
   *
   * A return value of 0 means "no additional peak memory expected"; the caller will fall
   * back to the 2× default when every operator in the pipeline returns 0.
   *
   * @param stats  Batch count and total input bytes for the task about to run.
   * @return Estimated peak GPU bytes this operator will allocate.
   */
  [[nodiscard]] virtual std::size_t no_history_peak_memory_estimate(const input_stats& stats) const
  {
    return memory::saturating_mul(stats.bytes, 2);
  }

  /// Local effect on logical row order: establish, discard, or preserve the input sequence.
  /// Every concrete operator must make this decision explicitly; pipeline roles are irrelevant.
  [[nodiscard]] virtual sirius::OrderPreservationType output_order_preservation() const = 0;

  /// Resolve the output order of this plan subtree, following order-preserving operators.
  /// INSERTION_ORDER at a leaf denotes an input sequence supplied outside this tree, not a
  /// guarantee that batches have positions. This analysis does not consult session settings.
  [[nodiscard]] sirius::OrderPreservationType output_order() const;

  virtual std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                                 ::cuda::stream_ref stream);

 public:
  // Source interface
  virtual bool is_source() const { return false; }

  // Data-size estimator hooks. nullopt means unavailable; see
  // docs/super-sirius/data-size-estimation.md.

  /// Whole-query leaf input in `pipeline_memory_history::input_basis` units.
  [[nodiscard]] virtual std::optional<std::size_t> total_source_input_bytes() const
  {
    return std::nullopt;
  }

  /// Whole-query leaf output, used unscaled only when @ref total_source_input_bytes is nullopt.
  /// Planner-based overrides must floor totals at emitted bytes; results are `planner_derived`.
  [[nodiscard]] virtual std::optional<std::size_t> total_source_output_bytes() const
  {
    return std::nullopt;
  }

  /// Fan-in port that drives output volume. Must pair with @ref consumed_primary_input_bytes.
  [[nodiscard]] virtual std::optional<std::string_view> primary_input_port() const
  {
    return std::nullopt;
  }

  /// Bytes processed from @ref primary_input_port, counted at task entry once per distinct batch.
  [[nodiscard]] virtual std::optional<std::size_t> consumed_primary_input_bytes() const
  {
    return std::nullopt;
  }

 public:
  // Sink interface
  virtual void sink(const operator_data& input_data, ::cuda::stream_ref stream);

  //! An operator is a pipeline sink iff its tree parent is a PARTITION, BUILD_FILTER, or
  //! DENSE_COUNT_JOIN — computed from `_parent_op` from the final tree. Those parents consume a
  //! child's output through a repository, so the child terminates its own pipeline. Unconditional
  //! sinks (e.g. HGB, SORT_KEY_SAMPLE, MERGE ops, CONCAT, PARTITION, DENSE_COUNT_JOIN) override
  //! to `true`; SORT_SAMPLE and an ORDER_BY under a SORT_KEY_SAMPLE override to `false`.
  virtual bool is_sink() const
  {
    return _parent_op != nullptr &&
           (_parent_op->type == SiriusPhysicalOperatorType::PARTITION ||
            _parent_op->type == SiriusPhysicalOperatorType::BUILD_FILTER ||
            _parent_op->type == SiriusPhysicalOperatorType::DENSE_COUNT_JOIN);
  }

 public:
  // Pipeline construction
  virtual duckdb::vector<duckdb::const_reference<sirius_physical_operator>> get_sources() const;

  //! Build the pipelines for the operator
  virtual void build_pipelines(pipeline::sirius_pipeline& current,
                               pipeline::sirius_meta_pipeline& meta_pipeline);

  //! Called when the pipeline this operator belongs to finishes. Sets finalized=true, then
  //! dispatches to on_finalize_operator(), then to each finalize listener. Do not override this;
  //! override on_finalize_operator().
  void finalize_operator()
  {
    finalized.store(true);
    on_finalize_operator();
    for (auto const& listener : _finalize_listeners) {
      listener();
    }
  }

  //! Adds @p listener, which finalize_operator() calls after on_finalize_operator(). Register it
  //! while planning; it runs under the pipeline's status lock, so it must not block or throw.
  void add_finalize_listener(std::function<void()> listener)
  {
    _finalize_listeners.push_back(std::move(listener));
  }

  //! True after finalize_operator() has been called on this operator.
  std::atomic<bool> finalized = false;

 protected:
  //! Override this instead of finalize_operator() to perform cleanup when a pipeline finishes.
  virtual void on_finalize_operator() {}

 public:
  template <class TARGET>
  TARGET& Cast()
  {
    // TODO(amin) this is buggy code
    if (TARGET::TYPE != SiriusPhysicalOperatorType::INVALID && type != TARGET::TYPE) {
      throw internal_exception(
        "Failed to cast physical operator to type - physical operator type mismatch");
    }
    return reinterpret_cast<TARGET&>(*this);
  }

  template <class TARGET>
  const TARGET& Cast() const
  {
    if (TARGET::TYPE != SiriusPhysicalOperatorType::INVALID && type != TARGET::TYPE) {
      throw internal_exception(
        "Failed to cast physical operator to type - physical operator type mismatch");
    }
    return reinterpret_cast<const TARGET&>(*this);
  }

  struct port {
    MemoryBarrierType type;
    /// May be NULL for dependency-only ports that carry no data flow (e.g., "dependency").
    /// Null repos are treated as "empty, not data-gating" by the base-class port handling methods
    /// (get_next_task_hint, get_next_task_input_data, all_ports_empty, push_data_batch).
    ::cucascade::shared_data_repository* repo;
    std::shared_ptr<pipeline::sirius_pipeline> src_pipeline;
    std::shared_ptr<pipeline::sirius_pipeline> dest_pipeline;
    //! A UUID for a port on an operator at the beginning of a
    // pipeline. This port receives data from a prior pipeline,
    // forming an incoming edge from that pipeline.
    quent::Uuid source_port_uuid{quent::now_v7()};
    /// Copied from input_residency_policy(port_id) at wiring time. Default {}.
    port_residency_policy residency{};
  };

  /// Describes a downstream operator's port to which data is pushed
  struct next_port_info {
    //! The downstream operator that receives data batches from this sink
    sirius_physical_operator* next_operator;
    //! The port name on the downstream operator to push data into
    std::string_view next_operator_port_name;
    //! A UUID to encode the concept of a pseudo port, to conform to the model of quent,
    // that sits on an operator, at the end of a pipeline, sending data to a downstream
    // pipeline's first operator's receiving port, forming a directed edge from the current
    // operator's pipeline to the next_operator's pipeline:
    // ┌─ pipeline A ──────────────────┐  ┌─ pipeline B ──────────────────┐
    // │          ┌─ last op ───────┐  │  │  ┌─ first op ──────┐          │
    // │ ┌────┐   │ ┌─ pseudo ┐     │  │  │  │     ┌─ port ─┐  │   ┌────┐ │
    // │ │ op │...│ │        *───────────────────────▶      │  │...│ op │ │
    // │ └────┘   │ └─ port ──┘     │  │  │  │     └────────┘  │   └────┘ │
    // │          └─────────────────┘  │  │  └─────────────────┘          │
    // └───────────────────────────────┘  └───────────────────────────────┘
    quent::Uuid pseudo_sink_port_uuid;
  };

  /**
   * @brief Publishes @p batch to an explicit destination after observing its arrival.
   */
  virtual void push_data_batch_partitioned(std::string_view port_id,
                                           std::shared_ptr<cucascade::data_batch> batch,
                                           std::size_t partition_idx);

  void push_data_batch_at_position(std::string_view port_id,
                                   std::shared_ptr<::cucascade::data_batch> batch,
                                   std::size_t position,
                                   std::size_t partition_idx = 0);

  /// Publish to destination zero after on_input_batch_pushed observes the batch.
  void push_data_batch(std::string_view port_id, std::shared_ptr<::cucascade::data_batch> batch);
  //! Add a port to the operator
  void add_port(std::string_view port_id, std::unique_ptr<port> p);
  //! Look up a port, or nullptr if absent. Use @ref get_port when absence is an error.
  [[nodiscard]] port* try_get_port(std::string_view port_id);
  [[nodiscard]] const port* try_get_port(std::string_view port_id) const;
  //! Look up a port; throws if absent.
  port* get_port(std::string_view port_id);
  //! Get all ports from the operator
  std::vector<std::string_view> get_port_ids();
  //! Ports in ownership order. Allocation-free, and reaches each port without the per-name
  //! map lookup get_port_ids() implies.
  [[nodiscard]] const std::list<std::unique_ptr<port>>& get_ports() const { return _ports_list; }
  //! Check if the source pipeline is finished
  bool is_source_pipeline_finished();
  //! Returns true if any FULL-barrier port has src_pipeline == src
  bool has_full_barrier_from(const pipeline::sirius_pipeline* src) const;
  //! Add a next port after sink
  void add_next_port_after_sink(next_port_info port_info);
  //! Get the next ports after sink
  const std::vector<sirius_physical_operator::next_port_info>& get_next_ports_after_sink() const;

  //! Get the next task hint
  virtual std::optional<task_creation_hint> get_next_task_hint();

  /// \brief check if there are more tasks to create
  /// \note not necessarily ready to create at the moment
  /// the function is called
  virtual bool can_create_more_tasks() const
  {
    // WSM TODO implement this
    throw std::runtime_error("can_create_more_tasks not implemented for operator " + get_name());
    return true;
  }

  /// \brief check if this operator has exhausted its limit, allowing the pipeline to finish early
  virtual bool is_limit_exhausted() const { return false; }

  /// \brief Whether this operator caps pipeline output regardless of input volume.
  /// True before the cap binds; the data-size estimator will not extrapolate through it.
  [[nodiscard]] virtual bool caps_pipeline_output() const { return false; }

  //! Get the input batch
  virtual std::unique_ptr<operator_data> get_next_task_input_data();

  //! Check if all ports are empty
  [[nodiscard]] virtual bool all_ports_empty();

  //! Check if the pipeline is finished
  bool check_pipeline_finished();

  //! Get pipeline
  std::shared_ptr<pipeline::sirius_pipeline> get_pipeline() const noexcept;

  virtual void set_pipeline(std::shared_ptr<pipeline::sirius_pipeline> pipeline);

 protected:
  /**
   * @brief Observes a batch pushed into port @p port_id, inside the pushing task, before the batch
   * becomes poppable.
   *
   * An override must not wait for a batch lock or access device data. `sirius_physical_partition`
   * uses the hook to certify dynamic-filter input. An engine-invariant failure may throw before the
   * batch is added. The default does nothing.
   */
  virtual void on_input_batch_pushed(std::string_view port_id, ::cucascade::data_batch& batch);

  std::shared_ptr<pipeline::sirius_pipeline> _pipeline;
  //! Lookup map: port name -> raw pointer into _ports_list (never owns)
  std::unordered_map<std::string, port*> ports;
  //! Ownership container for ports, kept sorted by src_pipeline->get_pipeline_id().
  //! std::list is used intentionally: its nodes have stable addresses, so raw pointers
  //! in `ports` are never invalidated by insertions.
  std::list<std::unique_ptr<port>> _ports_list;
  //! The next operators to be executed after this operator when it is used as a sink
  std::vector<sirius_physical_operator::next_port_info> next_port_after_sink;
  //! The parent of this operator in the plan tree; nullptr at the root or before linking.
  //! Set only by the plan generator via the private `set_parent_op()` (friend access).
  sirius_physical_operator* _parent_op = nullptr;

 private:
  //! Optional physical cuDF carrier schema for this operator's output. SQL semantics always use
  //! `types`; an empty vector means every column uses its native carrier. This sidecar lets scan
  //! materialization keep bounded integer and fixed-point DECIMAL values narrow without lying
  //! about their logical type. Private so the complete-or-absent invariant enforced by
  //! set_physical_types() cannot be bypassed by direct assignment.
  std::vector<cudf::data_type> _physical_types;
  //! Optional second carrier per output column, for columns whose carrier varies between batches
  //! (a wide integer SUM's partials are INT64 or DECIMAL128). See set_alternate_physical_types().
  std::vector<std::optional<cudf::data_type>> _alternate_physical_types;

  //! See `deferred_output()` / `port_directive()`. Private and written through one friend, so
  //! the two halves cannot be installed apart.
  late_mat::deferred_scan_output _deferred_output;
  late_mat::port_materialize_directive _port_directive;

  //! See add_finalize_listener().
  std::vector<std::function<void()>> _finalize_listeners;

  //! Restricted to the plan generator so parent pointers stay immutable post-plan-gen.
  void set_parent_op(sirius_physical_operator* parent_op) noexcept { _parent_op = parent_op; }

  friend class ::sirius::planner::sirius_physical_plan_generator;
  friend bool ::sirius::planner::install_deferral(sirius_physical_operator&,
                                                  sirius_physical_operator&,
                                                  late_mat::defer_pair);
  //! The same complete-or-absent contract for a rider joining an installed
  //! ride: it writes the rider's scan half and the port's merged directive, or
  //! neither.
  friend bool ::sirius::planner::install_rider(sirius_physical_operator&,
                                               sirius_physical_operator&,
                                               late_mat::defer_pair);
  //! The one deferral with no second half: see planner::install_count_deferral.
  friend bool ::sirius::planner::install_count_deferral(sirius_physical_operator&,
                                                        late_mat::deferred_scan_output);
};

}  // namespace op
}  // namespace sirius
