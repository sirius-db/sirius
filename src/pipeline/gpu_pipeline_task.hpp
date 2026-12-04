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
#include "memory/size_arithmetic.hpp"
#include "parallel/task_executor.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "pipeline/sirius_pipeline_itask.hpp"
#include "pipeline/sirius_pipeline_task_states.hpp"
#include "telemetry-bridge/gen/quent.hpp"

#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/data/data_repository_manager.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace sirius {
namespace op {
class operator_data;
}

namespace pipeline {

/**
 * @brief Global state shared across all GPU pipeline tasks in an execution context.
 *
 * This is an alias to sirius_pipeline_task_global_state for backward compatibility
 * and semantic clarity in GPU pipeline contexts.
 */
using gpu_pipeline_task_global_state = sirius_pipeline_task_global_state;

/**
 * @brief Local state specific to an individual GPU pipeline task instance.
 *
 * This class encapsulates the state and data that is unique to a single task
 * execution. It holds the task and pipeline identifiers, the GPU pipeline to
 * execute, and the data batch views that serve as input to the pipeline.
 */
class gpu_pipeline_task_local_state : public sirius_pipeline_task_local_state {
 public:
  /**
   * @brief Construct a new gpu_pipeline_task_local_state object
   *
   * @param batch_views Vector of data batches serving as input to the pipeline
   * @param res Memory reservation for GPU resources
   */
  explicit gpu_pipeline_task_local_state(std::unique_ptr<op::operator_data> input_data,
                                         size_t start_operator_index = 0)
    : _input_data(std::move(input_data)), _start_operator_index(start_operator_index)
  {
  }

  std::unique_ptr<op::operator_data> _input_data;  ///< Input data batches for the pipeline
  size_t _start_operator_index = 0;  ///< Operator index to resume from (0 = start of pipeline)

  /**
   * @brief Set the preferred GPU device ID for this task based on data locality.
   *
   * @param device_id The GPU device ID where the majority of input data resides
   */
  void set_preferred_device_id(int device_id) { _preferred_device_id = device_id; }

  /**
   * @brief Get the preferred GPU device ID for this task.
   *
   * @return The preferred device ID, or std::nullopt if not set
   */
  [[nodiscard]] std::optional<int> get_preferred_device_id() const { return _preferred_device_id; }

  /// Number of times this task has been retried due to OOM (0 = first attempt).
  uint32_t retry_count = 0;
  /// Task ID of the original (non-retried) task; only meaningful when retry_count > 0.
  std::optional<uint64_t> original_task_id = std::nullopt;

  /// Secondary task reservation, independently owned from the GPU reservation.
  std::unique_ptr<cucascade::memory::reservation> host_reservation;

  /// Fully computed output waiting to resume at the materialized collector.
  struct result_collection_retry {
    using clock = std::chrono::steady_clock;

    std::size_t staging_bytes;
    std::size_t reclaim_attempts       = 0;
    clock::time_point reclaim_deadline = clock::time_point::max();

    void begin_reclaim(clock::time_point now) noexcept
    {
      if (reclaim_attempts == 0) { reclaim_deadline = now + std::chrono::seconds(15); }
      ++reclaim_attempts;
    }

    void complete_reclaim(clock::duration elapsed, bool made_progress) noexcept
    {
      // Count only time spent waiting on HOST reclamation. The scheduler may queue the
      // replacement independently of memory pressure.
      _stalled_for = made_progress ? clock::duration::zero() : _stalled_for + elapsed;
    }

    [[nodiscard]] bool reclaim_stalled() const noexcept
    {
      return _stalled_for >= std::chrono::seconds(5);
    }

   private:
    clock::duration _stalled_for{};
  };
  std::optional<result_collection_retry> collection_retry;

  /**
   * @brief Check whether the current result batches need a staging reservation.
   * @return True if any batch is outside the collector's readable HOST representation
   */
  [[nodiscard]] bool collection_needs_host_staging() const;

  /// Request-size fallback used when an OOM does not expose the failed allocation size.
  static constexpr std::size_t kDefaultRetryRequestBytes = 1024 * 1024;

  void update_retry_reservation_floor_after_oom(std::size_t current_reservation_bytes,
                                                std::size_t live_allocated_bytes,
                                                std::optional<std::size_t> requested_bytes) noexcept
  {
    auto const request_bytes = requested_bytes.value_or(kDefaultRetryRequestBytes);
    auto next_floor          = memory::saturating_mul(current_reservation_bytes, 2);
    next_floor = std::max(next_floor, memory::saturating_add(live_allocated_bytes, request_bytes));
    next_floor = std::max(next_floor, kDefaultRetryRequestBytes);
    _retry_reservation_floor = std::max(_retry_reservation_floor, next_floor);
  }

  void inherit_retry_reservation_floor(const gpu_pipeline_task_local_state& previous) noexcept
  {
    _retry_reservation_floor =
      std::max(_retry_reservation_floor, previous._retry_reservation_floor);
  }

  [[nodiscard]] std::size_t get_retry_reservation_floor() const noexcept
  {
    return _retry_reservation_floor;
  }

  [[nodiscard]] std::size_t get_task_consumption_basis() const override
  {
    if (_reservation_size_info) { return _reservation_size_info->input_basis; }
    // Fallback for code paths that call this before get_estimated_reservation_size_info()
    // (e.g. tests that bypass the normal executor flow).
    return _input_data ? _input_data->get_estimated_size_in_bytes() : 0;
  }

  /**
   * @brief Estimate the bytes prepare_for_processing will allocate in the target space.
   *
   * Counts inputs that are not GPU-resident (host/disk upgrades) and, when @p target_space is
   * given, GPU-resident inputs living in a different memory space — those are cloned into the
   * target space by lock_or_prepare_batch, so their bytes are part of the task's footprint.
   * Resident scan inputs cached in HOST are also counted, since they require an upload before
   * execution.
   */
  [[nodiscard]] std::size_t get_estimated_bytes_to_materialize_input(
    const cucascade::memory::memory_space* target_space) const;

 private:
  std::optional<int> _preferred_device_id;  ///< Preferred GPU device based on data locality
  std::size_t _retry_reservation_floor = 0;
};

/**
 * @brief A task representing a unit of work in a GPU pipeline.
 *
 * This class encapsulates the necessary information to execute a task within a pipeline on the GPU.
 * These task will be created by the TaskCreator and be scheduled for execution on the
 * gpu_pipeline_executor.
 *
 * Note that this class will be further derived to represent specific types of tasks such as build,
 * aggregation, etc..
 */
class gpu_pipeline_task : public sirius_pipeline_itask {
 public:
  /**
   * @brief Construct a new gpu_pipeline_task object
   *
   * @param task_id The unique identifier for this task
   * @param data_repos The data repositories to push the output of this task to
   * @param local_state The local state specific to this task
   * @param global_state The global state shared across multiple tasks
   */
  gpu_pipeline_task(uint64_t task_id,
                    std::vector<cucascade::shared_data_repository*> data_repos,
                    std::unique_ptr<sirius_pipeline_task_local_state> local_state,
                    std::shared_ptr<sirius_pipeline_task_global_state> global_state);

  ~gpu_pipeline_task() override;

  /**
   * @brief Method to actually execute the task
   *
   * @param stream CUDA stream used for device memory operations and kernel launches
   */
  void execute(::cuda::stream_ref stream) override;

  /**
   * @brief Get the preferred GPU device ID for this task.
   *
   * Checks local_state first (per-task override), then global_state (pipeline default).
   *
   * @return The preferred device ID, or std::nullopt if not set at either level
   */
  [[nodiscard]] std::optional<int> get_preferred_device_id() const
  {
    if (auto* ls = dynamic_cast<const gpu_pipeline_task_local_state*>(_local_state.get())) {
      if (ls->get_preferred_device_id().has_value()) { return ls->get_preferred_device_id(); }
    }
    if (auto gs = std::dynamic_pointer_cast<const gpu_pipeline_task_global_state>(_global_state)) {
      return gs->get_preferred_device_id();
    }
    return std::nullopt;
  }

  /**
   * @brief Get the scheduling priority for this task.
   *
   * Priority is a pipeline-level property carried on the shared global state, so every task of a
   * pipeline reports the same value. Lower priority values are dispatched first by the pipeline-
   * level priority queue (priority ascends with execution order). Defaults to 0 when no global
   * state is attached.
   *
   * @return The scheduling priority for this task.
   */
  [[nodiscard]] exec::queue_priority get_priority() const
  {
    if (auto gs = std::dynamic_pointer_cast<const gpu_pipeline_task_global_state>(_global_state)) {
      return gs->get_priority();
    }
    return 0;
  }

  /**
   * @brief The completion handler of the query this task belongs to.
   *
   * Carried on the shared global state, so every executor site holding a task can report that
   * query's completion or failure without consulting any shared "current query" state. Returns
   * null when no global state is attached (tests).
   */
  [[nodiscard]] std::shared_ptr<completion_handler> get_completion_handler() const
  {
    if (auto gs = std::dynamic_pointer_cast<const gpu_pipeline_task_global_state>(_global_state)) {
      return gs->get_completion_handler();
    }
    return nullptr;
  }

  /**
   * @brief Get the GPU pipeline associated with this task
   *
   * @return const duckdb::sirius_pipeline* Pointer to the GPU pipeline
   */
  const sirius_pipeline* get_pipeline() const;

  /**
   * @brief Compute and return the output data batches for this task.
   *
   * Executes the GPU pipeline on the input batches and returns the computed results.
   *
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @return std::vector<std::shared_ptr<cucascade::data_batch>> The computed output batches
   */
  std::unique_ptr<op::operator_data> compute_task(::cuda::stream_ref stream) override;

  /**
   * @brief Publish the computed output batches to data repositories.
   *
   * Pushes the output batches to the configured data repositories.
   *
   * @param output_batches The data batches to publish
   * @param stream CUDA stream used to restore and publish sink input
   */
  void publish_output(op::operator_data& output_batches, ::cuda::stream_ref stream) override;

  /**
   * @brief Restore deferred sink input before publication.
   *
   * GPU OOM recovery can retry this step without replaying any sink publication.
   *
   * @param output_data Computed output that may carry a port directive
   * @param stream CUDA stream used for restoration
   * @return Restored sink input, or nullptr if no restoration was needed
   */
  std::unique_ptr<op::operator_data> materialize_sink_input(op::operator_data& output_data,
                                                            ::cuda::stream_ref stream);

  /**
   * @brief Publish a task's output to its sink.
   *
   * @param output_batches The original output batches
   * @param materialized Restored sink input, or nullptr to publish @p output_batches directly
   * @param stream CUDA stream used by the sink
   */
  void publish_output(op::operator_data& output_batches,
                      op::operator_data* materialized,
                      ::cuda::stream_ref stream);

  /**
   * @brief Get the input size for this task
   *
   * @return std::size_t The input size
   */
  std::size_t get_input_size() const;

  [[nodiscard]] pipeline::reservation_size_info get_estimated_reservation_size_info(
    const cucascade::memory::memory_space* target_space) const override;

  /// @brief Get the output consumer operators for this task.
  std::vector<op::sirius_physical_operator*> get_output_consumers() override;

  /**
   * @brief Get the data repositories for output publishing.
   *
   * Used by the executor to create a rescheduled task with the same output destinations.
   */
  [[nodiscard]] const std::vector<cucascade::shared_data_repository*>& get_data_repos()
    const noexcept
  {
    return _data_repos;
  }

  /**
   * @brief Get the shared global state.
   *
   * Used by the executor to create a rescheduled task sharing the same pipeline context.
   */
  [[nodiscard]] std::shared_ptr<sirius_pipeline_task_global_state> get_shared_global_state() const
  {
    return std::dynamic_pointer_cast<sirius_pipeline_task_global_state>(_global_state);
  }

  /**
   * @brief Create a rescheduled task after an OOM event.
   *
   * Derived classes can override this to ensure the rescheduled task has the correct
   * dynamic type and any additional state needed for re-execution.
   *
   * @param task_id The unique identifier for the new task
   * @param local_state The local state with intermediate data and resume index
   * @return A new task ready to be scheduled for execution
   */
  virtual std::unique_ptr<gpu_pipeline_task> create_rescheduled_task(
    uint64_t task_id, std::unique_ptr<sirius_pipeline_task_local_state> local_state);

 private:
  std::vector<cucascade::shared_data_repository*> _data_repos;
  cucascade::memory::reservation_aware_resource_adaptor* _allocator = nullptr;
  /// Non-owning subscription ledger: the input data_batches this task subscribed to in its
  /// constructor so that the downgrade_executor can know that the data_baches are in a task.
  /// weak_ptr so that memory can be released as soon as the last owner drops.
  /// This is used in the destructor to unsubscribe.
  std::vector<std::weak_ptr<cucascade::data_batch>> _subscribed_batches;
  /// MemorySpace used by the task reservation (nil id = none).
  quent::Uuid _reservation_memory_resource_id{quent::nil_uuid()};
  uint64_t _reservation_bytes = 0;
};

/**
 * @brief Multi-index keys for a task sitting in one of the execution queues.
 *
 * Shared by the task_scheduler's queue and every gpu_pipeline_executor's queue so the two can
 * never disagree about which query a task belongs to — a disagreement would make
 * `drain(query_index{...})` clear a query's tasks from one queue but not the other.
 *
 * The queue orders by priority (lower value dispatched first) and additionally indexes by
 * operator type, query id, and preferred device. A task that is not a gpu_pipeline_task gets the
 * maximum priority, so it sorts last, with sentinel index keys.
 *
 * The query id comes from the task's pipeline. Keep ownership independent of scheduling
 * priority so per-query drains remain correct when a task's priority changes.
 */
[[nodiscard]] exec::index_keys index_keys_for(const sirius::parallel::itask& task);

}  // namespace pipeline
}  // namespace sirius
