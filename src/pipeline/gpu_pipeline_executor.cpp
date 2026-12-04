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

#include "pipeline/gpu_pipeline_executor.hpp"

#include "creator/task_creator.hpp"
#include "cucascade/memory/stream_pool.hpp"
#include "cuda/device_health.hpp"
#include "cuda_runtime_api.h"
#include "downgrade/downgrade_executor.hpp"
#include "exec/leased_callable.hpp"
#include "log/logging.hpp"
#include "memory/host_reservation.hpp"
#include "op/sirius_physical_operator.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "pipeline/task_request.hpp"
#include "telemetry-bridge/gen/quent.hpp"
#include "telemetry/telemetry_context.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/error.hpp>

#include <util/stream_check_wrapper.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace sirius {
namespace pipeline {
namespace {

using collection_retry = gpu_pipeline_task_local_state::result_collection_retry;

[[noreturn]] void throw_host_reclaim_exhausted(const collection_retry& retry,
                                               std::string_view reason)
{
  throw rmm::out_of_memory(
    std::format("Result collection could not reserve {} staging bytes in HOST memory after {} "
                "reclamation attempts ({})",
                retry.staging_bytes,
                retry.reclaim_attempts,
                reason));
}

void check_host_reclaim_deadline(const collection_retry& retry,
                                 std::unique_ptr<cucascade::memory::reservation>& reservation,
                                 collection_retry::clock::time_point now)
{
  if (now >= retry.reclaim_deadline) {
    reservation.reset();
    throw_host_reclaim_exhausted(retry, "HOST reclaim deadline expired");
  }
}

}  // namespace

gpu_pipeline_executor::gpu_pipeline_executor(
  sirius::exec::query_lifecycle_registry& lifecycle,
  exec::thread_pool_config config,
  cucascade::memory::memory_space* mem_space,
  exec::publisher<std::unique_ptr<task_request>> task_request_publisher,
  sirius::parallel::downgrade_executor* downgrade_executor,
  std::shared_ptr<const telemetry::telemetry_context> telemetry_context,
  std::span<const host_pool_binding> host_pools)
  : sirius::parallel::itask_executor(
      lifecycle, config, std::move(telemetry_context), mem_space->get_device_id()),
    _stream_pool(rmm::cuda_device_id{mem_space->get_device_id()}, config.num_threads),
    _task_request_publisher(std::move(task_request_publisher)),
    _memory_space(mem_space),
    _downgrade_executor(downgrade_executor),
    _host_pools(host_pools)
{
}

gpu_pipeline_executor::~gpu_pipeline_executor() { stop(); }

sirius::exec::invocable<void()> gpu_pipeline_executor::get_per_thread_init()
{
  int device_id          = _memory_space->get_device_id();
  auto thread_id_counter = std::make_shared<std::atomic<uint32_t>>(0);

  return [device_id,
          telemetry_context = _telemetry_context,
          thread_prefix     = _config.thread_name_prefix,
          thread_id_counter]() mutable {
    const int32_t thread_id = thread_id_counter->fetch_add(1, std::memory_order_relaxed);

    try {
      auto& thread_handle = telemetry::executor_thread_telemetry_state.handle;
      thread_handle.reset();
      thread_handle = telemetry_context->context().executor_thread_observer()->handle();
      thread_handle->spawned({
        .label = std::format("{}-gpu{}-exec-{}", thread_prefix, device_id, thread_id),
        .group_id =
          telemetry_context->gpu_device_telemetry_handles(device_id).executor_threads.id(),
      });
    } catch (std::exception const& e) {
      SIRIUS_LOG_ERROR("get_per_thread_init telemetry failed: {}", e.what());
    }

    // Per-thread init runs on a worker thread just spawned by the
    // bounded_pool. cudaSetDevice pins this thread to the executor's GPU
    // context; silent failure would cause every downstream CUDA call on this
    // thread to land on GPU 0 regardless of device_id.
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
      throw std::runtime_error(
        std::format("gpu_pipeline_executor per-thread init: cudaSetDevice({}) failed: {}",
                    device_id,
                    cudaGetErrorString(err)));
    }
    sirius::util::enable_log_on_default_stream();
  };
}

void gpu_pipeline_executor::manager_loop()
{
  quent::Handle<quent::TaskManagerLoopThread> manager_thread_handle =
    _telemetry_context->context().task_manager_loop_thread_observer()->handle();
  manager_thread_handle.spawned({
    .label    = std::format("gpu-{}-exec-manager", _memory_space->get_device_id()),
    .group_id = _telemetry_context->gpu_device_telemetry_handles(_memory_space->get_device_id())
                  .manager_threads.id(),
  });

  rmm::cuda_set_device_raii set_device_guard(rmm::cuda_device_id{_memory_space->get_device_id()});
  sirius::util::enable_log_on_default_stream();
  while (_running.load()) {
    auto slot = _bounded_pool->reserve();  // block till a thread is available
    if (!slot) {
      SIRIUS_LOG_INFO("GPU Pipeline Executor: pool interrupted, stopping publisher loop");
      break;
    }
    // Pull-signal backpressure: now that we hold a reserved thread slot, tell the
    // task_scheduler this device is ready for work. The scheduler will only move
    // a task out of its downgrade-visible queue into our _task_queue when a
    // ready signal has been received from us — preventing tasks from piling
    // up here where the downgrade executor can't see them.
    auto ready       = std::make_unique<task_request>();
    ready->kind      = task_request_kind::device_ready;
    ready->device_id = _memory_space->get_device_id();

    std::unique_ptr<parallel::itask> pipeline_task = nullptr;
    {
      if (!_task_request_publisher.send(std::move(ready))) {
        SIRIUS_LOG_INFO(
          "GPU Pipeline Executor: task_request channel closed, stopping publisher loop");
        break;
      }
      pipeline_task = _task_queue.pop();  // block till a task is available
    }
    if (!pipeline_task) {
      SIRIUS_LOG_INFO("GPU Pipeline Executor: task queue interrupted, stopping publisher loop");
      break;
    }
    // Everything past this point is per-task and must not be able to stop the manager thread:
    // it serves every in-flight query on this device.
    process_task(std::move(pipeline_task), std::move(slot), manager_thread_handle);
  }
}

void gpu_pipeline_executor::reclaim_host_for_task(gpu_pipeline_task& task, query_id_t query_id)
{
  auto& state            = task.local_state()->cast<gpu_pipeline_task_local_state>();
  const auto& retry_info = *state.collection_retry;
  if (!_task_creator) { throw std::logic_error("HOST admission requires a task creator"); }

  struct reclaim_target {
    cucascade::memory::memory_space* space;
    std::size_t reservation_bytes;
    parallel::downgrade_executor* executor;
  };
  std::vector<reclaim_target> targets;
  for (const auto& pool : _host_pools) {
    if (!pool.downgrade) { continue; }
    if (auto rounded = memory::host_reservation_size(*pool.space, retry_info.staging_bytes)) {
      targets.push_back({pool.space, *rounded, pool.downgrade});
    }
  }
  if (targets.empty()) {
    throw rmm::out_of_memory(std::format(
      "Result collection could not reserve {} staging bytes in any configured HOST space",
      retry_info.staging_bytes));
  }

  using namespace std::chrono_literals;
  const auto reclaim_started = collection_retry::clock::now();
  check_host_reclaim_deadline(retry_info, state.host_reservation, reclaim_started);
  if (retry_info.reclaim_stalled()) {
    throw_host_reclaim_exhausted(retry_info, "HOST reclaim made no progress");
  }
  const auto target_index = retry_info.reclaim_attempts % targets.size();
  const auto target       = targets[target_index];
  const auto delay        = retry_info.reclaim_attempts != 0 && target_index == 0 ? 25ms : 0ms;

  auto work = _query_lifecycle.try_acquire_work(query_id);
  if (!work) { return; }
  auto next = std::make_unique<gpu_pipeline_task_local_state>(std::move(state._input_data),
                                                              state._start_operator_index);
  next->set_preferred_device_id(_memory_space->get_device_id());
  next->inherit_retry_reservation_floor(state);
  next->original_task_id = state.original_task_id;
  next->retry_count      = state.retry_count;
  next->collection_retry = retry_info;
  next->collection_retry->begin_reclaim(reclaim_started);
  const auto deadline = next->collection_retry->reclaim_deadline;
  auto* retry_state   = next.get();
  auto retry = task.create_rescheduled_task(_task_creator->get_next_task_id(), std::move(next));
  retry->retain_work(std::move(work));

  auto completion = task.get_completion_handler();
  auto wait       = _query_lifecycle.begin_memory_wait(query_id);
  auto* lifecycle = &_query_lifecycle;
  const auto shortfall =
    memory::host_reservation_shortfall(*target.space, target.reservation_bytes);
  struct reservation_grant {
    std::mutex mutex;
    std::unique_ptr<cucascade::memory::reservation> reservation;
  };
  auto grant = std::make_shared<reservation_grant>();
  // The caller keeps the current attempt alive through submission so rejection cannot complete
  // the pipeline before process_task records the error.
  target.executor->request_free_memory(
    shortfall,
    [lifecycle, query_id, target, grant, deadline] {
      if (!lifecycle->accepts_work(query_id) || collection_retry::clock::now() >= deadline) {
        return true;
      }
      std::lock_guard lock(grant->mutex);
      if (!grant->reservation) {
        grant->reservation = target.space->make_reservation_or_null(target.reservation_bytes);
      }
      return grant->reservation != nullptr;
    },
    [lifecycle,
     creator = _task_creator,
     query_id,
     completion,
     target,
     grant,
     retry_state,
     reclaim_started,
     retry = std::move(retry),
     wait  = std::move(wait)](std::size_t freed, std::exception_ptr error) mutable noexcept {
      try {
        if (!lifecycle->accepts_work(query_id) || (completion && completion->has_error())) {
          grant->reservation.reset();
          return;
        }
        if (error) { std::rethrow_exception(error); }
        auto& retry_info = *retry_state->collection_retry;
        auto completed   = collection_retry::clock::now();
        check_host_reclaim_deadline(retry_info, grant->reservation, completed);
        // The downgrade executor has joined its conversion workers before invoking completion.
        // A byte target can finish the request just before the predicate gets a final probe.
        if (!grant->reservation) {
          grant->reservation = target.space->make_reservation_or_null(target.reservation_bytes);
          completed          = collection_retry::clock::now();
          check_host_reclaim_deadline(retry_info, grant->reservation, completed);
        }
        retry_state->host_reservation = std::move(grant->reservation);
        retry_info.complete_reclaim(completed - reclaim_started,
                                    freed != 0 || retry_state->host_reservation != nullptr);
        wait.reset();
        creator->reschedule(std::move(retry));
      } catch (...) {
        auto failure = std::current_exception();
        grant->reservation.reset();
        lifecycle->report_failure(failure, query_id);
        if (completion) { completion->report_error(failure); }
      }
    },
    delay);
}

void gpu_pipeline_executor::process_task(
  std::unique_ptr<parallel::itask> pipeline_task,
  exec::bounded_thread_pool::slot slot,
  quent::Handle<quent::TaskManagerLoopThread>& manager_thread_handle) noexcept
{
  // Resolved as soon as the task is known so every failure path below — including an unexpected
  // throw — fails THIS task's query rather than the engine.
  std::shared_ptr<completion_handler> iteration_completion;
  std::optional<query_id_t> iteration_query;
  try {
    auto* gpu_task = cast_to_gpu_pipeline_task(pipeline_task.get());
    if (!gpu_task) {
      // Only gpu_pipeline_tasks are ever scheduled onto a GPU executor, so this is a
      // programming error rather than a query failure. There is no pipeline here and therefore
      // no query whose completion handler could own the error; reporting it to some arbitrary
      // in-flight query would fail the wrong one. Drop it loudly instead: this used to throw,
      // which escaped manager_loop (a std::thread entry function) and aborted the process.
      SIRIUS_LOG_ERROR("GPU Pipeline Executor: Failed to cast pipeline task to gpu_pipeline_task");
      return;
    }
    iteration_completion = gpu_task->get_completion_handler();
    // Cancellation leaves accepted staging tasks for this manager to consume. Drop them before
    // memory preparation (which can block), then resume the normal readiness cycle. The task
    // lease protects its resources even if cancellation races this advisory check.
    auto const* pipe    = gpu_task->get_pipeline();
    auto const query_id = pipe ? pipe->get_query_id() : make_query_id(0);
    iteration_query     = query_id;
    if (!_query_lifecycle.accepts_work(query_id)) { return; }
    auto& task_state       = gpu_task->local_state()->cast<gpu_pipeline_task_local_state>();
    const auto& collection = task_state.collection_retry;
    if (collection) {
      if (_before_collection_retry_for_testing) {
        _before_collection_retry_for_testing(task_state);
        if (!_query_lifecycle.accepts_work(query_id)) { return; }
      }
      check_host_reclaim_deadline(
        *collection, task_state.host_reservation, collection_retry::clock::now());
    }
    // Pass this executor's memory space so cross-space inputs (host/disk tiers and GPU data on
    // another device, which prepare clones into this space) are counted in the reservation.
    auto reservation_info = gpu_task->get_estimated_reservation_size_info(_memory_space);
    auto bytes_needs      = reservation_info.reservation_size;
    gpu_task->telemetry_fsm().reserving({
      .requested_bytes      = reservation_info.reservation_size,
      .input_basis          = reservation_info.input_basis,
      .peak_estimate        = reservation_info.peak_memory_estimate,
      .bytes_to_materialize = reservation_info.bytes_to_materialize_input,
      .manager_thread       = {.target = manager_thread_handle.id(), .data = {}},
    });
    // Clamp the reservation request to what this memory space can actually
    // grant (its reservation limit). The history-based estimate can balloon far
    // past capacity — a small input that once drove a near-cap peak yields a
    // huge peak/estimate ratio that extrapolates to multi-GiB estimates on a
    // GiB-budget GPU. make_reservation() then returns only a partial reservation
    // and the downgrade predicate below (which must reserve the *full*
    // bytes_needs) can never succeed, so the task livelocks through the
    // OOM-reschedule loop until the retry cap trips and the query fails. Capping
    // at get_max_memory() keeps both the reservation and the downgrade target
    // achievable; any per-batch overflow during execution is still handled by
    // the OOM-reschedule + tiering path. (Telemetry above intentionally reports
    // the pre-clamp estimate so the estimator can still be analyzed.)
    if (auto const space_max = _memory_space->get_max_memory();
        space_max > 0 && bytes_needs > space_max) {
      SIRIUS_LOG_DEBUG(
        "GPU Pipeline Executor: clamping reservation request {} -> {} bytes (space max) for "
        "pipeline {} task {}",
        bytes_needs,
        space_max,
        gpu_task->get_pipeline_id(),
        gpu_task->get_task_id());
      bytes_needs = space_max;
    }
    SIRIUS_LOG_TRACE(
      "[GPU:{}] GPU Pipeline Executor: Acquiring memory reservation for pipeline {} of {} bytes "
      "for task {}. Memory available: {}, total reserved: {}, max: {}",
      _memory_space->get_device_id(),
      gpu_task->get_pipeline_id(),
      bytes_needs,
      gpu_task->get_task_id(),
      _memory_space->get_available_memory(),
      _memory_space->get_total_reserved_memory(),
      _memory_space->get_max_memory());
    // Try without blocking first, purely so the blocking case can be reported.
    // make_reservation() parks until the memory frees up, and a listener told
    // only once it returns learns nothing it can act on -- by then the stall it
    // would have exploited is over.  A reservation that succeeds outright is the
    // common case and raises nothing.
    const bool direct_collection  = task_state.collection_retry && bytes_needs == 0;
    const bool needs_host_staging = direct_collection && task_state.collection_needs_host_staging();
    if (task_state.collection_retry && !needs_host_staging) { task_state.host_reservation.reset(); }
    auto reservation = direct_collection ? _memory_space->make_reservation_upto(0)
                                         : _memory_space->make_reservation_or_null(bytes_needs);
    exec::query_lifecycle_registry::memory_wait_guard memory_wait_activity;
    if (!reservation || reservation->size() < bytes_needs) {
      memory_wait_activity =
        _query_lifecycle.begin_memory_wait(pipe ? pipe->get_query_id() : make_query_id(0));
    }
    if (!reservation) {
      if (_query_event_publisher) {
        auto const* pipe               = gpu_task->get_pipeline();
        auto const stalled_operator_id = pipe != nullptr
                                           ? pipe->get_source_operator().first
                                           : op::sirius_physical_operator::invalid_operator_id;
        _query_event_publisher->publish_wait_for_memory_for_task(
          make_query_id(
            static_cast<std::uint32_t>(static_cast<std::uint64_t>(gpu_task->get_priority()) >> 32)),
          stalled_operator_id,
          _memory_space != nullptr ? _memory_space->get_device_id() : -1,
          bytes_needs);
      }
      reservation = _memory_space->make_reservation(bytes_needs);
    }
    if (!reservation) {
      SIRIUS_LOG_ERROR("GPU Pipeline Executor: Failed to acquire memory reservation for task {}",
                       gpu_task->get_task_id());
      if (auto handler = gpu_task->get_completion_handler()) {
        handler->report_error(
          "GPU Pipeline Executor: Failed to acquire memory reservation for task " +
          std::to_string(gpu_task->get_task_id()));
      }
      return;
    } else if (reservation->size() < bytes_needs && _downgrade_executor) {
      size_t shortfall    = bytes_needs - reservation->size();
      size_t partial_size = reservation->size();

      gpu_task->telemetry_fsm().downgrading({
        .shortfall_bytes = shortfall,
        .partial_bytes   = partial_size,
        .manager_thread  = {manager_thread_handle.id()},
      });

      SIRIUS_LOG_DEBUG(
        "GPU Pipeline Executor: requested reservation size {} but only got {} bytes, reservation "
        "shortfall {} bytes for pipeline {} "
        "task {}, requesting predicate-based downgrade",
        bytes_needs,
        partial_size,
        shortfall,
        gpu_task->get_pipeline_id(),
        gpu_task->get_task_id());

      // Reported before the (blocking) downgrade rather than after: the value of
      // knowing is that the GPU is about to stall, and a listener told only once
      // it has finished learns nothing it can act on.
      auto const* downgrade_pipe     = gpu_task->get_pipeline();
      auto const stalled_operator_id = downgrade_pipe != nullptr
                                         ? downgrade_pipe->get_source_operator().first
                                         : op::sirius_physical_operator::invalid_operator_id;
      _query_event_publisher->publish_memory_downgrade_for_task(
        make_query_id(
          static_cast<std::uint32_t>(static_cast<std::uint64_t>(gpu_task->get_priority()) >> 32)),
        stalled_operator_id,
        _memory_space != nullptr ? _memory_space->get_device_id() : -1,
        shortfall);

      reservation.reset();  // release partial reservation before downgrade

      std::unique_ptr<cucascade::memory::reservation> new_reservation;
      auto* mem_space = _memory_space;
      size_t freed    = 0;
      std::mutex reservation_mutex;
      try {
        freed =
          _downgrade_executor
            ->request_downgrade([mem_space, bytes_needs, &new_reservation, &reservation_mutex]() {
              std::lock_guard<std::mutex> lock(reservation_mutex);
              if (new_reservation) { return true; }
              auto res = mem_space->make_reservation_or_null(bytes_needs);
              if (res && res->size() >= bytes_needs) { new_reservation = std::move(res); }
              return new_reservation != nullptr;
            })
            .get();
      } catch (const std::exception& e) {
        if (_query_lifecycle.report_failure(std::current_exception(),
                                            pipe ? pipe->get_query_id() : make_query_id(0))) {
          throw;
        }
        // The downgrade request failed or was cancelled. This task cannot get its reservation, so
        // fail its query
        SIRIUS_LOG_INFO(
          "GPU Pipeline Executor: downgrade request failed or cancelled for task {}: {}",
          gpu_task->get_task_id(),
          e.what());
        if (iteration_completion) {
          iteration_completion->report_error(
            "GPU Pipeline Executor: downgrade request failed or cancelled for task " +
            std::to_string(gpu_task->get_task_id()) + ": " + e.what());
        }
        return;
      }

      if (new_reservation) {
        reservation = std::move(new_reservation);
      } else {
        // Predicate never succeeded — try one final reservation attempt
        reservation = _memory_space->make_reservation(bytes_needs);
      }

      // One INFO line per executor-driven (reserve-path) downgrade. The shortfall
      // detail above is DEBUG, and the downgrade executor's own per-request line is
      // DEBUG too, so without this a normal run cannot tell whether its spilling came
      // from here or from the periodic monitor. Tagged to pair with the
      // "[downgrade][monitor]" lines in downgrade_executor::monitor_loop.
      SIRIUS_LOG_INFO(
        "[downgrade][reserve] pipeline {} task {}: needed {} bytes (shortfall {}), downgrade freed "
        "{} bytes, reservation {}",
        gpu_task->get_pipeline_id(),
        gpu_task->get_task_id(),
        bytes_needs,
        shortfall,
        freed,
        reservation ? (reservation->size() >= bytes_needs ? "satisfied" : "partial") : "failed");

      if (!reservation) {
        SIRIUS_LOG_ERROR(
          "GPU Pipeline Executor: Failed to acquire memory reservation after "
          "downgrade for task {} (freed {} bytes)",
          gpu_task->get_task_id(),
          freed);
        if (auto handler = gpu_task->get_completion_handler()) {
          handler->report_error(
            "GPU Pipeline Executor: Failed to acquire memory reservation "
            "after downgrade for task " +
            std::to_string(gpu_task->get_task_id()));
        }
        return;
      }
      if (reservation->size() < bytes_needs) {
        SIRIUS_LOG_WARN(
          "GPU Pipeline Executor: after downgrade ({} bytes freed), reservation "
          "still partial ({}/{} bytes) for pipeline {} task {} -- proceeding "
          "with partial reservation",
          freed,
          reservation->size(),
          bytes_needs,
          gpu_task->get_pipeline_id(),
          gpu_task->get_task_id());
      }
    } else if (reservation->size() < bytes_needs) {
      // No downgrade executor available -- warn and proceed (this should never happen)
      SIRIUS_LOG_WARN(
        "GPU Pipeline Executor: Acquired memory reservation does not match "
        "requested size for pipeline {} of {} bytes needed for task "
        "{}. Reservation size: {}. WARNING: Downgrade executor is not available",
        gpu_task->get_pipeline_id(),
        bytes_needs,
        gpu_task->get_task_id(),
        reservation->size());
    }
    memory_wait_activity.reset();
    if (needs_host_staging && !task_state.host_reservation) {
      for (const auto& pool : _host_pools) {
        task_state.host_reservation =
          memory::try_reserve_host(*pool.space, task_state.collection_retry->staging_bytes);
        if (task_state.host_reservation) { break; }
      }
      if (!task_state.host_reservation) {
        reservation.reset();
        slot = exec::bounded_thread_pool::slot{};
        reclaim_host_for_task(*gpu_task, query_id);
        return;
      }
    }
    if (collection) {
      // GPU reservation or restoration admission can block after the first deadline check.
      check_host_reclaim_deadline(
        *collection, task_state.host_reservation, collection_retry::clock::now());
    }
    task_state.set_reservation(std::move(reservation), reservation_info);
    auto output_consumers = gpu_task->get_output_consumers();
    auto* pipeline        = gpu_task->get_pipeline();
    auto exc_stream       = _stream_pool.acquire_stream(
      cucascade::memory::exclusive_stream_pool::stream_acquire_policy::GROW);
    // Resolved once at the top of this function: every report below belongs to THIS task's query,
    // so a failure or completion can never land on another in-flight query's promise. The
    // shared_ptr also keeps the handler alive past the owning sirius_engine, which is destroyed
    // before query cleanup drains the queues. Copied (not moved) into the lambda so the catch
    // blocks below still have it if dispatch itself throws.
    auto completion = iteration_completion;
    auto work       = pipeline_task->take_work_lease();
    exec::dispatch_with_work(
      *_bounded_pool,
      std::move(slot),
      query_id,
      std::move(work),
      [this, iteration_completion, query_id](std::exception_ptr error) noexcept {
        _query_lifecycle.report_failure(error, query_id);
        if (iteration_completion) { iteration_completion->report_error(error); }
      },
      [this,
       query_id,
       task       = std::move(pipeline_task),
       exc_stream = std::move(exc_stream),
       consumers  = std::move(output_consumers),
       completion = std::move(completion),
       pipeline]() mutable {
        // The enclosing leased callable retains all captures through this error boundary.
        try {
          try {
            if (completion) completion->record_task_started();
            task->execute(::cuda::stream_ref{exc_stream.get()});
            _tasks_executed.fetch_add(1, std::memory_order_relaxed);
          } catch (task_reschedule_exception& ex) {
            // Only THIS query's error state suppresses the reschedule. Previously one query's
            // failure silently stopped every other query's tasks from rescheduling.
            if (completion && completion->has_error()) { return; }
            auto* gpu_task = cast_to_gpu_pipeline_task(task.get());
            if (!gpu_task) {
              SIRIUS_LOG_ERROR("GPU Pipeline Executor: Failed to cast task for reschedule");
              if (completion) {
                completion->report_error(
                  "GPU Pipeline Executor: Failed to cast task for reschedule");
              }
              return;
            }

            // Sync the stream to ensure all memory is released before the reschedule.
            auto const status = cudaStreamSynchronize(exc_stream.get().get());
            check_cuda_health(status);
            if (status != cudaSuccess)
              throw std::runtime_error(std::string("CUDA retry synchronization failed: ") +
                                       cudaGetErrorName(status));

            // Determine retry count and original task ID for this rescheduled attempt.
            auto* cur_local = dynamic_cast<gpu_pipeline_task_local_state*>(gpu_task->local_state());
            uint32_t next_retry_count = 1;
            uint64_t orig_task_id     = gpu_task->get_task_id();
            if (cur_local && cur_local->original_task_id.has_value()) {
              next_retry_count = cur_local->retry_count + 1;
              orig_task_id     = cur_local->original_task_id.value();
            }

            // Bumped from 10 to 100 as part of follow-up #17. SF100 Q11 with
            // cache=table_gpu + num_gpus=2 exhausted the old 10-retry budget
            // against cross-GPU BUILD_PROBE batch-lock contention: the batch
            // was held in `processing` on one GPU while the probe task on the
            // other GPU needed it. Each convert-release cycle is O(100ms) at
            // SF100 scale, so 10 retries × 5ms backoff (50 ms total) was far
            // too short. With 100 retries × 50 ms backoff (~5 s) the probe
            // tasks get enough patience to clear the contention window while
            // still bailing out on truly wedged queries.
            auto const MAX_RETRIES = completion && completion->injections
                                       ? completion->injections->gpu_task_retry_limit
                                       : 100;
            if (next_retry_count > MAX_RETRIES) {
              SIRIUS_LOG_ERROR(
                "GPU Pipeline Executor: task {} (original task {}) exceeded {} retries at "
                "operator index {} — terminating query: {}",
                gpu_task->get_task_id(),
                orig_task_id,
                MAX_RETRIES,
                ex.get_resume_operator_index(),
                ex.what());
              if (completion) {
                completion->report_error(std::make_exception_ptr(std::runtime_error(
                                           "GPU pipeline task exceeded maximum retry limit (" +
                                           std::to_string(MAX_RETRIES) + ") for original task " +
                                           std::to_string(orig_task_id) + ": " + ex.what())),
                                         dynamic_cast<oom_reschedule_exception*>(&ex)
                                           ? transparent::late_failure_cause::oom_exhausted
                                           : transparent::late_failure_cause::retry_exhausted);
              }
              return;
            }

            SIRIUS_LOG_WARN(
              "GPU Pipeline Executor: reschedule (retry {}/{}) for task {} (original task {}), "
              "resuming from operator index {}: {}",
              next_retry_count,
              MAX_RETRIES,
              gpu_task->get_task_id(),
              orig_task_id,
              ex.get_resume_operator_index(),
              ex.what());

            auto intermediate_data = ex.release_intermediate_data();
            auto* host_retry       = dynamic_cast<const host_reschedule_exception*>(&ex);
            if (auto* pipelineable_data =
                  dynamic_cast<op::pipelineable_operator_data*>(intermediate_data.get());
                pipelineable_data) {
              // We want to release the read-only lock on the data so that when its added back to
              // the task queue it could be downgraded if needed.
              pipelineable_data->remove_read_only_lock();
            }

            // Build the rescheduled task via virtual factory (preserves derived type).
            auto new_local_state = std::make_unique<gpu_pipeline_task_local_state>(
              std::move(intermediate_data), ex.get_resume_operator_index());
            new_local_state->retry_count      = next_retry_count;
            new_local_state->original_task_id = orig_task_id;
            if (cur_local) {
              new_local_state->inherit_retry_reservation_floor(*cur_local);
              new_local_state->collection_retry = cur_local->collection_retry;
            }

            // Preserve the per-task device pin across reschedule. Dropping it lets
            // an OOM'd partition task scatter to the wrong GPU and touch a cuco
            // table built on another device (cudaErrorInvalidValue). Only the
            // local_state pin needs copying; a global-state pin already survives.
            if (cur_local && cur_local->get_preferred_device_id().has_value()) {
              new_local_state->set_preferred_device_id(
                cur_local->get_preferred_device_id().value());
            }
            if (host_retry) {
              if (!new_local_state->collection_retry) {
                new_local_state->collection_retry.emplace();
              }
              new_local_state->collection_retry->staging_bytes = host_retry->staging_bytes;
              new_local_state->set_preferred_device_id(_memory_space->get_device_id());
            }

            auto new_task_id =
              _task_creator ? _task_creator->get_next_task_id() : gpu_task->get_task_id();
            auto new_task =
              gpu_task->create_rescheduled_task(new_task_id, std::move(new_local_state));

            // Backoff before rescheduling to allow other tasks to complete and
            // free memory (true OOM case) or release a contended batch
            // (cross-GPU processing contention, follow-up #17). 50 ms gives
            // typical SF100 probe tasks time to finish their current work
            // without putting the rescheduled task into a tight busy-spin.
            if (!host_retry) {
              std::this_thread::sleep_for(
                std::chrono::milliseconds(completion && completion->injections
                                            ? completion->injections->gpu_task_retry_backoff_ms
                                            : 50));
            }

            // Schedule the rescheduled task. It goes back through manager_loop()
            // to acquire a fresh reservation before execution.
            if (auto* pipeline_task = dynamic_cast<sirius_pipeline_itask*>(task.get())) {
              pipeline_task->set_telemetry_finalized();
              pipeline_task->telemetry_fsm().finalizing({
                .success = false,
              });
            }
            if (!_task_creator) { throw std::logic_error("GPU retry requires a task creator"); }
            _task_creator->reschedule(std::move(new_task));
            return;
          }
          if (auto* pipeline_task = dynamic_cast<sirius_pipeline_itask*>(task.get())) {
            pipeline_task->set_telemetry_finalized();
            pipeline_task->telemetry_fsm().finalizing({
              .success = true,
            });
          }
          // The enclosing leased callable protects the epilogue after task destruction.
          task.reset();

          // Check if query is complete BEFORE scheduling downstream tasks.
          // mark_completed() signals the future that engine.execute() is waiting on,
          // which may destroy the engine and its operators. We must not schedule
          // tasks that reference those operators after signaling completion.
          bool query_complete = false;
          if (completion && pipeline && pipeline->is_query_terminal()) {
            query_complete = pipeline->is_pipeline_finished();
          }

          if (!query_complete && _task_creator) {
            // Schedule consumers explicitly here to drive the scheduler's
            // round-robin rotation per-batch. notify_downstream_pipelines() in
            // the task destructor only fires once the pipeline drains —
            // mid-pipeline batches need to start rotating before that point so
            // they reach all GPUs.
            for (auto* consumer : consumers) {
              if (consumer) { _task_creator->schedule(consumer); }
            }
          }

          if (query_complete && completion) {
            // Only the query owner retires work; this worker still holds its query lease.
            completion->mark_completed();
          }
        } catch (...) {
          auto error = std::current_exception();
          _query_lifecycle.report_failure(error, query_id);
          if (completion)
            completion->report_error(error, transparent::late_failure_cause::gpu_error);
          log::log_noexcept([&] {
            try {
              std::rethrow_exception(error);
            } catch (std::exception const& e) {
              SIRIUS_LOG_ERROR("GPU task execution, retry or completion failed: {}", e.what());
            } catch (...) {
              SIRIUS_LOG_ERROR("GPU task execution, retry or completion failed: unknown error");
            }
          });
        }
      });
  } catch (const std::exception& e) {
    _query_lifecycle.report_failure(std::current_exception(), iteration_query);
    if (iteration_completion) { iteration_completion->report_error(std::current_exception()); }
    log::log_noexcept([&] {
      SIRIUS_LOG_ERROR("GPU Pipeline Executor: Exception while preparing task for dispatch: {}",
                       e.what());
    });
  } catch (...) {
    _query_lifecycle.report_failure(std::current_exception(), iteration_query);
    if (iteration_completion) { iteration_completion->report_error(std::current_exception()); }
    log::log_noexcept([] {
      SIRIUS_LOG_ERROR("GPU Pipeline Executor: unknown error while preparing task for dispatch");
    });
  }
}

gpu_pipeline_task* gpu_pipeline_executor::cast_to_gpu_pipeline_task(sirius::parallel::itask* task)
{
  // Safely cast to gpu_pipeline_task
  return dynamic_cast<gpu_pipeline_task*>(task);
}

void gpu_pipeline_executor::set_task_creator(sirius::creator::task_creator* task_creator)
{
  _task_creator = task_creator;
}

bool gpu_pipeline_executor::is_task_queue_empty() const noexcept { return _task_queue.empty(); }

executor_metrics gpu_pipeline_executor::get_metrics() const noexcept
{
  return {_tasks_executed.load(std::memory_order_relaxed)};
}

}  // namespace pipeline
}  // namespace sirius
