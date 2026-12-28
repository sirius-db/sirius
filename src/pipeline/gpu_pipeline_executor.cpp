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
#include "cuda/gpu_completion.hpp"
#include "cuda_runtime_api.h"
#include "downgrade/downgrade_executor.hpp"
#include "exec/leased_callable.hpp"
#include "log/logging.hpp"
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "op/scan/paimon/append_source.hpp"
#endif
#include "op/sirius_physical_operator.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "pipeline/task_request.hpp"
#include "telemetry-bridge/gen/quent.hpp"
#include "telemetry/telemetry_context.hpp"

#include <rmm/cuda_device.hpp>

#include <absl/cleanup/cleanup.h>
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
#include <stop_token>
#include <string>
#include <utility>
namespace sirius {
namespace pipeline {

gpu_pipeline_executor::gpu_pipeline_executor(
  sirius::exec::query_lifecycle_registry& lifecycle,
  exec::thread_pool_config config,
  cucascade::memory::memory_space* mem_space,
  exec::publisher<std::unique_ptr<task_request>> task_request_publisher,
  sirius::parallel::downgrade_executor* downgrade_executor,
  std::shared_ptr<const telemetry::telemetry_context> telemetry_context)
  : sirius::parallel::itask_executor(
      lifecycle, config, std::move(telemetry_context), mem_space->get_device_id()),
    _stream_pool(rmm::cuda_device_id{mem_space->get_device_id()}, config.num_threads),
    _task_request_publisher(std::move(task_request_publisher)),
    _memory_space(mem_space),
    _downgrade_executor(downgrade_executor)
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

void gpu_pipeline_executor::wake_admission::operator()() const noexcept
{
  std::lock_guard lock(owner->_release_mutex);
  ++owner->_release_epoch;
  owner->_released.notify_one();
}

bool gpu_pipeline_executor::yield_to_older_scan(gpu_pipeline_task_local_state const& local)
{
  std::lock_guard lock(_release_mutex);
  auto first = _oldest.lock();
  if (!first && !_pending.empty()) first = _pending.front()->order;
  return first && (!local.paimon_ticket || first->number < local.paimon_ticket->number) &&
         std::chrono::steady_clock::now() - first->since >= std::chrono::milliseconds{50};
}

bool gpu_pipeline_executor::yield_non_paimon_scan_to_handoff(gpu_pipeline_task& task,
                                                             size_t bytes_needs)
{
  if (!_task_creator) return false;
  auto* local = dynamic_cast<gpu_pipeline_task_local_state*>(task.local_state());
  if (!local || local->_start_operator_index != 0 || local->retry_count != 0 ||
      local->handoff_yields >= gpu_pipeline_task_local_state::kMaxHandoffYields) {
    return false;
  }
  auto const* pipe = task.get_pipeline();
  // Never yield downstream memory-draining pipelines or blocking join-build producers:
  // only fresh independent GPU_SCAN source tasks can safely defer behind an already-queued
  // equal-or-higher-priority aged Paimon scan without creating a hold-and-wait cycle or queue spin.
  if (!pipe) return false;
  auto const source_op = pipe->get_source();
  if (!source_op || source_op->type != op::SiriusPhysicalOperatorType::GPU_SCAN) return false;
  // Ordinary tasks must not walk the graph when no Paimon handoff is active.
  uint64_t handoff;
  {
    std::lock_guard lock(_release_mutex);
    if (!_admitted_handoff) return false;
    handoff = _admitted_handoff->handoff_id;
  }
  if (pipe->feeds_exhausted_limit() || pipe->feeds_join()) return false;
  auto const max_reservable = _memory_space->get_max_memory();
  auto const reserved       = _memory_space->get_total_reserved_memory();
  auto const unreserved     = max_reservable > reserved ? max_reservable - reserved : size_t{0};
  auto const available      = std::min(_memory_space->get_available_memory(), unreserved);
  auto const now            = std::chrono::steady_clock::now();
  std::lock_guard lock(_release_mutex);
  if (!_admitted_handoff || _admitted_handoff->handoff_id != handoff) return false;
  if (now >= _admitted_handoff->expires || _admitted_handoff->remaining_yields == 0) {
    _admitted_handoff.reset();
    return false;
  }
  if (task.get_priority() < _admitted_handoff->priority ||
      available >= memory::saturating_add(bytes_needs, _admitted_handoff->bytes)) {
    return false;
  }
  ++local->handoff_yields;
  if (--_admitted_handoff->remaining_yields == 0) { _admitted_handoff.reset(); }
  return true;
}

void gpu_pipeline_executor::retire_admitted_handoff(ticket const& t) noexcept
{
  std::lock_guard lock(_release_mutex);
  auto const retired = std::exchange(t.active_handoff, 0);
  if (retired && _admitted_handoff && _admitted_handoff->handoff_id == retired) {
    _admitted_handoff.reset();
  }
}

void gpu_pipeline_executor::validate_query_empty(query_id_t query)
{
  itask_executor::validate_query_empty(query);
  bool const retiring = !_query_lifecycle.accepts_work(query);
  bool wake           = false;
  {
    std::lock_guard lock(_release_mutex);
    for (auto const& entry : _pending) {
      if (entry->query != query) continue;
      auto const* gpu_task = cast_to_gpu_pipeline_task(entry->task.get());
      auto const* pipe     = gpu_task ? gpu_task->get_pipeline() : nullptr;
      // An exhausted downstream LIMIT completes the query without draining upstream scans
      // or requesting execution_stop. Wake admission_loop to retire the unstarted lease.
      if (!retiring || !pipe || !pipe->feeds_exhausted_limit())
        throw std::runtime_error("Paimon scan still waiting at query completion");
      wake = true;
    }
    if (wake) ++_release_epoch;
  }
  if (wake) _released.notify_one();
}

void gpu_pipeline_executor::discard_query_tasks(query_id_t query)
{
  itask_executor::discard_query_tasks(query);
  bool wake = false;
  {
    std::lock_guard lock(_release_mutex);
    for (auto const& entry : _pending) {
      if (entry->query == query) {
        wake = true;
        break;
      }
    }
    if (wake) ++_release_epoch;
  }
  if (wake) _released.notify_one();
}

void gpu_pipeline_executor::fail_unsubmitted(pending_scan const& entry)
{
  if (!entry.stop.stop_requested() && !_query_lifecycle.runtime_failed() &&
      _query_lifecycle.accepts_work(entry.query) && entry.completion)
    entry.completion->report_error("GPU executor stopped before Paimon scan admission");
}

void gpu_pipeline_executor::on_stopped()
{
  // The manager has joined. Destroy callbacks and query leases outside the lock.
  if (_admission_thread.joinable()) {
    _admission_thread.request_stop();
    _admission_thread.join();
  }
  decltype(_pending) abandoned;
  {
    std::lock_guard lock(_release_mutex);
    abandoned.swap(_pending);
    _oldest.reset();
    _admitted_handoff.reset();
    _waiting_for_release = false;
  }
  // Task destruction can finalize the last pipeline and signal success.
  for (auto const& entry : abandoned)
    fail_unsubmitted(*entry);
}

bool scan_downgrade::settled(clock::time_point now)
{
  if (!pending_) return true;
  if (pending_->wait_for(std::chrono::milliseconds{0}) != std::future_status::ready) return false;
  // Retire the request before propagating errors. A zero-byte result is
  // neither a grant nor proof that no future victim can become eligible.
  auto finished    = std::move(pending_);
  auto const freed = finished->get();
  next_            = now + std::chrono::milliseconds{freed ? 25 : 250};
  return true;
}

bool scan_downgrade::request_if_due(parallel::downgrade_executor& executor,
                                    cucascade::memory::memory_space& space,
                                    size_t bytes,
                                    std::stop_token stop,
                                    clock::time_point now)
{
  if (pending_ || stop.stop_requested() || now < next_) return false;
  auto request = std::make_shared<std::future<size_t>>();
  *request = executor.request_downgrade([pending = std::weak_ptr{request}, &space, bytes, stop] {
    if (pending.expired() || stop.stop_requested()) return true;
    auto available = space.make_reservation_or_null(bytes);
    return available && available->size() >= bytes;
  });
  pending_ = std::move(request);
  return true;
}

void gpu_pipeline_executor::admission_loop(std::stop_token shutdown)
{
  using namespace std::chrono_literals;
  std::unique_lock lock(_release_mutex);
  while (!shutdown.stop_requested()) {
    if (_pending.empty()) {
      _released.wait(lock, shutdown, [&] { return !_pending.empty(); });
      continue;
    }
    // Single remover. Manager inserts only. Never hold the queue lock across
    // lifecycle checks, allocator calls, scheduling, or task destruction.
    auto const epoch = _release_epoch.load();
    auto it          = _pending.begin();
    auto owner       = _oldest.lock();
    if (!owner || (*it)->order->number < owner->number) {
      owner   = (*it)->order;
      _oldest = owner;
    }
    bool const priority = std::chrono::steady_clock::now() - owner->since >= 50ms;
    bool dispatched     = false;
    auto next_wake      = std::chrono::steady_clock::time_point::max();
    auto remaining      = _pending.size();
    while (it != _pending.end() && remaining-- && !shutdown.stop_requested()) {
      auto& entry = **it;
      lock.unlock();
      bool drop                   = false;
      bool ready                  = false;
      sirius_pipeline const* pipe = nullptr;
      exec::queue_priority task_prio{};
      try {
        auto const* gpu_task = cast_to_gpu_pipeline_task(entry.task.get());
        if (gpu_task) {
          pipe      = gpu_task->get_pipeline();
          task_prio = gpu_task->get_priority();
        }
        drop = entry.stop.stop_requested() || !_query_lifecycle.accepts_work(entry.query) ||
               (pipe && pipe->feeds_exhausted_limit());
        if (!drop) {
          if (!entry.join_input && priority && !dispatched && owner != entry.order && pipe &&
              pipe->feeds_join()) {
            entry.join_input = true;
          }
          auto const eligible =
            !dispatched && (!priority || owner == entry.order || entry.join_input);
          // Do not transfer a task with an outstanding request. Poll all
          // waiters so a late error still reaches the originating query.
          auto const now     = std::chrono::steady_clock::now();
          bool const settled = entry.spill.settled(now);
          if (now < entry.retry_after) {
            next_wake = std::min(next_wake, entry.retry_after);
          } else if (settled && eligible) {
            auto probe = _memory_space->make_reservation_or_null(entry.bytes);
            ready      = probe && probe->size() >= entry.bytes;
            probe.reset();
            if (!ready && _downgrade_executor && entry.order == owner && !shutdown.stop_requested())
              entry.spill.request_if_due(
                *_downgrade_executor, *_memory_space, entry.bytes, entry.stop, now);
          }
        }
      } catch (...) {
        drop = true;
        _query_lifecycle.report_failure(std::current_exception(), entry.query);
        if (entry.completion) entry.completion->report_error(std::current_exception());
      }
      lock.lock();
      if (!drop && !ready) {
        ++it;
        continue;
      }
      auto selected              = std::move(*it);
      it                         = _pending.erase(it);
      _waiting_for_release       = !_pending.empty();
      uint64_t armed_handoff     = 0;
      auto const selected_ticket = selected->order;
      auto const selected_bytes  = selected->bytes;
      if (!drop && (priority || selected->reparks > 0)) {
        armed_handoff                   = ++_next_handoff_id;
        selected_ticket->active_handoff = armed_handoff;
      }
      lock.unlock();
      // Graph traversal may allocate or call operators. Recheck outside the queue
      // lock: reporting the error requests stop and re-enters wake_admission().
      if (!drop) {
        try {
          if (!pipe || !pipe->feeds_exhausted_limit()) {
            if (shutdown.stop_requested() || !_running.load() || selected->stop.stop_requested() ||
                !_query_lifecycle.accepts_work(selected->query)) {
              fail_unsubmitted(*selected);
            } else {
              _task_creator->reschedule(std::move(selected->task));
              dispatched = true;
            }
          }
        } catch (...) {
          _query_lifecycle.report_failure(std::current_exception(), selected->query);
          if (selected->completion) selected->completion->report_error(std::current_exception());
        }
        if (armed_handoff && !dispatched) retire_admitted_handoff(*selected_ticket);
      }
      selected->activity.reset();
      selected.reset();
      lock.lock();
      // Publish handoff only after reschedule() queued the Paimon task, and skip if a fast worker
      // already ran process_task() and retired active_handoff before we re-acquired _release_mutex.
      if (dispatched && armed_handoff && selected_ticket->active_handoff == armed_handoff) {
        _admitted_handoff = admitted_handoff{
          armed_handoff,
          selected_bytes,
          task_prio,
          std::chrono::steady_clock::now() + 200ms,
        };
      }
    }
    owner.reset();
    // cuCascade does not publish external frees. Silence is not evidence
    // of deadlock: a producer outside the executor may still own the bytes.
    if (!_pending.empty()) {
      auto wait_budget = std::chrono::nanoseconds{25ms};
      if (next_wake != std::chrono::steady_clock::time_point::max()) {
        auto const now = std::chrono::steady_clock::now();
        wait_budget    = now < next_wake ? std::min(wait_budget, next_wake - now) : 0ns;
      }
      if (wait_budget > 0ns) {
        _released.wait_for(
          lock, shutdown, wait_budget, [&] { return _release_epoch.load() != epoch; });
      }
    }
  }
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
    auto* task_local    = dynamic_cast<gpu_pipeline_task_local_state*>(gpu_task->local_state());
    if (!_query_lifecycle.accepts_work(query_id)) {
      if (task_local && task_local->paimon_ticket) {
        retire_admitted_handoff(*task_local->paimon_ticket);
      }
      return;
    }
    // Pass this executor's memory space so cross-space inputs (host/disk tiers and GPU data on
    // another device, which prepare clones into this space) are counted in the reservation.
    auto reservation_info = gpu_task->get_estimated_reservation_size_info(_memory_space);
    if (!reservation_info.original_request) {
      reservation_info.original_request = reservation_info.reservation_size;
    }
    auto bytes_needs  = reservation_info.reservation_size;
    auto const paimon = reservation_info.paimon_scan_floor != 0;
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    if (paimon && pipe && task_local && !task_local->paimon_ticket) {
      if (iteration_completion && iteration_completion->execution_stop_token().stop_requested())
        return;
      op::scan::paimon_parquet::check_append_sort_capacity(*pipe);
    }
#endif
    auto reserving    = [&] {
      gpu_task->telemetry_fsm().reserving({
           .requested_bytes      = reservation_info.original_request,
           .input_basis          = reservation_info.input_basis,
           .peak_estimate        = reservation_info.peak_memory_estimate,
           .bytes_to_materialize = reservation_info.bytes_to_materialize_input,
           .manager_thread       = {.target = manager_thread_handle.id(), .data = {}},
      });
    };
    // Only the accepted scan and its materialization are mandatory. A
    // cold estimate or exponential pre-take retry can exceed capacity.
    auto const capacity = _memory_space->get_max_memory();
    if (paimon && (reservation_info.paimon_scan_floor > capacity ||
                   reservation_info.bytes_to_materialize_input >
                     capacity - reservation_info.paimon_scan_floor)) {
      if (task_local && task_local->paimon_ticket) {
        retire_admitted_handoff(*task_local->paimon_ticket);
      }
      throw std::length_error(std::format(
        "Paimon scan {} unit {} needs {} bytes, capacity {} (scan {}, materialize {}, retry {})",
        reservation_info.paimon_scan_id,
        reservation_info.paimon_unit,
        bytes_needs,
        _memory_space->get_max_memory(),
        reservation_info.paimon_scan_floor,
        reservation_info.bytes_to_materialize_input,
        reservation_info.retry_reservation_floor));
    }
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
    if (capacity > 0 && bytes_needs > capacity) {
      SIRIUS_LOG_DEBUG(
        "GPU Pipeline Executor: clamping reservation request {} -> {} bytes (space max) for "
        "pipeline {} task {}",
        bytes_needs,
        capacity,
        gpu_task->get_pipeline_id(),
        gpu_task->get_task_id());
      bytes_needs                       = capacity;
      reservation_info.reservation_size = capacity;
    }
    if (!paimon) {
      auto const stop =
        iteration_completion ? iteration_completion->execution_stop_token() : std::stop_token{};
      if (!_query_lifecycle.accepts_work(query_id)) { return; }
      if (!stop.stop_requested() && yield_non_paimon_scan_to_handoff(*gpu_task, bytes_needs)) {
        slot = exec::bounded_thread_pool::slot{};
        gpu_task->telemetry_fsm().routing({
          .preferred_device_id = _memory_space->get_device_id(),
          .manager_thread      = {manager_thread_handle.id()},
        });
        _task_creator->reschedule(std::move(pipeline_task));
        return;
      }
      reserving();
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
    // Retained unsafe work may never return its reservation. Do not enter the allocator's
    // uncancellable wait: retirement must still drain the manager's host work lease.
    // TODO: wait on the space's notification channel with a timeout once cuCascade exposes
    // one. Until then this retries every millisecond; cancellation wakes it at once.
    auto reserve_while_running = [&]() -> std::unique_ptr<cucascade::memory::reservation> {
      while (_running && _query_lifecycle.accepts_work(query_id)) {
        auto result = _memory_space->make_reservation_or_null(bytes_needs);
        if (result) return result;
        if (_memory_space->get_active_reservation_count() == 0)
          return _memory_space->make_reservation_upto(bytes_needs);
        if (_query_lifecycle.wait_for_quiescing(query_id, std::chrono::milliseconds(1))) break;
      }
      return nullptr;
    };
    auto const epoch = paimon ? _release_epoch.load() : 0;
    // A join build/probe can be the only way to release retained data.
    // Downstream non-scan tasks and the downgrade executor bypass this path.
    auto const older =
      paimon && yield_to_older_scan(gpu_task->local_state()->cast<gpu_pipeline_task_local_state>());
    // Walk the graph only on contention. Save the result for parked work too.
    auto const yield = older && !(pipe && pipe->feeds_join());
    auto reservation = yield ? nullptr : _memory_space->make_reservation_or_null(bytes_needs);
    exec::query_lifecycle_registry::memory_wait_guard memory_wait_activity;
    if (!reservation || reservation->size() < bytes_needs) {
      memory_wait_activity =
        _query_lifecycle.begin_memory_wait(pipe ? pipe->get_query_id() : make_query_id(0));
    }
    if (paimon) {
      auto& local = gpu_task->local_state()->cast<gpu_pipeline_task_local_state>();
      auto const stop =
        iteration_completion ? iteration_completion->execution_stop_token() : std::stop_token{};
      if (stop.stop_requested() || !_query_lifecycle.accepts_work(query_id) ||
          (pipe && pipe->feeds_exhausted_limit())) {
        if (local.paimon_ticket) retire_admitted_handoff(*local.paimon_ticket);
        return;
      }
      if (!reservation || reservation->size() < bytes_needs) {
        auto const actual = reservation ? reservation->size() : 0;
        reservation.reset();
        slot = exec::bounded_thread_pool::slot{};
        if (!_task_creator) throw std::logic_error("Missing scheduler for Paimon admission");
        // Leave the GPU queue before parking. Each return to the scheduler
        // queues this same task again, even when it already has a ticket.
        gpu_task->telemetry_fsm().routing({
          .preferred_device_id = _memory_space->get_device_id(),
          .manager_thread      = {manager_thread_handle.id()},
        });
        if (!local.paimon_ticket &&
            gpu_task->redirect_append_scan(_memory_space->get_device_id(),
                                           _task_creator->get_active_gpu_ids(query_id))) {
          memory_wait_activity.reset();
          _task_creator->reschedule(std::move(pipeline_task));
          return;
        }
        auto const join_input   = older ? !yield : pipe && pipe->feeds_join();
        bool const was_admitted = local.paimon_ticket != nullptr;
        if (!was_admitted) {
          local.paimon_ticket =
            std::make_shared<ticket const>(++_next_ticket, std::chrono::steady_clock::now());
          local.set_preferred_device_id(_memory_space->get_device_id());
        }
        uint32_t const reparks =
          was_admitted ? local.paimon_ticket->reparks.fetch_add(1, std::memory_order_relaxed) + 1
                       : 0;
        auto const backoff =
          reparks >= 2 ? std::chrono::milliseconds{1u << std::min<uint32_t>(reparks - 2, 4u)}
                       : std::chrono::milliseconds{0};
        auto const retry_after = backoff.count() ? std::chrono::steady_clock::now() + backoff
                                                 : std::chrono::steady_clock::time_point{};
        SIRIUS_LOG_DEBUG(
          "Paimon scan {} unit {} task {} ticket {} epoch {} reparks {} backoff_ms {} needs {} "
          "granted {}",
          reservation_info.paimon_scan_id,
          reservation_info.paimon_unit,
          gpu_task->get_task_id(),
          local.paimon_ticket->number,
          epoch,
          reparks,
          backoff.count(),
          bytes_needs,
          actual);
        if (reparks >= 4 && (reparks & (reparks - 1)) == 0) {
          SIRIUS_LOG_WARN(
            "Paimon scan {} unit {} task {} ticket {} re-parked {} times after admission "
            "preemption (needs {}, granted {}, backoff {} ms)",
            reservation_info.paimon_scan_id,
            reservation_info.paimon_unit,
            gpu_task->get_task_id(),
            local.paimon_ticket->number,
            reparks,
            bytes_needs,
            actual,
            backoff.count());
        }
        if (!_admission_thread.joinable())
          _admission_thread =
            std::jthread([this](std::stop_token token) { admission_loop(token); });
        auto pending = std::unique_ptr<pending_scan>(
          new pending_scan{query_id,
                           iteration_completion,
                           stop,
                           bytes_needs,
                           join_input,
                           local.paimon_ticket,
                           std::move(memory_wait_activity),
                           std::stop_callback{stop, wake_admission{this}},
                           {},
                           {},
                           reparks,
                           retry_after});
        {
          std::lock_guard lock(_release_mutex);
          auto const retired = std::exchange(pending->order->active_handoff, 0);
          if (retired && _admitted_handoff && _admitted_handoff->handoff_id == retired) {
            _admitted_handoff.reset();
          }
          auto pos = _pending.begin();
          while (pos != _pending.end() && (*pos)->order->number < pending->order->number)
            ++pos;
          auto inserted        = _pending.insert(pos, std::move(pending));
          (*inserted)->task    = std::move(pipeline_task);
          _waiting_for_release = true;
          ++_release_epoch;
        }
        _released.notify_one();
        return;
      }
      if (local.paimon_ticket) retire_admitted_handoff(*local.paimon_ticket);
      local.paimon_ticket.reset();
      local.paimon_tried_devices = 0;
      reserving();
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
      reservation = reserve_while_running();
    }
    // Cancellation, a runtime failure or executor stop ended the wait. The query already has its
    // outcome, so its remaining tasks are dropped without an ERROR line each.
    auto cancelled_before_dispatch = [&] {
      if (_running && _query_lifecycle.accepts_work(query_id)) return false;
      // After a runtime failure the query thread reports the typed runtime-unavailable error
      // from its health check. A string here would win the completion first and hide it, so an
      // S3 query would report an unsupported fallback instead of the device failure. Failed
      // health is published before queries quiesce, so it is visible here.
      if (iteration_completion && !_query_lifecycle.runtime_failed())
        iteration_completion->report_error("GPU task cancelled before dispatch");
      return true;
    };
    if (!reservation) {
      if (cancelled_before_dispatch()) return;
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
            ->request_downgrade(
              [this, query_id, mem_space, bytes_needs, &new_reservation, &reservation_mutex]() {
                std::lock_guard<std::mutex> lock(reservation_mutex);
                if (!_running || !_query_lifecycle.accepts_work(query_id)) return true;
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
        reservation = reserve_while_running();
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
        if (cancelled_before_dispatch()) return;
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
    if (cancelled_before_dispatch()) return;
    memory_wait_activity.reset();
    if (auto* local_state = dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(
          gpu_task->local_state())) {
      local_state->set_reservation(std::move(reservation), reservation_info);
    } else {
      SIRIUS_LOG_ERROR("GPU Pipeline Executor: Failed to cast local state for task {}",
                       gpu_task->get_task_id());
      if (auto handler = gpu_task->get_completion_handler()) {
        handler->report_error("GPU Pipeline Executor: Failed to cast local state for task " +
                              std::to_string(gpu_task->get_task_id()));
      }
      return;
    }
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
    struct execution_owners {
      static void* operator new(std::size_t size)
      {
        if (auto* hooks = gpu_completion_test_hooks::current;
            hooks && hooks->before_task_owner_allocation)
          hooks->before_task_owner_allocation();
        return ::operator new(size);
      }
      static void operator delete(void* owner) noexcept { ::operator delete(owner); }
      execution_owners(cucascade::memory::borrowed_stream&& stream,
                       std::unique_ptr<parallel::itask>&& task) noexcept
        : stream(std::move(stream)), task(std::move(task))
      {
      }
      cucascade::memory::borrowed_stream stream;
      std::unique_ptr<parallel::itask> task;
      std::unique_ptr<op::operator_data> retry_input;
    };
    // Allocate the retention owner before any task work can be submitted to the GPU.
    auto owners =
      std::make_unique<execution_owners>(std::move(exc_stream), std::move(pipeline_task));
    auto work = owners->task->take_work_lease();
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
       paimon,
       owners     = std::move(owners),
       consumers  = std::move(output_consumers),
       completion = std::move(completion),
       pipeline]() mutable {
        auto& task                   = owners->task;
        auto& exc_stream             = owners->stream;
        absl::Cleanup notify_release = [this] {
          ++_release_epoch;
          if (_waiting_for_release.load()) {
            std::lock_guard lock(_release_mutex);
            _released.notify_one();
          }
        };
        // The enclosing leased callable retains all captures through this error boundary.
        try {
          try {
            if (paimon && (!_query_lifecycle.accepts_work(query_id) ||
                           (completion && completion->execution_stop_token().stop_requested())))
              return;
            if (completion) completion->record_task_started();
            task->execute(::cuda::stream_ref{exc_stream.get()});
            _tasks_executed.fetch_add(1, std::memory_order_relaxed);
          } catch (task_reschedule_exception& ex) {
            // Cancellation may already have won the query result, but it cannot release an
            // intermediate input until submitted work has completed.
            auto retry_completion =
              join_gpu_work(::cuda::stream_ref{exc_stream.get()}, gpu_completion_point::retry);
            if (!retry_completion) {
              owners->retry_input = ex.release_intermediate_data();
              retry_completion.error.remember_prior_error(std::current_exception());
              throw retry_completion.error;
            }
            if (completion && completion->has_error()) { return; }
            auto* gpu_task = cast_to_gpu_pipeline_task(task.get());
            if (!gpu_task) {
              if (completion) completion->report_error("GPU Pipeline Executor: invalid retry task");
              return;
            }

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
            if (auto pipelineable_data =
                  dynamic_cast<op::pipelineable_operator_data*>(intermediate_data.get())) {
              // We want to release the read-only lock on the data so that when its added back to
              // the task queue it could be downgraded if needed. This comes before
              // shrink_for_retry(): the input can only spill or drop batches it no longer pins.
              pipelineable_data->remove_read_only_lock();
            }
            // On a GPU OOM, let the input shrink its own working set; a retry that shrank keeps
            // the reservation floor it had before this OOM instead of the raised one. The retry
            // count still increments, so the retry cap bounds a run of shrinks. Exhausted HOST
            // staging is no shortage of the task's GPU memory, so the input is not asked.
            bool const gpu_oom = dynamic_cast<oom_reschedule_exception*>(&ex) != nullptr &&
                                 dynamic_cast<host_staging_reschedule_exception*>(&ex) == nullptr;
            bool const shrank =
              gpu_oom && intermediate_data && intermediate_data->shrink_for_retry();
            if (shrank) {
              SIRIUS_LOG_WARN(
                "GPU Pipeline Executor: input of task {} (original task {}) shrank for retry {}; "
                "keeping the reservation floor from before this OOM",
                gpu_task->get_task_id(),
                orig_task_id,
                next_retry_count);
            }

            // Build the rescheduled task via virtual factory (preserves derived type).
            auto new_local_state = std::make_unique<gpu_pipeline_task_local_state>(
              std::move(intermediate_data), ex.get_resume_operator_index());
            new_local_state->retry_count      = next_retry_count;
            new_local_state->original_task_id = orig_task_id;
            if (cur_local) {
              if (shrank) {
                new_local_state->inherit_retry_reservation_floor_before_last_oom(*cur_local);
              } else {
                new_local_state->inherit_retry_reservation_floor(*cur_local);
              }
            }

            // Preserve the per-task device pin across reschedule. Dropping it lets
            // an OOM'd partition task scatter to the wrong GPU and touch a cuco
            // table built on another device (cudaErrorInvalidValue). Only the
            // local_state pin needs copying; a global-state pin already survives.
            if (cur_local && cur_local->get_preferred_device_id().has_value()) {
              new_local_state->set_preferred_device_id(
                cur_local->get_preferred_device_id().value());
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
            std::this_thread::sleep_for(
              std::chrono::milliseconds(completion && completion->injections
                                          ? completion->injections->gpu_task_retry_backoff_ms
                                          : 50));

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
          // Read before this report: a task that fails after its query already has an outcome,
          // such as one stopped while waiting for a batch, is not a new failure.
          bool const query_already_failed = completion && completion->has_error();
          bool const runtime_failure      = _query_lifecycle.report_failure(error, query_id);
          if (is_unjoined_gpu_work(error)) retain_unjoined_owner(owners);
          if (completion)
            completion->report_error(error, transparent::late_failure_cause::gpu_error);
          // Reporting and retention above are unconditional. Only the log level differs: fatal
          // device errors and unconfirmed completion always log at ERROR.
          bool const follow_on = query_already_failed && !runtime_failure;
          log::log_noexcept([&] {
            std::string what = "unknown error";
            try {
              std::rethrow_exception(error);
            } catch (std::exception const& e) {
              what = e.what();
            } catch (...) {
            }
            if (follow_on) {
              SIRIUS_LOG_DEBUG("GPU task failed after its query had already failed: {}", what);
            } else {
              SIRIUS_LOG_ERROR("GPU task execution, retry or completion failed: {}", what);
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

bool gpu_pipeline_executor::is_task_queue_empty() const noexcept
{
  return !_waiting_for_release.load() && _task_queue.empty();
}

executor_metrics gpu_pipeline_executor::get_metrics() const noexcept
{
  return {_tasks_executed.load(std::memory_order_relaxed)};
}

}  // namespace pipeline
}  // namespace sirius
