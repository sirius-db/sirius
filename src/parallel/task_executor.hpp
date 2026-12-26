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

#include "exec/bounded_thread_pool.hpp"
#include "exec/config.hpp"
#include "exec/invocable.hpp"
#include "exec/multi_index_priority_queue.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "parallel/task.hpp"
#include "query_id.hpp"
#include "telemetry-bridge/gen/quent.hpp"

#include <atomic>
#include <memory>
#include <optional>
#include <thread>

namespace sirius {
namespace telemetry {
class telemetry_context;
}  // namespace telemetry

namespace parallel {

/// Drain a stopped dispatch queue. Dropping open GPU work must fail its
/// query before the last task destructor can finalize its pipeline.
void drain_stopped_tasks(exec::multi_index_priority_queue<itask>& queue,
                         exec::query_lifecycle_registry& lifecycle);

/**
 * @brief Abstract base class for all task executors.
 *
 * Holds the common infrastructure shared by gpu_pipeline_executor,
 * duckdb_scan_executor, and downgrade_executor:
 *   - a bounded_thread_pool for concurrency control and task execution
 *   - an inspectable MPSC task queue
 *   - a manager thread that drives the dispatch loop
 *
 * Subclasses must implement manager_loop() and may override the virtual
 * hooks get_per_thread_init(), on_start(), on_stop(), and on_stopped() for
 * any executor-specific startup/shutdown behaviour.
 */
class itask_executor {
 public:
  /**
   * @param device_id GPU this executor is bound to, if any. Used to parent the
   * task-queue telemetry under that GPU's device group instead of the engine.
   */
  explicit itask_executor(sirius::exec::query_lifecycle_registry& lifecycle,
                          exec::thread_pool_config config,
                          std::shared_ptr<const telemetry::telemetry_context> telemetry_context,
                          std::optional<int> device_id = std::nullopt);

  virtual ~itask_executor();

  // Non-copyable and non-movable
  itask_executor(const itask_executor&)            = delete;
  itask_executor& operator=(const itask_executor&) = delete;
  itask_executor(itask_executor&&)                 = delete;
  itask_executor& operator=(itask_executor&&)      = delete;

  /**
   * @brief Schedule a task for execution.
   *
   * A no-op when the lifecycle gate reports that the task's query is tearing down: the OOM
   * reschedule path re-enters here from a worker thread long after a drain may have passed.
   */
  bool schedule(std::unique_ptr<itask> task);

  /**
   * @brief Start the executor: creates the thread pool and manager thread.
   *
   * Calls get_per_thread_init() to obtain any per-worker-thread init function,
   * then calls on_start() after launching the manager thread so subclasses can
   * start additional threads (e.g. a monitor thread).
   */
  void start();

  /**
   * @brief Stop the executor and wait for all in-flight work to finish.
   *
   * Stops the kiosk, interrupts the task queue, calls on_stop() (so subclasses
   * can join extra threads before the manager thread is joined), joins the
   * manager thread, waits for all kiosk tickets to be released, stops the
   * thread pool, then calls on_stopped() for any final cleanup.
   */
  void stop();

  /**
   * @brief Block until all in-flight tasks complete. Convenience wrapper over the pool.
   */
  void wait_all();

  /**
   * @brief Drain any leftover tasks remaining in the queue, for every query.
   */
  void drain_leftover_tasks();

  /**
   * @brief Drain in-flight tasks and restart the manager, ready for the next query.
   *
   * Stops the kiosk and interrupts the queue so the manager exits, waits for
   * all in-flight thread-pool tasks, drains the queue, then re-enables both
   * and restarts the manager thread.
   */
  void drain_and_wait();

  /// Validate successful completion after publication settles. Never drops queued execution
  /// tasks or waits for workers; the owner uses the lifecycle work barrier afterward.
  virtual void validate_query_empty(sirius::query_id_t query_id);

  /// Discard this query's queued pool callables after publication settles, without waiting.
  /// Accepted staging tasks stay queued for their manager to preserve readiness handoffs.
  /// The owner must wait for work leases before releasing query resources.
  virtual void discard_query_tasks(sirius::query_id_t query_id);

 protected:
  /**
   * @brief Stop the manager thread and wait for all in-flight pool work.
   *
   * Releasing the manager's pool slot is a PRECONDITION for wait_all(), not an optimization:
   * manager_loop() reserves a slot and then blocks in pop(), so an idle manager holds an active
   * slot forever and wait_all() (which waits for active_ == 0) would never return.
   *
   * Used by the whole-executor drain.
   * Production per-query retirement leaves the manager running.
   */
  void quiesce_manager();

  /// \brief Re-arm the pool and queue and restart the manager thread after quiesce_manager().
  void resume_manager();

  /**
   * @brief Main dispatch loop — must be implemented by each subclass.
   *
   * Called on the dedicated manager thread. Responsible for acquiring kiosk
   * tickets, popping tasks from _task_queue, and submitting them to
   * _thread_pool.
   */
  virtual void manager_loop() = 0;

  /**
   * @brief Return a per-worker-thread init function for the thread pool.
   *
   * Called once during start() before the thread pool is created. The default
   * returns nullptr (no per-thread init). Override to set the CUDA device or
   * perform other per-thread setup.
   */
  virtual sirius::exec::invocable<void()> get_per_thread_init() { return nullptr; }

  /**
   * @brief Called from start() after the manager thread is launched.
   *
   * Override to start additional threads (e.g. a monitor thread in
   * downgrade_executor).
   */
  virtual void on_start() {}

  /**
   * @brief Called from stop() after the task queue is interrupted, before the
   * manager thread is joined.
   *
   * Override to join any extra threads (e.g. the monitor thread in
   * downgrade_executor) that must finish before the manager exits.
   */
  virtual void on_stop() {}

  /**
   * @brief Called after the manager has joined and workers are idle, both
   * on stop and on whole-executor drain. A drain may restart the manager.
   */
  virtual void on_stopped() {}

 protected:
  std::atomic<bool> _running{false};
  exec::thread_pool_config _config;
  std::unique_ptr<exec::bounded_thread_pool> _bounded_pool;
  /// Ordered by task priority and indexed by query, so one query's queued work can be
  /// dropped without touching another's. Keys come from pipeline::index_keys_for, the
  /// same extractor the task_scheduler's queue uses.
  exec::multi_index_priority_queue<itask> _task_queue;
  /// Non-owning; the runtime or test fixture must outlive this executor.
  exec::query_lifecycle_registry& _query_lifecycle;
  std::thread _manager_thread;
  std::shared_ptr<const telemetry::telemetry_context> _telemetry_context;
  quent::Handle<quent::TaskQueue> _task_queue_telemetry;
};

}  // namespace parallel
}  // namespace sirius
