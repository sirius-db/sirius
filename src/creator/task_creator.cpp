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

#include "creator/task_creator.hpp"

#include "exec/leased_callable.hpp"
#include "log/logging.hpp"
#include "memory/topology_index.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/task_scheduler.hpp"
#include "pipeline/task_submission.hpp"
#include "planner/query.hpp"
#include "planner/query_index.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb/execution/execution_context.hpp>
#include <duckdb/parallel/thread_context.hpp>

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace sirius::creator {

//------------------------------------------------------------------------------
// task_creator
//------------------------------------------------------------------------------

task_creator::task_creator(sirius::exec::query_lifecycle_registry& lifecycle,
                           task_creator_config config,
                           sirius::memory::sirius_memory_reservation_manager& mem_res_mgr,
                           std::shared_ptr<const sirius::memory::topology_index> topology_index)
  : _query_lifecycle(lifecycle),
    _running(false),
    _config(std::move(config)),
    _mem_res_mgr(mem_res_mgr),
    _task_creation_queue([](const task_creation_request& request) -> exec::index_keys {
      // The request carries ALL of its own keys, resolved at schedule() time where the node's
      // pipeline (and therefore its query, priority and type) is unambiguously alive. Nothing
      // here dereferences `node`: this runs inside the queue mutex on every push, and reading a
      // freed operator there would corrupt the index of a queue every query shares. The query key
      // is what makes drain(query_index{...}) able to drop one query's pending requests and leave
      // every other query's in place.
      return exec::index_keys{request.priority,
                              request.operator_type,
                              static_cast<exec::query_key>(sirius::value_of(request.query_id)),
                              request.device_id};
    }),
    _topology_index(std::move(topology_index))
{
  // NUMA-aware GPU routing (HOST-data locality via gpus_of(numa)) is served by
  // the shared topology_index; no ad-hoc device<->NUMA maps are built here.
  // numa_node -1 ("unknown", per the Linux /sys/bus/pci/devices/*/numa_node
  // convention on non-NUMA / single-NUMA hosts) is the index's grouping key and
  // is queried verbatim at routing time.
}

task_creator::~task_creator() { stop(); }

void task_creator::set_active_gpu_ids(sirius::query_id_t query_id,
                                      std::vector<int> ids,
                                      std::size_t full_count)
{
  std::lock_guard<std::mutex> lock(_global_state_mutex);
  auto it = _query_task_global_states.find(query_id);
  if (it == _query_task_global_states.end()) {
    // this should never happen in practice, but happens often in unit tests.
    SIRIUS_LOG_WARN("task_creator::set_active_gpu_ids: no state registered for query {}; ",
                    query_id);
    return;
  }
  it->second->active_gpu_ids = std::move(ids);
  it->second->full_gpu_count = full_count;
}

std::vector<int> task_creator::get_active_gpu_ids(sirius::query_id_t query_id) const
{
  auto state = get_query_task_global_state(query_id);
  return state ? state->active_gpu_ids : std::vector<int>{};
}

std::shared_ptr<task_creator::query_task_global_state> task_creator::get_query_task_global_state(
  sirius::query_id_t query_id) const
{
  std::lock_guard<std::mutex> lock(_global_state_mutex);
  auto it = _query_task_global_states.find(query_id);
  return it == _query_task_global_states.end() ? nullptr : it->second;
}

void task_creator::set_client_context(sirius::query_id_t query_id,
                                      ::duckdb::ClientContext& client_context)
{
  std::lock_guard<std::mutex> lock(_global_state_mutex);
  // The window begins before the plan exists, so this is where the query's entry is created;
  // prepare_for_query then fills in the pipeline global states.
  auto& state = _query_task_global_states[query_id];
  if (!state) { state = std::make_shared<query_task_global_state>(); }
  state->client_context = std::addressof(client_context);
}

void task_creator::set_task_scheduler(sirius::pipeline::task_scheduler& task_scheduler)
{
  std::lock_guard<std::mutex> lock(_global_state_mutex);
  _task_scheduler = &task_scheduler;
}

void task_creator::publish_pipeline_closure(sirius::query_id_t query_id,
                                            std::size_t pipeline_id,
                                            std::size_t source_operator_id) noexcept
{
  _query_event_publisher->publish_pipeline_closed(query_id, pipeline_id, source_operator_id);
}

void task_creator::prepare_for_query(const sirius::planner::query& query,
                                     std::shared_ptr<pipeline::completion_handler> handler)
{
  const auto query_id = query.query_id();

  auto state = get_query_task_global_state(query_id);
  if (!state) {
    throw sirius::internal_exception(
      "task_creator::prepare_for_query: no state registered for query {}; "
      "set_client_context must run first (execution-window begin)",
      query_id);
  }

  const auto& pipelines = query.get_pipelines();

  auto* sirius_ctx =
    state->client_context->registered_state->Get<duckdb::SiriusContext>("sirius_state").get();
  std::shared_ptr<const telemetry::telemetry_context> telemetry_context =
    sirius_ctx->get_telemetry_context();

  state->completion_handler = handler;

  auto pipeline_priorities = compute_pipeline_priorities(query);
  auto const host_spaces   = _mem_res_mgr.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  auto const* host_staging_space = host_spaces.empty() ? nullptr : host_spaces.front();

  // Filled once, here, and never mutated afterwards: task-creation workers read it without a
  // lock, holding only their shared_ptr to this state. Note the map is NOT cleared — other
  // queries own their own entries, and this one is brand new.
  for (const auto& pipeline : pipelines) {
    if (pipeline->is_query_terminal()) { pipeline->set_completion_handler(handler); }
    auto source_operator = pipeline->get_source();
    if (source_operator == nullptr) {
      SIRIUS_LOG_WARN("Pipeline has no source operator; skipping task creation for this pipeline.");
      continue;
    }
    size_t operator_id = source_operator->get_operator_id();
    auto gs            = std::make_shared<pipeline::gpu_pipeline_task_global_state>(
      pipeline, telemetry_context, host_staging_space);
    gs->set_completion_handler(handler);
    if (auto it = pipeline_priorities.find(pipeline.get()); it != pipeline_priorities.end()) {
      gs->set_priority(it->second);
      // Mirror it onto the pipeline so schedule() can key a request without locking.
      pipeline->set_priority(it->second);
    }
    state->global_states.emplace(operator_id, std::move(gs));
  }

  {
    std::lock_guard<std::mutex> lookahead_lock(state->lookahead_mutex);
    state->lookahead_queue.clear();
    auto scan_operators            = query.get_scan_operators();
    state->index_of_next_lookahead = 0;
    if (!scan_operators.empty()) {
      auto begin = scan_operators.begin() + 1;
      for (auto it = begin; it != scan_operators.end(); ++it) {
        state->lookahead_queue.push_back(*it);
      }
    }
  }

  // Last: an exchange or streaming source schedules from another thread once its pipeline has a
  // creator, and a worker that finds no global state for the source drops the batch it took. An
  // exchange source notified earlier schedules nothing; it is scheduled again when its stream
  // ends, which waits on this rank's own producer and so comes after the query starts.
  for (const auto& pipeline : pipelines) {
    pipeline->set_task_creator(this);
  }
}

std::unordered_map<const pipeline::sirius_pipeline*, exec::queue_priority>
task_creator::compute_pipeline_priorities(const sirius::planner::query& query) const
{
  // Partition the pipeline DAG into branches (linear chains between branch points) and give each
  // pipeline a scheduling priority. LOWER priority values are dispatched first by the pipeline-
  // level priority queue, so a pipeline's priority ascends with its execution order. The final
  // priorities are compacted to a dense, contiguous 0..N-1 range (N = number of pipelines) so the
  // assignment is easy to read off against the plan. The rules (see query_index for the branch
  // definition):
  //   - Branches are ordered by plan order; an earlier branch is ALWAYS strictly lower (runs
  //     first) than a later one (guaranteed by a per-branch stride larger than any branch length).
  //   - Within a branch, source ranks the head (closest to the scan) lowest; sink reverses it.
  //   - A pipeline shared by several branches (a join/merge endpoint) takes the MIN priority of
  //     the branches that reach it, so it runs as soon as its earliest-needed branch wants it.
  //   - SIRIUS_PRIORITY_DOWNSTREAM_FIRST=1 reverses the final ranking: pipelines closer to the
  //     query's result run first, so data already produced is consumed (and its memory freed)
  //     before more is scanned. A shared endpoint then takes the MAX instead of the MIN.
  std::unordered_map<const pipeline::sirius_pipeline*, exec::queue_priority> priorities;

  auto options  = planner::build_index_options{.branch_order = planner::barrier_order{}};
  auto index    = planner::query_index::build_index(query, options);
  auto branches = index->get_branches();
  if (branches.empty()) { return priorities; }

  const bool sink_first = _config.priority == priority_order::sink;

  // Stride larger than any branch length keeps cross-branch ordering strictly dominant over the
  // within-branch offset.
  std::size_t max_branch_len = 0;
  for (const auto& chain : branches) {
    max_branch_len = std::max(max_branch_len, chain.size());
  }
  const exec::queue_priority stride = static_cast<exec::queue_priority>(max_branch_len) + 1;

  // Downstream-first reverses the final ranking, so a shared endpoint must then rank after every
  // branch that feeds it (the max), or it would land behind its own probe-side scan.
  static const bool downstream_first = [] {
    auto const* env = std::getenv("SIRIUS_PRIORITY_DOWNSTREAM_FIRST");
    return env != nullptr && std::string_view{env} == "1";
  }();
  const std::size_t num_branches = branches.size();
  for (std::size_t b = 0; b < num_branches; ++b) {
    const auto& chain               = branches[b];
    const auto len                  = chain.size();
    const exec::queue_priority base = static_cast<exec::queue_priority>(b) * stride;
    for (std::size_t pos = 0; pos < len; ++pos) {
      // source: head (pos 0) gets the smallest offset so it runs first; sink reverses
      // within-branch.
      const exec::queue_priority within   = sink_first
                                              ? static_cast<exec::queue_priority>(len - 1 - pos)
                                              : static_cast<exec::queue_priority>(pos);
      const exec::queue_priority priority = base + within;
      auto [it, inserted]                 = priorities.try_emplace(chain[pos], priority);
      if (!inserted) {
        it->second =
          downstream_first ? std::max(it->second, priority) : std::min(it->second, priority);
      }
    }
  }

  // The strided values above are correct in relative order but sparse (short branches leave gaps).
  // Compact them to a dense 0..N-1 range by ranking the assigned priorities: each branch occupies a
  // disjoint value range and a shared endpoint's min comes from a single branch's range, so every
  // pipeline's raw priority is distinct and the rank is a clean bijection preserving execution
  // order.
  std::vector<exec::queue_priority> sorted;
  sorted.reserve(priorities.size());
  for (const auto& [pipeline, priority] : priorities) {
    sorted.push_back(priority);
  }
  std::sort(sorted.begin(), sorted.end());
  // Inject the query id into the high 32 bits so tasks are ordered by query first, then by the
  // within-query pipeline rank in the low 32 bits. The priority queue picks the LOWEST value first,
  // so an earlier query (smaller id) always runs before a later one, and within a query the dense
  // 0..N-1 rank preserves pipeline execution order. See query_priority_bits() for the
  // range-checking contract that keeps the packed value non-negative.
  const exec::queue_priority query_bits = sirius::query_priority_bits(query.query_id());
  for (auto& [pipeline, priority] : priorities) {
    auto rank = std::lower_bound(sorted.begin(), sorted.end(), priority) - sorted.begin();
    if (downstream_first) { rank = static_cast<decltype(rank)>(sorted.size()) - 1 - rank; }
    priority = query_bits | static_cast<exec::queue_priority>(rank);
  }

  // A pipeline whose source asks to run ahead of its producer (runs_ahead_of_producer()) trades
  // places with it. Such pipelines form chains, consumer above producer; the priorities a chain
  // holds are handed out again from its last consumer down to its first producer, so the chain
  // keeps its place among the other pipelines and only its internal order is reversed.
  std::unordered_map<const pipeline::sirius_pipeline*, const pipeline::sirius_pipeline*> producer;
  std::unordered_set<const pipeline::sirius_pipeline*> is_producer;
  for (const auto& entry : priorities) {
    const auto* pipeline = entry.first;
    auto source          = pipeline->get_source();
    if (!source || !source->runs_ahead_of_producer()) { continue; }
    const pipeline::sirius_pipeline* only = nullptr;
    bool single                           = true;
    for (auto const port_id : source->get_port_ids()) {
      auto* port = source->get_port(port_id);
      if (port == nullptr || port->repo == nullptr || !port->src_pipeline) { continue; }
      single = single && (only == nullptr || only == port->src_pipeline.get());
      only   = port->src_pipeline.get();
    }
    if (!single || only == nullptr || only == pipeline || !priorities.contains(only)) { continue; }
    producer.emplace(pipeline, only);
    is_producer.insert(only);
  }
  for (const auto& link : producer) {
    const auto* consumer = link.first;
    if (is_producer.contains(consumer)) { continue; }  // not the last consumer of its chain
    std::vector<const pipeline::sirius_pipeline*> chain{consumer};
    for (auto it = producer.find(consumer); it != producer.end(); it = producer.find(it->second)) {
      if (std::find(chain.begin(), chain.end(), it->second) != chain.end()) { break; }
      chain.push_back(it->second);
    }
    std::vector<exec::queue_priority> held;
    held.reserve(chain.size());
    for (const auto* pipeline : chain) {
      held.push_back(priorities.at(pipeline));
    }
    std::sort(held.begin(), held.end());
    for (std::size_t i = 0; i < chain.size(); ++i) {
      priorities[chain[i]] = held[i];
    }
  }
  return priorities;
}

void task_creator::discard_pending_tasks(sirius::query_id_t query_id)
{
  // Queue disposal is not a lifetime barrier. The owner has settled publication and will
  // wait for leases, including requests already held by the manager or a worker.
  _task_creation_queue.drain(
    exec::query_index{static_cast<exec::query_key>(sirius::value_of(query_id))});
  if (_bounded_pool) { _bounded_pool->discard_queued(query_id); }
}

void task_creator::reset(sirius::query_id_t query_id)
{
  // A closed gate makes the zero-activity observation stable: no new borrower can enter.
  if (auto state = _query_lifecycle.state(query_id)) {
    auto activity = _query_lifecycle.activity(query_id);
    if (*state != exec::query_lifecycle_state::quiescing || activity.submissions || activity.work) {
      throw std::logic_error("task_creator::reset requires a retired query");
    }
  }
  std::shared_ptr<query_task_global_state> state;
  {
    std::lock_guard<std::mutex> lock(_global_state_mutex);
    auto it = _query_task_global_states.find(query_id);
    if (it == _query_task_global_states.end()) { return; }
    state = std::move(it->second);
    _query_task_global_states.erase(it);
  }
  // State, including lookahead hints, is released outside the lock after the work barrier.
}

void task_creator::reset_all()
{
  std::vector<sirius::query_id_t> query_ids;
  {
    std::lock_guard<std::mutex> lock(_global_state_mutex);
    query_ids.reserve(_query_task_global_states.size());
    for (const auto& [query_id, state] : _query_task_global_states) {
      query_ids.push_back(query_id);
    }
  }
  // Shutdown has stopped producers/workers; dispose of any requests left in their queues.
  for (const auto query_id : query_ids) {
    discard_pending_tasks(query_id);
    reset(query_id);
  }
}

next_task_result task_creator::get_operator_for_next_task(
  op::sirius_physical_operator* node,
  std::vector<std::shared_ptr<pipeline::sirius_pipeline>>& visited_pipelines)
{
  // The only case with nobody to blame: there was no operator to ask.
  if (node == nullptr) { return {nullptr, false}; }
  if (auto pipeline = node->get_pipeline()) { visited_pipelines.push_back(std::move(pipeline)); }

  auto hint = node->get_next_task_hint();
  if (!hint.has_value()) { return {node, false}; }

  if (hint.value().hint == op::TaskCreationHint::READY) {
    if (hint.value().producer == nullptr) {
      throw std::runtime_error(
        "During get_operator_for_next_task Producer is nullptr for operator " + node->get_name());
    }
    // WSM TODO: how do we handle other ports that are not default?
    return {hint.value().producer, true};
  }

  if (hint.value().hint == op::TaskCreationHint::WAITING_FOR_INPUT_DATA) {
    auto const deeper = get_operator_for_next_task(hint.value().producer, visited_pipelines);
    // A null producer means the chain ran out below us, so this node is the last
    // one that was actually asked -- keep it rather than propagating the null,
    // or the failure loses its subject on the way back up.
    if (deeper.op == nullptr) { return {node, false}; }
    return deeper;
  }

  return {node, false};
}

namespace {
//! Set for the duration of a creation-worker lambda, so stop() can assert it is not being called
//! from inside its own pool (see task_creator::stop).
thread_local bool t_in_creation_worker = false;
}  // namespace

void task_creator::stop()
{
  // Calling this from a creation worker is a guaranteed self-deadlock: do_stop_thread_pool()
  // calls _bounded_pool->wait_all(), which blocks until active_ == 0, but the calling worker IS
  // an active slot. If it somehow got past, _bounded_pool.reset() would join the calling thread
  // with itself inside a noexcept function. The rogue call sites that did this are gone; assert
  // so a new one is caught in a debug build rather than hanging CI.
  assert(!t_in_creation_worker &&
         "task_creator::stop() must not be called from one of its own pool workers");

  _task_creation_queue.interrupt();
  std::lock_guard<std::mutex> lock(_thread_pool_mutex);
  do_stop_thread_pool();
}

void task_creator::start_thread_pool()
{
  std::lock_guard<std::mutex> lock(_thread_pool_mutex);
  bool expected = false;
  if (!_running.compare_exchange_strong(expected, true)) { return; }
  // Re-arm the request queue. stop_thread_pool() calls
  // _task_creation_queue.interrupt() so the manager's pop() unblocks; without
  // a paired reactivate() here, subsequent schedule() pushes silently no-op
  // and the next query's manager_loop sees an empty/inactive queue forever.
  _task_creation_queue.reactivate();
  _bounded_pool =
    std::make_unique<exec::bounded_thread_pool>(_config.thread_pool.num_threads,
                                                _config.thread_pool.thread_name_prefix,
                                                _config.thread_pool.cpu_affinity_list);
  _manager_thread = std::thread(&task_creator::manager_loop, this);
}

void task_creator::do_stop_thread_pool()
{
  bool expected = true;
  if (!_running.compare_exchange_strong(expected, false)) { return; }
  if (_bounded_pool) { _bounded_pool->interrupt(); }
  _task_creation_queue.interrupt();
  if (_manager_thread.joinable()) { _manager_thread.join(); }
  if (_bounded_pool) {
    _bounded_pool->wait_all();
    _bounded_pool->stop();
  }
  _bounded_pool.reset();
}

void task_creator::stop_thread_pool()
{
  std::lock_guard<std::mutex> lock(_thread_pool_mutex);
  do_stop_thread_pool();
}

namespace {

//! The query and scheduling priority of the pipeline `node` belongs to.
std::pair<sirius::query_id_t, exec::queue_priority> request_keys_for(
  const op::sirius_physical_operator* node)
{
  if (node == nullptr) {
    throw sirius::internal_exception("task_creator::schedule: null operator");
  }
  const auto pipe = node->get_pipeline();
  if (!pipe) {
    throw sirius::internal_exception(
      "task_creator::schedule: operator {} (id {}) has no pipeline; it was never placed by "
      "planner::query::build_indices",
      node->get_name(),
      // get_operator_id() itself throws on an unnumbered operator; report the sentinel instead so
      // the pipeline-less diagnosis is not masked by an id-assignment one.
      node->has_operator_id() ? std::to_string(node->get_operator_id())
                              : std::string{"unassigned"});
  }
  return {pipe->get_query_id(), pipe->get_priority()};
}

}  // namespace

void task_creator::reschedule(std::unique_ptr<parallel::itask> task)
{
  if (!_task_scheduler) { throw std::logic_error("creator has no scheduler for retry"); }
  _task_scheduler->schedule(std::move(task));
}

void task_creator::schedule(op::sirius_physical_operator* node)
{
  const auto [query_id, priority] = request_keys_for(node);
  // Callers still own the plan while extracting keys above. Register this publisher through
  // push(), so cleanup cannot drain between checking the gate and inserting the request.
  auto submission = begin_submission(query_id);
  if (!submission) { return; }
  auto request           = std::make_unique<task_creation_request>();
  request->node          = node;
  request->query_id      = query_id;
  request->priority      = priority;
  request->operator_type = node->type;
  request->work          = submission.take_work_lease();
  report_if_dropped(_task_creation_queue.push(std::move(request)), query_id);
}

void task_creator::schedule(op::sirius_physical_operator* node, sirius::query_id_t query_id)
{
  auto submission = begin_submission(query_id);
  if (!submission) { return; }
  const auto [_, priority] = request_keys_for(node);
  auto request             = std::make_unique<task_creation_request>();
  request->node            = node;
  request->query_id        = query_id;
  request->priority        = priority;
  request->operator_type   = node->type;
  request->work            = submission.take_work_lease();
  report_if_dropped(_task_creation_queue.push(std::move(request)), query_id);
}

void task_creator::report_if_dropped(bool pushed, sirius::query_id_t query_id) const
{
  if (pushed) { return; }
  // multi_index_priority_queue::push returns false for exactly one reason: the queue is
  // interrupted, i.e. shutting down. For a query the gate still reports as accepting work that is
  // a genuine loss -- the request is destroyed, its pipeline never gets its task, and the query
  // waits on a completion that can never arrive. Silence here is what turned every dropped-work
  // bug in this subsystem into an unexplained hang.
  //
  // For a quiescing/closed query the drop is the documented teardown contract, not a bug.
  if (_query_lifecycle.accepts_work(query_id)) {
    if (auto state = get_query_task_global_state(query_id); state && state->completion_handler) {
      state->completion_handler->report_error("creator queue closed before publication");
    }
    SIRIUS_LOG_ERROR(
      "task_creator: creation request for query {} was DROPPED by an interrupted queue while the "
      "query was still accepting work; that query will not receive the task it was waiting for",
      query_id);
  } else {
    SIRIUS_LOG_DEBUG("task_creator: dropped a creation request for tearing-down query {}",
                     query_id);
  }
}

sirius::exec::query_lifecycle_registry::submission_guard task_creator::begin_submission(
  sirius::query_id_t query_id) const
{
  return pipeline::begin_submission(
    _query_lifecycle, query_id, "task_creator: query lifecycle registration is missing", [&] {
      auto state = get_query_task_global_state(query_id);
      return state ? state->completion_handler : nullptr;
    });
}

void task_creator::report_fatal_error(const std::shared_ptr<pipeline::completion_handler>& handler,
                                      std::exception_ptr error)
{
  // Report-only: this can run on one of _bounded_pool's own worker threads (schedule() throws
  // from inside the dispatched task-creation lambda, or via notify_downstream_pipelines() called
  // from ~gpu_pipeline_task on a GPU executor thread). Calling stop() here would join
  // _manager_thread and then block in _bounded_pool->wait_all() waiting for this very task's slot
  // to free -- a self-wait deadlock, since the slot can't free until this call returns -- and
  // would tear down task creation for every other in-flight query besides. terminate_query()
  // only fulfills the completion future; the query thread (sirius_engine.cpp, future.get() catch
  // block) observes the error and calls SiriusContext::retire_query_work(), which retires this
  // query's work from a thread that is never one of the pool's own workers.
  if (_task_scheduler != nullptr) { _task_scheduler->terminate_query(handler, std::move(error)); }
}

void task_creator::report_fatal_error(sirius::query_id_t query_id, std::exception_ptr error)
{
  // A query whose state was already dropped has no handler left to report to; the error has
  // nowhere to go, which is correct — that query is already being torn down.
  auto state = get_query_task_global_state(query_id);
  report_fatal_error(state ? state->completion_handler : nullptr, std::move(error));
}

void task_creator::report_fatal_error(sirius::query_id_t query_id,
                                      scan_manager::preparation_failure const& error)
{
  auto state = get_query_task_global_state(query_id);
  // Report-only, just like the exception overload. The query thread owns stop/drain.
  if (state && state->completion_handler) state->completion_handler->report_error(error);
}

void task_creator::schedule_lookahead(std::optional<int> device_id_hint)
{
  if (_config.strategy != request_type::lookahead) { return; }

  // Select the first query, which is the implicit FIFO priority.
  // TODO: Will want to revisit this, to have lookahead be able to schedule lookahead for the
  // following query as well if needed.
  sirius::query_id_t query_id{};
  std::shared_ptr<query_task_global_state> state;
  {
    std::lock_guard<std::mutex> lock(_global_state_mutex);
    // Oldest-first, matching the FIFO scheduling policy — but SKIPPING queries that are no longer
    // accepting work rather than giving up on the first one. The oldest entry is routinely a
    // query that has finished and is mid-cleanup but whose state has not been dropped yet:
    // warming it up would dereference operators of a plan that is already gone, and bailing out
    // entirely would starve every younger query of lookahead for the whole cleanup window.
    for (auto& [id, candidate] : _query_task_global_states) {
      if (candidate && _query_lifecycle.accepts_work(id)) {
        query_id = id;
        state    = candidate;
        break;
      }
    }
  }
  if (!state) { return; }
  // The oldest entry can be a query that has finished and is mid-cleanup but whose state has not
  // been dropped yet. Warming it up would dereference operators of a plan that is already gone.
  auto submission = begin_submission(query_id);
  if (!submission) { return; }

  try {
    std::lock_guard lock(state->lookahead_mutex);
    for (; state->index_of_next_lookahead < state->lookahead_queue.size();
         ++state->index_of_next_lookahead) {
      auto* node = state->lookahead_queue[state->index_of_next_lookahead];
      if (node == nullptr) { continue; }
      auto hint = node->get_next_task_hint();
      if (!hint.has_value()) {
        if (!node->get_pipeline()->is_pipeline_finished()) { return; }
        continue;
      }
      if (hint.value().hint == op::TaskCreationHint::READY) {
        SIRIUS_LOG_TRACE("Task Creator: scheduling lookahead for operator {} (id {})",
                         node->get_name(),
                         node->get_operator_id());
        const auto [_, priority] = request_keys_for(node);
        auto request             = std::make_unique<task_creation_request>();
        request->node            = node;
        request->type            = request_type::lookahead;
        request->query_id        = query_id;
        request->priority        = priority;
        request->device_id       = device_id_hint.value_or(exec::no_preferred_device);
        request->operator_type   = node->type;
        request->work            = submission.take_work_lease();
        report_if_dropped(_task_creation_queue.push(std::move(request)), query_id);
        ++state->index_of_next_lookahead;
        return;
      }
    }
  } catch (...) {
    report_fatal_error(state->completion_handler, std::current_exception());
  }
}

void task_creator::manager_loop()
{
  while (_running.load()) {
    auto slot = _bounded_pool->reserve();  // block till a thread is available
    if (!slot) {
      SIRIUS_LOG_INFO("Task Creator: pool interrupted, stopping publisher loop");
      break;
    }
    auto request = _task_creation_queue.pop();
    if (!request) {
      // This is likely because the task creator was interrupted and the queue was drained
      continue;
    }

    auto node           = request->node;
    auto request_kind   = request->type;
    const auto query_id = request->query_id;
    if (node == nullptr) { continue; }

    // Resolve the query's state ONCE, here, and hand the shared_ptr to the worker. The worker
    // then reads global_states (immutable after prepare_for_query) with no lock and no risk of
    // the map being rehashed or erased underneath it: its own reference keeps the state alive
    // even if reset(query_id) removes the registry entry mid-flight.
    auto query_state = get_query_task_global_state(query_id);
    if (!query_state) {
      // The query was reset while this request sat in the queue (finished, or failed and was
      // cleaned up). Dropping it is the correct outcome — `node` may already be dangling.
      continue;
    }

    // The request's lease already protects manager-side hint traversal and will move into
    // the worker owner. Pool slots account only for execution capacity.
    try {
      std::vector<std::shared_ptr<pipeline::sirius_pipeline>> visited_pipelines;
      auto* requested_node = node;
      auto const next      = get_operator_for_next_task(node, visited_pipelines);

      if (!next.is_ready) {
        // Same re-evaluation the creation path does on exit: get_next_task_hint()
        // can have drained ports (hash join's discard sweep) in ANY pipeline the
        // hint walk visited, making it finishable. A visited upstream pipeline
        // whose tasks all completed earlier gets no later mark_task_completed(),
        // so this is its only chance to be marked finished.
        std::sort(visited_pipelines.begin(), visited_pipelines.end());
        visited_pipelines.erase(std::unique(visited_pipelines.begin(), visited_pipelines.end()),
                                visited_pipelines.end());
        for (auto& visited : visited_pipelines) {
          visited->update_pipeline_status(false);
        }

        // Report both ends of the walk: the operator the request named, and the
        // one that actually could not produce.  They differ whenever the walk
        // descended through operators waiting on input, and it is the latter that
        // says where the pipeline is actually stuck.
        //
        // Observation only, so an unnumbered operator is reported as the sentinel
        // rather than throwing out of the publisher loop.
        auto const id_of = [](op::sirius_physical_operator const* op) {
          return op != nullptr && op->has_operator_id()
                   ? op->get_operator_id()
                   : op::sirius_physical_operator::invalid_operator_id;
        };
        _query_event_publisher->publish_failed_to_create_task(
          query_id, id_of(requested_node), id_of(next.op != nullptr ? next.op : requested_node));
        continue;
      }
      node = next.op;

      // Keep the physical-input failure fixture's published batch until its held footer fails.
      if (auto completion = query_state->completion_handler;
          completion && completion->injections && completion->injections->hold_published_batch &&
          dynamic_cast<op::scan::sirius_gpu_scan_operator*>(node) == nullptr) {
        continue;
      }
      // Keep the request claim through destruction of every worker capture.
      auto completion = query_state->completion_handler;
      auto work       = std::move(request->work);
      exec::dispatch_with_work(
        *_bounded_pool,
        std::move(slot),
        query_id,
        std::move(work),
        [completion](std::exception_ptr error) noexcept {
          if (completion) { completion->report_error(error); }
        },
        [this,
         request = std::move(request),
         node,
         request_kind,
         query_id,
         query_state = std::move(query_state)]() mutable {
          // Scoped marker so task_creator::stop() can assert it is never called from here.
          struct worker_marker {
            worker_marker() { t_in_creation_worker = true; }
            ~worker_marker() { t_in_creation_worker = false; }
          } marker;
          try {
            // Get what we need to create the task
            auto pipeline = node->get_pipeline();
            std::vector<cucascade::shared_data_repository*> destination_data_repositories;

            for (const auto& port_info : pipeline->get_next_ports_after_sink()) {
              destination_data_repositories.push_back(
                port_info.next_operator->get_port(port_info.next_operator_port_name)->repo);
            }

            while (!node->all_ports_empty()) {
              auto task_lock = pipeline->get_task_creation_lock();
              // Serialize this check with task registration and pipeline completion. A claim
              // may race this check, but any extra task is counted and safely claims zero rows.
              if (pipeline->is_pipeline_finished() || pipeline->is_limit_exhausted()) { break; }
              // A consumer with enough input waiting holds its producer back; it schedules itself
              // when one of its tasks finishes, and that request leads back here.
              auto const consumer_ports = pipeline->get_next_ports_after_sink();
              if (std::any_of(
                    consumer_ports.begin(), consumer_ports.end(), [](const auto& port_info) {
                      return port_info.next_operator != nullptr &&
                             port_info.next_operator->input_backlogged(
                               port_info.next_operator_port_name);
                    })) {
                break;
              }
              auto input_data = node->get_next_task_input_data();
              auto* pipelineable_input =
                dynamic_cast<op::pipelineable_operator_data*>(input_data.get());
              if (!input_data ||
                  (pipelineable_input && pipelineable_input->get_data_batches().empty() &&
                   !node->runs_without_input())) {
                // no data to create task for
                break;
              }

              size_t operator_id = node->get_operator_id();
              // Read from this query's own map. Operator ids restart at 0 per query, so the id is
              // only meaningful within the entry; a globally-keyed map would hand back another
              // query's state here.
              auto gs_it = query_state->global_states.find(operator_id);
              if (gs_it == query_state->global_states.end()) { break; }
              auto gpu_pipeline_task_global_state = gs_it->second;
              auto local_state =
                std::make_unique<pipeline::gpu_pipeline_task_local_state>(std::move(input_data));

              // pipelineable_input remains valid here: the cast happened before
              // the move into local_state, and unique_ptr move transfers
              // ownership without relocating the object.
              {
                std::optional<int> preferred_device_id;
                // Operating-data preference (highest priority): the scan manager
                // round-robins fresh-read scan splits across the available GPUs and
                // stamps the chosen device onto the split's operating data. Honor it
                // first so each split's task lands on its assigned GPU; the locality
                // heuristics below only run when no upstream preference was set.
                // Partition inputs already carry the exchange's explicit GPU placement.
                if (local_state->_input_data) {
                  preferred_device_id = local_state->_input_data->get_preferred_device_id();
                }
                if (!preferred_device_id.has_value() && pipelineable_input &&
                    !pipelineable_input->get_data_batches().empty()) {
                  std::unordered_map<int, size_t> gpu_bytes;
                  std::unordered_map<int, size_t> host_bytes;
                  for (const auto& batch : pipelineable_input->get_data_batches()) {
                    if (!batch) { continue; }
                    auto ro     = batch->to_read_only();
                    auto* space = ro.get_memory_space();
                    if (!space || !ro.get_data()) { continue; }
                    auto size = ro.get_data()->get_size_in_bytes();
                    if (space->get_tier() == cucascade::memory::Tier::GPU) {
                      gpu_bytes[space->get_device_id()] += size;
                    } else if (space->get_tier() == cucascade::memory::Tier::HOST) {
                      // Key by the host space's NUMA node verbatim; topology_index
                      // groups GPUs under that same key (including the -1 "unknown"
                      // sentinel for non-NUMA / single-NUMA hosts), so gpus_of()
                      // resolves without any normalization.
                      host_bytes[space->get_device_id()] += size;
                    }
                  }
                  if (!gpu_bytes.empty()) {
                    // Data-locality: route to GPU with most data by bytes
                    preferred_device_id = std::max_element(gpu_bytes.begin(),
                                                           gpu_bytes.end(),
                                                           [](const auto& a, const auto& b) {
                                                             return a.second < b.second;
                                                           })
                                            ->first;
                  } else if (!host_bytes.empty() && _topology_index) {
                    // NUMA-affinity: no GPU data, route to a GPU on the same
                    // NUMA as the host data. When that NUMA hosts multiple
                    // GPUs, pick round-robin across them — pinning every
                    // host-sourced pipeline task to a single GPU defeats
                    // multi-GPU speedup.
                    auto top_host = std::max_element(host_bytes.begin(),
                                                     host_bytes.end(),
                                                     [](const auto& a, const auto& b) {
                                                       return a.second < b.second;
                                                     })
                                      ->first;
                    auto const local = sirius::memory::admitted_local_gpus(
                      _topology_index->gpus_of(top_host), query_state->active_gpu_ids);
                    preferred_device_id = _numa_affinity.next_gpu(top_host, local);
                  }
                  SIRIUS_LOG_DEBUG(
                    "Task Creator: locality score gpu_sources={} host_sources={} "
                    "preferred_device={}",
                    gpu_bytes.size(),
                    host_bytes.size(),
                    preferred_device_id.value_or(-1));
                }
                // Cached-scan locality: a resident scan_operator_input is
                // NOT a pipelineable_operator_data (see
                // sirius_gpu_scan_operator_data.hpp), so the data-locality block
                // above skipped it wholesale. Without this branch, every
                // pinned-table scan task gets dispatched round-robin by the
                // scheduler and triggers a peer DMA or host staging when the
                // consumer GPU differs from the chunk's home GPU. The pinned
                // chunk's GPU residency is preserved on the batch
                // (the cached provider pins each chunk_memory_space
                // into the gpu_table_representation), so we just read it here.
                if (!preferred_device_id.has_value()) {
                  if (auto* cached = dynamic_cast<op::scan::scan_operator_input*>(
                        local_state->_input_data.get())) {
                    if (cached->is_resident()) {
                      auto ro     = cached->get_cached_batch()->to_read_only();
                      auto* space = ro.get_memory_space();
                      if (space) {
                        if (space->get_tier() == cucascade::memory::Tier::GPU) {
                          preferred_device_id = space->get_device_id();
                        } else if (space->get_tier() == cucascade::memory::Tier::HOST &&
                                   _topology_index) {
                          // tier='host' pinned chunks carry a NUMA-local host
                          // memory_space; map back through the topology index to
                          // pick a GPU on the same NUMA. The host space's device id
                          // is the NUMA key verbatim (-1 = "unknown"), matching the
                          // pipelineable locality block above. Only the query's admitted
                          // GPUs are walked: a chunk sent to an excluded GPU would be moved by
                          // the clamp below onto a GPU that already has its own chunk. With no
                          // admitted GPU on that NUMA node the chunk gets no preference here.
                          auto const host  = space->get_device_id();
                          auto const local = sirius::memory::admitted_local_gpus(
                            _topology_index->gpus_of(host), query_state->active_gpu_ids);
                          preferred_device_id = _numa_affinity.next_gpu(host, local);
                        }
                        SIRIUS_LOG_DEBUG(
                          "Task Creator: cached-scan locality tier={} device_id={} "
                          "preferred_device={}",
                          static_cast<int>(space->get_tier()),
                          space->get_device_id(),
                          preferred_device_id.value_or(-1));
                      }
                    }
                  }
                }
                // Confine the task to the admitted subset. Scan and partition preferences come
                // from the subset, but locality preferences come from data residency, and the
                // scheduler treats a preference as binding — so an excluded id would be honoured.
                // Clamping a residency-derived one costs the locality it encoded, but honouring
                // it would put the query on a GPU it was not admitted to. An unpreferred task
                // escapes too: the scheduler gives those to whichever executor asks first. Pin
                // those as well, but only on a real subset, since a pin costs the scheduler's
                // freedom to place them wherever frees up first.
                if (!query_state->active_gpu_ids.empty()) {
                  bool const names_excluded_device =
                    preferred_device_id.has_value() &&
                    std::find(query_state->active_gpu_ids.begin(),
                              query_state->active_gpu_ids.end(),
                              *preferred_device_id) == query_state->active_gpu_ids.end();
                  bool const unpinned_on_a_subset =
                    !preferred_device_id.has_value() &&
                    query_state->active_gpu_ids.size() < query_state->full_gpu_count;
                  if (names_excluded_device || unpinned_on_a_subset) {
                    auto const idx =
                      _admission_rr.fetch_add(1) % query_state->active_gpu_ids.size();
                    preferred_device_id = query_state->active_gpu_ids[idx];
                  }
                }
                if (preferred_device_id.has_value()) {
                  local_state->set_preferred_device_id(preferred_device_id.value());
                }
              }

              auto task_id = get_next_task_id();
              auto task =
                std::make_unique<pipeline::gpu_pipeline_task>(task_id,
                                                              destination_data_repositories,
                                                              std::move(local_state),
                                                              gpu_pipeline_task_global_state);
              task_lock.unlock();
              _query_event_publisher->publish_task_created(
                query_id, operator_id, node->type, gpu_pipeline_task_global_state->get_priority());
              _task_scheduler->schedule(std::move(task));

              if (request_kind == request_type::lookahead) { break; }
            }
            // Unconditional re-evaluation at every creation exit: with the
            // source-exhaustion finish guard, "last task completed at T1,
            // connector closed at T2>T1" has no later mark_task_completed() to
            // re-check the pipeline — this call, observing the now-exhausted
            // source, is the paired re-evaluation. Without it, normal fast-GPU
            // queries would hang.
            pipeline->update_pipeline_status(false);
          } catch (const std::exception& e) {
            SIRIUS_LOG_ERROR("Task Creator: Exception during task creation: {}", e.what());
            report_fatal_error(query_state->completion_handler, std::current_exception());
          } catch (...) {
            report_fatal_error(query_state->completion_handler, std::current_exception());
          }
        });
    } catch (...) {
      report_fatal_error(query_id, std::current_exception());
    }
  }
}

uint64_t task_creator::get_next_task_id() { return _task_id.fetch_add(1); }

}  // namespace sirius::creator
