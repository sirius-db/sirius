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

#include "pipeline/sirius_pipeline.hpp"

#include "creator/task_creator.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "log/logging.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <algorithm>
#include <format>

namespace sirius {
namespace pipeline {

sirius_pipeline::sirius_pipeline(const pipeline_build_context& ctx)
  : ready(false), initialized(false), source(nullptr), sink(nullptr), build_ctx_(ctx)
{
}

std::vector<op::sirius_physical_operator::next_port_info>
sirius_pipeline::get_next_ports_after_sink() const
{
  std::vector<op::sirius_physical_operator::next_port_info> ports;
  if (!sink) { return ports; }

  const auto& sink_ports = sink->get_next_ports_after_sink();
  ports.insert(ports.end(), sink_ports.begin(), sink_ports.end());
  return ports;
}

std::vector<sirius_pipeline::port_barrier_info> sirius_pipeline::get_ingress_ports_info() const
{
  std::vector<port_barrier_info> result;
  // Input ports live on operators at the start of the pipeline (and on the sink
  // for build-side inputs). `operators` contains every operator (source through
  // sink) after finalize_pipeline_structure(), so walking it collects them all.
  for (const auto& op_ref : operators) {
    auto& op = op_ref.get();
    for (auto port_id : op.get_port_ids()) {
      auto* p = op.get_port(port_id);
      if (p == nullptr || !p->src_pipeline) { continue; }
      result.emplace_back(p->src_pipeline->get_sink().get(), p->type);
    }
  }
  return result;
}

std::vector<sirius_pipeline::port_barrier_info> sirius_pipeline::get_egress_ports_info() const
{
  std::vector<port_barrier_info> result;
  for (const auto& port_info : get_next_ports_after_sink()) {
    auto* consumer = port_info.next_operator;
    if (consumer == nullptr) { continue; }
    auto* p = consumer->get_port(port_info.next_operator_port_name);
    if (p == nullptr) { continue; }
    result.emplace_back(consumer, p->type);
  }
  return result;
}

void sirius_pipeline::reset_sink()
{
  if (sink) {
    if (!sink->is_sink()) {
      throw internal_exception("Sink of pipeline does not have is_sink set");
    }
    std::lock_guard<std::mutex> guard(sink->lock);
    // if (!sink->sink_state) { sink->sink_state =
    // sink->get_global_sink_state(get_client_context()); }
  }
}

void sirius_pipeline::reset()
{
  reset_sink();
  for (auto& op_ref : operators) {
    auto& op = op_ref.get();
    std::lock_guard<std::mutex> guard(op.lock);
    // if (!op.op_state) { op.op_state = op.get_global_operator_state(get_client_context()); }
  }
  reset_source(false);
  // we no longer reset source here because this function is no longer guaranteed to be called by
  // the main thread source reset needs to be called by the main thread because resetting a source
  // may call into clients like R
  initialized = true;
}

void sirius_pipeline::reset_source(bool force)
{
  if (source && !source->is_source()) {
    throw internal_exception("Source of pipeline does not have is_source set");
  }
  if (force || !source_state) {
    // source_state = source->get_global_source_state(get_client_context());
  }
}

void sirius_pipeline::is_ready()
{
  if (ready) { return; }
  ready = true;
  std::reverse(operators.begin(), operators.end());
  if (!operators.empty()) {
    // Derive source/sink from operators[] (meta-pipeline pre-populated the sink;
    // build_pipelines appended intermediates/sources before the reverse above).
    source = &operators.front().get();
    sink   = &operators.back().get();
  }
}

void sirius_pipeline::add_dependency(std::shared_ptr<sirius_pipeline>& pipeline)
{
  D_ASSERT(pipeline);
  dependencies.push_back(pipeline);
  pipeline->parents.push_back(std::weak_ptr<sirius_pipeline>(shared_from_this()));
}

// std::string sirius_pipeline::to_string() const {
// 	TreeRenderer renderer;
// 	return renderer.ToString(*this);
// }

// void sirius_pipeline::print() const {
// 	duckdb::Printer::Print(to_string());
// }

// void sirius_pipeline::print_dependencies() const {
// 	for (auto &dep : dependencies) {
// 		std::shared_ptr<sirius_pipeline>(dep)->print();
// 	}
// }

std::vector<std::reference_wrapper<op::sirius_physical_operator>> sirius_pipeline::get_operators()
{
  return operators;
}

std::vector<std::reference_wrapper<const op::sirius_physical_operator>>
sirius_pipeline::get_operators() const
{
  std::vector<std::reference_wrapper<const op::sirius_physical_operator>> result;
  result.reserve(operators.size());
  for (const auto& ref : operators) {
    result.push_back(ref.get());
  }
  return result;
}

std::vector<sirius_pipeline*> sirius_pipeline::get_parents() const
{
  std::vector<sirius_pipeline*> result;
  for (auto& weak_parent : parents) {
    if (auto parent = weak_parent.lock()) { result.push_back(parent.get()); }
  }
  return result;
}

void sirius_pipeline::clear_source()
{
  source_state.reset();
  batch_indexes.clear();
}

std::size_t sirius_pipeline::register_new_batch_index()
{
  std::lock_guard<std::mutex> l(batch_lock);
  std::size_t minimum = batch_indexes.empty() ? base_batch_index : *batch_indexes.begin();
  batch_indexes.insert(minimum);
  return minimum;
}

std::size_t sirius_pipeline::update_batch_index(std::size_t old_index, std::size_t new_index)
{
  std::lock_guard<std::mutex> l(batch_lock);
  if (new_index < *batch_indexes.begin()) {
    throw internal_exception("Processing batch index {}, but previous min batch index was {}",
                             new_index,
                             *batch_indexes.begin());
  }
  auto entry = batch_indexes.find(old_index);
  if (entry == batch_indexes.end()) {
    throw internal_exception("Batch index {} was not found in set of active batch indexes",
                             old_index);
  }
  batch_indexes.erase(entry);
  batch_indexes.insert(new_index);
  return *batch_indexes.begin();
}

//===--------------------------------------------------------------------===//
// GPU Pipeline Build State
//===--------------------------------------------------------------------===//
void sirius_pipeline_build_state::set_pipeline_source(sirius_pipeline& pipeline,
                                                      op::sirius_physical_operator& op)
{
  SIRIUS_LOG_DEBUG("Setting pipeline source {}", op::SiriusPhysicalOperatorToString(op.type));
  pipeline.source = &op;
}

void sirius_pipeline_build_state::set_pipeline_sink(
  sirius_pipeline& pipeline,
  sirius::optional_ptr<op::sirius_physical_operator> op,
  std::size_t sink_pipeline_count)
{
  pipeline.sink = op;
  if (pipeline.sink)
    SIRIUS_LOG_DEBUG("Setting pipeline sink {}",
                     op::SiriusPhysicalOperatorToString((*pipeline.sink).type));
  // set the base batch index of this pipeline based on how many other pipelines have this node as
  // their sink
  pipeline.base_batch_index = BATCH_INCREMENT * sink_pipeline_count;
}

void sirius_pipeline_build_state::add_pipeline_operator(sirius_pipeline& pipeline,
                                                        op::sirius_physical_operator& op)
{
  SIRIUS_LOG_DEBUG("Adding operator to pipeline {}", op::SiriusPhysicalOperatorToString(op.type));
  pipeline.operators.push_back(op);
}

sirius::optional_ptr<op::sirius_physical_operator> sirius_pipeline_build_state::get_pipeline_source(
  sirius_pipeline& pipeline)
{
  return pipeline.source;
}

sirius::optional_ptr<op::sirius_physical_operator> sirius_pipeline_build_state::get_pipeline_sink(
  sirius_pipeline& pipeline)
{
  return pipeline.sink;
}

void sirius_pipeline_build_state::set_pipeline_operators(
  sirius_pipeline& pipeline,
  std::vector<std::reference_wrapper<op::sirius_physical_operator>> operators)
{
  pipeline.operators = std::move(operators);
}

std::shared_ptr<sirius_pipeline> sirius_pipeline_build_state::create_child_pipeline(
  const pipeline_build_context& ctx, sirius_pipeline& pipeline, op::sirius_physical_operator& op)
{
  D_ASSERT(!pipeline.operators.empty());
  D_ASSERT(op.is_source());
  // found another operator that is a source, schedule a child pipeline
  // 'op' is the source, and the sink is the same
  auto child_pipeline    = std::make_shared<sirius_pipeline>(ctx);
  child_pipeline->sink   = pipeline.get_sink();
  child_pipeline->source = &op;

  // the child pipeline has the same operators up until 'op'
  for (auto current_op : pipeline.get_operators()) {
    if (&current_op.get() == &op) { break; }
    child_pipeline->operators.push_back(current_op);
  }

  return child_pipeline;
}

std::vector<std::reference_wrapper<op::sirius_physical_operator>>
sirius_pipeline_build_state::get_pipeline_operators(sirius_pipeline& pipeline)
{
  return pipeline.operators;
}

bool sirius_pipeline::is_pipeline_finished() const
{
  // todo (amin): there is a potential race condition between scan executor and gpu pipeline
  // executor
  return pipeline_finished.load();
}

bool sirius_pipeline::is_query_terminal() const
{
  auto s = get_sink();
  if (!s) { return false; }
  return s->type == op::SiriusPhysicalOperatorType::RESULT_COLLECTOR ||
         s->type == op::SiriusPhysicalOperatorType::STREAMING_SINK ||
         s->type == op::SiriusPhysicalOperatorType::COPY_TO_FILE;
}

void sirius_pipeline::set_task_creator(sirius::creator::task_creator* tc)
{
  _task_creator.store(tc, std::memory_order_release);
}

void sirius_pipeline::set_completion_handler(std::weak_ptr<completion_handler> handler)
{
  std::lock_guard<std::mutex> lock(_status_mutex);
  _completion_handler = std::move(handler);
}

void sirius_pipeline::notify_downstream_pipelines(bool original_pipeline)
{
  // Query-terminal: no downstream; early return avoids teardown race after mark_completed().
  if (is_query_terminal()) { return; }

  // Schedule output consumers via the task_creator so downstream pipelines
  // whose FULL-barrier ports are now unblocked will get tasks created.
  // If this is the original pipeline, we dont want to schedule tasks for its consumers, that will
  // be done later.
  auto* const creator = get_task_creator();
  if (creator && !original_pipeline) {
    try {
      for (auto* consumer : get_output_consumers()) {
        // If is possible to have a race condition here where one task finished and here it does to
        // schedule a task right when the last task finished and marks the operator as finalized.
        // That is ok. This check here is to minimize unnecessary scheduling of task creation.
        if (!consumer->finalized.load()) { creator->schedule(consumer); }
      }
    } catch (const std::exception& e) {
      SIRIUS_LOG_ERROR(
        "Pipeline {}: failed to schedule downstream consumers: {}", pipeline_id, e.what());
      creator->report_fatal_error(get_query_id(), std::current_exception());
    }
  }

  for (auto* parent : get_parents()) {
    parent->update_pipeline_status(false);
  }
}

void sirius_pipeline::post_closure_wakes(std::span<op::sirius_physical_operator* const> targets)
{
  auto* const creator = get_task_creator();
  if (creator == nullptr || targets.empty()) { return; }
  try {
    for (auto* target : targets) {
      // A finalized target has nothing left to schedule.
      if (!target->finalized.load()) { creator->schedule(target); }
    }
  } catch (const std::exception& e) {
    SIRIUS_LOG_ERROR("Pipeline {}: failed to post closure wakes: {}", pipeline_id, e.what());
    creator->report_fatal_error(get_query_id(), std::current_exception());
  } catch (...) {
    // The closure must still notify the downstream pipelines and complete.
    SIRIUS_LOG_ERROR("Pipeline {}: failed to post closure wakes", pipeline_id);
    creator->report_fatal_error(get_query_id(), std::current_exception());
  }
}

sirius_pipeline::task_creation_guard::task_creation_guard(sirius_pipeline& pipeline)
  : pipeline_(&pipeline), lock_(pipeline._task_creation_mutex)
{
  std::lock_guard status(pipeline._status_mutex);
  pipeline._task_creation_active = true;
}
sirius_pipeline::task_creation_guard::~task_creation_guard() { unlock(); }
void sirius_pipeline::task_creation_guard::unlock()
{
  if (!pipeline_) return;
  {
    std::lock_guard status(pipeline_->_status_mutex);
    pipeline_->_task_creation_active = false;
  }
  pipeline_ = nullptr;
  lock_.unlock();
}
sirius_pipeline::task_creation_guard sirius_pipeline::get_task_creation_lock()
{
  return task_creation_guard(*this);
}

std::exception_ptr sirius_pipeline::finalize_error() const
{
  std::lock_guard<std::mutex> lock(_status_mutex);
  return _finalize_error;
}

void rethrow_finalize_failure(const std::vector<std::shared_ptr<sirius_pipeline>>& pipelines)
{
  for (const auto& pipeline : pipelines) {
    if (auto error = pipeline->finalize_error()) { std::rethrow_exception(error); }
  }
}

void report_finalize_failures(const std::vector<std::shared_ptr<sirius_pipeline>>& pipelines,
                              exec::query_lifecycle_registry& lifecycle,
                              query_id_t query_id)
{
  for (const auto& pipeline : pipelines) {
    if (auto error = pipeline->finalize_error()) { lifecycle.report_failure(error, query_id); }
  }
}

bool sirius_pipeline::is_limit_exhausted() const
{
  return std::any_of(operators.begin(), operators.end(), [](auto const& op) {
    return op.get().is_limit_exhausted();
  });
}

void sirius_pipeline::update_pipeline_status(bool original_pipeline)
{
  bool should_notify = false;
  // Snapshot under the lock; signal only after all pipeline access is complete.
  std::shared_ptr<completion_handler> completion;
  // Distinct from should_notify, which is also set on the already-finished path:
  // this marks the one-shot transition, so the closure is reported exactly once.
  bool just_closed = false;
  // Closure Wake targets, collected at that transition and requested after the lock is released.
  std::vector<op::sirius_physical_operator*> closure_wakes;
  {
    std::lock_guard<std::mutex> lock(_status_mutex);
    if (_task_creation_active) return;
    // A failed finalize is final: the pipeline stays unfinished and is not finalized again.
    if (_finalize_error) return;

    auto end_nvtx_range_if_finished = [this]() {
      if (pipeline_finished.load() && _nvtx_range_started.load()) {
        nvtxDomainRangeEnd(nvtx3::domain::get<sirius::nvtx_domain>(), _nvtx_pipeline_range_id);
      }
    };

    // Skip if already finished — avoids redundant re-evaluation and re-notification.
    if (pipeline_finished.load()) {
      should_notify = true;
    } else {
      op::sirius_physical_operator* first_node =
        operators.size() > 0 ? &operators[0].get() : (sink ? sink.get() : nullptr);
      if (first_node == nullptr) { throw internal_exception("First node of pipeline is nullptr"); }
      // Check if any operator has exhausted its limit — this allows the pipeline to finish
      // early without waiting for the source pipeline to drain all remaining batches.
      bool limit_exhausted = is_limit_exhausted();
      // Source-exhaustion conjunct: the task
      // counters can be transiently balanced (0==0 before the first split
      // arrives, or all-done-before-close), so finishing additionally requires
      // the pipeline's SOURCE MEMBER — get_operators()/first_node excludes it —
      // to be past the point where it could ever create another task. For a GPU
      // scan source, all_ports_empty() is split_connector::is_closed() (closed
      // AND drained); port-less sources are trivially exhausted. limit_exhausted
      // keeps its early exit: it finishes without draining the source.
      bool source_exhausted =
        !source || (source->is_source_pipeline_finished() && source->all_ports_empty());
      if (limit_exhausted || (source_exhausted && first_node->is_source_pipeline_finished() &&
                              first_node->all_ports_empty())) {
        if (tasks_created.load() == tasks_completed.load()) {
          try {
            for (auto& op : get_operators()) {
              op.get().finalize_operator();
            }
          } catch (...) {
            // The pipeline stays unfinished, so no downstream pipeline treats its input as
            // complete and the query cannot be reported successful. The caller reports the error.
            _finalize_error = std::current_exception();
            if (_nvtx_range_started.load()) {
              nvtxDomainRangeEnd(nvtx3::domain::get<sirius::nvtx_domain>(),
                                 _nvtx_pipeline_range_id);
            }
            throw;
          }
          // Published only after the operators are finalized: readers take this flag without the
          // lock, and a downstream pipeline may finish the query as soon as it is set.
          pipeline_finished.store(true);
          just_closed = true;
          for (auto const& op : operators) {
            for (auto* target : op.get().pipeline_close_requests()) {
              if (std::ranges::find(closure_wakes, target) == closure_wakes.end()) {
                closure_wakes.push_back(target);
              }
            }
          }
          end_nvtx_range_if_finished();
          should_notify = true;
        }
      }
      if (!pipeline_finished.load()) { end_nvtx_range_if_finished(); }
    }

    // Signal from the transition so non-epilogue finish paths cannot strand execute() (#1486).
    // Sampling under the lock pairs with set_completion_handler().
    if (should_notify && is_query_terminal()) { completion = _completion_handler.lock(); }
  }  // _status_mutex released here — notify_downstream_pipelines must run outside the lock
     // to avoid holding the child pipeline mutex while acquiring a parent's

  // Outside _status_mutex: an observer must not run under the pipeline lock.
  if (auto* const creator = get_task_creator(); just_closed && creator != nullptr) {
    // Observation only, so an unnumbered source is reported as the sentinel
    // rather than throwing out of pipeline teardown: plans that never ran
    // assign_operator_ids still close their pipelines. 0 would not do — it is a
    // valid operator id, so it would name operator 0 as the source.
    auto const source_id = source != nullptr && source->has_operator_id()
                             ? source->get_operator_id()
                             : op::sirius_physical_operator::invalid_operator_id;
    creator->publish_pipeline_closure(get_query_id(), get_pipeline_id(), source_id);
  }

  // Before the downstream notification, which can finish the query through a parent pipeline.
  post_closure_wakes(closure_wakes);

  if (should_notify) { notify_downstream_pipelines(original_pipeline); }

  // Keep this last: waking execute() permits teardown. The epilogue may also signal, but
  // completion_handler makes duplicate calls no-ops.
  if (completion) { completion->mark_completed(); }
}

void sirius_pipeline::mark_task_created()
{
  tasks_created++;
  // Start a process-wide NVTX range on the very first task created for this pipeline
  bool expected = false;
  if (_nvtx_range_started.compare_exchange_strong(expected, true)) {
    nvtxEventAttributes_t attr{};
    attr.version       = NVTX_VERSION;
    attr.size          = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attr.messageType   = NVTX_MESSAGE_TYPE_ASCII;
    auto label         = std::format("Pipeline {}: {} -> {}",
                             pipeline_id,
                             source ? source->get_name() : "?",
                             sink ? sink->get_name() : "?");
    attr.message.ascii = label.c_str();
    _nvtx_pipeline_range_id =
      nvtxDomainRangeStartEx(nvtx3::domain::get<sirius::nvtx_domain>(), &attr);
  }
}

void sirius_pipeline::mark_task_completed()
{
  // Sanity check: a task is completing here, which means this pipeline was still
  // running work. If the pipeline was already marked finished, or any of its
  // operators were already finalized, then we declared the pipeline done too
  // early — i.e. a task was still in flight when we considered the pipeline
  // complete. That mismatch can make the whole query look done while work is
  // still running, so surface it loudly.
  const bool pipeline_was_finished = pipeline_finished.load();
  std::string finalized_ops;
  auto check_op = [&finalized_ops](op::sirius_physical_operator* op) {
    if (op != nullptr && op->finalized.load()) {
      if (!finalized_ops.empty()) { finalized_ops += ", "; }
      finalized_ops += std::format("{} (id={})", op->get_name(), op->get_operator_id());
    }
  };
  check_op(source.get());
  for (auto& op_ref : operators) {
    check_op(&op_ref.get());
  }
  check_op(sink.get());

  if (pipeline_was_finished || !finalized_ops.empty()) {
    SIRIUS_LOG_WARN(
      "Pipeline {}: task completed after the pipeline was already considered done "
      "(pipeline_finished={}, already-finalized operators=[{}]). This indicates the "
      "pipeline was marked finished while a task was still running, which can cause the "
      "query to be reported complete prematurely.",
      pipeline_id,
      pipeline_was_finished,
      finalized_ops);
  }

  tasks_completed++;
  update_pipeline_status();
}

std::vector<op::sirius_physical_operator*> sirius_pipeline::get_output_consumers() const
{
  auto parents = get_parents();
  std::vector<op::sirius_physical_operator*> result;
  for (auto& parent : parents) {
    if (auto src = parent->get_source(); src) { result.push_back(src.get()); }
  }
  return result;
}

}  // namespace pipeline
}  // namespace sirius
