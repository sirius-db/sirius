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

#include "pipeline/gpu_pipeline_task.hpp"

#include "cuda/device_health.hpp"
#include "cuda/gpu_completion.hpp"
#include "cudf/cudf_utils.hpp"
#include "helper/cuda_launch_error.hpp"
#include "late_mat/port_materialize.hpp"
#include "log/logging.hpp"
#include "memory/defragmenter_oom_policy.hpp"
#include "memory/device_transfer.hpp"
#include "memory/size_arithmetic.hpp"
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "op/scan/paimon/append_source.hpp"
#endif
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "telemetry-bridge/gen/quent.hpp"
#include "telemetry/nvtx.hpp"
#include "telemetry/telemetry_context.hpp"

#include <cudf/utilities/error.hpp>

#include <thrust/system/system_error.h>

#include <absl/cleanup/cleanup.h>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/memory/error.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <data/data_batch_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace sirius {
namespace pipeline {

namespace {

void validate_operator_output_types(const op::operator_data* data,
                                    const op::sirius_physical_operator& op)
{
  if (data == nullptr) { return; }
  if (!op.declared_output_schema_is_runtime_schema()) { return; }
  auto* pipelineable_data = dynamic_cast<const op::pipelineable_operator_data*>(data);
  if (pipelineable_data == nullptr) { return; }
  const auto& expected_types = op.get_types();
  const auto& physical_types = op.get_physical_types();
  // A diagnostic must be robust against the invariant breach it detects: a malformed
  // (partial) sidecar would otherwise be indexed out of bounds below.
  if (!physical_types.empty() && physical_types.size() != expected_types.size()) {
    SIRIUS_LOG_WARN(
      "gpu_pipeline_task: operator '{}' (id={}) physical sidecar width {} != logical width {}",
      op.get_name(),
      op.get_operator_id(),
      physical_types.size(),
      expected_types.size());
    return;
  }
  const auto& batches = pipelineable_data->get_data_batches();
  for (size_t batch_index = 0; batch_index < batches.size(); batch_index++) {
    const auto& batch = batches[batch_index];
    if (!batch) { continue; }
    // A scan feeding a Meld unit hands it batches still compressed, which have no table to check.
    auto ro = batch->to_read_only();
    if (dynamic_cast<cucascade::gpu_table_representation const*>(ro.get_data()) == nullptr) {
      continue;
    }
    cudf::table_view tbl = get_cudf_table_view(ro);
    if (static_cast<size_t>(tbl.num_columns()) != expected_types.size()) {
      SIRIUS_LOG_WARN(
        "gpu_pipeline_task: operator '{}' (id={}) output batch {} column count mismatch: got "
        "{}, expected {}",
        op.get_name(),
        op.get_operator_id(),
        batch_index,
        tbl.num_columns(),
        expected_types.size());
      return;
    }
    for (cudf::size_type c = 0; c < tbl.num_columns(); c++) {
      cudf::data_type expected_cudf = physical_types.empty()
                                        ? sirius::require_cudf_type(expected_types[c])
                                        : physical_types[static_cast<std::size_t>(c)];
      cudf::data_type actual        = tbl.column(c).type();
      if (actual != expected_cudf &&
          !op.is_alternate_physical_type(static_cast<std::size_t>(c), actual)) {
        SIRIUS_LOG_WARN(
          "gpu_pipeline_task: operator '{}' (id={}) output batch {} column {} datatype "
          "mismatch: got {}, expected {}",
          op.get_name(),
          op.get_operator_id(),
          batch_index,
          c,
          cudf::type_to_name(actual),
          cudf::type_to_name(expected_cudf));
        return;
      }
    }
  }
}

// Authoritative source for the GPU id used by per-task log lines: the
// executor's _per_thread_init runs cudaSetDevice(executor_gpu) on every
// worker thread, and compute_task wraps the per-task work in
// rmm::cuda_set_device_raii on the same id, so cudaGetDevice here reflects
// the executor that is running this task.
int current_gpu_id()
{
  int dev = -1;
  (void)::cudaGetDevice(&dev);
  return dev;
}

void log_operator_data(const op::sirius_physical_operator& op,
                       const op::operator_data& data,
                       const sirius_pipeline* pipeline,
                       uint64_t task_id,
                       const char* label,
                       const std::string& extra_info = "")
{
  std::string batch_rows = "";
  size_t total_bytes     = 0;
  size_t num_batches     = 0;

  if (auto* p_data = dynamic_cast<const op::pipelineable_operator_data*>(&data)) {
    std::vector<cucascade::read_only_data_batch> transient;
    const auto batches = p_data->read_only_batch_view(transient);
    num_batches        = batches.size();
    for (auto const& batch : batches) {
      auto const* data = batch.get_data();
      if (!data) { continue; }
      if (auto const* table = dynamic_cast<cucascade::gpu_table_representation const*>(data)) {
        batch_rows += std::to_string(table->get_table_view().num_rows()) + "  ";
      } else if (is_simpatico_compressed_representation(data)) {
        batch_rows += "compressed  ";
      } else {
        // A host or disk batch, which a port that leaves its input in place hands its operator.
        auto const rows = representation_num_rows(data);
        batch_rows += (rows ? std::to_string(*rows) : std::string("?")) + "  ";
      }
      total_bytes = memory::saturating_add(total_bytes, data->get_size_in_bytes());
    }
  } else {
    SIRIUS_LOG_TRACE(
      "[GPU:{}] Pipeline {}: operator {} (id={}) task={} {} non-pipelineable data. {}",
      current_gpu_id(),
      pipeline->get_pipeline_id(),
      op.get_name(),
      op.get_operator_id(),
      task_id,
      label,
      extra_info);
    return;
  }

  SIRIUS_LOG_TRACE(
    "[GPU:{}] Pipeline {}: operator {} (id={}) task={} {} {} batches, num rows: {}, "
    "size: {} bytes ({:.2f} MB). {}",
    current_gpu_id(),
    pipeline->get_pipeline_id(),
    op.get_name(),
    op.get_operator_id(),
    task_id,
    label,
    num_batches,
    batch_rows,
    total_bytes,
    static_cast<double>(total_bytes) / (1024.0 * 1024.0),
    extra_info);
}

/// Put a deferred bundle's values back, just before the operator that reads
/// them runs (query setting: enable_late_materialization, via the directive being installed).
///
/// Null means "use the input as it is": this operator carries no consuming half,
/// or the batches are not the ones the directive was installed for. A port can
/// receive batches from more than one producer, so a decline is ordinary — and
/// declining is the only safe answer, since materializing against a stranger's
/// batch reads arbitrary rows of the pinned table. A batch that carries the
/// deferral's rowid and placeholders and still does not match throws instead:
/// declining it would hand the rowids on as values.
///
/// Restoration changes column values, never rows or their order, so the result is built by
/// `with_batches_preserving_rows`: it keeps the input's dynamic type and everything that type
/// records about its rows, such as original batch IDs, a partition index or a scan receipt.
std::unique_ptr<op::operator_data> materialize_deferred_input(
  op::sirius_physical_operator const& op,
  op::operator_data const& input_data,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space const* host_staging_space)
{
  auto const& directive = op.port_directive();
  if (directive.empty()) { return nullptr; }
  auto const* input = dynamic_cast<op::pipelineable_operator_data const*>(&input_data);
  if (input == nullptr) { return nullptr; }
  std::vector<cucascade::read_only_data_batch> transient;
  auto const batches = input->read_only_batch_view(transient);
  if (batches.empty()) { return nullptr; }

  std::vector<cudf::table_view> views;
  views.reserve(batches.size());
  std::size_t matching = 0;
  for (auto const& batch : batches) {
    auto const* table = dynamic_cast<cucascade::gpu_table_representation const*>(batch.get_data());
    if (table == nullptr) {
      // The base get_next_task_input_data() takes the input of an operator with a directive on
      // the GPU. An operator that builds its own input and leaves it in place reaches this.
      throw std::runtime_error(
        "[gpu_pipeline_task] operator " + op.get_name() + " (id " +
        std::to_string(op.get_operator_id()) +
        ") restores deferred columns, but a batch of its input is not a GPU table: an operator "
        "with a port directive must take its task input on the GPU");
    }
    views.push_back(table->get_table_view());
    late_mat::check_port_batch_is_not_orphaned(directive, views.back(), op.get_operator_id());
    matching += late_mat::port_directive_matches(directive, views.back()) ? 1 : 0;
  }
  if (matching == 0) { return nullptr; }
  if (matching != batches.size()) {
    // Some batches carry a rowid and some carry values: the operator was already
    // being handed two different schemas, and materializing part of them would
    // hide that rather than fix it.
    throw std::runtime_error(
      "[gpu_pipeline_task] operator " + std::to_string(op.get_operator_id()) +
      " received a mix of deferred and materialized batches for one deferral");
  }

  // The read-only leases skip null batches, so pair them with the input's non-null batches and keep
  // each null in its position.
  auto const& originals = input->get_data_batches();
  if (static_cast<std::size_t>(std::ranges::count_if(
        originals, [](auto const& batch) { return batch != nullptr; })) != batches.size()) {
    throw std::runtime_error("[gpu_pipeline_task] operator " +
                             std::to_string(op.get_operator_id()) +
                             " received an input whose leases do not match its batches");
  }
  auto output = std::make_unique<std::vector<std::shared_ptr<cucascade::data_batch>>>();
  output->reserve(originals.size());
  try {
    std::size_t next = 0;
    for (auto const& original : originals) {
      if (!original) {
        output->push_back(nullptr);
        continue;
      }
      auto const i  = next++;
      auto* space   = batches[i].get_memory_space();
      auto restored = late_mat::materialize_at_port(
        directive, views[i], stream, space->get_default_allocator(), {space, host_staging_space});
      output->push_back(
        sirius::make_data_batch(std::move(restored), *space, stream, op.batch_telemetry()));
    }
    // Keep a second owner until construction succeeds, including allocation failures.
    return input->with_batches_preserving_rows(*output);
  } catch (...) {
    if (auto failure = failure_after_gpu_work(std::current_exception(), stream)) {
      retain_unjoined_owner(output);
      throw_unjoined(std::current_exception(), *failure);
    }
    throw;
  }
}

std::unique_ptr<op::operator_data> run_one_operator(
  op::sirius_physical_operator& op,
  op::operator_data& operator_input_data,
  ::cuda::stream_ref stream,
  const sirius_pipeline* pipeline,
  uint64_t task_id,
  op::delivery_metadata delivery,
  size_t num_operators,
  cucascade::memory::reservation_aware_resource_adaptor* allocator,
  cucascade::memory::memory_space const* host_staging_space)
{
  log_operator_data(op, operator_input_data, pipeline, task_id, "executing on");

  auto nvtx_label = std::format(
    "Pipeline {}: {} (id={})", pipeline->get_pipeline_id(), op.get_name(), op.get_operator_id());
  nvtx_scoped_range nvtx_range{nvtx_label.c_str()};
  auto start = std::chrono::high_resolution_clock::now();
  // Keep the restored columns alive across the exception handler: they are the buffers the
  // operator reads when this is the far end of a deferral.
  std::unique_ptr<op::operator_data> materialized;
  std::unique_ptr<op::operator_data> operator_output_data;
  try {
    materialized = materialize_deferred_input(op, operator_input_data, stream, host_staging_space);
    auto& effective_input = materialized ? *materialized : operator_input_data;
    // Stamp after materialization: a replacement payload need not copy metadata
    // from its source. Never trust metadata inherited from an upstream task.
    effective_input.set_delivery(delivery);
    operator_output_data = op.execute(effective_input, stream);
    auto sticky          = cudaGetLastError();
    join_gpu_work(stream, gpu_completion_point::execute).throw_if_failed();
    check_cuda_health(sticky);
    if (sticky != cudaSuccess)
      throw std::runtime_error(std::string("CUDA operator failed: ") + cudaGetErrorName(sticky));
  } catch (...) {
    auto error   = std::current_exception();
    auto failure = failure_after_gpu_work(error, stream);
    if (failure) {
      retain_unjoined_owner(operator_output_data);
      retain_unjoined_owner(materialized);
    }
    // Owners are retained before any formatting, and the diagnostic cannot replace the error.
    auto const sticky = failure ? cudaSuccess : cudaGetLastError();
    log::log_noexcept([&] {
      std::string what = "non-standard exception";
      try {
        std::rethrow_exception(error);
      } catch (std::exception const& e) {
        what = e.what();
      } catch (...) {
      }
      std::string detail;
      if (failure) detail += "; GPU completion unconfirmed";
      if (sticky != cudaSuccess) {
        detail += std::format("; cleared sticky CUDA error [{}] {}",
                              static_cast<int>(sticky),
                              cudaGetErrorString(sticky));
      }
      SIRIUS_LOG_WARN(
        "Pipeline {}: {} (id={}) failed during input materialization or execute: {}{}",
        pipeline->get_pipeline_id(),
        op.get_name(),
        op.get_operator_id(),
        what,
        detail);
    });
    if (failure) throw_unjoined(error, *failure);
    check_cuda_health(sticky);
    // libcudf 26.12 hands CUB its temporary memory resource through the env API, and CUB's
    // temporary-storage allocation catches every exception from that resource and returns
    // cudaErrorMemoryAllocation. cuDF rethrows that as a plain cudf::cuda_error, so an allocation
    // refused by the task adaptor no longer arrives as rmm::out_of_memory and skips the OOM
    // reschedule below. Translate it back. The refused size and error kind are lost with the
    // original exception, so the retry runs without a requested-bytes hint.
    try {
      std::rethrow_exception(error);
    } catch (cudf::cuda_error const& cuda_err) {
      if (cuda_err.error_code() == cudaErrorMemoryAllocation) {
        log::log_noexcept([&] {
          SIRIUS_LOG_WARN(
            "Pipeline {}: {} (id={}) failed a libcudf temporary allocation as a cuda_error; "
            "retrying it as an out-of-memory",
            pipeline->get_pipeline_id(),
            op.get_name(),
            op.get_operator_id());
        });
        throw rmm::out_of_memory(cuda_err.what());
      }
      throw;
    }
  }
  auto end      = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  auto peak_bytes        = allocator ? allocator->get_peak_allocated_bytes(stream) : 0;
  std::string extra_info = std::format(
    "execution time: {:.2f} ms, "
    "peak allocated: {} bytes ({:.2f} MB)",
    duration.count() / 1000.0,
    peak_bytes,
    static_cast<double>(peak_bytes) / (1024.0 * 1024.0));
  log_operator_data(op, *operator_output_data, pipeline, task_id, "produced", extra_info);

  validate_operator_output_types(operator_output_data.get(), op);
  return operator_output_data;
}

}  // namespace

std::size_t gpu_pipeline_task_local_state::get_estimated_bytes_to_materialize_input(
  const cucascade::memory::memory_space* target_space) const
{
  // Peak device memory while making one representation GPU-resident.
  auto peak_materialization_bytes = [](const cucascade::idata_representation* data) {
    return sirius::peak_materialization_bytes(data);
  };

  if (auto* scan_input = dynamic_cast<const op::scan::scan_operator_input*>(_input_data.get());
      scan_input && scan_input->is_resident()) {
    // Cached scans need space for host uploads and copies from an excluded GPU.
    auto batch = scan_input->get_cached_batch();
    if (!batch) { return 0; }

    auto ro          = batch->to_read_only();
    auto const* data = ro.get_data();
    if (!data) return 0;
    const bool cross_space = target_space && ro.get_memory_space() &&
                             ro.get_memory_space()->get_id() != target_space->get_id();
    if (ro.get_current_tier() == cucascade::memory::Tier::GPU && !cross_space) return 0;
    return peak_materialization_bytes(data);
  }

  std::size_t input_size   = 0;
  auto* pipelineable_input = dynamic_cast<const op::pipelineable_operator_data*>(_input_data.get());
  // Inputs left in place by the operator's port_residency_policy are never converted or cloned.
  if (pipelineable_input && !pipelineable_input->materializes_on_gpu()) { return 0; }
  if (pipelineable_input) {
    for (const auto& ro : pipelineable_input->get_read_only_batches()) {
      if (!ro.get_data()) { continue; }
      const bool non_gpu     = ro.get_current_tier() != cucascade::memory::Tier::GPU;
      const bool cross_space = target_space != nullptr && ro.get_memory_space() != nullptr &&
                               ro.get_memory_space()->get_id() != target_space->get_id();
      if (non_gpu || cross_space) {
        input_size = memory::saturating_add(input_size, peak_materialization_bytes(ro.get_data()));
      }
    }
  }
  return input_size;
}

gpu_pipeline_task::gpu_pipeline_task(
  uint64_t task_id,
  std::vector<cucascade::shared_data_repository*> data_repos,
  std::unique_ptr<sirius_pipeline_task_local_state> local_state,
  std::shared_ptr<sirius_pipeline_task_global_state> global_state)
  : sirius_pipeline_itask(task_id, std::move(local_state), std::move(global_state)),
    _data_repos(std::move(data_repos))
{
  // Subscribe to all input data_batches
  auto& ls = _local_state->cast<gpu_pipeline_task_local_state>();
  if (ls._input_data) {
    auto* pipelineable_input =
      dynamic_cast<const op::pipelineable_operator_data*>(ls._input_data.get());
    if (pipelineable_input) {
      for (const auto& batch : pipelineable_input->get_data_batches()) {
        if (batch) {
          batch->subscribe();
          _subscribed_batches.push_back(batch);
        }
      }
    }
  }
  if (auto* pipeline = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline()) {
    pipeline->mark_task_created();
  }
}

gpu_pipeline_task::~gpu_pipeline_task()
{
  for (const auto& weak_batch : _subscribed_batches) {
    auto batch = weak_batch.lock();
    if (!batch) { continue; }
    try {
      batch->unsubscribe();
    } catch (...) {
      // The destructor must not throw; log if possible.
      SIRIUS_LOG_WARN("gpu_pipeline_task: unsubscribe failed for batch {}", batch->get_batch_id());
    }
  }
  _subscribed_batches.clear();

  if (_global_state == nullptr) { return; }
  auto* pipeline = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
  if (pipeline == nullptr) { return; }
  try {
    pipeline->mark_task_completed();
  } catch (...) {
    // Completing the last task finalizes the pipeline's operators, which do device work and can
    // throw. An exception leaving this destructor would terminate the process, so fail the
    // task's query instead.
    auto error = std::current_exception();
    if (auto completion = get_completion_handler()) {
      completion->report_error(error, transparent::late_failure_cause::gpu_error);
    }
    log::log_noexcept([&] {
      try {
        std::rethrow_exception(error);
      } catch (std::exception const& e) {
        SIRIUS_LOG_ERROR("gpu_pipeline_task: completing task {} of pipeline {} failed: {}",
                         get_task_id(),
                         pipeline->get_pipeline_id(),
                         e.what());
      } catch (...) {
        SIRIUS_LOG_ERROR("gpu_pipeline_task: completing task {} of pipeline {} failed",
                         get_task_id(),
                         pipeline->get_pipeline_id());
      }
    });
  }
}

bool gpu_pipeline_task::redirect_append_scan(int current, std::vector<int> const& admitted)
{
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  if (admitted.size() < 2 || current < 0 || current >= 64) return false;
  auto& local      = _local_state->cast<gpu_pipeline_task_local_state>();
  auto const* scan = dynamic_cast<op::scan::scan_operator_input const*>(local._input_data.get());
  // Only the metadata worker's round-robin preference is soft. Probe each
  // admitted sibling GPU at most once before acquiring a parking ticket.
  if (!scan || local.retry_count || local.paimon_ticket || local._start_operator_index ||
      _global_state->cast<gpu_pipeline_task_global_state>().get_preferred_device_id() ||
      (!local.paimon_tried_devices &&
       local.get_preferred_device_id() != scan->get_preferred_device_id()) ||
      (local.paimon_tried_devices && local.get_preferred_device_id() != current) ||
      !op::scan::paimon_parquet::append_input_identity(scan) ||
      op::scan::paimon_parquet::append_input_consumed(scan) ||
      scan->get_scan_info().required_device_id())
    return false;
  auto here = std::find(admitted.begin(), admitted.end(), current);
  if (here == admitted.end()) return false;
  auto const tried = local.paimon_tried_devices | (uint64_t{1} << current);
  for (std::size_t step = 1; step < admitted.size(); ++step) {
    if (++here == admitted.end()) here = admitted.begin();
    if (*here < 0 || *here >= 64 || (tried & (uint64_t{1} << *here))) continue;
    local.paimon_tried_devices = tried;
    local.set_preferred_device_id(*here);
    return true;
  }
  return false;
#else
  return false;
#endif
}

const sirius_pipeline* gpu_pipeline_task::get_pipeline() const
{
  return _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
}

std::unique_ptr<op::operator_data> gpu_pipeline_task::compute_task(::cuda::stream_ref stream)
{
  auto pipeline     = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
  auto& local_state = _local_state->cast<gpu_pipeline_task_local_state>();
  auto operator_input_output_data = std::move(local_state._input_data);
  if (not pipeline) { throw std::invalid_argument("task global state has null pipeline"); }
  op::delivery_metadata const delivery{local_state.original_task_id.value_or(get_task_id()),
                                       local_state.retry_count};
  auto operators   = pipeline->get_operators();
  auto start_index = local_state._start_operator_index;

  if (start_index > 0) {
    SIRIUS_LOG_INFO("Pipeline {}: resuming task {} from operator index {} (of {})",
                    pipeline->get_pipeline_id(),
                    get_task_id(),
                    start_index,
                    operators.size());
  }

  auto executor_thread_resource_id = quent::executor_thread::ExecutorThreadId{quent::nil_uuid()};
  if (auto const& h = telemetry::executor_thread_telemetry_state.handle) {
    executor_thread_resource_id = h->id();
  } else {
    SIRIUS_LOG_ERROR(
      "gpu_pipeline_task::execute_operator: executor thread telemetry handle is not "
      "initialized");
  }

  for (size_t i = start_index; i < operators.size(); i++) {
    auto& op = operators[i].get();
    try {
      // TODO(dhruv9vats): include resident scan_operator_input batches in compute attribution.
      std::vector<uint64_t> batch_ids{};
      if (const auto* pipelineable_data =
            dynamic_cast<const op::pipelineable_operator_data*>(operator_input_output_data.get())) {
        batch_ids.reserve(pipelineable_data->get_data_batches().size());
        for (auto const& batch : pipelineable_data->get_data_batches()) {
          batch_ids.push_back(batch->get_batch_id());
        }
      }

      this->telemetry_fsm().computing(
        {.current_operator_id = static_cast<uint32_t>(
           op.get_operator_id()),  // TODO(dhruv9vats): look into possible overflow
         .input_bytes          = operator_input_output_data->get_estimated_size_in_bytes(),
         .input_batch_ids      = batch_ids,
         .peak_allocated_bytes = _allocator ? _allocator->get_peak_allocated_bytes(stream) : 0,
         .executor_thread      = {.target = executor_thread_resource_id, .data = {}},
         .reservation          = {
                    .target = quent::memory_space::MemorySpaceId{_reservation_memory_resource_id},
                    .data   = {.bytes = _reservation_bytes},
         }});
      if (auto completion = get_completion_handler(); completion && completion->injections) {
        auto const& inject = *completion->injections;
        if (inject.gpu_task_oom &&
            completion->injected_oom_attempts.fetch_add(1) < inject.gpu_task_oom)
          throw rmm::out_of_memory("injected GPU task OOM");
        if (inject.gpu_task_launch_error &&
            completion->injected_launch_attempts.fetch_add(1) < inject.gpu_task_launch_error)
          throw thrust::system_error(static_cast<int>(cudaErrorLaunchOutOfResources),
                                     thrust::cuda_category(),
                                     "injected GPU task launch failure");
      }
      if (auto* scan_input =
            dynamic_cast<op::scan::scan_operator_input*>(operator_input_output_data.get())) {
        scan_input->execution.attempt = uint64_t{local_state.retry_count} + 1;
        // Retry tasks retain the original task identity; allocator addresses
        // can be reused by a later input in the same scan.
        scan_input->execution.logical_input =
          local_state.original_task_id.value_or(get_task_id()) + 1;
        if (auto completion = get_completion_handler())
          scan_input->execution.stop = completion->execution_stop_token();
      }
      operator_input_output_data = run_one_operator(
        op,
        *operator_input_output_data,
        stream,
        pipeline,
        get_task_id(),
        delivery,
        operators.size(),
        _allocator,
        _global_state->cast<gpu_pipeline_task_global_state>().get_host_staging_space());
      if (auto const& info = local_state.get_reservation_size_info();
          i == start_index && info && info->paimon_scan_floor && _allocator)
        SIRIUS_LOG_DEBUG("Paimon scan {} unit {} task {} stream peak through scan {}",
                         info->paimon_scan_id,
                         info->paimon_unit,
                         get_task_id(),
                         _allocator->get_peak_allocated_bytes(stream));
    } catch (unjoined_gpu_work const&) {
      _unsafe_completion = true;
      retain_unjoined_owner(operator_input_output_data);
      throw;
    } catch (const memory::host_staging_out_of_memory& oom) {
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
      if (op::scan::paimon_parquet::append_input_consumed(operator_input_output_data.get())) throw;
#endif
      // A copy from another GPU ran out of pinned HOST staging, in the operator or in the restore
      // of its deferred columns. As in prepare, the task's GPU memory was not short: the retry
      // floor and the memory history stay as they are, and the exception's type tells the
      // executor not to ask the input to shrink.
      SIRIUS_LOG_WARN(
        "Pipeline {}: HOST staging exhausted at operator {} (id={}, index {}/{}), rescheduling "
        "task {}: {}",
        pipeline->get_pipeline_id(),
        op.get_name(),
        op.get_operator_id(),
        i,
        operators.size(),
        get_task_id(),
        oom.what());
      throw host_staging_reschedule_exception(std::move(operator_input_output_data),
                                              i,
                                              "HOST staging exhausted at operator " +
                                                op.get_name() + " (index " + std::to_string(i) +
                                                "): " + oom.what());
    } catch (const rmm::out_of_memory& oom) {
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
      if (op::scan::paimon_parquet::append_input_consumed(operator_input_output_data.get())) throw;
#endif
      auto peak_bytes = _allocator ? _allocator->get_peak_allocated_bytes(stream) : 0;
      // Subtract the peak allocated bytes to the input data to get the peak allocated bytes for the
      // operators, clamping to zero to avoid unsigned underflow.
      auto const bytes_to_materialize_input =
        local_state.get_reservation_size_info()->bytes_to_materialize_input;
      if (peak_bytes > bytes_to_materialize_input) {
        peak_bytes -= bytes_to_materialize_input;
      } else {
        peak_bytes = 0;
      }
      size_t requested_bytes = 0;
      size_t global_usage    = 0;
      std::optional<std::size_t> retry_requested_bytes;
      if (auto const* cc_oom =
            dynamic_cast<const cucascade::memory::cucascade_out_of_memory*>(&oom)) {
        requested_bytes       = cc_oom->requested_bytes;
        global_usage          = cc_oom->global_usage;
        retry_requested_bytes = requested_bytes;
      }
      size_t reservation_bytes =
        _local_state->cast<gpu_pipeline_task_local_state>().get_reservation_bytes();
      auto const live_allocated_bytes = _allocator ? _allocator->get_allocated_bytes(stream) : 0;
      local_state.update_retry_reservation_floor_after_oom(
        reservation_bytes, live_allocated_bytes, retry_requested_bytes);
      SIRIUS_LOG_WARN(
        "Pipeline {}: OOM at operator {} (id={}, index {}/{}), "
        "requested {} bytes ({:.2f} MB), global usage {} bytes ({:.2f} MB), "
        "peak allocated {} bytes ({:.2f} MB), "
        "bytes to materialize input {} bytes ({:.2f} MB), "
        "reservation {} bytes ({:.2f} MB), "
        "rescheduling task {}",
        pipeline->get_pipeline_id(),
        op.get_name(),
        op.get_operator_id(),
        i,
        operators.size(),
        requested_bytes,
        static_cast<double>(requested_bytes) / (1024.0 * 1024.0),
        global_usage,
        static_cast<double>(global_usage) / (1024.0 * 1024.0),
        peak_bytes,
        static_cast<double>(peak_bytes) / (1024.0 * 1024.0),
        local_state.get_reservation_size_info()->bytes_to_materialize_input,
        static_cast<double>(local_state.get_reservation_size_info()->bytes_to_materialize_input) /
          (1024.0 * 1024.0),
        reservation_bytes,
        static_cast<double>(reservation_bytes) / (1024.0 * 1024.0),
        get_task_id());

      auto const& res_info = local_state.get_reservation_size_info();
      if (!res_info->exclude_from_history) {
        auto& global = _global_state->cast<gpu_pipeline_task_global_state>();
        global.get_memory_history().record_on_failure(res_info->input_basis, peak_bytes);
      }

      throw oom_reschedule_exception(
        std::move(operator_input_output_data),
        i,
        "OOM at operator " + op.get_name() + " (index " + std::to_string(i) + ")");
    } catch (const thrust::system_error& cuda_err) {
      auto err = static_cast<cudaError_t>(cuda_err.code().value());
      if (is_retryable_launch_error(err)) {
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
        if (op::scan::paimon_parquet::append_input_consumed(operator_input_output_data.get()))
          throw;
#endif
        SIRIUS_LOG_WARN(
          "Pipeline {}: CUDA launch error [{}] {} at operator {} (id={}, index {}/{}), "
          "rescheduling task {}",
          pipeline->get_pipeline_id(),
          static_cast<int>(err),
          cudaGetErrorString(err),
          op.get_name(),
          op.get_operator_id(),
          i,
          operators.size(),
          _task_id);
        throw cuda_launch_reschedule_exception(
          std::move(operator_input_output_data),
          i,
          static_cast<int>(err),
          std::format("CUDA launch error [{}] {} at operator {} (index {})",
                      static_cast<int>(err),
                      cudaGetErrorString(err),
                      op.get_name(),
                      i));
      }
      throw;
    }
  }

  return operator_input_output_data;
}

std::unique_ptr<op::operator_data> gpu_pipeline_task::materialize_sink_input(
  op::operator_data& output_data, ::cuda::stream_ref stream)
{
  auto pipeline       = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
  auto sink_operators = pipeline->get_sink();
  if (!sink_operators) { throw std::runtime_error("Sink operator not found"); }
  // A port can be a sink as easily as a mid-pipeline operator — q10's is a
  // HASH_GROUP_BY — so the far end of a deferral is restored on both paths.
  return materialize_deferred_input(
    *sink_operators,
    output_data,
    stream,
    _global_state->cast<gpu_pipeline_task_global_state>().get_host_staging_space());
}

void gpu_pipeline_task::publish_output(op::operator_data& output_data, ::cuda::stream_ref stream)
{
  // Interface entry point: restore and publish as one step. gpu_pipeline_task::execute takes the
  // two-step overload instead, so it can bound the OOM-reschedule window to the restoration.
  std::unique_ptr<op::operator_data> materialized;
  try {
    materialized = materialize_sink_input(output_data, stream);
    publish_output(output_data, materialized.get(), stream);
    join_gpu_work(stream, gpu_completion_point::sink).throw_if_failed();
  } catch (...) {
    if (auto failure = failure_after_gpu_work(std::current_exception(), stream)) {
      retain_unjoined_owner(materialized);
      throw_unjoined(std::current_exception(), *failure);
    }
    throw;
  }
}

void gpu_pipeline_task::publish_output(op::operator_data& output_data,
                                       op::operator_data* materialized,
                                       ::cuda::stream_ref stream)
{
  auto pipeline       = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
  auto sink_operators = pipeline->get_sink();
  if (sink_operators) {
    auto nvtx_label = std::format("Pipeline {}: {} (id={}) sink",
                                  pipeline->get_pipeline_id(),
                                  sink_operators->get_name(),
                                  sink_operators->get_operator_id());
    nvtx_scoped_range nvtx_range{nvtx_label.c_str()};
    auto const sink_start = std::chrono::high_resolution_clock::now();
    auto completion       = get_completion_handler();
    const bool observe_publication =
      completion && completion->injections && completion->injections->hold_footer_index &&
      (materialized ? *materialized : output_data).get_estimated_size_in_bytes() > 0;
    sink_operators.get()->sink(materialized ? *materialized : output_data, stream);
    if (observe_publication) completion->record_publication_for_testing();
    auto const sink_end = std::chrono::high_resolution_clock::now();
    auto const sink_duration =
      std::chrono::duration_cast<std::chrono::microseconds>(sink_end - sink_start);
    SIRIUS_LOG_TRACE("Pipeline {}: operator {} (id={}) sink execution time: {:.2f} ms",
                     pipeline->get_pipeline_id(),
                     sink_operators->get_name(),
                     sink_operators->get_operator_id(),
                     sink_duration.count() / 1000.0);
  } else {
    throw std::runtime_error("Sink operator not found");
  }
}

void gpu_pipeline_task::execute(::cuda::stream_ref stream)
{
  auto& local_state = _local_state->cast<gpu_pipeline_task_local_state>();
  auto pipeline     = _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline();
  auto operators    = pipeline->get_operators();
  // A resume index of operators.size() (set when a prior attempt OOM'd restoring a deferral at
  // the sink, below) means "the operator loop already ran; only the sink is left" -- there is no
  // operators[start_index] to name in that case, so fall back to the sink for logging.
  auto* first_op = local_state._start_operator_index < operators.size()
                     ? &operators[local_state._start_operator_index].get()
                     : pipeline->get_sink().get();

  std::string op_chain;
  auto source_op = pipeline->get_source();
  if (source_op) { op_chain += std::format("{} -> ", source_op->get_name()); }
  for (size_t i = 0; i < operators.size(); i++) {
    op_chain += operators[i].get().get_name();
    if (i + 1 < operators.size()) { op_chain += " -> "; }
  }
  auto sink_op = pipeline->get_sink();
  if (sink_op) { op_chain += std::format(" -> {}", sink_op->get_name()); }
  auto nvtx_label =
    std::format("Pipeline {} Task {} [{}]", pipeline->get_pipeline_id(), get_task_id(), op_chain);
  nvtx_scoped_range nvtx_range{nvtx_label.c_str()};

  auto const prepare_start = std::chrono::high_resolution_clock::now();
  auto reservation         = local_state.release_reservation();
  if (!reservation) { throw std::runtime_error("GPU pipeline task requires a memory reservation"); }
  auto reservation_bytes = reservation->size();
  if (auto const& info = local_state.get_reservation_size_info(); info && info->paimon_scan_floor) {
    auto const required_floor =
      memory::saturating_add(info->paimon_scan_floor, info->bytes_to_materialize_input);
    if (reservation_bytes < info->reservation_size || reservation_bytes < required_floor)
      throw std::length_error("Partial Paimon reservation before input preparation");
    if (auto completion = get_completion_handler();
        completion && completion->execution_stop_token().stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    SIRIUS_LOG_DEBUG("Paimon scan {} unit {} task {} floor {} original {} requested {} granted {}",
                     info->paimon_scan_id,
                     info->paimon_unit,
                     get_task_id(),
                     info->paimon_scan_floor,
                     info->original_request,
                     info->reservation_size,
                     reservation_bytes);
  }
  const auto* requested_memory_space =
    reservation != nullptr ? &reservation->get_memory_space() : nullptr;
  auto* allocator = reservation->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  allocator->attach_reservation_to_tracker(
    stream, std::move(reservation), nullptr, std::make_unique<memory::defragmenter_oom_policy>());
  absl::Cleanup source_closer = [this, allocator, stream]() {
    if (!_unsafe_completion) allocator->reset_stream_reservation(stream);
  };

  if (!local_state._input_data) {
    throw std::runtime_error("gpu_pipeline_task::execute: input_data is null");
  }

  auto executor_thread_resource_id = quent::executor_thread::ExecutorThreadId{quent::nil_uuid()};
  if (auto const& h = telemetry::executor_thread_telemetry_state.handle) {
    executor_thread_resource_id = h->id();
  } else {
    SIRIUS_LOG_ERROR(
      "gpu_pipeline_task::execute: executor thread telemetry handle is not initialized");
  }
  _reservation_bytes = reservation_bytes;
  if (requested_memory_space != nullptr) {
    const auto memory_handle = _global_state->cast<gpu_pipeline_task_global_state>()
                                 .get_telemetry_context()
                                 .get_memory_context()
                                 ->get_memory_handle(requested_memory_space->get_id());
    if (memory_handle) { _reservation_memory_resource_id = memory_handle->get().id().raw(); }
  }
  telemetry_fsm().preparing(
    {.origin_tier     = local_state._input_data->get_origin_tiers(),
     .target_tier     = "GPU",
     .input_bytes     = local_state._input_data->get_estimated_size_in_bytes(),
     .executor_thread = {.target = executor_thread_resource_id, .data = {}},
     .reservation     = {
           .target = quent::memory_space::MemorySpaceId{_reservation_memory_resource_id},
           .data   = {.bytes = _reservation_bytes},
     }});
  // A batch upgrade may wait behind a reader that never releases after unconfirmed completion.
  // Let it observe this query's stop so the task still returns its work lease.
  if (auto completion = get_completion_handler()) {
    local_state._input_data->set_preparation_stop(completion->execution_stop_token());
  }
  try {
    try {
      local_state._input_data->prepare_for_processing(requested_memory_space, stream);
      join_gpu_work(stream, gpu_completion_point::prepare).throw_if_failed();
    } catch (...) {
      if (auto failure = failure_after_gpu_work(std::current_exception(), stream)) {
        _unsafe_completion = true;
        retain_unjoined_owner(local_state._input_data);
        throw_unjoined(std::current_exception(), *failure);
      }
      throw;
    }
  } catch (const memory::host_staging_out_of_memory& oom) {
    // A copy from another GPU ran out of pinned HOST staging, not of this task's GPU memory: a
    // larger GPU reservation would not help, and the attempt's peak says nothing about the
    // input's GPU needs. Retry once other copies have returned their staging, leaving the retry
    // floor and the memory history as they are. The exception's type tells the executor not to
    // ask the input to shrink either.
    SIRIUS_LOG_WARN("Pipeline {}: HOST staging exhausted preparing batches for processing: {}",
                    pipeline->get_pipeline_id(),
                    oom.what());
    throw host_staging_reschedule_exception(
      std::move(local_state._input_data),
      local_state._start_operator_index,
      std::string("HOST staging exhausted while preparing batches for processing: ") + oom.what());
  } catch (const rmm::out_of_memory& oom) {
    auto peak_bytes = allocator->get_peak_allocated_bytes(stream);
    std::optional<std::size_t> retry_requested_bytes;
    if (auto const* cc_oom =
          dynamic_cast<const cucascade::memory::cucascade_out_of_memory*>(&oom)) {
      retry_requested_bytes = cc_oom->requested_bytes;
    }
    auto const live_allocated_bytes = allocator->get_allocated_bytes(stream);
    local_state.update_retry_reservation_floor_after_oom(
      reservation_bytes, live_allocated_bytes, retry_requested_bytes);
    const auto& res_info      = local_state.get_reservation_size_info();
    auto bytes_to_materialize = res_info->bytes_to_materialize_input;
    auto input_basis          = res_info->input_basis;
    // Keep the recorded peak clean of materialization overhead (host/disk upgrades and
    // cross-GPU clones — prepare's allocations are almost entirely those), consistent with
    // the success and compute-OOM record paths; the estimator re-adds
    // bytes_to_materialize_input on top of the history-based estimate.
    peak_bytes = peak_bytes > bytes_to_materialize ? peak_bytes - bytes_to_materialize : 0;
    if (!res_info->exclude_from_history) {
      auto& global = _global_state->cast<gpu_pipeline_task_global_state>();
      global.get_memory_history().record_on_failure(input_basis, peak_bytes);
    }

    SIRIUS_LOG_ERROR("Pipeline {}: OOM preparing batches for processing",
                     pipeline->get_pipeline_id());
    throw oom_reschedule_exception(
      std::move(local_state._input_data),
      local_state._start_operator_index,
      std::string("OOM while preparing batches for processing: ") + oom.what());
  } catch (const sirius::wait_stopped& e) {
    // Not a new failure: the query stopped while this task waited for a batch.
    log::log_noexcept([&] {
      SIRIUS_LOG_DEBUG("Pipeline {}: preparation stopped with its query: {}",
                       pipeline->get_pipeline_id(),
                       e.what());
    });
    throw;
  } catch (const std::exception& e) {
    log::log_noexcept([&] {
      SIRIUS_LOG_ERROR("Unknown error in prepare_for_processing for pipeline {}: {}",
                       pipeline->get_pipeline_id(),
                       e.what());
    });
    throw;
  }

  auto const prepare_end = std::chrono::high_resolution_clock::now();
  auto const prepare_duration =
    std::chrono::duration_cast<std::chrono::microseconds>(prepare_end - prepare_start);
  if (first_op != nullptr) {
    SIRIUS_LOG_TRACE("Pipeline {}: operator {} (id={}) prepare execution time: {:.2f} ms",
                     pipeline->get_pipeline_id(),
                     first_op->get_name(),
                     first_op->get_operator_id(),
                     prepare_duration.count() / 1000.0);
  }

  // 2. Set reservation_aware_memory_resource_ref as the default cudf allocator
  // 3. Execute cudf operators on the pipeline
  _allocator       = allocator;
  auto input_basis = local_state.get_reservation_size_info()->input_basis;
  std::unique_ptr<op::operator_data> output_data = compute_task(stream);
  std::unique_ptr<op::operator_data> materialized;

  try {
    // Restoring a deferral at the sink (materialize_deferred_input inside publish_output) can
    // allocate as much as any mid-pipeline operator -- the restored payload, carrier casts, a copy
    // of every passthrough column, a full decode of any touched compressed chunk -- so it gets the
    // same OOM-reschedule coverage compute_task's operator loop already has. Resume index
    // operators.size() means "the loop already ran; only the sink is left" (compute_task's loop is
    // a no-op for that index, see the guard on first_op above).
    if (output_data) {
      // ONLY the restoration is retryable. A sink publishes incrementally — a partition writes
      // batches to its repositories as it goes — so an OOM inside sink() has already committed
      // some of them, and replaying the whole sink input would emit those rows twice. The
      // reschedule window therefore closes before sink() is entered; an OOM there propagates.
      try {
        materialized = materialize_sink_input(*output_data, stream);
      } catch (const memory::host_staging_out_of_memory& oom) {
        if (auto failure = failure_after_gpu_work(std::current_exception(), stream)) {
          throw_unjoined(std::current_exception(), *failure);
        }
        // As in the operator loop: no GPU memory was short, so the retry floor and the memory
        // history stay as they are.
        SIRIUS_LOG_WARN(
          "Pipeline {}: HOST staging exhausted restoring a deferral at the sink, rescheduling "
          "task {}: {}",
          pipeline->get_pipeline_id(),
          get_task_id(),
          oom.what());
        throw host_staging_reschedule_exception(
          std::move(output_data),
          operators.size(),
          std::string("HOST staging exhausted restoring a deferral at the sink: ") + oom.what());
      } catch (const rmm::out_of_memory& oom) {
        if (auto failure = failure_after_gpu_work(std::current_exception(), stream)) {
          throw_unjoined(std::current_exception(), *failure);
        }
        auto peak_bytes = _allocator ? _allocator->get_peak_allocated_bytes(stream) : 0;
        auto const bytes_to_materialize_input =
          local_state.get_reservation_size_info()->bytes_to_materialize_input;
        peak_bytes =
          peak_bytes > bytes_to_materialize_input ? peak_bytes - bytes_to_materialize_input : 0;
        size_t requested_bytes = 0;
        size_t global_usage    = 0;
        if (auto const* cc_oom =
              dynamic_cast<const cucascade::memory::cucascade_out_of_memory*>(&oom)) {
          requested_bytes = cc_oom->requested_bytes;
          global_usage    = cc_oom->global_usage;
        }
        SIRIUS_LOG_WARN(
          "Pipeline {}: OOM restoring a deferral at the sink, requested {} bytes ({:.2f} MB), "
          "global usage {} bytes ({:.2f} MB), peak allocated {} bytes ({:.2f} MB), rescheduling "
          "task {}",
          pipeline->get_pipeline_id(),
          requested_bytes,
          static_cast<double>(requested_bytes) / (1024.0 * 1024.0),
          global_usage,
          static_cast<double>(global_usage) / (1024.0 * 1024.0),
          peak_bytes,
          static_cast<double>(peak_bytes) / (1024.0 * 1024.0),
          get_task_id());
        if (!local_state.get_reservation_size_info()->exclude_from_history) {
          auto& global = _global_state->cast<gpu_pipeline_task_global_state>();
          global.get_memory_history().record_on_failure(input_basis, peak_bytes);
        }
        throw oom_reschedule_exception(
          std::move(output_data), operators.size(), "OOM restoring a deferral at the sink");
      }
      publish_output(*output_data, materialized.get(), stream);
    }

    join_gpu_work(stream, gpu_completion_point::sink).throw_if_failed();

    // Record memory metrics for future reservation estimates. Measured after publish_output, not
    // before: peak_allocated_bytes is a running high-water mark for the whole stream, so recording
    // here also captures whatever the sink's own deferral restoration allocated -- otherwise a
    // reservation sized from this history would systematically undercount a sink port's true peak.
    if (output_data) {
      auto peak_bytes = _allocator ? _allocator->get_peak_allocated_bytes(stream) : 0;
      // Subtract the peak allocated bytes to the input data to get the peak allocated bytes for the
      // operators. Clamp at zero to avoid size_t underflow when estimates exceed the observed peak.
      if (peak_bytes > local_state.get_reservation_size_info()->bytes_to_materialize_input) {
        peak_bytes -= local_state.get_reservation_size_info()->bytes_to_materialize_input;
      } else {
        peak_bytes = 0;
      }
      std::size_t output_bytes = 0;
      auto* pipelineable_output =
        dynamic_cast<const op::pipelineable_operator_data*>(output_data.get());
      if (pipelineable_output) {
        for (const auto& batch : pipelineable_output->get_read_only_batches()) {
          if (!batch.get_data()) { continue; }
          output_bytes =
            memory::saturating_add(output_bytes, batch.get_data()->get_size_in_bytes());
        }
      }
      auto& global = _global_state->cast<gpu_pipeline_task_global_state>();
      // A prepare OOM resumes at the attempt's current start index. Only a start index of 0 keeps
      // the original input and remains ratio-eligible. Mid-pipeline retries use intermediate input
      // units and must not affect the aggregate ratio.
      bool const ratio_eligible = local_state._start_operator_index == 0;
      // An input that excludes its task from the history keeps the peak out of later estimates.
      // Its output still counts.
      bool const peak_eligible = !local_state.get_reservation_size_info()->exclude_from_history;
      global.get_memory_history().record(
        {input_basis, peak_bytes, output_bytes, ratio_eligible, peak_eligible});
      SIRIUS_LOG_TRACE(
        "[GPU:{}] Pipeline {}: memory history record - task={}, input_basis={}, output_bytes={}, "
        "reservation_bytes={}, peak_bytes={}, peak_bytes_to_materialize_input={}",
        current_gpu_id(),
        pipeline->get_pipeline_id(),
        _task_id,
        input_basis,
        output_bytes,
        reservation_bytes,
        peak_bytes,
        local_state.get_reservation_size_info()->bytes_to_materialize_input);
    }
  } catch (...) {
    if (auto failure = failure_after_gpu_work(std::current_exception(), stream)) {
      _unsafe_completion = true;
      retain_unjoined_owner(output_data);
      retain_unjoined_owner(materialized);
      throw_unjoined(std::current_exception(), *failure);
    }
    throw;
  }
}

std::size_t gpu_pipeline_task::get_input_size() const
{
  auto& local_state      = _local_state->cast<gpu_pipeline_task_local_state>();
  std::size_t input_size = 0;
  if (!local_state._input_data) { return 0; }
  auto* pipelineable_input =
    dynamic_cast<const op::pipelineable_operator_data*>(local_state._input_data.get());
  if (!pipelineable_input) { return 0; }
  for (const auto& batch : pipelineable_input->get_read_only_batches()) {
    if (!batch.get_data()) { continue; }
    input_size = memory::saturating_add(input_size, batch.get_data()->get_size_in_bytes());
  }
  return input_size;
}

pipeline::reservation_size_info gpu_pipeline_task::get_estimated_reservation_size_info(
  const cucascade::memory::memory_space* target_space) const
{
  auto& ls                         = _local_state->cast<gpu_pipeline_task_local_state>();
  auto& gs                         = _global_state->cast<gpu_pipeline_task_global_state>();
  std::size_t input_basis          = ls.get_task_consumption_basis();
  std::size_t bytes_to_materialize = ls.get_estimated_bytes_to_materialize_input(target_space);
  // An input that excludes its task from the history is sized by the operators each time.
  const bool exclude_from_history = ls._input_data && ls._input_data->exclude_from_memory_history();
  std::optional<std::size_t> peak_opt;
  if (!exclude_from_history) {
    peak_opt = gs.get_memory_history().estimate_peak_memory(input_basis);
  }
  const auto input_type =
    ls._input_data ? ls._input_data->get_type() : op::operator_data_type::BASE;
  const bool input_resident = ls._input_data && ls._input_data->is_resident();
  auto const* scan_input =
    ls._input_data ? dynamic_cast<const op::scan::scan_operator_input*>(ls._input_data.get())
                   : nullptr;
  const bool input_needs_scan_carrier_conversion =
    scan_input != nullptr && scan_input->needs_carrier_conversion;
  const std::size_t input_scan_conversion_destination_bytes =
    scan_input != nullptr ? scan_input->conversion_destination_bytes : 0;
  auto working_set_bytes = input_basis;
  // Resident (cached) scan inputs report mask/filter copy peaks through their
  // working-set estimate too — it seeds the cold-start guess below via
  // input_stats, so do not gate this on residency.
  if (input_type == op::operator_data_type::GPU_SCAN && ls._input_data) {
    working_set_bytes =
      scan_input && target_space
        ? scan_input->get_estimated_working_set_size_in_bytes(target_space->get_device_id())
        : ls._input_data->get_estimated_working_set_size_in_bytes();
  }

  std::size_t num_batches = 0;
  if (auto* pd = dynamic_cast<const op::pipelineable_operator_data*>(ls._input_data.get())) {
    num_batches = pd->get_data_batches().size();
  }
  const op::input_stats stats{
    .num_batches                  = num_batches,
    .bytes                        = input_basis,
    .type                         = input_type,
    .resident                     = input_resident,
    .working_set_bytes            = working_set_bytes,
    .needs_carrier_conversion     = input_needs_scan_carrier_conversion,
    .conversion_destination_bytes = input_scan_conversion_destination_bytes};

  pipeline::reservation_size_info info;
  info.input_basis                = input_basis;
  info.bytes_to_materialize_input = bytes_to_materialize;
  info.retry_reservation_floor    = ls.get_retry_reservation_floor();
  info.had_history                = peak_opt.has_value();
  info.exclude_from_history       = exclude_from_history;

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  // A scan_operator_input holds one split, including through composite wrappers.
  if (auto group = op::scan::paimon_parquet::append_input_identity(ls._input_data.get())) {
    info.paimon_scan_floor = group->execution_bytes;
    info.paimon_scan_id    = group->scan_id;
    info.paimon_unit       = group->unit;
  }
#endif
  auto cold_peak = [&] {
    std::size_t peak = 0;
    if (auto* pipeline = gs.get_pipeline()) {
      for (auto& op_ref : pipeline->get_operators())
        peak = std::max(peak, op_ref.get().no_history_peak_memory_estimate(stats));
    }
    return peak ? peak : memory::saturating_mul(input_basis, 2);
  };
  if (peak_opt.has_value()) {
    info.peak_memory_estimate = *peak_opt;
    // pipeline_memory_history may estimate below the current fresh batch's known decode working
    // set.
    if (input_type == op::operator_data_type::GPU_SCAN && !input_resident) {
      info.peak_memory_estimate = std::max(info.peak_memory_estimate, working_set_bytes);
    }
    // pipeline_memory_history keys estimates by input bytes, not carrier layout, so batches with
    // the same byte basis can require different normalization casts.
    if (input_resident && input_needs_scan_carrier_conversion) {
      auto const conversion_floor =
        op::scan::sirius_gpu_scan_operator::resident_carrier_conversion_peak_memory_estimate(stats);
      info.peak_memory_estimate = std::max(info.peak_memory_estimate, conversion_floor);
    }
  } else {
    info.peak_memory_estimate = cold_peak();
  }

  auto apply_floor = [&] {
    info.peak_memory_estimate = std::max(info.peak_memory_estimate, info.paimon_scan_floor);
    info.reservation_size =
      std::max(info.retry_reservation_floor,
               memory::saturating_add(info.peak_memory_estimate, bytes_to_materialize));
  };
  apply_floor();
  info.original_request = info.reservation_size;
  if (info.paimon_scan_floor && target_space && info.had_history &&
      info.reservation_size > target_space->get_max_memory()) {
    info.peak_memory_estimate = cold_peak();
    info.had_history          = false;
    apply_floor();
    SIRIUS_LOG_DEBUG("Paimon scan {} unit {} history request {} exceeds capacity, cold request {}",
                     info.paimon_scan_id,
                     info.paimon_unit,
                     info.original_request,
                     info.reservation_size);
  }
  return info;
}

std::vector<op::sirius_physical_operator*> gpu_pipeline_task::get_output_consumers()
{
  std::vector<op::sirius_physical_operator*> output_consumers;
  if (_global_state == nullptr ||
      _global_state->cast<gpu_pipeline_task_global_state>().get_pipeline() == nullptr) {
    return output_consumers;
  }
  return _global_state->cast<gpu_pipeline_task_global_state>()
    .get_pipeline()
    ->get_output_consumers();
}

std::unique_ptr<gpu_pipeline_task> gpu_pipeline_task::create_rescheduled_task(
  uint64_t task_id, std::unique_ptr<sirius_pipeline_task_local_state> local_state)
{
  return std::make_unique<gpu_pipeline_task>(
    task_id, _data_repos, std::move(local_state), get_shared_global_state());
}

exec::index_keys index_keys_for(const sirius::parallel::itask& task)
{
  if (const auto* gpu_task = dynamic_cast<const gpu_pipeline_task*>(&task)) {
    const exec::queue_priority priority = gpu_task->get_priority();

    exec::query_key query_id         = 0;
    exec::operator_key operator_type = op::SiriusPhysicalOperatorType::INVALID;
    if (const auto* pipe = gpu_task->get_pipeline()) {
      query_id = static_cast<exec::query_key>(sirius::value_of(pipe->get_query_id()));
      if (auto source = pipe->get_source()) { operator_type = source->type; }
    }

    const auto pref = gpu_task->get_preferred_device_id();
    return exec::index_keys{priority,
                            operator_type,
                            query_id,
                            pref.has_value() ? pref.value() : exec::no_preferred_device};
  }

  return exec::index_keys{std::numeric_limits<exec::queue_priority>::max(),
                          op::SiriusPhysicalOperatorType::INVALID,
                          0,
                          exec::no_preferred_device};
}

}  // namespace pipeline
}  // namespace sirius
