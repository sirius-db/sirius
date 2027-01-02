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

#include "catch.hpp"
#include "cuda/gpu_completion.hpp"
#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/loopback_workers.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "helper/type_conversions.hpp"
#include "log/logging.hpp"
#include "memory/device_transfer.hpp"
#include "memory/held_gpu_memory.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/scan/scan_output_operator_data.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "op/scan/sirius_physical_dynamic_filter.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "op/sirius_physical_window.hpp"
#include "operator/operator_test_utils.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "pipeline/pipeline_memory_history.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "pipeline/sirius_pipeline_task_states.hpp"
#include "sirius/exception.hpp"
#include "utils/handoff_batch.hpp"
#include "utils/telemetry_utils.hpp"
#include "utils/utils.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/hashing.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda/stream>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <late_mat/column_origin.hpp>
#include <late_mat/defer_directive.hpp>
#include <planner/late_mat_plan_pass.hpp>
#include <scan_manager/sirius_scan_manager.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

// Memory layout constants:
constexpr std::size_t kGpuCapacity = 500ULL * 1024 * 1024;  // 500 MB

//------------------------------------------------------------------------------
// Stub operator — minimal sirius_physical_operator with injectable behaviour.
// Future tests can set custom execute/sink lambdas.
//------------------------------------------------------------------------------
class stub_operator : public sirius::op::sirius_physical_operator {
 public:
 public:
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
  using execute_fn = std::function<std::unique_ptr<sirius::op::operator_data>(
    const sirius::op::operator_data&, ::cuda::stream_ref)>;
  using sink_fn    = std::function<void(const sirius::op::operator_data&, ::cuda::stream_ref)>;

  stub_operator()
    : sirius_physical_operator(sirius::op::SiriusPhysicalOperatorType::FILTER,
                               sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),
                               0)
  {
  }

  std::string get_name() const override { return "stub_operator"; }

  std::unique_ptr<sirius::op::operator_data> execute(const sirius::op::operator_data& input,
                                                     ::cuda::stream_ref stream) override
  {
    if (on_execute) { return on_execute(input, stream); }
    throw std::runtime_error("execute not implemented");
  }

  void sink(const sirius::op::operator_data& input, ::cuda::stream_ref stream) override
  {
    if (on_sink) { return on_sink(input, stream); }
  }

  bool is_sink() const override { return acts_as_sink; }

  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const sirius::op::input_stats& stats) const override
  {
    if (no_history_estimate_override) { return *no_history_estimate_override; }
    return sirius_physical_operator::no_history_peak_memory_estimate(stats);
  }

  execute_fn on_execute;
  sink_fn on_sink;
  std::optional<std::size_t> no_history_estimate_override;
  bool acts_as_sink = false;
};

class sized_input : public sirius::op::operator_data {
 public:
  explicit sized_input(std::size_t bytes) : bytes_(bytes) {}

  [[nodiscard]] sirius::op::operator_data_type get_type() const override
  {
    return sirius::op::operator_data_type::BASE;
  }
  [[nodiscard]] std::size_t get_estimated_size_in_bytes() const override { return bytes_; }

 private:
  std::size_t bytes_;
};

/// A sized input that keeps its task out of the pipeline's memory history.
class excluded_sized_input : public sized_input {
 public:
  using sized_input::sized_input;

  [[nodiscard]] bool exclude_from_memory_history() const noexcept override { return true; }
};

/// Batches that keep their task out of the pipeline's memory history.
class excluded_batches_input : public sirius::op::pipelineable_operator_data {
 public:
  using pipelineable_operator_data::pipelineable_operator_data;

  [[nodiscard]] bool exclude_from_memory_history() const noexcept override { return true; }
};

class prepare_oom_input : public sirius::op::operator_data {
 public:
  /// With @p host_staging the shortage is of the pinned HOST memory a cross-GPU copy stages
  /// through, not of the task's GPU memory.
  explicit prepare_oom_input(bool host_staging = false) : host_staging_(host_staging) {}

  [[nodiscard]] sirius::op::operator_data_type get_type() const override
  {
    return sirius::op::operator_data_type::BASE;
  }
  [[nodiscard]] std::size_t get_estimated_size_in_bytes() const override { return 64; }

  void prepare_for_processing(const ::cucascade::memory::memory_space*, ::cuda::stream_ref) override
  {
    if (host_staging_) {
      throw sirius::memory::host_staging_out_of_memory("injected HOST staging OOM");
    }
    throw rmm::out_of_memory("injected prepare OOM");
  }

 private:
  bool host_staging_;
};

/// Input whose row-preserving replacement fails. That is the last step of a deferred-column
/// restore, so the failure leaves the restore as one of its own allocations or copies would: a
/// shortage of pinned HOST staging with @p host_staging, of GPU memory otherwise.
class restore_oom_input : public sirius::op::pipelineable_operator_data {
 public:
  restore_oom_input(std::vector<std::shared_ptr<cucascade::data_batch>> batches, bool host_staging)
    : pipelineable_operator_data(std::move(batches)), host_staging_(host_staging)
  {
  }

  [[nodiscard]] std::unique_ptr<sirius::op::pipelineable_operator_data>
  with_batches_preserving_rows(std::vector<std::shared_ptr<cucascade::data_batch>>) const override
  {
    if (host_staging_) {
      throw sirius::memory::host_staging_out_of_memory("injected HOST staging OOM");
    }
    throw rmm::out_of_memory("injected restore OOM");
  }

 private:
  bool host_staging_;
};

// Minimal idata_representation stub that reports different compressed vs uncompressed
// sizes without requiring the full compressed_host_representation infrastructure.
// Used to test the peak_materialization_bytes logic in get_estimated_bytes_to_materialize_input.
class fake_compressed_representation : public sirius::simpatico_compressed_representation {
 public:
  fake_compressed_representation(cucascade::memory::memory_space& host_space,
                                 std::size_t compressed,
                                 std::size_t uncompressed)
    : simpatico_compressed_representation(host_space),
      compressed_(compressed),
      uncompressed_(uncompressed)
  {
  }
  [[nodiscard]] std::size_t get_size_in_bytes() const override { return compressed_; }
  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override
  {
    return uncompressed_;
  }
  [[nodiscard]] std::int64_t num_rows() const noexcept override { return 0; }
  [[nodiscard]] std::unique_ptr<cucascade::idata_representation> clone(
    ::cuda::stream_ref) const override
  {
    return nullptr;
  }

 private:
  std::size_t compressed_;
  std::size_t uncompressed_;
};

class fake_noncompressed_representation : public cucascade::idata_representation {
 public:
  fake_noncompressed_representation(cucascade::memory::memory_space& host_space,
                                    std::size_t physical,
                                    std::size_t logical)
    : idata_representation(host_space), physical_(physical), logical_(logical)
  {
  }
  [[nodiscard]] std::size_t get_size_in_bytes() const override { return physical_; }
  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override
  {
    return logical_;
  }
  [[nodiscard]] std::unique_ptr<cucascade::idata_representation> clone(
    ::cuda::stream_ref) const override
  {
    return nullptr;
  }

 private:
  std::size_t physical_;
  std::size_t logical_;
};

class scan_sizing_input : public sirius::op::operator_data {
 public:
  [[nodiscard]] sirius::op::operator_data_type get_type() const override
  {
    return sirius::op::operator_data_type::GPU_SCAN;
  }
  [[nodiscard]] std::size_t get_estimated_size_in_bytes() const override { return 100; }
  [[nodiscard]] std::size_t get_estimated_working_set_size_in_bytes() const override { return 500; }
};

//------------------------------------------------------------------------------
// Test fixture: memory manager setup and data creation helpers.
//------------------------------------------------------------------------------
struct pipeline_task_history_fixture {
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> manager;
  cucascade::memory::memory_space* gpu_space  = nullptr;
  cucascade::memory::memory_space* host_space = nullptr;

  bool setup(double gpu_reservation_fraction = 0.95)
  {
    try {
      cucascade::memory::reservation_manager_configurator builder;
      builder.set_number_of_gpus(1)
        .set_gpu_usage_limit(kGpuCapacity)
        .set_reservation_fraction_per_gpu(gpu_reservation_fraction)
        .set_per_numa_region_capacity(1ULL * 1024 * 1024 * 1024)
        .use_gpu_id_as_host_id()
        .track_reservation_per_stream(false)
        .set_reservation_fraction_per_numa_region(0.75);
      auto space_configs = builder.build();
      manager            = std::make_unique<sirius::memory::sirius_memory_reservation_manager>(
        std::move(space_configs));
    } catch (const std::exception&) {
      return false;
    }

    gpu_space = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
    if (!gpu_space) { return false; }
    host_space = manager->get_memory_space(cucascade::memory::Tier::HOST, 0);
    if (!host_space) { return false; }

    sirius::converter_registry::initialize();
    return true;
  }

  /// Create a data batch on GPU then convert to host representation.
  std::shared_ptr<cucascade::data_batch> create_host_data_batch(std::size_t num_rows,
                                                                ::cuda::stream_ref stream)
  {
    auto gpu_mr = gpu_space->get_default_allocator();
    auto gpu_table =
      sirius::create_cudf_table_with_random_data(num_rows,
                                                 {cudf::data_type{cudf::type_id::INT64}},
                                                 {std::make_pair(0, 1000000)},
                                                 stream,
                                                 gpu_mr);
    stream.sync();

    auto batch = sirius::make_data_batch(
      std::move(gpu_table), *gpu_space, stream, sirius::telemetry::batch_telemetry_info{});

    auto& registry = sirius::converter_registry::get();
    {
      auto mut = batch->to_mutable();
      mut.convert_to<cucascade::host_data_representation>(registry, host_space, stream);
    }
    stream.sync();

    {
      auto ro = batch->to_read_only();
      REQUIRE(ro.get_data() != nullptr);
      REQUIRE(ro.get_data()->get_current_tier() == cucascade::memory::Tier::HOST);
    }
    return batch;
  }

  /// Create a data batch that looks like a compressed host batch with known sizes.
  std::shared_ptr<cucascade::data_batch> create_compressed_host_data_batch(
    std::size_t compressed_bytes, std::size_t uncompressed_bytes)
  {
    auto rep = std::make_unique<fake_compressed_representation>(
      *host_space, compressed_bytes, uncompressed_bytes);
    auto batch_id = sirius::get_next_batch_id();
    return cucascade::data_batch::make(batch_id, std::move(rep));
  }

  /// Create a data batch that stays on GPU.
  std::shared_ptr<cucascade::data_batch> create_gpu_data_batch(
    std::size_t num_rows, ::cuda::stream_ref stream, cudf::type_id type = cudf::type_id::INT64)
  {
    auto gpu_mr    = gpu_space->get_default_allocator();
    auto gpu_table = sirius::create_cudf_table_with_random_data(
      num_rows, {cudf::data_type{type}}, {std::make_pair(0, 1000000)}, stream, gpu_mr);
    stream.sync();

    auto batch = sirius::make_data_batch(
      std::move(gpu_table), *gpu_space, stream, sirius::telemetry::batch_telemetry_info{});
    return batch;
  }
};

//------------------------------------------------------------------------------
// Pipeline context: minimal pipeline shell and stub operator.
//------------------------------------------------------------------------------
struct pipeline_context {
  std::shared_ptr<sirius::pipeline::sirius_pipeline> pipeline;
  std::unique_ptr<stub_operator> stub_source;
  std::unique_ptr<stub_operator> stub_op;
};

struct two_operator_pipeline_context {
  std::shared_ptr<sirius::pipeline::sirius_pipeline> pipeline;
  std::unique_ptr<stub_operator> stub_source;
  std::unique_ptr<stub_operator> first_op;
  std::unique_ptr<stub_operator> second_op;
};

auto two_operator_pipeline(stub_operator& source,
                           sirius::op::sirius_physical_operator& first,
                           sirius::op::sirius_physical_operator& second)
{
  using namespace sirius::pipeline;
  auto pipeline = std::make_shared<sirius_pipeline>(pipeline_build_context{nullptr});
  pipeline->set_pipeline_id(44);
  sirius_pipeline_build_state build;
  build.set_pipeline_source(*pipeline, source);
  build.add_pipeline_operator(*pipeline, first);
  build.add_pipeline_operator(*pipeline, second);
  build.set_pipeline_sink(*pipeline, second, 1);
  std::vector<std::shared_ptr<sirius_pipeline>> pipelines{pipeline};
  assign_operator_ids(pipelines);
  return pipeline;
}

two_operator_pipeline_context create_two_operator_pipeline_context()
{
  two_operator_pipeline_context ctx;
  ctx.stub_source = std::make_unique<stub_operator>();
  ctx.first_op    = std::make_unique<stub_operator>();
  ctx.second_op   = std::make_unique<stub_operator>();
  ctx.pipeline    = two_operator_pipeline(*ctx.stub_source, *ctx.first_op, *ctx.second_op);
  return ctx;
}

pipeline_context create_pipeline_context()
{
  pipeline_context ctx;
  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  ctx.pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(build_ctx);
  ctx.pipeline->set_pipeline_id(42);
  ctx.stub_source = std::make_unique<stub_operator>();
  ctx.stub_op     = std::make_unique<stub_operator>();

  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.set_pipeline_source(*ctx.pipeline, *ctx.stub_source);
  build_state.add_pipeline_operator(*ctx.pipeline, *ctx.stub_op);
  build_state.set_pipeline_sink(*ctx.pipeline, *ctx.stub_op, 1);

  // Number the stubs as the converter does in production; task execution reads operator ids.
  std::vector<std::shared_ptr<sirius::pipeline::sirius_pipeline>> pipelines{ctx.pipeline};
  sirius::pipeline::assign_operator_ids(pipelines);
  return ctx;
}

struct cached_scan_pipeline_context {
  std::shared_ptr<sirius::pipeline::sirius_pipeline> pipeline;
  std::unique_ptr<sirius::op::scan::sirius_gpu_scan_operator> scan_op;
};

cached_scan_pipeline_context create_cached_scan_pipeline_context()
{
  cached_scan_pipeline_context ctx;
  const sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  ctx.pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(build_ctx);
  ctx.pipeline->set_pipeline_id(43);
  ctx.scan_op = std::make_unique<sirius::op::scan::sirius_gpu_scan_operator>(
    duckdb::vector<sirius::logical_type>{}, 0, nullptr, /*contract_id=*/1);

  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.set_pipeline_source(*ctx.pipeline, *ctx.scan_op);
  build_state.add_pipeline_operator(*ctx.pipeline, *ctx.scan_op);
  return ctx;
}

//------------------------------------------------------------------------------
// Helper: create an on_execute lambda that allocates exec_size bytes via the
// reservation-aware MR, passes through input batches, then deallocates.
//------------------------------------------------------------------------------
stub_operator::execute_fn make_allocating_execute_fn(cucascade::memory::memory_space* gpu_space,
                                                     std::size_t exec_size)
{
  return [gpu_space, exec_size](const sirius::op::operator_data& input, ::cuda::stream_ref s) {
    auto* mr =
      gpu_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    REQUIRE(mr != nullptr);
    void* scratch = mr->allocate(s, exec_size, alignof(std::max_align_t));

    auto& pipelineable_input = dynamic_cast<const sirius::op::pipelineable_operator_data&>(input);
    std::vector<std::shared_ptr<cucascade::data_batch>> pass_through;
    pass_through.reserve(pipelineable_input.get_data_batches().size());
    for (auto const& batch : pipelineable_input.get_data_batches()) {
      if (batch) { pass_through.push_back(batch); }
    }
    auto out = std::make_unique<sirius::op::pipelineable_operator_data>(std::move(pass_through));
    s.sync();
    mr->deallocate(s, scratch, exec_size, alignof(std::max_align_t));
    s.sync();
    return out;
  };
}

stub_operator::execute_fn make_passthrough_execute_fn()
{
  return [](const sirius::op::operator_data& input, ::cuda::stream_ref) {
    auto& pipelineable_input = dynamic_cast<const sirius::op::pipelineable_operator_data&>(input);
    std::vector<std::shared_ptr<cucascade::data_batch>> pass_through;
    pass_through.reserve(pipelineable_input.get_data_batches().size());
    for (auto const& batch : pipelineable_input.get_data_batches()) {
      if (batch) { pass_through.push_back(batch); }
    }
    return std::make_unique<sirius::op::pipelineable_operator_data>(std::move(pass_through));
  };
}

//------------------------------------------------------------------------------
// Helper: create an on_sink lambda that allocates exec_size bytes via the
// reservation-aware MR and never deallocates them — models the sink-side
// deferral restoration (materialize_deferred_input) that publish_output runs
// before sink(), which the OOM-reschedule path must also cover.
//------------------------------------------------------------------------------
stub_operator::sink_fn make_allocating_sink_fn(cucascade::memory::memory_space* gpu_space,
                                               std::size_t exec_size)
{
  return [gpu_space, exec_size](const sirius::op::operator_data&, ::cuda::stream_ref s) {
    auto* mr =
      gpu_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    REQUIRE(mr != nullptr);
    void* scratch = mr->allocate(s, exec_size, alignof(std::max_align_t));
    s.sync();
    mr->deallocate(s, scratch, exec_size, alignof(std::max_align_t));
  };
}

/// Drives a fresh task's Task FSM to `reserving`, as task_executor::schedule and
/// gpu_pipeline_executor::manager_loop do, so execute() may legally emit `preparing`.
void advance_to_reserving(sirius::pipeline::sirius_pipeline_itask& task)
{
  auto& fsm = task.telemetry_fsm();
  fsm.queued({.queue = {.target = quent::task_queue::TaskQueueId{quent::nil_uuid()},
                        .data   = {.entries = 1}}});
  fsm.reserving({
    .requested_bytes      = 0,
    .input_basis          = 0,
    .peak_estimate        = 0,
    .bytes_to_materialize = 0,
    .manager_thread =
      {
        .target = quent::task_manager_loop_thread::TaskManagerLoopThreadId{quent::nil_uuid()},
        .data   = {},
      },
  });
}

//------------------------------------------------------------------------------
// Helper: build a gpu_pipeline_task from a data batch and reservation size.
// Pass reservation_size = 0 to skip reservation (for estimation flow).
//------------------------------------------------------------------------------
std::unique_ptr<sirius::pipeline::gpu_pipeline_task> create_pipeline_task(
  pipeline_task_history_fixture& f,
  std::shared_ptr<sirius::pipeline::sirius_pipeline_task_global_state> global_state,
  std::shared_ptr<cucascade::data_batch> batch,
  std::size_t reservation_size,
  int task_id,
  bool exclude_from_history = false)
{
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  batches.push_back(std::move(batch));
  std::unique_ptr<sirius::op::pipelineable_operator_data> op_data;
  if (exclude_from_history) {
    op_data = std::make_unique<excluded_batches_input>(std::move(batches));
  } else {
    op_data = std::make_unique<sirius::op::pipelineable_operator_data>(std::move(batches));
  }

  auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    task_id,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(op_data)),
    std::move(global_state));

  if (reservation_size > 0) {
    auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
    auto reservation = f.manager->request_reservation(
      cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, reservation_size);
    REQUIRE(reservation != nullptr);
    auto* ls =
      dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(task->local_state());
    REQUIRE(ls != nullptr);
    ls->set_reservation(std::move(reservation), info);
  }
  advance_to_reserving(*task);
  return task;
}

std::unique_ptr<sirius::pipeline::gpu_pipeline_task> create_cached_scan_task(
  std::shared_ptr<sirius::pipeline::sirius_pipeline_task_global_state> global_state,
  std::shared_ptr<cucascade::data_batch> batch,
  int task_id,
  bool needs_carrier_conversion            = false,
  std::size_t conversion_destination_bytes = 0)
{
  auto op_data = std::make_unique<sirius::op::scan::scan_operator_input>(std::move(batch));
  op_data->needs_carrier_conversion     = needs_carrier_conversion;
  op_data->conversion_destination_bytes = conversion_destination_bytes;
  return std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    task_id,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(op_data)),
    std::move(global_state));
}

//------------------------------------------------------------------------------
// Late-materialization scaffolding for the restoration-OOM case.
//
// The restoration that runs just before sink() gathers a deferred column out of a
// pinned entry, so exercising its OOM boundary needs a real pin, a real deferral
// pair, and a batch whose WHOLE schema matches the port directive -- schema
// equality is the directive's entire identity check.
//------------------------------------------------------------------------------

/// A GPU-tier pin of one INT32 column, row i holding i, in a single chunk.
struct deferral_test_pin {
  sirius::scan_manager::pinned_entry entry;
  std::shared_ptr<sirius::scan_manager::pinned_entry const> entry_owner;
  std::shared_ptr<sirius::late_mat::pin_entry_handle> handle;

  deferral_test_pin(std::size_t rows, ::cuda::stream_ref stream)
  {
    entry.tier = cucascade::memory::Tier::GPU;
    std::vector<std::int32_t> host(rows);
    std::iota(host.begin(), host.end(), 0);
    for (auto const* name : {"payload_a", "payload_b"}) {
      entry.cache_info.names.emplace_back(name);
      auto col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                           static_cast<cudf::size_type>(rows),
                                           cudf::mask_state::UNALLOCATED,
                                           stream);
      cudaMemcpyAsync(col->mutable_view().data<std::int32_t>(),
                      host.data(),
                      host.size() * sizeof(std::int32_t),
                      cudaMemcpyHostToDevice,
                      stream.get());
      cudaStreamSynchronize(stream.get());
      std::vector<std::shared_ptr<cudf::column>> chunks;
      chunks.push_back(std::shared_ptr<cudf::column>(std::move(col)));
      entry.data_batches_by_column.emplace(name, std::move(chunks));
    }
    entry.num_rows = rows;
    entry_owner    = std::shared_ptr<sirius::scan_manager::pinned_entry const>(
      &entry, [](sirius::scan_manager::pinned_entry const*) {});
    handle = std::make_shared<sirius::late_mat::pin_entry_handle>("deferral_pin", 1);
    handle->set_entry(entry_owner);
  }

  [[nodiscard]] sirius::late_mat::column_origin origin(std::uint32_t pos) const
  {
    sirius::late_mat::column_origin o;
    o.handle     = handle;
    o.column_pos = pos;
    o.generation = handle->generation();
    return o;
  }
};

/// The two deferred columns' ORIGINAL types — what make_defer_pair substitutes
/// away and the port restores back to. The batch that actually rides is
/// [rowid UINT64, placeholder INT8]; see make_riding_batch.
std::vector<cudf::data_type> deferred_schema()
{
  return {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT32}};
}

std::shared_ptr<cucascade::data_batch> make_riding_batch(std::size_t num_rows,
                                                         std::size_t pin_rows,
                                                         cucascade::memory::memory_space* gpu_space,
                                                         ::cuda::stream_ref stream)
{
  std::vector<std::uint64_t> rowids(num_rows);
  for (std::size_t i = 0; i < num_rows; ++i) {
    rowids[i] = static_cast<std::uint64_t>(i % pin_rows);
  }
  auto rowid_col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::UINT64},
                                             static_cast<cudf::size_type>(num_rows),
                                             cudf::mask_state::UNALLOCATED,
                                             stream,
                                             gpu_space->get_default_allocator());
  cudaMemcpyAsync(rowid_col->mutable_view().data<std::uint64_t>(),
                  rowids.data(),
                  rowids.size() * sizeof(std::uint64_t),
                  cudaMemcpyHostToDevice,
                  stream.get());
  auto placeholder = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT8},
                                               static_cast<cudf::size_type>(num_rows),
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               gpu_space->get_default_allocator());
  cudaMemsetAsync(placeholder->mutable_view().data<std::int8_t>(), 0, num_rows, stream.get());
  stream.sync();

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(rowid_col));
  columns.push_back(std::move(placeholder));
  auto table = std::make_unique<cudf::table>(std::move(columns));
  return sirius::make_data_batch(
    std::move(table), *gpu_space, stream, sirius::telemetry::batch_telemetry_info{});
}

}  // namespace

TEST_CASE("materialization peak classifies Simpatico compression by representation type",
          "[gpu_pipeline_task][materialization][compression]")
{
  pipeline_task_history_fixture fixture;
  if (!fixture.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  fake_compressed_representation compressed_smaller{*fixture.host_space, 100, 400};
  fake_compressed_representation compressed_equal{*fixture.host_space, 400, 400};
  fake_compressed_representation compressed_expanded{*fixture.host_space, 600, 400};
  fake_compressed_representation compressed_saturated{
    *fixture.host_space, std::numeric_limits<std::size_t>::max(), 1};
  fake_noncompressed_representation ordinary_smaller{*fixture.host_space, 100, 400};
  fake_noncompressed_representation ordinary_expanded{*fixture.host_space, 600, 400};

  CHECK(sirius::peak_materialization_bytes(&compressed_smaller) == 500);
  CHECK(sirius::peak_materialization_bytes(&compressed_equal) == 800);
  CHECK(sirius::peak_materialization_bytes(&compressed_expanded) == 1000);
  CHECK(sirius::peak_materialization_bytes(&compressed_saturated) ==
        std::numeric_limits<std::size_t>::max());
  CHECK(sirius::peak_materialization_bytes(&ordinary_smaller) == 400);
  CHECK(sirius::peak_materialization_bytes(&ordinary_expanded) == 400);
}

TEST_CASE("pipeline memory history clamps extrapolated estimates",
          "[pipeline_memory_history][history][estimation]")
{
  SECTION("ordinary estimates preserve ratio scaling")
  {
    sirius::pipeline::pipeline_memory_history history;
    history.record({100, 250, 100});

    auto const estimate = history.estimate_peak_memory(200);
    REQUIRE(estimate.has_value());
    CHECK(*estimate == 500);
  }

  SECTION("huge peak ratios saturate at size max")
  {
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    sirius::pipeline::pipeline_memory_history history;
    history.record({1, max_size, 1});

    auto const estimate = history.estimate_peak_memory(max_size);
    REQUIRE(estimate.has_value());
    CHECK(*estimate == max_size);
  }
}

TEST_CASE("gpu pipeline reservation estimates saturate instead of wrapping",
          "[gpu_pipeline_task][history][estimation]")
{
  constexpr auto max_size = std::numeric_limits<std::size_t>::max();

  SECTION("default operator multiplication saturates")
  {
    auto ctx          = create_pipeline_context();
    auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
      ctx.pipeline, sirius::test::make_test_telemetry_context());
    auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
      1,
      std::vector<cucascade::shared_data_repository*>{},
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
        std::make_unique<sized_input>(max_size / 2 + 1)),
      std::move(global_state));

    auto const estimate = task->get_estimated_reservation_size_info(nullptr);
    CHECK_FALSE(estimate.had_history);
    CHECK(estimate.peak_memory_estimate == max_size);
    CHECK(estimate.reservation_size == max_size);
  }

  SECTION("history peak plus materialization saturates")
  {
    pipeline_task_history_fixture fixture;
    if (!fixture.setup()) {
      WARN("Skipping test — no GPU available");
      return;
    }

    constexpr auto large_size = max_size / 2 + 1;
    auto ctx                  = create_pipeline_context();
    auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
      ctx.pipeline, sirius::test::make_test_telemetry_context());
    global_state->get_memory_history().record({large_size, large_size, large_size});
    auto batch = fixture.create_compressed_host_data_batch(1, large_size);
    auto task  = create_pipeline_task(fixture, global_state, std::move(batch), 0, 1);

    auto const estimate = task->get_estimated_reservation_size_info(nullptr);
    CHECK(estimate.had_history);
    CHECK(estimate.peak_memory_estimate == large_size);
    CHECK(estimate.bytes_to_materialize_input == large_size + 1);
    CHECK(estimate.reservation_size == max_size);
  }

  SECTION("reported representation sizes saturate before reservation arithmetic")
  {
    pipeline_task_history_fixture fixture;
    if (!fixture.setup()) {
      WARN("Skipping test — no GPU available");
      return;
    }

    constexpr auto large_size = max_size / 2 + 1;
    fake_compressed_representation compressed_representation{
      *fixture.host_space, max_size / 2, max_size / 2 + 2};
    CHECK(sirius::peak_materialization_bytes(&compressed_representation) == max_size);

    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    batches.push_back(fixture.create_compressed_host_data_batch(large_size, large_size));
    batches.push_back(fixture.create_compressed_host_data_batch(large_size, large_size));
    auto input = std::make_unique<sirius::op::pipelineable_operator_data>(std::move(batches));
    auto local_state =
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input));
    CHECK(local_state->get_estimated_bytes_to_materialize_input(nullptr) == max_size);
    CHECK(local_state->get_task_consumption_basis() == max_size);

    auto ctx          = create_pipeline_context();
    auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
      ctx.pipeline, sirius::test::make_test_telemetry_context());
    auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
      1,
      std::vector<cucascade::shared_data_repository*>{},
      std::move(local_state),
      std::move(global_state));
    CHECK(task->get_input_size() == max_size);
  }
}

TEST_CASE("position reservation follows the frozen reader decision on the target device",
          "[gpu_pipeline_task][history][scan][row_positions]")
{
  namespace scan = sirius::op::scan;
  using namespace sirius::op;
  auto const mode = std::string(GENERATE("pending", "ready", "static", "other_device"));
  CAPTURE(mode);
  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }
  class target_reader_filter final : public sirius_dynamic_filter, public sirius_ast_lowerable {
   public:
    explicit target_reader_filter(int device) : device_(device) {}
    sirius_dynamic_filter_kind kind() const override
    {
      return sirius_dynamic_filter_kind::ZONE_MAP;
    }
    bool is_available_on_device(int device) const noexcept override { return device == device_; }
    cudf::ast::expression const& to_ast(cudf::ast::tree&,
                                        cudf::ast::expression const& column,
                                        int) const override
    {
      return column;
    }

   private:
    int device_;
  };
  auto plan = std::make_shared<scan::scan_plan>();
  plan->data_columns.push_back({0, "x"});
  plan->output_layout.push_back({scan::scan_plan::output_entry::DATA, 0});
  plan->virtual_columns.push_back({1,
                                   "file_row_number",
                                   sirius::logical_type::make(sirius::type_id::BIGINT),
                                   scan::scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER,
                                   1});
  auto split =
    std::make_shared<scan::parquet_split_info>(std::vector<scan::scan_info::fadvise_entry>{});
  split->plan                       = plan;
  split->requires_row_positions     = true;
  split->static_reader_filter_ready = mode == "static";
  split->unfiltered_working_bytes   = 1000;
  split->rg_slices.emplace_back(
    nullptr, "input.parquet", std::vector<cudf::size_type>{}, 1000, 3000, 0, nullptr);
  sirius_dynamic_filter_set filters;
  auto producer = filters.register_producer({0});
  auto publish  = [&] {
    REQUIRE(producer.push_filter(
      0,
      std::make_shared<target_reader_filter>(f.gpu_space->get_device_id() +
                                             (mode == "other_device" ? 1 : 0))));
    producer.finish(sirius_dynamic_filter_set::completion::PUBLISHED);
  };
  if (mode == "ready" || mode == "other_device") publish();
  split->position_filter_snapshot =
    std::make_shared<dynamic_filter_snapshot const>(filters.snapshot());
  if (mode == "pending" || mode == "static")
    publish();  // Later publication cannot change admission.
  auto ctx    = create_cached_scan_pipeline_context();
  auto global = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto input = std::make_unique<scan::scan_operator_input>(
    split, nullptr, 0, std::nullopt, scan::scan_operator_input::prefetch_start::deferred);
  sirius::pipeline::gpu_pipeline_task task(
    1,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input)),
    global);
  bool const uses_positions = mode == "ready" || mode == "static";
  auto cold                 = task.get_estimated_reservation_size_info(f.gpu_space);
  CHECK_FALSE(cold.had_history);
  CHECK(split->preparation_bytes() == 3000);
  CHECK(split->estimated_working_set_bytes_for_device(f.gpu_space->get_device_id()) ==
        (uses_positions ? 3000 : 1000));
  // Compare against the same scan's baseline without a position consumer.
  split->requires_row_positions                           = false;
  split->rg_slices.front().estimated_decode_working_bytes = 1000;
  auto baseline                 = task.get_estimated_reservation_size_info(f.gpu_space);
  split->requires_row_positions = true;
  split->rg_slices.front().estimated_decode_working_bytes = 3000;
  CHECK(cold.reservation_size == baseline.reservation_size + (uses_positions ? 2000 : 0));
  global->get_memory_history().record({1000, 500, 1000});
  auto warm = task.get_estimated_reservation_size_info(f.gpu_space);
  CHECK(warm.had_history);
  CHECK(warm.peak_memory_estimate == (uses_positions ? 3000 : 1000));
  CHECK(warm.reservation_size == warm.peak_memory_estimate + warm.bytes_to_materialize_input);
}

TEST_CASE("cached scan input materialization contributes to task reservations",
          "[gpu_pipeline_task][history][scan]")
{
  constexpr std::size_t kInputNumRows = 1024;

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  rmm::cuda_stream stream;
  auto ctx          = create_cached_scan_pipeline_context();
  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());

  SECTION("HOST-cached input adds its upload size")
  {
    auto batch = f.create_host_data_batch(kInputNumRows, stream);
    std::size_t input_basis;
    std::size_t materialization_bytes;
    {
      auto ro               = batch->to_read_only();
      input_basis           = ro.get_data()->get_size_in_bytes();
      materialization_bytes = ro.get_data()->get_uncompressed_data_size_in_bytes();
      REQUIRE(ro.get_current_tier() == cucascade::memory::Tier::HOST);
    }
    REQUIRE(input_basis > 0);
    REQUIRE(materialization_bytes > 0);

    auto task = create_cached_scan_task(global_state, batch, 1);
    auto info = task->get_estimated_reservation_size_info(nullptr);
    REQUIRE(info.input_basis == input_basis);
    REQUIRE(info.bytes_to_materialize_input == materialization_bytes);
    REQUIRE_FALSE(info.had_history);
    REQUIRE(info.peak_memory_estimate == input_basis);
    REQUIRE(info.reservation_size == input_basis + materialization_bytes);

    global_state->get_memory_history().record({input_basis, input_basis / 2, input_basis});
    auto task_with_history = create_cached_scan_task(global_state, batch, 2);
    auto info_with_history = task_with_history->get_estimated_reservation_size_info(nullptr);
    REQUIRE(info_with_history.had_history);
    REQUIRE(info_with_history.peak_memory_estimate == input_basis / 2);
    REQUIRE(info_with_history.reservation_size == input_basis / 2 + materialization_bytes);
  }

  SECTION("HOST-cached COMPRESSED input accounts for staged payload")
  {
    // A compressed host batch has get_size_in_bytes() < get_uncompressed_data_size_in_bytes().
    // During H2D materialization both the compressed payload and the decompressed output are
    // simultaneously resident on device, so the peak = compressed + uncompressed.
    constexpr std::size_t compressed_bytes   = 1000;
    constexpr std::size_t uncompressed_bytes = 4000;
    auto batch = f.create_compressed_host_data_batch(compressed_bytes, uncompressed_bytes);
    {
      auto ro = batch->to_read_only();
      REQUIRE(ro.get_current_tier() == cucascade::memory::Tier::HOST);
      REQUIRE(ro.get_data()->get_size_in_bytes() == compressed_bytes);
      REQUIRE(ro.get_data()->get_uncompressed_data_size_in_bytes() == uncompressed_bytes);
    }

    auto task = create_cached_scan_task(global_state, batch, 1);
    auto info = task->get_estimated_reservation_size_info(nullptr);
    // input_basis = max(compressed, uncompressed) = uncompressed (scan working set)
    REQUIRE(info.input_basis == uncompressed_bytes);
    // bytes_to_materialize must include the compressed payload staged on device + the output
    REQUIRE(info.bytes_to_materialize_input == compressed_bytes + uncompressed_bytes);
    REQUIRE_FALSE(info.had_history);
    REQUIRE(info.peak_memory_estimate == uncompressed_bytes);
    REQUIRE(info.reservation_size == uncompressed_bytes + compressed_bytes + uncompressed_bytes);
  }

  SECTION("GPU-cached input does not add an upload size")
  {
    auto batch = f.create_gpu_data_batch(kInputNumRows, stream);
    std::size_t input_basis;
    {
      auto ro     = batch->to_read_only();
      input_basis = ro.get_data()->get_size_in_bytes();
      REQUIRE(ro.get_current_tier() == cucascade::memory::Tier::GPU);
    }
    REQUIRE(input_basis > 0);

    auto task = create_cached_scan_task(global_state, std::move(batch), 1);
    auto info = task->get_estimated_reservation_size_info(nullptr);
    REQUIRE(info.input_basis == input_basis);
    REQUIRE(info.bytes_to_materialize_input == 0);
    REQUIRE_FALSE(info.had_history);
    REQUIRE(info.peak_memory_estimate == input_basis);
    REQUIRE(info.reservation_size == input_basis);
  }

  SECTION("history includes an exact carrier-conversion destination")
  {
    auto batch = f.create_gpu_data_batch(kInputNumRows, stream, cudf::type_id::INT32);
    std::size_t input_basis;
    {
      auto ro     = batch->to_read_only();
      input_basis = ro.get_data()->get_size_in_bytes();
      REQUIRE(ro.get_current_tier() == cucascade::memory::Tier::GPU);
    }
    REQUIRE(input_basis > 0);
    auto const destination_bytes = kInputNumRows * sizeof(int64_t);
    REQUIRE(destination_bytes > input_basis);

    global_state->get_memory_history().record({input_basis, input_basis / 2, input_basis});
    auto task = create_cached_scan_task(global_state, std::move(batch), 1, true, destination_bytes);
    auto info = task->get_estimated_reservation_size_info(nullptr);
    REQUIRE(info.input_basis == input_basis);
    REQUIRE(info.bytes_to_materialize_input == 0);
    REQUIRE(info.had_history);
    REQUIRE(info.peak_memory_estimate == input_basis + destination_bytes);
    REQUIRE(info.reservation_size == input_basis + destination_bytes);
  }

  SECTION("history uses the conservative carrier-conversion bound when destination is unknown")
  {
    auto batch = f.create_gpu_data_batch(kInputNumRows, stream);
    std::size_t input_basis;
    {
      auto ro     = batch->to_read_only();
      input_basis = ro.get_data()->get_size_in_bytes();
      REQUIRE(ro.get_current_tier() == cucascade::memory::Tier::GPU);
    }
    REQUIRE(input_basis > 0);

    global_state->get_memory_history().record({input_basis, input_basis / 2, input_basis});
    auto task = create_cached_scan_task(global_state, std::move(batch), 1, true, 0);
    auto info = task->get_estimated_reservation_size_info(nullptr);
    auto const conversion_floor = input_basis + input_basis * 8;
    REQUIRE(info.input_basis == input_basis);
    REQUIRE(info.bytes_to_materialize_input == 0);
    REQUIRE(info.had_history);
    REQUIRE(info.peak_memory_estimate == conversion_floor);
    REQUIRE(info.reservation_size == conversion_floor);
  }
}

TEST_CASE("scan working set is a lower bound for history-based reservations",
          "[gpu_pipeline_task][history][scan]")
{
  auto ctx          = create_pipeline_context();
  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  global_state->get_memory_history().record({100, 200, 100});

  auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    1,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
      std::make_unique<scan_sizing_input>()),
    std::move(global_state));

  // nullptr target space: scan inputs are not pipelineable, so no materialization is counted
  // regardless; this test sizes from history + scan working set only.
  auto const estimate = task->get_estimated_reservation_size_info(nullptr);
  CHECK(estimate.had_history);
  CHECK(estimate.peak_memory_estimate == 500);
  CHECK(estimate.reservation_size == 500);
}

// ---------------------------------------------------------------------------
// Test: OOM during lock_or_prepare_batch records to pipeline memory history.
//
// Memory layout:
//   GPU capacity  = 500 MB
//   Reservation   = 50 MB
//   Pre-alloc     = 400 MB (leaves ~100 MB free GPU)
//   Input data    = ~300 MB host_data_representation (will exceed its reservation and the
//   remaining free GPU memory)
//
// When execute() tries to convert the host data to GPU via lock_or_prepare_batch,
// the 300 MB allocation exceeds the remaining ~100 MB -> rmm::out_of_memory.
//
// The OOM catch handler records to memory history with bytes_to_materialize_input subtracted
// from the observed peak (consistent with the success and compute-OOM record paths, so
// materialization overhead never inflates operator peaks). Prepare's allocations here are
// entirely input materialization (~300 MB == bytes_to_materialize_input), so the recorded
// operator peak is 0 — a record still exists, and the estimator re-adds materialization cost
// separately on top of the history-based estimate.
// ---------------------------------------------------------------------------

TEST_CASE(
  "gpu_pipeline_task execute OOM in lock_or_prepare_batch records to pipeline memory history",
  "[gpu_pipeline_task][history]")
{
  constexpr std::size_t kReservationSize   = 50ULL * 1024 * 1024;   // 50 MB
  constexpr std::size_t kPreAllocationSize = 400ULL * 1024 * 1024;  // 400 MB
  constexpr std::size_t kInputDataSize     = 300ULL * 1024 * 1024;  // 300 MB
  constexpr std::size_t kInputNumRows      = kInputDataSize / sizeof(int64_t);

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  rmm::cuda_stream stream, stream_data_init;

  auto input_batch = f.create_host_data_batch(kInputNumRows, stream_data_init);

  // Pre-allocate almost the full device budget so input materialization must overflow.
  auto pressure_reservation = f.manager->request_reservation(
    cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, kPreAllocationSize);
  REQUIRE(pressure_reservation != nullptr);

  auto* pressure_allocator =
    pressure_reservation
      ->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  REQUIRE(pressure_allocator != nullptr);

  pressure_allocator->attach_reservation_to_tracker(
    stream, std::move(pressure_reservation), nullptr, nullptr);
  void* pressure_alloc =
    pressure_allocator->allocate(stream, kPreAllocationSize, alignof(std::max_align_t));

  stream.synchronize();
  pressure_allocator->reset_stream_reservation(stream);

  // Build pipeline with a no-op operator so any failure comes from input materialization.
  auto ctx                = create_pipeline_context();
  ctx.stub_op->on_execute = make_passthrough_execute_fn();
  auto global_state       = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());

  auto task =
    create_pipeline_task(f, global_state, std::move(input_batch), kReservationSize, /*task_id=*/1);

  REQUIRE_THROWS_AS(task->execute(stream), sirius::pipeline::oom_reschedule_exception);

  // Verify: one record exists, and its peak excludes materialization bytes. Prepare's
  // allocations were entirely input materialization, so the recorded operator peak is 0
  // (the estimator adds bytes_to_materialize_input back on top of the history estimate).
  REQUIRE(global_state->get_memory_history().size() == 1);
  auto estimate = global_state->get_memory_history().estimate_peak_memory(kInputDataSize);
  REQUIRE(estimate.has_value());
  REQUIRE(*estimate == 0);

  // Cleanup: release the pressure allocation
  pressure_allocator->deallocate(
    stream, pressure_alloc, kPreAllocationSize, alignof(std::max_align_t));
  pressure_allocator->reset_stream_reservation(stream);
}

// ---------------------------------------------------------------------------
// Test: an input whose port opted out of GPU materialization runs through the task where it is.
//
// The task's bookkeeping around execute() (the per-operator data log, the output schema check)
// must not assume a GPU table.
// ---------------------------------------------------------------------------

TEST_CASE("gpu_pipeline_task runs an operator over a host batch left in its tier",
          "[gpu_pipeline_task][history][residency_policy_e2e]")
{
  constexpr std::size_t kNumRows = 1000;

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }
  rmm::cuda_stream stream, stream_data_init;
  auto input_batch = f.create_host_data_batch(kNumRows, stream_data_init);
  // Output checks take a read lock while the task still holds the input lock.
  auto output_batch = f.create_host_data_batch(kNumRows, stream_data_init);

  for (bool emit_host_output : {false, true}) {
    INFO("operator emits a host batch: " << emit_host_output);
    auto ctx = create_pipeline_context();
    std::optional<std::size_t> rows_seen;
    ctx.stub_op->on_execute = [&](const sirius::op::operator_data& input, ::cuda::stream_ref) {
      auto& pipelineable = dynamic_cast<const sirius::op::pipelineable_operator_data&>(input);
      std::vector<cucascade::read_only_data_batch> transient;
      auto const batches = pipelineable.read_only_batch_view(transient);
      REQUIRE(batches.size() == 1);
      CHECK(batches[0].get_current_tier() == cucascade::memory::Tier::HOST);
      rows_seen = sirius::representation_num_rows(batches[0].get_data());
      std::vector<std::shared_ptr<cucascade::data_batch>> output;
      if (emit_host_output) { output.push_back(output_batch); }
      return std::make_unique<sirius::op::pipelineable_operator_data>(std::move(output));
    };
    auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
      ctx.pipeline, sirius::test::make_test_telemetry_context());

    auto op_data = std::make_unique<sirius::op::pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{input_batch});
    op_data->set_materialize_on_gpu(false);
    auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
      /*task_id=*/1,
      std::vector<cucascade::shared_data_repository*>{},
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(op_data)),
      global_state);
    auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
    auto reservation = f.manager->request_reservation(
      cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, 1ULL << 20);
    REQUIRE(reservation != nullptr);
    auto* ls =
      dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(task->local_state());
    REQUIRE(ls != nullptr);
    ls->set_reservation(std::move(reservation), info);
    advance_to_reserving(*task);

    REQUIRE_NOTHROW(task->execute(stream));
    CHECK(rows_seen == std::optional<std::size_t>{kNumRows});
    task.reset();
    CHECK(input_batch->to_read_only().get_current_tier() == cucascade::memory::Tier::HOST);
  }
}

namespace {
void reserve_exchange_task(pipeline_task_history_fixture& f, auto& task)
{
  auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
  auto reservation = f.manager->request_reservation(
    cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, 1ULL << 20);
  REQUIRE(reservation != nullptr);
  auto* local =
    dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(task->local_state());
  REQUIRE(local != nullptr);
  local->set_reservation(std::move(reservation), info);
  advance_to_reserving(*task);
}

struct seal_pressure {
  // Consume the rest of the task reservation and hold all unreserved
  // capacity after the producer has returned a valid borrowed output.
  std::optional<rmm::device_buffer> used;
  std::unique_ptr<cucascade::memory::reservation> pressure;
  void exhaust(pipeline_task_history_fixture& f, ::cuda::stream_ref s)
  {
    auto* mr =
      f.gpu_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    auto remaining = mr->get_available_memory(s) - mr->get_available_memory();
    if (remaining) used.emplace(remaining, s, f.gpu_space->get_default_allocator());
    pressure = f.gpu_space->make_reservation_or_null(mr->get_available_memory());
    REQUIRE(pressure);
    REQUIRE(mr->get_available_memory(s) == 0);
  }
  void release()
  {
    pressure.reset();
    used.reset();
  }
};

template <class Producer>
struct observed_producer : Producer {
  using Producer::Producer;
  int completed{};
  std::function<void(::cuda::stream_ref)> after;
  std::unique_ptr<sirius::op::operator_data> execute(sirius::op::operator_data const& input,
                                                     ::cuda::stream_ref s) override
  {
    auto result = Producer::execute(input, s);
    if (++completed == 1 && after) {
      // At the failure boundary both payloads exist. A prepared source
      // and its borrowed view must still share exactly one reader.
      using data         = sirius::op::pipelineable_operator_data;
      auto const& source = dynamic_cast<data const&>(input).get_data_batches().at(0);
      CHECK(source->get_read_only_count() == 1);
      dynamic_cast<data const&>(*result).for_each_reader([](auto const& ro) {
        CHECK_FALSE(
          ro.get_data()->template cast<cucascade::gpu_table_representation>().owns_table());
      });
      after(s);
    }
    return result;
  }
};

enum class projection { opaque_view, duplicate, mixed, evaluated };

auto make_projection_expressions(projection shape, sirius::logical_type const& type)
{
  duckdb::vector<std::unique_ptr<sirius::ast::node>> exprs;
  for (int i = 0; i < 2; ++i) {
    if (shape == projection::evaluated || (shape == projection::mixed && i == 1))
      exprs.push_back(std::make_unique<sirius::ast::node>(
        sirius::ast::constant{sirius::value{std::int64_t{42}}, type}));
    else
      exprs.push_back(std::make_unique<sirius::ast::node>(sirius::ast::reference{0, type}));
  }
  return exprs;
}

// Fail after real device routing, while the input is still alive and
// before any worker can see a batch. Retry publishes via the real sink.
struct retry_sink final : sirius::op::sirius_physical_exchange_sink {
  using sirius_physical_exchange_sink::sirius_physical_exchange_sink;
  unsigned routes{}, publications{}, finalizations{};
  sirius::exchange::worker_t targets{};
  bool borrowed{}, fail_route{};
  std::unique_ptr<sirius::op::operator_data> execute(sirius::op::operator_data const& input,
                                                     ::cuda::stream_ref s) override
  {
    auto const& data = dynamic_cast<sirius::op::pipelineable_operator_data const&>(input);
    if (data.get_position() != 17) throw std::logic_error("retry lost position");
    data.for_each_reader([&](cucascade::read_only_data_batch const& reader) {
      if (reader.get_data()->cast<cucascade::gpu_table_representation>().owns_table() == borrowed)
        throw std::logic_error("unexpected projection ownership");
    });
    auto routed = sirius_physical_exchange_sink::execute(input, s);
    if (dynamic_cast<sirius::op::routed_operator_data const&>(*routed).destinations().size() !=
        targets)
      throw std::logic_error("missing destination before publication");
    if (++routes == 1 && fail_route) throw rmm::out_of_memory("injected after routing");
    return routed;
  }
  void sink(sirius::op::operator_data const& output, ::cuda::stream_ref s) override
  {
    auto pos = dynamic_cast<sirius::op::routed_operator_data const&>(output).get_position();
    if (pos != (spec().ordered ? std::optional<std::size_t>{17} : std::nullopt))
      throw std::logic_error("unexpected routed position");
    ++publications;
    sirius_physical_exchange_sink::sink(output, s);
  }
  void on_finalize_operator() override
  {
    ++finalizations;
    sirius_physical_exchange_sink::on_finalize_operator();
  }
};

using worker_rows = std::vector<std::vector<std::int64_t>>;

worker_rows expected_partitions(pipeline_task_history_fixture& f,
                                cucascade::data_batch const& batch,
                                std::vector<std::int64_t> const& rows,
                                sirius::op::exchange_spec const& spec,
                                sirius::exchange::worker_t world,
                                ::cuda::stream_ref stream)
{
  // Compute membership independently of the sink's partition and gather.
  worker_rows expected(world);
  if (world > 1 && spec.routing == sirius::op::exchange_spec::mode::hash) {
    auto ro     = batch.to_read_only();
    auto hashes = cudf::hashing::murmurhash3_x86_32(sirius::get_cudf_table_view(ro),
                                                    spec.hash_seed,
                                                    stream,
                                                    f.gpu_space->get_default_allocator());
    auto hash =
      sirius::test::operator_utils::copy_column_to_host<std::uint32_t>(hashes->view(), stream);
    REQUIRE(hash.size() == rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i)
      expected[hash[i] % world].push_back(rows[i]);
    for (auto& partition : expected) {
      REQUIRE_FALSE(partition.empty());
      std::sort(partition.begin(), partition.end());
    }
  } else
    expected.assign(world, rows);
  return expected;
}

void verify_worker_delivery(
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_source>> const& receivers,
  worker_rows const& expected,
  projection shape,
  sirius::op::exchange_spec::mode routing,
  ::cuda::stream_ref stream)
{
  auto const world = receivers.size();
  REQUIRE(expected.size() == world);
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (std::size_t rank = 0; rank < world; ++rank) {
    CAPTURE(rank);
    auto& receiver      = *receivers[rank];
    unsigned deliveries = 0;
    // all_ports_empty requires EOS from sender 0 as well as an empty inbox.
    while (!receiver.all_ports_empty()) {
      auto received = receiver.get_next_task_input_data();
      if (!received) {
        if (world == 1) FAIL("local delivery and EOS must be synchronous");
        if (std::chrono::steady_clock::now() >= deadline) FAIL("missing delivery or EOS");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      ++deliveries;
      REQUIRE(deliveries == 1);
      auto const& delivered =
        dynamic_cast<sirius::op::pipelineable_operator_data const&>(*received).get_data_batches();
      REQUIRE(delivered.size() == 1);
      auto ro = delivered.front()->to_read_only();
      REQUIRE(ro.get_data()->cast<cucascade::gpu_table_representation>().owns_table());
      if (auto writer = ro.get_writer_event()) REQUIRE(cudaEventSynchronize(writer) == cudaSuccess);
      auto table = sirius::get_cudf_table_view(ro);
      REQUIRE(table.num_columns() == 2);
      auto const& keys = expected[rank];
      REQUIRE(table.num_rows() == keys.size());
      for (int i = 0; i < 2; ++i) {
        bool const evaluated =
          shape == projection::evaluated || (shape == projection::mixed && i == 1);
        auto values =
          sirius::test::operator_utils::copy_column_to_host<std::int64_t>(table.column(i), stream);
        if (world > 1 && routing == sirius::op::exchange_spec::mode::hash)
          std::sort(values.begin(), values.end());
        CHECK(values == (evaluated ? std::vector<std::int64_t>(keys.size(), 42) : keys));
      }
    }
    CHECK(deliveries == 1);
  }
}

void check_projection_retry(projection shape,
                            sirius::op::exchange_spec::mode routing,
                            sirius::exchange::worker_t world,
                            bool seal_oom = false)
{
  using namespace sirius::op;
  pipeline_task_history_fixture f;
  REQUIRE(f.setup(1.0));
  // prepare_for_processing can rebind an input to the retry stream. Like
  // the executor pool, both streams must outlive every alias of that input.
  rmm::cuda_stream stream, other;
  using namespace sirius::test::exchange_utils;
  using mode = exchange_spec::mode;
  CAPTURE(world, shape, routing, seal_oom);
  bool const replay = shape == projection::duplicate;
  std::vector<std::int64_t> const rows{7, 3, 9, 1};
  auto batch   = sirius::test::make_handoff_batch(*f.gpu_space, rows, stream);
  auto backing = sirius::test::make_handoff_batch(*f.gpu_space, rows, stream);
  stream.synchronize();
  auto type = sirius::logical_type::make(sirius::type_id::BIGINT);
  duckdb::vector<sirius::logical_type> types{type, type};
  auto exprs = make_projection_expressions(shape, type);
  seal_pressure pressure;
  auto exhaust = [&](::cuda::stream_ref s) { pressure.exhaust(f, s); };
  observed_producer<sirius_physical_projection> project(types, std::move(exprs), rows.size());
  if (seal_oom) project.after = exhaust;
  if (shape != projection::opaque_view) CHECK(project.is_reference_only() == replay);
  // Keep a type-erased owner sentinel for the case where replay is unsafe.
  stub_operator source, opaque;
  std::atomic<bool> illegal{};
  int opaque_calls  = 0;
  opaque.on_execute = [&](auto const&, ::cuda::stream_ref current) {
    ++opaque_calls;
    auto view =
      sirius::test::make_thread_bound_view_batch(backing, *f.gpu_space, current, illegal, true);
    if (seal_oom && opaque_calls == 1) exhaust(current);
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{std::move(view)}, 17);
  };
  exchange_spec spec{.routing = routing};
  spec.ordered = routing == mode::gather;
  if (routing == mode::hash) spec.key_columns = {0};
  auto expected = expected_partitions(f, *batch, rows, spec, world, stream);
  loopback_workers cluster(world, *f.gpu_space, f.host_space);
  std::vector<std::unique_ptr<sirius_physical_exchange_source>> receivers;
  for (auto& worker : cluster.all) {
    receivers.push_back(std::make_unique<sirius_physical_exchange_source>(
      types, 0, worker.service, 32, std::set<worker_t>{0}, spec.ordered));
  }
  retry_sink sink(types, rows.size(), cluster.all.front().service, 32, spec);
  sink.targets    = world;
  sink.borrowed   = replay;
  sink.fail_route = !seal_oom;
  sirius_physical_operator& first =
    shape == projection::opaque_view ? static_cast<sirius_physical_operator&>(opaque) : project;
  auto pipeline = two_operator_pipeline(source, first, sink);
  auto global   = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    pipeline, sirius::test::make_test_telemetry_context());
  using task_state = sirius::pipeline::gpu_pipeline_task_local_state;
  auto initial     = std::make_unique<pipelineable_operator_data>(
    std::vector<std::shared_ptr<cucascade::data_batch>>{batch}, 17);
  initial->set_whole_row_groups(shape != projection::opaque_view);
  auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    1,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<task_state>(std::move(initial), 0),
    global);
  reserve_exchange_task(f, task);
  if (!seal_oom && shape == projection::opaque_view && routing == mode::gather &&
      GENERATE(false, true)) {
    // Intermediate output bypasses prepare_for_processing. Telemetry must
    // let the real sink report an invalid handle before it routes anything.
    opaque.on_execute = [&](auto const&, ::cuda::stream_ref) {
      return std::make_unique<pipelineable_operator_data>(
        std::vector<std::shared_ptr<cucascade::data_batch>>{backing, nullptr}, 17);
    };
    REQUIRE_THROWS_AS(task->execute(stream), sirius::internal_exception);
    CHECK(sink.routes == 0);
    CHECK(sink.publications == 0);
    return;
  }
  if (seal_oom && shape == projection::opaque_view) {
    // This producer has already committed its state. Its borrowed output
    // cannot be made into a checkpoint, so rescheduling would repeat the claim.
    REQUIRE_THROWS_WITH(
      task->execute(stream),
      Catch::Matchers::ContainsSubstring("Cannot retry Exchange materialization"));
    CHECK(opaque_calls == 1);
    CHECK(sink.routes == 0);
    CHECK(sink.publications == 0);
    CHECK_FALSE(receivers.front()->get_next_task_input_data());
    CHECK(backing->get_read_only_count() == 0);
    CHECK_FALSE(illegal.load());
    return;
  }
  std::unique_ptr<operator_data> saved;
  std::size_t resume = 99;
  try {
    task->execute(stream);
  } catch (sirius::pipeline::oom_reschedule_exception& error) {
    resume = error.get_resume_operator_index();
    saved  = error.release_intermediate_data();
  }
  REQUIRE(saved);
  pressure.release();
  REQUIRE(resume == (replay || seal_oom ? 0 : 1));
  REQUIRE(sink.routes == (seal_oom ? 0 : 1));
  REQUIRE(project.completed + opaque_calls == 1);
  auto& input = dynamic_cast<pipelineable_operator_data&>(*saved);
  CHECK(input.get_position() == 17);
  CHECK(input.whole_row_groups() == (shape != projection::opaque_view));
  REQUIRE(input.get_data_batches().size() == 1);
  CHECK((input.get_data_batches().front() == batch) == (replay || seal_oom));
  input.remove_read_only_lock();
  CHECK(input.get_data_batches()
          .front()
          ->to_read_only()
          .get_data()
          ->cast<cucascade::gpu_table_representation>()
          .owns_table());
  REQUIRE(backing->get_read_only_count() == 0);
  REQUIRE_FALSE(illegal.load());
  REQUIRE(sink.publications == 0);
  REQUIRE(batch->get_read_only_count() == 0);
  REQUIRE(sink.finalizations == 0);
  for (auto& receiver : receivers) {
    REQUIRE_FALSE(receiver->get_next_task_input_data());
    REQUIRE_FALSE(receiver->all_ports_empty());
  }
  // Match gpu_pipeline_executor: register the retry before retiring the
  // original task, otherwise the last task closes the sink prematurely.
  auto retry_state              = std::make_unique<task_state>(std::move(saved), resume);
  retry_state->retry_count      = 1;
  retry_state->original_task_id = task->get_task_id();
  auto retry                    = task->create_rescheduled_task(2, std::move(retry_state));
  task.reset();
  REQUIRE_FALSE(sink.finalized.load());
  reserve_exchange_task(f, retry);
  std::async(std::launch::async, [&] {
    rmm::cuda_set_device_raii device{rmm::cuda_device_id{f.gpu_space->get_device_id()}};
    retry->execute(other);
  }).get();
  CHECK(project.completed + opaque_calls == (replay || seal_oom ? 2 : 1));
  CHECK(sink.routes == (seal_oom ? 1 : 2));
  CHECK(sink.publications == 1);
  CHECK(batch->get_read_only_count() == 0);
  retry.reset();
  REQUIRE_FALSE(pipeline->finalize_error());
  REQUIRE(sink.finalized.load());
  REQUIRE(sink.finalizations == 1);
  verify_worker_delivery(receivers, expected, shape, routing, stream);
  CHECK(backing->get_read_only_count() == 0);
  CHECK_FALSE(illegal.load());
}

}  // namespace

TEST_CASE("Exchange keeps copy destinations and view readers on unconfirmed GPU completion",
          "[gpu_pipeline_task][unsafe_completion][exchange_producer][exchange]")
{
  using namespace sirius::op;
  auto const fail_second_copy = GENERATE(false, true);
  pipeline_task_history_fixture f;
  REQUIRE(f.setup(1.0));
  rmm::cuda_stream stream;
  auto ctx            = create_two_operator_pipeline_context();
  ctx.second_op->type = SiriusPhysicalOperatorType::EXCHANGE_SINK;
  auto global         = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto first  = f.create_gpu_data_batch(8, stream);
  auto second = f.create_gpu_data_batch(1U << 18, stream);
  auto task   = create_pipeline_task(f, global, f.create_gpu_data_batch(8, stream), 1U << 20, 1);
  auto* mr =
    f.gpu_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  std::unique_ptr<cucascade::memory::reservation> pressure;
  std::atomic<bool> illegal{};
  std::weak_ptr<cucascade::data_batch> view;
  ctx.first_op->on_execute = [&](auto const&, ::cuda::stream_ref s) {
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    for (auto const& batch : {first, second}) {
      batches.push_back(
        sirius::test::make_thread_bound_view_batch(batch, *f.gpu_space, s, illegal));
    }
    view = batches.front();
    if (fail_second_copy) {
      // The 1 MiB task reservation fits the first copy but not the 2 MiB second copy.
      pressure = f.gpu_space->make_reservation_or_null(mr->get_available_memory());
      REQUIRE(pressure);
    }
    return std::make_unique<pipelineable_operator_data>(std::move(batches));
  };
  using enum sirius::gpu_completion_point;
  sirius::gpu_completion_test_hooks hooks;
  std::vector<std::unique_ptr<void, void (*)(void*)>> owners;
  hooks.retain = [&](void* owner, void (*destroy)(void*)) { owners.emplace_back(owner, destroy); };
  hooks.fail   = [&](auto point) { return point == (fail_second_copy ? failure : execute); };
  REQUIRE_THROWS_AS(task->execute(stream), sirius::unjoined_gpu_work);
  REQUIRE(hooks.joined);
  REQUIRE_FALSE(view.expired());
  CHECK(view.lock()->get_read_only_count() == 1);
  CHECK(mr->get_allocated_bytes(stream) > 0);
  CHECK(first->get_read_only_count() == 1);
  CHECK(second->get_read_only_count() == 1);
  // The real wait succeeded before injection. Reclaim on the original reader thread.
  owners.clear();
  CHECK(view.expired());
  CHECK_FALSE(illegal.load());
  CHECK(first->get_read_only_count() == 0);
  CHECK(second->get_read_only_count() == 0);
  mr->reset_stream_reservation(stream);
}

namespace {
// Build in the planner's order. is_ready() derives the real source, which
// differs from the first operator run by a resumed task.
void check_exchange_input(pipeline_task_history_fixture& f,
                          sirius::op::sirius_physical_operator& producer,
                          std::shared_ptr<cucascade::data_batch> incoming,
                          std::vector<std::vector<std::int64_t>> const& expected,
                          unsigned start,
                          seal_pressure* failure = nullptr)
{
  using namespace sirius::op;
  using namespace sirius::pipeline;
  using namespace sirius::test::exchange_utils;
  rmm::cuda_stream stream, other;
  // Preparation can rebind the batch to either stream. Release it before both.
  auto batch = std::move(incoming);
  stub_operator preceding;
  loopback_workers cluster(1, *f.gpu_space, f.host_space);
  auto service = cluster.all.front().service;
  sirius_physical_exchange_source receiver(producer.get_types(), 0, service, 32, {0}, false);
  sirius_physical_exchange_sink sink(producer.get_types(),
                                     expected.front().size(),
                                     service,
                                     32,
                                     exchange_spec{.routing = exchange_spec::mode::gather});
  auto pipeline = std::make_shared<sirius_pipeline>(pipeline_build_context{nullptr});
  pipeline->set_pipeline_id(44);
  sirius_pipeline_build_state build;
  build.add_pipeline_operator(*pipeline, sink);
  build.add_pipeline_operator(*pipeline, producer);
  if (start) build.add_pipeline_operator(*pipeline, preceding);
  pipeline->is_ready();
  std::vector<std::shared_ptr<sirius_pipeline>> pipelines{pipeline};
  assign_operator_ids(pipelines);
  REQUIRE(&pipeline->get_operators().at(start).get() == &producer);
  REQUIRE(pipeline->get_source().get() == (start ? &preceding : &producer));

  auto global = std::make_shared<sirius_pipeline_task_global_state>(
    pipeline, sirius::test::make_test_telemetry_context());
  auto input         = std::make_unique<pipelineable_operator_data>(std::vector{batch}, 17);
  auto local         = std::make_unique<gpu_pipeline_task_local_state>(std::move(input), start);
  local->retry_count = start;
  auto task          = std::make_unique<gpu_pipeline_task>(
    1, std::vector<cucascade::shared_data_repository*>{}, std::move(local), global);
  reserve_exchange_task(f, task);
  REQUIRE_FALSE(receiver.get_next_task_input_data());
  if (failure) {
    std::unique_ptr<operator_data> saved;
    try {
      task->execute(stream);
    } catch (oom_reschedule_exception& e) {
      CHECK(e.get_resume_operator_index() == start);
      saved = e.release_intermediate_data();
    }
    REQUIRE(saved);
    failure->release();
    auto& original = dynamic_cast<pipelineable_operator_data&>(*saved);
    REQUIRE(original.get_data_batches().front() == batch);
    CHECK(original.get_position() == 17);
    original.remove_read_only_lock();
    REQUIRE(batch->get_read_only_count() == 0);
    REQUIRE_FALSE(receiver.get_next_task_input_data());
    REQUIRE_FALSE(receiver.all_ports_empty());
    auto next         = std::make_unique<gpu_pipeline_task_local_state>(std::move(saved), start);
    next->retry_count = 1;
    next->original_task_id = task->get_task_id();
    auto retry             = task->create_rescheduled_task(2, std::move(next));
    task.reset();
    reserve_exchange_task(f, retry);
    std::async(std::launch::async, [&] {
      rmm::cuda_set_device_raii device{rmm::cuda_device_id{f.gpu_space->get_device_id()}};
      retry->execute(other);
    }).get();
  } else {
    task->execute(stream);
    task.reset();
  }
  CHECK_FALSE(pipeline->finalize_error());
  CHECK(batch->get_read_only_count() == 0);
  auto received = receiver.get_next_task_input_data();
  REQUIRE(received);
  auto const& delivered =
    dynamic_cast<pipelineable_operator_data const&>(*received).get_data_batches();
  REQUIRE(delivered.size() == 1);
  auto ro = delivered.front()->to_read_only();
  CHECK(ro.get_data()->cast<cucascade::gpu_table_representation>().owns_table());
  auto view = sirius::get_cudf_table_view(ro);
  REQUIRE(view.num_columns() == expected.size());
  REQUIRE(view.num_rows() == expected.front().size());
  for (int i = 0; i < view.num_columns(); ++i) {
    CHECK(sirius::test::operator_utils::copy_column_to_host<int64_t>(view.column(i)) ==
          expected[i]);
  }
  CHECK(receiver.all_ports_empty());
  CHECK_FALSE(receiver.get_next_task_input_data());
}
}  // namespace

TEST_CASE("Exchange seals passthrough aliases at the source and after resuming",
          "[exchange][gpu_pipeline_task][reader_retry]")
{
  auto const start = GENERATE(0u, 1u);
  CAPTURE(start);
  pipeline_task_history_fixture f;
  REQUIRE(f.setup());
  rmm::cuda_stream stream;
  std::vector<std::int64_t> rows{7, 3, 9, 1};
  auto batch = sirius::test::make_handoff_batch(*f.gpu_space, rows, stream);
  stream.synchronize();
  sirius::op::scan::sirius_physical_dynamic_filter filter(
    {sirius::logical_type::make(sirius::type_id::BIGINT)}, rows.size(), nullptr);
  check_exchange_input(f, filter, std::move(batch), {rows}, start);
}

TEST_CASE("Resumed seal uses the live input lock until its borrowed alias is copied",
          "[exchange][gpu_pipeline_task][reader_retry][seal_alias]")
{
  using namespace sirius::op;
  // This callback runs inside seal, before its temporary readers are
  // destroyed. Checking only the delivered batch would miss a second lock.
  struct alias_output : pipelineable_operator_data {
    unsigned& observed;
    alias_output(pipelineable_operator_data const& input, unsigned& calls)
      : pipelineable_operator_data(input.get_data_batches(), input.get_position()), observed(calls)
    {
    }
    std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
      std::vector<std::shared_ptr<cucascade::data_batch>> batches) const override
    {
      ++observed;
      CHECK(get_data_batches().front()->get_read_only_count() == 1);
      return pipelineable_operator_data::with_batches_preserving_rows(std::move(batches));
    }
  };
  pipeline_task_history_fixture f;
  REQUIRE(f.setup());
  rmm::cuda_stream stream;
  std::vector<std::int64_t> rows{7, 3, 9, 1};
  auto batch = sirius::test::make_handoff_batch(*f.gpu_space, rows, stream);
  std::atomic<bool> illegal{};
  auto view = sirius::test::make_thread_bound_view_batch(batch, *f.gpu_space, stream, illegal);
  stream.synchronize();
  stub_operator passthrough;
  passthrough.types = {sirius::logical_type::make(sirius::type_id::BIGINT)};
  unsigned calls{};
  passthrough.on_execute = [&calls](auto const& input, ::cuda::stream_ref) {
    auto const& data = dynamic_cast<pipelineable_operator_data const&>(input);
    return std::make_unique<alias_output>(data, calls);
  };
  check_exchange_input(f, passthrough, std::move(view), {rows}, 1);
  CHECK(calls == 1);
  CHECK_FALSE(illegal.load());
  CHECK(batch->get_read_only_count() == 0);
}

TEST_CASE("Scan and Window retry seal OOM from the same task input",
          "[exchange][gpu_pipeline_task][reader_retry][seal_retry]")
{
  using namespace sirius::op;
  pipeline_task_history_fixture f;
  REQUIRE(f.setup(1.0));
  rmm::cuda_stream stream;
  std::vector<std::int64_t> rows{7, 3, 9, 1};
  auto type   = sirius::logical_type::make(sirius::type_id::BIGINT);
  auto verify = [&](auto& producer, auto batch, std::vector<std::vector<std::int64_t>> expected) {
    seal_pressure pressure;
    producer.after = [&](::cuda::stream_ref s) { pressure.exhaust(f, s); };
    check_exchange_input(f, producer, std::move(batch), expected, 0, &pressure);
    producer.after = {};
    CHECK(producer.completed == 2);
  };
  SECTION("scan drops a filter-only column")
  {
    duckdb::TableFunction fn("test_scan", {}, nullptr, nullptr);
    observed_producer<sirius_physical_table_scan> scan_op(
      {type},
      duckdb::BoundTableFunction(fn),
      nullptr,
      {type, type},
      {duckdb::ColumnIndex(0), duckdb::ColumnIndex(1)},
      {0, 1},
      {"key", "unused"},
      nullptr,
      rows.size(),
      duckdb::ExtraOperatorInfo(),
      {},
      {},
      1);
    auto batch = sirius::test::operator_utils::make_two_column_batch<int64_t, int64_t>(
      *f.gpu_space, rows, {70, 30, 90, 10}, cudf::type_id::INT64);
    verify(scan_op, std::move(batch), {rows});
  }
  SECTION("window recomputes row numbers without claiming a new partition")
  {
    observed_producer<sirius_physical_window> window(
      {type, type},
      {type},
      1,
      {},
      window_order{{0}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}},
      std::vector{ranking_function::row_number},
      rows.size());
    auto batch = sirius::test::make_handoff_batch(*f.gpu_space, rows, stream);
    stream.synchronize();
    verify(window, std::move(batch), {rows, {3, 2, 4, 1}});
  }
}

TEST_CASE("Exchange retries never transfer a projection backing lock to a new CPU thread",
          "[exchange][exchange_producer][gpu_pipeline_task]")
{
  using mode       = sirius::op::exchange_spec::mode;
  auto const shape = GENERATE(
    projection::opaque_view, projection::duplicate, projection::mixed, projection::evaluated);
  auto const routing  = GENERATE(mode::gather, mode::broadcast, mode::hash);
  bool const seal_oom = routing == mode::gather &&
                        (shape == projection::mixed || shape == projection::opaque_view) &&
                        GENERATE(false, true);
  check_projection_retry(shape, routing, 1, seal_oom);
}

TEST_CASE("Mixed Projection retries Hash and Broadcast before publishing to every worker",
          "[exchange][exchange_producer][gpu_pipeline_task]")
{
  using mode         = sirius::op::exchange_spec::mode;
  auto const routing = GENERATE(mode::hash, mode::broadcast);
  check_projection_retry(projection::mixed, routing, routing == mode::hash ? 2 : 3);
}

TEST_CASE("gpu_pipeline_task hands a scan receipt through operator OOM and retry",
          "[gpu_pipeline_task][consumer_integration][scan_receipt][consumer_commit]")
{
  using sirius::op::scan::scan_output_operator_data;
  pipeline_task_history_fixture f;
  REQUIRE(f.setup());
  rmm::cuda_stream stream;
  auto ctx    = create_two_operator_pipeline_context();
  auto global = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto channel = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  class receipt_identity_filter final : public sirius::op::sirius_dynamic_filter {
   public:
    sirius::op::sirius_dynamic_filter_kind kind() const override
    {
      return sirius::op::sirius_dynamic_filter_kind::IN_LIST;
    }
  };
  auto filter          = std::make_shared<receipt_identity_filter>();
  auto batch           = f.create_gpu_data_batch(8, stream);
  auto const output_id = batch->get_batch_id();
  auto receipt         = std::make_unique<scan_output_operator_data>(batch);
  receipt->install_receipt({channel, output_id, {{filter, 0}}, {{filter, 0}}});
  auto const* installed    = receipt.get();
  int first_calls          = 0;
  int endpoint_calls       = 0;
  int sink_calls           = 0;
  ctx.first_op->on_execute = [&](sirius::op::operator_data const&,
                                 ::cuda::stream_ref) -> std::unique_ptr<sirius::op::operator_data> {
    ++first_calls;
    return std::move(receipt);
  };
  ctx.second_op->on_execute = [&](
                                sirius::op::operator_data const& input,
                                ::cuda::stream_ref) -> std::unique_ptr<sirius::op::operator_data> {
    auto const& carried = dynamic_cast<scan_output_operator_data const&>(input);
    REQUIRE(&carried == installed);
    REQUIRE(carried.receipt().original_batch_id == output_id);
    REQUIRE(carried.receipt().endpoint == channel);
    REQUIRE(carried.receipt().applied == std::vector<sirius::op::scan::applied_entry>{{filter, 0}});
    REQUIRE(carried.receipt().decode_attached == carried.receipt().applied);
    if (++endpoint_calls == 1) { throw rmm::out_of_memory{"injected endpoint OOM"}; }
    return std::make_unique<sirius::op::pipelineable_operator_data>(carried.get_data_batches());
  };
  ctx.second_op->on_sink = [&](sirius::op::operator_data const& input, ::cuda::stream_ref) {
    REQUIRE(dynamic_cast<scan_output_operator_data const*>(&input) == nullptr);
    ++sink_calls;
  };
  auto make_task = [&](std::unique_ptr<sirius::op::operator_data> input, std::size_t start) {
    auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
      1,
      std::vector<cucascade::shared_data_repository*>{},
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input), start),
      global);
    auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
    auto reservation = f.manager->request_reservation(
      cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, 1ULL << 20);
    REQUIRE(reservation != nullptr);
    auto* local =
      dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(task->local_state());
    REQUIRE(local != nullptr);
    local->set_reservation(std::move(reservation), info);
    advance_to_reserving(*task);
    return task;
  };
  auto task = make_task(std::make_unique<sirius::op::pipelineable_operator_data>(
                          std::vector<std::shared_ptr<cucascade::data_batch>>{batch}),
                        0);
  std::unique_ptr<sirius::op::operator_data> retry_input;
  std::size_t resume = 0;
  try {
    task->execute(stream);
  } catch (sirius::pipeline::oom_reschedule_exception& ex) {
    resume      = ex.get_resume_operator_index();
    retry_input = ex.release_intermediate_data();
  }
  REQUIRE(retry_input.get() == installed);
  REQUIRE(resume == 1);
  REQUIRE(first_calls == 1);
  REQUIRE(sink_calls == 0);
  task.reset();
  auto retry = make_task(std::move(retry_input), resume);
  retry->execute(stream);
  REQUIRE(first_calls == 1);
  REQUIRE(endpoint_calls == 2);
  REQUIRE(sink_calls == 1);
}

TEST_CASE("gpu_pipeline_task restores a deferral into the scan receipt's own payload",
          "[gpu_pipeline_task][late_mat][consumer_integration][scan_receipt]")
{
  using sirius::op::scan::scan_output_operator_data;
  constexpr std::size_t kPinRows   = 16;
  constexpr std::size_t kBatchRows = 8;
  pipeline_task_history_fixture f;
  REQUIRE(f.setup());
  rmm::cuda_stream stream;
  deferral_test_pin pin(kPinRows, stream);
  auto ctx = create_two_operator_pipeline_context();
  // first_op stands in for the scan and second_op is the port that puts the values back.
  REQUIRE(sirius::planner::install_deferral(
    *ctx.first_op,
    *ctx.second_op,
    sirius::late_mat::make_defer_pair(
      deferred_schema(), {0, 1}, deferred_schema(), {0, 1}, {pin.origin(0), pin.origin(1)})));
  auto global = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  class receipt_identity_filter final : public sirius::op::sirius_dynamic_filter {
   public:
    sirius::op::sirius_dynamic_filter_kind kind() const override
    {
      return sirius::op::sirius_dynamic_filter_kind::IN_LIST;
    }
  };
  auto channel       = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto filter        = std::make_shared<receipt_identity_filter>();
  auto riding        = make_riding_batch(kBatchRows, kPinRows, f.gpu_space, stream);
  auto const scan_id = riding->get_batch_id();
  sirius::op::scan::batch_receipt const receipt{channel, scan_id, {}, {{filter, 1}}};
  auto scanned = std::make_unique<scan_output_operator_data>(riding);
  scanned->install_receipt(sirius::op::scan::batch_receipt{receipt});
  auto const fail_first    = GENERATE(false, true);
  int port_calls           = 0;
  ctx.first_op->on_execute = [&](sirius::op::operator_data const&,
                                 ::cuda::stream_ref) -> std::unique_ptr<sirius::op::operator_data> {
    return std::move(scanned);
  };
  ctx.second_op->on_execute =
    [&](sirius::op::operator_data const& input,
        ::cuda::stream_ref s) -> std::unique_ptr<sirius::op::operator_data> {
    ++port_calls;
    auto const& carried = dynamic_cast<scan_output_operator_data const&>(input);
    REQUIRE(carried.receipt().endpoint == receipt.endpoint);
    REQUIRE(carried.receipt().original_batch_id == scan_id);
    REQUIRE(carried.receipt().applied == receipt.applied);
    REQUIRE(carried.receipt().decode_attached == receipt.decode_attached);
    REQUIRE(carried.original_batch_ids() == std::vector<std::uint64_t>{scan_id});
    auto const leases = carried.get_read_only_batches();
    REQUIRE(leases.size() == 1);
    auto const view = sirius::get_cudf_table_view(leases.front());
    REQUIRE(view.num_columns() == 2);
    REQUIRE(view.column(0).type().id() == cudf::type_id::INT32);
    std::vector<std::int32_t> restored(kBatchRows);
    cudaMemcpyAsync(restored.data(),
                    view.column(1).data<std::int32_t>(),
                    restored.size() * sizeof(std::int32_t),
                    cudaMemcpyDeviceToHost,
                    s.get());
    s.sync();
    std::vector<std::int32_t> expected(kBatchRows);
    std::iota(expected.begin(), expected.end(), 0);
    REQUIRE(restored == expected);
    if (fail_first && port_calls == 1) { throw rmm::out_of_memory{"injected port OOM"}; }
    return std::make_unique<sirius::op::pipelineable_operator_data>(carried.get_data_batches());
  };
  int sink_calls         = 0;
  ctx.second_op->on_sink = [&](sirius::op::operator_data const&, ::cuda::stream_ref) {
    ++sink_calls;
  };
  auto make_task = [&](std::unique_ptr<sirius::op::operator_data> input, std::size_t start) {
    auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
      1,
      std::vector<cucascade::shared_data_repository*>{},
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input), start),
      global);
    auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
    auto reservation = f.manager->request_reservation(
      cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, 1ULL << 20);
    REQUIRE(reservation != nullptr);
    auto* local =
      dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(task->local_state());
    REQUIRE(local != nullptr);
    local->set_reservation(std::move(reservation), info);
    advance_to_reserving(*task);
    return task;
  };
  auto task = make_task(std::make_unique<sirius::op::pipelineable_operator_data>(
                          std::vector<std::shared_ptr<cucascade::data_batch>>{riding}),
                        0);
  if (fail_first) {
    std::unique_ptr<sirius::op::operator_data> retry_input;
    std::size_t resume = 0;
    try {
      task->execute(stream);
    } catch (sirius::pipeline::oom_reschedule_exception& ex) {
      resume      = ex.get_resume_operator_index();
      retry_input = ex.release_intermediate_data();
    }
    // The retry restores again from the scan's own payload, not from the first restoration.
    REQUIRE(dynamic_cast<scan_output_operator_data const*>(retry_input.get()) != nullptr);
    REQUIRE(resume == 1);
    task.reset();
    task = make_task(std::move(retry_input), resume);
  }
  task->execute(stream);
  REQUIRE(port_calls == (fail_first ? 2 : 1));
  REQUIRE(sink_calls == 1);
}

TEST_CASE("gpu_pipeline_task restores a deferral at the sink into a partitioned payload",
          "[gpu_pipeline_task][late_mat][port][sink]")
{
  constexpr std::size_t kPinRows   = 16;
  constexpr std::size_t kBatchRows = 8;
  pipeline_task_history_fixture f;
  REQUIRE(f.setup());
  rmm::cuda_stream stream;
  deferral_test_pin pin(kPinRows, stream);
  auto ctx = create_pipeline_context();
  REQUIRE(sirius::planner::install_deferral(
    *ctx.stub_source,
    *ctx.stub_op,
    sirius::late_mat::make_defer_pair(
      deferred_schema(), {0, 1}, deferred_schema(), {0, 1}, {pin.origin(0), pin.origin(1)})));
  std::optional<std::size_t> sink_partition;
  std::optional<int> sink_device;
  std::vector<cudf::type_id> sink_schema;
  ctx.stub_op->on_sink = [&](sirius::op::operator_data const& input, ::cuda::stream_ref) {
    auto const* partitioned = dynamic_cast<sirius::op::partitioned_operator_data const*>(&input);
    REQUIRE(partitioned != nullptr);
    sink_partition  = partitioned->get_partition_idx();
    sink_device     = partitioned->get_preferred_device_id();
    auto const view = sirius::get_cudf_table_view(partitioned->get_read_only_batches().front());
    for (auto const& column : view) {
      sink_schema.push_back(column.type().id());
    }
  };
  auto global = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto carried = std::make_unique<sirius::op::partitioned_operator_data>(
    std::vector<std::shared_ptr<cucascade::data_batch>>{
      make_riding_batch(kBatchRows, kPinRows, f.gpu_space, stream)},
    3,
    sirius::op::partition_placement::round_robin(4, {0}));
  // Resume at the sink sentinel: only the sink-side restoration runs.
  auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    2,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
      std::move(carried), ctx.pipeline->get_operators().size()),
    global);
  auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
  auto reservation = f.manager->request_reservation(
    cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, 1ULL << 20);
  REQUIRE(reservation != nullptr);
  auto* local =
    dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(task->local_state());
  REQUIRE(local != nullptr);
  local->set_reservation(std::move(reservation), info);
  advance_to_reserving(*task);
  task->execute(stream);
  REQUIRE(sink_partition == 3);
  REQUIRE(sink_device == 0);
  REQUIRE(sink_schema == std::vector<cudf::type_id>{cudf::type_id::INT32, cudf::type_id::INT32});
}

TEST_CASE("gpu_pipeline_task does not reschedule dynamic filter cleanup with unjoined work",
          "[gpu_pipeline_task][consumer_integration][consumer_commit][consumer_retirement]")
{
  using consumer_access = sirius::op::scan::detail::consumer_test_access;
  pipeline_task_history_fixture f;
  REQUIRE(f.setup());
  rmm::cuda_stream stream;
  auto ctx    = create_pipeline_context();
  auto global = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto channel  = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto producer = channel->register_producer({0});
  auto batch    = f.create_gpu_data_batch(8, stream);
  std::shared_ptr<sirius::op::sirius_dynamic_in_list_filter> filter;
  {
    auto lease = batch->to_read_only();
    filter     = std::make_shared<sirius::op::sirius_dynamic_in_list_filter>(
      sirius::get_cudf_table_view(lease).column(0), stream, f.gpu_space->get_default_allocator());
  }
  REQUIRE(producer.push_filter(0, filter));
  sirius::op::scan::dynamic_filter_consumer consumer(channel, {}, {});
  std::optional<sirius::op::scan::application_result> retained;
  int execute_calls = 0;
  int sink_calls    = 0;
  ctx.stub_op->on_execute =
    [&](sirius::op::operator_data const& input,
        ::cuda::stream_ref task_stream) -> std::unique_ptr<sirius::op::operator_data> {
    ++execute_calls;
    auto leases =
      dynamic_cast<sirius::op::pipelineable_operator_data const&>(input).get_read_only_batches();
    REQUIRE(leases.size() == 1);
    std::array<sirius::op::scan::binding, 1> bindings{{{0, 0}}};
    auto program = consumer.prepare({.source      = sirius::get_cudf_table_view(leases.front()),
                                     .bindings    = bindings,
                                     .input_bytes = leases.front().get_data()->get_size_in_bytes(),
                                     .device_id   = f.gpu_space->get_device_id()});
    REQUIRE(program.has_value());
    static_cast<void>(
      consumer_access::apply(consumer,
                             std::move(*program),
                             leases.front(),
                             task_stream,
                             f.gpu_space->get_default_allocator(),
                             sirius::op::scan::detail::execution_fault::FAILED_CLEANUP,
                             &retained));
    FAIL("failed cleanup returned instead of propagating unjoined GPU work");
    return nullptr;
  };
  ctx.stub_op->on_sink = [&](sirius::op::operator_data const&, ::cuda::stream_ref) {
    ++sink_calls;
  };
  auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    1,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
      std::make_unique<sirius::op::pipelineable_operator_data>(
        std::vector<std::shared_ptr<cucascade::data_batch>>{batch}),
      0),
    global);
  auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
  auto reservation = f.manager->request_reservation(
    cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, 1ULL << 20);
  REQUIRE(reservation != nullptr);
  auto* local = dynamic_cast<sirius::pipeline::gpu_pipeline_task_local_state*>(task->local_state());
  REQUIRE(local != nullptr);
  local->set_reservation(std::move(reservation), info);
  advance_to_reserving(*task);
  sirius::gpu_completion_test_hooks completion_hooks;
  std::vector<std::unique_ptr<void, void (*)(void*)>> retained_inputs;
  completion_hooks.retain = [&](void* owner, void (*destroy)(void*)) {
    retained_inputs.emplace_back(owner, destroy);
  };
  REQUIRE_THROWS_AS(task->execute(stream), sirius::unjoined_gpu_work);
  REQUIRE(retained.has_value());
  // The injected failure follows a successful stream wait. Release the reservation that
  // execute() deliberately leaves attached when GPU work may still be in flight.
  auto* allocator =
    f.gpu_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  CHECK(allocator->is_stream_tracked(stream));
  allocator->reset_stream_reservation(stream);
  CHECK(f.gpu_space->get_active_reservation_count() == 0);

  REQUIRE(execute_calls == 1);
  REQUIRE(sink_calls == 0);
  REQUIRE(global->get_memory_history().size() == 0);
  REQUIRE(local->get_retry_reservation_floor() == 0);
  REQUIRE(sirius::op::scan::detail::gate_test_access::needs_combined_sample(
    consumer_access::gate(consumer), channel->snapshot()));
  REQUIRE_FALSE(sirius::op::scan::detail::gate_test_access::filter_keep_ratio(
                  consumer_access::gate(consumer), {filter.get(), 0}, 1)
                  .has_value());
  task.reset();
  REQUIRE_FALSE(batch->try_to_mutable().has_value());
  retained_inputs.clear();
  retained.reset();
  REQUIRE(batch->try_to_mutable().has_value());
}

TEST_CASE("gpu_pipeline_task prepare OOM resumes at the current start index",
          "[gpu_pipeline_task][prepare_oom_resume]")
{
  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  constexpr std::size_t kReservationSize = 1ULL * 1024 * 1024;

  auto expect_resume_at = [&](std::size_t start_index) {
    auto ctx = create_two_operator_pipeline_context();
    REQUIRE(ctx.pipeline->get_operators().size() == 2);

    int execute_count  = 0;
    auto count_execute = [&execute_count](const sirius::op::operator_data&, ::cuda::stream_ref) {
      ++execute_count;
      return std::unique_ptr<sirius::op::operator_data>{};
    };
    ctx.stub_source->on_execute = count_execute;
    ctx.first_op->on_execute    = count_execute;
    ctx.second_op->on_execute   = count_execute;

    auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
      ctx.pipeline, sirius::test::make_test_telemetry_context());

    auto input            = std::make_unique<prepare_oom_input>();
    auto* const installed = input.get();
    auto task             = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
      /*task_id=*/1,
      std::vector<cucascade::shared_data_repository*>{},
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input),
                                                                        start_index),
      std::move(global_state));

    auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
    auto reservation = f.manager->request_reservation(
      cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, kReservationSize);
    REQUIRE(reservation != nullptr);
    auto* ls =
      dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(task->local_state());
    REQUIRE(ls != nullptr);
    ls->set_reservation(std::move(reservation), info);

    rmm::cuda_stream stream;
    bool threw = false;
    try {
      advance_to_reserving(*task);
      task->execute(stream);
    } catch (sirius::pipeline::oom_reschedule_exception& ex) {
      threw = true;
      REQUIRE(ex.get_resume_operator_index() == start_index);
      auto released = ex.release_intermediate_data();
      REQUIRE(released.get() == installed);
    }
    REQUIRE(threw);
    REQUIRE(execute_count == 0);
  };

  SECTION("resumed task keeps start index 1") { expect_resume_at(1); }
  SECTION("first attempt resumes at start index 0") { expect_resume_at(0); }
}

// A cross-GPU copy that runs out of pinned HOST staging is retried like a GPU OOM, but a larger
// GPU reservation would not help it, and the attempt's peak says nothing about the input's GPU
// needs. A GPU OOM raises the retry floor and records a failure, the HOST shortage does neither.
TEST_CASE("gpu_pipeline_task prepare HOST staging OOM retries without growing the GPU reservation",
          "[gpu_pipeline_task][prepare_oom_resume]")
{
  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }
  auto const host_staging = GENERATE(true, false);
  CAPTURE(host_staging);

  constexpr std::size_t kReservationSize = 1ULL * 1024 * 1024;

  auto ctx          = create_two_operator_pipeline_context();
  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto* const global    = global_state.get();
  auto input            = std::make_unique<prepare_oom_input>(host_staging);
  auto* const installed = input.get();
  auto state = std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input));
  auto* const local = state.get();
  auto task         = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    /*task_id=*/1,
    std::vector<cucascade::shared_data_repository*>{},
    std::move(state),
    std::move(global_state));

  auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
  auto reservation = f.manager->request_reservation(
    cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, kReservationSize);
  REQUIRE(reservation != nullptr);
  auto const reservation_bytes = reservation->size();
  local->set_reservation(std::move(reservation), info);
  auto const history_before = global->get_memory_history().size();

  rmm::cuda_stream stream;
  try {
    advance_to_reserving(*task);
    task->execute(stream);
    FAIL("prepare OOM must reschedule the task");
  } catch (sirius::pipeline::oom_reschedule_exception& ex) {
    CHECK(ex.get_resume_operator_index() == 0);
    // The type tells the executor whether the task's GPU memory was short.
    CHECK((dynamic_cast<sirius::pipeline::host_staging_reschedule_exception*>(&ex) != nullptr) ==
          host_staging);
    CHECK(ex.release_intermediate_data().get() == installed);
  }
  if (host_staging) {
    CHECK(local->get_retry_reservation_floor() == 0);
    CHECK(global->get_memory_history().size() == history_before);
  } else {
    CHECK(local->get_retry_reservation_floor() >= 2 * reservation_bytes);
    CHECK(global->get_memory_history().size() == history_before + 1);
  }
}

// The restore of deferred columns copies from another GPU through the same pinned HOST staging.
// It runs before the operator that reads the columns and before the sink, and a shortage there is
// handled as in prepare: retried, with the retry floor and the memory history left alone.
TEST_CASE("gpu_pipeline_task restore HOST staging OOM retries without growing the GPU reservation",
          "[gpu_pipeline_task][late_mat][prepare_oom_resume]")
{
  constexpr std::size_t kPinRows         = 16;
  constexpr std::size_t kBatchRows       = 8;
  constexpr std::size_t kReservationSize = 1ULL * 1024 * 1024;

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }
  auto const host_staging = GENERATE(true, false);
  auto const at_sink      = GENERATE(false, true);
  CAPTURE(host_staging, at_sink);

  rmm::cuda_stream stream;
  deferral_test_pin pin(kPinRows, stream);
  auto ctx = create_pipeline_context();
  REQUIRE(sirius::planner::install_deferral(
    *ctx.stub_source,
    *ctx.stub_op,
    sirius::late_mat::make_defer_pair(
      deferred_schema(), {0, 1}, deferred_schema(), {0, 1}, {pin.origin(0), pin.origin(1)})));
  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto* const global = global_state.get();

  // The task starts at the operator that restores, or at the sink sentinel, where only the
  // sink-side restore runs.
  auto const operators   = ctx.pipeline->get_operators();
  std::size_t port_index = operators.size();
  for (std::size_t i = 0; i < operators.size(); ++i) {
    if (&operators[i].get() == ctx.stub_op.get()) { port_index = i; }
  }
  REQUIRE(port_index < operators.size());
  auto const start_index = at_sink ? operators.size() : port_index;

  auto input = std::make_unique<restore_oom_input>(
    std::vector<std::shared_ptr<cucascade::data_batch>>{
      make_riding_batch(kBatchRows, kPinRows, f.gpu_space, stream)},
    host_staging);
  auto* const installed = input.get();
  auto state = std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input),
                                                                                 start_index);
  auto* const local = state.get();
  auto task         = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    /*task_id=*/1,
    std::vector<cucascade::shared_data_repository*>{},
    std::move(state),
    std::move(global_state));

  auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
  auto reservation = f.manager->request_reservation(
    cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, kReservationSize);
  REQUIRE(reservation != nullptr);
  auto const reservation_bytes = reservation->size();
  local->set_reservation(std::move(reservation), info);
  auto const history_before = global->get_memory_history().size();

  advance_to_reserving(*task);
  if (at_sink && host_staging) {
    const bool fail_cleanup = GENERATE(false, true);
    CAPTURE(fail_cleanup);
    if (fail_cleanup) {
      sirius::gpu_completion_test_hooks hooks;
      std::vector<std::unique_ptr<void, void (*)(void*)>> owners;
      // The restore retires its partial output first. Fail the task's wait before rescheduling.
      int waits  = 0;
      hooks.fail = [&](auto point) {
        return point == sirius::gpu_completion_point::failure && ++waits == 2;
      };
      hooks.retain = [&](void* ptr, void (*destroy)(void*)) { owners.emplace_back(ptr, destroy); };
      CHECK_THROWS_AS(task->execute(stream), sirius::unjoined_gpu_work);
      CHECK(std::any_of(
        owners.begin(), owners.end(), [&](auto const& owner) { return owner.get() == installed; }));
      owners.clear();
      f.gpu_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>()
        ->reset_stream_reservation(stream);
      return;
    }
  }
  try {
    task->execute(stream);
    FAIL("a failed restore must reschedule the task");
  } catch (sirius::pipeline::oom_reschedule_exception& ex) {
    CHECK(ex.get_resume_operator_index() == start_index);
    CHECK((dynamic_cast<sirius::pipeline::host_staging_reschedule_exception*>(&ex) != nullptr) ==
          host_staging);
    CHECK(ex.release_intermediate_data().get() == installed);
  }
  if (host_staging) {
    CHECK(local->get_retry_reservation_floor() == 0);
    CHECK(global->get_memory_history().size() == history_before);
  } else {
    // A GPU OOM is recorded at both places; only the operator loop raises the floor.
    CHECK(global->get_memory_history().size() == history_before + 1);
    if (!at_sink) { CHECK(local->get_retry_reservation_floor() >= 2 * reservation_bytes); }
  }
}

// ---------------------------------------------------------------------------
// Test: OOM during operator execute records to pipeline memory history.
//
// Memory layout:
//   GPU capacity  = 500 MB
//   Reservation   = 200 MB
//   Input data    = ~300 MB host_data_representation
//   Operator allocates = 300 MB (will go over total capacity by 100 MB)
//
// When op.execute() tries to allocate the 300 MB, it exceeds the total capacity by 100 MB →
// rmm::out_of_memory.
//
// In the OOM catch handler, peak_bytes ≈ 600 MB (requested) should be recorded to pipeline memory
// history.
// ---------------------------------------------------------------------------

TEST_CASE("gpu_pipeline_task execute OOM in operator execute records to pipeline memory history",
          "[gpu_pipeline_task][history]")
{
  constexpr std::size_t kReservationSize        = 200ULL * 1024 * 1024;  // 200 MB
  constexpr std::size_t kInputDataSize          = 300ULL * 1024 * 1024;  // 300 MB
  constexpr std::size_t kInputNumRows           = kInputDataSize / sizeof(int64_t);
  constexpr std::size_t kExecuteConsumptionSize = kInputDataSize;

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  rmm::cuda_stream stream, stream_data_init;

  auto input_batch = f.create_host_data_batch(kInputNumRows, stream_data_init);

  auto ctx                = create_pipeline_context();
  ctx.stub_op->on_execute = make_allocating_execute_fn(f.gpu_space, kExecuteConsumptionSize);

  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());

  auto task =
    create_pipeline_task(f, global_state, std::move(input_batch), kReservationSize, /*task_id=*/1);

  REQUIRE_THROWS_AS(task->execute(stream), sirius::pipeline::oom_reschedule_exception);

  // Verify: memory history should have one record with the OOM peak_bytes
  REQUIRE(global_state->get_memory_history().size() == 1);
  auto estimate = global_state->get_memory_history().estimate_peak_memory(kInputDataSize);
  REQUIRE(estimate.has_value());
  REQUIRE(*estimate == kInputDataSize);
}

// ---------------------------------------------------------------------------
// Test: a task resumed at the sink sentinel restores its deferral and publishes.
//
// An OOM restoring a deferral reschedules with resume index operators.size() --
// the sentinel meaning "the operator loop already ran; only the sink is left".
// This drives that resumed state: the restoration must re-run, so the sink sees
// the restored values rather than the rowid that rode.
// ---------------------------------------------------------------------------

TEST_CASE("gpu_pipeline_task resumed at the sink sentinel restores and publishes once",
          "[gpu_pipeline_task][history][sink][late_mat]")
{
  constexpr std::size_t kPinRows   = 1ULL << 20;    // 1 Mi rows of INT32 in the pin
  constexpr std::size_t kBatchRows = 512ULL << 10;  // 512 Ki rows riding

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  rmm::cuda_stream stream, stream_data_init;

  deferral_test_pin pin(kPinRows, stream_data_init);

  auto ctx                = create_pipeline_context();
  ctx.stub_op->on_execute = make_passthrough_execute_fn();
  int sink_calls          = 0;
  std::vector<cudf::type_id> sink_schema;
  ctx.stub_op->on_sink = [&sink_calls, &sink_schema](const sirius::op::operator_data& in,
                                                     ::cuda::stream_ref) {
    ++sink_calls;
    sink_schema.clear();
    auto const* pipelineable = dynamic_cast<const sirius::op::pipelineable_operator_data*>(&in);
    if (pipelineable == nullptr) { return; }
    for (auto const& b : pipelineable->get_read_only_batches()) {
      auto view = b.get_data()->cast<cucascade::gpu_table_representation>().get_table_view();
      for (cudf::size_type c = 0; c < view.num_columns(); ++c) {
        sink_schema.push_back(view.column(c).type().id());
      }
      break;
    }
  };

  // Both halves, installed together: the source sheds the values, the sink puts them
  // back. install_deferral requires two distinct operators and refuses to overwrite
  // either half.
  auto pair = sirius::late_mat::make_defer_pair(deferred_schema(),
                                                /*scan_positions=*/{0, 1},
                                                deferred_schema(),
                                                /*port_positions=*/{0, 1},
                                                {pin.origin(0), pin.origin(1)},
                                                cudf::type_id::UINT64);
  REQUIRE(pair.valid());
  REQUIRE(sirius::planner::install_deferral(*ctx.stub_source, *ctx.stub_op, std::move(pair)));
  REQUIRE_FALSE(ctx.stub_op->port_directive().empty());

  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto const operator_count = ctx.pipeline->get_operators().size();

  auto batch = make_riding_batch(kBatchRows, kPinRows, f.gpu_space, stream_data_init);
  std::vector<std::shared_ptr<cucascade::data_batch>> batches{batch};
  auto carried = std::make_unique<sirius::op::pipelineable_operator_data>(std::move(batches));

  // The state an OOM in the restoration leaves behind: the operator loop already ran,
  // so the retry resumes at the sentinel with the data the exception carried.
  auto retry = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    /*task_id=*/2,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(carried),
                                                                      operator_count),
    global_state);
  advance_to_reserving(*retry);
  {
    constexpr std::size_t kReservation = 128ULL * 1024 * 1024;
    auto info                          = retry->get_estimated_reservation_size_info(f.gpu_space);
    auto reservation                   = f.manager->request_reservation(
      cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, kReservation);
    REQUIRE(reservation != nullptr);
    auto* ls =
      dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(retry->local_state());
    REQUIRE(ls != nullptr);
    ls->set_reservation(std::move(reservation), info);
  }

  retry->execute(stream);

  // Published once — not once per attempt.
  REQUIRE(sink_calls == 1);
  // ...and with the VALUES back, not the rowid that rode: the resume path runs the
  // restoration rather than skipping straight to the sink.
  REQUIRE(sink_schema == std::vector<cudf::type_id>{cudf::type_id::INT32, cudf::type_id::INT32});
}

// ---------------------------------------------------------------------------
// Test: an OOM raised by the SINK ITSELF propagates instead of rescheduling.
//
// A sink publishes incrementally -- a partition writes batches to its repositories
// as it goes -- so by the time one of its allocations fails, some of that output is
// already committed. Replaying the task would re-publish it, duplicating rows. The
// OOM-reschedule window therefore closes before sink() is entered, and the
// exception travels out uncaught.
//
// The deferral restoration that runs just before sink() IS retryable; that is a
// different boundary and has its own case below.
// ---------------------------------------------------------------------------

TEST_CASE("gpu_pipeline_task sink OOM propagates without rescheduling",
          "[gpu_pipeline_task][history][sink]")
{
  constexpr std::size_t kReservationSize     = 200ULL * 1024 * 1024;  // 200 MB
  constexpr std::size_t kInputDataSize       = 300ULL * 1024 * 1024;  // 300 MB
  constexpr std::size_t kInputNumRows        = kInputDataSize / sizeof(int64_t);
  constexpr std::size_t kSinkConsumptionSize = kInputDataSize;

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  rmm::cuda_stream stream, stream_data_init;

  auto input_batch = f.create_host_data_batch(kInputNumRows, stream_data_init);

  auto ctx                = create_pipeline_context();
  ctx.stub_op->on_execute = make_passthrough_execute_fn();
  ctx.stub_op->on_sink    = make_allocating_sink_fn(f.gpu_space, kSinkConsumptionSize);

  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());

  auto task =
    create_pipeline_task(f, global_state, std::move(input_batch), kReservationSize, /*task_id=*/1);

  REQUIRE_THROWS_AS(task->execute(stream), rmm::out_of_memory);

  // Nothing is recorded: record_on_failure sits in the restoration catch, which this
  // OOM never entered, and the success-path record is downstream of the sink call.
  // A reschedule would have been the bug -- the sink had already published.
  REQUIRE(global_state->get_memory_history().size() == 0);
}

// ---------------------------------------------------------------------------
// Test: task executes successfully, operator execute records to pipeline memory history.
// Another task with a similar input size and operator execute records to pipeline memory history.
// We validate then that the new records are used to apply weighted average to estimate the peak
// memory for a similar task.
// ---------------------------------------------------------------------------

TEST_CASE("gpu_pipeline_task execute successfully records to pipeline memory history",
          "[gpu_pipeline_task][history]")
{
  constexpr std::size_t kReservationSize1        = 20ULL * 1024 * 1024;  // 20 MB
  constexpr std::size_t kInputDataSize1          = 20ULL * 1024 * 1024;  // 20 MB
  constexpr std::size_t kInputNumRows1           = kInputDataSize1 / sizeof(int64_t);
  constexpr float kExecuteConsumptionRatio1      = 1.0F;
  constexpr std::size_t kExecuteConsumptionSize1 = kInputDataSize1 * kExecuteConsumptionRatio1;

  constexpr std::size_t kInputDataSize2          = 5ULL * 1024 * 1024;  // 5 MB
  constexpr std::size_t kInputNumRows2           = kInputDataSize2 / sizeof(int64_t);
  constexpr float kExecuteConsumptionRatio2      = 0.5F;
  constexpr std::size_t kExecuteConsumptionSize2 = kInputDataSize2 * kExecuteConsumptionRatio2;

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  rmm::cuda_stream stream, stream_data_init;

  auto input_batch = f.create_host_data_batch(kInputNumRows1, stream_data_init);

  auto ctx                = create_pipeline_context();
  ctx.stub_op->on_execute = make_allocating_execute_fn(f.gpu_space, kExecuteConsumptionSize1);

  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());

  // Task 1: execute successfully with 20 MB input and 20 MB execute allocation
  auto task1 =
    create_pipeline_task(f, global_state, std::move(input_batch), kReservationSize1, /*task_id=*/1);

  task1->execute(stream);

  // Verify: memory history should have one record with the peak_bytes
  REQUIRE(global_state->get_memory_history().size() == 1);
  auto estimate = global_state->get_memory_history().estimate_peak_memory(kInputDataSize1);
  REQUIRE(estimate.has_value());
  REQUIRE(*estimate == kExecuteConsumptionSize1);

  // Task 2: 5 MB input staying on GPU, 2.5 MB execute allocation
  auto input_batch2 = f.create_gpu_data_batch(kInputNumRows2, stream_data_init);

  ctx.stub_op->on_execute = make_allocating_execute_fn(f.gpu_space, kExecuteConsumptionSize2);

  auto task2 = create_pipeline_task(f, global_state, input_batch2, 0, /*task_id=*/2);

  auto info2       = task2->get_estimated_reservation_size_info(f.gpu_space);
  auto estimation2 = info2.reservation_size;
  REQUIRE(estimation2 ==
          ((float)kInputDataSize2 / (float)kInputDataSize1) * (kExecuteConsumptionSize1));
  auto task_reservation2 = f.manager->request_reservation(
    cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, estimation2);
  REQUIRE(task_reservation2 != nullptr);
  auto* local_state2_ptr =
    dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(task2->local_state());
  REQUIRE(local_state2_ptr != nullptr);
  local_state2_ptr->set_reservation(std::move(task_reservation2), info2);

  task2->execute(stream);

  // Verify: memory history should have two records with the peak_bytes, and verify that
  // estimates now consider the second tasks history
  // The second tasks memory consumption was lower, so the estimate of a similar task with the same
  // input size should now be lower. And the converse is true as well.
  REQUIRE(global_state->get_memory_history().size() == 2);
  auto estimate1 = global_state->get_memory_history().estimate_peak_memory(kInputDataSize1);
  REQUIRE(estimate1.has_value());
  REQUIRE(*estimate1 < kExecuteConsumptionSize1);
  auto avg_ratio = (kExecuteConsumptionRatio1 + kExecuteConsumptionRatio2) / 2;
  // The estimate should be greater than the input size times the average consumption ratio because
  // the input size is more similar to the first task than the second task.
  REQUIRE(*estimate1 > kInputDataSize1 * avg_ratio);
  auto estimate2 = global_state->get_memory_history().estimate_peak_memory(kInputDataSize2);
  REQUIRE(estimate2.has_value());
  REQUIRE(*estimate2 > kExecuteConsumptionSize2);
  REQUIRE(*estimate2 < kInputDataSize2 * avg_ratio);

  auto middle_size        = (kInputDataSize1 + kInputDataSize2) / 2;
  auto middle_consumption = (kExecuteConsumptionSize1 + kExecuteConsumptionSize2) / 2;
  auto estimate3          = global_state->get_memory_history().estimate_peak_memory(middle_size);
  REQUIRE(estimate3.has_value());
  REQUIRE(*estimate3 < middle_consumption * 1.15);
  REQUIRE(*estimate3 > middle_consumption * 0.85);
}

// ---------------------------------------------------------------------------
// Test: memory an operator keeps for later tasks (memory/held_gpu_memory.hpp).
// Allocated under a lease, it stays out of the allocating task's recorded peak;
// freed uncharged inside a later task, it leaves the space's total at once.
// ---------------------------------------------------------------------------

TEST_CASE("gpu_pipeline_task keeps memory an operator holds across tasks out of its history",
          "[gpu_pipeline_task][history][held_gpu_state]")
{
  constexpr std::size_t kReservationSize = 64ULL * 1024 * 1024;  // 64 MB
  constexpr std::size_t kInputDataSize   = 20ULL * 1024 * 1024;  // 20 MB
  constexpr std::size_t kInputNumRows    = kInputDataSize / sizeof(int64_t);
  constexpr std::size_t kScratchSize     = 8ULL * 1024 * 1024;   // freed before the task ends
  constexpr std::size_t kKeptSize        = 16ULL * 1024 * 1024;  // kept for the next task

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }
  auto* mr =
    f.gpu_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  REQUIRE(mr != nullptr);

  bool const leased = GENERATE(true, false);
  CAPTURE(leased);

  rmm::cuda_stream stream, stream_data_init;
  auto const pass_through = [](const sirius::op::operator_data& input) {
    auto& batches = dynamic_cast<const sirius::op::pipelineable_operator_data&>(input);
    return std::make_unique<sirius::op::pipelineable_operator_data>(batches.get_data_batches());
  };

  // The first task's operator allocates scratch it frees and state it keeps.
  std::optional<rmm::device_buffer> kept;
  auto ctx                = create_pipeline_context();
  ctx.stub_op->on_execute = [&](const sirius::op::operator_data& input, ::cuda::stream_ref s) {
    rmm::device_buffer const scratch{kScratchSize, s, f.gpu_space->get_default_allocator()};
    {
      auto const hold = leased
                          ? sirius::memory::held_gpu_memory::try_charge(*f.gpu_space, kKeptSize, s)
                          : std::nullopt;
      REQUIRE(hold.has_value() == leased);
      kept.emplace(kKeptSize, s, f.gpu_space->get_default_allocator());
    }
    s.sync();
    return pass_through(input);
  };

  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto task1 = create_pipeline_task(f,
                                    global_state,
                                    f.create_gpu_data_batch(kInputNumRows, stream_data_init),
                                    kReservationSize,
                                    /*task_id=*/1);
  task1->execute(stream);

  REQUIRE(global_state->get_memory_history().size() == 1);
  auto const estimate = global_state->get_memory_history().estimate_peak_memory(kInputDataSize);
  REQUIRE(estimate.has_value());
  // Leased, only the scratch is the task's; otherwise the kept state is counted in its peak too.
  CHECK(*estimate == (leased ? kScratchSize : kScratchSize + kKeptSize));

  // The next task's operator frees the kept state. Uncharged, the bytes leave the total while
  // this task still holds its reservation, whichever way they were allocated.
  ctx.stub_op->on_execute = [&](const sirius::op::operator_data& input, ::cuda::stream_ref s) {
    auto const before = mr->get_total_allocated_bytes();
    {
      auto const release = sirius::memory::held_gpu_memory::uncharged(*f.gpu_space, s);
      kept.reset();
    }
    CHECK(mr->get_total_allocated_bytes() == before - kKeptSize);
    return pass_through(input);
  };
  auto task2 = create_pipeline_task(f,
                                    global_state,
                                    f.create_gpu_data_batch(kInputNumRows, stream_data_init),
                                    kReservationSize,
                                    /*task_id=*/2);
  task2->execute(stream);
  CHECK(mr->get_total_reserved_bytes() == 0);
}

// ---------------------------------------------------------------------------
// Test: an input that excludes its task from the pipeline memory history
// (operator_data::exclude_from_memory_history). No estimate is read from the
// history for it, and neither its peak nor a failed attempt is written.
// ---------------------------------------------------------------------------

TEST_CASE("gpu pipeline reservation leaves the history unread for an excluded input",
          "[gpu_pipeline_task][history][estimation]")
{
  auto ctx          = create_pipeline_context();
  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  // A record that gives a task ten times its input.
  global_state->get_memory_history().record({100, 1000, 100});

  SECTION("an ordinary input is sized from the history")
  {
    auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
      1,
      std::vector<cucascade::shared_data_repository*>{},
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
        std::make_unique<sized_input>(200)),
      global_state);

    auto const estimate = task->get_estimated_reservation_size_info(nullptr);
    CHECK(estimate.had_history);
    CHECK_FALSE(estimate.exclude_from_history);
    CHECK(estimate.peak_memory_estimate == 2000);
  }

  SECTION("an excluded input is sized by the operators")
  {
    auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
      1,
      std::vector<cucascade::shared_data_repository*>{},
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
        std::make_unique<excluded_sized_input>(200)),
      global_state);

    auto const estimate = task->get_estimated_reservation_size_info(nullptr);
    CHECK_FALSE(estimate.had_history);
    CHECK(estimate.exclude_from_history);
    // The operators' default: twice the input.
    CHECK(estimate.peak_memory_estimate == 400);
  }
}

TEST_CASE("gpu_pipeline_task keeps an excluded input out of the pipeline memory history",
          "[gpu_pipeline_task][history]")
{
  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  rmm::cuda_stream stream, stream_data_init;

  auto ctx          = create_pipeline_context();
  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());

  SECTION("a task that succeeds")
  {
    constexpr std::size_t kInputDataSize = 20ULL * 1024 * 1024;  // 20 MB
    auto input_batch = f.create_host_data_batch(kInputDataSize / sizeof(int64_t), stream_data_init);
    ctx.stub_op->on_execute = make_allocating_execute_fn(f.gpu_space, kInputDataSize);

    auto task = create_pipeline_task(f,
                                     global_state,
                                     std::move(input_batch),
                                     kInputDataSize,
                                     /*task_id=*/1,
                                     /*exclude_from_history=*/true);
    task->execute(stream);

    CHECK(global_state->get_memory_history().size() == 0);
    // Its output still counts toward the pipeline's totals.
    CHECK(global_state->get_memory_history().totals().output_records == 1);
  }

  SECTION("a task that runs out of memory")
  {
    constexpr std::size_t kReservationSize = 200ULL * 1024 * 1024;  // 200 MB
    constexpr std::size_t kInputDataSize   = 300ULL * 1024 * 1024;  // 300 MB
    auto input_batch = f.create_host_data_batch(kInputDataSize / sizeof(int64_t), stream_data_init);
    ctx.stub_op->on_execute = make_allocating_execute_fn(f.gpu_space, kInputDataSize);

    auto task = create_pipeline_task(f,
                                     global_state,
                                     std::move(input_batch),
                                     kReservationSize,
                                     /*task_id=*/1,
                                     /*exclude_from_history=*/true);
    REQUIRE_THROWS_AS(task->execute(stream), sirius::pipeline::oom_reschedule_exception);

    CHECK(global_state->get_memory_history().size() == 0);
  }
}

// ---------------------------------------------------------------------------
// Test: record_on_failure deduplicates OOM records by estimated_bytes and keeps
// the maximum peak_memory_bytes.
//
// Uses GPU-resident batches so that lock_or_prepare_batch does not allocate,
// making the OOM happen during the operator execute.
//
// Four OOM attempts:
//   1. input=20MB, OOM on alloc=200MB  → 1 record, estimate=200MB
//   2. input=20MB, OOM on alloc=250MB → still 1 record (same input), estimate=250MB (max updated)
//   3. input=20MB, OOM on alloc=180MB  → still 1 record, estimate=250MB (max kept)
//   4. input=10MB, OOM on alloc=230MB  → 2 records (different input)
// ---------------------------------------------------------------------------

TEST_CASE("record_on_failure deduplicates OOM records and keeps max peak",
          "[gpu_pipeline_task][history]")
{
  constexpr std::size_t kReservationSize = 100ULL * 1024 * 1024;  // 100 MB
  constexpr std::size_t kOtherReservationSize =
    350ULL * 1024 * 1024;  // 350 MB to create memory pressure

  constexpr std::size_t kInputDataSize1          = 20ULL * 1024 * 1024;  // 20 MB
  constexpr std::size_t kInputNumRows1           = kInputDataSize1 / sizeof(int64_t);
  constexpr std::size_t kExecuteConsumptionSize1 = 200ULL * 1024 * 1024;  // 200 MB
  constexpr std::size_t kExecuteConsumptionSize2 = 250ULL * 1024 * 1024;  // 250 MB (higher)
  constexpr std::size_t kExecuteConsumptionSize3 = 180ULL * 1024 * 1024;  // 180 MB (lower)

  constexpr std::size_t kInputDataSize2          = 10ULL * 1024 * 1024;  // 10 MB (different input)
  constexpr std::size_t kInputNumRows2           = kInputDataSize2 / sizeof(int64_t);
  constexpr std::size_t kExecuteConsumptionSize4 = 230ULL * 1024 * 1024;  // 230 MB

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  rmm::cuda_stream stream, stream_data_init;

  auto ctx          = create_pipeline_context();
  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());

  // Create memory pressure to trigger OOM
  auto mem_pressure_reservation = f.manager->request_reservation(
    cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU},
    kOtherReservationSize);

  // -------------------------------------------------------------------------
  // Attempt 1: OOM with 200 MB allocation, 20 MB input
  // -------------------------------------------------------------------------
  {
    auto batch              = f.create_gpu_data_batch(kInputNumRows1, stream_data_init);
    ctx.stub_op->on_execute = make_allocating_execute_fn(f.gpu_space, kExecuteConsumptionSize1);

    auto task =
      create_pipeline_task(f, global_state, std::move(batch), kReservationSize, /*task_id=*/1);
    REQUIRE_THROWS_AS(task->execute(stream), sirius::pipeline::oom_reschedule_exception);
  }

  REQUIRE(global_state->get_memory_history().size() == 1);
  auto est1 = global_state->get_memory_history().estimate_peak_memory(kInputDataSize1);
  REQUIRE(est1.has_value());
  REQUIRE(*est1 == kExecuteConsumptionSize1);

  // -------------------------------------------------------------------------
  // Attempt 2: OOM with 250 MB allocation, same 20 MB input
  //   → record_on_failure should update the existing record to max(200, 250)=250
  // -------------------------------------------------------------------------
  {
    auto batch              = f.create_gpu_data_batch(kInputNumRows1, stream_data_init);
    ctx.stub_op->on_execute = make_allocating_execute_fn(f.gpu_space, kExecuteConsumptionSize2);

    auto task =
      create_pipeline_task(f, global_state, std::move(batch), kReservationSize, /*task_id=*/2);
    REQUIRE_THROWS_AS(task->execute(stream), sirius::pipeline::oom_reschedule_exception);
  }

  REQUIRE(global_state->get_memory_history().size() == 1);
  auto est2 = global_state->get_memory_history().estimate_peak_memory(kInputDataSize1);
  REQUIRE(est2.has_value());
  REQUIRE(*est2 == kExecuteConsumptionSize2);

  // -------------------------------------------------------------------------
  // Attempt 3: OOM with 180 MB allocation, same 20 MB input
  //   → record_on_failure should keep max(250, 180)=250
  // -------------------------------------------------------------------------
  {
    auto batch              = f.create_gpu_data_batch(kInputNumRows1, stream_data_init);
    ctx.stub_op->on_execute = make_allocating_execute_fn(f.gpu_space, kExecuteConsumptionSize3);

    auto task =
      create_pipeline_task(f, global_state, std::move(batch), kReservationSize, /*task_id=*/3);
    REQUIRE_THROWS_AS(task->execute(stream), sirius::pipeline::oom_reschedule_exception);
  }

  REQUIRE(global_state->get_memory_history().size() == 1);
  auto est3 = global_state->get_memory_history().estimate_peak_memory(kInputDataSize1);
  REQUIRE(est3.has_value());
  REQUIRE(*est3 == kExecuteConsumptionSize2);  // still the max from attempt 2

  // -------------------------------------------------------------------------
  // Attempt 4: OOM with different input size (10 MB)
  //   → record_on_failure should create a new record (different estimated_bytes)
  // -------------------------------------------------------------------------
  {
    auto batch              = f.create_gpu_data_batch(kInputNumRows2, stream_data_init);
    ctx.stub_op->on_execute = make_allocating_execute_fn(f.gpu_space, kExecuteConsumptionSize4);

    auto task =
      create_pipeline_task(f, global_state, std::move(batch), kReservationSize, /*task_id=*/4);
    REQUIRE_THROWS_AS(task->execute(stream), sirius::pipeline::oom_reschedule_exception);
  }

  REQUIRE(global_state->get_memory_history().size() == 2);
}

TEST_CASE("retry reservation floor grows and survives reschedule",
          "[gpu_pipeline_task][reservation][retry]")
{
  constexpr std::size_t kMiB = 1024 * 1024;
  auto ctx                   = create_pipeline_context();
  auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());

  auto original_state = std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
    std::make_unique<sized_input>(128));
  auto* original_state_ptr = original_state.get();
  original_state_ptr->update_retry_reservation_floor_after_oom(256, 64, std::nullopt);
  auto const first_floor = original_state_ptr->get_retry_reservation_floor();
  CHECK(first_floor == kMiB + 64);

  auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    1, std::vector<cucascade::shared_data_repository*>{}, std::move(original_state), global_state);
  auto const first_estimate = task->get_estimated_reservation_size_info(nullptr);
  CHECK(first_estimate.retry_reservation_floor == first_floor);
  CHECK(first_estimate.reservation_size == first_floor);

  original_state_ptr->update_retry_reservation_floor_after_oom(
    first_floor, 2 * kMiB, std::optional<std::size_t>{3 * kMiB});
  auto const second_floor = original_state_ptr->get_retry_reservation_floor();
  CHECK(second_floor > first_floor);
  CHECK(second_floor == 5 * kMiB);
  CHECK(task->get_estimated_reservation_size_info(nullptr).reservation_size == second_floor);

  auto retry_state = std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
    std::make_unique<sized_input>(128));
  retry_state->inherit_retry_reservation_floor(*original_state_ptr);
  CHECK(retry_state->get_retry_reservation_floor() == second_floor);
  auto retry_task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    2,
    std::vector<cucascade::shared_data_repository*>{},
    std::move(retry_state),
    std::move(global_state));
  auto const retry_estimate = retry_task->get_estimated_reservation_size_info(nullptr);
  CHECK(retry_estimate.retry_reservation_floor == second_floor);
  CHECK(retry_estimate.reservation_size == second_floor);
}

TEST_CASE(
  "dynamic filter safely retired OOM preserves input and raises the retry reservation floor",
  "[gpu_pipeline_task][consumer_retirement][reservation][retry]")
{
  using namespace sirius::op::scan;
  namespace detail      = sirius::op::scan::detail;
  using consumer_access = detail::consumer_test_access;
  pipeline_task_history_fixture fixture;
  REQUIRE(fixture.setup(1.0));
  rmm::cuda_stream stream;
  auto context = create_pipeline_context();
  auto global  = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    context.pipeline, sirius::test::make_test_telemetry_context());
  auto channel  = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto producer = channel->register_producer({0});
  auto batch    = fixture.create_gpu_data_batch(100, stream);
  for (int i = 0; i < 2; ++i) {
    auto source = batch->to_read_only();
    auto filter = std::make_shared<sirius::op::sirius_dynamic_in_list_filter>(
      sirius::get_cudf_table_view(source).column(0),
      stream,
      fixture.gpu_space->get_default_allocator());
    REQUIRE(producer.push_filter(0, std::move(filter)));
  }
  channel->freeze_registration();
  dynamic_filter_consumer consumer{
    channel,
    {.strategy_override = detail::compaction_strategy::GATHER_ONCE, .force_counts = true},
    {}};
  bool inject_submitted_oom       = false;
  bool exhaust_capacity           = false;
  std::size_t initial_reservation = 64;
  SECTION("actual allocator under-reservation retries successfully") {}
  SECTION("OOM after count submission retires source and readback before retry")
  {
    initial_reservation  = 1ULL << 20;
    inject_submitted_oom = true;
  }
  SECTION("capacity exhaustion rejects the raised reservation without publishing")
  {
    initial_reservation = kGpuCapacity / 2 + 1;
    exhaust_capacity    = true;
  }
  auto* allocator =
    fixture.gpu_space
      ->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  int attempts = 0;
  int sinks    = 0;
  context.stub_op->on_execute =
    [&](sirius::op::operator_data const& input,
        ::cuda::stream_ref task_stream) -> std::unique_ptr<sirius::op::operator_data> {
    ++attempts;
    auto const& original = dynamic_cast<scan_output_operator_data const&>(input);
    auto leases          = original.get_read_only_batches();
    REQUIRE(leases.size() == 1);
    std::array<binding, 1> bindings{{{0, 0}}};
    auto program = consumer.prepare({.source      = sirius::get_cudf_table_view(leases.front()),
                                     .bindings    = bindings,
                                     .input_bytes = leases.front().get_data()->get_size_in_bytes(),
                                     .prior       = &original.receipt(),
                                     .device_id   = fixture.gpu_space->get_device_id()});
    REQUIRE(program.has_value());
    std::optional<detail::read_retirement_test_hooks> fault;
    if (inject_submitted_oom && attempts == 1) {
      fault.emplace(detail::read_checkpoint::COUNTS_COPY);
    }
    auto result = consumer.apply(
      std::move(*program), leases.front(), task_stream, fixture.gpu_space->get_default_allocator());
    if (exhaust_capacity) {
      rmm::device_buffer impossible(
        kGpuCapacity + 1, task_stream, fixture.gpu_space->get_default_allocator());
      FAIL("allocation above the software capacity unexpectedly succeeded");
    }
    auto table = result.take_output();
    REQUIRE(table != nullptr);
    auto output_batch = sirius::make_data_batch(
      std::move(table), *fixture.gpu_space, task_stream, sirius::telemetry::batch_telemetry_info{});
    auto output = std::make_unique<sirius::op::pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{std::move(output_batch)});
    consumer.commit(std::move(result));
    return output;
  };
  context.stub_op->on_sink = [&](sirius::op::operator_data const& output, ::cuda::stream_ref) {
    auto const& batches = dynamic_cast<sirius::op::pipelineable_operator_data const&>(output);
    REQUIRE(sirius::get_cudf_table_view(batches.get_read_only_batches().front()).num_rows() == 100);
    ++sinks;
  };
  auto input = std::make_unique<scan_output_operator_data>(batch);
  input->install_receipt({channel, batch->get_batch_id(), {}, {}});
  auto const* original_input                           = input.get();
  std::weak_ptr<cucascade::data_batch> source_lifetime = batch;
  auto state  = std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input));
  auto* local = state.get();
  auto task   = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    1, std::vector<cucascade::shared_data_repository*>{}, std::move(state), global);
  batch.reset();
  auto attach = [&](auto& current, std::size_t reservation_bytes) {
    auto info        = current.get_estimated_reservation_size_info(fixture.gpu_space);
    auto reservation = fixture.manager->request_reservation(
      cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, reservation_bytes);
    REQUIRE(reservation != nullptr);
    current.local_state()
      ->template cast<sirius::pipeline::gpu_pipeline_task_local_state>()
      .set_reservation(std::move(reservation), info);
    advance_to_reserving(current);
  };
  attach(*task, initial_reservation);
  std::unique_ptr<cucascade::memory::reservation> capacity_pressure;
  if (!inject_submitted_oom && !exhaust_capacity) {
    // The task may exceed its reservation only while shared capacity remains available.
    auto const available = allocator->get_available_memory();
    REQUIRE(available > 0);
    capacity_pressure = fixture.gpu_space->make_reservation_or_null(available);
    REQUIRE(capacity_pressure != nullptr);
    REQUIRE(capacity_pressure->size() == available);
    REQUIRE(allocator->get_available_memory() == 0);
  }
  CAPTURE(initial_reservation, inject_submitted_oom, exhaust_capacity);
  std::unique_ptr<sirius::op::operator_data> retry_input;
  try {
    task->execute(stream);
    FAIL("undersized or injected attempt unexpectedly completed");
  } catch (sirius::pipeline::oom_reschedule_exception& error) {
    REQUIRE(error.get_resume_operator_index() == 0);
    retry_input = error.release_intermediate_data();
  }
  REQUIRE(retry_input.get() == original_input);
  REQUIRE_FALSE(source_lifetime.expired());
  REQUIRE(sinks == 0);
  REQUIRE(attempts == 1);
  REQUIRE(local->get_retry_reservation_floor() > initial_reservation);
  REQUIRE(detail::gate_test_access::needs_combined_sample(consumer_access::gate(consumer),
                                                          channel->snapshot()));
  capacity_pressure.reset();
  auto retry_state =
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(retry_input));
  retry_state->inherit_retry_reservation_floor(*local);
  auto const floor = retry_state->get_retry_reservation_floor();
  task.reset();
  auto retry = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    2, std::vector<cucascade::shared_data_repository*>{}, std::move(retry_state), global);
  auto const estimate = retry->get_estimated_reservation_size_info(fixture.gpu_space);
  REQUIRE(estimate.had_history);
  REQUIRE(estimate.retry_reservation_floor == floor);
  REQUIRE(estimate.reservation_size >= floor);
  if (exhaust_capacity) {
    REQUIRE(floor > kGpuCapacity);
    REQUIRE(fixture.gpu_space->make_reservation_or_null(floor) == nullptr);
    REQUIRE(sinks == 0);
    REQUIRE(attempts == 1);
  } else {
    attach(*retry, estimate.reservation_size);
    retry->execute(stream);
    REQUIRE(attempts == 2);
    REQUIRE(sinks == 1);
  }
  retry.reset();
  REQUIRE(source_lifetime.expired());
}

TEST_CASE("GPU task retains live data when completion cannot be confirmed",
          "[gpu_pipeline_task][unsafe_completion]")
{
  // Prepare, operator completion, operator OOM cleanup, sink completion and sink OOM cleanup.
  auto mode = GENERATE(0, 1, 2, 3, 4);
  CAPTURE(mode);
  pipeline_task_history_fixture f;
  REQUIRE(f.setup());
  rmm::cuda_stream stream;
  auto ctx    = create_pipeline_context();
  auto global = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto batch                                 = f.create_gpu_data_batch(8, stream);
  std::weak_ptr<cucascade::data_batch> input = batch;
  std::weak_ptr<cucascade::data_batch> output;
  int calls = 0;
  int sinks = 0;
  ctx.stub_op->on_execute =
    [&](auto const&, ::cuda::stream_ref task_stream) -> std::unique_ptr<sirius::op::operator_data> {
    ++calls;
    if (mode == 2) throw rmm::out_of_memory("operator failed after submitting work");
    auto result = f.create_gpu_data_batch(8, task_stream);
    output      = result;
    return std::make_unique<sirius::op::pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{std::move(result)});
  };
  ctx.stub_op->on_sink = [&](auto const&, ::cuda::stream_ref) {
    ++sinks;
    if (mode == 4) throw rmm::out_of_memory("sink failed after submitting work");
  };
  auto task = create_pipeline_task(f, global, std::move(batch), 1ULL << 20, 1);
  sirius::gpu_completion_test_hooks hooks;
  std::vector<std::unique_ptr<void, void (*)(void*)>> owners;
  using enum sirius::gpu_completion_point;
  auto const expected_point = mode == 0   ? prepare
                              : mode == 1 ? execute
                              : mode == 3 ? sink
                                          : failure;
  hooks.status              = [expected_point](auto point) {
    return point == expected_point ? cudaErrorIllegalAddress : cudaSuccess;
  };
  hooks.retain = [&](void* owner, void (*destroy)(void*)) { owners.emplace_back(owner, destroy); };
  try {
    task->execute(stream);
    FAIL("expected unconfirmed completion");
  } catch (sirius::unjoined_gpu_work const& error) {
    CHECK(error.error_code() == cudaErrorIllegalAddress);
    CHECK(error.point() == expected_point);
    if (mode == 2)
      CHECK(std::string(error.prior_error()).find("operator failed") != std::string::npos);
    if (mode == 4) CHECK(std::string(error.prior_error()).find("sink failed") != std::string::npos);
  }
  REQUIRE(hooks.joined);
  REQUIRE_FALSE(owners.empty());
  CHECK(calls == (mode == 0 ? 0 : 1));
  CHECK(sinks == (mode >= 3 ? 1 : 0));
  if (mode <= 2) CHECK_FALSE(input.expired());
  if (mode == 1 || mode >= 3) CHECK_FALSE(output.expired());
  CHECK(global->get_memory_history().size() == 0);
  // The injected failure follows a successful real wait, so tests may explicitly reclaim it.
  owners.clear();
  f.gpu_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>()
    ->reset_stream_reservation(stream);
  task.reset();
  CHECK(input.expired());
  CHECK(output.expired());
}

TEST_CASE("GPU task keeps the cause nested in an operator's unjoined error",
          "[gpu_pipeline_task][unsafe_completion]")
{
  pipeline_task_history_fixture f;
  REQUIRE(f.setup());
  rmm::cuda_stream stream;
  auto ctx    = create_pipeline_context();
  auto global = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto batch = f.create_gpu_data_batch(8, stream);
  // Accumulation cleanup reports unjoined work this way, with the original failure nested.
  ctx.stub_op->on_execute = [](auto const&,
                               ::cuda::stream_ref) -> std::unique_ptr<sirius::op::operator_data> {
    try {
      throw std::runtime_error("accumulation failed");
    } catch (...) {
      std::throw_with_nested(sirius::unjoined_gpu_work{});
    }
  };
  auto task = create_pipeline_task(f, global, std::move(batch), 1ULL << 20, 1);
  sirius::gpu_completion_test_hooks hooks;
  std::vector<std::unique_ptr<void, void (*)(void*)>> owners;
  hooks.retain = [&](void* owner, void (*destroy)(void*)) { owners.emplace_back(owner, destroy); };
  try {
    task->execute(stream);
    FAIL("expected unconfirmed completion");
  } catch (sirius::unjoined_gpu_work const& error) {
    try {
      std::rethrow_if_nested(error);
      FAIL("the nested cause was dropped");
    } catch (std::runtime_error const& cause) {
      CHECK(std::string(cause.what()) == "accumulation failed");
    }
  }
  REQUIRE_FALSE(owners.empty());
  owners.clear();
  f.gpu_space->get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>()
    ->reset_stream_reservation(stream);
  task.reset();
}

TEST_CASE("GPU task parked behind a retained reader stops with its query",
          "[gpu_pipeline_task][unsafe_completion]")
{
  using namespace std::chrono_literals;
  // A diagnostic sink that throws must not replace the stopped wait.
  bool const sink_throws = GENERATE(false, true);
  CAPTURE(sink_throws);
  pipeline_task_history_fixture f;
  REQUIRE(f.setup());
  rmm::cuda_stream stream, stream_data_init;
  auto batch = f.create_host_data_batch(8, stream_data_init);
  // A sibling input whose GPU completion was never confirmed keeps its shared lock, so this
  // task's in-place upgrade to the GPU cannot take the exclusive one.
  std::optional<cucascade::read_only_data_batch> retained = batch->to_read_only();

  auto ctx    = create_pipeline_context();
  auto global = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());
  auto completion = std::make_shared<sirius::pipeline::completion_handler>();
  global->set_completion_handler(completion);
  int calls               = 0;
  ctx.stub_op->on_execute = [&](auto const&,
                                ::cuda::stream_ref) -> std::unique_ptr<sirius::op::operator_data> {
    ++calls;
    return nullptr;
  };
  auto task = create_pipeline_task(f, global, batch, 1ULL << 20, 1);

  // Every ERROR logged while the stopped task unwinds, at any layer.
  class error_sink : public sirius::log::sink {
   public:
    void set_level(sirius::log::level) override {}
    explicit error_sink(bool throws) : throws(throws) {}
    bool should_log(sirius::log::level level) const override
    {
      return level == sirius::log::level::error || level == sirius::log::level::debug;
    }
    void log(sirius::log::level level,
             const std::source_location&,
             std::string_view message) override
    {
      if (level == sirius::log::level::debug) {
        // Only the operator layer's diagnostic, not the task layer's.
        if (message.find("pipelineable_operator_data: stopped preparing batch") ==
            std::string_view::npos) {
          return;
        }
        ++operator_debug;
        if (throws) {
          ++thrown;
          throw std::runtime_error("diagnostic sink failed");
        }
        return;
      }
      std::lock_guard lock(mutex);
      errors += std::string(message) + "\n";
    }
    bool flush() override { return true; }
    bool const throws;
    std::atomic<int> operator_debug{0}, thrown{0};
    std::string logged()
    {
      std::lock_guard lock(mutex);
      return errors;
    }

   private:
    std::mutex mutex;
    std::string errors;
  };
  auto previous_sink = sirius::log::get_sink();
  auto sink          = std::make_shared<error_sink>(sink_throws);
  sirius::log::set_sink(sink);
  struct restore_sink {
    std::shared_ptr<sirius::log::sink> previous;
    ~restore_sink() { sirius::log::set_sink(previous); }
  } restore{previous_sink};

  auto run = std::async(std::launch::async, [&] { task->execute(stream); });
  CHECK(run.wait_for(100ms) == std::future_status::timeout);
  // The query fails elsewhere, as it does when the sibling reports unconfirmed completion.
  completion->report_error("query failed in another task");
  auto const status = run.wait_for(5s);
  // Unblock a regressed implementation before its thread leaves the fixture.
  if (status != std::future_status::ready) { retained.reset(); }
  REQUIRE(status == std::future_status::ready);
  CHECK_THROWS_AS(run.get(), sirius::wait_stopped);
  CHECK(calls == 0);
#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_ERROR
#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_DEBUG
  // The operator layer logged its diagnostic once. When the sink threw there, the task above
  // still received wait_stopped, not the logging error.
  CHECK(sink->operator_debug.load() == 1);
  CHECK(sink->thrown.load() == (sink_throws ? 1 : 0));
#endif
  CHECK(sink->logged().find("Unknown error in prepare_for_processing") == std::string::npos);
  // The query already has its error; no layer reports the stopped wait as another one.
  // Unrelated ERROR lines, such as this direct call's missing executor telemetry, do not count.
  INFO(sink->logged());
  CHECK(sink->logged().find("the query stopped while another reader held the batch") ==
        std::string::npos);
#endif
  // The stopped task released nothing that the reader still depends on.
  REQUIRE(retained.has_value());
  CHECK(retained->get_current_tier() == cucascade::memory::Tier::HOST);
  retained.reset();
  task.reset();
}

TEST_CASE("scan read retirement records its wait on the prepared error",
          "[gpu_pipeline_task][unsafe_completion]")
{
  namespace detail = sirius::op::scan::detail;
  // The real wait succeeds and the join is only reported as failed, so the owner can be kept
  // and destroyed by the test.
  struct reported_failure {
    std::unique_ptr<int> kept;
    bool fails_join(bool) noexcept { return true; }
    void retain(std::unique_ptr<int>& state) noexcept { kept = std::move(state); }
  } faults;
  rmm::cuda_stream stream;
  auto const prepared = detail::prepare_unjoined_failure();
  auto state          = std::make_unique<int>(7);
  try {
    detail::retire_reads(state, stream, prepared, faults, false);
    FAIL("expected unconfirmed completion");
  } catch (sirius::unjoined_gpu_work const& error) {
    CHECK(error.point() == sirius::gpu_completion_point::scan_read);
    // No CUDA status is invented for a wait that succeeded.
    CHECK(error.error_code() == cudaSuccess);
  }
  REQUIRE(faults.kept);
  CHECK(*faults.kept == 7);

  // A failed wait records its status on the prepared error instead of creating a new one.
  auto const failed = detail::prepare_unjoined_failure();
  sirius::exec::query_lifecycle_registry registry;
  auto id = sirius::make_query_id(1);
  registry.open_query(id);
  try {
    sirius::rethrow_unjoined(
      failed, cudaErrorIllegalAddress, sirius::gpu_completion_point::scan_read);
    FAIL("expected unconfirmed completion");
  } catch (sirius::unjoined_gpu_work const& error) {
    CHECK(error.point() == sirius::gpu_completion_point::scan_read);
    CHECK(error.error_code() == cudaErrorIllegalAddress);
    // Report what propagated, as production does; it need not be the prepared object.
    REQUIRE(registry.report_failure(std::current_exception(), id));
  }
  CHECK(registry.runtime_failure_message().find("scan read") != std::string::npos);
  CHECK(registry.runtime_failure_message().find("cudaErrorIllegalAddress") != std::string::npos);
}

TEST_CASE("bytes_to_materialize_input skips inputs that do not materialize on GPU",
          "[gpu_pipeline_task][history][residency_policy]")
{
  constexpr std::size_t kInputNumRows = 1024;

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }

  rmm::cuda_stream stream;
  auto make_local_state = [](std::shared_ptr<cucascade::data_batch> batch, bool materialize) {
    auto input = std::make_unique<sirius::op::pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{std::move(batch)});
    input->set_materialize_on_gpu(materialize);
    return std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input));
  };

  SECTION("HOST input that materializes counts its upload size")
  {
    auto batch = f.create_host_data_batch(kInputNumRows, stream);
    std::size_t materialization_bytes;
    {
      auto ro               = batch->to_read_only();
      materialization_bytes = sirius::peak_materialization_bytes(ro.get_data());
    }
    REQUIRE(materialization_bytes > 0);

    auto local_state = make_local_state(batch, true);
    CHECK(local_state->get_estimated_bytes_to_materialize_input(nullptr) == materialization_bytes);
    CHECK(local_state->get_estimated_bytes_to_materialize_input(f.gpu_space) ==
          materialization_bytes);
  }

  SECTION("HOST input left in place counts nothing")
  {
    auto local_state = make_local_state(f.create_host_data_batch(kInputNumRows, stream), false);
    CHECK(local_state->get_estimated_bytes_to_materialize_input(nullptr) == 0);
    CHECK(local_state->get_estimated_bytes_to_materialize_input(f.gpu_space) == 0);
  }

  SECTION("GPU input in another memory space left in place counts nothing")
  {
    // The fixture has one GPU space, so the host space stands in for the other target: the
    // estimator only compares memory space ids.
    auto batch = f.create_gpu_data_batch(kInputNumRows, stream);
    REQUIRE(f.host_space->get_id() != f.gpu_space->get_id());
    CHECK(make_local_state(batch, true)->get_estimated_bytes_to_materialize_input(f.host_space) >
          0);
    CHECK(make_local_state(batch, false)->get_estimated_bytes_to_materialize_input(f.host_space) ==
          0);
  }

  SECTION("reservation size info carries no materialization bytes")
  {
    auto ctx          = create_pipeline_context();
    auto global_state = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
      ctx.pipeline, sirius::test::make_test_telemetry_context());
    auto batch       = f.create_host_data_batch(kInputNumRows, stream);
    auto create_task = [&](bool materialize, int task_id) {
      return std::make_unique<sirius::pipeline::gpu_pipeline_task>(
        task_id,
        std::vector<cucascade::shared_data_repository*>{},
        make_local_state(batch, materialize),
        global_state);
    };

    auto const materialized = create_task(true, 1)->get_estimated_reservation_size_info(nullptr);
    auto const in_place     = create_task(false, 2)->get_estimated_reservation_size_info(nullptr);
    REQUIRE(materialized.bytes_to_materialize_input > 0);
    CHECK(in_place.bytes_to_materialize_input == 0);
    CHECK(in_place.input_basis == materialized.input_basis);
    CHECK(in_place.peak_memory_estimate == materialized.peak_memory_estimate);
    CHECK(in_place.reservation_size ==
          materialized.reservation_size - materialized.bytes_to_materialize_input);
  }
}

TEST_CASE("an operator that restores deferred columns takes its input on the GPU",
          "[gpu_pipeline_task][history][residency_policy][late_mat]")
{
  constexpr std::size_t kPinRows   = 1024;
  constexpr std::size_t kBatchRows = 256;

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }
  rmm::cuda_stream stream;
  deferral_test_pin pin(kPinRows, stream);

  // A port that leaves its input in place; with a deferral the operator restores columns from
  // that input, which reads it as a GPU table.
  const bool restores = GENERATE(false, true);
  CAPTURE(restores);
  auto ctx = create_pipeline_context();
  cucascade::shared_data_repository repo;
  auto port  = std::make_unique<sirius::op::sirius_physical_operator::port>();
  port->type = sirius::op::MemoryBarrierType::PIPELINE;
  port->repo = &repo;
  port->residency.materialize_inputs_on_gpu = false;
  ctx.stub_op->add_port("default", std::move(port));
  if (restores) {
    auto pair = sirius::late_mat::make_defer_pair(deferred_schema(),
                                                  /*scan_positions=*/{0, 1},
                                                  deferred_schema(),
                                                  /*port_positions=*/{0, 1},
                                                  {pin.origin(0), pin.origin(1)},
                                                  cudf::type_id::UINT64);
    REQUIRE(pair.valid());
    REQUIRE(sirius::planner::install_deferral(*ctx.stub_source, *ctx.stub_op, std::move(pair)));
  }
  repo.add_data_batch(make_riding_batch(kBatchRows, kPinRows, f.gpu_space, stream));

  auto input = ctx.stub_op->get_next_task_input_data();
  REQUIRE(input != nullptr);
  auto const* pipelineable =
    dynamic_cast<const sirius::op::pipelineable_operator_data*>(input.get());
  REQUIRE(pipelineable != nullptr);
  CHECK(pipelineable->materializes_on_gpu() == restores);
}

TEST_CASE("restoring deferred columns from an input left in place names the operator",
          "[gpu_pipeline_task][history][residency_policy][late_mat]")
{
  constexpr std::size_t kPinRows   = 16;
  constexpr std::size_t kBatchRows = 8;

  pipeline_task_history_fixture f;
  if (!f.setup()) {
    WARN("Skipping test — no GPU available");
    return;
  }
  rmm::cuda_stream stream;
  deferral_test_pin pin(kPinRows, stream);
  auto ctx = create_pipeline_context();
  REQUIRE(sirius::planner::install_deferral(
    *ctx.stub_source,
    *ctx.stub_op,
    sirius::late_mat::make_defer_pair(
      deferred_schema(), {0, 1}, deferred_schema(), {0, 1}, {pin.origin(0), pin.origin(1)})));
  auto global = std::make_shared<sirius::pipeline::sirius_pipeline_task_global_state>(
    ctx.pipeline, sirius::test::make_test_telemetry_context());

  // What an operator that builds its own input must not do: leave the input of a restore in
  // place. The batch is in host memory, so the restore cannot read it as a GPU table.
  auto in_place = std::make_unique<sirius::op::pipelineable_operator_data>(
    std::vector<std::shared_ptr<cucascade::data_batch>>{
      f.create_host_data_batch(kBatchRows, stream)});
  in_place->set_materialize_on_gpu(false);

  // Resume at the sink sentinel: only the sink-side restoration runs.
  auto task = std::make_unique<sirius::pipeline::gpu_pipeline_task>(
    2,
    std::vector<cucascade::shared_data_repository*>{},
    std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(
      std::move(in_place), ctx.pipeline->get_operators().size()),
    global);
  auto info        = task->get_estimated_reservation_size_info(f.gpu_space);
  auto reservation = f.manager->request_reservation(
    cucascade::memory::any_memory_space_in_tier{cucascade::memory::Tier::GPU}, 1ULL << 20);
  REQUIRE(reservation != nullptr);
  auto* local =
    dynamic_cast<sirius::pipeline::sirius_pipeline_task_local_state*>(task->local_state());
  REQUIRE(local != nullptr);
  local->set_reservation(std::move(reservation), info);
  advance_to_reserving(*task);
  REQUIRE_THROWS_WITH(task->execute(stream),
                      Catch::Matchers::ContainsSubstring("stub_operator") &&
                        Catch::Matchers::ContainsSubstring("must take its task input on the GPU"));
}
