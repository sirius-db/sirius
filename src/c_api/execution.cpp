// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/error_internal.hpp"
#include "c_api/execution_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "data/data_batch_utils.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/prepared_plan_lowering.hpp"
#include "sirius/exception.hpp"
#include "sirius_engine.hpp"

#include <cudf/interop.hpp>

#include <duckdb/common/arrow/arrow.hpp>

#include <atomic>
#include <condition_variable>
#include <exception>
#include <list>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

// Arrow C Device Data ABI used internally by cuDF's host export. The public API
// exposes only the CPU ArrowArray.
struct ArrowDeviceArray {
  ArrowArray array;
  int64_t device_id;
  ArrowDeviceType device_type;
  void* sync_event;
  int64_t reserved[3];
};

namespace sirius::c_api {
namespace {

struct materialized_result {
  using batches_type = std::list<cudf::unique_device_array_t>;

  std::mutex mutex;
  std::condition_variable ready;
  batches_type batches;
  bool accepting = true;
  bool retired   = false;
  std::exception_ptr exception;
  std::optional<transparent::failure_cause> failure;
  std::atomic<uint64_t> rows{0};
  std::atomic<uint64_t> batch_count{0};

  bool wants_batches()
  {
    std::lock_guard lock(mutex);
    return accepting;
  }

  void append(cudf::unique_device_array_t batch)
  {
    std::lock_guard lock(mutex);
    if (accepting) batches.push_back(std::move(batch));
  }

  void close_reader() noexcept
  {
    batches_type unread;
    {
      std::lock_guard lock(mutex);
      accepting = false;
      unread.swap(batches);
    }
  }

  void finish() noexcept
  {
    batches_type abandoned;
    {
      std::lock_guard lock(mutex);
      if (exception || failure) abandoned.swap(batches);
      retired = true;
    }
    ready.notify_all();
  }
};

struct exported_batch {
  // Keep the host allocator and its runtime alive until the consumer releases the buffers.
  std::shared_ptr<duckdb::SiriusContext> runtime;
  cudf::unique_device_array_t data;
};

struct exported_schema {
  explicit exported_schema(const sirius_schema& schema)
    : schema(plan::acquire(&schema)), fields(schema.fields.size())
  {
    children.reserve(fields.size());
    for (std::size_t i = 0; i < fields.size(); ++i) {
      const auto& field  = schema.fields[i];
      const char* format = nullptr;
      switch (field.type) {
        case SIRIUS_TYPE_INT64: format = "l"; break;
        case SIRIUS_TYPE_BOOLEAN: format = "b"; break;
        default: throw not_implemented_exception("Unsupported Arrow output field type");
      }
      fields[i]         = {};
      fields[i].format  = format;
      fields[i].name    = field.name.c_str();
      fields[i].flags   = field.nullable ? ARROW_FLAG_NULLABLE : 0;
      fields[i].release = [](ArrowSchema* child) { child->release = nullptr; };
      children.push_back(&fields[i]);
    }
  }

  plan::owner<sirius_schema> schema;
  std::vector<ArrowSchema> fields;
  std::vector<ArrowSchema*> children;
};

class host_arrow_sink final : public op::sirius_physical_operator {
 public:
  host_arrow_sink(duckdb::unique_ptr<op::sirius_physical_operator> input,
                  std::shared_ptr<materialized_result> result,
                  batch_observer observe)
    : sirius_physical_operator(op::SiriusPhysicalOperatorType::HOST_ARROW_SINK,
                               input->types,
                               input->estimated_cardinality),
      result_(std::move(result)),
      observe_(std::move(observe))
  {
    children.push_back(std::move(input));
  }

  void set_stop_token(std::stop_token stop) noexcept { stop_ = std::move(stop); }

  bool is_sink() const override { return true; }
  OrderPreservationType output_order_preservation() const override
  {
    return OrderPreservationType::NO_ORDER;
  }

  void build_pipelines(pipeline::sirius_pipeline& current,
                       pipeline::sirius_meta_pipeline& meta_pipeline) override
  {
    meta_pipeline.get_state().add_pipeline_operator(current, *this);
    meta_pipeline.create_child_meta_pipeline(current, *this).build(*children.front());
  }

  std::unique_ptr<op::operator_data> execute(const op::operator_data& data,
                                             ::cuda::stream_ref) override
  {
    const auto& input = dynamic_cast<const op::pipelineable_operator_data&>(data);
    return input.forward_with_read_only_locks(input.get_position());
  }

  void sink(const op::operator_data& data, ::cuda::stream_ref stream) override
  {
    const auto& input = dynamic_cast<const op::pipelineable_operator_data&>(data);
    uint64_t rows     = 0;
    for (const auto& batch : input.get_read_only_batches()) {
      const auto* data = batch.get_data();
      if (!data) throw internal_exception("Host Arrow output batch has no data representation");
      const auto& gpu  = data->cast<cucascade::gpu_table_representation>();
      const auto table = gpu.get_table_view();
      rows += table.num_rows();
      if (observe_) observe_(batch, stream, stop_);
      if (table.num_rows() != 0 && result_->wants_batches()) {
        gpu.wait_for_writer(stream);
        auto host = cudf::to_arrow_host(table, stream);
        stream.sync();
        result_->append(std::move(host));
      }
    }
    result_->rows.fetch_add(rows, std::memory_order_relaxed);
    result_->batch_count.fetch_add(input.get_data_batches().size(), std::memory_order_relaxed);
  }

 private:
  std::shared_ptr<materialized_result> result_;
  batch_observer observe_;
  std::stop_token stop_;
};

sirius_status execution_status(transparent::late_failure_cause cause)
{
  using enum transparent::late_failure_cause;
  switch (cause) {
    case physical_input:
    case reader_io:
    case object_changed: return SIRIUS_SOURCE_MISMATCH;
    case oom_exhausted:
    case allocation_failure: return SIRIUS_ALLOCATION_FAILURE;
    default: return SIRIUS_INTERNAL_ERROR;
  }
}

sirius_status result_status(const materialized_result& result, sirius_error** error)
{
  if (result.exception) std::rethrow_exception(result.exception);
  if (result.failure) {
    return fail(execution_status(result.failure->cause), result.failure->detail, error);
  }
  return SIRIUS_SUCCESS;
}

}  // namespace
}  // namespace sirius::c_api

struct sirius_batch_reader {
  std::shared_ptr<duckdb::SiriusContext> runtime;
  std::shared_ptr<sirius::c_api::materialized_result> result;
  sirius::c_api::plan::owner<sirius_schema> schema;

  ~sirius_batch_reader() { result->close_reader(); }
};

struct sirius_execution {
  std::shared_ptr<duckdb::SiriusContext> runtime;
  std::shared_ptr<sirius::c_api::materialized_result> result;
  // Destroyed first. Its destructor requests stop and joins before the worker's state is freed.
  std::jthread worker;
};

sirius_status sirius::c_api::start_observing_batches(sirius_prepared_plan** prepared,
                                                     sirius_execution** out_execution,
                                                     sirius_batch_reader** out_reader,
                                                     sirius_error** error,
                                                     batch_observer observe) noexcept
{
  using namespace sirius;
  using namespace sirius::c_api;
  if (out_execution) *out_execution = nullptr;
  if (out_reader) *out_reader = nullptr;
  return invoke(error, [&] {
    if (!prepared || !*prepared || !out_execution || !out_reader) {
      return fail(
        SIRIUS_INVALID_ARGUMENT, "A prepared plan and both output slots are required", error);
    }
    std::unique_ptr<sirius_prepared_plan> plan(std::exchange(*prepared, nullptr));
    auto options =
      std::make_shared<const operator_params>(plan->engine->get_config().get_operator_params());
    auto lowered = planner::lower_prepared_plan(*plan->root, *options, *plan->engine);

    auto execution     = std::make_unique<sirius_execution>();
    execution->runtime = plan->engine;
    execution->result  = std::make_shared<materialized_result>();
    auto reader        = std::make_unique<sirius_batch_reader>(
      plan->engine,
      execution->result,
      sirius::c_api::plan::acquire(plan->plan->root->schema.get()));
    auto graph =
      duckdb::make_uniq<host_arrow_sink>(std::move(lowered), execution->result, std::move(observe));
    sirius_engine::execution_inputs inputs{.operator_options = std::move(options),
                                           .fuse_merges      = false};
    execution->worker =
      std::jthread([state = execution.get(), graph = std::move(graph), inputs = std::move(inputs)](
                     std::stop_token stop) mutable {
        try {
          auto window = duckdb::SiriusContext::AdmittedQuery::acquire(*state->runtime, [stop] {
                          return stop.stop_requested();
                        }).open("public plan");
          std::exception_ptr execution_error;
          try {
            sirius_engine engine(window, std::move(inputs));
            graph->set_stop_token(stop);
            engine.initialize(std::move(graph));
            engine.execute();
          } catch (...) {
            execution_error = std::current_exception();
            window.report_failure(execution_error);
          }
          state->result->failure = std::move(window).finish().failure();
          if (!state->result->failure) state->result->exception = std::move(execution_error);
        } catch (...) {
          state->result->exception = std::current_exception();
        }
        state->result->finish();
      });
    *out_reader    = reader.release();
    *out_execution = execution.release();
    return sirius_status{SIRIUS_SUCCESS};
  });
}

sirius_status sirius_prepared_plan_start(sirius_prepared_plan** prepared,
                                         sirius_execution** out_execution,
                                         sirius_batch_reader** out_reader,
                                         sirius_error** error) noexcept
{
  return sirius::c_api::start_observing_batches(prepared, out_execution, out_reader, error, {});
}

sirius_status sirius_execution_wait(sirius_execution** execution,
                                    sirius_execution_report* out_report,
                                    sirius_error** error) noexcept
{
  using namespace sirius::c_api;
  if (out_report) *out_report = {};
  return invoke(error, [&] {
    if (!execution || !*execution || !out_report) {
      return fail(SIRIUS_INVALID_ARGUMENT, "An execution and report output are required", error);
    }
    std::unique_ptr<sirius_execution> state(std::exchange(*execution, nullptr));
    state->worker.join();
    const auto status = result_status(*state->result, error);
    if (status != SIRIUS_SUCCESS) return status;
    *out_report = {state->result->rows.load(std::memory_order_relaxed),
                   state->result->batch_count.load(std::memory_order_relaxed)};
    return sirius_status{SIRIUS_SUCCESS};
  });
}

void sirius_execution_destroy(sirius_execution* execution) noexcept { delete execution; }

sirius_status sirius_batch_reader_get_schema(const sirius_batch_reader* reader,
                                             ArrowSchema* out,
                                             sirius_error** error) noexcept
{
  using namespace sirius::c_api;
  if (out) *out = {};
  return invoke(error, [&] {
    if (!reader || !out) {
      return fail(SIRIUS_INVALID_ARGUMENT, "A reader and schema output are required", error);
    }
    auto schema     = std::make_unique<exported_schema>(*reader->schema);
    out->format     = "+s";
    out->name       = "result";
    out->n_children = static_cast<int64_t>(schema->children.size());
    out->children   = schema->children.data();
    out->release    = [](ArrowSchema* value) {
      auto schema =
        std::unique_ptr<exported_schema>(static_cast<exported_schema*>(value->private_data));
      for (auto& child : schema->fields) {
        if (child.release) child.release(&child);
      }
      *value = {};
    };
    out->private_data = schema.release();
    return sirius_status{SIRIUS_SUCCESS};
  });
}

sirius_status sirius_batch_reader_next(sirius_batch_reader* reader,
                                       ArrowArray* out,
                                       sirius_error** error) noexcept
{
  using namespace sirius::c_api;
  if (out) *out = {};
  return invoke(error, [&] {
    if (!reader || !out) {
      return fail(SIRIUS_INVALID_ARGUMENT, "A reader and batch output are required", error);
    }
    auto& result = *reader->result;
    std::unique_lock lock(result.mutex);
    result.ready.wait(lock, [&] { return result.retired; });
    const auto status = result_status(result, error);
    if (status != SIRIUS_SUCCESS || result.batches.empty()) return status;
    auto owned =
      std::make_unique<exported_batch>(reader->runtime, std::move(result.batches.front()));
    result.batches.pop_front();
    *out         = owned->data->array;
    out->release = [](ArrowArray* value) {
      auto* owned = static_cast<exported_batch*>(value->private_data);
      *value      = {};
      delete owned;
    };
    out->private_data = owned.release();
    return sirius_status{SIRIUS_SUCCESS};
  });
}

void sirius_batch_reader_destroy(sirius_batch_reader* reader) noexcept { delete reader; }
