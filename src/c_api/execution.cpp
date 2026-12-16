// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/engine_type.hpp"
#include "c_api/error_internal.hpp"
#include "c_api/execution_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "data/data_batch_utils.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/prepared_plan_lowering.hpp"
#include "sirius/exception.hpp"
#include "sirius_engine.hpp"

#include <duckdb/common/exception.hpp>

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <exception>
#include <list>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::c_api {
namespace {

using execution_outcome =
  std::variant<std::monostate, transparent::failure_cause, std::exception_ptr>;

struct materialized_result {
  using batches_type = std::list<owned_arrow_array>;

  std::mutex mutex;
  std::condition_variable ready;
  batches_type batches;
  bool accepting = true;
  std::optional<execution_outcome> outcome;
  std::atomic<uint64_t> rows{0};
  std::atomic<uint64_t> batch_count{0};

  class export_permit {
   public:
    explicit export_permit(std::unique_lock<std::mutex> lock, materialized_result& result)
      : lock_(std::move(lock)), result_(result)
    {
      lock_.unlock();
    }
    export_permit(export_permit&&) noexcept   = default;
    export_permit& operator=(export_permit&&) = delete;

    void publish(owned_arrow_array batch)
    {
      // Allocate the queue node before taking the lock. Splicing cannot allocate.
      batches_type ready_batch;
      ready_batch.push_back(std::move(batch));
      lock_.lock();
      if (result_.accepting) result_.batches.splice(result_.batches.end(), ready_batch);
      lock_.unlock();
    }

    // A host allocation failure matters only while the stream still accepts output.
    [[nodiscard]] bool failure_is_observable()
    {
      lock_.lock();
      const bool observable = result_.accepting;
      lock_.unlock();
      return observable;
    }

   private:
    std::unique_lock<std::mutex> lock_;
    materialized_result& result_;
  };

  [[nodiscard]] std::optional<export_permit> try_export(std::stop_token stop)
  {
    std::unique_lock lock(mutex);
    if (!accepting) return std::nullopt;
    if (stop.stop_requested()) {
      // An attached stream must never see a successful result with a skipped batch.
      lock.unlock();
      throw duckdb::InterruptException();
    }
    return export_permit(std::move(lock), *this);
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

  void finish(execution_outcome terminal) noexcept
  {
    batches_type abandoned;
    {
      std::lock_guard lock(mutex);
      if (!std::holds_alternative<std::monostate>(terminal)) abandoned.swap(batches);
      outcome.emplace(std::move(terminal));
    }
    ready.notify_all();
  }
};

struct exported_schema {
  explicit exported_schema(const sirius_schema& schema) : fields(schema.fields.size())
  {
    children.reserve(fields.size());
    for (std::size_t i = 0; i < fields.size(); ++i) {
      const auto& field = schema.fields[i];
      fields[i].format  = arrow_format(field.type);
      fields[i].name    = field.name.c_str();
      fields[i].flags   = field.nullable ? ARROW_FLAG_NULLABLE : 0;
    }
    // Moving a child out transfers its schema reference to the consumer.
    for (auto& field : fields) {
      field.private_data = plan::acquire(&schema).release();
      field.release      = [](ArrowSchema* child) {
        plan::owner<sirius_schema> schema(static_cast<sirius_schema*>(child->private_data));
        *child = {};
      };
      children.push_back(&field);
    }
  }

  std::vector<ArrowSchema> fields;
  std::vector<ArrowSchema*> children;
};

class host_arrow_sink final : public op::sirius_physical_operator {
 public:
  host_arrow_sink(duckdb::unique_ptr<op::sirius_physical_operator> input,
                  std::shared_ptr<materialized_result> result,
                  batch_observer observe,
                  host_buffer_allocator allocate)
    : sirius_physical_operator(op::SiriusPhysicalOperatorType::HOST_ARROW_SINK,
                               input->types,
                               input->estimated_cardinality),
      result_(std::move(result)),
      observe_(std::move(observe)),
      allocate_(std::move(allocate))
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
    uint64_t batches  = 0;
    for (const auto& batch : input.get_read_only_batches()) {
      const auto* data = batch.get_data();
      if (!data) throw internal_exception("Host Arrow output batch has no data representation");
      const auto& gpu  = data->cast<cucascade::gpu_table_representation>();
      const auto table = gpu.get_table_view();
      if (observe_) observe_(batch, stream, stop_);
      if (table.num_rows() == 0) continue;
      rows += table.num_rows();
      ++batches;
      if (auto permit = result_->try_export(stop_)) {
        gpu.wait_for_writer(stream);
        try {
          permit->publish(export_host_arrow(table, stream, allocate_));
        } catch (const std::bad_alloc&) {
          if (permit->failure_is_observable()) throw;
        }
      }
    }
    result_->rows.fetch_add(rows, std::memory_order_relaxed);
    result_->batch_count.fetch_add(batches, std::memory_order_relaxed);
  }

 private:
  std::shared_ptr<materialized_result> result_;
  batch_observer observe_;
  host_buffer_allocator allocate_;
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
    case cancelled: return SIRIUS_CANCELLED;
    default: return SIRIUS_INTERNAL_ERROR;
  }
}

sirius_status result_status(const execution_outcome& outcome, sirius_error** error)
{
  if (const auto* exception = std::get_if<std::exception_ptr>(&outcome)) {
    try {
      std::rethrow_exception(*exception);
    } catch (const duckdb::InterruptException& e) {
      return fail(SIRIUS_CANCELLED, e.what(), error);
    }
  }
  if (const auto* failure = std::get_if<transparent::failure_cause>(&outcome)) {
    return fail(execution_status(failure->cause), failure->detail, error);
  }
  return SIRIUS_SUCCESS;
}

struct stream_state {
  std::shared_ptr<duckdb::SiriusContext> runtime;
  std::shared_ptr<materialized_result> result;
  plan::owner<sirius_schema> schema;
  sirius_error* error = nullptr;

  ~stream_state()
  {
    sirius_error_destroy(error);
    result->close_reader();
  }
};

template <typename T, typename F>
int read_stream(ArrowArrayStream* stream, T* out, F read) noexcept
{
  if (out) *out = {};
  if (!stream || !stream->release) return EINVAL;
  auto& state = *static_cast<stream_state*>(stream->private_data);
  sirius_error_destroy(std::exchange(state.error, nullptr));
  if (!out) return EINVAL;
  const auto status = invoke(&state.error, [&] { return read(state); });
  switch (status) {
    case SIRIUS_SUCCESS: return 0;
    case SIRIUS_CANCELLED: return ECANCELED;
    case SIRIUS_ALLOCATION_FAILURE: return ENOMEM;
    case SIRIUS_SOURCE_MISMATCH: return EIO;
    default: return EFAULT;
  }
}

int get_schema(ArrowArrayStream* stream, ArrowSchema* out) noexcept
{
  return read_stream(stream, out, [&](stream_state& state) {
    auto schema     = std::make_unique<exported_schema>(*state.schema);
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

int get_next(ArrowArrayStream* stream, ArrowArray* out) noexcept
{
  return read_stream(stream, out, [&](stream_state& state) {
    auto& result = *state.result;
    std::unique_lock lock(result.mutex);
    result.ready.wait(lock, [&] { return result.outcome.has_value(); });
    const auto status = result_status(*result.outcome, &state.error);
    if (status != SIRIUS_SUCCESS || result.batches.empty()) return status;
    auto& batch    = result.batches.front();
    *out           = *batch;
    batch->release = nullptr;
    result.batches.pop_front();
    return sirius_status{SIRIUS_SUCCESS};
  });
}

const char* get_last_error(ArrowArrayStream* stream) noexcept
{
  if (!stream || !stream->release) return nullptr;
  const auto* error = static_cast<stream_state*>(stream->private_data)->error;
  return error ? sirius_error_message(error) : nullptr;
}

void release_stream(ArrowArrayStream* stream) noexcept
{
  if (!stream || !stream->release) return;
  auto* state = static_cast<stream_state*>(stream->private_data);
  *stream     = {};
  delete state;
}

}  // namespace
}  // namespace sirius::c_api

struct sirius_execution {
  std::shared_ptr<duckdb::SiriusContext> runtime;
  std::shared_ptr<sirius::c_api::materialized_result> result;
  // Destroyed first. Its destructor requests stop and joins before the worker's state is freed.
  std::jthread worker;
};

sirius_status sirius::c_api::start_observing_batches(sirius_prepared_plan** prepared,
                                                     sirius_execution** out_execution,
                                                     ArrowArrayStream* out_stream,
                                                     sirius_error** error,
                                                     batch_observer observe,
                                                     host_buffer_allocator allocate) noexcept
{
  using namespace sirius;
  using namespace sirius::c_api;
  if (out_execution) *out_execution = nullptr;
  if (out_stream) *out_stream = {};
  return invoke(error, [&] {
    if (!prepared || !*prepared || !out_execution) {
      return fail(
        SIRIUS_INVALID_ARGUMENT, "A prepared plan and an execution output are required", error);
    }
    std::unique_ptr<sirius_prepared_plan> plan(std::exchange(*prepared, nullptr));
    auto options =
      std::make_shared<const operator_params>(plan->engine->get_config().get_operator_params());
    auto lowered = planner::lower_prepared_plan(*plan->root, *options, *plan->engine);

    auto execution               = std::make_unique<sirius_execution>();
    execution->runtime           = plan->engine;
    execution->result            = std::make_shared<materialized_result>();
    execution->result->accepting = out_stream != nullptr;
    std::unique_ptr<stream_state> reader;
    if (out_stream) {
      reader = std::make_unique<stream_state>(
        plan->engine, execution->result, plan::acquire(plan->plan->root->schema.get()));
    }
    auto graph = duckdb::make_uniq<host_arrow_sink>(
      std::move(lowered), execution->result, std::move(observe), std::move(allocate));
    sirius_engine::execution_inputs inputs{.operator_options = std::move(options),
                                           .fuse_merges      = false};
    execution->worker =
      std::jthread([state = execution.get(), graph = std::move(graph), inputs = std::move(inputs)](
                     std::stop_token stop) mutable {
        execution_outcome outcome;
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
          if (auto failure = std::move(window).finish().failure()) {
            outcome = std::move(*failure);
          } else if (execution_error) {
            outcome = std::move(execution_error);
          }
        } catch (...) {
          outcome = std::current_exception();
        }
        state->result->finish(std::move(outcome));
      });
    if (out_stream) {
      *out_stream = {get_schema, get_next, get_last_error, release_stream, reader.release()};
    }
    *out_execution = execution.release();
    return sirius_status{SIRIUS_SUCCESS};
  });
}

sirius_status sirius_prepared_plan_start(sirius_prepared_plan** prepared,
                                         sirius_execution** out_execution,
                                         ArrowArrayStream* out_stream,
                                         sirius_error** error) noexcept
{
  return sirius::c_api::start_observing_batches(prepared, out_execution, out_stream, error, {});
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
    const auto status = result_status(*state->result->outcome, error);
    if (status != SIRIUS_SUCCESS) return status;
    *out_report = {state->result->rows.load(std::memory_order_relaxed),
                   state->result->batch_count.load(std::memory_order_relaxed)};
    return sirius_status{SIRIUS_SUCCESS};
  });
}

void sirius_execution_destroy(sirius_execution* execution) noexcept { delete execution; }
