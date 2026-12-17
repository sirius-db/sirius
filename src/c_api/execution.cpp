// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/engine_type.hpp"
#include "c_api/error_internal.hpp"
#include "c_api/execution_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "op/sirius_physical_arrow_result_collector.hpp"
#include "output/arrow_result_state.hpp"
#include "planner/prepared_plan_lowering.hpp"
#include "sirius_engine.hpp"

#include <duckdb/common/exception.hpp>

#include <cerrno>
#include <exception>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::c_api {
namespace {

using output::arrow_execution_outcome;
using output::arrow_result_state;

struct exported_schema {
  exported_schema(const sirius_schema& schema, std::string_view output_name)
    : name(output_name), fields(schema.fields.size())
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

  std::string name;
  std::vector<ArrowSchema> fields;
  std::vector<ArrowSchema*> children;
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

sirius_status result_status(const arrow_execution_outcome& outcome, sirius_error** error)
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

int arrow_status(sirius_status status) noexcept
{
  switch (status) {
    case SIRIUS_SUCCESS: return 0;
    case SIRIUS_INVALID_ARGUMENT: return EINVAL;
    case SIRIUS_CANCELLED: return ECANCELED;
    case SIRIUS_ALLOCATION_FAILURE: return ENOMEM;
    case SIRIUS_SOURCE_MISMATCH: return EIO;
    default: return EFAULT;
  }
}

}  // namespace
}  // namespace sirius::c_api

struct sirius_batch_reader {
  std::shared_ptr<duckdb::SiriusContext> runtime;
  std::shared_ptr<sirius::output::arrow_result_state> result;
  sirius::c_api::plan::owner<sirius_plan_node> output;
  sirius_error* error = nullptr;

  ~sirius_batch_reader()
  {
    sirius_error_destroy(error);
    result->close_reader();
  }
};

sirius_status sirius_batch_reader_get_schema(const sirius_batch_reader* reader,
                                             ArrowSchema* out,
                                             sirius_error** error) noexcept
{
  using namespace sirius::c_api;
  if (out) *out = {};
  return invoke(error, [&] {
    if (!reader || !out) {
      return fail(SIRIUS_INVALID_ARGUMENT, "A batch reader and schema output are required", error);
    }
    const auto& name = std::get<plan::output>(reader->output->value).name;
    auto schema      = std::make_unique<exported_schema>(*reader->output->schema, name);
    out->format      = "+s";
    out->name        = schema->name.c_str();
    out->n_children  = static_cast<int64_t>(schema->children.size());
    out->children    = schema->children.data();
    out->release     = [](ArrowSchema* value) {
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
      return fail(SIRIUS_INVALID_ARGUMENT, "A batch reader and array output are required", error);
    }
    auto& result = *reader->result;
    std::unique_lock lock(result.mutex);
    result.ready.wait(lock, [&] { return result.outcome.has_value(); });
    const auto status = result_status(*result.outcome, error);
    if (status != SIRIUS_SUCCESS || result.batches.empty()) return status;
    auto& batch    = result.batches.front();
    *out           = *batch;
    batch->release = nullptr;
    result.batches.pop_front();
    return sirius_status{SIRIUS_SUCCESS};
  });
}

void sirius_batch_reader_destroy(sirius_batch_reader* reader) noexcept { delete reader; }

namespace {

template <typename T, auto Read>
int read_stream(ArrowArrayStream* stream, T* out) noexcept
{
  if (out) *out = {};
  if (!stream || !stream->release) return EINVAL;
  auto* reader = static_cast<sirius_batch_reader*>(stream->private_data);
  sirius_error_destroy(std::exchange(reader->error, nullptr));
  return sirius::c_api::arrow_status(Read(reader, out, &reader->error));
}

const char* get_last_error(ArrowArrayStream* stream) noexcept
{
  if (!stream || !stream->release) return nullptr;
  const auto* error = static_cast<sirius_batch_reader*>(stream->private_data)->error;
  return error ? sirius_error_message(error) : nullptr;
}

void release_stream(ArrowArrayStream* stream) noexcept
{
  if (!stream || !stream->release) return;
  auto* reader = static_cast<sirius_batch_reader*>(stream->private_data);
  *stream      = {};
  sirius_batch_reader_destroy(reader);
}

}  // namespace

sirius_status sirius_batch_reader_into_arrow_stream(sirius_batch_reader** reader,
                                                    ArrowArrayStream* out,
                                                    sirius_error** error) noexcept
{
  using namespace sirius::c_api;
  if (out) *out = {};
  return invoke(error, [&] {
    if (!reader || !*reader || !out) {
      return fail(SIRIUS_INVALID_ARGUMENT, "A batch reader and stream output are required", error);
    }
    *out = {read_stream<ArrowSchema, sirius_batch_reader_get_schema>,
            read_stream<ArrowArray, sirius_batch_reader_next>,
            get_last_error,
            release_stream,
            std::exchange(*reader, nullptr)};
    return sirius_status{SIRIUS_SUCCESS};
  });
}

struct sirius_execution_report {
  std::string output_name;
  uint64_t rows    = 0;
  uint64_t batches = 0;
};

struct sirius_execution {
  std::shared_ptr<duckdb::SiriusContext> runtime;
  std::shared_ptr<sirius::output::arrow_result_state> result;
  std::unique_ptr<sirius_execution_report> report;
  // Destroyed first. Its destructor requests stop and joins before the worker's state is freed.
  std::jthread worker;
};

sirius_status sirius::c_api::start_observing_batches(
  sirius_prepared_plan** prepared,
  sirius_execution** out_execution,
  sirius_batch_reader** out_reader,
  sirius_error** error,
  op::arrow_batch_observer observe,
  output::host_buffer_allocator allocate) noexcept
{
  using namespace sirius;
  using namespace sirius::c_api;
  if (out_execution) *out_execution = nullptr;
  if (out_reader) *out_reader = nullptr;
  return invoke(error, [&] {
    if (!prepared || !*prepared || !out_execution) {
      return fail(
        SIRIUS_INVALID_ARGUMENT, "A prepared plan and an execution output are required", error);
    }
    const bool materialize =
      (*prepared)->root.delivery == planner::output_delivery::materialized_host_arrow;
    if (materialize && !out_reader) {
      return fail(SIRIUS_INVALID_ARGUMENT, "Materialized delivery requires a reader output", error);
    }
    std::unique_ptr<sirius_prepared_plan> plan(std::exchange(*prepared, nullptr));
    auto options =
      std::make_shared<const operator_params>(plan->engine->get_config().get_operator_params());

    auto execution               = std::make_unique<sirius_execution>();
    const auto& output           = std::get<plan::output>(plan->root.plan_node.value);
    execution->report            = std::make_unique<sirius_execution_report>(output.name);
    execution->runtime           = plan->engine;
    execution->result            = std::make_shared<arrow_result_state>();
    execution->result->accepting = materialize;
    auto graph                   = planner::lower_prepared_plan(plan->root,
                                              *options,
                                              *plan->engine,
                                              execution->result,
                                              std::move(observe),
                                              std::move(allocate));
    std::unique_ptr<sirius_batch_reader> reader;
    if (materialize) {
      reader = std::make_unique<sirius_batch_reader>(
        plan->engine, execution->result, plan::acquire(plan->plan->root.get()));
    }
    sirius_engine::execution_inputs inputs{.operator_options = std::move(options),
                                           .fuse_merges      = false};
    execution->worker =
      std::jthread([state = execution.get(), graph = std::move(graph), inputs = std::move(inputs)](
                     std::stop_token stop) mutable {
        arrow_execution_outcome outcome;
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
    if (materialize) { *out_reader = reader.release(); }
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
                                    sirius_execution_report** out_report,
                                    sirius_error** error) noexcept
{
  using namespace sirius::c_api;
  if (out_report) *out_report = nullptr;
  return invoke(error, [&] {
    if (!execution || !*execution || !out_report) {
      return fail(SIRIUS_INVALID_ARGUMENT, "An execution and report output are required", error);
    }
    std::unique_ptr<sirius_execution> state(std::exchange(*execution, nullptr));
    state->worker.join();
    const auto status = result_status(*state->result->outcome, error);
    if (status != SIRIUS_SUCCESS) return status;
    state->report->rows    = state->result->rows.load(std::memory_order_relaxed);
    state->report->batches = state->result->batch_count.load(std::memory_order_relaxed);
    *out_report            = state->report.release();
    return sirius_status{SIRIUS_SUCCESS};
  });
}

void sirius_execution_destroy(sirius_execution* execution) noexcept { delete execution; }

const char* sirius_execution_report_output_name(const sirius_execution_report* report) noexcept
{
  return report ? report->output_name.c_str() : nullptr;
}

uint64_t sirius_execution_report_rows(const sirius_execution_report* report) noexcept
{
  return report ? report->rows : 0;
}

uint64_t sirius_execution_report_batches(const sirius_execution_report* report) noexcept
{
  return report ? report->batches : 0;
}

void sirius_execution_report_destroy(sirius_execution_report* report) noexcept { delete report; }
