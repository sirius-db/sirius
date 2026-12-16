// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/error_internal.hpp"
#include "c_api/execution_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "data/data_batch_utils.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/prepared_plan_lowering.hpp"
#include "sirius_engine.hpp"

#include <atomic>
#include <exception>
#include <optional>
#include <thread>
#include <utility>

namespace sirius::c_api {
namespace {

struct execution_counts {
  std::atomic<uint64_t> rows{0};
  std::atomic<uint64_t> batches{0};
};

// The terminal operator is the seam for installing a result producer when readers are available.
// Keep counts only, so completed batches do not occupy query memory until the host calls wait.
class discard_sink final : public op::sirius_physical_operator {
 public:
  discard_sink(duckdb::unique_ptr<op::sirius_physical_operator> input,
               std::shared_ptr<execution_counts> counts,
               batch_observer observe)
    : sirius_physical_operator(op::SiriusPhysicalOperatorType::C_API_DISCARD_SINK,
                               input->types,
                               input->estimated_cardinality),
      counts_(std::move(counts)),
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
      rows += get_cudf_table_view(batch).num_rows();
      if (observe_) observe_(batch, stream, stop_);
    }
    counts_->rows.fetch_add(rows, std::memory_order_relaxed);
    counts_->batches.fetch_add(input.get_data_batches().size(), std::memory_order_relaxed);
  }

  std::size_t no_history_peak_memory_estimate(const op::input_stats&) const override { return 0; }

 private:
  std::shared_ptr<execution_counts> counts_;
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

}  // namespace
}  // namespace sirius::c_api

struct sirius_execution {
  std::shared_ptr<duckdb::SiriusContext> runtime;
  std::shared_ptr<sirius::c_api::execution_counts> counts;
  std::exception_ptr exception;
  std::optional<sirius::transparent::failure_cause> failure;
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
    execution->counts  = std::make_shared<execution_counts>();
    auto graph =
      duckdb::make_uniq<discard_sink>(std::move(lowered), execution->counts, std::move(observe));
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
          state->failure = std::move(window).finish().failure();
          if (!state->failure) state->exception = std::move(execution_error);
        } catch (...) {
          state->exception = std::current_exception();
        }
      });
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
    if (state->exception) std::rethrow_exception(state->exception);
    if (state->failure) {
      return fail(execution_status(state->failure->cause), state->failure->detail, error);
    }
    *out_report = {state->counts->rows.load(std::memory_order_relaxed),
                   state->counts->batches.load(std::memory_order_relaxed)};
    return sirius_status{SIRIUS_SUCCESS};
  });
}

void sirius_execution_destroy(sirius_execution* execution) noexcept { delete execution; }
