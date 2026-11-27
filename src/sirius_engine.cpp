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

#include "sirius_engine.hpp"

#include "duckdb/execution/execution_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/parallel/thread_context.hpp"
#include "log/logging.hpp"
#include "op/scan/gpu_ingestible.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_cte.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_operator_type.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline_converter.hpp"
#include "pipeline/sirius_plan_printer.hpp"
#include "planner/gpu_admission.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "telemetry-bridge/gen/quent.hpp"
#include "telemetry/nvtx.hpp"

#ifdef SIRIUS_WITH_MELD_UNITS
#include "meld/meld_units_pass.hpp"
#endif

#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace sirius {

namespace {

// Walks the live plan rather than the query index: on a failed start the engine never receives
// the index, while the plan still names every scan whose descriptors must be retired.
void finish_scan_preparation(op::sirius_physical_operator const* plan) noexcept
{
  if (!plan) return;
  planner::for_each_gpu_scan(*plan, [](op::sirius_physical_operator const& source) {
    if (auto const* scan = dynamic_cast<op::scan::sirius_gpu_scan_operator const*>(&source))
      scan->get_ingestible().finish_preparation();
  });
}

/// Select the GPU subset this query is admitted with: gpus_per_query caps the fleet, and
/// within that cap a non-zero admission_bytes_per_gpu narrows further by estimated scan
/// bytes. With neither set, every active GPU is used.
std::vector<int> compute_admission_gpu_ids(const op::sirius_physical_operator& plan,
                                           std::vector<int> gpu_ids,
                                           const sirius_config& config,
                                           const operator_params& op_params)
{
  auto const bpg = op_params.admission_bytes_per_gpu;

  gpu_ids           = planner::apply_gpu_cap(std::move(gpu_ids), config.gpus_per_query());
  auto const n_gpus = static_cast<int>(gpu_ids.size());
  // On a single GPU the estimate cannot change the allocation, so it is computed only when DEBUG
  // logging is on: the `[gpu_alloc] estimated` line is how the estimate is checked against real
  // scan sizes, and single-GPU hosts are where that check usually runs. The plan generator
  // collected the scans' admission hints under the same condition.
  if (!planner::admission_estimate_needed(
        bpg, gpu_ids.size(), sirius::log::get_sink()->should_log(sirius::log::level::debug))) {
    return gpu_ids;
  }

  std::vector<const op::sirius_physical_operator*> scans;
  planner::collect_gpu_scans(plan, scans);
  std::vector<planner::scan_estimate> estimates;
  estimates.reserve(scans.size());
  std::size_t scans_with_table_rows   = 0;
  std::size_t scans_with_known_widths = 0;
  op::scan::scan_admission_hint const no_hint{};
  for (auto const* scan : scans) {
    // The plan generator stamped each GPU scan with the table function's unfiltered row count
    // and any column widths its source could state (see scan_admission_hint). Rows never drop
    // below the planner estimate; widths only replace the configured variable-width average.
    // The hint also lists the columns the scan reads only for pushed-down filters, which it
    // decodes but does not output.
    auto const* gpu_scan = dynamic_cast<const op::scan::sirius_gpu_scan_operator*>(scan);
    auto const& hint     = gpu_scan != nullptr ? gpu_scan->admission_hint() : no_hint;
    if (hint.unfiltered_rows.has_value()) { ++scans_with_table_rows; }
    if (std::ranges::any_of(hint.column_widths,
                            [](auto const& width) { return width.has_value(); }) ||
        std::ranges::any_of(hint.filter_only_columns,
                            [](auto const& column) { return column.width.has_value(); })) {
      ++scans_with_known_widths;
    }

    auto const rows = planner::admission_row_count(
      static_cast<uint64_t>(scan->estimated_cardinality), hint.unfiltered_rows);
    auto const bytes_per_row =
      planner::scan_bytes_per_row(scan->types, hint, op_params.avg_variable_column_bytes);
    estimates.push_back({rows, bytes_per_row});
  }

  // nullopt means at least one scan carried no usable row estimate; admit the full capped
  // fleet rather than size the query from what is left.
  auto const total_bytes = planner::total_scan_bytes(estimates);
  if (!total_bytes.has_value()) { return gpu_ids; }

  auto const k = planner::gpu_count_for_bytes(*total_bytes, bpg, n_gpus);
  if (n_gpus > 1) {
    SIRIUS_LOG_INFO("[gpu_alloc] estimated {} MiB over {} scan(s) -> {} of {} GPU(s)",
                    *total_bytes / (1024 * 1024),
                    scans.size(),
                    k,
                    n_gpus);
  } else {
    // Nothing was decided: the same line, as a diagnostic.
    SIRIUS_LOG_DEBUG("[gpu_alloc] estimated {} MiB over {} scan(s) -> {} of {} GPU(s)",
                     *total_bytes / (1024 * 1024),
                     scans.size(),
                     k,
                     n_gpus);
  }
  SIRIUS_LOG_DEBUG(
    "[gpu_alloc] estimate sources: {} of {} scan(s) sized from the table's unfiltered row count, "
    "{} with column widths from Parquet footers or table statistics",
    scans_with_table_rows,
    scans.size(),
    scans_with_known_widths);
  if (static_cast<int>(gpu_ids.size()) > k) { gpu_ids.resize(static_cast<size_t>(k)); }
  return gpu_ids;
}

std::shared_ptr<const telemetry::telemetry_context> get_telemetry_context_from_client_context(
  duckdb::ClientContext& context)
{
  if (not context.registered_state) {
    throw invalid_input_exception("Sirius context is not registered.");
  }

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (not sirius_ctx or not sirius_ctx->is_initialized()) {
    throw invalid_input_exception("Sirius context is not initialized.");
  }

  return sirius_ctx->get_telemetry_context();
}

}  // namespace

sirius_engine::sirius_engine(duckdb::ClientContext& context,
                             sirius::query_id_t query_id,
                             const std::optional<std::string>& query_label,
                             const std::optional<std::string>& session_label)
  : context(context),
    query_id_(query_id),
    telemetry_context_(get_telemetry_context_from_client_context(this->context)),
    query_handle_(telemetry_context_->context()
                    .query_observer()
                    ->handle()
                    .init({
                      .instance_name  = query_label.value_or("unnamed_query"),
                      .query_group_id = quent::query_group::QueryGroupId(
                        telemetry_context_->query_group_id_for(session_label)),
                    })
                    .into_dynamic())
{
}

sirius_engine::~sirius_engine()
{
  // The engine is the execution owner of the physical plan. Retire asynchronous users here,
  // including partially initialized executions, before member destruction can release operators.
  cancel_dynamic_filter_publications();
  if (auto runtime = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
      runtime && runtime->is_initialized()) {
    try {
      runtime->retire_query_work(query_id_,
                                 duckdb::SiriusContext::query_retirement_mode::cancelled);
      finish_scan_preparation(sirius_physical_plan.get());
    } catch (...) {
      // The registry retains the plan if retirement fails. Do not free resources whose
      // borrowers cannot be proved idle; the shutdown path retires them after worker joins.
      runtime->mark_runtime_unavailable();
    }
  }
  try {
    query_handle_.finished();
  } catch (std::exception const& e) {
    log::log_noexcept([&] { SIRIUS_LOG_ERROR("query telemetry finish failed: {}", e.what()); });
  }
}

void sirius_engine::quiesce_plan_users()
{
  if (plan_users_quiescent_) return;
  if (auto ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state")) {
    ctx->retire_query_work(query_id_, duckdb::SiriusContext::query_retirement_mode::cancelled);
    // The handler's error callback sees only the query's first error. A finalize that failed
    // after it may still be a fatal device error, which must mark the runtime unavailable.
    if (query_) {
      pipeline::report_finalize_failures(
        query_->get_pipelines(), ctx->get_query_lifecycle_registry(), query_id_);
    }
  }
  finish_scan_preparation(sirius_physical_plan.get());
  plan_users_quiescent_ = true;
}

void sirius_engine::reset()
{
  quiesce_plan_users();
  // Before the plan: the query indexes it, so it must not outlive a plan swap.
  query_.reset();
  sirius_physical_plan = nullptr;
  sirius_owned_plan.reset();
  sirius_root_pipelines.clear();
  root_pipeline_idx = 0;
  total_pipelines   = 0;
  sirius_pipelines.clear();
  new_scheduled.clear();
}

void sirius_engine::cancel_tasks()
{
  cancel_dynamic_filter_publications();
  sirius_pipelines.clear();
  sirius_root_pipelines.clear();
}

void sirius_engine::cancel_dynamic_filter_publications() noexcept
{
  if (!query_) { return; }
  auto cancel = [](op::sirius_physical_operator* candidate) noexcept {
    if (auto* join = dynamic_cast<op::sirius_physical_hash_join*>(candidate)) {
      join->cancel_dynamic_filter_publication();
    }
  };
  for (auto const& pipeline : query_->get_pipelines()) {
    cancel(pipeline->get_source().get());
    cancel(pipeline->get_sink().get());
    for (auto const& op_ref : pipeline->operators) {
      cancel(&op_ref.get());
    }
  }
}

bool sirius_engine::has_result_collector()
{
  return sirius_physical_plan->type == op::SiriusPhysicalOperatorType::RESULT_COLLECTOR;
}

duckdb::unique_ptr<duckdb::QueryResult> sirius_engine::get_result()
{
  D_ASSERT(has_result_collector());
  if (!sirius_physical_plan) { throw invalid_input_exception("sirius_physical_plan is NULL"); }

  auto& result_collector =
    sirius_physical_plan.get()->Cast<op::sirius_physical_materialized_collector>();
  duckdb::unique_ptr<duckdb::QueryResult> res = result_collector.get_result();
  return res;
}

void sirius_engine::initialize(duckdb::unique_ptr<op::sirius_physical_operator> plan)
{
  SIRIUS_LOG_DEBUG("Initializing sirius_engine");
  reset();
  sirius_owned_plan = std::shared_ptr<op::sirius_physical_operator>(plan.release());
  if (auto runtime = context.registered_state->Get<duckdb::SiriusContext>("sirius_state")) {
    runtime->get_query_lifecycle_registry().retain_resources(query_id_, sirius_owned_plan);
  }
  initialize_internal(*sirius_owned_plan);
}

void sirius_engine::execute()
{
  nvtx_scoped_range nvtx_range{"sirius::query"};
  query_handle_.executing();

  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (sirius_ctx == nullptr) {
    throw invalid_input_exception("Sirius context is not initialized.");
  }

  // Quent mints its own UUID for the query and its Init struct takes no caller-supplied id, so
  // telemetry stays UUID-native while the engine uses the numeric window id. Emit the mapping
  // once so log lines (keyed by query id) and telemetry (keyed by UUID) can be joined.
  auto const telemetry_uuid = query_handle_.id().raw();
  SIRIUS_LOG_INFO("query {} telemetry_query={:016x}{:016x}",
                  query_id_,
                  telemetry_uuid.high_bits,
                  telemetry_uuid.low_bits);

  // This query's completion signal. Owned here, shared down to every task via its pipeline's
  // global state, so no cross-query subsystem holds a "current query" handler.
  completion_handler_ = sirius_ctx->window_completion(query_id_);
  if (!completion_handler_) {
    throw std::logic_error("execution requires a live window completion handler");
  }
  auto* registry                       = &sirius_ctx->get_query_lifecycle_registry();
  completion_handler_->execution_owner = std::this_thread::get_id();
  auto future                          = completion_handler_->get_awaitable();

  plan_users_quiescent_ = false;
  // Create the query with the pipelines. It is owned here, alongside the plan it indexes.
  try {
    completion_handler_->run_startup([&] {
      query_ = sirius_ctx->create_query(std::move(new_scheduled),
                                        query_id_,
                                        completion_handler_,
                                        telemetry::query_telemetry_info{
                                          .telemetry_query_id = telemetry_uuid,
                                          .worker_id = telemetry_context_->worker_id().raw(),
                                          .query_id  = query_id_,
                                        },
                                        [&client = context] { return client.IsInterrupted(); });
      sirius_ctx->get_task_scheduler().start_query(*query_);
      sirius_ctx->get_scan_manager().start_preparation(query_id_);
    });
  } catch (...) {
    // Prepare/start failures and asynchronous failures compete for the same terminal winner.
    completion_handler_->report_error(std::current_exception());
  }
  try {
    sirius_ctx->get_scan_manager().await_query_completion(
      query_id_, future, [&client = context, sirius_ctx] {
        if (client.IsInterrupted()) return true;
        if (sirius_ctx->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE)
          sirius_ctx->throw_runtime_unavailable();
        return false;
      });
    if (sirius_ctx->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE)
      sirius_ctx->throw_runtime_unavailable();
    sirius_ctx->retire_query_work(query_id_,
                                  duckdb::SiriusContext::query_retirement_mode::completed);
    // No finish transition is running past the work barrier. One that failed after success was
    // signalled had its report dropped, so it fails the query here.
    if (query_) { pipeline::rethrow_finalize_failure(query_->get_pipelines()); }
    finish_scan_preparation(sirius_physical_plan.get());
    plan_users_quiescent_ = true;
  } catch (const std::exception& e) {
    registry->report_failure(std::current_exception(), query_id_);
    log::log_noexcept([&] { SIRIUS_LOG_ERROR("Error executing query: {}", e.what()); });
    cancel_dynamic_filter_publications();
    // Retire asynchronous borrowers before the execution window can release repositories.
    quiesce_plan_users();
    throw;
  } catch (...) {
    registry->report_failure(std::current_exception(), query_id_);
    log::log_noexcept([&] { SIRIUS_LOG_ERROR("Unknown error executing query"); });
    cancel_dynamic_filter_publications();
    quiesce_plan_users();
    throw;
  }

  // All tasks completed — operators and pipelines are still alive here.
  // Warn about any intermediate operators that were never finalized.
  if (query_) {
    for (const auto& pipeline : query_->get_pipelines()) {
      for (const auto& op_ref : pipeline->get_operators()) {
        const auto& op = op_ref.get();
        if (!op.finalized.load()) {
          SIRIUS_LOG_WARN("[execute] operator '{}' (id={}) was not finalized",
                          op.get_name(),
                          op.get_operator_id());
        }
      }
    }
  }
}

void sirius_engine::initialize_internal(op::sirius_physical_operator& plan)
{
  auto sirius_ctx_ptr = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!sirius_ctx_ptr) {
    throw invalid_input_exception(
      "Sirius context is not initialized. Check that SIRIUS_DISABLE is not set "
      "and review extension loading logs for errors.");
  }

  query_handle_.planning();

  sirius_physical_plan = &plan;

  std::vector<int> gpu_ids;
  for (auto const* space : sirius_ctx_ptr->get_memory_manager().get_memory_spaces_for_tier(
         cucascade::memory::Tier::GPU)) {
    if (space != nullptr) { gpu_ids.push_back(space->get_device_id()); }
  }
  std::sort(gpu_ids.begin(), gpu_ids.end());
  gpu_ids.erase(std::unique(gpu_ids.begin(), gpu_ids.end()), gpu_ids.end());

  // Admit the query here, before anything downstream is built, so that the build context,
  // partition->GPU routing and the scan round-robin all derive from this one list. Order
  // matters: task_creator holds it, and create_query later reads it back for scan_manager.
  auto query_operator_params      = duckdb::query_operator_options(context);
  auto const full_gpu_count       = gpu_ids.size();
  std::vector<int> active_gpu_ids = compute_admission_gpu_ids(
    plan, std::move(gpu_ids), sirius_ctx_ptr->get_config(), *query_operator_params);
  sirius_ctx_ptr->get_task_creator().set_active_gpu_ids(query_id_, active_gpu_ids, full_gpu_count);
  // A scan may have built state at plan time for GPUs the estimate has now left out.
  planner::for_each_gpu_scan(plan, [&](op::sirius_physical_operator const& source) {
    if (auto const* scan = dynamic_cast<op::scan::sirius_gpu_scan_operator const*>(&source))
      scan->get_ingestible().set_admitted_gpus(active_gpu_ids);
  });
  try {
    std::string gpu_list;
    for (auto id : active_gpu_ids) {
      if (!gpu_list.empty()) { gpu_list += ", "; }
      gpu_list += std::to_string(id);
    }
    SIRIUS_LOG_INFO("[gpu_alloc] query allocated {} GPU(s): [{}]", active_gpu_ids.size(), gpu_list);
  } catch (...) {  // best-effort observability
  }

  // Create the plan-time context with one immutable snapshot of query policy.
  const pipeline::pipeline_build_context build_ctx{sirius_ctx_ptr->get_telemetry_context(),
                                                   std::move(active_gpu_ids),
                                                   std::move(query_operator_params)};

#ifdef SIRIUS_WITH_MELD_UNITS
  if (duckdb::Value meld_units; context.TryGetCurrentSetting("meld_units", meld_units) &&
                                !meld_units.IsNull() && meld_units.GetValue<bool>()) {
    sirius::meld::place_meld_units(*sirius_physical_plan);
  }
#endif
  sirius::planner::sirius_physical_plan_generator::set_parent_ops(*sirius_physical_plan,
                                                                  /*parent=*/nullptr);
  sirius::planner::sirius_physical_plan_generator::mark_fusable_merge_pipelines(
    context, *sirius_physical_plan);

  // Build meta-pipeline tree from operator plan
  pipeline::sirius_pipeline_build_state state;
  auto root_pipeline = std::make_shared<pipeline::sirius_meta_pipeline>(build_ctx, state, nullptr);
  root_pipeline->build(*sirius_physical_plan);
  root_pipeline->ready();
  root_pipeline->get_pipelines(sirius_root_pipelines, false);
  root_pipeline_idx = 0;

  // Convert meta-pipelines into execution-ready pipelines
  pipeline::sirius_pipeline_converter converter(build_ctx);
  auto result = converter.convert(*root_pipeline);

  auto repo_manager = sirius_ctx_ptr->get_data_repository_manager(query_id_);
  if (!repo_manager) {
    throw sirius::internal_exception(
      "sirius_engine::initialize_internal: no data repository manager registered for query {}; "
      "the engine must run inside a SiriusContext execution window",
      query_id_);
  }

  // Materialize plan-time wiring descriptors into runtime repositories and ports.
  pipeline::materialize_repository_wiring(result.repository_wirings, *repo_manager);

  new_scheduled   = std::move(result.scheduled_pipelines);
  total_pipelines = result.meta_pipeline_count;

  // Collect all pipelines for progress tracking
  root_pipeline->get_pipelines(sirius_pipelines, true);
  SIRIUS_LOG_DEBUG("total_pipelines = {}", sirius_pipelines.size());

  // Auto-log the enriched query plan
  pipeline::sirius_plan_printer plan_printer(new_scheduled);
  SIRIUS_LOG_INFO("Query Plan:\n{}", plan_printer.render());
}

}  // namespace sirius
