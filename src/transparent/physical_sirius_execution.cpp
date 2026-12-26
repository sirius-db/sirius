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

#include "transparent/physical_sirius_execution.hpp"

#include "log/logging.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius_context.hpp"
#include "sirius_interface.hpp"
#include "sirius_sql_rewrite.hpp"
#include "transparent/read_view_registry.hpp"
#if defined(SIRIUS_PAIMON_NATIVE_SCAN)
#include "transparent/paimon_trace.hpp"
#endif
#include "transparent/sirius_optimizer_extension.hpp"
#include "util/duckdb_error_message.hpp"

#include <duckdb/common/enums/statement_type.hpp>
#include <duckdb/execution/executor.hpp>
#include <duckdb/execution/operator/helper/physical_result_collector.hpp>
#include <duckdb/execution/operator/helper/physical_result_sink.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/main/buffered_data/batched_buffered_data.hpp>
#include <duckdb/main/buffered_data/simple_buffered_data.hpp>
#include <duckdb/main/client_config.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/main/query_result.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/planner.hpp>

#include <chrono>
#include <optional>
#include <thread>

namespace sirius::transparent {

// A settled result and the scan that drains it. The scan pins the blocks behind
// the chunk it last returned; as the last member, it releases them before the
// collection is destroyed.
struct materialized_result {
  explicit materialized_result(duckdb::unique_ptr<duckdb::QueryResult> settled)
    : query_result(std::move(settled)), collection(query_result->Collection())
  {
    collection.InitializeScan(scan, duckdb::ColumnDataScanProperties::ALLOW_ZERO_COPY);
  }

  duckdb::unique_ptr<duckdb::QueryResult> query_result;
  duckdb::ColumnDataCollection& collection;
  duckdb::ColumnDataScanState scan;
};

// ---------------------------------------------------------------------------
// Global source state — owns the sirius_interface and the materialized result.
// ---------------------------------------------------------------------------
struct SiriusGlobalSourceState : public duckdb::GlobalSourceState {
  duckdb::unique_ptr<sirius::sirius_interface> iface;
  // Empty until the query has run, on the GPU or as a CPU replay.
  std::optional<materialized_result> result;
  duckdb::SiriusContext* sirius_context = nullptr;
  bool finished                         = false;
  // The CPU plan built for this fallback when the stashed one came from a rewritten logical plan
  // (see plan_without_rewrites). Declared before the executor that runs it, so it outlives it.
  duckdb::shared_ptr<duckdb::PreparedStatementData> cpu_replanned;
  // Private executor for the CPU fallback plan (see run_cpu_fallback_plan). Kept
  // alive here so the materialized result's backing pipelines outlive GetData.
  duckdb::unique_ptr<duckdb::Executor> cpu_executor;

  duckdb::idx_t MaxThreads() override { return 1; }
};

// Run a stored DuckDB CPU plan on a private Executor. Reusing the outer query's
// ClientContext (not a fresh Connection) keeps it on the same transaction and MVCC
// snapshot, including this transaction's uncommitted writes. Returns a materialized
// result; throws if the CPU plan itself fails.
// DuckDB v2 shares cancellation state between executors, but not their errors:
// the outer query can report Interrupted before receiving the nested error (#2145).
// The nested error is recorded on the connection, whose QueryEnd reports it instead.
duckdb::unique_ptr<duckdb::QueryResult> run_cpu_fallback_plan(
  duckdb::ClientContext& client,
  duckdb::PreparedStatementData& cpu_prepared,
  duckdb::unique_ptr<duckdb::Executor>& out_executor)
{
  auto collector = duckdb::PhysicalResultCollector::GetResultCollector(client, cpu_prepared);
  D_ASSERT(collector->type == duckdb::PhysicalOperatorType::RESULT_COLLECTOR);
  auto& sink = collector->Cast<duckdb::PhysicalResultSink>();
  duckdb::ResultFormatContext format_context{
    cpu_prepared.types, cpu_prepared.names, client.GetClientProperties(), sink.ordering};
  // Decide retention before scheduling so nested producers never wait on the
  // outer query to consume their result.
  duckdb::shared_ptr<duckdb::BufferedData> buffer;
  if (sink.ordering == duckdb::ResultOrdering::BATCH_INDEX_ORDERED) {
    buffer = duckdb::make_shared_ptr<duckdb::BatchedBufferedData>(
      client, duckdb::ResultLifetime::RETAINED, std::move(format_context), nullptr);
  } else {
    buffer = duckdb::make_shared_ptr<duckdb::SimpleBufferedData>(
      client, duckdb::ResultLifetime::RETAINED, std::move(format_context), nullptr);
  }
  sink.SetResultBuffer(buffer);

  // Suppress profiling for the nested run: it shares the context's single
  // QueryProfiler with the outer query, so letting it re-initialize would corrupt
  // the outer profile. No-op when profiling is already off. Restored on every path.
  auto& client_config              = duckdb::ClientConfig::GetConfig(client);
  const bool saved_enable_profiler = client_config.enable_profiler;
  client_config.enable_profiler    = false;

  out_executor   = duckdb::make_uniq<duckdb::Executor>(client);
  auto& executor = *out_executor;
  try {
    executor.SetResultBuffer(buffer);
    executor.Initialize(std::move(collector));
    duckdb::QueryResultState exec_result;
    while (!duckdb::IsTerminal(exec_result = executor.ExecuteTask())) {
      if (exec_result == duckdb::QueryResultState::BLOCKED) { executor.WaitForTask(); }
    }
    if (executor.HasError()) { executor.ThrowException(); }
    auto result = executor.GetResult();
    // Pipeline completion precedes task destruction. Drain workers before the
    // private executor can be released, as DuckDB does in query cleanup.
    executor.CancelTasks();
    client_config.enable_profiler = saved_enable_profiler;
    return result;
  } catch (...) {
    // Record the error before this task ends: DuckDB drains it before QueryEnd reads it.
    if (executor.HasError()) {
      try {
        if (auto state = duckdb::get_sirius_connection_state(client)) {
          state->record_cpu_replay_error(executor.GetError(), client.GetCurrentQuery());
        }
      } catch (...) {
        // Recording is best effort; the replay's error still propagates below.
      }
    }
    // Drain any still-registered tasks before the executor is destroyed
    // (~Executor asserts executor_tasks == 0), then restore profiling.
    executor.CancelTasks();
    client_config.enable_profiler = saved_enable_profiler;
    throw;
  }
}

// DuckDB's own CPU plan of @p sql, for a fallback whose stashed plan was built from a logical
// plan the pre-optimize hook had rewritten for the GPU. The internal-query guard keeps that hook
// out, so the plan has none of its rewrites. It also lacks the Parquet footer statistics the hook
// gives every other plan, with GPU execution on or off.
//
// Returns null when @p sql cannot stand in for the statement: it is not one plain SELECT (an
// EXECUTE of a prepared statement, for one), it has parameters, it fails to plan, or its result
// types differ from @p stashed. The caller then runs the stashed plan, which returns the same rows.
duckdb::shared_ptr<duckdb::PreparedStatementData> plan_without_rewrites(
  duckdb::ClientContext& client,
  std::string const& sql,
  duckdb::PreparedStatementData const& stashed)
{
  if (sql.empty()) { return nullptr; }
  try {
    duckdb::SiriusContext::InternalQueryGuard guard(client);
    duckdb::Parser parser(client);
    parser.ParseQuery(sql);
    if (parser.statements.size() != 1 ||
        parser.statements[0]->type != duckdb::StatementType::SELECT_STATEMENT) {
      return nullptr;
    }
    duckdb::Planner planner(client);
    planner.CreatePlan(std::move(parser.statements[0]));
    if (!planner.plan || !planner.properties.bound_all_parameters || !planner.value_map.empty() ||
        planner.types != stashed.types) {
      return nullptr;
    }
    duckdb::Optimizer optimizer(*planner.binder, client);
    auto logical_plan = optimizer.Optimize(std::move(planner.plan));

    auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
      duckdb::StatementType::SELECT_STATEMENT);
    prepared->types      = planner.types;
    prepared->names      = planner.names;
    prepared->properties = planner.properties;
    duckdb::PhysicalPlanGenerator physical_planner(client);
    prepared->physical_plan = physical_planner.Plan(std::move(logical_plan));
    return prepared;
  } catch (duckdb::InterruptException&) {
    throw;
  } catch (std::exception& e) {
    SIRIUS_LOG_INFO("Transparent execution: CPU fallback keeps the rewritten plan: {}",
                    sirius::sanitized_message(e));
    return nullptr;
  }
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------
PhysicalSiriusExecution::PhysicalSiriusExecution(
  duckdb::PhysicalPlan& physical_plan,
  duckdb::unique_ptr<duckdb::LogicalOperator> logical_plan,
  candidate_origin logical_plan_origin,
  std::optional<sirius::op::scan::logical_bound_read_view_capture> logical_original_views,
  std::vector<sirius::op::scan::bound_read_view> physical_original_views,
  std::string query_sql,
  duckdb::vector<duckdb::LogicalType> types,
  duckdb::vector<duckdb::Identifier> names,
  duckdb::shared_ptr<duckdb::PreparedStatementData> cpu_fallback_prepared,
  plan_source_policy source_policy,
  duckdb::idx_t estimated_cardinality,
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> validated_sirius_plan,
  std::uint64_t validated_plan_pin_epoch,
  std::optional<uint64_t> captured_transaction_id,
  std::shared_ptr<sirius::planner::delim_cte_proofs const> cte_reader_proofs,
  std::uint64_t validated_distributed_query,
  bool plan_rewritten)
  : duckdb::PhysicalOperator(
      physical_plan, PhysicalSiriusExecution::TYPE, std::move(types), estimated_cardinality),
    logical_plan_(std::move(logical_plan)),
    logical_plan_origin_(logical_plan_origin),
    cte_reader_proofs_(std::move(cte_reader_proofs)),
    logical_original_views_(std::move(logical_original_views)),
    physical_original_views_(std::move(physical_original_views)),
    query_sql_(std::move(query_sql)),
    result_names_(std::move(names)),
    cpu_fallback_prepared_(std::move(cpu_fallback_prepared)),
    plan_rewritten_(plan_rewritten),
    source_policy_(std::move(source_policy)),
    captured_transaction_id_(captured_transaction_id),
    validated_sirius_plan_(std::move(validated_sirius_plan)),
    validated_plan_pin_epoch_(validated_plan_pin_epoch),
    validated_distributed_query_(validated_distributed_query)
{
}

// ---------------------------------------------------------------------------
// Source interface
// ---------------------------------------------------------------------------
duckdb::unique_ptr<duckdb::GlobalSourceState> PhysicalSiriusExecution::GetGlobalSourceState(
  duckdb::ClientContext& context) const
{
  auto state      = duckdb::make_uniq<SiriusGlobalSourceState>();
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto conn_state = duckdb::get_sirius_connection_state(context);
  auto query_label =
    conn_state ? conn_state->take_pending_query_label() : std::optional<std::string>{};
  auto session_label = conn_state ? conn_state->session_label() : std::optional<std::string>{};
  state->iface       = duckdb::make_uniq<sirius::sirius_interface>(
    context, std::move(query_label), std::move(session_label));
  state->sirius_context = sirius_ctx.get();
  return std::move(state);
}

duckdb::unique_ptr<duckdb::LocalSourceState> PhysicalSiriusExecution::GetLocalSourceState(
  duckdb::ExecutionContext& context, duckdb::GlobalSourceState& gstate) const
{
  return duckdb::make_uniq<duckdb::LocalSourceState>();
}

duckdb::SourceResultType PhysicalSiriusExecution::GetDataInternal(
  duckdb::ExecutionContext& context,
  duckdb::DataChunk& chunk,
  duckdb::OperatorSourceInput& input) const
{
  auto& state = input.global_state.Cast<SiriusGlobalSourceState>();
  if (state.finished) { return duckdb::SourceResultType::FINISHED; }

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  // A failed BEGIN can leave the physical operator alive in an unpolled
  // Submit result. Own the one-shot native plan on this task's stack.
  std::optional<duckdb::SiriusContext::AdmittedQuery> admitted;
  decltype(validated_sirius_plan_) native;
  if (!state.result && contains_paimon_scan(source_policy_)) {
    if (!state.sirius_context) throw duckdb::InvalidInputException("Missing Paimon runtime");
    auto prepared = state.sirius_context->prepare_paimon(context, *this);
    if (prepared) {
      admitted.emplace(std::move(*prepared));
      native = std::move(validated_sirius_plan_);
    } else {
      duckdb::SiriusContext::CpuFallbackGuard guard(context.client);
      state.result.emplace(
        run_cpu_fallback_plan(context.client, *cpu_fallback_prepared_, state.cpu_executor));
    }
  }
  auto& validated = native ? native : validated_sirius_plan_;
#else
  auto& validated = validated_sirius_plan_;
#endif

  // Lazy execution: run the GPU query on first GetData call.
  if (!state.result) {
    SIRIUS_LOG_INFO("Transparent GPU execution: executing query");
    if (state.sirius_context) { state.sirius_context->record_transparent_execution(); }

    // Attempt GPU execution. Any failure — a thrown exception or an error-carrying
    // result — is captured in gpu_error and routed to the CPU fallback below. The
    // result is fully materialized before the first Fetch, so falling back here
    // cannot duplicate rows.
    duckdb::unique_ptr<duckdb::QueryResult> result;
    duckdb::ErrorData gpu_error;
#if defined(SIRIUS_PAIMON_NATIVE_SCAN)
    std::shared_ptr<paimon_trace> events;
#endif
    bool gpu_failed                = false;
    bool runtime_unavailable_error = false;
    failure_cause failure;
    late_failure_trace failure_trace;
    bool non_rollbackable_state = false;
    std::shared_ptr<op::scan::test_injections const> injections;
    // The execution window: begin mutations and slot acquire in one scope on
    // this thread; finished (mandatory cleanup and release) below, before the
    // first Fetch exposes the result, so an abandoned result holds nothing.
    std::optional<duckdb::SiriusContext::StandaloneQueryScope> window;
    // Only the window knows which error won. Preserve it before formatting or cleanup can throw.
    auto capture_window_failure = [&] {
      if (!window) return;
      failure_trace.cause = window->failure().cause;
      if (failure_trace.cause == late_failure_cause::certificate) {
        op::scan::lake::note_statement_cause(context.client,
                                             op::scan::lake::reason::lake_certificate_mismatch);
      }
    };
    try {
      if (state.sirius_context) {
        state.sirius_context->observe_native_checkpoint_for_testing(context.client,
                                                                    "before_window");
        duckdb::Value pause_ms;
        if (context.client.TryGetCurrentSetting("sirius_test_pause_native_after_prepare_ms",
                                                pause_ms) &&
            !pause_ms.IsNull() && pause_ms.GetValue<uint64_t>() > 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms.GetValue<uint64_t>()));
        }
        duckdb::Value mark_unavailable;
        if (context.client.TryGetCurrentSetting(
              "sirius_test_mark_runtime_unavailable_before_window", mark_unavailable) &&
            !mark_unavailable.IsNull() && mark_unavailable.GetValue<bool>()) {
          state.sirius_context->mark_runtime_unavailable();
        }
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
        if (admitted) {
          window.emplace(std::move(*admitted), context.client, "transparent_execution");
        } else
#endif
        {
          window.emplace(*state.sirius_context, context.client, "transparent_execution");
        }
      }
      if (!validated && !logical_plan_ && query_sql_.empty()) {
        throw duckdb::ExecutorException(
          "Transparent GPU execution is missing the logical plan template");
      }

      // Build a minimal PreparedStatementData with the output schema.
      auto prepared = duckdb::make_shared_ptr<duckdb::PreparedStatementData>(
        cpu_fallback_prepared_ ? cpu_fallback_prepared_->statement_type
                               : duckdb::StatementType::SELECT_STATEMENT);
      if (cpu_fallback_prepared_) prepared->properties = cpu_fallback_prepared_->properties;
      prepared->types = types;
      prepared->names = result_names_;

      // One-shot by construction: the move empties the slot, so re-executions of the same
      // prepared operator fall through to the rebuild below.
      //
      // The validated plan was built in an earlier lifecycle-slot window and bakes in
      // pin-derived decisions (deferred metadata walks, compressed-materialization sidecars,
      // the plan-time cache-or-CPU refusals). pin/unpin take the slot so they cannot interleave
      // with a window, but they can land between two — so reuse the plan only while the pinned
      // registry is unchanged, and otherwise rebuild against what this window actually sees.
      duckdb::unique_ptr<sirius::op::sirius_physical_operator> sirius_plan;
      duckdb::Value read_view_injection;
      std::string read_view_injection_stage = "off";
      if (context.client.TryGetCurrentSetting("sirius_test_inject_read_view_mismatch",
                                              read_view_injection) &&
          !read_view_injection.IsNull()) {
        read_view_injection_stage = read_view_injection.ToString();
      }
      if (validated) {
        duckdb::Value inject_registry_change;
        if (state.sirius_context &&
            context.client.TryGetCurrentSetting("sirius_test_inject_pin_registry_change",
                                                inject_registry_change) &&
            !inject_registry_change.IsNull() && inject_registry_change.GetValue<bool>()) {
          state.sirius_context->get_scan_manager().bump_pin_registry_epoch_for_testing();
        }
        auto const planned_epoch = validated_plan_pin_epoch_;
        auto const current_epoch = state.sirius_context
                                     ? state.sirius_context->get_scan_manager().pin_registry_epoch()
                                     : planned_epoch;
        if (current_epoch == planned_epoch && read_view_injection_stage != "execute" &&
            read_view_injection_stage != "execute_copy_fails") {
          sirius_plan = std::move(validated);
          if (state.sirius_context) {
            state.sirius_context->adopt_distributed_query(context.client,
                                                          validated_distributed_query_);
          }
        } else {
          validated.reset();
          SIRIUS_LOG_INFO(
            "Transparent execution: discarding finalize-validated Sirius plan (pinned registry "
            "changed: epoch {} -> {})",
            planned_epoch,
            current_epoch);
        }
      }
      if (sirius_plan) {
        SIRIUS_LOG_INFO("Transparent execution: reusing finalize-validated Sirius plan");
      } else {
        for (auto const& scan : source_policy_.scans) {
          if (scan.source == byte_source_class::native_reader)
            throw duckdb::InvalidInputException(
              "Paimon validated plan expired; refusing SQL rebind");
        }
        SIRIUS_LOG_INFO("Transparent execution: rebuilding Sirius plan at execute ({})",
                        logical_plan_ ? "from logical plan template" : "from SQL replan");
      }
      if (!sirius_plan) {
        if (state.sirius_context) { state.sirius_context->record_transparent_execution_rebuild(); }
        // Rebuild a fresh Sirius physical plan for this execution. DuckDB may reuse
        // the same prepared physical operator across multiple EXECUTE calls.
        //
        // Copy the template when there is one. Otherwise plan the SQL again, through the
        // optimizer hooks when the first planning went through them.
        duckdb::unique_ptr<duckdb::LogicalOperator> fresh_plan;
        auto rebuild_origin   = candidate_origin::replan;
        bool copied_from_hook = false;
        if (logical_plan_) {
          try {
            if (read_view_injection_stage == "execute_copy_fails") {
              throw duckdb::NotImplementedException("injected logical-plan copy failure");
            }
            fresh_plan     = sirius::transparent::copy_logical_plan(*logical_plan_, context.client);
            rebuild_origin = logical_plan_origin_;
            copied_from_hook = rebuild_origin == candidate_origin::copy;
          } catch (duckdb::NotImplementedException&) {
            // Drop logical_plan_ — we know it can't be copied, so future executes
            // will skip straight to the replan path.
            logical_plan_.reset();
          }
        }
        auto const plan_from_sql = [&] {
          duckdb::Parser parser(context.client);
          parser.ParseQuery(query_sql_);
          if (parser.statements.size() != 1) {
            throw duckdb::ExecutorException(
              "Transparent GPU execution: replan expected exactly one statement");
          }
          duckdb::Planner duckdb_planner(context.client);
          duckdb_planner.CreatePlan(std::move(parser.statements[0]));
          duckdb::Optimizer optimizer(*duckdb_planner.binder, context.client);
          return optimizer.Optimize(std::move(duckdb_planner.plan));
        };
        // Planned again with the optimizer hooks, the statement gets the plan its first planning
        // captured: the same rewrites, footer statistics and CTE reader proofs.
        std::shared_ptr<sirius::planner::delim_cte_proofs const> replanned_proofs;
        bool replanned_with_hooks = false;
        auto conn_state           = duckdb::get_sirius_connection_state(context.client);
        // The copy-failure injection leaves the rebuild only the replan without the hooks.
        if (!fresh_plan && conn_state && !query_sql_.empty() &&
            logical_plan_origin_ == candidate_origin::copy &&
            read_view_injection_stage != "execute_copy_fails") {
          duckdb::SiriusConnectionState::nested_planning nested(*conn_state);
          (void)plan_from_sql();
          fresh_plan = conn_state->take_captured_plan_if_current();
          if (fresh_plan) {
            replanned_proofs = conn_state->take_captured_cte_reader_proofs_if_current();
            // The rebuilt plan is validated against the first planning's views, not its own.
            (void)conn_state->take_captured_original_views_if_current();
            rebuild_origin       = candidate_origin::copy;
            replanned_with_hooks = true;
          }
        }
        if (!fresh_plan) {
          // Suppress the optimizer hooks for this nested replan (the guard is a
          // no-op when Sirius has no per-connection state registered).
          duckdb::SiriusContext::InternalQueryGuard guard(context.client);
          fresh_plan = plan_from_sql();
        }
        sirius::planner::sirius_physical_plan_generator planner(
          context.client, {{sirius::value_of(window->query_id())}, 0});
        // A copy of the hook-captured plan keeps its CTE_REF indexes, so its proofs still hold.
        if (copied_from_hook) { planner.cte_reader_proofs = cte_reader_proofs_; }
        if (replanned_with_hooks) { planner.cte_reader_proofs = replanned_proofs; }
        planner.copy_statement_sql = query_sql_;
        sirius_plan                = planner.create_plan(std::move(fresh_plan));
        if (read_view_injection_stage == "execute") {
          planner.read_views->inject_mismatch_for_testing(false);
        }
        auto comparison =
          compare_read_views(rebuild_origin,
                             logical_original_views_ ? &*logical_original_views_ : nullptr,
                             physical_original_views_,
                             *planner.read_views);
        if (!comparison.equal) {
          auto message = describe_read_view_mismatch(comparison);
          if (state.sirius_context) {
            state.sirius_context->record_transparent_read_view_mismatch();
          }
          SIRIUS_LOG_INFO("Transparent execution read-view comparison failed ({}): {}",
                          rebuild_origin == candidate_origin::copy ? "copy" : "replan",
                          message);
          throw duckdb::ExecutorException(message);
        }
        share_equal_read_view_identities(
          logical_original_views_ ? &*logical_original_views_ : nullptr,
          physical_original_views_,
          *planner.read_views);
        planner.read_views->publish_correspondence(
          sirius::op::scan::certificate_evidence_scope::binding_correspondence,
          comparison.correspondence,
          physical_original_views_);
      }

#if defined(SIRIUS_PAIMON_NATIVE_SCAN)
      if (std::getenv("SIRIUS_PAIMON_TRACE")) {
        events = trace_of(*sirius_plan);
        if (events) events->execution = sirius::value_of(window->query_id());
      }
#endif
      auto gpu_prepared = duckdb::make_shared_ptr<sirius::sirius_prepared_statement_data>(
        std::move(prepared), std::move(sirius_plan));

      // TEST-ONLY fault injection: plan generation has already succeeded, so failing
      // here exercises the runtime CPU fallback path (not the plan-time path).
      {
        duckdb::Value inject;
        if (context.client.TryGetCurrentSetting("sirius_test_inject_transparent_gpu_error",
                                                inject) &&
            !inject.IsNull() && !inject.ToString().empty()) {
          throw duckdb::ExecutorException("injected transparent GPU failure: " + inject.ToString());
        }
      }

      // Execute via the standard sirius_interface path.
      result = state.iface->sirius_execute_query(
        context.client, "transparent_execution", std::move(gpu_prepared), window->query_id());

      if (result->HasError()) {
        capture_window_failure();
        gpu_error  = result->GetErrorObject();
        auto error = std::make_exception_ptr(std::runtime_error(gpu_error.RawMessage()));
        state.sirius_context->get_query_lifecycle_registry().record_error(window->query_id(),
                                                                          error);
        // The interface reports typed CUDA failures before converting them to ErrorData.
        result.reset();
        gpu_failed = true;
      }
    } catch (duckdb::SiriusBeginWindowFailureException&) {
      // The BEGIN mutations failed after possibly part-mutating the shared
      // runtime (now latched unavailable): typed, never a fallback candidate.
      throw;
    } catch (duckdb::SiriusRuntimeUnavailableException& e) {
      // Pre-existing unavailability (this query never touched the runtime):
      // a local query may fall back to CPU, but the S3 branch below must not
      // rewrite the stable error.
      capture_window_failure();
      gpu_error                 = duckdb::ErrorData(e);
      gpu_failed                = true;
      runtime_unavailable_error = true;
    } catch (std::exception& e) {
      if (window)
        window->report_failure(std::current_exception());
      else
        state.sirius_context->get_query_lifecycle_registry().report_failure(
          std::current_exception());
      capture_window_failure();
      gpu_error  = duckdb::ErrorData(e);
      gpu_failed = true;
    }

    // Mandatory per-query cleanup + slot release, BEFORE any of the throwing
    // exits below and before the result is exposed. This covers every
    // gpu_failed exit (interrupt rethrow, unavailable-s3 rethrow, s3
    // no-fallback, sanitized INTERNAL/FATAL, generic no-fallback Throw) —
    // none may skip cleanup — and moves the CPU fallback outside the held
    // slot. finish() may itself throw
    // (mandatory-cleanup failure ⇒ runtime latched unavailable); a non-std
    // exception escaping the try above is handled by the window's destructor
    // backstop instead.
    if (window) {
      injections             = window->injections();
      non_rollbackable_state = window->non_rollbackable_state();
      if (failure_trace.cause && state.sirius_context) {
        state.sirius_context->record_late_failure(*failure_trace.cause);
      }
      failure = std::move(*window).finish().failure().value_or(failure);
      window.reset();
    } else if (gpu_failed && state.sirius_context) {
      state.sirius_context->record_late_failure(failure.cause);
    }

    if (gpu_failed) {
      failure_trace.cause       = failure.cause;
      const std::string gpu_msg = gpu_error.RawMessage();
      sirius::log::log_noexcept(
        [&] { SIRIUS_LOG_ERROR("Transparent GPU execution error: {}", gpu_msg); });

      // Preserve cancellation classification before the side-effecting COPY guard.
      if (gpu_error.Type() == duckdb::ExceptionType::INTERRUPT) { gpu_error.Throw(); }

      // A pre-existing-unavailable error on an S3 query keeps its stable typed
      // message — the S3 branch below must not rewrite it (S3 has no CPU
      // fallback either way, so propagate as-is).
      if (runtime_unavailable_error && (source_policy_.reads_sirius_owned_s3() ||
                                        sirius::references_sirius_owned_s3_parquet(query_sql_))) {
        gpu_error.Throw();
      }

      // A discard COPY, as the statement or inside a WITH clause, measures or checks this GPU
      // run: DuckDB's count would report the failed run as done.
      require_non_discard_cpu_replay(source_policy_, gpu_msg);

      // File export is side-effecting. Never replay it after a runtime failure,
      // even when no rows have yet been returned to the client.
      if (cpu_fallback_prepared_ &&
          cpu_fallback_prepared_->statement_type == duckdb::StatementType::COPY_STATEMENT) {
        throw duckdb::ExecutorException("Sirius Parquet export failed (CPU replay disabled): " +
                                        gpu_msg);
      }

      try {
        require_s3_cpu_replay(source_policy_, query_sql_, gpu_msg);
      } catch (duckdb::Exception const&) {
        // Preserve typed discovery failures, including their transaction semantics.
        throw;
      } catch (std::runtime_error const& error) {
        throw duckdb::ExecutorException(error.what());
      }

      // Fallback disabled, or no CPU plan stashed: surface the GPU error. Sanitize
      // INTERNAL/FATAL types (which would invalidate the whole database/session)
      // down to a plain ExecutorException; preserve other types.
      if (!cpu_fallback_prepared_ || !duckdb::duckdb_fallback_enabled(context.client)) {
        if (gpu_error.Type() == duckdb::ExceptionType::INTERNAL ||
            gpu_error.Type() == duckdb::ExceptionType::FATAL) {
          throw duckdb::ExecutorException("Sirius GPU execution failed: " + gpu_msg);
        }
        gpu_error.Throw("Sirius GPU execution failed: ");
      }

      try {
        require_non_s3_cpu_replay(source_policy_, gpu_msg);
      } catch (duckdb::Exception const&) {
        // Preserve typed discovery failures, including their transaction semantics.
        throw;
      } catch (std::runtime_error const& error) {
        throw duckdb::ExecutorException(error.what());
      }

      if (state.sirius_context) {
        state.sirius_context->before_cpu_replay_for_testing(context.client);
      }

      D_ASSERT(!result && !state.finished);
      const bool read_only      = injections && injections->override_read_only
                                    ? *injections->override_read_only
                                    : cpu_fallback_prepared_->properties.IsReadOnly();
      auto captured_transaction = captured_transaction_id_;
      if (injections && injections->transaction_mismatch && captured_transaction)
        *captured_transaction ^= 1;
      if (injections && injections->interrupt_before_replay) context.client.Interrupt();
      auto admission = admit_cpu_replay(
        context.client, read_only, captured_transaction, non_rollbackable_state, false);
      failure_trace.replay     = admission.admitted;
      failure_trace.refused_by = admission.refused_by;
      if (!admission.admitted) {
        if (state.sirius_context) state.sirius_context->record_late_refusal(*admission.refused_by);
        throw duckdb::ExecutorException("Sirius CPU replay refused: " + gpu_msg);
      }
      if (state.sirius_context) state.sirius_context->record_late_replay(failure.cause, read_only);

      // Fall back: run the stored CPU plan on a private executor bound to the same
      // ClientContext (same transaction / MVCC snapshot).
      duckdb::print_cpu_fallback_banner(gpu_msg);
      SIRIUS_LOG_WARN(
        "Transparent execution: GPU execution failed at runtime; falling back to DuckDB CPU "
        "within the same transaction. GPU error: {}",
        gpu_msg);
      if (state.sirius_context) { state.sirius_context->record_transparent_runtime_fallback(); }

      // CpuFallbackGuard marks the replay so sirius_httpfs refuses to serve s3://
      // reached indirectly (e.g. through a view) to the CPU plan. Binds to the
      // TARGET executing connection's state.
      duckdb::SiriusContext::CpuFallbackGuard fallback_guard(context.client);
      auto* cpu_plan = cpu_fallback_prepared_.get();
      if (plan_rewritten_) {
        state.cpu_replanned = plan_without_rewrites(context.client, query_sql_, *cpu_plan);
        if (state.cpu_replanned) {
          cpu_plan = state.cpu_replanned.get();
          if (state.sirius_context) { state.sirius_context->record_transparent_fallback_replan(); }
        }
      }
      result = run_cpu_fallback_plan(context.client, *cpu_plan, state.cpu_executor);
    }

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    // A successful future may become ready after the last pending poll.
    // The window is retired and no rows or success trace have been published.
    if (admitted && !gpu_failed) context.client.BlockingInterruptCheck();
#endif
    SIRIUS_LOG_INFO("Transparent GPU execution: query completed");
    state.result.emplace(std::move(result));
#if defined(SIRIUS_PAIMON_NATIVE_SCAN)
    if (events) events->complete(query_sql_, state.result->collection.Count(), gpu_failed);
#endif
  }

  // Zero-copy is safe because this operator is the plan root, directly under the
  // result sink: the sink copies each chunk before the next Scan releases its
  // pins, and the scan state holds them while the sink is blocked.
  if (!state.result->collection.Scan(state.result->scan, chunk)) {
    state.finished = true;
    return duckdb::SourceResultType::FINISHED;
  }

  return duckdb::SourceResultType::HAVE_MORE_OUTPUT;
}

}  // namespace sirius::transparent
