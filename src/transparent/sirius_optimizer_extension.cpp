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

#include "transparent/sirius_optimizer_extension.hpp"

#include "op/scan/table_scan/bound_read_view.hpp"
#include "planner/connector_registry.hpp"
#include "planner/delim_cte_proof.hpp"
#include "planner/delim_cte_rewrites.hpp"
#include "planner/equal_join_sharing.hpp"
#include "planner/mark_join_conversion.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_delim_aggregate_reuse.hpp"
#include "planner/sirius_plan_partial_aggregate_pushdown.hpp"
#include "planner/subquery_aggregate_reuse.hpp"
#include "sirius_context.hpp"
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "planner/paimon_connector.hpp"
#endif
#include "transparent/connection_provenance.hpp"
#include "transparent/join_dimension_after_aggregate.hpp"
#include "transparent/narrow_outer_join_counts.hpp"
#include "transparent/parquet_footer_statistics.hpp"
#include "transparent/plan_source_policy.hpp"
#include "transparent/push_narrowing_expressions.hpp"

#include <duckdb/common/enums/statement_type.hpp>
#include <duckdb/common/multi_file/multi_file_states.hpp>
#include <duckdb/common/types/value.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/planner/binder.hpp>
#include <duckdb/planner/expression/bound_function_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/filter/table_filter_functions.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_top_n.hpp>
#include <log/logging.hpp>
#include <util/duckdb_error_message.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::transparent {

namespace {

bool gpu_execution_enabled(const duckdb::ClientContext& context)
{
  duckdb::Value setting;
  auto lookup_result = context.TryGetCurrentSetting("gpu_execution", setting);
  return lookup_result && !setting.IsNull() && setting.GetValue<bool>();
}

bool parquet_footer_statistics_enabled(const duckdb::ClientContext& context)
{
  duckdb::Value setting;
  auto lookup_result = context.TryGetCurrentSetting("parquet_footer_statistics", setting);
  return lookup_result && !setting.IsNull() && setting.GetValue<bool>();
}

/// Whether a plan optimization is on: its `operator_params` switch, read without creating the
/// session's overrides (see current_operator_option). Off when Sirius has no runtime.
bool plan_optimization_enabled(duckdb::ClientContext& context,
                               bool sirius::operator_params::* option)
{
  return duckdb::current_operator_option(context, option).value_or(false);
}

/// The thresholds of the partial aggregate pushdown. They are its defaults unless the test-only
/// settings, which exist only when test options are enabled, say otherwise.
sirius::planner::partial_aggregate_pushdown_options partial_aggregate_pushdown_thresholds(
  duckdb::ClientContext& context)
{
  sirius::planner::partial_aggregate_pushdown_options options;
  auto const read = [&]<typename T>(char const* name, T& threshold) {
    duckdb::Value setting;
    if (context.TryGetCurrentSetting(name, setting) && !setting.IsNull()) {
      threshold = setting.GetValue<T>();
    }
  };
  read("partial_aggregate_min_kept_share", options.min_kept_share);
  read("partial_aggregate_max_extra_keys", options.max_extra_keys);
  read("partial_aggregate_min_rows_per_key", options.min_rows_per_key);
  return options;
}

/// The smallest GPU's downgrade threshold: the bytes a GPU holds before Sirius starts moving data
/// off it. 0 when no GPU capacity is configured.
std::uint64_t gpu_memory_budget(duckdb::ClientContext& context)
{
  auto const runtime = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  return runtime ? runtime->get_config().smallest_gpu_downgrade_threshold() : 0;
}

using top_n_filter_copies = std::unordered_map<duckdb::DynamicFilterData const*,
                                               duckdb::shared_ptr<duckdb::DynamicFilterData>>;

void copy_top_n_states(duckdb::LogicalOperator const& from,
                       duckdb::LogicalOperator& to,
                       top_n_filter_copies& filters)
{
  if (from.type == duckdb::LogicalOperatorType::LOGICAL_TOP_N) {
    auto const& original = from.Cast<duckdb::LogicalTopN>().dynamic_filter;
    if (original) {
      duckdb::annotated_lock_guard<duckdb::annotated_shared_mutex> guard(original->lock);
      auto fresh = duckdb::make_shared_ptr<duckdb::DynamicFilterData>(original->comparison_type,
                                                                      original->constant);
      to.Cast<duckdb::LogicalTopN>().dynamic_filter = fresh;
      filters.emplace(original.get(), std::move(fresh));
    }
  }
  for (size_t i = 0; i < from.children.size(); ++i)
    copy_top_n_states(*from.children[i], *to.children[i], filters);
}

void reconnect_top_n_expression(duckdb::Expression const& from,
                                duckdb::Expression& to,
                                top_n_filter_copies const& filters)
{
  if (from.GetExpressionClass() != to.GetExpressionClass())
    throw duckdb::NotImplementedException("Plan copy changed the runtime filter expression");
  if (from.GetExpressionClass() == duckdb::ExpressionClass::BOUND_FUNCTION) {
    auto const& original = from.Cast<duckdb::BoundFunctionExpression>();
    auto& copied         = to.Cast<duckdb::BoundFunctionExpression>();
    if (original.Function().GetName() != copied.Function().GetName())
      throw duckdb::NotImplementedException("Plan copy changed the runtime filter function");
    // Optional filters keep their predicate in bind data, not in the argument list.
    auto optional_child = duckdb::ExpressionFilter::GetOptionalFilterChild(from);
    if (optional_child && copied.BindInfo()) {
      duckdb::Expression* target = nullptr;
      if (original.Function().GetName() == duckdb::OptionalFilterScalarFun::NAME)
        target = copied.BindInfoMutable()
                   ->Cast<duckdb::OptionalFilterFunctionData>()
                   .child_filter_expr.get();
      else if (original.Function().GetName() == duckdb::SelectivityOptionalFilterScalarFun::NAME)
        target = copied.BindInfoMutable()
                   ->Cast<duckdb::SelectivityOptionalFilterFunctionData>()
                   .child_filter_expr.get();
      if (target) reconnect_top_n_expression(*optional_child, *target, filters);
    }

    if (original.Function().GetName() == duckdb::DynamicFilterScalarFun::NAME &&
        original.BindInfo()) {
      auto const& state =
        original.BindInfo()->Cast<duckdb::DynamicFilterFunctionData>().filter_data;
      auto found = filters.find(state.get());
      if (found != filters.end()) {
        copied.BindInfoMutable() =
          duckdb::make_uniq<duckdb::DynamicFilterFunctionData>(found->second);
      }
    }
  }
  std::vector<duckdb::Expression const*> children;
  duckdb::ExpressionIterator::EnumerateChildren(
    from, [&](duckdb::Expression const& child) { children.push_back(&child); });
  size_t index = 0;
  duckdb::ExpressionIterator::EnumerateChildren(to, [&](duckdb::Expression& child) {
    if (index >= children.size())
      throw duckdb::NotImplementedException("Plan copy changed the runtime filter children");
    reconnect_top_n_expression(*children[index++], child, filters);
  });
  if (index != children.size())
    throw duckdb::NotImplementedException("Plan copy changed the runtime filter children");
}

void reconnect_top_n_filters(duckdb::LogicalOperator const& from,
                             duckdb::LogicalOperator& to,
                             top_n_filter_copies const& filters)
{
  if (from.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
    auto& copied = to.Cast<duckdb::LogicalGet>().table_filters;
    for (auto const& entry : from.Cast<duckdb::LogicalGet>().table_filters) {
      auto& target = copied.GetFilterByColumnIndexMutable(entry.GetIndex());
      reconnect_top_n_expression(*entry.Filter().Cast<duckdb::ExpressionFilter>().expr,
                                 *target.Cast<duckdb::ExpressionFilter>().expr,
                                 filters);
    }
  }
  for (size_t i = 0; i < from.children.size(); ++i)
    reconnect_top_n_filters(*from.children[i], *to.children[i], filters);
}

void preserve_parquet_bindings(duckdb::LogicalOperator const& from,
                               duckdb::LogicalOperator& to,
                               duckdb::ClientContext& context)
{
  if (from.type != to.type || from.children.size() != to.children.size()) {
    throw duckdb::NotImplementedException("Plan copy changed the bound scan structure");
  }
  if (from.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
    auto const& original = from.Cast<duckdb::LogicalGet>();
    auto& copied         = to.Cast<duckdb::LogicalGet>();
    auto const* source   = sirius::planner::lookup_connector(original, context);
    if (source &&
        (source->function_name == "read_parquet" || source->function_name == "parquet_scan")) {
      if (original.table_index != copied.table_index ||
          sirius::planner::lookup_connector(copied, context) != source) {
        throw duckdb::NotImplementedException("Plan copy changed the Parquet source");
      }
      // Serialization rebinds the wildcard and loses Hive pruning. Copy the verified
      // bind data instead; DuckDB gives the copy its own materialized file list.
      copied.bind_data = original.bind_data->Copy();
      // The copy may have bound the scan's first file alone (scoped_first_file_rebind).
      copied.parameters     = original.parameters;
      copied.returned_types = original.returned_types;
      copy_parquet_scan_row_count(original, copied);
    }
  }
  for (std::size_t i = 0; i < from.children.size(); ++i) {
    preserve_parquet_bindings(*from.children[i], *to.children[i], context);
  }
}

// The delim CTE rewrites that have to run before DuckDB orders the joins. Only for queries headed
// to the GPU: with GPU execution off, DuckDB plans exactly what it plans without Sirius. Each
// edit is decided and built in full before it changes the plan, with moves that cannot fail, so
// the plan is valid whenever a rewrite throws. There is no rollback: edits made before the throw
// stay, including an `EXISTS` already answered when the search for the next one fails.
//
// Returns whether the plan may have changed. A rewrite that throws counts, since it can have made
// edits first.
bool rewrite_delim_ctes(duckdb::OptimizerExtensionInput& input, duckdb::LogicalOperator& plan)
{
  auto& context = input.context;
  bool changed  = false;
  // First: once the keys reach a second table, the subquery no longer has the single key join the
  // comparison of the two subqueries looks for.
  if (plan_optimization_enabled(context, &sirius::operator_params::enable_exists_from_aggregate)) {
    try {
      if (sirius::planner::answer_exists_from_aggregate(context, plan) > 0) { changed = true; }
    } catch (std::exception& e) {
      changed = true;
      SIRIUS_LOG_DEBUG("Stopped answering EXISTS from aggregate subqueries: {}",
                       sirius::sanitized_message(e));
    }
  }
  if (plan_optimization_enabled(context, &sirius::operator_params::enable_subquery_key_carry)) {
    try {
      if (sirius::planner::carry_subquery_keys_across_equalities(
            context, input.optimizer.binder, plan) > 0) {
        changed = true;
      }
    } catch (std::exception& e) {
      changed = true;
      SIRIUS_LOG_DEBUG("Subquery keys not carried across equalities: {}",
                       sirius::sanitized_message(e));
    }
  }
  return changed;
}

// What Sirius needs from the plan before DuckDB optimizes it: its decision on the query, scan
// statistics, the delim CTE rewrites, and the proofs about the delim CTEs they leave.
void prepare_for_sirius(duckdb::OptimizerExtensionInput& input, duckdb::LogicalOperator& plan)
{
  auto& context = input.context;
  auto ctx      = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!ctx) { return; }
  auto conn_state = duckdb::get_sirius_connection_state(context);
  if (!conn_state || conn_state->is_internal_query_active()) { return; }
  // Decide before optimization can remove scans, including when GPU execution is off.
  auto const& properties   = input.optimizer.binder.GetStatementProperties();
  auto const declined      = should_use_duckdb(context, &plan, &properties);
  bool const gpu_execution = gpu_execution_enabled(context);
  // Already DuckDB's: declined, planned a second time for the CPU, or GPU execution is off. The
  // post-optimizer hook captures no plan for any of these.
  bool const left_to_duckdb =
    declined != decline_reason::none || conn_state->replanning_for_cpu() || !gpu_execution;
  if (parquet_footer_statistics_enabled(context)) {
    // DuckDB plans with the statistics and row counts too; only GPU admission reads the string
    // sizes.
    auto const scans = add_parquet_footer_statistics(context, plan, !left_to_duckdb);
    if (scans > 0) { SIRIUS_LOG_DEBUG("Gave {} Parquet scans their footer statistics", scans); }
  } else {
    forget_parquet_scan_row_counts(plan);
  }
  // COPY, including COPY in a CTE, can return CHANGED_ROWS and still run on the GPU.
  // Remember the binding before DuckDB can eliminate it, independently of rewrite eligibility.
  if (!left_to_duckdb && ctx->is_initialized()) {
    // Consecutive ExtractPlan calls have no intervening CanRequestRebind or
    // QueryEnd. Only this pre-hook's scans can veto this optimizer run.
    if (contains_paimon_scan(plan)) {
      conn_state->capture_bound_paimon(plan, context);
      conn_state->stage_cte_reader_proofs(nullptr);
      return;
    }
    conn_state->clear_bound_paimon();
  }
  // Only a statement that can reach the GPU is rewritten; anything else must get the plan DuckDB
  // makes alone. That takes a statement that returns rows, and not the second planning pass of a
  // query Sirius has already left to DuckDB. `INSERT ... SELECT` and `CREATE TABLE AS` return
  // none, and Sirius never runs them. A `COPY` returns none either, so the Parquet export Sirius
  // does run is planned without these rewrites.
  bool const headed_to_gpu = !left_to_duckdb && ctx->is_initialized() &&
                             properties.return_type == duckdb::StatementReturnType::QUERY_RESULT;
  // After the statistics, which give Parquet scans the row counts one rewrite's size guard reads;
  // before the proofs, which describe the plan the built-in optimizers will receive. A query that
  // Sirius turns down later is planned again without the rewrites (`mark_plan_rewritten`).
  if (headed_to_gpu && rewrite_delim_ctes(input, plan)) { conn_state->mark_plan_rewritten(); }
  // DuckDB clears its delim-CTE restriction proof before this hook runs, and never sets it for
  // Parquet scans. Re-derive it before the built-in optimizers restructure the delim CTEs; the
  // optimizer hook keeps it only together with the plan of this same run.
  conn_state->stage_cte_reader_proofs(nullptr);
  if (gpu_execution) {
    try {
      conn_state->stage_cte_reader_proofs(std::make_shared<sirius::planner::delim_cte_proofs const>(
        sirius::planner::collect_delim_cte_proofs(context, plan)));
    } catch (std::exception& e) {
      SIRIUS_LOG_DEBUG("Delim CTE reader proofs unavailable: {}", sirius::sanitized_message(e));
    }
  }
  // DuckDB v2 derives the single-table restrictions implied by an OR-ed join condition itself
  // (JoinDependentFilterRule now also runs on INNER and SEMI join conditions, which is where the
  // TPC-H q19 and q7 disjunctions end up). This hook used to derive them too, for DuckDB 1.5, which
  // missed q19's. Deriving both made every pushed restriction appear twice: TPC-H q19's part scan
  // evaluated each column's OR filter twice and its FILTER carried two copies of the per-branch
  // restriction, which cost about 0.1 s at SF1000. The hook therefore only classifies the query.
}

}  // namespace

void sirius_pre_optimizer_hook(duckdb::OptimizerExtensionInput& input,
                               duckdb::unique_ptr<duckdb::LogicalOperator>& plan)
{
  if (!plan) { return; }
  prepare_for_sirius(input, *plan);
  // DuckDB clears every delim CTE's filter_dependency before it calls a pre-optimize hook, because
  // it cannot vouch for what an extension does to the plan. Without it, DuckDB's CTE filter pushers
  // skip delim CTEs, in its CPU plans too. The rewrites above keep each delim CTE's two readers and
  // a join-back that keeps an outer row only through that row, so give the dependency back,
  // re-derived with DuckDB's own rule on the plan as it now is, for every query, GPU execution on
  // or off.
  try {
    sirius::planner::restore_cte_filter_dependencies(input.context, *plan);
  } catch (std::exception& e) {
    SIRIUS_LOG_DEBUG("Delim CTE filter dependencies not restored: {}",
                     sirius::sanitized_message(e));
  }
}

bool copy_cardinality_estimates(duckdb::LogicalOperator const& from, duckdb::LogicalOperator& to)
{
  if (from.type != to.type || from.children.size() != to.children.size()) { return false; }
  to.estimated_cardinality     = from.estimated_cardinality;
  to.has_estimated_cardinality = from.has_estimated_cardinality;
  bool matched                 = true;
  for (std::size_t i = 0; i < from.children.size(); ++i) {
    if (!copy_cardinality_estimates(*from.children[i], *to.children[i])) { matched = false; }
  }
  return matched;
}

namespace {

// A plan copy re-binds every Parquet scan, re-parsing the footers DuckDB's metadata cache would
// hold. The re-bound data is replaced by `preserve_parquet_bindings`, so only the cost matters.
// Enables the cache for the copy and restores the connection's own setting afterwards.
class scoped_parquet_metadata_cache {
 public:
  explicit scoped_parquet_metadata_cache(duckdb::ClientContext& context) : _context(context)
  {
    auto& db_config = duckdb::DBConfig::GetConfig(context);
    duckdb::optional_ptr<duckdb::ConfigurationOption const> option;
    auto const index = db_config.TryGetSettingIndex("parquet_metadata_cache", option);
    if (!index.IsValid()) { return; }
    _index   = index.GetIndex();
    _was_set = context.config.user_settings.IsSet(_index);
    if (_was_set) {
      context.config.user_settings.TryGetSetting(db_config.user_settings, _index, _previous);
    }
    context.config.user_settings.SetUserSetting(_index, duckdb::Value::BOOLEAN(true));
    _active = true;
  }
  ~scoped_parquet_metadata_cache()
  {
    if (!_active) { return; }
    if (_was_set) {
      _context.config.user_settings.SetUserSetting(_index, _previous);
    } else {
      _context.config.user_settings.ClearSetting(_index);
    }
  }
  scoped_parquet_metadata_cache(scoped_parquet_metadata_cache const&)            = delete;
  scoped_parquet_metadata_cache& operator=(scoped_parquet_metadata_cache const&) = delete;

 private:
  duckdb::ClientContext& _context;
  duckdb::idx_t _index = 0;
  duckdb::Value _previous;
  bool _was_set = false;
  bool _active  = false;
};

// A plan copy binds every Parquet scan again, and the bind of a wildcard lists its directory and
// asks the file system about every entry: 14 s for a table of 112,253 files, per scan and per
// copy. `preserve_parquet_bindings` replaces the bind data of the copy, so the copy only has to
// bind to the same schema. While the plan is copied each such scan names its first bound file in
// place of the wildcard: without union_by_name that file is where the original bind read the
// schema. The original plan has its parameters back when this goes out of scope.
class scoped_first_file_rebind {
 public:
  scoped_first_file_rebind(duckdb::LogicalOperator const& plan, duckdb::ClientContext& context)
  {
    // The plan is this connection's own and no other thread reads it during the copy.
    visit(const_cast<duckdb::LogicalOperator&>(plan), context);
  }
  ~scoped_first_file_rebind()
  {
    for (auto& [get, parameters] : _swapped) {
      get->parameters = std::move(parameters);
    }
  }
  scoped_first_file_rebind(scoped_first_file_rebind const&)            = delete;
  scoped_first_file_rebind& operator=(scoped_first_file_rebind const&) = delete;

  [[nodiscard]] bool active() const noexcept { return !_swapped.empty(); }

 private:
  void visit(duckdb::LogicalOperator& op, duckdb::ClientContext& context)
  {
    if (op.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
      auto& get          = op.Cast<duckdb::LogicalGet>();
      auto const* source = sirius::planner::lookup_connector(get, context);
      auto const* bind   = dynamic_cast<duckdb::MultiFileBindData const*>(get.bind_data.get());
      if (source != nullptr &&
          (source->function_name == "read_parquet" || source->function_name == "parquet_scan") &&
          bind != nullptr && bind->file_list && !bind->file_options.union_by_name &&
          get.parameters.size() == 1 && bind->file_list->GetTotalFileCount() > 1) {
        _swapped.emplace_back(&get, get.parameters);
        get.parameters = {duckdb::Value(bind->file_list->GetFirstFile().path)};
      }
    }
    for (auto& child : op.children) {
      visit(*child, context);
    }
  }

  std::vector<std::pair<duckdb::LogicalGet*, duckdb::vector<duckdb::Value>>> _swapped;
};

}  // namespace

duckdb::unique_ptr<duckdb::LogicalOperator> copy_logical_plan(duckdb::LogicalOperator const& plan,
                                                              duckdb::ClientContext& context)
{
  auto copy = [&] {
    scoped_parquet_metadata_cache const cache{context};
    {
      scoped_first_file_rebind const first_file{plan, context};
      if (first_file.active()) {
        try {
          return plan.Copy(context);
        } catch (std::exception& e) {
          // The first file did not bind as the wildcard had (its name reads as a pattern, or a
          // schema that is not the first file's): copy with the wildcard, as before.
          SIRIUS_LOG_INFO("Transparent execution: plan copy binds the wildcard again: {}",
                          sirius::sanitized_message(e));
        }
      }
    }
    return plan.Copy(context);
  }();
  preserve_parquet_bindings(plan, *copy, context);
  // Serialization omits runtime state. Reconnect the original bindings with
  // independent, uninitialized filters for this execution.
  top_n_filter_copies filters;
  copy_top_n_states(plan, *copy, filters);
  if (!filters.empty()) reconnect_top_n_filters(plan, *copy, filters);
  if (!copy_cardinality_estimates(plan, *copy)) {
    SIRIUS_LOG_DEBUG(
      "Transparent execution: plan copy differs in shape from the original, some cardinality "
      "estimates were not copied");
  }
  return copy;
}

void sirius_optimizer_hook(duckdb::OptimizerExtensionInput& input,
                           duckdb::unique_ptr<duckdb::LogicalOperator>& plan)
{
  auto& context = input.context;

  auto ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!ctx) { return; }
  auto conn_state = duckdb::get_sirius_connection_state(context);
  if (!conn_state || conn_state->is_internal_query_active()) { return; }
  // Preserve the pre-hook's decline; optimized plans may no longer contain the scans.
  if (should_use_duckdb(context, nullptr, nullptr) != decline_reason::none) { return; }
  // The second planning pass of a query Sirius has already left to DuckDB: nothing to capture.
  if (conn_state->replanning_for_cpu()) { return; }
  if (!gpu_execution_enabled(context) || !ctx->is_initialized()) { return; }

  // A table-function copy can rebind the latest snapshot. Keep this exact CPU plan.
  if (conn_state->has_bound_paimon() || contains_paimon_scan(*plan)) {
    // Identity drift invalidates even CPU execution. Only an unsupported GPU copy may decline.
    conn_state->check_bound_paimon(*plan, context);
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
    if (conn_state->has_paimon_inputs() && conn_state->paimon_provider()) {
      try {
        auto copy = sirius::planner::copy_paimon_query(
          plan, *conn_state->paimon_request(), context, input.optimizer.binder);
        conn_state->set_captured_original_views(
          sirius::op::scan::capture_bound_read_views(*plan, context));
        conn_state->set_captured_plan(std::move(copy));
      } catch (duckdb::NotImplementedException const&) {
        // Finalization still enforces the original statement's fallback policy.
      }
    }
#endif
    return;
  }

  // Copy the optimized plan into THIS connection's per-connection state,
  // stamped with the current planning generation. OnFinalizePrepare will
  // attempt create_plan() on this copy — that's the single source of truth for
  // GPU support. If the plan contains unsupported operators, create_plan()
  // throws and we fall back to CPU. A capture whose planning attempt never
  // reaches finalize (e.g. Connection::ExtractPlan) is structurally rejected
  // at the next attempt by the generation check.
  //
  // Plan-copy failures make the query ineligible for GPU execution. Optimizer
  // hooks must not throw, so log a readable message and decline the plan.
  try {
    auto const* captured = plan.get();
    if (plan->type == duckdb::LogicalOperatorType::LOGICAL_EXECUTE ||
        plan->type == duckdb::LogicalOperatorType::LOGICAL_PREPARE) {
      if (plan->children.size() != 1) { return; }
      captured = plan->children[0].get();
    }
    conn_state->set_captured_original_views(
      sirius::op::scan::capture_bound_read_views(*captured, context));

    std::size_t exists_rewrites   = 0;
    std::size_t shared_joins      = 0;
    std::size_t reused_aggregates = 0;
    std::size_t pushed_aggregates = 0;
    using plan_ptr                = duckdb::unique_ptr<duckdb::LogicalOperator>;
    using step                    = optimizer_pass_step<plan_ptr>;
    std::array<step, 8> const steps{{
      {"delim aggregate reuse",
       plan_optimization_enabled(context, &sirius::operator_params::enable_delim_aggregate_reuse),
       nullptr,
       [&](plan_ptr& p) -> std::size_t {
         sirius::planner::reuse_delim_rows_for_subquery_aggregates(
           context, input.optimizer.binder, p);
         return 0;
       }},
      {"EXISTS MIN/MAX rewrite",
       plan_optimization_enabled(context, &sirius::operator_params::enable_exists_minmax_rewrite),
       &exists_rewrites,
       [&](plan_ptr& p) {
         return sirius::planner::rewrite_correlated_inequality_exists(
           context, input.optimizer.binder, p, gpu_memory_budget(context));
       }},
      {"subquery aggregate reuse",
       plan_optimization_enabled(context,
                                 &sirius::operator_params::enable_subquery_aggregate_reuse),
       &reused_aggregates,
       [&](plan_ptr& p) {
         // Reuse needs a SEMI or RIGHT_SEMI membership join and the original outer join, before
         // pushdown can aggregate one of its inputs or sharing can turn it into a CTE read.
         sirius::planner::convert_mark_joins(context, p);
         return sirius::planner::reuse_subquery_aggregates(context, input.optimizer.binder, p);
       }},
      {"partial aggregate pushdown",
       plan_optimization_enabled(context,
                                 &sirius::operator_params::enable_partial_aggregate_below_join),
       &pushed_aggregates,
       [&](plan_ptr& p) {
         return sirius::planner::push_partial_aggregates_below_joins(
                  context,
                  input.optimizer.binder,
                  p,
                  partial_aggregate_pushdown_thresholds(context))
           .pushed;
       }},
      {"outer join count narrowing",
       true,
       nullptr,
       [&](plan_ptr& p) -> std::size_t {
         narrow_outer_join_counts(*p, input.optimizer.binder);
         return 0;
       }},
      {"narrowing expression pushdown",
       plan_optimization_enabled(context,
                                 &sirius::operator_params::enable_narrowing_expression_pushdown),
       nullptr,
       [&](plan_ptr& p) -> std::size_t {
         push_narrowing_expressions(*p, input.optimizer.binder);
         return 0;
       }},
      {"late dimension join",
       plan_optimization_enabled(context, &sirius::operator_params::enable_late_dimension_join),
       nullptr,
       [&](plan_ptr& p) -> std::size_t {
         // Lookup columns that fit in one GPU do not make a join spill. With the GPU memory
         // unknown, nothing moves.
         if (auto const budget = gpu_memory_budget(context); budget > 0) {
           join_dimensions_after_aggregate(context, p, input.optimizer.binder, budget);
         }
         return 0;
       }},
      // Keep sharing after pushdown. A region that pushdown rewrote now has an aggregate leaf,
      // which sharing declines. Convert any eligible MARK joins that remain in the final plan.
      {"equal join sharing",
       plan_optimization_enabled(context, &sirius::operator_params::enable_equal_join_sharing),
       &shared_joins,
       [&](plan_ptr& p) {
         sirius::planner::convert_mark_joins(context, p);
         return sirius::planner::share_equal_joins(context, input.optimizer.binder, p);
       }},
    }};
    auto copy = run_optimizer_passes<plan_ptr>(
      steps,
      [&] { return copy_logical_plan(*captured, context); },
      [](char const* step_name, std::exception const& e) {
        SIRIUS_LOG_WARN("Transparent execution: {} failed, planning without it: {}",
                        step_name,
                        sirius::sanitized_message(e));
      });
    // Recorded once the plan is final, so the counts describe the plan that is captured.
    ctx->record_exists_minmax_rewrites(exists_rewrites);
    ctx->record_equal_join_shares(shared_joins);
    ctx->record_subquery_aggregate_reuses(reused_aggregates);
    ctx->record_partial_aggregate_pushdowns(pushed_aggregates);
    conn_state->set_captured_plan(std::move(copy));
  } catch (duckdb::NotImplementedException& e) {
    // Plan not serializable — skip GPU. Logged because a silent skip here is
    // indistinguishable from "GPU ran and was slow": the query still returns correct
    // CPU results, so an unserializable table function looks like a perf mystery.
    SIRIUS_LOG_DEBUG("Transparent execution: plan not serializable, skipping GPU: {}", e.what());
  } catch (std::exception& e) {
    SIRIUS_LOG_DEBUG("Transparent execution: failed to copy logical plan: {}",
                     sirius::sanitized_message(e));
  }
}

}  // namespace sirius::transparent
