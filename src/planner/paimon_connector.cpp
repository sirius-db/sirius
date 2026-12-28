// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/paimon_connector.hpp"

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "op/scan/paimon/paimon_append_plan.hpp"

#include <variant>

// cuDF 26.10 AST headers require std::variant above.
#include "op/scan/dynamic_filter_merge.hpp"
#include "op/scan/paimon/append_scan.hpp"
#include "op/scan/paimon/paimon_query_budget.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "planner/connector_registry.hpp"
#include "planner/paimon_merge_limits.hpp"
#include "planner/paimon_resources.hpp"
#include "planner/paimon_sql.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_config.hpp"
#include "sirius_context.hpp"
#include "transparent/paimon_trace.hpp"
#include "transparent/read_view_registry.hpp"
#include "yyjson.hpp"

#include <dirent.h>
#include <duckdb/execution/executor.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/optimizer/column_binding_replacer.hpp>
#include <duckdb/parallel/task_scheduler.hpp>
#include <duckdb/planner/binder.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/operator/logical_dummy_scan.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <duckdb/transaction/meta_transaction.hpp>
#include <paimon/fs/file_system_factory.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <format>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace sirius::planner {
struct testing::prepare_test_hooks {
  duckdb::ClientContext const* client;
  testing::paimon_plan_hook plan;
  testing::paimon_limit_hook limits;
  testing::paimon_make_scan_hook make_scan;
  uint64_t strict_device_bytes;
  testing::paimon_floor_observer observe;
  testing::paimon_read_observer read;
};
namespace {
using testing::prepare_test_hooks;
using namespace op::scan;
constexpr char profile[] = "paimon.get_bind_info.v1";
namespace sm             = scan_manager;
namespace pq             = op::scan::paimon_parquet;
constexpr uint64_t mib   = 1ULL << 20;

std::atomic<bool> has_prepare_hooks{false};
std::mutex hook_mutex;
std::vector<std::shared_ptr<prepare_test_hooks const>> hook_stack;

std::shared_ptr<prepare_test_hooks const> current_prepare_hooks(
  duckdb::ClientContext const& context)
{
  if (!has_prepare_hooks.load(std::memory_order_acquire)) return {};
  std::lock_guard lock(hook_mutex);
  for (auto it = hook_stack.rbegin(); it != hook_stack.rend(); ++it)
    if ((*it)->client == &context) return *it;
  return {};
}

bool is_capacity_decline(paimon_planning_error const& error, bool merge) noexcept
{
  if (error.reason != paimon_refusal::limit) return false;
  std::string_view const msg(error.what());
  return msg == "Paimon layout peak exceeds host grant" ||
         (merge && msg == "Paimon unit exceeds scan limit");
}

bool is_merge_capacity_decline(std::length_error const& error) noexcept
{
  std::string_view const msg(error.what());
  return msg == "Paimon merge run limit" || msg == "Paimon merge row limit" ||
         msg == "Paimon MERGE split exceeds budget" ||
         msg == "Paimon MERGE workspace exceeds budget" ||
         msg == "Paimon file exceeds decode budget" || msg.starts_with("Paimon MERGE needs ") ||
         msg.starts_with("Paimon group needs ");
}

// The last registration settles every scan's floor, even when that scan is empty.
// Keep layout, cancellation and other planning failures out of this conversion.
void register_sql_plan(paimon_query_budget const& budget,
                       size_t slot,
                       paimon_split_decision route,
                       paimon_query_budget::plan_limit bounds,
                       size_t live,
                       prepare_test_hooks const* hooks)
{
  if (hooks && hooks->observe) hooks->observe(route, bounds.max_g, bounds.resident_bytes);
  try {
    budget.register_plan(slot, bounds, live);
  } catch (paimon_query_floor_error const& error) {
    throw paimon_read_plan_declined(error.what());
  }
}

struct fd_snapshot {
  uint64_t limit, free;
};
fd_snapshot file_headroom()
{
  struct rlimit limit{};
  if (getrlimit(RLIMIT_NOFILE, &limit) != 0)
    throw std::runtime_error("Cannot inspect Paimon file descriptor limit");
  auto close = [](DIR* dir) { closedir(dir); };
  std::unique_ptr<DIR, decltype(close)> dir(opendir("/proc/self/fd"), close);
  if (!dir) throw std::runtime_error("Cannot inspect Paimon open file descriptors");
  // Include the directory itself as headroom for a trace or diagnostic open.
  uint64_t remaining = limit.rlim_cur;
  errno              = 0;
  while (auto* entry = readdir(dir.get())) {
    if (entry->d_name[0] != '.' && remaining) --remaining;
  }
  if (errno) throw std::runtime_error("Cannot count Paimon open file descriptors");
  return {limit.rlim_cur, remaining};
}
using plan_ptr = duckdb::unique_ptr<duckdb::LogicalOperator>;
struct retained_scan final : duckdb::FunctionData {
  paimon_sql_request::input request;
  paimon_split_decision route;
  std::vector<int32_t> optimized_ids;
  std::map<int32_t, int64_t> partition_equals;
  std::optional<paimon_sql_request::filter_node> filter;
  bool buffered_result{};
  size_t slot;
  fd_snapshot descriptors{};
  paimon_host_guard host_guard{};
  uint64_t protected_host{};
  std::shared_ptr<void> statement_permit, grant_permit;
  uint64_t fd_reserved{}, fd_query_limit{}, max_live_groups{};
  uint64_t host_available{}, host_share{}, host_retained{}, host_block{}, downgrade_workers{};
  uint64_t pool_bytes{}, cpus{}, workers{}, threads{}, scans{}, dv_scans{};
  pq::group_limits group_limits{};
  std::optional<paimon_query_budget> budget;
  uintptr_t identity;
  uint64_t scan_id;
  std::shared_ptr<gpu_ingestible> prepared;
  duckdb::unique_ptr<duckdb::FunctionData> Copy() const override
  {
    throw duckdb::NotImplementedException("Paimon requires a new statement binding");
  }
  bool Equals(duckdb::FunctionData const& other) const override { return this == &other; }
  bool SupportStatementCache() const override { return false; }
};
paimon_metadata_provider const* provider_for(duckdb::ClientContext& context)
{
  auto state = duckdb::get_sirius_connection_state(context);
  return state && state->has_paimon_inputs() ? state->paimon_provider() : nullptr;
}
std::string paimon_read_identity_key(paimon_binding const& metadata)
{
  duckdb::vector<duckdb::Value> options;
  for (auto const& [key, value] : metadata.options)
    options.push_back(
      duckdb::Value::STRUCT({{"key", duckdb::Value(key)}, {"value", duckdb::Value(value)}}));
  auto option_type = duckdb::LogicalType::STRUCT(
    {{"key", duckdb::LogicalType::VARCHAR}, {"value", duckdb::LogicalType::VARCHAR}});
  return op::scan::canonical_value_text(
    duckdb::Value::STRUCT({{"path", duckdb::Value(metadata.path)},
                           {"branch", duckdb::Value(metadata.branch)},
                           {"schema", duckdb::Value(metadata.schema_json)},
                           {"schema_id", duckdb::Value::BIGINT(metadata.schema_id)},
                           {"snapshot",
                            metadata.snapshot_id ? duckdb::Value::BIGINT(*metadata.snapshot_id)
                                                 : duckdb::Value(duckdb::LogicalType::BIGINT)},
                           {"options", duckdb::Value::LIST(option_type, std::move(options))}}));
}
bound_read_view capture(duckdb::BoundTableFunction const& function,
                        duckdb::FunctionData const* bind,
                        duckdb::ClientContext& context)
{
  auto* retained = dynamic_cast<retained_scan const*>(bind);
  auto key       = reinterpret_cast<uintptr_t>(bind);
  std::optional<paimon_binding> original;
  if (retained) {
    key = retained->identity;
  } else {
    auto provider = provider_for(context);
    if (provider) original = provider->capture(function, bind, context);
    if (!original) throw duckdb::InvalidInputException("Paimon bound identity unavailable");
  }
  // Include occurrence identity so self-joins cannot exchange bindings, even at
  // the same snapshot. The original CPU plan owns the binding throughout.
  auto const& metadata = retained ? *retained->request.binding : *original;
  bound_read_identity identity;
  identity.source = {"paimon_scan", source_kind::native_reader, profile};
  identity.data_view =
    provider_read_identity{std::to_string(key) + "/" + paimon_read_identity_key(metadata)};
  bound_read_view view;
  view.identity       = make_bound_read_identity(std::move(identity), {});
  view.transaction_id = context.ActiveTransaction().global_transaction_id;
  view.replay_policy  = {"paimon_scan",
                         transparent::byte_source_class::native_reader,
                         false,
                         "Paimon snapshot cannot be rebound"};
  return view;
}

pq::filter_node to_plan_filter(paimon_sql_request::filter_node const& src)
{
  using src_op   = paimon_sql_request::filter_node::op;
  using dst_op   = pq::filter_node::op;
  using src_kind = paimon_sql_request::field::kind;
  using dst_kind = pq::filter_literal::kind;
  auto map_op    = [](src_op o) -> dst_op {
    switch (o) {
      case src_op::and_op: return dst_op::and_op;
      case src_op::or_op: return dst_op::or_op;
      case src_op::equal: return dst_op::equal;
      case src_op::not_equal: return dst_op::not_equal;
      case src_op::less_than: return dst_op::less_than;
      case src_op::less_or_equal: return dst_op::less_or_equal;
      case src_op::greater_than: return dst_op::greater_than;
      case src_op::greater_or_equal: return dst_op::greater_or_equal;
      case src_op::in_list: return dst_op::in_list;
      case src_op::not_in_list: return dst_op::not_in_list;
      case src_op::is_null: return dst_op::is_null;
      case src_op::is_not_null: return dst_op::is_not_null;
    }
    throw std::logic_error("Unknown Paimon SQL filter op");
  };
  pq::filter_node dst{map_op(src.operation), src.field_id, {}, {}};
  dst.literals.reserve(src.literals.size());
  for (auto const& lit : src.literals) {
    auto const k =
      lit.type == src_kind::bigint
        ? dst_kind::bigint
        : (lit.type == src_kind::decimal12 ? dst_kind::decimal12 : dst_kind::decimal15);
    dst.literals.push_back({k, lit.unscaled});
  }
  dst.children.reserve(src.children.size());
  for (auto const& child : src.children)
    dst.children.push_back(to_plan_filter(child));
  return dst;
}

// DuckDB's generic GET deserializer can call the table function's binder.
// Substitute only leaves during serialization, restoring every slot on unwind.
// The candidate carries owned metadata and no provider callbacks.
struct scan_slot {
  plan_ptr* position;
  plan_ptr original;
  plan_ptr candidate;
};
struct leaf_guard {
  std::vector<scan_slot> scans;
  ~leaf_guard()
  {
    for (auto& scan : scans)
      if (scan.original) *scan.position = std::move(scan.original);
  }
  void mask(plan_ptr& node,
            paimon_sql_request& request,
            duckdb::LogicalOperator const* parent = nullptr)
  {
    using namespace duckdb;
    if (node->type == LogicalOperatorType::LOGICAL_EXECUTE ||
        node->type == LogicalOperatorType::LOGICAL_PREPARE)
      request.decline_copy("Paimon prepared execution requires the original binding");
    if (node->type != LogicalOperatorType::LOGICAL_GET) {
      if (node->children.empty())
        request.decline_copy("Paimon requires a scan leaf (no optimized binding)");
      for (auto& child : node->children)
        mask(child, request, node.get());
      return;
    }
    auto& get = node->Cast<LogicalGet>();
    if (get.function.GetName() != "paimon_scan")
      request.decline_copy("Paimon requires all scans to be paimon_scan");
    if (!get.children.empty() || get.table_filters.HasFilters() ||
        get.table_filters.HasMultiColumnFilters() || !get.projection_ids.empty())
      request.decline_copy("Paimon requires complete residuals above the scan");
    auto input = std::find_if(request.inputs.begin(), request.inputs.end(), [&](auto const& in) {
      return in.table_index == get.table_index.index;
    });
    if (input == request.inputs.end() || !input->binding || input->field_ids.empty())
      request.decline_copy("Paimon requires a verified ordered projection");
    // Keep an authenticated, unnumbered empty binding on the original plan.
    // No RAW input exists. Finalization applies the whole-plan fallback policy.
    if (!input->binding->snapshot_id) request.decline_copy("Paimon empty at bind");
    static std::atomic<uint64_t> next{1};
    auto data              = make_uniq<retained_scan>();
    auto const& m          = *input->binding;
    data->partition_equals = input->partition_equals(parent);
    data->filter           = input->filter_predicate(parent);
    auto plan_filter       = data->filter ? std::optional{to_plan_filter(*data->filter)}
                                          : std::optional<pq::filter_node>{};
    try {
      data->route = classify_paimon_read({m.path,
                                          m.branch,
                                          m.schema_json,
                                          m.schema_id,
                                          m.snapshot_id,
                                          m.options,
                                          data->partition_equals,
                                          std::move(plan_filter)},
                                         input->field_ids);
    } catch (paimon_planning_error const& error) {
      if (error.reason == paimon_refusal::unsupported)
        request.decline_copy("Paimon unsupported read profile");
      throw;
    }
    using decision = paimon_split_decision;
    if (data->route != decision::raw && data->route != decision::raw_dv &&
        data->route != decision::merge)
      request.decline_copy("Paimon missing split eligibility");
    // classify_paimon_read selects a physical layout. Only the plan at the
    // same snapshot can prove RAW visibility, including First Row without a DV.
#ifndef SIRIUS_PAIMON_DV
    if (data->route == decision::raw_dv) {
      input->refusal = "native DV disabled";
      throw NotImplementedException(input->refusal);
    }
#endif
#ifndef SIRIUS_PAIMON_MOR
    if (data->route == decision::merge) {
      input->refusal = "native MOR disabled";
      throw NotImplementedException(input->refusal);
    }
#endif
    data->request  = *input;
    data->slot     = static_cast<size_t>(input - request.inputs.begin());
    data->identity = reinterpret_cast<uintptr_t>(get.bind_data.get());
    data->scan_id  = next.fetch_add(1);
    TableFunction fn(Identifier("paimon_scan"), {}, nullptr);
    fn.projection_pushdown = true;
    auto copy              = make_uniq<LogicalGet>(
      get.table_index, BoundTableFunction(fn), std::move(data), get.returned_types, get.names);
    copy->SetColumnIds(vector<ColumnIndex>(get.GetColumnIds()));
    copy->types                 = get.types;
    copy->estimated_cardinality = get.estimated_cardinality;
    auto placeholder            = make_uniq<LogicalDummyScan>(get.table_index);
    scans.push_back({&node, nullptr, std::move(copy)});
    scans.back().original = std::move(node);
    node                  = std::move(placeholder);
  }
  void fill(plan_ptr& root, plan_ptr& node, duckdb::Binder& binder)
  {
    using namespace duckdb;
    if (node->type == LogicalOperatorType::LOGICAL_DUMMY_SCAN) {
      auto id = node->Cast<LogicalDummyScan>().table_index;
      for (auto& scan : scans) {
        if (scan.candidate && scan.candidate->Cast<LogicalGet>().table_index == id) {
          node       = std::move(scan.candidate);
          auto& get  = node->Cast<LogicalGet>();
          auto& data = dynamic_cast<retained_scan&>(*get.bind_data);
          auto& ids  = data.request.field_ids;
          // Keyed readers return logical schema order after restoring partition
          // columns. Restore the optimizer's bindings below every residual.
          auto const& schema = data.request.schema;
          if (data.route != paimon_split_decision::raw &&
              !std::equal(
                ids.begin(), ids.end(), schema.begin(), schema.end(), [](auto id, auto const& f) {
                  return id == f.id;
                })) {
            // Some optimizer configurations leave the output types unresolved.
            // Resolve only the isolated copy, then check the original projection.
            if (get.types.empty()) get.ResolveOperatorTypes();
            if (get.returned_types.size() != schema.size() || get.types.size() != ids.size() ||
                get.GetColumnIds().size() != ids.size())
              throw InvalidInputException("Paimon keyed projection changed");
            auto bindings    = get.GetColumnBindings();
            auto const outer = binder.GenerateTableIndex();
            vector<unique_ptr<Expression>> expressions;
            for (size_t i = 0; i < ids.size(); ++i) {
              auto ordinal = get.GetColumnIds()[i].GetPrimaryIndex();
              if (ordinal >= schema.size() || schema[ordinal].id != ids[i])
                throw InvalidInputException("Paimon keyed column changed");
              expressions.push_back(make_uniq<BoundColumnRefExpression>(
                get.returned_types[ordinal],
                ColumnBinding(get.table_index, ProjectionIndex(ordinal))));
            }
            data.optimized_ids.swap(ids);
            vector<ColumnIndex> columns;
            for (size_t i = 0; i < schema.size(); ++i) {
              columns.emplace_back(i);
              ids.push_back(schema[i].id);
            }
            get.SetColumnIds(std::move(columns));
            get.types       = get.returned_types;
            auto projection = make_uniq<LogicalProjection>(outer, std::move(expressions));
            projection->AddChild(std::move(node));
            node = std::move(projection);
            ColumnBindingReplacer replace;
            replace.AddReplacements(bindings, node->GetColumnBindings());
            replace.stop_operator = node.get();
            replace.VisitOperator(*root);
          }
          return;
        }
      }
      throw InvalidInputException("Unexpected Paimon scan occurrence");
    }
    for (auto& child : node->children)
      fill(root, child, binder);
  }
};
std::string trace_binding(retained_scan const& scan,
                          uint64_t query,
                          sirius_config const& config,
                          sm::admission_decision const& admission,
                          paimon_append_plan const& plan,
                          uint64_t final_grant,
                          uint64_t dv_capacity,
                          size_t files,
                          size_t window)
{
  using namespace duckdb_yyjson;
  auto const& meta = *scan.request.binding;
  if (!meta.snapshot_id) return {};
  std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)> doc(yyjson_mut_doc_new(nullptr),
                                                                      yyjson_mut_doc_free);
  auto* d             = doc.get();
  auto root           = yyjson_mut_obj(d);
  auto const& manager = config.get_scan_manager_config();
  auto const workers  = scan.workers;
  auto const options  = manager.preparation.resolve(workers);
  auto const usage    = plan.pool_usage();
  yyjson_mut_doc_set_root(d, root);
  if (!yyjson_mut_obj_add_str(d, root, "event", "bind") ||
      !yyjson_mut_obj_add_uint(d, root, "pid", static_cast<uint64_t>(::getpid())) ||
      !yyjson_mut_obj_add_uint(d, root, "query_id", query) ||
      !yyjson_mut_obj_add_uint(d, root, "scan_id", scan.scan_id) ||
      !yyjson_mut_obj_add_uint(d, root, "host_requested", admission.c_requested) ||
      !yyjson_mut_obj_add_uint(d, root, "host_granted", admission.c_obtained) ||
      (final_grant && !yyjson_mut_obj_add_uint(d, root, "host_after_bind", final_grant)) ||
      !yyjson_mut_obj_add_uint(d, root, "host_available", scan.host_available) ||
      !yyjson_mut_obj_add_uint(d, root, "host_share", scan.host_share) ||
      !yyjson_mut_obj_add_uint(d, root, "host_retained", scan.host_retained) ||
      !yyjson_mut_obj_add_uint(d, root, "host_block", scan.host_block) ||
      !yyjson_mut_obj_add_uint(d, root, "downgrade_workers", scan.downgrade_workers) ||
      !yyjson_mut_obj_add_uint(d, root, "fd_limit", scan.descriptors.limit) ||
      !yyjson_mut_obj_add_uint(d, root, "fd_headroom", scan.descriptors.free) ||
      !yyjson_mut_obj_add_uint(d, root, "fd_reserved", scan.fd_reserved) ||
      !yyjson_mut_obj_add_uint(d, root, "fd_query_limit", scan.fd_query_limit) ||
      !yyjson_mut_obj_add_uint(d, root, "max_live_groups", scan.max_live_groups) ||
      !yyjson_mut_obj_add_uint(d, root, "handle_share", scan.group_limits.handle_share) ||
      !yyjson_mut_obj_add_uint(d, root, "group_host_limit", scan.group_limits.host_bytes) ||
      !yyjson_mut_obj_add_uint(d, root, "device_hard", scan.group_limits.grant_limit) ||
      !yyjson_mut_obj_add_uint(
        d, root, "max_concurrent_queries", config.max_concurrent_queries()) ||
      !yyjson_mut_obj_add_uint(d,
                               root,
                               "pipeline_workers_per_gpu",
                               config.get_gpu_pipeline_executor_config().num_threads) ||
      !yyjson_mut_obj_add_uint(d, root, "pipeline_slots", scan.group_limits.execution_slots) ||
      !yyjson_mut_obj_add_uint(d, root, "metadata_workers", workers) ||
      !yyjson_mut_obj_add_uint(d, root, "lookahead_batches", options.lookahead_batches) ||
      !yyjson_mut_obj_add_uint(
        d, root, "max_inflight_metadata_jobs", options.max_inflight_metadata_jobs) ||
      !yyjson_mut_obj_add_uint(d, root, "max_inflight_dv_jobs", options.max_inflight_dv_jobs) ||
      !yyjson_mut_obj_add_uint(
        d, root, "configured_scan_cpus", manager.thread_pool.cpu_affinity_list.size()) ||
      !yyjson_mut_obj_add_uint(d, root, "scan_cpus", scan.cpus) ||
      !yyjson_mut_obj_add_uint(d, root, "sql_threads", scan.threads) ||
      !yyjson_mut_obj_add_uint(d, root, "scan_count", scan.scans) ||
      !yyjson_mut_obj_add_uint(d, root, "dv_scans", scan.dv_scans) ||
      !yyjson_mut_obj_add_uint(d, root, "sdk_pool_bytes", scan.pool_bytes) ||
      !yyjson_mut_obj_add_uint(d, root, "sdk_plan_bytes", usage.current_bytes) ||
      !yyjson_mut_obj_add_uint(d, root, "sdk_plan_peak_bytes", usage.peak_bytes) ||
      !yyjson_mut_obj_add_uint(d, root, "dv_capacity_bytes", dv_capacity) ||
      !yyjson_mut_obj_add_uint(d, root, "window_limit", window) ||
      !yyjson_mut_obj_add_str(d, root, "table", meta.path.c_str()) ||
      !yyjson_mut_obj_add_str(d, root, "branch", meta.branch.c_str()) ||
      !yyjson_mut_obj_add_sint(d, root, "schema_id", meta.schema_id) ||
      !yyjson_mut_obj_add_sint(d, root, "snapshot_id", *meta.snapshot_id))
    throw std::bad_alloc();
  auto predicates = yyjson_mut_obj_add_obj(d, root, "partition_equals");
  if (!predicates) throw std::bad_alloc();
  for (auto [id, value] : scan.partition_equals) {
    auto key     = yyjson_mut_strcpy(d, std::to_string(id).c_str());
    auto literal = yyjson_mut_sint(d, value);
    if (!key || !literal || !yyjson_mut_obj_add(predicates, key, literal)) throw std::bad_alloc();
  }
  if (!yyjson_mut_obj_add_bool(d, root, "partition_pruned_empty", plan.partition_pruned_empty) ||
      !yyjson_mut_obj_add_uint(d, root, "planned_splits", plan.splits.size()) ||
      !yyjson_mut_obj_add_uint(d, root, "planned_files", files))
    throw std::bad_alloc();
  auto ids = yyjson_mut_obj_add_arr(d, root, "field_ids");
  for (auto field : scan.request.field_ids)
    if (!yyjson_mut_arr_add_sint(d, ids, field)) throw std::bad_alloc();
  if (!scan.optimized_ids.empty()) {
    auto original = yyjson_mut_obj_add_arr(d, root, "optimized_field_ids");
    for (auto id : scan.optimized_ids)
      if (!yyjson_mut_arr_add_sint(d, original, id)) throw std::bad_alloc();
  }
  std::unique_ptr<char, decltype(&std::free)> line(yyjson_mut_write(d, 0, nullptr), std::free);
  if (!line) throw std::bad_alloc();
  return std::string(line.get());
}

certification_result certify(bound_table_scan const&,
                             op::sirius_physical_table_scan const& scan,
                             duckdb::ClientContext&,
                             scan_contract_provenance&)
{
  auto data = dynamic_cast<retained_scan const*>(scan.bind_data.get());
  if (!data || scan.table_filters || !scan.projection_ids.empty() ||
      data->request.field_ids.size() != scan.column_ids.size())
    throw duckdb::NotImplementedException("Paimon requires an authenticated direct projection");
  for (size_t i = 0; i < scan.column_ids.size(); ++i) {
    auto const& id = scan.column_ids[i];
    if (!id.HasPrimaryIndex() || id.HasChildren() ||
        id.GetPrimaryIndex() >= data->request.schema.size() ||
        data->request.schema[id.GetPrimaryIndex()].id != data->request.field_ids[i])
      throw duckdb::InvalidInputException("Paimon physical column order changed");
  }
  scan.read_views->bind_split_validator(scan.contract_id, pq::append_split_validator());
  certification_result result;
  result.verdict      = eligibility_verdict::supported;
  result.later_checks = {};
  return result;
}
[[noreturn]] void decline_split_plan(retained_scan const& scan, char const* reason)
{
  // Slots follow the original bindings, independent of preparation order.
  // A sibling may have been planned already or never visited.
  std::string message;
  for (size_t i = 0; i < scan.scans; ++i) {
    if (i) message += ' ';
    message += std::format("[input {}: {}]", i, i == scan.slot ? reason : "not admitted");
  }
  throw paimon_read_plan_declined(message);
}

std::shared_ptr<paimon_append_plan const> plan_input(retained_scan const& scan,
                                                     prepare_test_hooks const* hooks,
                                                     sm::preparation_stop_token stop)
{
  auto const& input = scan.request;
  auto const& m     = *input.binding;
  paimon_read_metadata metadata{
    m.path,
    m.branch,
    m.schema_json,
    m.schema_id,
    m.snapshot_id,
    m.options,
    scan.partition_equals,
    scan.filter ? std::optional{to_plan_filter(*scan.filter)} : std::optional<pq::filter_node>{}};
  using decision            = paimon_append_plan::decision;
  auto const expected_route = scan.route;
  paimon_planning_environment env{
    {}, {}, {4096, 65536, 32 * mib, 8 * mib, 8 * mib, mib, scan.pool_bytes}, {}};
  if (m.snapshot_id) {
    env.modules = load_paimon_append_modules();
    auto local  = ::paimon::FileSystemFactory::Get("local", m.path, {});
    if (!local.ok()) throw std::runtime_error("Paimon local filesystem unavailable");
    env.filesystem   = std::move(local).value();
    env.reserve_pool = [budget = *scan.budget, slot = scan.slot](uint64_t bytes) {
      return budget.reserve_pool(slot, bytes);
    };
    env.shrink_pool = [budget = *scan.budget, slot = scan.slot](uint64_t bytes) {
      budget.shrink_pool(slot, bytes);
    };
  }
  auto result = plan_paimon_append(metadata, input.field_ids, std::move(env), stop);
  if (!result || result->snapshot_id != m.snapshot_id || result->schema_id != m.schema_id ||
      result->fields.size() != input.field_ids.size())
    throw duckdb::InvalidInputException("Paimon planned identity changed");
  using kind = paimon_sql_request::field::kind;
  for (size_t i = 0; i < result->fields.size(); ++i) {
    auto const& actual = result->fields[i];
    auto id            = input.field_ids[i];
    auto expected      = std::find_if(
      input.schema.begin(), input.schema.end(), [&](auto const& f) { return f.id == id; });
    if (expected == input.schema.end() || actual.id != id || actual.name != expected->name ||
        actual.nullable != expected->nullable ||
        !((expected->type == kind::bigint && actual.type == "BIGINT") ||
          (expected->type == kind::decimal12 && actual.type == "DECIMAL(12, 2)") ||
          (expected->type == kind::decimal15 && actual.type == "DECIMAL(15, 2)")))
      throw duckdb::InvalidInputException("Paimon planned field changed");
  }
  if (hooks && hooks->read) hooks->read(metadata, *result);
  if (result->partition_pruned_empty) {
    if ((scan.partition_equals.empty() && !scan.filter.has_value()) || !result->snapshot_id ||
        !result->owner || result->admission != decision::empty || !result->splits.empty() ||
        !result->raw_splits.empty())
      throw duckdb::InvalidInputException("Inconsistent Paimon partition pruning result");
    // No group or resident layout is needed. The exhausted reader cannot
    // register bounds, so this is the only registration for this scan.
    register_sql_plan(*scan.budget, scan.slot, decision::empty, {}, scan.max_live_groups, hooks);
    return result;
  }
  if (result->admission == decision::empty)
    decline_split_plan(scan, "Paimon empty plan has no RAW scan");
  if (result->admission != expected_route || result->raw_splits.empty())
    decline_split_plan(scan, "Paimon missing_split_eligibility");
  return result;
}

// DuckDB exposes an interrupt flag, not a stop_token. Join the single planning
// worker before a failed bind can roll back any of the statement's grants.
auto plan_bound(retained_scan const& data,
                duckdb::ClientContext& context,
                prepare_test_hooks const* hooks)
{
  // Close clears the result buffer before draining this task, without setting
  // the interrupt flag. Check on the DuckDB task, never on the SDK thread.
  auto check_cancel = [&] {
    context.BlockingInterruptCheck();
    if (data.buffered_result && !duckdb::Executor::Get(context).GetResultBuffer())
      throw duckdb::InterruptException();
  };
  check_cancel();
  std::packaged_task<std::shared_ptr<paimon_append_plan const>(std::stop_token)> task(
    [&data, hooks](std::stop_token token) {
      return plan_input(data, hooks, sm::preparation_stop_token(token));
    });
  auto result = task.get_future();
  std::jthread worker(std::move(task));
  // Unwinding the jthread requests stop and joins before the grants unwind.
  while (result.wait_for(paimon_interrupt_poll) != std::future_status::ready)
    check_cancel();
  auto plan = result.get();  // Preserve a completed SDK failure.
  check_cancel();
  return plan;
}
std::optional<sm::preparation_request> prepare(op::sirius_physical_table_scan& scan,
                                               operator_params const& params,
                                               duckdb::ClientContext& context)
{
  if (params.distributed())
    throw duckdb::NotImplementedException("Paimon native scans require local execution");
  auto state = duckdb::get_sirius_connection_state(context);
  if (!state || !state->paimon_request())
    throw duckdb::InvalidInputException("Paimon request expired before preparation");
  auto* request = state->paimon_request();
  auto& data    = dynamic_cast<retained_scan&>(*scan.bind_data);
  auto contract = scan.contract_id;
  auto& budget  = data.budget.value();
  return sm::preparation_request{
    {{}, {budget.host_request(data.slot)}, true},
    [&data, &context, request](sm::preparation_ledger& ledger) {
      request->preparation_started = true;
      data.budget->prepare(ledger);
      if (data.slot == 0) {
        ledger.hold_until_release(std::move(data.statement_permit));
        auto runtime = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
        if (!runtime) throw duckdb::InvalidInputException("Missing Paimon runtime");
        auto hosts =
          runtime->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
        if (hosts.empty()) throw duckdb::InvalidInputException("Missing Paimon HOST space");
        data.host_guard.check(hosts.front()->get_id().device_id,
                              hosts.front()->get_available_memory());
        data.grant_permit.reset();
      }
    },
    [&data, contract, &context, views = scan.read_views, types = scan.duckdb_types](
      std::shared_ptr<sm::preparation_admission> admission) {
      auto const hooks = current_prepare_hooks(context);
      auto plan =
        hooks && hooks->plan ? hooks->plan(data.slot) : plan_bound(data, context, hooks.get());
      auto& limits = data.group_limits;
      if (hooks && hooks->limits)
        hooks->limits(data.slot, limits.handle_share, limits.compressed_bytes);
      auto const merge = data.route == paimon_split_decision::merge;
      if (merge && !plan->partition_pruned_empty) {
        // admit_paimon_query (source_handles) guarantees max_live_groups >= 1.
        if (!data.max_live_groups) throw std::logic_error("Missing Paimon live group share");
        // A merge split wider than the file-handle share or whole-split capacity
        // can never run natively. Decline before execution so the original bound
        // DuckDB plan can run when fallback is enabled.
        try {
          limits.files = merge_width(*plan, limits.handle_share);
        } catch (paimon_planning_error const& error) {
          if (error.reason == paimon_refusal::limit) throw paimon_read_plan_declined(error.what());
          throw;
        }
        auto const share =
          paimon_resources::file_budget{data.max_live_groups, limits.handle_share}.for_merge(
            limits.files);
        data.max_live_groups = share.live_groups;
        limits.handle_share  = share.handles;
        limits.preparation_depth =
          std::min({limits.preparation_depth, share.live_groups, plan->raw_splits.size()});
      }
      size_t files = 0;
      for (auto const& split : plan->splits)
        files += split.files.size();
      // An exhausted reader never registers a group. Keep its construction
      // window positive, but report zero jobs for an empty plan.
      if (!merge && files) limits.preparation_depth = std::min(limits.preparation_depth, files);
      auto const window = limits.preparation_depth;
      auto const capacity =
        (data.route == paimon_split_decision::raw_dv && plan->has_deletion_index())
          ? plan->dv_capacity_bytes()
          : uint64_t{0};
      auto path        = std::getenv("SIRIUS_PAIMON_TRACE");
      bool const trace = path && *path;
      auto runtime     = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
      if (!runtime || !admission) throw duckdb::InvalidInputException("Missing Paimon admission");
      // Registration is synchronous. Only the last slot can settle the shared
      // surplus. An empty scan registers in plan_input and skips register_bounds.
      uint64_t final_grant = 0;
      auto settle_host     = [&] {
        auto target = data.budget->tighten_host_after_bind();
        if (!target && data.scans != 1) return;
        // A second reservation must not consume another planner's headroom
        // between its snapshot and grant check. Keep the old grant on contention.
        exec::query_admission::permit replacement;
        if (target && *target &&
            (*target - 1) / data.host_block < (data.host_retained - 1) / data.host_block)
          replacement = runtime->try_paimon_grant();
        final_grant = admission->try_trim_retained(
          data.host_retained, replacement ? *target : data.host_retained, data.protected_host);
      };
      // Exact DuckDB output types are in physical projection order, including filter-only fields.
      if (types.size() != plan->fields.size())
        throw duckdb::InvalidInputException("Paimon physical projection changed");
      for (size_t i = 0; i < types.size(); ++i) {
        auto const& type = plan->fields[i].type;
        if (!((type == "BIGINT" && types[i] == duckdb::LogicalType::BIGINT) ||
              (type == "DECIMAL(12, 2)" && types[i] == duckdb::LogicalType::DECIMAL(12, 2)) ||
              (type == "DECIMAL(15, 2)" && types[i] == duckdb::LogicalType::DECIMAL(15, 2))))
          throw duckdb::InvalidInputException("Paimon physical type changed");
      }
      // The source checks remaining work before claiming. Keep its byte
      // estimate and the budget's unstarted count on the same window.
      // Whole-split MOR capacity or resident-layout bounds that exceed the
      // statement budget decline before any task or trace event is published;
      // internal layout/grant invariant errors still propagate unmodified.
      try {
        if (hooks && hooks->make_scan) hooks->make_scan(data.slot);
        data.prepared = pq::make_append_scan(
          plan,
          contract,
          limits,
          [budget = *data.budget, slot = data.slot](pq::group_size const& group) {
            return budget.reserve_group(
              slot, group.host_bytes, group.device_bytes, {}, group.dv_bytes);
          },
          data.scan_id,
          [budget = *data.budget](sm::preparation_wakeup wake) {
            budget.bind_wakeup(std::move(wake));
          },
          window,
          [&](uint64_t host,
              uint64_t device,
              uint64_t waiting,
              uint64_t resident,
              uint64_t device_per_host) {
            // RAW and DV may retain packed inputs. The budget checks every
            // charge against the peak reserved for this slot.
            if (merge && !resident) throw std::logic_error("Missing Paimon merge layout charge");
            register_sql_plan(
              *data.budget,
              data.slot,
              data.route,
              {host, device, waiting, window, resident, capacity, !merge, trace, device_per_host},
              data.max_live_groups,
              hooks.get());
            settle_host();
            return data.scans == 1 && data.route == paimon_split_decision::raw
                     ? paimon_sort_capacity(runtime->get_config().get_memory_space_configs(),
                                            final_grant)
                     : uint64_t{0};
          },
          paimon_query_budget::notify_started,
          paimon_query_budget::notify_finished,
          // The layout owner retains this backing. Group leases cover only transient work.
          [budget = *data.budget, slot = data.slot](uint64_t peak) {
            return budget.reserve_resident(slot, peak);
          },
          [budget = *data.budget, slot = data.slot] {
            auto a = budget.available(slot);
            return pq::group_capacity{
              a.host_bytes, a.device_bytes, a.window, a.positions, a.dv_bytes};
          },
          paimon_query_budget::notify_prepared,
          capacity);
      } catch (paimon_planning_error const& error) {
        if (is_capacity_decline(error, merge)) throw paimon_read_plan_declined(error.what());
        throw;
      } catch (std::length_error const& error) {
        if (merge && is_merge_capacity_decline(error))
          throw paimon_read_plan_declined(error.what());
        throw;
      }
      if (!data.prepared) throw duckdb::InvalidInputException("Missing Paimon scan");
      if (plan->partition_pruned_empty) settle_host();
      if (trace) {
        if (!views->paimon_events) {
          static std::atomic<uint64_t> sequence{1};
          views->paimon_events        = std::make_shared<transparent::paimon_trace>();
          views->paimon_events->query = sequence.fetch_add(1);
        }
        auto line = trace_binding(data,
                                  views->paimon_events->query,
                                  runtime->get_config(),
                                  admission->decision,
                                  *plan,
                                  final_grant,
                                  capacity,
                                  files,
                                  files ? window : 0);
        if (!line.empty()) views->paimon_events->pending_binds.push_back(std::move(line));
        views->paimon_events->budgets.emplace_back([pool   = plan->pool_observer(),
                                                    budget = *data.budget,
                                                    slot   = data.slot,
                                                    id     = data.scan_id](auto d, auto array) {
          using namespace duckdb_yyjson;
          auto usage = pool();
          auto stats = budget.statistics(slot);
          auto row   = yyjson_mut_arr_add_obj(d, array);
          return row && yyjson_mut_obj_add_uint(d, row, "scan_id", id) &&
                 yyjson_mut_obj_add_uint(d, row, "sdk_current_bytes", usage.current_bytes) &&
                 yyjson_mut_obj_add_uint(d, row, "sdk_peak_bytes", usage.peak_bytes) &&
                 yyjson_mut_obj_add_uint(d, row, "pending_count", stats.pending_count) &&
                 yyjson_mut_obj_add_uint(d, row, "retry_count", stats.retry_count) &&
                 yyjson_mut_obj_add_uint(d, row, "wake_count", stats.wake_count) &&
                 yyjson_mut_obj_add_uint(d, row, "wait_ns", stats.wait_ns) &&
                 yyjson_mut_obj_add_uint(d, row, "peak_live", stats.peak_live) &&
                 yyjson_mut_obj_add_uint(d, row, "peak_query_dv_jobs", stats.peak_query_dv_jobs) &&
                 yyjson_mut_obj_add_uint(d, row, "peak_host_bytes", stats.peak_host_bytes) &&
                 yyjson_mut_obj_add_uint(d, row, "peak_device_bytes", stats.peak_device_bytes) &&
                 yyjson_mut_obj_add_uint(d, row, "peak_dv_bytes", stats.peak_dv_bytes);
        });
      }
    },
    [&data, views = scan.read_views]() noexcept {
      data.budget->cancel();
      data.prepared.reset();
      if (views) views->paimon_events.reset();
    }};
}
duckdb::unique_ptr<op::sirius_physical_operator> lower(op::sirius_physical_table_scan& scan,
                                                       operator_params const& params,
                                                       duckdb::ClientContext& context,
                                                       dynamic_filter_apply_mode mode)
{
  auto& data = dynamic_cast<retained_scan&>(*scan.bind_data);
  // All preparation_request::bind callbacks must have registered their plans.
  data.budget->require_ready();
  auto const expected = data.scans;
  auto const views    = scan.read_views;
  auto result         = lower_prepared_scan(std::move(data.prepared), scan, params, context, mode);
  if (views && views->paimon_events &&
      views->paimon_events->lowered.fetch_add(1, std::memory_order_acq_rel) + 1 == expected)
    views->paimon_events->flush_binds();
  return result;
}
}  // namespace

namespace testing {
scoped_paimon_prepare_hooks::scoped_paimon_prepare_hooks(duckdb::ClientContext& context,
                                                         paimon_plan_hook plan,
                                                         paimon_limit_hook limits,
                                                         paimon_make_scan_hook make_scan,
                                                         uint64_t strict_device_bytes,
                                                         paimon_floor_observer observe,
                                                         paimon_read_observer read)
{
  frame_ = std::make_shared<prepare_test_hooks const>(prepare_test_hooks{&context,
                                                                         std::move(plan),
                                                                         std::move(limits),
                                                                         std::move(make_scan),
                                                                         strict_device_bytes,
                                                                         std::move(observe),
                                                                         std::move(read)});
  std::lock_guard lock(hook_mutex);
  hook_stack.push_back(frame_);
  has_prepare_hooks.store(true, std::memory_order_release);
}
scoped_paimon_prepare_hooks::~scoped_paimon_prepare_hooks()
{
  std::lock_guard lock(hook_mutex);
  std::erase(hook_stack, frame_);
  has_prepare_hooks.store(!hook_stack.empty(), std::memory_order_release);
}
}  // namespace testing

connector const* lookup_paimon(duckdb::BoundTableFunction const& function,
                               duckdb::FunctionData const* data,
                               duckdb::ClientContext& context)
{
  if (!paimon_sql_request::enabled(context)) return nullptr;
  if (!dynamic_cast<retained_scan const*>(data)) {
    auto provider = provider_for(context);
    if (!provider || !provider->capture(function, data, context)) return nullptr;
  }
  static connector const entry{
    .function_name              = "paimon_scan",
    .kind                       = source_kind::native_reader,
    .registry_profile           = profile,
    .bind_data_matches          = [](duckdb::FunctionData const* d) { return d != nullptr; },
    .lower                      = lower,
    .filter_mode                = dynamic_filter_apply_mode::MEMBERSHIP_MASKS_ONLY,
    .byte_source                = transparent::byte_source_class::native_reader,
    .permits_cpu_replay         = false,
    .selector_outside_bind_data = false,
    .decline_reason             = nullptr,
    .provider                   = std::nullopt,
    .certify                    = certify,
    .capture                    = capture,
    .prepare                    = prepare};
  return &entry;
}
plan_ptr copy_paimon_query(plan_ptr& root,
                           paimon_sql_request& request,
                           duckdb::ClientContext& context,
                           duckdb::Binder& binder)
{
  leaf_guard guard;
  guard.mask(root, request);
  auto n = guard.scans.size();
  if (!n || n != request.inputs.size()) request.decline_copy("Paimon requires all original scans");
  plan_ptr copy;
  try {
    copy = root->Copy(context);
    guard.fill(copy, copy, binder);
  } catch (duckdb::NotImplementedException const&) {
    request.decline_copy("Paimon optimized plan could not be copied");
  }
  for (auto& scan : guard.scans)
    if (scan.candidate) throw duckdb::InvalidInputException("Lost Paimon scan during plan copy");
  return copy;
}

// Resolve volatile HOST and file headroom only after the statement reaches the front
// of its queue. The optimizer copy owns only the verified bindings and projections.
void admit_paimon_query(duckdb::LogicalOperator& root,
                        size_t n,
                        duckdb::ClientContext& context,
                        bool buffered,
                        std::shared_ptr<void> permit,
                        std::shared_ptr<void> grant)
{
  std::vector<paimon_query_budget::scan_limit> slots(n);
  std::vector<retained_scan*> scans(n);
  auto runtime = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (!runtime) throw duckdb::InvalidInputException("Missing Paimon runtime");
  auto const& config   = runtime->get_config();
  auto const& manager  = config.get_scan_manager_config();
  auto& memory_manager = runtime->get_memory_manager();
  auto hosts           = memory_manager.get_memory_spaces_for_tier(cucascade::memory::Tier::HOST);
  if (hosts.empty()) throw duckdb::InvalidInputException("Missing Paimon HOST space");
  // Match prepare_statement_resources' provider and target, without reserving twice.
  sm::host_reservation_provider provider(memory_manager);
  auto const target        = hosts.front()->get_id();
  auto block               = provider.allocation_granularity(target);
  auto const available     = hosts.front()->get_available_memory();
  auto const& scan_manager = runtime->get_scan_manager();
  auto const workers       = scan_manager.metadata_workers();
  size_t dv = 0, merges = 0;
  auto visit = [&](auto& self, duckdb::LogicalOperator& node) -> void {
    if (node.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
      auto& get  = node.Cast<duckdb::LogicalGet>();
      auto& scan = dynamic_cast<retained_scan&>(*get.bind_data);
      if (scans.at(scan.slot)) throw duckdb::InvalidInputException("Repeated Paimon binding");
      scans[scan.slot] = &scan;
      dv += scan.route == paimon_split_decision::raw_dv;
      merges += scan.route == paimon_split_decision::merge;
    }
    for (auto& child : node.children)
      self(self, *child);
  };
  visit(visit, root);
  if (scans.empty() || std::ranges::find(scans, nullptr) != scans.end())
    throw duckdb::InvalidInputException("Lost Paimon binding");
  auto const headroom   = file_headroom();
  auto const resolve_at = [&](uint64_t host_available) {
    return resolve_paimon_resources(config.get_memory_space_configs(),
                                    config.max_concurrent_queries(),
                                    config.get_gpu_pipeline_executor_config().num_threads,
                                    workers,
                                    manager.preparation,
                                    block,
                                    config.get_downgrade_executor_config().thread_pool.num_threads,
                                    [&](int node) {
                                      return provider.allocation_granularity(
                                        sm::memory_space_id{cucascade::memory::Tier::HOST, node});
                                    },
                                    {target.device_id, host_available});
  };
  struct resolved_host_budget {
    paimon_resources resources;
    paimon_resources::statement_files fd;
    uint64_t pool;
    uint64_t requested;
  };
  auto const compute_host_budget = [&](uint64_t host_available) -> resolved_host_budget {
    auto res = resolve_at(host_available);
    auto fd_shares =
      res.source_handles(headroom.free, config.max_concurrent_queries(), n, dv, merges);
    auto sdk = res.sdk_pool(n);
    auto req = res.host_request(
      n,
      merges,
      merges == n ? fd_shares.merge.live_groups : fd_shares.independent.live_groups,
      sdk,
      merge_limits.host_bytes);
    return {res, fd_shares, sdk, req};
  };
  std::optional<resolved_host_budget> sized;
  try {
    sized.emplace(compute_host_budget(available));
  } catch (std::invalid_argument const& error) {
    // Distinguish transient live HOST contention from an impossible static
    // configuration so prepare_paimon can drop its execution slot and retry
    // only when full configured capacity would admit this statement.
    std::optional<uint64_t> minimum;
    try {
      auto const full = compute_host_budget(std::numeric_limits<uint64_t>::max());
      minimum         = full.resources.minimum_host_available(n);
    } catch (std::invalid_argument const&) {
    }
    if (minimum) throw paimon_host_contention(error.what(), *minimum);
    throw;
  }
  auto const& resources = sized->resources;
  auto const& fd        = sized->fd;
  auto const pool       = sized->pool;
  auto const requested  = sized->requested;
  std::set<int> cpus;
  for (auto const& domain : scan_manager.metadata_domains().cpus)
    cpus.insert(domain.begin(), domain.end());
  auto const threads = duckdb::TaskScheduler::GetScheduler(context).NumberOfThreads();
  auto const options = manager.preparation.resolve(workers);
  auto const jobs    = resources.preparation_window(
    cpus.size(), threads, config.max_concurrent_queries(), n, options.max_inflight_metadata_jobs);
  auto const depth    = std::min(fd.independent.live_groups, jobs);
  auto const dv_depth = dv && options.max_inflight_dv_jobs
                          ? std::min(depth, std::max<size_t>(1, options.max_inflight_dv_jobs / dv))
                          : depth;
  auto const net      = requested - n * pool;
  for (auto* scan : scans) {
    scan->buffered_result = buffered;
    auto& limits          = scan->group_limits;
    if (scan->route == paimon_split_decision::merge) {
      limits            = merge_limits;
      limits.host_bytes = std::min(limits.host_bytes, net);
    } else {
      limits.host_bytes       = net;
      limits.compressed_bytes = net;
      limits.device_bytes     = resources.hard;
      // Reserve device scratch for cuDF Parquet decode (64 MiB) plus DV bitmap
      // and gather-compaction temporaries (an additional 96 MiB on raw_dv).
      limits.workspace_bytes = (scan->route == paimon_split_decision::raw ? 64 : 160) * mib;
      // Per-file serialized Parquet footer ceiling (capped by actual file size
      // minus magic bytes in the reader); this bounds raw footer reads, not parsed Thrift ASTs.
      limits.footer_bytes_per_file = 2 * mib;
    }
    auto const& files     = scan->route == paimon_split_decision::merge ? fd.merge : fd.independent;
    limits.handle_share   = files.handles;
    scan->max_live_groups = files.live_groups;
    scan->descriptors     = headroom;
    scan->fd_reserved     = fd.reserved;
    scan->fd_query_limit  = fd.query_limit;
    scan->host_guard      = resources.after_grant(target.device_id, requested);
    scan->protected_host  = resources.protected_host;
    scan->host_available  = available;
    scan->host_share      = resources.host;
    scan->host_retained   = requested;
    scan->host_block      = resources.block;
    scan->downgrade_workers = resources.downgrade_workers;
    limits.grant_limit      = resources.hard;
    limits.execution_slots  = resources.execution_slots;
    auto const deletion     = scan->route == paimon_split_decision::raw_dv;
    limits.preparation_depth =
      scan->route == paimon_split_decision::merge ? jobs : (deletion ? dv_depth : depth);
    scan->cpus        = cpus.size();
    scan->workers     = workers;
    scan->threads     = threads;
    scan->scans       = n;
    scan->dv_scans    = dv;
    scan->pool_bytes  = pool;
    slots[scan->slot] = {
      scan->pool_bytes, limits.host_bytes, resources.hard, scan->max_live_groups};
  }
  auto const hooks = current_prepare_hooks(context);
  paimon_query_budget budget(requested,
                             {resources.hard,
                              resources.stop,
                              resources.trigger,
                              hooks ? hooks->strict_device_bytes : UINT64_MAX,
                              resources.limit_share},
                             slots,
                             options.max_inflight_dv_jobs);
  for (auto* scan : scans)
    scan->budget = budget;
  scans.front()->statement_permit = std::move(permit);
  scans.front()->grant_permit     = std::move(grant);
}
}  // namespace sirius::planner

#endif
