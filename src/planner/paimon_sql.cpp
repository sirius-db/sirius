// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/paimon_sql.hpp"

#include "yyjson.hpp"

#include <duckdb/main/client_context.hpp>
#include <duckdb/main/config.hpp>
#include <duckdb/main/database.hpp>
#include <duckdb/planner/expression/bound_between_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/operator/logical_get.hpp>

#include <algorithm>
#include <set>
#include <string_view>

namespace sirius::planner {
namespace {
struct unsupported_field {};
using field = paimon_sql_request::field;
[[noreturn]] void mismatch()
{
  throw duckdb::InvalidInputException("Paimon read does not match the bound scan");
}

[[noreturn]] void unsupported() { throw unsupported_field{}; }

std::string_view text(duckdb_yyjson::yyjson_val* value)
{
  using namespace duckdb_yyjson;
  if (!yyjson_is_str(value)) mismatch();
  return {yyjson_get_str(value), yyjson_get_len(value)};
}

void check_type(field::kind kind, duckdb::LogicalType const& type)
{
  using duckdb::LogicalType;
  if ((kind == field::kind::bigint && type != LogicalType::BIGINT) ||
      (kind == field::kind::decimal12 && type != LogicalType::DECIMAL(12, 2)) ||
      (kind == field::kind::decimal15 && type != LogicalType::DECIMAL(15, 2)))
    mismatch();
}

std::vector<field> bind_schema(duckdb::LogicalGet& scan, std::string& json, char const*& refusal)
{
  using namespace duckdb_yyjson;
  // The provider bounded the combined metadata before copying. Bound the parser too.
  if (scan.names.empty() || scan.names.size() != scan.returned_types.size()) mismatch();
  auto bytes = yyjson_read_max_memory_usage(json.size(), 0);
  if (!bytes) mismatch();
  auto storage = std::make_unique<char[]>(bytes);
  yyjson_alc pool{};
  if (!yyjson_alc_pool_init(&pool, storage.get(), bytes)) mismatch();
  std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
    yyjson_read_opts(json.data(), json.size(), 0, &pool, nullptr), yyjson_doc_free);
  if (!doc) mismatch();
  auto root = yyjson_doc_get_root(doc.get());
  // These are early refusals only. Split planning owns the full option and file checks.
  if (yyjson_arr_size(yyjson_obj_get(root, "primaryKeys")))
    refusal = "primary-key table";
  else if (yyjson_arr_size(yyjson_obj_get(root, "partitionKeys")))
    refusal = "partitioned table";
  else {
    auto dv = yyjson_obj_get(yyjson_obj_get(root, "options"), "deletion-vectors.enabled");
    if (yyjson_is_str(dv) && text(dv) == "true") refusal = "deletion vectors";
  }
  auto fields = yyjson_obj_get(root, "fields");
  if (yyjson_arr_size(fields) != scan.names.size()) mismatch();
  // Wide scans still need identity checks for bound fallback. Walk the JSON
  // once and index the names and IDs without quadratic duplicate checks.
  std::map<std::string_view, size_t> names;
  std::set<int32_t> ids;
  std::vector<field> all;
  all.reserve(scan.names.size());
  size_t i, n;
  yyjson_val* column;
  yyjson_arr_foreach(fields, i, n, column)
  {
    auto value    = yyjson_obj_get(column, "type");
    auto type     = yyjson_is_str(value) ? text(value) : std::string_view{};
    bool nullable = !type.ends_with(" NOT NULL");
    if (!nullable) type.remove_suffix(9);
    auto kind = field::kind::unsupported;
    if (type == "BIGINT") kind = field::kind::bigint;
    if (type == "DECIMAL(12, 2)") kind = field::kind::decimal12;
    if (type == "DECIMAL(15, 2)") kind = field::kind::decimal15;
    check_type(kind, scan.returned_types[i]);
    auto id = yyjson_obj_get(column, "id");
    if (!yyjson_is_int(id) || yyjson_get_uint(id) > INT32_MAX) mismatch();
    auto number = static_cast<int32_t>(yyjson_get_uint(id));
    auto name   = text(yyjson_obj_get(column, "name"));
    if (name.empty() || name.find('\0') != std::string_view::npos) mismatch();
    if (!names.emplace(name, i).second || !ids.insert(number).second) mismatch();
    all.push_back({number, std::string(name), nullable, kind});
  }
  // Match physical names before restoring them on a scan with SQL aliases.
  auto keys = yyjson_obj_get(root, "partitionKeys");
  if (yyjson_arr_size(keys) > all.size()) mismatch();
  yyjson_val* key;
  yyjson_arr_foreach(keys, i, n, key)
  {
    auto it = names.find(text(key));
    if (it == names.end() || all[it->second].partition) mismatch();
    all[it->second].partition = true;
  }
  if (all.size() > paimon_sql_request::max_native_columns)
    refusal = "Paimon native projection supports at most 64 columns";
  // Binding has already resolved SQL aliases to ordinals. The signed provider
  // builds its pruning predicates from LogicalGet::GetColumnName, including
  // when aliases exchange two same-typed fields. Keep the SQL result names
  // on the bound statement and give this scan its physical names for pushdown.
  for (i = 0; i < all.size(); ++i) {
    if (scan.names[i].GetIdentifierName() != all[i].name)
      scan.names[i] = duckdb::Identifier(all[i].name);
  }
  return all;
}

std::vector<int32_t> project(duckdb::LogicalGet const& scan, std::vector<field> const& all)
{
  if (scan.names.size() != all.size() || scan.returned_types.size() != all.size()) mismatch();
  bool supported = all.size() <= paimon_sql_request::max_native_columns;
  for (size_t i = 0; i < all.size(); ++i) {
    auto const& f = all[i];
    if (scan.names[i].GetIdentifierName() != f.name) mismatch();
    if (f.type == field::kind::unsupported) supported = false;
    check_type(f.type, scan.returned_types[i]);
  }
  auto const& columns = scan.GetColumnIds();
  for (auto index : scan.projection_ids)
    if (!index.IsValid() || index.GetIndex() >= columns.size()) mismatch();
  for (auto const& column : columns) {
    if (!column.HasPrimaryIndex() || column.IsVirtualColumn()) {
      supported = false;
      continue;
    }
    if (column.GetPrimaryIndex() >= all.size()) mismatch();
    if (column.HasChildren()) supported = false;
  }
  if (!supported || columns.empty() || columns.size() > all.size()) unsupported();
  std::vector<int32_t> result;
  for (auto const& column : columns) {
    auto& field = all[column.GetPrimaryIndex()];
    if (std::any_of(
          result.begin(), result.end(), [&](auto const& item) { return item == field.id; }))
      unsupported();
    result.push_back(field.id);
  }
  return result;
}
// duckdb-paimon#158: negating a partially converted AND can prune
// matching rows even when DuckDB evaluates the complete residual.
bool negated_and(duckdb::Expression const& expr, bool under_not = false)
{
  // BETWEEN may survive binding as a single expression or as two comparisons.
  if (under_not && (expr.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND ||
                    expr.GetExpressionType() == duckdb::ExpressionType::COMPARE_BETWEEN))
    return true;
  under_not |= expr.GetExpressionType() == duckdb::ExpressionType::OPERATOR_NOT;
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(expr, [&](duckdb::Expression const& child) {
    if (!found) found = negated_and(child, under_not);
  });
  return found;
}

void push_safe_filters(duckdb::ClientContext& context,
                       duckdb::LogicalGet& scan,
                       duckdb::FunctionData* bind,
                       duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>& filters)
{
  // The pinned callback keeps every original filter and replaces its pruning
  // state on each call. Only copy safe siblings when a root must be withheld.
  auto push   = scan.function.GetDefinition()->pushdown_complex_filter;
  auto unsafe = [](auto const& filter) { return negated_and(*filter); };
  if (std::none_of(filters.begin(), filters.end(), unsafe))
    return push(context, scan, bind, filters);
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> safe;
  for (auto const& filter : filters)
    if (!unsafe(filter)) safe.push_back(filter->Copy());
  push(context, scan, bind, safe);
}

template <class F>
void each_scan(duckdb::LogicalOperator& op, F const& visit)
{
  if (op.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
    auto& scan = op.Cast<duckdb::LogicalGet>();
    if (scan.function.GetName() == "paimon_scan") visit(scan);
  }
  for (auto const& child : op.children)
    each_scan(*child, visit);
}
}  // namespace

std::map<int32_t, int64_t> paimon_sql_request::input::partition_equals(
  duckdb::LogicalOperator const* parent) const
{
  using namespace duckdb;
  std::map<int32_t, int64_t> result;
  // Only a filter immediately above this GET constrains its input. Do not
  // infer equalities through joins, casts, OR or NOT. Keep every residual.
  if (!parent || parent->type != LogicalOperatorType::LOGICAL_FILTER ||
      std::none_of(schema.begin(), schema.end(), [](auto const& f) { return f.partition; }))
    return result;
  auto inspect = [&](auto const& self, Expression const& expr) -> void {
    if (expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
      for (auto const& child : expr.Cast<BoundConjunctionExpression>().GetChildren())
        self(self, *child);
      return;
    }
    if (expr.GetExpressionType() != ExpressionType::COMPARE_EQUAL ||
        expr.GetExpressionClass() != ExpressionClass::BOUND_FUNCTION)
      return;
    auto const& cmp = expr.Cast<BoundFunctionExpression>();
    auto col        = &BoundComparisonExpression::Left(cmp);
    auto literal    = &BoundComparisonExpression::Right(cmp);
    if (col->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) std::swap(col, literal);
    if (col->GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF ||
        literal->GetExpressionClass() != ExpressionClass::BOUND_CONSTANT ||
        col->GetReturnType() != LogicalType::BIGINT)
      return;
    auto const& ref   = col->Cast<BoundColumnRefExpression>();
    auto const& value = literal->Cast<BoundConstantExpression>().GetValue();
    if (ref.Depth() || ref.Binding().table_index.index != table_index || value.IsNull() ||
        value.type() != LogicalType::BIGINT)
      return;
    auto index = ref.Binding().column_index.GetIndex();
    if (index >= field_ids.size()) mismatch();
    auto id = field_ids[index];
    for (auto const& f : schema)
      // paimon_read_metadata carries one constant per partition field; the
      // complete LogicalFilter remains above the scan to eliminate conflicts.
      if (f.partition && f.id == id && f.type == field::kind::bigint)
        result.emplace(id, BigIntValue::Get(value));
  };
  for (auto const& expr : parent->expressions)
    inspect(inspect, *expr);
  return result;
}

std::optional<paimon_sql_request::filter_node> paimon_sql_request::input::filter_predicate(
  duckdb::LogicalOperator const* parent) const
{
  using namespace duckdb;
  using node = paimon_sql_request::filter_node;
  using op   = node::op;
  if (!parent || parent->type != LogicalOperatorType::LOGICAL_FILTER || parent->expressions.empty())
    return std::nullopt;

  auto matches_type = [](field::kind kind, LogicalType const& type) {
    return (kind == field::kind::bigint && type == LogicalType::BIGINT) ||
           (kind == field::kind::decimal12 && type == LogicalType::DECIMAL(12, 2)) ||
           (kind == field::kind::decimal15 && type == LogicalType::DECIMAL(15, 2));
  };

  auto resolve_col = [&](Expression const& expr) -> field const* {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_COLUMN_REF) return nullptr;
    auto const& ref = expr.Cast<BoundColumnRefExpression>();
    if (ref.Depth() || ref.Binding().table_index.index != table_index) return nullptr;
    auto const index = ref.Binding().column_index.GetIndex();
    if (index >= field_ids.size()) mismatch();
    auto const id = field_ids[index];
    auto it =
      std::find_if(schema.begin(), schema.end(), [id](auto const& f) { return f.id == id; });
    if (it == schema.end() || it->type == field::kind::unsupported ||
        !matches_type(it->type, expr.GetReturnType()))
      return nullptr;
    return &*it;
  };

  auto resolve_lit = [&](field const& f, Expression const& expr) -> std::optional<filter_literal> {
    if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) return std::nullopt;
    auto const& val = expr.Cast<BoundConstantExpression>().GetValue();
    if (val.IsNull() || !matches_type(f.type, val.type()) ||
        val.type().InternalType() != PhysicalType::INT64)
      return std::nullopt;
    return filter_literal{f.type, val.GetValueUnsafe<int64_t>()};
  };

  auto cmp_op_for = [](ExpressionType et, bool flipped) -> std::optional<op> {
    switch (et) {
      case ExpressionType::COMPARE_EQUAL: return op::equal;
      case ExpressionType::COMPARE_NOTEQUAL: return op::not_equal;
      case ExpressionType::COMPARE_LESSTHAN: return flipped ? op::greater_than : op::less_than;
      case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        return flipped ? op::greater_or_equal : op::less_or_equal;
      case ExpressionType::COMPARE_GREATERTHAN: return flipped ? op::less_than : op::greater_than;
      case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        return flipped ? op::less_or_equal : op::greater_or_equal;
      default: return std::nullopt;
    }
  };

  auto translate =
    [&](auto const& self, Expression const& expr, size_t depth) -> std::optional<node> {
    if (depth > 30) return std::nullopt;
    auto const et = expr.GetExpressionType();
    auto const ec = expr.GetExpressionClass();

    if ((et == ExpressionType::CONJUNCTION_AND || et == ExpressionType::CONJUNCTION_OR) &&
        ec == ExpressionClass::BOUND_CONJUNCTION) {
      auto const& conj = expr.Cast<BoundConjunctionExpression>().GetChildren();
      if (conj.empty() || conj.size() > 64) return std::nullopt;
      std::vector<node> children;
      children.reserve(conj.size());
      for (auto const& child : conj) {
        auto sub = self(self, *child, depth + 1);
        if (!sub) {
          if (et == ExpressionType::CONJUNCTION_OR) return std::nullopt;
          continue;
        }
        children.push_back(std::move(*sub));
      }
      if (children.empty()) return std::nullopt;
      if (children.size() == 1) return std::move(children.front());
      return node{et == ExpressionType::CONJUNCTION_AND ? op::and_op : op::or_op,
                  -1,
                  {},
                  std::move(children)};
    }

    if (ec == ExpressionClass::BOUND_FUNCTION && BoundComparisonExpression::IsComparison(et)) {
      auto const& fn  = expr.Cast<BoundFunctionExpression>();
      auto const* lhs = &BoundComparisonExpression::Left(fn);
      auto const* rhs = &BoundComparisonExpression::Right(fn);
      bool flipped    = false;
      if (lhs->GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
          rhs->GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF) {
        std::swap(lhs, rhs);
        flipped = true;
      }
      auto const mapped_op = cmp_op_for(et, flipped);
      auto const* col      = mapped_op ? resolve_col(*lhs) : nullptr;
      auto const lit       = col ? resolve_lit(*col, *rhs) : std::nullopt;
      if (!mapped_op || !col || !lit) return std::nullopt;
      return node{*mapped_op, col->id, {*lit}, {}};
    }

    if (ec == ExpressionClass::BOUND_FUNCTION && et == ExpressionType::COMPARE_BETWEEN) {
      auto const& fn = expr.Cast<BoundFunctionExpression>();
      if (!BoundBetweenExpression::HasValidBindData(fn)) return std::nullopt;
      auto const* col = resolve_col(BoundBetweenExpression::Input(fn));
      if (!col) return std::nullopt;
      auto const lo    = resolve_lit(*col, BoundBetweenExpression::LowerBound(fn));
      auto const hi    = resolve_lit(*col, BoundBetweenExpression::UpperBound(fn));
      auto const lo_op = cmp_op_for(BoundBetweenExpression::LowerComparisonType(fn), false);
      auto const hi_op = cmp_op_for(BoundBetweenExpression::UpperComparisonType(fn), false);
      if (!lo || !hi || !lo_op || !hi_op) return std::nullopt;
      return node{
        op::and_op, -1, {}, {node{*lo_op, col->id, {*lo}, {}}, node{*hi_op, col->id, {*hi}, {}}}};
    }

    if (ec == ExpressionClass::BOUND_OPERATOR) {
      auto const& bop      = expr.Cast<BoundOperatorExpression>();
      auto const& children = bop.GetChildren();
      if ((et == ExpressionType::OPERATOR_IS_NULL || et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
          children.size() == 1) {
        auto const* col = resolve_col(*children[0]);
        if (!col) return std::nullopt;
        return node{
          et == ExpressionType::OPERATOR_IS_NULL ? op::is_null : op::is_not_null, col->id, {}, {}};
      }
      if (et == ExpressionType::OPERATOR_NOT && children.size() == 1 &&
          children[0]->GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
        auto const inner_et = children[0]->GetExpressionType();
        auto const& inner   = children[0]->Cast<BoundOperatorExpression>().GetChildren();
        if ((inner_et == ExpressionType::OPERATOR_IS_NULL ||
             inner_et == ExpressionType::OPERATOR_IS_NOT_NULL) &&
            inner.size() == 1) {
          auto const* col = resolve_col(*inner[0]);
          if (!col) return std::nullopt;
          return node{inner_et == ExpressionType::OPERATOR_IS_NULL ? op::is_not_null : op::is_null,
                      col->id,
                      {},
                      {}};
        }
      }
      if ((et == ExpressionType::COMPARE_IN || et == ExpressionType::COMPARE_NOT_IN) &&
          children.size() >= 2 && children.size() <= 65) {
        auto const* col = resolve_col(*children[0]);
        if (!col) return std::nullopt;
        std::vector<filter_literal> values;
        values.reserve(children.size() - 1);
        for (size_t i = 1; i < children.size(); ++i) {
          auto lit = resolve_lit(*col, *children[i]);
          if (!lit) return std::nullopt;
          values.push_back(*lit);
        }
        return node{et == ExpressionType::COMPARE_IN ? op::in_list : op::not_in_list,
                    col->id,
                    std::move(values)};
      }
    }

    return std::nullopt;
  };

  std::vector<node> root_conjuncts;
  for (auto const& expr : parent->expressions) {
    if (root_conjuncts.size() >= 64) break;
    if (auto sub = translate(translate, *expr, 0)) root_conjuncts.push_back(std::move(*sub));
  }
  if (root_conjuncts.empty()) return std::nullopt;
  if (root_conjuncts.size() == 1) return std::move(root_conjuncts.front());
  return node{op::and_op, -1, {}, std::move(root_conjuncts)};
}

// enable_paimon_gpu: session-only BOOLEAN, default false (SET GLOBAL and NULL
// are rejected). It only requests native planning; each paimon_scan must still
// verify the pinned signed provider, keep its bound snapshot and schema, pass
// resource admission and receive eligible SDK splits (including whole-split
// merge-on-read handle and capacity bounds). Short transient pre-validation
// HOST pressure backs off over a bounded ~205 ms window without holding an
// execution slot, whereas prolonged exhaustion or post-grant host_guard slack
// loss inside plan validation still fails closed (#2181).
// A changed binding fails even with fallback enabled. When a scan declines
// before execution, the outcome follows the existing settings, and Sirius
// never binds paimon_scan again:
//   gpu_execution=false                               -> DuckDB runs unchanged
//   gpu_execution=true,  enable_duckdb_fallback=true  -> keep DuckDB's original
//                                     plan if every source allows CPU execution
//   gpu_execution=true,  enable_duckdb_fallback=false -> refuse before execution
void register_paimon_option(duckdb::DBConfig& config)
{
  config.AddExtensionOption(
    "enable_paimon_gpu",
    "Request Paimon GPU planning. Every input must qualify independently.",
    duckdb::LogicalType::BOOLEAN,
    duckdb::Value::BOOLEAN(false),
    [](duckdb::ClientContext&, duckdb::SetScope scope, duckdb::Value& value) {
      if (scope == duckdb::SetScope::GLOBAL || value.IsNull())
        throw duckdb::InvalidInputException("enable_paimon_gpu requires a session boolean");
    });
}

bool paimon_sql_request::enabled(duckdb::ClientContext& context)
{
  duckdb::Value setting;
  return context.TryGetCurrentSetting("enable_paimon_gpu", setting) && !setting.IsNull() &&
         duckdb::BooleanValue::Get(setting);
}

void paimon_sql_request::capture(duckdb::LogicalOperator& plan,
                                 duckdb::ClientContext& context,
                                 std::unique_ptr<paimon_metadata_provider const>& provider)
{
  if (!enabled(context)) return;
  char const* unavailable = nullptr;
  if (!provider)
    provider = paimon_metadata_provider::from_loaded(duckdb::DatabaseInstance::GetDatabase(context),
                                                     unavailable);
  each_scan(plan, [&](duckdb::LogicalGet& scan) {
    auto read =
      provider ? provider->capture(scan.function, scan.bind_data.get(), context) : std::nullopt;
    // An unverified scan remains opaque. Do not edit its names or callbacks.
    char const* reason =
      read ? nullptr : (provider ? "unverified callback or binding" : unavailable);
    auto schema = read ? bind_schema(scan, read->schema_json, reason) : std::vector<field>{};
    if (read) {
      // Change only this plan's callback. The immutable definition must hold
      // the same authenticated entry point, including on an empty filter list.
      if (scan.function.GetDefinition()->pushdown_complex_filter !=
          scan.function.pushdown_complex_filter)
        mismatch();
      scan.function.pushdown_complex_filter = push_safe_filters;
    }
    auto const opaque_bind = read ? 0 : reinterpret_cast<uintptr_t>(scan.bind_data.get());
    inputs.push_back(
      {scan.table_index.index, std::move(read), std::move(schema), {}, reason, opaque_bind});
  });
}

void paimon_sql_request::check_optimized(duckdb::LogicalOperator& plan,
                                         duckdb::ClientContext& context,
                                         paimon_metadata_provider const* provider)
{
  if (inputs.empty()) return;
  // Table indices belong to this planning attempt. Never pair by path or by traversal order.
  each_scan(plan, [&](duckdb::LogicalGet& scan) {
    auto found = std::find_if(inputs.begin(), inputs.end(), [&](auto const& in) {
      return in.table_index == scan.table_index.index;
    });
    // DuckDB can inline a CTE by rebinding its table function. The resulting
    // CPU plan may already refer to a newer snapshot. Do not execute it.
    if (found == inputs.end()) mismatch();
    // A busy loader can make provider checks unavailable on the first bind.
    // That cannot waive the correspondence check above.
    if (!found->binding) {
      auto const& definition = scan.function.GetDefinition();
      if (found->opaque_bind != reinterpret_cast<uintptr_t>(scan.bind_data.get()) || !definition ||
          definition->get_bind_info != scan.function.get_bind_info ||
          definition->pushdown_complex_filter != scan.function.pushdown_complex_filter)
        mismatch();
      return;
    }
    if (!provider || scan.function.pushdown_complex_filter != push_safe_filters ||
        !scan.function.GetDefinition())
      mismatch();
    scan.function.pushdown_complex_filter = scan.function.GetDefinition()->pushdown_complex_filter;
    auto current = provider->capture(scan.function, scan.bind_data.get(), context);
    if (!current || current != found->binding || !found->field_ids.empty()) mismatch();
    try {
      found->field_ids = project(scan, found->schema);
      // No SDK calls until physical correspondence and statement admission.
      if (!found->refusal && !current->snapshot_id) found->refusal = "empty at bind";
    } catch (unsupported_field const&) {
      if (!found->refusal) found->refusal = "unsupported projection or field type";
    }
  });
}

[[noreturn]] void paimon_sql_request::decline_copy(char const* reason)
{
  copy_refusal = reason;
  throw duckdb::NotImplementedException(reason);
}

std::string paimon_sql_request::diagnostic() const
{
  std::string result;
  if (!copy_refusal.empty()) result = " [" + copy_refusal + "]";
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto const& in = inputs[i];
    auto reason    = in.refusal;
    // An optimized-away scan never reaches reader classification. The table
    // shape alone cannot explain the missing projection (e.g. COUNT(*)).
    if (in.field_ids.empty() &&
        (!reason || (in.binding && in.schema.size() <= max_native_columns &&
                     std::none_of(in.schema.begin(), in.schema.end(), [](field const& f) {
                       return f.type == field::kind::unsupported;
                     }))))
      reason = "no optimized binding";
    if (!reason && copy_refusal.empty()) reason = "missing split eligibility";
    if (reason) result += " [input " + std::to_string(i) + ": " + reason + "]";
  }
  return result;
}
}  // namespace sirius::planner
