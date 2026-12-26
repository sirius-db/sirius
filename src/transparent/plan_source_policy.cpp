/*
 * Copyright 2026, Sirius Contributors.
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

#include "transparent/plan_source_policy.hpp"

#include "op/discard_copy_function.hpp"
#include "planner/connector_registry.hpp"
#include "sirius_sql_rewrite.hpp"

#include <duckdb/catalog/catalog.hpp>
#include <duckdb/catalog/catalog_entry.hpp>
#include <duckdb/catalog/entry_lookup_info.hpp>
#include <duckdb/common/error_data.hpp>
#include <duckdb/common/exception.hpp>
#include <duckdb/common/multi_file/multi_file_list.hpp>
#include <duckdb/common/multi_file/multi_file_states.hpp>
#include <duckdb/common/string_util.hpp>
#include <duckdb/execution/operator/persistent/physical_copy_to_file.hpp>
#include <duckdb/execution/operator/scan/physical_table_scan.hpp>
#include <duckdb/parser/expression/function_expression.hpp>
#include <duckdb/parser/expression/subquery_expression.hpp>
#include <duckdb/parser/parsed_expression_iterator.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/parser/query_node/recursive_cte_node.hpp>
#include <duckdb/parser/query_node/select_node.hpp>
#include <duckdb/parser/query_node/set_operation_node.hpp>
#include <duckdb/parser/statement/copy_statement.hpp>
#include <duckdb/parser/statement/prepare_statement.hpp>
#include <duckdb/parser/statement/select_statement.hpp>
#include <duckdb/parser/tableref/basetableref.hpp>
#include <duckdb/parser/tableref/joinref.hpp>
#include <duckdb/parser/tableref/subqueryref.hpp>
#include <duckdb/parser/tableref/table_function_ref.hpp>
#include <duckdb/planner/operator/logical_copy_to_file.hpp>
#include <duckdb/planner/operator/logical_get.hpp>

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sirius::transparent {
namespace {
struct paimon_syntax {
  duckdb::ClientContext* context = nullptr;
  size_t scans                   = 0;
  size_t calls                   = 0;
  bool aliases                   = false;
  bool has_not                   = false;
  bool has_and                   = false;
  bool unknown                   = false;

  struct scope {
    duckdb::CommonTableExpressionMap& definitions;
    scope* parent;
    std::vector<bool> referenced;
    duckdb::Identifier const* recursive = nullptr;

    bool reference(duckdb::Identifier const& name)
    {
      for (auto* current = this; current; current = current->parent) {
        if (current->recursive && *current->recursive == name) return true;
        auto const& entries = current->definitions.map;
        auto it             = entries.find(name);
        if (it == entries.end()) continue;
        auto index = static_cast<size_t>(it - entries.begin());
        if (index >= current->referenced.size()) continue;
        current->referenced[index] = true;
        return true;
      }
      return false;
    }
  };

  void inspect(duckdb::SQLStatement& statement)
  {
    using namespace duckdb;
    QueryNode* root = nullptr;
    if (statement.type == StatementType::SELECT_STATEMENT)
      root = statement.Cast<SelectStatement>().node.get();
    else if (statement.type == StatementType::COPY_STATEMENT)
      root = statement.Cast<CopyStatement>().info->select_statement.get();
    else if (statement.type == StatementType::PREPARE_STATEMENT)
      return inspect(*statement.Cast<PrepareStatement>().statement);
    if (!root) return;
    // DuckDB's visitor includes unused WITH definitions. Only opaque fallback
    // needs a private syntax tree to separate them. Nested scopes share it.
    if (!context) return inspect_body(root, nullptr, false);
    if (root->type == QueryNodeType::SELECT_NODE && root->cte_map.map.empty()) {
      auto const& from = root->Cast<SelectNode>().from_table;
      if (from && from->type == TableReferenceType::TABLE_FUNCTION)
        return inspect_body(root, nullptr, false);
    }
    auto copy = root->Copy();
    inspect_query(copy.get(), nullptr);
  }

  void inspect_query(duckdb::QueryNode* root, scope* parent)
  {
    if (root->cte_map.map.empty()) return inspect_body(root, parent, true);
    duckdb::CommonTableExpressionMap definitions;
    std::swap(definitions.map, root->cte_map.map);
    auto& entries = definitions.map;
    scope local{definitions, parent, std::vector<bool>(entries.size())};
    inspect_body(root, &local, true);
    // A CTE sees only earlier definitions. Pop before visiting so self and
    // forward references cannot hide a view. Visit shared definitions once.
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
      auto* body = it->second->query_node.get();
      // DuckDB executes modifying CTEs and COPY even without a reference.
      // Only read-only definitions can be skipped or used to prove fallback safe.
      using duckdb::QueryNodeType;
      if (!body || (body->type != QueryNodeType::SELECT_NODE &&
                    body->type != QueryNodeType::SET_OPERATION_NODE &&
                    body->type != QueryNodeType::RECURSIVE_CTE_NODE)) {
        unknown = true;
        return;
      }
      bool const used = local.referenced.back();
      local.referenced.pop_back();
      if (used) inspect_query(body, &local);
    }
  }

  void inspect_body(duckdb::QueryNode* root, scope* parent, bool private_copy)
  {
    using namespace duckdb;
    // A recursive query can have its own WITH list. Resolve that scope
    // normally, and expose the recursive name only in the right term.
    if (private_copy && root->type == QueryNodeType::RECURSIVE_CTE_NODE) {
      auto& node = root->Cast<RecursiveCTENode>();
      inspect_query(node.left.get(), parent);
      scope self{root->cte_map, parent, {}, &node.ctename};
      inspect_query(node.right.get(), &self);
      return;
    }
    // A positive WHERE expression cannot be referenced as a SELECT alias.
    // Track negation locally in this filter. Other expressions can be
    // substituted below NOT by alias expansion during binding.
    auto const* where = root->type == QueryNodeType::SELECT_NODE
                          ? root->Cast<SelectNode>().where_clause.get()
                          : nullptr;
    auto inspect_expression =
      [&](auto const& self, unique_ptr<ParsedExpression>& expr, bool positive_filter) -> void {
      if (!expr) return;
      if (expr->GetExpressionClass() == ExpressionClass::SUBQUERY) {
        auto& subquery = expr->Cast<SubqueryExpression>().SubqueryMutable();
        if (subquery) {
          if (!private_copy)
            inspect(*subquery);
          else
            inspect_query(subquery->node.get(), parent);
        }
      }
      // Operators and ordinary functions can both resolve to macros.
      // Resolve catalog kinds, without invoking the binder or the scan.
      if (context && expr->GetExpressionClass() == ExpressionClass::FUNCTION) {
        auto& fn         = expr->Cast<FunctionExpression>();
        auto const& name = fn.GetQualifiedName();
        if (!name.Schema().empty() || !name.Catalog().empty()) {
          unknown = true;
          // duckdb::Identifier::operator== carries case-insensitive SQL identifier semantics.
        } else if (fn.FunctionName() == "paimon_scan") {
          ++calls;
        } else {
          auto entry = Catalog::GetEntry(*context,
                                         EntryLookupInfo(CatalogType::SCALAR_FUNCTION_ENTRY, name),
                                         OnEntryNotFound::RETURN_NULL);
          if (!entry || (entry->type != CatalogType::SCALAR_FUNCTION_ENTRY &&
                         entry->type != CatalogType::AGGREGATE_FUNCTION_ENTRY))
            unknown = true;
        }
      }
      // SELECT aliases can move an AND under a NOT during binding.
      // Once the scan is opaque their original locations prove nothing.
      has_not |= expr->GetExpressionType() == ExpressionType::OPERATOR_NOT;
      // DuckDB expands BETWEEN into an AND of two comparisons at bind time.
      // Include every negated or aliased BETWEEN before binding.
      has_and |= expr->GetExpressionType() == ExpressionType::CONJUNCTION_AND ||
                 (!positive_filter && expr->GetExpressionClass() == ExpressionClass::BETWEEN);
      positive_filter &= expr->GetExpressionType() != ExpressionType::OPERATOR_NOT;
      ParsedExpressionIterator::EnumerateChildren(
        *expr, [&](unique_ptr<ParsedExpression>& child) { self(self, child, positive_filter); });
    };
    auto visit = [&](unique_ptr<ParsedExpression>& expr) {
      inspect_expression(inspect_expression, expr, expr.get() == where);
    };
    auto visit_ref = [&](TableRef& ref) {
      if (ref.type == TableReferenceType::BASE_TABLE) {
        auto& table      = ref.Cast<BaseTableRef>();
        auto const& name = table.GetQualifiedName();
        if (!name.Schema().empty() || !name.Catalog().empty()) {
          unknown = true;
          return;
        }
        if (!parent || !parent->reference(table.Table())) unknown = true;
      }
      if (ref.type != TableReferenceType::TABLE_FUNCTION) return;
      auto& fn = ref.Cast<TableFunctionRef>().function;
      if (fn && fn->GetExpressionClass() == ExpressionClass::FUNCTION &&
          fn->Cast<FunctionExpression>().FunctionName() == "paimon_scan") {
        ++scans;
        aliases |= !ref.column_name_alias.empty();
      } else {
        unknown = true;
      }
    };
    // The generic visitor flattens nested query blocks, including their WITH
    // lists. Keep their scopes separate and let DuckDB visit the expressions.
    if (private_copy && root->type == QueryNodeType::SET_OPERATION_NODE) {
      for (auto& child : root->Cast<SetOperationNode>().children)
        inspect_query(child.get(), parent);
      ParsedExpressionIterator::EnumerateQueryNodeModifiers(*root, visit);
      return;
    }
    if (private_copy && root->type == QueryNodeType::SELECT_NODE) {
      auto& from = root->Cast<SelectNode>().from_table;
      if (from &&
          (from->type == TableReferenceType::SUBQUERY || from->type == TableReferenceType::JOIN)) {
        auto inspect_from = [&](auto const& self, TableRef& ref) -> void {
          if (ref.type == TableReferenceType::SUBQUERY) {
            inspect_query(ref.Cast<SubqueryRef>().subquery->node.get(), parent);
          } else if (ref.type == TableReferenceType::JOIN) {
            auto& join = ref.Cast<JoinRef>();
            self(self, *join.left);
            self(self, *join.right);
            visit(join.condition);
          } else {
            ParsedExpressionIterator::EnumerateTableRefChildren(ref, visit, visit_ref);
          }
        };
        auto source = std::move(from);
        inspect_from(inspect_from, *source);
      }
    }
    ParsedExpressionIterator::EnumerateQueryNodeChildren(*root, visit, visit_ref);
  }
};
}  // namespace

bool contains_paimon_scan(duckdb::SQLStatement& statement)
{
  paimon_syntax syntax;
  syntax.inspect(statement);
  return syntax.scans != 0;
}

// DuckDB has already replaced the physical names in LogicalGet by the time
// we see it. Only inspect syntax for an opaque request, never bind a second time.
void require_safe_paimon_predicates(duckdb::ClientContext& context,
                                    duckdb::SQLStatement* statement,
                                    std::string const& sql,
                                    size_t scans)
{
  auto parser = duckdb::Parser::GetBuiltinParser();
  if (!statement && !sql.empty()) {
    parser.ParseQuery(sql);
    if (parser.statements.size() == 1) statement = parser.statements.front().get();
  }
  if (statement && statement->type == duckdb::StatementType::PREPARE_STATEMENT)
    statement = statement->Cast<duckdb::PrepareStatement>().statement.get();
  paimon_syntax syntax{&context};
  if (statement) syntax.inspect(*statement);
  if (syntax.unknown || syntax.calls != syntax.scans || syntax.scans != scans)
    throw duckdb::InvalidInputException("Cannot verify Paimon predicates for an opaque scan");
  if (syntax.has_not && syntax.has_and)
    throw duckdb::InvalidInputException("Cannot verify Paimon pruning for a negated conjunction");
  if (!syntax.aliases) return;
  // A column alias by itself is harmless on a direct unfiltered read.
  if (statement && statement->type == duckdb::StatementType::SELECT_STATEMENT) {
    auto& node = *statement->Cast<duckdb::SelectStatement>().node;
    if (node.type == duckdb::QueryNodeType::SELECT_NODE) {
      auto& select = node.Cast<duckdb::SelectNode>();
      if (select.from_table &&
          select.from_table->type == duckdb::TableReferenceType::TABLE_FUNCTION &&
          syntax.scans == 1 && !select.where_clause && !select.having && !select.qualify)
        return;
    }
  }
  throw duckdb::InvalidInputException("Cannot verify Paimon pruning with column aliases");
}

bool contains_paimon_scan(duckdb::LogicalOperator const& plan)
{
  if (plan.type == duckdb::LogicalOperatorType::LOGICAL_GET &&
      plan.Cast<duckdb::LogicalGet>().function.GetName() == "paimon_scan")
    return true;
  return std::any_of(plan.children.begin(), plan.children.end(), [](auto const& child) {
    return contains_paimon_scan(*child);
  });
}

bool contains_paimon_scan(plan_source_policy const& policy)
{
  return std::any_of(policy.scans.begin(), policy.scans.end(), [](auto const& scan) {
    return duckdb::StringUtil::CIEquals(scan.function_name, "paimon_scan");
  });
}

void require_bound_paimon_fallback(plan_source_policy const& policy,
                                   std::string const& sql,
                                   bool fallback_enabled,
                                   std::string const& diagnostic)
{
  std::string const reason =
    diagnostic.empty()
      ? "GPU plan generation failed: Table function 'paimon_scan' is not supported in Sirius"
      : "Paimon scan declined before execution" + diagnostic;
  require_s3_cpu_replay(policy, sql, reason);
  if (!fallback_enabled) throw duckdb::NotImplementedException(reason);
  require_non_s3_cpu_replay(policy, reason);
}

bool plan_source_policy::cpu_replay_permitted() const noexcept
{
  return discovery_complete && std::all_of(scans.begin(), scans.end(), [](auto const& scan) {
           return scan.permits_cpu_replay;
         });
}
bool plan_source_policy::reads_sirius_owned_s3() const noexcept
{
  return std::any_of(scans.begin(), scans.end(), [](auto const& scan) {
    return scan.source == byte_source_class::sirius_owned_s3;
  });
}
std::string plan_source_policy::reason() const
{
  for (auto const& scan : scans) {
    if (!scan.permits_cpu_replay) return scan.function_name + ": " + scan.reason;
  }
  return discovery_complete ? "" : "source discovery incomplete";
}

namespace {
void classify(plan_source_policy& policy,
              duckdb::BoundTableFunction const& function,
              duckdb::FunctionData const* bind,
              duckdb::ClientContext& context)
{
  // A failed inventory must not hide the scan name. With the optimizer off, this
  // may be the only evidence that a query has a binding we cannot reconstruct.
  // If lookup throws, discovery_complete stays false and vetoes replay regardless
  // of the partial entry's default permits_cpu_replay value.
  auto& result         = policy.scans.emplace_back();
  result.function_name = function.GetName().GetIdentifierName();
  auto const* entry    = planner::lookup_connector(function, bind, context);
  if (entry) {
    result.source             = entry->byte_source;
    result.permits_cpu_replay = entry->permits_cpu_replay;
    if (entry->kind == op::scan::source_kind::generator)
      result.reason = "generator source has no CPU body";
    else if (result.source == byte_source_class::stream)
      result.reason = "stream source has no CPU body";
    else if (result.source == byte_source_class::sirius_owned_s3)
      result.reason = "S3 CPU fallback is not supported";
    else if (result.source == byte_source_class::declared_scan)
      result.reason = "a declared scan has no CPU body";
    else if (!result.permits_cpu_replay)
      result.reason = "connector policy forbids CPU replay";
  }
  if (auto const* files = dynamic_cast<duckdb::MultiFileBindData const*>(bind)) {
    if (!files->file_list) throw std::runtime_error("Missing bound file list");
    // A registered entry keeps its declared policy; the bound file list can only restrict it.
    // Without an entry the file list is the only classification available.
    if (!entry) {
      result.source             = byte_source_class::local_file;
      result.permits_cpu_replay = true;
    }
    for (auto const& file : files->file_list->Files()) {
      auto const& path = file.path;
      if (path.size() > 5 && (path[0] == 's' || path[0] == 'S') && path[1] == '3' &&
          path[2] == ':' && path[3] == '/' && path[4] == '/') {
        result.source             = byte_source_class::sirius_owned_s3;
        result.permits_cpu_replay = false;
        result.reason             = "S3 CPU fallback is not supported";
        break;
      }
    }
  }
}
// Keep discovering siblings so an incomplete node cannot hide another source's S3 veto.
template <class F>
void discover(plan_source_policy& policy, F&& operation)
{
  try {
    operation();
  } catch (duckdb::InterruptException&) {
    throw;
  } catch (...) {
    policy.discovery_complete = false;
    if (!policy.discovery_error) policy.discovery_error = std::current_exception();
  }
}

void walk(duckdb::LogicalOperator const& node,
          duckdb::ClientContext& context,
          plan_source_policy& policy)
{
  discover(policy, [&] {
    if (node.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
      auto const& get = node.Cast<duckdb::LogicalGet>();
      classify(policy, get.function, get.bind_data.get(), context);
    } else if (node.type == duckdb::LogicalOperatorType::LOGICAL_COPY_TO_FILE &&
               node.Cast<duckdb::LogicalCopyToFile>().function.name == op::kDiscardCopyFormat) {
      policy.discards_rows = true;
    }
  });
  for (auto const& child : node.children) {
    walk(*child, context, policy);
  }
}

void walk(duckdb::PhysicalOperator const& node,
          duckdb::ClientContext& context,
          plan_source_policy& policy)
{
  discover(policy, [&] {
    if (node.type == duckdb::PhysicalOperatorType::TABLE_SCAN) {
      auto const& get = node.Cast<duckdb::PhysicalTableScan>();
      classify(policy, get.function, get.bind_data.get(), context);
    } else if (node.type == duckdb::PhysicalOperatorType::COPY_TO_FILE &&
               node.Cast<duckdb::PhysicalCopyToFile>().function.name == op::kDiscardCopyFormat) {
      policy.discards_rows = true;
    }
  });
  discover(policy, [&] {
    for (auto const& child : node.GetChildren()) {
      walk(child.get(), context, policy);
    }
  });
}

template <class Plan>
plan_source_policy derive(Plan const& plan, duckdb::ClientContext& context)
{
  plan_source_policy result;
  try {
    walk(plan, context, result);
  } catch (duckdb::InterruptException&) {
    throw;
  } catch (...) {
    result.discovery_complete = false;
    if (!result.discovery_error) result.discovery_error = std::current_exception();
  }
  return result;
}
}  // namespace

plan_source_policy derive_plan_source_policy(duckdb::PhysicalOperator const& plan,
                                             duckdb::ClientContext& context)
{
  return derive(plan, context);
}
plan_source_policy derive_plan_source_policy(duckdb::LogicalOperator const& plan,
                                             duckdb::ClientContext& context)
{
  return derive(plan, context);
}

void require_s3_cpu_replay(plan_source_policy const& policy,
                           std::string const& sql,
                           std::string const& gpu_error)
{
  if (policy.reads_sirius_owned_s3() || sirius::references_sirius_owned_s3_parquet(sql)) {
    throw std::runtime_error(
      "S3 CPU fallback is not supported: this query reads s3:// data, GPU execution failed, and "
      "Sirius has no CPU fallback for S3 data sources. Underlying GPU error: " +
      gpu_error);
  }
}

void require_cpu_replay(plan_source_policy const& policy,
                        std::string const& sql,
                        std::string const& gpu_error)
{
  require_s3_cpu_replay(policy, sql, gpu_error);
  require_non_s3_cpu_replay(policy, gpu_error);
}

void require_non_discard_cpu_replay(plan_source_policy const& policy, std::string const& gpu_error)
{
  if (policy.discards_rows) {
    throw duckdb::ExecutorException("Sirius discard COPY failed (CPU replay disabled): " +
                                    gpu_error);
  }
}

void require_non_s3_cpu_replay(plan_source_policy const& policy, std::string const& gpu_error)
{
  // Known source vetoes still take precedence over an incomplete sibling.
  bool veto = std::any_of(policy.scans.begin(), policy.scans.end(), [](auto const& scan) {
    return !scan.permits_cpu_replay;
  });
  if (!veto && policy.discovery_error) {
    // DuckDB's query boundary handles std::exception, not arbitrary C++ exceptions.
    // Keep both failures visible: discovery explains why CPU replay was refused.
    duckdb::ErrorData discovery;
    try {
      std::rethrow_exception(policy.discovery_error);
    } catch (duckdb::InterruptException const&) {
      throw;
    } catch (std::exception const& error) {
      discovery = duckdb::ErrorData(error);
    } catch (...) {
      discovery = duckdb::ErrorData(duckdb::ExceptionType::INVALID, "non-standard exception");
    }
    auto message =
      "CPU fallback is not supported: source discovery failed: " + discovery.RawMessage() +
      ". Underlying GPU error: " + gpu_error;
    auto type = discovery.Type();
    // A failed replay check must not invalidate the database instance.
    if (type == duckdb::ExceptionType::INTERNAL || type == duckdb::ExceptionType::FATAL) {
      throw duckdb::ExecutorException(message);
    }
    if (type != duckdb::ExceptionType::INVALID || !discovery.ExtraInfo().empty()) {
      throw duckdb::Exception(discovery.ExtraInfo(), type, message);
    }
    throw std::runtime_error(message);
  }
  if (!policy.cpu_replay_permitted()) {
    throw std::runtime_error("CPU fallback is not supported: " + policy.reason() +
                             ". Underlying GPU error: " + gpu_error);
  }
}
}  // namespace sirius::transparent
