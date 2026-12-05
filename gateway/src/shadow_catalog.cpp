#include "shadow_catalog.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/parser/parsed_data/alter_info.hpp"
#include "duckdb/parser/parsed_data/create_info.hpp"
#include "duckdb/parser/parsed_data/drop_info.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/statement/alter_statement.hpp"
#include "duckdb/parser/statement/create_statement.hpp"
#include "duckdb/parser/statement/drop_statement.hpp"
#include "duckdb/parser/statement/explain_statement.hpp"
#include "duckdb/parser/statement/set_statement.hpp"
#include "duckdb/planner/planner.hpp"

#include <algorithm>
#include <array>

namespace sirius_gateway {

namespace {

bool kept(duckdb::CatalogType type)
{
  switch (type) {
    case duckdb::CatalogType::VIEW_ENTRY:
    case duckdb::CatalogType::MACRO_ENTRY:
    case duckdb::CatalogType::TABLE_MACRO_ENTRY:
    case duckdb::CatalogType::TYPE_ENTRY:
    case duckdb::CatalogType::SEQUENCE_ENTRY:
    case duckdb::CatalogType::SCHEMA_ENTRY: return true;
    default: return false;
  }
}

}  // namespace

void shadow_catalog::start_over(std::string const& worker_init)
{
  session_.reset();
  db_.reset();
  // Its statements only bind, so one thread is enough.
  duckdb::DBConfig config;
  config.SetOptionByName("threads", duckdb::Value::BIGINT(1));
  // A statement that names a file is the workers' to bind: the file is on their hosts.
  config.SetOptionByName("enable_external_access", duckdb::Value::BOOLEAN(false));
  db_      = std::make_unique<duckdb::DuckDB>(nullptr, &config);
  session_ = std::make_unique<duckdb::Connection>(*db_);
  init_    = worker_init;
  started_ = true;
  // The workers' sessions run it before the log's statements.
  if (!worker_init.empty()) { apply(worker_init); }
}

log_position shadow_catalog::sync(gateway_state::log_view const& log)
{
  bool const stale = !started_ || log.end.generation != at_.generation || log.worker_init != init_;
  // Starting over takes the whole log, and a view holds only the entries after its reader's
  // position. Without them the copy binds nothing, and its next view holds them all.
  if (stale && log.entries.size() != log.end.entries) {
    started_ = false;
    at_      = {log.end.generation, 0};
    return at_;
  }
  if (stale) { start_over(log.worker_init); }
  for (auto const& entry : log.entries) {
    apply(entry.sql);
  }
  at_ = log.end;
  return at_;
}

void shadow_catalog::apply(std::string const& sql)
{
  duckdb::Parser parser{duckdb::ParserOptions::Builtin()};
  try {
    parser.ParseQuery(sql);
  } catch (std::exception&) {
    return;
  }
  for (auto& parsed : parser.statements) {
    // An EXPLAIN ANALYZE runs its inner statement on the workers. Any other EXPLAIN runs nothing.
    auto statement = std::move(parsed);
    while (statement->type == duckdb::StatementType::EXPLAIN_STATEMENT) {
      auto& explain = statement->Cast<duckdb::ExplainStatement>();
      if (explain.explain_type != duckdb::ExplainType::EXPLAIN_ANALYZE) { break; }
      statement = std::move(explain.stmt);
    }
    // If a definition cannot be made here (a view over a table), what the copy has under that
    // name is dropped: an old definition must not stand in for the new one. So is a value that
    // cannot be set here.
    duckdb::CatalogType replaced = duckdb::CatalogType::INVALID;
    duckdb::QualifiedName name;
    duckdb::unique_ptr<duckdb::SQLStatement> reset;
    switch (statement->type) {
      case duckdb::StatementType::CREATE_STATEMENT: {
        auto& info = *statement->Cast<duckdb::CreateStatement>().info;
        if (!kept(info.type)) { continue; }
        if (info.type != duckdb::CatalogType::SCHEMA_ENTRY) {
          replaced = info.type;
          name     = info.GetQualifiedName();
        }
        break;
      }
      case duckdb::StatementType::DROP_STATEMENT:
        if (!kept(statement->Cast<duckdb::DropStatement>().info->type)) { continue; }
        break;
      case duckdb::StatementType::ALTER_STATEMENT: {
        auto const& info = *statement->Cast<duckdb::AlterStatement>().info;
        if (info.type != duckdb::AlterType::ALTER_VIEW) { continue; }
        replaced = duckdb::CatalogType::VIEW_ENTRY;
        name     = info.GetQualifiedName();
        break;
      }
      case duckdb::StatementType::SET_STATEMENT: {
        // Only the variables and the settings that a bind reads: another setting may open a
        // file on this host, or change what the copy itself runs with.
        static constexpr std::array<char const*, 9> bind_settings{"schema",
                                                                  "search_path",
                                                                  "default_collation",
                                                                  "integer_division",
                                                                  "lambda_syntax",
                                                                  "max_expression_depth",
                                                                  "old_implicit_casting",
                                                                  "order_by_non_integer_literal",
                                                                  "pivot_limit"};
        auto const& set    = statement->Cast<duckdb::SetStatement>();
        auto const& option = set.name.GetIdentifierName();
        if (set.scope != duckdb::SetScope::VARIABLE &&
            std::none_of(bind_settings.begin(), bind_settings.end(), [&](char const* name) {
              return duckdb::StringUtil::CIEquals(option, name);
            })) {
          continue;
        }
        reset = duckdb::make_uniq<duckdb::ResetVariableStatement>(set.name, set.scope);
        break;
      }
      default: continue;
    }
    auto const done = session_->Query(std::move(statement));
    if (done->HasError() && reset) { session_->Query(std::move(reset)); }
    if (done->HasError() && replaced != duckdb::CatalogType::INVALID) {
      auto drop                = duckdb::make_uniq<duckdb::DropStatement>();
      drop->info->type         = replaced;
      drop->info->if_not_found = duckdb::OnEntryNotFound::RETURN_NULL;
      drop->info->SetQualifiedName(std::move(name));
      session_->Query(std::move(drop));
    }
  }
}

bind_result shadow_catalog::bind(std::string const& sql)
{
  bind_result out;
  try {
    if (!started_) {
      throw duckdb::IOException("the gateway's copy of the catalog is starting over");
    }
    auto statements = session_->ExtractStatements(sql);
    if (statements.size() != 1) {
      throw duckdb::InvalidInputException("the gateway binds one statement, and this text holds %d",
                                          statements.size());
    }
    auto& context = *session_->context;
    context.RunFunctionInTransaction([&] {
      duckdb::Planner planner{context};
      planner.CreatePlan(std::move(statements[0]));
      bound_statement bound;
      bound.types = planner.types;
      for (auto const& name : planner.names) {
        bound.names.push_back(name.GetIdentifierName());
      }
      bound.read_only = planner.properties.IsReadOnly();
      bound.returns_rows =
        planner.properties.return_type == duckdb::StatementReturnType::QUERY_RESULT;
      out.bound = std::move(bound);
    });
  } catch (std::exception& e) {
    out.bound.reset();
    out.error   = duckdb::ErrorData(e);
    out.refuses = out.error->Type() == duckdb::ExceptionType::PARSER ||
                  out.error->Type() == duckdb::ExceptionType::BINDER;
  }
  return out;
}

}  // namespace sirius_gateway
