#include "shadow_catalog.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/statement_iterator.hpp"
#include "duckdb/parser/parsed_data/alter_info.hpp"
#include "duckdb/parser/parsed_data/alter_table_info.hpp"
#include "duckdb/parser/parsed_data/attach_info.hpp"
#include "duckdb/parser/parsed_data/create_info.hpp"
#include "duckdb/parser/parsed_data/drop_info.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/statement/alter_statement.hpp"
#include "duckdb/parser/statement/attach_statement.hpp"
#include "duckdb/parser/statement/create_statement.hpp"
#include "duckdb/parser/statement/drop_statement.hpp"
#include "duckdb/parser/statement/explain_statement.hpp"
#include "duckdb/parser/statement/set_statement.hpp"
#include "duckdb/planner/planner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>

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

/// Runs @p statement in the copy, and interrupts it after two seconds: a definition takes no
/// time, and a value that takes longer (a variable set from a query, an enum made from one) is
/// the workers' to compute. Every client's bind waits for the copy meanwhile.
/// @return Whether it failed.
bool fails_in(duckdb::Connection& session, duckdb::unique_ptr<duckdb::SQLStatement> statement)
{
  std::mutex mutex;
  std::condition_variable ended;
  bool done = false;
  std::thread watch{[&] {
    std::unique_lock lock{mutex};
    if (!ended.wait_for(lock, std::chrono::seconds{2}, [&] { return done; })) {
      session.Interrupt();
    }
  }};
  bool failed = true;
  try {
    failed = session.Query(std::move(statement))->HasError();
  } catch (std::exception&) {
  }
  {
    std::lock_guard lock{mutex};
    done = true;
  }
  ended.notify_one();
  watch.join();
  return failed;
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
  tables_.clear();
  databases_.clear();
  unknown_variables_.clear();
  unset_settings_.clear();
  lacks_ = false;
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
  auto const drop = [&](duckdb::CatalogType type, duckdb::QualifiedName name) {
    auto statement                = duckdb::make_uniq<duckdb::DropStatement>();
    statement->info->type         = type;
    statement->info->if_not_found = duckdb::OnEntryNotFound::RETURN_NULL;
    statement->info->SetQualifiedName(std::move(name));
    session_->Query(std::move(statement));
  };
  // Parsed with the copy's session, one statement after the other, as the workers' sessions do:
  // a setting such as integer_division acts when a statement is parsed, also on the next
  // statement of the same text.
  std::optional<duckdb::StatementIterator> statements;
  for (;;) {
    duckdb::unique_ptr<duckdb::SQLStatement> statement;
    try {
      if (!statements) { statements.emplace(session_->context->IterateStatements(sql, false)); }
      if (!statements->Peek()) { break; }
      statement = statements->GetStatement();
    } catch (std::exception& e) {
      // Every entry parsed when it was routed, so another error is not the statement's: the
      // copy starts over, and binds nothing until it has.
      if (duckdb::ErrorData(e).Type() != duckdb::ExceptionType::PARSER) { started_ = false; }
      return;
    }
    // An EXPLAIN ANALYZE runs its inner statement on the workers. Any other EXPLAIN runs nothing.
    while (statement->type == duckdb::StatementType::EXPLAIN_STATEMENT) {
      auto& explain = statement->Cast<duckdb::ExplainStatement>();
      if (explain.explain_type != duckdb::ExplainType::EXPLAIN_ANALYZE) { break; }
      // The wrapper owns `explain.stmt`: the inner statement leaves it before the wrapper goes.
      auto inner = std::move(explain.stmt);
      statement  = std::move(inner);
    }
    // If a definition cannot be made here (a view over a table), what the copy has under that
    // name is dropped: an old definition must not stand in for the new one. So is a value that
    // cannot be set here.
    duckdb::CatalogType replaced = duckdb::CatalogType::INVALID;
    duckdb::QualifiedName name;
    duckdb::unique_ptr<duckdb::SQLStatement> reset;
    // Of a SET: whether it sets a variable, and the name in lower case.
    std::optional<std::pair<bool, std::string>> set_name;
    switch (statement->type) {
      case duckdb::StatementType::CREATE_STATEMENT: {
        auto& info = *statement->Cast<duckdb::CreateStatement>().info;
        if (!kept(info.type)) {
          // On the workers a table can stand in front of a view of its name: a temporary one,
          // or one in a schema earlier in the search path. What names it is theirs to bind.
          if (info.type == duckdb::CatalogType::TABLE_ENTRY) {
            tables_.insert(
              duckdb::StringUtil::Lower(info.GetQualifiedName().Name().GetIdentifierName()));
            // The copy's view of that name is no longer what the name means, also for the views
            // that read it.
            drop(duckdb::CatalogType::VIEW_ENTRY, info.GetQualifiedName());
          }
          continue;
        }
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
        if (info.type == duckdb::AlterType::ALTER_TABLE) {
          auto const& table = info.Cast<duckdb::AlterTableInfo>();
          if (table.alter_table_type == duckdb::AlterTableType::RENAME_TABLE) {
            tables_.insert(duckdb::StringUtil::Lower(
              table.Cast<duckdb::RenameTableInfo>().new_table_name.GetIdentifierName()));
          }
        }
        if (info.type != duckdb::AlterType::ALTER_VIEW) { continue; }
        replaced = duckdb::CatalogType::VIEW_ENTRY;
        name     = info.GetQualifiedName();
        break;
      }
      case duckdb::StatementType::SET_STATEMENT: {
        // Only the variables and the settings that a bind reads: another setting may open a
        // file on this host, or change what the copy itself runs with.
        static constexpr std::array<char const*, 12> bind_settings{"schema",
                                                                   "search_path",
                                                                   "default_collation",
                                                                   "default_null_order",
                                                                   "default_order",
                                                                   "integer_division",
                                                                   "lambda_syntax",
                                                                   "max_expression_depth",
                                                                   "null_order",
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
        set_name.emplace(set.scope == duckdb::SetScope::VARIABLE,
                         duckdb::StringUtil::Lower(option));
        break;
      }
      // What these bring to the workers the copy does not have: it loads no extension and
      // attaches no database. An extension can add an overload to a function the copy has,
      // which no name in a statement tells; a database is named.
      case duckdb::StatementType::LOAD_STATEMENT: lacks_ = true; continue;
      case duckdb::StatementType::ATTACH_STATEMENT: {
        auto const alias =
          statement->Cast<duckdb::AttachStatement>().info->name.GetIdentifierName();
        if (alias.empty()) {
          lacks_ = true;  // named after its file
        } else {
          databases_.insert(duckdb::StringUtil::Lower(alias));
        }
        continue;
      }
      default: continue;
    }
    // A definition or a value that names a table of the log is the workers' to make: here the
    // name could mean a view. A SET is searched in its value only: the name it sets is a variable
    // or a setting, not a table.
    bool failed = false;
    try {
      std::string text;
      if (statement->type != duckdb::StatementType::SET_STATEMENT) {
        text = statement->ToString();
      } else if (statement->Cast<duckdb::SetStatement>().set_type == duckdb::SetType::SET) {
        text = statement->Cast<duckdb::SetVariableStatement>().value->ToString();
      }
      failed = names_one_of(tables_, text).has_value();
    } catch (std::exception&) {  // a statement that cannot be written back
    }
    failed = failed || fails_in(*session_, std::move(statement));
    if (failed && reset) { session_->Query(std::move(reset)); }
    // What the copy could not set differs from the workers' until it is set again.
    if (set_name) {
      auto& differs = set_name->first ? unknown_variables_ : unset_settings_;
      if (failed) {
        differs.insert(set_name->second);
      } else {
        differs.erase(set_name->second);
      }
    }
    if (failed && replaced != duckdb::CatalogType::INVALID) { drop(replaced, std::move(name)); }
  }
}

std::optional<std::string> shadow_catalog::names_one_of(std::set<std::string> const& names,
                                                        std::string const& sql) const
{
  if (names.empty()) { return std::nullopt; }
  auto const tokens = duckdb::Parser::Tokenize(sql);
  for (duckdb::idx_t i = 0; i < tokens.size(); ++i) {
    // A name can be a keyword that is not reserved, such as `data` or `year`.
    if (tokens[i].type != duckdb::SimplifiedTokenType::SIMPLIFIED_TOKEN_IDENTIFIER &&
        tokens[i].type != duckdb::SimplifiedTokenType::SIMPLIFIED_TOKEN_KEYWORD) {
      continue;
    }
    auto const end = i + 1 < tokens.size() ? tokens[i + 1].start : sql.size();
    auto name      = sql.substr(tokens[i].start, end - tokens[i].start);
    duckdb::StringUtil::Trim(name);
    if (name.size() >= 2 && name.front() == '"' && name.back() == '"') {
      name = name.substr(1, name.size() - 2);
    }
    name = duckdb::StringUtil::Lower(name);
    if (names.count(name) != 0) { return name; }
  }
  return std::nullopt;
}

bind_result shadow_catalog::bind(std::string const& sql)
{
  bind_result out;
  try {
    if (!started_) {
      throw duckdb::IOException("the gateway's copy of the catalog is starting over");
    }
    if (auto const table = names_one_of(tables_, sql)) {
      throw duckdb::CatalogException("the gateway keeps no tables, and %s is one on the workers",
                                     *table);
    }
    if (auto const database = names_one_of(databases_, sql)) {
      throw duckdb::CatalogException(
        "the gateway attaches no database, and %s is one on the workers", *database);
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
    out.error = duckdb::ErrorData(e);
    // An overload that the copy lacks fails the bind here as a mistake in the statement would,
    // so then only the workers can tell. So does a variable that the copy could not set: it is
    // a NULL without a type here. And under a setting that it could not set (a schema of a
    // database that only the workers attached), a name may mean something else here.
    auto const lower         = duckdb::StringUtil::Lower(sql);
    bool const names_unknown = std::any_of(
      unknown_variables_.begin(), unknown_variables_.end(), [&](std::string const& variable) {
        return lower.find(variable) != std::string::npos;
      });
    out.refuses = out.error->Type() == duckdb::ExceptionType::PARSER ||
                  (out.error->Type() == duckdb::ExceptionType::BINDER && !lacks_ &&
                   unset_settings_.empty() && !names_unknown);
  }
  return out;
}

}  // namespace sirius_gateway
