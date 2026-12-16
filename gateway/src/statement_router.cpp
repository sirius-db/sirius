#include "statement_router.hpp"

#include "duckdb/common/string_util.hpp"
#include "duckdb/parser/keyword_helper.hpp"
#include "duckdb/parser/parser.hpp"
#include "duckdb/parser/statement/set_statement.hpp"
#include "statement_facts.hpp"

#include <algorithm>
#include <array>

namespace sirius_gateway {

using namespace duckdb;

namespace {

/// Set on each worker by the gateway; a client changing one would desynchronize the workers.
constexpr std::array<char const*, 15> worker_settings{"sirius_distributed_query_id",
                                                      "sirius_telemetry_worker_tag",
                                                      "sirius_telemetry_engine_uuid",
                                                      "sirius_telemetry_query_uuid",
                                                      "sirius_telemetry_query_attempt_uuid",
                                                      "sirius_exchange_peers",
                                                      "sirius_exchange_worker",
                                                      "sirius_exchange_host_staging",
                                                      "sirius_exchange_mnnvl",
                                                      "sirius_exchange_frame_bytes",
                                                      "sirius_exchange_send_frames",
                                                      "sirius_exchange_recv_frames_per_peer",
                                                      "sirius_exchange_tcp_lanes",
                                                      "enable_duckdb_fallback",
                                                      "gpu_execution"};

bool is_gateway_name(std::string const& name)
{
  return StringUtil::StartsWith(name, "sirius_gateway_") ||
         StringUtil::StartsWith(name, "quack_") || StringUtil::StartsWith(name, "sirius_worker_");
}

/// Whether @p name is a function that runs SQL it is given as a string or a serialized statement:
/// SQL that the router does not read, so it could call a console-only function on a worker.
bool runs_unseen_sql(std::string const& name)
{
  return name == "query" || name == "query_table" || name == "json_execute_serialized_sql";
}

void refuse_unseen_sql(std::string const& name)
{
  if (runs_unseen_sql(name)) {
    throw InvalidInputException(
      "%s runs SQL that the gateway cannot read, so it cannot run through the gateway", name);
  }
}

/// The function that @p sql calls by name and a client may not call there, or empty: an
/// identifier with such a name, quoted or not, that an opening parenthesis follows. A check on
/// the tokens, so it also finds the name of a table or a column there; for the statements that
/// facts_of() does not walk.
std::string refused_call_in(std::string const& sql)
{
  auto const tokens = Parser::Tokenize(sql);
  for (idx_t i = 0; i < tokens.size(); ++i) {
    if (tokens[i].type != SimplifiedTokenType::SIMPLIFIED_TOKEN_IDENTIFIER) { continue; }
    auto next = i + 1;
    while (next < tokens.size() &&
           tokens[next].type == SimplifiedTokenType::SIMPLIFIED_TOKEN_COMMENT) {
      ++next;
    }
    if (next == tokens.size() || sql[tokens[next].start] != '(') { continue; }
    // The name of a table or a view before its columns is no call. What stands before the name
    // says which it is: before a qualified name, what stands before its first part.
    auto first = i;
    while (first >= 2 && sql[tokens[first - 1].start] == '.') {
      first -= 2;
    }
    if (first > 0) {
      auto before = StringUtil::Lower(
        sql.substr(tokens[first - 1].start, tokens[first].start - tokens[first - 1].start));
      StringUtil::Trim(before);
      if (before == "table" || before == "into" || before == "view" || before == "on" ||
          before == "exists" || before == "copy") {
        continue;
      }
    }
    auto name = sql.substr(tokens[i].start, tokens[i + 1].start - tokens[i].start);
    StringUtil::Trim(name);
    if (name.size() >= 2 && name.front() == '"' && name.back() == '"') {
      name = name.substr(1, name.size() - 2);
    }
    name = StringUtil::Lower(name);
    if (is_gateway_name(name) || runs_unseen_sql(name)) { return name; }
  }
  return {};
}

/// Whether a client may call @p name, a gateway function, which then runs on the gateway.
bool client_may_call(std::string const& name, bool allow_join)
{
  if (name == "sirius_gateway_status" || name == "sirius_gateway_log" ||
      name == "sirius_gateway_queries") {
    return true;
  }
  return allow_join &&
         (name == "sirius_gateway_add_worker" || name == "sirius_gateway_drop_worker");
}

/// Whether @p stmt runs on the gateway rather than on every worker.
bool runs_on_gateway(SQLStatement& stmt, bool allow_join)
{
  // Every client shares one session per worker, so a client's transaction there would hold every
  // other client's statements. It stays in the client's own gateway session instead; each
  // statement still commits on the workers as it runs.
  if (stmt.type == StatementType::TRANSACTION_STATEMENT) { return true; }
  // A prepared plan keeps the distributed query number it was planned with, which the gateway
  // does not track across statements.
  if (stmt.type == StatementType::PREPARE_STATEMENT ||
      stmt.type == StatementType::EXECUTE_STATEMENT) {
    throw InvalidInputException("PREPARE and EXECUTE are not supported through the gateway");
  }
  if (stmt.type == StatementType::SET_STATEMENT) {
    auto const name = StringUtil::Lower(stmt.Cast<SetStatement>().name.GetIdentifierName());
    for (auto const* owned : worker_settings) {
      if (name == owned) {
        throw InvalidInputException("%s is set on every worker by the gateway", name);
      }
    }
    if (is_gateway_name(name)) {
      throw InvalidInputException("%s can only be set on the gateway's console", name);
    }
  }
  // The walk covers CALL and SELECT. Any other statement, and a tree the iterator cannot walk,
  // goes to the workers, which have the quack_* and sirius_worker_* functions: a CREATE TABLE AS,
  // an INSERT, a COPY, a view or a macro must not carry a call there.
  bool walked =
    stmt.type == StatementType::CALL_STATEMENT || stmt.type == StatementType::SELECT_STATEMENT;
  statement_facts facts;
  try {
    facts = facts_of(stmt);
  } catch (NotImplementedException&) {
    walked = false;
  }
  if (!walked) {
    if (auto const name = refused_call_in(stmt.query); !name.empty()) {
      refuse_unseen_sql(name);
      throw InvalidInputException(client_may_call(name, allow_join)
                                    ? "%s can only be called in a SELECT or a CALL"
                                    : "%s can only be called on the gateway's console",
                                  name);
    }
    return false;
  }
  bool local = false;
  for (auto const& name : facts.functions) {
    if (!is_gateway_name(name)) { continue; }
    if (!client_may_call(name, allow_join)) {
      throw InvalidInputException("%s can only be called on the gateway's console", name);
    }
    local = true;
  }
  // The statement runs as written in the client's gateway session. Anything else it read or
  // wrote there would be the gateway host's files, or SQL run by a function such as query().
  bool const other_source =
    facts.reads_table || std::any_of(facts.table_functions.begin(),
                                     facts.table_functions.end(),
                                     [](auto const& name) { return !is_gateway_name(name); });
  if (local && facts.writes) {
    throw InvalidInputException(
      "a statement that calls a gateway function cannot write tables or files");
  }
  if (local && other_source) {
    throw InvalidInputException(
      "a statement that calls a gateway function cannot read tables, files or other table "
      "functions");
  }
  for (auto const& name : facts.functions) {
    refuse_unseen_sql(name);
  }
  for (auto const& name : facts.table_functions) {
    refuse_unseen_sql(name);
  }
  return local;
}

}  // namespace

std::string route(std::string const& sql, bool allow_join)
{
  Parser parser{ParserOptions::Builtin()};
  // Text that does not parse is refused whole. Run as written, the client's gateway session
  // would execute, unrouted, each statement before the one that does not parse.
  parser.ParseQuery(sql);
  std::string routed;
  for (auto& stmt : parser.statements) {
    // The parser leaves each statement's own text in query (and its location at 0).
    auto text = stmt->query;
    // DuckDB 2.0.1 starts a statement's text right after the terminator of the one before.
    StringUtil::LTrim(text);
    StringUtil::RTrim(text, ";\n\t ");
    // The newline ends a trailing line comment, which would otherwise hold the terminator.
    routed += runs_on_gateway(*stmt, allow_join)
                ? text + "\n"
                : "FROM sirius_gateway_run(" + KeywordHelper::WriteQuoted(text) + ")";
    routed += ";\n";
  }
  return routed.empty() ? sql : routed;
}

}  // namespace sirius_gateway
