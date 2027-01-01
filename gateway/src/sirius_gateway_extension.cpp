#define DUCKDB_EXTENSION_MAIN

#include "sirius_gateway_extension.hpp"

#include "coordinator.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/vector_operations/binary_executor.hpp"
#include "duckdb/main/client_context_state.hpp"
#include "duckdb/main/config.hpp"
#include "gateway_state.hpp"
#include "statement_router.hpp"

#include <unistd.h>

#include <charconv>
#include <chrono>
#include <filesystem>

namespace duckdb {

namespace {

using sirius_gateway::gateway_state;

struct gateway_info : TableFunctionInfo {
  gateway_info(std::shared_ptr<gateway_state> state_p, DatabaseInstance& db)
    : state(std::move(state_p)), coordinator(*state, db)
  {
  }
  std::shared_ptr<gateway_state> state;
  sirius_gateway::coordinator coordinator;
};

void refuse_null(Value const& parameter)
{
  if (parameter.IsNull()) {
    throw InvalidInputException("a sirius_gateway_exchange setting cannot be NULL: RESET it");
  }
}

/// Refuses a value no worker takes, at SET rather than when the workers start.
void check_host_staging(ClientContext&, SetScope, Value& parameter)
{
  refuse_null(parameter);
  auto const value = StringValue::Get(parameter);
  if (value != "auto" && value != "always" && value != "never" && value != "remote") {
    throw InvalidInputException(
      "sirius_gateway_exchange_host_staging must be auto, always, never or remote, not '%s'",
      value);
  }
}

void check_tcp_lanes(ClientContext&, SetScope, Value& parameter)
{
  refuse_null(parameter);
  auto const lanes = UBigIntValue::Get(parameter);
  if (lanes > 64) {
    throw InvalidInputException(
      "sirius_gateway_exchange_tcp_lanes must be 0 (automatic) to 64, not %llu", lanes);
  }
}

void check_mnnvl(ClientContext&, SetScope, Value& parameter)
{
  refuse_null(parameter);
  auto const value = StringValue::Get(parameter);
  if (value != "auto" && value != "require" && value != "off") {
    throw InvalidInputException(
      "sirius_gateway_exchange_mnnvl must be auto, require or off, not '%s'", value);
  }
}

void check_frame_bytes(ClientContext&, SetScope, Value& parameter)
{
  refuse_null(parameter);
  auto const bytes = UBigIntValue::Get(parameter);
  if (bytes == 0 || bytes % 256 != 0 || bytes > (1ull << 30)) {
    throw InvalidInputException(
      "sirius_gateway_exchange_frame_bytes must be a positive multiple of 256 up to 1 GiB, not "
      "%llu",
      bytes);
  }
}

void check_queued_bytes(ClientContext&, SetScope, Value& parameter)
{
  refuse_null(parameter);
  if (UBigIntValue::Get(parameter) == 0) {
    throw InvalidInputException("sirius_gateway_exchange_max_queued_bytes must be positive");
  }
}

void check_frames(ClientContext&, SetScope, Value& parameter)
{
  refuse_null(parameter);
  auto const frames = UBigIntValue::Get(parameter);
  if (frames == 0 || frames > 1024) {
    throw InvalidInputException("exchange frame counts must be 1 to 1024, not %llu", frames);
  }
}

gateway_state& gateway_of(TableFunctionBindInput& input)
{
  return *input.info->Cast<gateway_info>().state;
}

/// A result computed at bind time, emitted by the scan.
struct rows_data : TableFunctionData {
  vector<vector<Value>> rows;
  unique_ptr<FunctionData> Copy() const override { return make_uniq<rows_data>(*this); }
};

struct run_data : TableFunctionData {
  std::shared_ptr<sirius_gateway::statement> statement;
  unique_ptr<FunctionData> Copy() const override { return make_uniq<run_data>(*this); }
};

struct scan_state : GlobalTableFunctionState {
  idx_t offset = 0;
};

unique_ptr<GlobalTableFunctionState> init_scan(ClientContext&, TableFunctionInitInput&)
{
  return make_uniq<scan_state>();
}

void scan_rows(ClientContext&, TableFunctionInput& input, DataChunk& output)
{
  auto& rows  = input.bind_data->Cast<rows_data>().rows;
  auto& state = input.global_state->Cast<scan_state>();
  idx_t count = 0;
  // Appended, so that each vector knows its own size: a value set by index leaves it at 0, and
  // IS NULL then misreads a column whose rows are not all alike.
  for (; state.offset < rows.size() && count < STANDARD_VECTOR_SIZE; ++state.offset, ++count) {
    for (idx_t c = 0; c < rows[state.offset].size(); ++c) {
      output.data[c].Append(rows[state.offset][c]);
    }
  }
  output.CheckCardinality(count);
}

unique_ptr<FunctionData> status_rows(gateway_state& gateway,
                                     vector<LogicalType>& types,
                                     vector<Identifier>& names)
{
  names              = {"worker",
                        "name",
                        "registered",
                        "pid",
                        "gpu",
                        "host",
                        "uri",
                        "state",
                        "cluster",
                        "error",
                        "last_error",
                        "last_query_id",
                        "running_query_id",
                        "queued",
                        "health",
                        "worker_query"};
  types              = {LogicalType::UINTEGER,
                        LogicalType::VARCHAR,
                        LogicalType::BOOLEAN,
                        LogicalType::BIGINT,
                        LogicalType::VARCHAR,
                        LogicalType::VARCHAR,
                        LogicalType::VARCHAR,
                        LogicalType::VARCHAR,
                        LogicalType::VARCHAR,
                        LogicalType::VARCHAR,
                        LogicalType::VARCHAR,
                        LogicalType::UBIGINT,
                        LogicalType::UBIGINT,
                        LogicalType::UBIGINT,
                        LogicalType::VARCHAR,
                        LogicalType::UBIGINT};
  auto data          = make_uniq<rows_data>();
  auto const last    = Value::UBIGINT(gateway.last_query_id());
  auto const running = Value::UBIGINT(gateway.running_query_id());
  auto const queued  = Value::UBIGINT(gateway.waiting());
  for (auto const& r : gateway.status()) {
    data->rows.push_back(
      {Value::UINTEGER(r.index),
       Value(r.name),
       Value::BOOLEAN(r.registered),
       Value::BIGINT(r.pid),
       Value(r.gpu),
       Value(r.host),
       Value(r.uri),
       Value(r.state),
       Value(sirius_gateway::to_string(r.cluster)),
       r.error.empty() ? Value(LogicalType::VARCHAR) : Value(r.error),
       r.last_error.empty() ? Value(LogicalType::VARCHAR) : Value(r.last_error),
       last,
       running,
       queued,
       r.health.empty() ? Value(LogicalType::VARCHAR) : Value(r.health),
       r.worker_query == 0 ? Value(LogicalType::UBIGINT) : Value::UBIGINT(r.worker_query)});
  }
  return std::move(data);
}

/// A port argument; NULL and a number outside 1 to 65535 are refused.
uint32_t port_of(char const* name, Value const& value)
{
  if (value.IsNull() || value.GetValue<int64_t>() < 1 || value.GetValue<int64_t>() > 65535) {
    throw InvalidInputException("%s must be a port, 1 to 65535", name);
  }
  return value.GetValue<uint32_t>();
}

unique_ptr<FunctionData> start_bind(ClientContext& context,
                                    TableFunctionBindInput& input,
                                    vector<LogicalType>& types,
                                    vector<Identifier>& names)
{
  sirius_gateway::start_options options;
  if (input.inputs[0].IsNull()) {
    throw InvalidInputException("sirius_gateway_start needs a number of workers");
  }
  options.workers   = input.inputs[0].GetValue<uint32_t>();
  bool replay_saved = false;
  auto list         = [](Value const& value) {
    std::vector<std::string> items;
    if (value.IsNull() || value.ToString().empty()) { return items; }
    for (auto item : StringUtil::Split(value.ToString(), ',')) {
      StringUtil::Trim(item);
      items.push_back(item);
    }
    return items;
  };
  for (auto const& [name, value] : input.named_parameters) {
    auto const key = StringUtil::Lower(name.GetIdentifierName());
    if (key == "gpus") {
      options.gpus = list(value);
    } else if (key == "exchange_base_port") {
      options.exchange_base_port = port_of("exchange_base_port", value);
    } else if (key == "quack_base_port") {
      options.quack_base_port = port_of("quack_base_port", value);
    } else if (key == "replay_saved") {
      replay_saved = !value.IsNull() && value.GetValue<bool>();
    }
  }
  sirius_gateway::read_settings(context, options);
  auto& gateway = gateway_of(input);
  gateway.start(context, std::move(options), replay_saved);
  // Workers that are started and left idle have their health calls too.
  input.info->Cast<gateway_info>().coordinator.start_monitor();
  return status_rows(gateway, types, names);
}

unique_ptr<FunctionData> stop_bind(ClientContext& context,
                                   TableFunctionBindInput& input,
                                   vector<LogicalType>& types,
                                   vector<Identifier>& names)
{
  gateway_of(input).stop(context);
  return status_rows(gateway_of(input), types, names);
}

/// sirius_gateway_add_worker('host:port', exchange_port := P, token := T[, fingerprint := F,
/// name := N, exchange_host := H]): the worker's Quack address, and where its peers reach its
/// exchange (default: the Quack host).
unique_ptr<FunctionData> add_worker_bind(ClientContext& context,
                                         TableFunctionBindInput& input,
                                         vector<LogicalType>& types,
                                         vector<Identifier>& names)
{
  sirius_gateway::worker_spec spec;
  auto address = input.inputs[0].ToString();
  if (StringUtil::StartsWith(address, "quack:")) { address = address.substr(6); }
  auto const colon = address.rfind(':');
  if (colon == std::string::npos) {
    throw InvalidInputException("sirius_gateway_add_worker: '%s' is not host:port", address);
  }
  spec.quack_host   = address.substr(0, colon);
  auto const digits = address.substr(colon + 1);
  auto const parsed =
    std::from_chars(digits.data(), digits.data() + digits.size(), spec.quack_port);
  if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() ||
      spec.quack_port < 1 || spec.quack_port > 65535) {
    throw InvalidInputException("sirius_gateway_add_worker: '%s' is not host:port", address);
  }
  for (auto const& [name, value] : input.named_parameters) {
    auto const key = StringUtil::Lower(name.GetIdentifierName());
    if (value.IsNull()) {
      throw InvalidInputException("sirius_gateway_add_worker: %s cannot be NULL", key);
    }
    if (key == "exchange_port") {
      // 0 is the default, for "not given".
      if (value.GetValue<int64_t>() != 0) { spec.exchange_port = port_of("exchange_port", value); }
    } else if (key == "token") {
      spec.token = value.ToString();
    } else if (key == "fingerprint") {
      spec.fingerprint = value.ToString();
    } else if (key == "name") {
      spec.name = value.ToString();
    } else if (key == "exchange_host") {
      spec.exchange_host = value.ToString();
    }
  }
  if (spec.exchange_port == 0 || spec.token.empty()) {
    throw InvalidInputException("sirius_gateway_add_worker needs exchange_port := and token :=");
  }
  if (spec.name.empty()) { spec.name = address; }
  if (spec.exchange_host.empty()) { spec.exchange_host = spec.quack_host; }
  gateway_of(input).add_worker(context, std::move(spec));
  return status_rows(gateway_of(input), types, names);
}

unique_ptr<FunctionData> drop_worker_bind(ClientContext& context,
                                          TableFunctionBindInput& input,
                                          vector<LogicalType>& types,
                                          vector<Identifier>& names)
{
  gateway_of(input).drop_worker(context, input.inputs[0].ToString());
  return status_rows(gateway_of(input), types, names);
}

/// Test hook: sirius_gateway_test_serve(port, token, init_sql) starts a CPU DuckDB that runs
/// init_sql and serves Quack, for tests to add as a worker. Console only.
unique_ptr<FunctionData> test_serve_bind(ClientContext& context,
                                         TableFunctionBindInput& input,
                                         vector<LogicalType>& types,
                                         vector<Identifier>& names)
{
  sirius_gateway::start_options options;
  sirius_gateway::read_settings(context, options);
  options.sirius_extension.clear();
  gateway_of(input).test_serve(options,
                               input.inputs[0].GetValue<uint32_t>(),
                               input.inputs[1].ToString(),
                               input.inputs[2].ToString());
  return status_rows(gateway_of(input), types, names);
}

unique_ptr<FunctionData> restart_bind(ClientContext& context,
                                      TableFunctionBindInput& input,
                                      vector<LogicalType>& types,
                                      vector<Identifier>& names)
{
  gateway_of(input).restart(context);
  input.info->Cast<gateway_info>().coordinator.start_monitor();
  return status_rows(gateway_of(input), types, names);
}

/// One round of health calls now, as the monitor makes them; then the status. Console only.
unique_ptr<FunctionData> check_workers_bind(ClientContext& context,
                                            TableFunctionBindInput& input,
                                            vector<LogicalType>& types,
                                            vector<Identifier>& names)
{
  // The global values, which the monitor reads: a SET SESSION on the console is not the cluster's.
  auto const setting = [&](char const* name) {
    Value value;
    DatabaseInstance::GetDatabase(context).TryGetCurrentSetting(name, value);
    return value;
  };
  gateway_of(input).check_workers(
    setting("sirius_gateway_worker_health_sql").ToString(),
    std::chrono::seconds(2),
    std::chrono::seconds(std::min<uint64_t>(
      setting("sirius_gateway_health_timeout").GetValue<uint64_t>(), 365ULL * 24 * 3600)));
  return status_rows(gateway_of(input), types, names);
}

unique_ptr<FunctionData> status_bind(ClientContext&,
                                     TableFunctionBindInput& input,
                                     vector<LogicalType>& types,
                                     vector<Identifier>& names)
{
  return status_rows(gateway_of(input), types, names);
}

/// Test hook: sends a signal to one worker's process, to stand in for a crash (SIGKILL) or a worker
/// that stops answering (SIGSTOP); with at_next_statement, when the next statement is about to go
/// to the workers; with resume_after_ms, SIGCONT follows that long after, for a worker that
/// answers late. Console only, like every sirius_gateway_* function.
unique_ptr<FunctionData> test_signal_bind(ClientContext&,
                                          TableFunctionBindInput& input,
                                          vector<LogicalType>& types,
                                          vector<Identifier>& names)
{
  auto const worker = input.inputs[0].GetValue<uint32_t>();
  auto const signal = input.inputs[1].GetValue<int32_t>();
  bool later        = false;
  std::chrono::milliseconds resume_after{0};
  for (auto const& [name, value] : input.named_parameters) {
    if (StringUtil::Lower(name.GetIdentifierName()) == "at_next_statement") {
      later = !value.IsNull() && value.GetValue<bool>();
    } else if (StringUtil::Lower(name.GetIdentifierName()) == "resume_after_ms" &&
               !value.IsNull()) {
      resume_after = std::chrono::milliseconds(value.GetValue<int32_t>());
    }
  }
  if (later) {
    gateway_of(input).signal_worker_at_next_statement(worker, signal, resume_after);
  } else {
    gateway_of(input).signal_worker(worker, signal, resume_after);
  }
  return status_rows(gateway_of(input), types, names);
}

/// Test hook: sirius_gateway_test_worker_setup(peers, worker) returns the session setup SQL that
/// sirius_gateway_start would give that worker under the current settings. Starts nothing.
unique_ptr<FunctionData> test_worker_setup_bind(ClientContext& context,
                                                TableFunctionBindInput& input,
                                                vector<LogicalType>& types,
                                                vector<Identifier>& names)
{
  sirius_gateway::start_options options;
  sirius_gateway::read_settings(context, options);
  names          = {"step", "sql"};
  types          = {LogicalType::UBIGINT, LogicalType::VARCHAR};
  auto data      = make_uniq<rows_data>();
  auto const sql = sirius_gateway::worker_setup_sql(
    options, input.inputs[0].ToString(), input.inputs[1].GetValue<uint32_t>());
  for (idx_t i = 0; i < sql.size(); ++i) {
    data->rows.push_back({Value::UBIGINT(i + 1), Value(sql[i])});
  }
  return std::move(data);
}

unique_ptr<FunctionData> log_bind(ClientContext&,
                                  TableFunctionBindInput& input,
                                  vector<LogicalType>& types,
                                  vector<Identifier>& names)
{
  names     = {"entry", "sql"};
  types     = {LogicalType::UBIGINT, LogicalType::VARCHAR};
  auto data = make_uniq<rows_data>();
  auto log  = gateway_of(input).ddl_log();
  for (idx_t i = 0; i < log.size(); ++i) {
    data->rows.push_back(
      {Value::UBIGINT(i + 1),
       Value(log[i].secret ? "-- not shown: this statement carries credentials" : log[i].sql)});
  }
  return std::move(data);
}

unique_ptr<FunctionData> queries_bind(ClientContext& context,
                                      TableFunctionBindInput& input,
                                      vector<LogicalType>& types,
                                      vector<Identifier>& names)
{
  names     = {"query", "phase", "attempts", "failure", "unbound", "shared_plan", "sql", "error"};
  types     = {LogicalType::UBIGINT,
               LogicalType::VARCHAR,
               LogicalType::UINTEGER,
               LogicalType::VARCHAR,
               LogicalType::VARCHAR,
               LogicalType::BOOLEAN,
               LogicalType::VARCHAR,
               LogicalType::VARCHAR};
  auto data = make_uniq<rows_data>();
  // Quack's server keeps this state in each session that it makes for a client. A client sees how
  // the statements fare, but neither their bind errors (column 4), their text (column 6) nor why
  // they failed (column 7), which can quote the text.
  auto const client = context.registered_state->Get<ClientContextState>("quack_session");
  for (auto const& q : input.info->Cast<gateway_info>().coordinator.queries()) {
    data->rows.push_back(
      {q.number == 0 ? Value(LogicalType::UBIGINT) : Value::UBIGINT(q.number),
       Value(sirius_gateway::to_string(q.at)),
       Value::UINTEGER(q.attempts),
       q.why == sirius_gateway::failure::none ? Value(LogicalType::VARCHAR)
                                              : Value(sirius_gateway::to_string(q.why)),
       q.unbound.empty() || sirius_gateway::holds_credentials(q.sql) ? Value(LogicalType::VARCHAR)
                                                                     : Value(q.unbound),
       Value::BOOLEAN(q.shared_plan),
       Value(sirius_gateway::holds_credentials(q.sql)
               ? "-- not shown: this statement carries credentials"
               : q.sql),
       q.error.empty() || sirius_gateway::holds_credentials(q.sql) ? Value(LogicalType::VARCHAR)
                                                                   : Value(q.error)});
    if (client) {
      data->rows.back()[4] = data->rows.back()[6] = data->rows.back()[7] =
        Value(LogicalType::VARCHAR);
    }
  }
  return std::move(data);
}

/// DuckDB needs the result's schema at bind time. The coordinator has it from its own plan of a
/// read; for any other statement only worker 0's result has it, so the bind runs the statement on
/// every worker.
unique_ptr<FunctionData> run_bind(ClientContext& context,
                                  TableFunctionBindInput& input,
                                  vector<LogicalType>& types,
                                  vector<Identifier>& names)
{
  auto data      = make_uniq<run_data>();
  auto const sql = input.inputs[0].ToString();
  Value coordinated;
  // Off: the statement runs as it did before the gateway had a coordinator.
  if (context.TryGetCurrentSetting("sirius_gateway_coordinator", coordinated) &&
      !coordinated.IsNull() && !coordinated.GetValue<bool>()) {
    data->statement =
      std::make_shared<sirius_gateway::whole_result>(gateway_of(input).run(context, sql));
  } else {
    data->statement = input.info->Cast<gateway_info>().coordinator.accept(context, sql);
  }
  types = data->statement->types();
  for (auto const& name : data->statement->names()) {
    names.emplace_back(name);
  }
  // Quack renames repeated names on the way from a worker; the gateway's own catalog answer, with
  // no workers, has them as written, and so has the gateway's own plan.
  QueryResult::DeduplicateColumns(names);
  if (types.empty()) {
    types = {LogicalType::BOOLEAN};
    names = {"Success"};
  }
  return std::move(data);
}

/// The scan of one execution. A prepared statement keeps its bind data after an EXECUTE, and with
/// it a read that was not read to its end, which holds the turn: the scan's end ends that read.
struct run_scan : GlobalTableFunctionState {
  explicit run_scan(std::shared_ptr<sirius_gateway::statement> s) : statement(std::move(s)) {}
  ~run_scan() override
  {
    try {
      statement->close();
    } catch (std::exception&) {  // the statement ends anyway
    }
  }
  std::shared_ptr<sirius_gateway::statement> statement;
};

/// A read that the gateway planned runs here, when its scan starts.
unique_ptr<GlobalTableFunctionState> init_run(ClientContext& context, TableFunctionInitInput& input)
{
  auto statement = input.bind_data->Cast<run_data>().statement;
  statement->open(context);
  return make_uniq<run_scan>(std::move(statement));
}

void scan_run(ClientContext& context, TableFunctionInput& input, DataChunk& output)
{
  input.bind_data->Cast<run_data>().statement->next(context, output);
}

void route_function(DataChunk& args, ExpressionState& state, Vector& result)
{
  Value allow;
  auto const allow_join =
    state.GetContext().TryGetCurrentSetting("sirius_gateway_allow_join", allow) &&
    !allow.IsNull() && allow.GetValue<bool>();
  BinaryExecutor::Execute<string_t, string_t, string_t>(
    args.data[0], args.data[1], result, args.size(), [&](string_t, string_t sql) {
      return StringVector::AddString(result, sirius_gateway::route(sql.GetString(), allow_join));
    });
}

void LoadInternal(ExtensionLoader& loader)
{
  auto& db     = loader.GetDatabaseInstance();
  auto gateway = make_shared_ptr<gateway_info>(std::make_shared<gateway_state>(db), db);

  auto add = [&](char const* name,
                 vector<LogicalType> args,
                 table_function_t scan,
                 table_function_bind_t bind) {
    TableFunction function(name, std::move(args), scan, bind, init_scan);
    function.function_info = gateway;
    return function;
  };
  auto start = add("sirius_gateway_start", {}, scan_rows, start_bind);
  start.GetSignature().AddParameter("workers", LogicalType::INTEGER);
  start.GetSignature().AddKeywordOnly("gpus", LogicalType::VARCHAR, Value(""));
  start.GetSignature().AddKeywordOnly(
    "exchange_base_port", LogicalType::INTEGER, Value::INTEGER(27000));
  start.GetSignature().AddKeywordOnly(
    "quack_base_port", LogicalType::INTEGER, Value::INTEGER(9500));
  // Replay the DDL log saved in sirius_gateway_state_dir instead of discarding it.
  start.GetSignature().AddKeywordOnly("replay_saved", LogicalType::BOOLEAN, Value::BOOLEAN(false));
  loader.RegisterFunction(start);
  auto add_worker =
    add("sirius_gateway_add_worker", {LogicalType::VARCHAR}, scan_rows, add_worker_bind);
  add_worker.GetSignature().AddKeywordOnly(
    "exchange_port", LogicalType::INTEGER, Value::INTEGER(0));
  add_worker.GetSignature().AddKeywordOnly("token", LogicalType::VARCHAR, Value(""));
  add_worker.GetSignature().AddKeywordOnly("fingerprint", LogicalType::VARCHAR, Value(""));
  add_worker.GetSignature().AddKeywordOnly("name", LogicalType::VARCHAR, Value(""));
  add_worker.GetSignature().AddKeywordOnly("exchange_host", LogicalType::VARCHAR, Value(""));
  loader.RegisterFunction(add_worker);
  loader.RegisterFunction(
    add("sirius_gateway_drop_worker", {LogicalType::VARCHAR}, scan_rows, drop_worker_bind));
  loader.RegisterFunction(add("sirius_gateway_test_serve",
                              {LogicalType::INTEGER, LogicalType::VARCHAR, LogicalType::VARCHAR},
                              scan_rows,
                              test_serve_bind));
  loader.RegisterFunction(add("sirius_gateway_stop", {}, scan_rows, stop_bind));
  loader.RegisterFunction(add("sirius_gateway_restart", {}, scan_rows, restart_bind));
  loader.RegisterFunction(add("sirius_gateway_status", {}, scan_rows, status_bind));
  loader.RegisterFunction(add("sirius_gateway_log", {}, scan_rows, log_bind));
  loader.RegisterFunction(add("sirius_gateway_queries", {}, scan_rows, queries_bind));
  loader.RegisterFunction(add("sirius_gateway_check_workers", {}, scan_rows, check_workers_bind));
  auto test_signal = add("sirius_gateway_test_signal",
                         {LogicalType::INTEGER, LogicalType::INTEGER},
                         scan_rows,
                         test_signal_bind);
  // Sent when the next statement is about to go to the workers, so that it loses the worker.
  test_signal.GetSignature().AddKeywordOnly(
    "at_next_statement", LogicalType::BOOLEAN, Value::BOOLEAN(false));
  // SIGCONT follows that long after the signal, so that a stopped worker goes on.
  test_signal.GetSignature().AddKeywordOnly(
    "resume_after_ms", LogicalType::INTEGER, Value::INTEGER(0));
  loader.RegisterFunction(test_signal);
  loader.RegisterFunction(add("sirius_gateway_test_worker_setup",
                              {LogicalType::VARCHAR, LogicalType::INTEGER},
                              scan_rows,
                              test_worker_setup_bind));
  TableFunction run("sirius_gateway_run", {LogicalType::VARCHAR}, scan_run, run_bind, init_run);
  run.function_info = gateway;
  loader.RegisterFunction(run);

  // The Quack callback that routes each client statement:
  // SET GLOBAL quack_authorization_function = 'sirius_gateway_route'.
  ScalarFunction route("sirius_gateway_route",
                       {LogicalType::VARCHAR, LogicalType::VARCHAR},
                       LogicalType::VARCHAR,
                       route_function);
  route.SetVolatile();
  route.SetFallible();
  loader.RegisterFunction(route);

  // Global, as Quack's own options are: the router and each statement read them in the client's
  // session, which a plain SET on the console would otherwise not reach.
  auto& config = DBConfig::GetConfig(db);
  auto option  = [&](char const* name,
                    char const* description,
                    LogicalType type,
                    Value fallback,
                    set_option_callback_t check = nullptr) {
    config.AddExtensionOption(
      name, description, std::move(type), fallback, check, SetScope::GLOBAL);
  };
  option("sirius_gateway_duckdb_binary",
         "DuckDB binary that runs each worker",
         LogicalType::VARCHAR,
         Value(""));
  option("sirius_gateway_sirius_extension",
         "Sirius extension each worker loads; empty runs CPU workers without Sirius",
         LogicalType::VARCHAR,
         Value(""));
  option("sirius_gateway_worker_init",
         "SQL each worker's session runs after the exchange settings",
         LogicalType::VARCHAR,
         Value(""));
  option("sirius_gateway_exchange_host_staging",
         "sirius_exchange_host_staging for every worker: auto (the NVLink fabric where it "
         "reaches, else TCP lanes to other hosts), always, never (the fabric, else NIXL "
         "to every peer) or remote",
         LogicalType::VARCHAR,
         Value("auto"),
         check_host_staging);
  option("sirius_gateway_exchange_tcp_lanes",
         "sirius_exchange_tcp_lanes for every worker: TCP lanes per worker to "
         "other hosts; 0 shares 16 among the workers of a host",
         LogicalType::UBIGINT,
         Value::UBIGINT(0),
         check_tcp_lanes);
  option("sirius_gateway_exchange_mnnvl",
         "sirius_exchange_mnnvl for every worker: auto, require or off put the "
         "exchange's rings in fabric memory, for NVLink between nodes",
         LogicalType::VARCHAR,
         Value("auto"),
         check_mnnvl);
  option("sirius_gateway_exchange_frame_bytes",
         "sirius_exchange_frame_bytes for every worker",
         LogicalType::UBIGINT,
         Value::UBIGINT(8ull << 20),
         check_frame_bytes);
  option("sirius_gateway_exchange_send_frames",
         "sirius_exchange_send_frames for every worker",
         LogicalType::UBIGINT,
         Value::UBIGINT(16),
         check_frames);
  option("sirius_gateway_exchange_recv_frames_per_peer",
         "sirius_exchange_recv_frames_per_peer for every worker; over TCP lanes, "
         "one frame in flight per lane",
         LogicalType::UBIGINT,
         Value::UBIGINT(8),
         check_frames);
  option("sirius_gateway_exchange_max_queued_bytes",
         "sirius_exchange_max_queued_bytes for every worker",
         LogicalType::UBIGINT,
         Value::UBIGINT(1ull << 30),
         check_queued_bytes);
  option("sirius_gateway_log_dir",
         "Directory for worker init files and logs; empty uses a temporary one",
         LogicalType::VARCHAR,
         Value(""));
  // A worker waiting on a peer that never ran the query has no bound of its own, so 0 can hold
  // the gateway's one turn forever.
  option(
    "sirius_gateway_statement_timeout",
    "Seconds one statement may run before it is cancelled on every worker; 0 is none. Raise it "
    "for long queries",
    LogicalType::UBIGINT,
    Value::UBIGINT(3600));
  option("sirius_gateway_allow_join",
         "Let clients call sirius_gateway_add_worker and sirius_gateway_drop_worker, "
         "so that workers register themselves",
         LogicalType::BOOLEAN,
         Value::BOOLEAN(false));
  option("sirius_gateway_min_workers",
         "Registered workers the gateway waits for before the first statement "
         "starts them",
         LogicalType::UBIGINT,
         Value::UBIGINT(1));
  option("sirius_gateway_join_wait",
         "Seconds a statement waits for sirius_gateway_min_workers workers to "
         "register before it fails; 0 fails at once",
         LogicalType::UBIGINT,
         Value::UBIGINT(600));
  option("sirius_gateway_state_dir",
         "Directory where the gateway keeps its DDL log (ddl.sql) across its "
         "own restarts; empty keeps it in memory only",
         LogicalType::VARCHAR,
         Value(""));
  option("sirius_gateway_cancel_grace",
         "Seconds a cancelled statement may keep running on a worker before the "
         "gateway kills the worker and restarts every worker",
         LogicalType::UBIGINT,
         Value::UBIGINT(30));
  option("sirius_gateway_worker_boot_id_sql",
         "Query that names a registered worker's process; it changes when the "
         "worker restarts",
         LogicalType::VARCHAR,
         Value("SELECT boot_id FROM sirius_worker_info()"));
  option("sirius_gateway_worker_joined_sql",
         "Query that says whether a registered worker's process has joined a set "
         "of workers, so must restart to join another; empty restarts every time",
         LogicalType::VARCHAR,
         Value("SELECT joined FROM sirius_worker_info()"));
  option("sirius_gateway_worker_exit_sql",
         "Statement that ends a registered worker's process, for its launcher to "
         "start it again",
         LogicalType::VARCHAR,
         Value("CALL sirius_worker_exit()"));
  option("sirius_gateway_coordinator",
         "Run each statement through the query coordinator, which shares worker 0's plan "
         "of each read; false runs it as the gateway did without one",
         LogicalType::BOOLEAN,
         Value::BOOLEAN(true));
  option("sirius_gateway_worker_cancel_sql",
         "Statement that cancels query {query} on a worker, run on the worker's "
         "second session. auto is CALL sirius_worker_cancel({query}) for Sirius workers; "
         "empty, and auto for workers without Sirius, is quack_cancel on the first "
         "session, which has no number",
         LogicalType::VARCHAR,
         Value("auto"));
  option("sirius_gateway_worker_describe_sql",
         "Query that returns worker 0's description of its plan of the read {sql}, "
         "as one row with one BLOB; an empty BLOB says that the read has no plan to share. "
         "auto is SELECT description FROM sirius_worker_describe({sql}) for "
         "Sirius workers; empty, and auto for workers without Sirius, shares no plan",
         LogicalType::VARCHAR,
         Value("auto"));
  option("sirius_gateway_worker_use_plan_sql",
         "Statement that gives a worker the plan {description}, a BLOB, to follow for "
         "query {query}, run on the worker's second session. It returns the columns query "
         "and bytes: the query it keeps the plan for and the plan's size. Empty shares no plan",
         LogicalType::VARCHAR,
         Value("CALL sirius_worker_use_plan({query}, {description})"));
  option("sirius_gateway_read_retries",
         "Times a read runs again after it lost a worker; the workers restart first",
         LogicalType::UBIGINT,
         Value::UBIGINT(1));
  option("sirius_gateway_health_interval",
         "Seconds between the monitor's rounds of health calls on the workers' "
         "second sessions; 0 makes none",
         LogicalType::UBIGINT,
         Value::UBIGINT(5));
  option("sirius_gateway_worker_health_sql",
         "Query of a health call; a column named query is taken as the distributed "
         "query the worker runs",
         LogicalType::VARCHAR,
         Value("FROM sirius_worker_info()"));
  option("sirius_gateway_health_timeout",
         "Seconds without an answer to the health call after which a worker that runs no "
         "statement is lost. A worker whose port takes no connection is lost at once, and a "
         "worker that answers late during a statement is only reported. 0 only reports",
         LogicalType::UBIGINT,
         Value::UBIGINT(60));
  option("sirius_gateway_query_id_setting",
         "Setting that carries the query number to each worker; empty sends none",
         LogicalType::VARCHAR,
         Value("sirius_distributed_query_id"));
}

}  // namespace

void SiriusGatewayExtension::Load(ExtensionLoader& loader) { LoadInternal(loader); }
std::string SiriusGatewayExtension::Name() { return "sirius_gateway"; }
std::string SiriusGatewayExtension::Version() const { return ""; }

}  // namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(sirius_gateway, loader) { duckdb::LoadInternal(loader); }
}
