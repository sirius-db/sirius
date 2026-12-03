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

#include "exchange/worker_control.hpp"

#include "exchange/distributed_session.hpp"
#include "exchange/exchange_service.hpp"
#include "log/logging.hpp"
#include "planner/distributed_plan.hpp"
#include "sirius_context.hpp"

#include <duckdb/catalog/catalog.hpp>
#include <duckdb/main/connection_manager.hpp>
#include <duckdb/main/database.hpp>
#include <duckdb/parser/parsed_data/create_table_function_info.hpp>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>

namespace sirius::exchange {
namespace {

using namespace duckdb;

/// Set once this process's exchange connects, or once it is set up as a gateway's only worker:
/// its peers are then fixed for its life.
std::atomic<bool> exchange_joined{false};

std::string const& boot_id()
{
  static std::string const id = [] {
    std::random_device device;
    std::string hex;
    for (int i = 0; i < 4; ++i) {
      char word[9];
      std::snprintf(word, sizeof(word), "%08x", static_cast<unsigned>(device()));
      hex += word;
    }
    return hex;
  }();
  return id;
}

/// Per execution, not per bind: a prepared statement binds once and runs many times.
struct one_row : GlobalTableFunctionState {
  bool done = false;
};

unique_ptr<GlobalTableFunctionState> one_row_init(ClientContext&, TableFunctionInitInput&)
{
  return make_uniq<one_row>();
}

unique_ptr<FunctionData> info_bind(ClientContext&,
                                   TableFunctionBindInput&,
                                   vector<LogicalType>& types,
                                   vector<Identifier>& names)
{
  types = {LogicalType::BIGINT, LogicalType::VARCHAR, LogicalType::BOOLEAN, LogicalType::UBIGINT};
  names = {"pid", "boot_id", "joined", "query"};
  return make_uniq<TableFunctionData>();
}

void info_scan(ClientContext& context, TableFunctionInput& input, DataChunk& output)
{
  auto& data = input.global_state->Cast<one_row>();
  if (data.done) { return; }
  // The distributed query this process runs now, for a gateway that watches its workers; NULL
  // while it runs none.
  std::optional<std::uint64_t> running;
  if (auto const sirius = context.registered_state->Get<SiriusContext>("sirius_state")) {
    if (auto const* session = sirius->distributed()) { running = session->running(); }
  }
  output.data[0].Append(Value::BIGINT(getpid()));
  output.data[1].Append(Value(boot_id()));
  output.data[2].Append(Value::BOOLEAN(exchange_joined.load()));
  output.data[3].Append(running ? Value::UBIGINT(*running) : Value(LogicalType::UBIGINT));
  output.CheckCardinality(1);
  data.done = true;
}

unique_ptr<FunctionData> exit_bind(ClientContext&,
                                   TableFunctionBindInput&,
                                   vector<LogicalType>& types,
                                   vector<Identifier>& names)
{
  // The function exists in every Sirius process. Only one that joined a set of workers has a
  // reason to restart, so no client can end a process that runs alone.
  if (!exchange_joined.load()) {
    throw InvalidInputException(
      "sirius_worker_exit: this process has not joined an exchange, so it does not restart");
  }
  types = {LogicalType::BIGINT, LogicalType::BOOLEAN};
  names = {"pid", "exiting"};
  return make_uniq<TableFunctionData>();
}

/// Ends the process once the reply has left. shutdown_exchange() frees the exchange's listener
/// port and shared-memory mirrors; static destructors are skipped, since other threads still run.
/// A watchdog ends the process anyway if the shutdown hangs.
void exit_soon(shared_ptr<SiriusContext> context)
{
  std::this_thread::sleep_for(std::chrono::milliseconds{300});
  std::thread([] {
    std::this_thread::sleep_for(std::chrono::seconds{30});
    _exit(1);
  }).detach();
  SIRIUS_LOG_INFO("sirius_worker_exit: shutting down for a restart");
  if (context && context->is_initialized()) {
    try {
      context->shutdown_exchange();
    } catch (...) {  // exiting anyway
    }
  }
  try {
    sirius::log::get_sink()->flush();
  } catch (...) {
  }
  _exit(0);
}

void exit_scan(ClientContext& context, TableFunctionInput& input, DataChunk& output)
{
  auto& data = input.global_state->Cast<one_row>();
  if (data.done) { return; }
  static std::atomic<bool> exiting{false};
  if (!exiting.exchange(true)) {
    std::thread(exit_soon, context.registered_state->Get<SiriusContext>("sirius_state")).detach();
  }
  output.data[0].Append(Value::BIGINT(getpid()));
  output.data[1].Append(Value::BOOLEAN(true));
  output.CheckCardinality(1);
  data.done = true;
}

struct cancel_data : TableFunctionData {
  uint64_t query = 0;
};

unique_ptr<FunctionData> cancel_bind(ClientContext&,
                                     TableFunctionBindInput& input,
                                     vector<LogicalType>& types,
                                     vector<Identifier>& names)
{
  if (input.inputs[0].IsNull() || input.inputs[0].GetValue<uint64_t>() == 0) {
    throw InvalidInputException("sirius_worker_cancel needs a query number, from 1");
  }
  auto data   = make_uniq<cancel_data>();
  data->query = input.inputs[0].GetValue<uint64_t>();
  types       = {LogicalType::UBIGINT, LogicalType::BOOLEAN};
  names       = {"query", "cancelled"};
  return std::move(data);
}

/// Interrupts the statement that runs under the gateway's number @p query now, and fails the
/// distributed query of that number here and on every peer, so that no worker waits for another.
/// The distributed session says which connection runs it (begin_statement, tie): one whose
/// setting is still the number of a statement that has ended runs nothing under it.
bool cancel_query(ClientContext& context, uint64_t query)
{
  auto const sirius   = context.registered_state->Get<SiriusContext>("sirius_state");
  auto* const session = sirius ? sirius->distributed() : nullptr;
  if (!session) { return false; }
  // Listed first: the session's lock never nests DuckDB's.
  auto const connections = ConnectionManager::Get(context).GetConnectionList();
  if (!session->interrupt(query, [&](std::uint64_t runner) {
        for (auto const& connection : connections) {
          if (connection.get() != &context && connection->GetConnectionId() == runner) {
            connection->Interrupt();
          }
        }
      })) {
    return false;
  }
  // A statement that waits on the exchange does not see the interrupt.
  if (auto const service = session->service()) {
    service->abort(query, "cancelled by the gateway");
  }
  return true;
}

void cancel_scan(ClientContext& context, TableFunctionInput& input, DataChunk& output)
{
  auto& data = input.global_state->Cast<one_row>();
  if (data.done) { return; }
  auto const query = input.bind_data->Cast<cancel_data>().query;
  output.data[0].Append(Value::UBIGINT(query));
  output.data[1].Append(Value::BOOLEAN(cancel_query(context, query)));
  output.CheckCardinality(1);
  data.done = true;
}

struct describe_data : TableFunctionData {
  std::string description;
};

/// sirius_worker_describe(sql): plans @p sql as this connection would for its workers, and
/// returns the decisions of the distributed plan as bytes. Nothing runs.
unique_ptr<FunctionData> describe_bind(ClientContext& context,
                                       TableFunctionBindInput& input,
                                       vector<LogicalType>& types,
                                       vector<Identifier>& names)
{
  if (input.inputs[0].IsNull()) {
    throw InvalidInputException("sirius_worker_describe needs a statement");
  }
  auto const sirius = context.registered_state->Get<SiriusContext>("sirius_state");
  if (!sirius) { throw InvalidInputException("sirius_worker_describe: Sirius is not loaded"); }
  auto data = make_uniq<describe_data>();
  // The number is for the read that follows: a describe leaves it unspent, as a SET does, also
  // when it fails and the workers plan the read themselves.
  auto const leave_number = [&] {
    if (auto* session = sirius->distributed()) {
      session->end_statement(context.GetConnectionId(), /*spent=*/false);
    }
  };
  try {
    data->description = sirius->describe_distributed_plan(context, input.inputs[0].ToString());
  } catch (...) {
    leave_number();
    throw;
  }
  leave_number();
  types = {LogicalType::BLOB};
  names = {"description"};
  return std::move(data);
}

void describe_scan(ClientContext&, TableFunctionInput& input, DataChunk& output)
{
  auto& data = input.global_state->Cast<one_row>();
  if (data.done) { return; }
  output.data[0].Append(Value::BLOB_RAW(input.bind_data->Cast<describe_data>().description));
  output.CheckCardinality(1);
  data.done = true;
}

struct explain_data : TableFunctionData {
  /// One row for each record of the description, with a value for each column.
  std::vector<vector<Value>> rows;
};

/// Per execution, as one_row: the next row to return.
struct explain_rows : GlobalTableFunctionState {
  idx_t next = 0;
};

unique_ptr<GlobalTableFunctionState> explain_init(ClientContext&, TableFunctionInitInput&)
{
  return make_uniq<explain_rows>();
}

/// cuDF's enumerators as text: a range exchange's keys are printed as the description holds them,
/// not as the ORDER BY that they came from.
char const* order_name(cudf::order order)
{
  return order == cudf::order::ASCENDING ? "ASCENDING" : "DESCENDING";
}

char const* order_name(cudf::null_order order)
{
  return order == cudf::null_order::AFTER ? "AFTER" : "BEFORE";
}

/// sirius_worker_explain(sql): the description that sirius_worker_describe makes of @p sql, as
/// rows: its exchanges, then its hash joins, its range-exchanged sorts and its scans, each kind in
/// the order of its records. A row holds what its record holds, and NULL in the columns of the
/// other kinds. Left out: the file paths, which change with the place of the files, the
/// fingerprint, the hash seed and the keys' cast types.
unique_ptr<FunctionData> explain_bind(ClientContext& context,
                                      TableFunctionBindInput& input,
                                      vector<LogicalType>& types,
                                      vector<Identifier>& names)
{
  if (input.inputs[0].IsNull()) {
    throw InvalidInputException("sirius_worker_explain needs a statement");
  }
  auto const sirius = context.registered_state->Get<SiriusContext>("sirius_state");
  if (!sirius) { throw InvalidInputException("sirius_worker_explain: Sirius is not loaded"); }
  auto const description =
    sirius::planner::decode(sirius->describe_distributed_plan(context, input.inputs[0].ToString()));
  using sirius::planner::plan_description;
  // Every row: which kind of record, and its place among the records of that kind.
  names = {"kind", "position"};
  types = {LogicalType::VARCHAR, LogicalType::UBIGINT};
  // An exchange.
  auto const exchange_columns = names.size();
  names.insert(names.end(),
               {"routing", "keys", "key_order", "null_keys_to_every_worker", "target", "ordered"});
  types.insert(types.end(),
               {LogicalType::VARCHAR,
                LogicalType::LIST(LogicalType::UBIGINT),
                LogicalType::LIST(LogicalType::VARCHAR),
                LogicalType::BOOLEAN,
                LogicalType::UBIGINT,
                LogicalType::BOOLEAN});
  // A hash join.
  auto const join_columns = names.size();
  names.insert(names.end(), {"broadcast", "filters", "bloom_keys", "filter_streams"});
  types.insert(
    types.end(),
    {LogicalType::BOOLEAN, LogicalType::VARCHAR, LogicalType::UBIGINT, LogicalType::UBIGINT});
  // A sort whose rows are range-exchanged.
  auto const sort_columns = names.size();
  names.insert(names.end(), {"sample_bytes"});
  types.insert(types.end(), {LogicalType::UBIGINT});
  // A scan.
  auto const scan_columns = names.size();
  names.insert(names.end(), {"files", "bytes"});
  types.insert(types.end(), {LogicalType::UBIGINT, LogicalType::UBIGINT});

  auto data = make_uniq<explain_data>();
  // A record's row: NULL in every column but the first two and those of its kind, which start at
  // column `first`.
  auto const add = [&](char const* kind, std::size_t position, std::size_t first, auto... values) {
    auto& row = data->rows.emplace_back();
    for (auto const& type : types) {
      row.emplace_back(type);
    }
    row[0] = Value(kind);
    row[1] = Value::UBIGINT(position);
    ((row[first++] = std::move(values)), ...);
  };
  for (std::size_t i = 0; i < description.exchanges.size(); ++i) {
    auto const& [spec, ordered] = description.exchanges[i];
    vector<Value> keys;
    for (auto const key : spec.key_columns) {
      keys.push_back(Value::UBIGINT(static_cast<uint64_t>(key)));
    }
    vector<Value> key_order;
    for (std::size_t k = 0; k < spec.column_order.size(); ++k) {
      key_order.emplace_back(std::string{order_name(spec.column_order[k])} + " " +
                             order_name(spec.null_precedence[k]));
    }
    add("exchange",
        i,
        exchange_columns,
        Value(sirius::op::exchange_spec::name(spec.routing)),
        Value::LIST(LogicalType::UBIGINT, std::move(keys)),
        Value::LIST(LogicalType::VARCHAR, std::move(key_order)),
        Value::BOOLEAN(spec.null_keys_to_every_worker),
        Value::UBIGINT(spec.target),
        Value::BOOLEAN(ordered));
  }
  for (std::size_t i = 0; i < description.joins.size(); ++i) {
    auto const& join = description.joins[i];
    add("join",
        i,
        join_columns,
        Value::BOOLEAN(join.broadcast),
        Value(plan_description::join::name(join.filters)),
        Value::UBIGINT(join.bloom_keys),
        Value::UBIGINT(join.filter_streams));
  }
  for (std::size_t i = 0; i < description.sorts.size(); ++i) {
    add("sort", i, sort_columns, Value::UBIGINT(description.sorts[i].sample_bytes));
  }
  for (std::size_t i = 0; i < description.scans.size(); ++i) {
    auto const& scan = description.scans[i];
    // Remote files have no sizes in the description.
    add("scan",
        i,
        scan_columns,
        Value::UBIGINT(scan.files.size()),
        scan.bytes.empty()
          ? Value(LogicalType::UBIGINT)
          : Value::UBIGINT(std::accumulate(scan.bytes.begin(), scan.bytes.end(), uint64_t{0})));
  }
  return std::move(data);
}

void explain_scan(ClientContext&, TableFunctionInput& input, DataChunk& output)
{
  auto& next       = input.global_state->Cast<explain_rows>().next;
  auto const& rows = input.bind_data->Cast<explain_data>().rows;
  if (next == rows.size()) { return; }
  idx_t count = 0;
  for (; next < rows.size() && count < STANDARD_VECTOR_SIZE; ++next, ++count) {
    for (idx_t column = 0; column < output.data.size(); ++column) {
      output.data[column].Append(rows[next][column]);
    }
  }
  output.CheckCardinality(count);
}

struct use_plan_data : TableFunctionData {
  uint64_t query = 0;
  std::string description;
};

/// sirius_worker_use_plan(K, description): keeps a description that another worker made for
/// distributed query K. This worker's planner then builds what it says.
unique_ptr<FunctionData> use_plan_bind(ClientContext&,
                                       TableFunctionBindInput& input,
                                       vector<LogicalType>& types,
                                       vector<Identifier>& names)
{
  if (input.inputs[0].IsNull() || input.inputs[0].GetValue<uint64_t>() == 0 ||
      input.inputs[1].IsNull()) {
    throw InvalidInputException(
      "sirius_worker_use_plan needs a query number, from 1, and a plan description");
  }
  auto data         = make_uniq<use_plan_data>();
  data->query       = input.inputs[0].GetValue<uint64_t>();
  data->description = StringValue::Get(input.inputs[1]);
  // Refused here, with the reason, and not when the query is planned.
  static_cast<void>(sirius::planner::decode(data->description));
  types = {LogicalType::UBIGINT, LogicalType::UBIGINT};
  names = {"query", "bytes"};
  return std::move(data);
}

void use_plan_scan(ClientContext& context, TableFunctionInput& input, DataChunk& output)
{
  auto& data = input.global_state->Cast<one_row>();
  if (data.done) { return; }
  auto const& plan    = input.bind_data->Cast<use_plan_data>();
  auto const sirius   = context.registered_state->Get<SiriusContext>("sirius_state");
  auto* const session = sirius ? sirius->distributed() : nullptr;
  if (!session) {
    throw InvalidInputException(
      "sirius_worker_use_plan: this process runs no distributed queries; no connection of it "
      "has set sirius_exchange_peers");
  }
  session->keep_plan(plan.query, plan.description);
  output.data[0].Append(Value::UBIGINT(plan.query));
  output.data[1].Append(Value::UBIGINT(plan.description.size()));
  output.CheckCardinality(1);
  data.done = true;
}

}  // namespace

void note_exchange_joined() noexcept { exchange_joined = true; }

void register_worker_control_functions(DatabaseInstance& instance)
{
  auto transaction = CatalogTransaction::GetSystemTransaction(instance);
  auto& catalog    = Catalog::GetSystemCatalog(instance);
  TableFunction info("sirius_worker_info", {}, info_scan, info_bind, one_row_init);
  CreateTableFunctionInfo info_info(info);
  catalog.CreateTableFunction(transaction, info_info);
  TableFunction exit("sirius_worker_exit", {}, exit_scan, exit_bind, one_row_init);
  CreateTableFunctionInfo exit_info(exit);
  catalog.CreateTableFunction(transaction, exit_info);
  TableFunction cancel(
    "sirius_worker_cancel", {LogicalType::UBIGINT}, cancel_scan, cancel_bind, one_row_init);
  CreateTableFunctionInfo cancel_info(cancel);
  catalog.CreateTableFunction(transaction, cancel_info);
  TableFunction describe(
    "sirius_worker_describe", {LogicalType::VARCHAR}, describe_scan, describe_bind, one_row_init);
  CreateTableFunctionInfo describe_info(describe);
  catalog.CreateTableFunction(transaction, describe_info);
  TableFunction explain(
    "sirius_worker_explain", {LogicalType::VARCHAR}, explain_scan, explain_bind, explain_init);
  CreateTableFunctionInfo explain_info(explain);
  catalog.CreateTableFunction(transaction, explain_info);
  TableFunction use_plan("sirius_worker_use_plan",
                         {LogicalType::UBIGINT, LogicalType::BLOB},
                         use_plan_scan,
                         use_plan_bind,
                         one_row_init);
  CreateTableFunctionInfo use_plan_info(use_plan);
  catalog.CreateTableFunction(transaction, use_plan_info);
}

}  // namespace sirius::exchange
