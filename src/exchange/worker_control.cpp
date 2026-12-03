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
#include "sirius_context.hpp"

#include <duckdb/catalog/catalog.hpp>
#include <duckdb/main/connection_manager.hpp>
#include <duckdb/main/database.hpp>
#include <duckdb/parser/parsed_data/create_table_function_info.hpp>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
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

/// Interrupts the statement that a gateway numbered @p query, on whichever connection holds that
/// number now, and fails the distributed query of that number here and on every peer, so that no
/// worker waits for another. A number that no connection holds is left alone: its statement has
/// ended, and the next one has another number.
bool cancel_query(ClientContext& context, uint64_t query)
{
  bool cancelled = false;
  for (auto const& connection : ConnectionManager::Get(context).GetConnectionList()) {
    if (connection.get() == &context) { continue; }
    auto const state = get_sirius_connection_state(*connection);
    if (state && state->operator_overrides &&
        state->operator_overrides->distributed_query_id == query) {
      connection->Interrupt();
      cancelled = true;
    }
  }
  if (!cancelled) { return false; }
  // A statement that waits on the exchange does not see the interrupt.
  if (auto const sirius = context.registered_state->Get<SiriusContext>("sirius_state")) {
    if (auto* session = sirius->distributed()) {
      if (auto const service = session->service()) {
        service->abort(query, "cancelled by the gateway");
      }
    }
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
}

}  // namespace sirius::exchange
