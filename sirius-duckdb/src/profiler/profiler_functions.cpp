// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "profiler_functions.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/parser/parsed_data/create_table_function_info.hpp"

// Forward-declare CUDA profiler API functions (linked via libcudart).
extern "C" int cudaProfilerStart();
extern "C" int cudaProfilerStop();

namespace sirius_duckdb {

namespace {

duckdb::unique_ptr<duckdb::FunctionData> ProfilerBind(
  duckdb::ClientContext&,
  duckdb::TableFunctionBindInput&,
  duckdb::vector<duckdb::LogicalType>& return_types,
  duckdb::vector<duckdb::Identifier>& names)
{
  return_types.push_back(duckdb::LogicalType::BOOLEAN);
  names.push_back("ok");
  return nullptr;
}

struct ProfilerFunctionData : public duckdb::GlobalTableFunctionState {
  bool finished = false;
};

duckdb::unique_ptr<duckdb::GlobalTableFunctionState> ProfilerInit(duckdb::ClientContext&,
                                                                  duckdb::TableFunctionInitInput&)
{
  return duckdb::make_uniq<ProfilerFunctionData>();
}

void ProfilerStartFunction(duckdb::ClientContext&,
                           duckdb::TableFunctionInput& data_p,
                           duckdb::DataChunk& output)
{
  auto& data = data_p.global_state->Cast<ProfilerFunctionData>();
  if (data.finished) return;
  cudaProfilerStart();
  output.data[0].Append(duckdb::Value::BOOLEAN(true));
  output.CheckCardinality(1);
  data.finished = true;
}

void ProfilerStopFunction(duckdb::ClientContext&,
                          duckdb::TableFunctionInput& data_p,
                          duckdb::DataChunk& output)
{
  auto& data = data_p.global_state->Cast<ProfilerFunctionData>();
  if (data.finished) return;
  cudaProfilerStop();
  output.data[0].Append(duckdb::Value::BOOLEAN(true));
  output.CheckCardinality(1);
  data.finished = true;
}

}  // namespace

void register_profiler_functions(duckdb::Catalog& catalog, duckdb::CatalogTransaction& transaction)
{
  // Profiler control functions for nsys --capture-range=cudaProfilerApi
  duckdb::TableFunction profiler_start(
    "profiler_start", {}, ProfilerStartFunction, ProfilerBind, ProfilerInit);
  duckdb::CreateTableFunctionInfo profiler_start_info(profiler_start);
  catalog.CreateTableFunction(transaction, profiler_start_info);

  duckdb::TableFunction profiler_stop(
    "profiler_stop", {}, ProfilerStopFunction, ProfilerBind, ProfilerInit);
  duckdb::CreateTableFunctionInfo profiler_stop_info(profiler_stop);
  catalog.CreateTableFunction(transaction, profiler_stop_info);
}

}  // namespace sirius_duckdb
