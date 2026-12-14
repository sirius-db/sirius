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

#include "planner/lake_scan_source.hpp"

#include "helper/type_conversions.hpp"

#include <duckdb/catalog/catalog.hpp>
#include <duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp>  // IWYU pragma: keep
#include <duckdb/common/exception.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/parser/parsed_data/create_table_function_info.hpp>
#include <duckdb/planner/binder.hpp>

#include <optional>
#include <stdexcept>
#include <string>

namespace sirius::planner {

namespace {

namespace lake = op::scan::lake;

constexpr char const* k_lake_scan_profile = "sirius.lake_scan.v1";

duckdb::unique_ptr<duckdb::FunctionData> lake_scan_bind(
  duckdb::ClientContext& context,
  duckdb::TableFunctionBindInput& input,
  duckdb::vector<duckdb::LogicalType>& return_types,
  duckdb::vector<duckdb::Identifier>& names)
{
  std::optional<std::int64_t> scan_id;
  if (input.inputs.size() == 1 && !input.inputs[0].IsNull())
    scan_id = input.inputs[0].GetValue<std::int64_t>();
  // A prepared statement is bound again each time it runs and would then need its declaration
  // to be live still. DuckDB does not bind every handle when it is prepared: a batch of several
  // statements is bound, as ordinary statements, when it runs; a statement whose id is a
  // parameter is bound here, for PREPARE, when it is executed, and is refused then.
  if (input.binder && input.binder->GetBindingMode() == duckdb::BindingMode::PREPARE) {
    lake::refuse_bind(context,
                      lake::reason::lake_prepared_statement,
                      "a statement that reads a declared scan cannot be prepared");
  }
  auto data         = duckdb::make_uniq<lake_scan_bind_data>();
  data->declaration = lake::bind_declared_scan(context, scan_id);
  lake::observe_statement(context, data->declaration->observer);
  names.clear();
  return_types.clear();
  for (auto const& column : data->declaration->entry.value->columns()) {
    names.emplace_back(column.name);
    return_types.push_back(sirius::to_duckdb(column.type));
  }
  return data;
}

/// A declared scan has no CPU implementation: its files were never bound by DuckDB.
void lake_scan_cpu_body(duckdb::ClientContext& context,
                        duckdb::TableFunctionInput& input,
                        duckdb::DataChunk&)
{
  auto const* bind = dynamic_cast<lake_scan_bind_data const*>(input.bind_data.get());
  if (bind && bind->declaration && bind->declaration->observer) {
    ++bind->declaration->observer->cpu_attempts;
    lake::observe_statement(context, bind->declaration->observer);
  }
  lake::statement_report_of(context)->note(lake::reason::lake_executor, lake::phase::execution);
  throw duckdb::InvalidInputException(
    "sirius_lake_scan cannot be executed by DuckDB: a declared scan runs on the GPU only");
}

}  // namespace

duckdb::unique_ptr<duckdb::FunctionData> lake_scan_bind_data::Copy() const
{
  auto copy         = duckdb::make_uniq<lake_scan_bind_data>();
  copy->declaration = declaration;
  return copy;
}

bool lake_scan_bind_data::Equals(duckdb::FunctionData const& other_p) const
{
  return declaration == other_p.Cast<lake_scan_bind_data>().declaration;
}

duckdb::TableFunction make_lake_scan_function()
{
  duckdb::TableFunction function(
    k_lake_scan_function.data(), {duckdb::LogicalType::BIGINT}, lake_scan_cpu_body, lake_scan_bind);
  function.projection_pushdown = true;
  return function;
}

void register_lake_scan_function(duckdb::DatabaseInstance& instance)
{
  auto transaction = duckdb::CatalogTransaction::GetSystemTransaction(instance);
  auto& catalog    = duckdb::Catalog::GetSystemCatalog(instance);
  duckdb::CreateTableFunctionInfo info(make_lake_scan_function());
  info.on_conflict = duckdb::OnCreateConflict::IGNORE_ON_CONFLICT;
  catalog.CreateTableFunction(transaction, info);
}

op::scan::bound_read_view capture_lake_scan(duckdb::BoundTableFunction const&,
                                            duckdb::FunctionData const* bind_data,
                                            duckdb::ClientContext& context)
{
  using namespace op::scan;
  auto const* bind = dynamic_cast<lake_scan_bind_data const*>(bind_data);
  if (!bind || !bind->declaration) throw std::runtime_error("lake scan has no bound declaration");
  // The bind may have run before this statement began; planning is part of the statement.
  lake::observe_statement(context, bind->declaration->observer);
  auto const& request = *bind->declaration->entry.value;
  bound_read_identity identity;
  identity.source = {
    std::string(k_lake_scan_function), source_kind::lake_scan, k_lake_scan_profile};
  for (auto const& column : request.columns()) {
    identity.bound_names.push_back(column.name);
    identity.bound_types.push_back(sirius::to_duckdb(column.type));
  }
  auto const bytes = lake::canonical_identity(request);
  identity.data_view =
    provider_read_identity{std::string(reinterpret_cast<char const*>(bytes.data()), bytes.size())};
  bound_read_view view;
  view.replay_policy              = {std::string(k_lake_scan_function),
                                     transparent::byte_source_class::declared_scan,
                                     false,
                                     "a declared scan has no CPU replay"};
  view.identity                   = make_bound_read_identity(std::move(identity), {});
  view.metrics.canonical_capacity = view.identity->fingerprint.canonical.capacity() + 1;
  return view;
}

op::scan::materializer_kind lake_scan_materializer(duckdb::FunctionData const* bind_data)
{
  auto const* bind = dynamic_cast<lake_scan_bind_data const*>(bind_data);
  if (bind && bind->declaration &&
      bind->declaration->entry.value->header().profile == lake::profile::iceberg)
    return op::scan::materializer_kind::iceberg;
  return op::scan::materializer_kind::parquet;
}

op::scan::certification_result certify_lake_scan(op::scan::bound_table_scan const&,
                                                 op::sirius_physical_table_scan const&,
                                                 duckdb::ClientContext&,
                                                 scan_contract_provenance&)
{
  using namespace op::scan;
  certification_result result;
  result.verdict      = eligibility_verdict::supported;
  result.later_checks = check_bit(later_check::footer_per_file) |
                        check_bit(later_check::profile_per_file) |
                        check_bit(later_check::schema_per_file);
  return result;
}

}  // namespace sirius::planner
