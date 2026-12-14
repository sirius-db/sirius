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

#pragma once

#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/table_scan/bound_read_view.hpp"
#include "op/scan/table_scan/scan_contract.hpp"

#include <duckdb/function/table_function.hpp>

#include <memory>
#include <string_view>

namespace duckdb {
class DatabaseInstance;
}  // namespace duckdb

namespace sirius::op {
class sirius_physical_table_scan;
}  // namespace sirius::op

namespace sirius::planner {

struct scan_contract_provenance;

/// The table function `sirius_lake_scan(BIGINT)`: its argument names a declared scan.
inline constexpr std::string_view k_lake_scan_function = "sirius_lake_scan";

/// The declaration a statement bound. It stays the statement's when the generation is retired.
struct lake_scan_bind_data : public duckdb::FunctionData {
  /// Null only in a value that no bind produced.
  std::shared_ptr<op::scan::lake::bound_declaration const> declaration;

  duckdb::unique_ptr<duckdb::FunctionData> Copy() const override;
  bool Equals(duckdb::FunctionData const& other) const override;
};

/// The marker's definition. The connector registry compares a planned scan's callbacks with it.
[[nodiscard]] duckdb::TableFunction make_lake_scan_function();

/// Registers the marker in the system catalog. Idempotent.
void register_lake_scan_function(duckdb::DatabaseInstance& instance);

/// The read view of a bound declaration. Its provider key is the request's canonical identity.
[[nodiscard]] op::scan::bound_read_view capture_lake_scan(duckdb::BoundTableFunction const&,
                                                          duckdb::FunctionData const* bind_data,
                                                          duckdb::ClientContext&);

[[nodiscard]] op::scan::materializer_kind lake_scan_materializer(
  duckdb::FunctionData const* bind_data);

/// Supported, with the footer, the physical profile and the declared schema checked per file.
[[nodiscard]] op::scan::certification_result certify_lake_scan(
  op::scan::bound_table_scan const&,
  op::sirius_physical_table_scan const&,
  duckdb::ClientContext&,
  scan_contract_provenance&);

}  // namespace sirius::planner
