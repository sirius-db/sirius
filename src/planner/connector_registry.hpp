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

#include "op/scan/table_scan/bound_read_view.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "transparent/plan_source_policy.hpp"

#include <duckdb/function/table_function.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace duckdb {
class DatabaseInstance;
class LogicalGet;
class QueryResult;
class PhysicalTableScan;
}  // namespace duckdb
namespace sirius {
struct operator_params;
namespace op {
class sirius_physical_operator;
class sirius_physical_table_scan;
namespace scan {
enum class dynamic_filter_apply_mode;
class gpu_ingestible;
class parquet_ingestible_table_info;
}  // namespace scan
}  // namespace op
}  // namespace sirius
namespace sirius::ducklake {
struct provider_api;
}

namespace sirius::planner {
std::shared_ptr<const ducklake::provider_api> registered_ducklake_provider(
  duckdb::DatabaseInstance& db);

struct scan_contract_provenance;
using scan_lowering =
  duckdb::unique_ptr<op::sirius_physical_operator> (*)(op::sirius_physical_table_scan&,
                                                       operator_params const&,
                                                       duckdb::ClientContext&,
                                                       op::scan::dynamic_filter_apply_mode);

struct provider_profile {
  std::string name;
  std::string pin;
  std::string isolation_rule_id;
};

struct connector {
  std::string function_name;
  op::scan::source_kind kind;
  std::string registry_profile;
  bool (*bind_data_matches)(duckdb::FunctionData const*);
  scan_lowering lower;
  op::scan::dynamic_filter_apply_mode filter_mode;
  transparent::byte_source_class byte_source;
  bool permits_cpu_replay;
  bool selector_outside_bind_data;
  op::scan::pre_capture_result (*decline_reason)(duckdb::LogicalGet&,
                                                 duckdb::ClientContext&,
                                                 scan_contract_provenance&);
  std::optional<provider_profile> provider;
  op::scan::certification_result (*certify)(op::scan::bound_table_scan const&,
                                            op::sirius_physical_table_scan const&,
                                            duckdb::ClientContext&,
                                            scan_contract_provenance&) = nullptr;
  // Without this hook, lookup accepts a candidate only when its `function_info` matches the
  // registered function's: both absent, or multi-file info with the same settings. With the
  // hook, lookup leaves `function_info` to it, and calls it after the candidate's callbacks
  // have matched the registered function's, so the hook may call them.
  //
  // What a hook returning true guarantees, and all it guarantees:
  //   - the `function_info` is one this connector's provider attaches, by its type;
  //   - it sits on a binding of the kind the provider attaches it to.
  // It does NOT guarantee that the info describes the bound table: DuckDB passes it as an
  // opaque `TableFunctionInfo`, and its content is private to the provider.
  //
  // A connector with this hook must therefore take nothing from `function_info`. The table,
  // its snapshot and its files come from the bind data, through the verified callbacks, and
  // the bind data stays authoritative whatever info is attached. Verifying only the nested
  // Parquet wrapper is insufficient.
  bool (*verify_binding)(duckdb::BaseTableFunction const&,
                         duckdb::FunctionData const*,
                         duckdb::ClientContext&) = nullptr;
  // Original semantic binding only: no SQL rebind, inventory discovery or reader
  // state consumption. May also run for a pre-declined scan to retain correspondence.
  op::scan::bound_read_view (*capture)(duckdb::BoundTableFunction const&,
                                       duckdb::FunctionData const*,
                                       duckdb::ClientContext&) = nullptr;
  // Contribute to the single statement admission before lowering any scan.
  std::optional<scan_manager::preparation_request> (*prepare)(op::sirius_physical_table_scan&,
                                                              operator_params const&,
                                                              duckdb::ClientContext&) = nullptr;
  // Inspect the original bound dependency inventory for CPU replay policy.
  // Unlike capture, this may discover metadata, but must not open external
  // data/delete files or rebind SQL. Exceptions make policy discovery incomplete.
  transparent::scan_source_policy (*source_policy)(duckdb::BoundTableFunction const&,
                                                   duckdb::FunctionData const*,
                                                   duckdb::ClientContext&) = nullptr;
};

enum class lookup_decline : uint8_t {
  none,
  unknown_function,
  bind_data_mismatch,
  catalog_entry_missing,
  no_trusted_reference,
  callback_mismatch
};
struct lookup_outcome {
  connector const* entry = nullptr;
  lookup_decline decline = lookup_decline::none;
};
lookup_outcome lookup_connector_classified(duckdb::LogicalGet const&, duckdb::ClientContext&);
connector const* lookup_connector(duckdb::LogicalGet const&, duckdb::ClientContext&);
connector const* lookup_connector(duckdb::PhysicalTableScan const&, duckdb::ClientContext&);
connector const* lookup_connector(duckdb::TableFunction const&,
                                  duckdb::FunctionData const*,
                                  duckdb::ClientContext&);
connector const* lookup_source_policy_connector(duckdb::BoundTableFunction const& function,
                                                duckdb::FunctionData const* bind,
                                                duckdb::ClientContext& context);
connector const* lookup_connector(duckdb::BoundTableFunction const&,
                                  duckdb::FunctionData const*,
                                  duckdb::ClientContext&);
//! Whether an Iceberg bind exposes a complete table schema with integer field IDs.
bool iceberg_flat_mapping_supported(duckdb::FunctionData const* bind_data);
bool iceberg_table_schema_has_field_ids(duckdb::FunctionData const* bind_data);
std::span<connector const> registered_connectors();

#ifdef SIRIUS_TEST_CONNECTOR_OVERRIDES
namespace testing {
// Test builds only. Replaces the policy and hook fields of existing trusted registry entries for
// one database instance. Lookup uses the override's bind-data matcher to decide whether the
// binding is accepted, and its optional verify_binding check. Lookup still checks the registered
// function's trusted references and catalog registration.
// A matching override is authoritative: its
// decline never falls through to the original entry. Install the scope before any binding,
// policy or capture lookup and keep it alive until every prepared statement, callback and
// execution that may observe it has drained. The database must outlive the scope.
// One scope per database instance at a time.
class scoped_connector_overrides {
 public:
  scoped_connector_overrides(duckdb::DatabaseInstance const& db, std::vector<connector> overrides);
  ~scoped_connector_overrides();
  scoped_connector_overrides(scoped_connector_overrides const&)            = delete;
  scoped_connector_overrides& operator=(scoped_connector_overrides const&) = delete;

 private:
  duckdb::DatabaseInstance const* db_;
};
// A test that calls this probe fails to link if the guarded registry variant is missing.
bool connector_overrides_linked();
// Private Parquet queries issued by the planner on this thread.
inline thread_local std::size_t host_parquet_queries = 0;
}  // namespace testing
#endif

// Register at Sirius load; bootstrap Iceberg trust during extension loading, never in lookup.
void register_scan_source_callbacks(duckdb::DatabaseInstance&);

// Assemble an already prepared materializer using the shared dynamic-filter path.
duckdb::unique_ptr<op::sirius_physical_operator> lower_prepared_scan(
  std::shared_ptr<op::scan::gpu_ingestible>,
  op::sirius_physical_table_scan const&,
  operator_params const&,
  duckdb::ClientContext&,
  op::scan::dynamic_filter_apply_mode);

// These wrappers keep the existing format builders and admission gates at their original sites.
duckdb::unique_ptr<op::sirius_physical_operator> lower_native_scan(
  op::sirius_physical_table_scan&,
  operator_params const&,
  duckdb::ClientContext&,
  op::scan::dynamic_filter_apply_mode);
duckdb::unique_ptr<op::sirius_physical_operator> lower_parquet_scan(
  op::sirius_physical_table_scan&,
  operator_params const&,
  duckdb::ClientContext&,
  op::scan::dynamic_filter_apply_mode);
duckdb::unique_ptr<op::sirius_physical_operator> lower_iceberg_scan(
  op::sirius_physical_table_scan&,
  operator_params const&,
  duckdb::ClientContext&,
  op::scan::dynamic_filter_apply_mode);
/// Lowers the marker of a declared scan. A request without files becomes a typed empty source.
duckdb::unique_ptr<op::sirius_physical_operator> lower_lake_scan(
  op::sirius_physical_table_scan&,
  operator_params const&,
  duckdb::ClientContext&,
  op::scan::dynamic_filter_apply_mode);
op::scan::pre_capture_result registered_iceberg_decline_reason(duckdb::LogicalGet&,
                                                               duckdb::ClientContext&,
                                                               scan_contract_provenance&);
/// Reads every equality-delete key of @p plan into the scan without changing its output.
void widen_scan_for_equality_keys(op::scan::parquet_ingestible_table_info& info,
                                  op::scan::iceberg_equality_plan const& plan);
/// Verify the nested multi-file wrapper against this host's Parquet implementation.
/// Does not verify the outer provider's function_info or binding identity.
bool verified_parquet_interface(duckdb::FunctionData const*, duckdb::ClientContext&);

/// Whether a verified Parquet reader uses the default options of the private reader and pins.
/// Pass the single-file bind data that set the schema or belong to the initial reader.
bool has_default_parquet_reader_options(duckdb::FunctionData const& bind_data);

/// Runs @p sql with @p files bound as a VARCHAR[] parameter in a private DuckDB that holds only
/// the host's Parquet reader: no Sirius, no user catalog, one thread. It is created on first use
/// and shared by the process. Nullptr when the host has no Parquet reader or the query fails.
duckdb::unique_ptr<duckdb::QueryResult> query_host_parquet(duckdb::DatabaseInstance&,
                                                           std::string const& sql,
                                                           duckdb::Value const& files);

}  // namespace sirius::planner
