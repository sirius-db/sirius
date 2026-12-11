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

#include "helper/logical_type.hpp"
#include "op/scan/scan_admission_hint.hpp"
#include "op/scan/table_scan/scan_contract.hpp"

#include <cudf/types.hpp>

#include <duckdb/common/types.hpp>
#include <duckdb/common/unique_ptr.hpp>
#include <duckdb/common/vector.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace duckdb {
class SiriusContext;
}  // namespace duckdb

namespace sirius {
struct operator_params;
}  // namespace sirius

namespace sirius::op {
class sirius_dynamic_filter_set;
class sirius_physical_operator;
namespace scan {
enum class dynamic_filter_apply_mode;
class parquet_ingestible_table_info;
}  // namespace scan
}  // namespace sirius::op

namespace sirius::planner {
struct key_range_split;
struct scan_key_order;
struct scan_column_bounds;
}  // namespace sirius::planner

namespace sirius::transparent {
class read_view_registry;
}  // namespace sirius::transparent

namespace sirius::planner {

/**
 * @brief What a GPU scan leaf takes from the plan it is built for, as owned values
 *
 * A SQL scan fills it from its table scan. Nothing in it refers back to the table scan or to a
 * connection.
 */
struct gpu_scan_leaf_spec {
  duckdb::vector<sirius::logical_type> types;
  /// The DuckDB types of @ref types as bound: a typed empty source keeps the nested child
  /// metadata the flat Sirius types omit.
  duckdb::vector<duckdb::LogicalType> duckdb_types;
  duckdb::idx_t estimated_cardinality    = 0;
  op::scan::scan_contract_id contract_id = 0;
  std::shared_ptr<transparent::read_view_registry> read_views;
  /// The scan's dynamic-filter channel, whether or not it has producers yet.
  std::shared_ptr<op::sirius_dynamic_filter_set> dynamic_filters;
  std::optional<std::vector<cudf::data_type>> physical_types;
  std::optional<op::scan::scan_admission_hint> admission_hint;
  std::shared_ptr<key_range_split const> key_range;
  std::shared_ptr<scan_key_order const> key_order;
  std::shared_ptr<scan_column_bounds const> column_bounds;
  bool host_export_available = true;
};

/// Builds the GPU scan leaf of a Parquet description whose contract is registered in
/// @p spec's registry. Returns a typed empty source when the file selection is empty.
duckdb::unique_ptr<op::sirius_physical_operator> assemble_parquet_scan_leaf(
  std::unique_ptr<op::scan::parquet_ingestible_table_info> info,
  gpu_scan_leaf_spec const& spec,
  operator_params const& op_params,
  op::scan::dynamic_filter_apply_mode mode,
  duckdb::SiriusContext* sirius_ctx);

}  // namespace sirius::planner
