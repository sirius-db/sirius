/*
 * Copyright 2025, Sirius Contributors.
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

#include "duckdb/common/extra_operator_info.hpp"
#include "duckdb/execution/operator/scan/physical_table_scan.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/planner/table_filter.hpp"
#include "duckdb/storage/data_table.hpp"
#include "expression/ast/node.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_operator.hpp"

#include <memory>
#include <optional>

namespace sirius::op::scan {
class iceberg_ingestible_table_info;
class gpu_ingestible;
}  // namespace sirius::op::scan

namespace sirius::planner {
struct key_range_split;
struct scan_key_order;
struct scan_column_bounds;
}  // namespace sirius::planner

namespace sirius {
namespace transparent {
class read_view_registry;
}
namespace op {

class sirius_dynamic_filter_set;

enum scan_data_type {
  INT16,
  INT32,
  INT64,
  FLOAT32,
  FLOAT64,
  BOOLEAN,
  DATE,
  VARCHAR,
  DECIMAL32,
  DECIMAL64,
  SQLNULL
};

enum compare_type {
  EQUAL,
  NOTEQUAL,
  GREATERTHAN,
  GREATERTHANOREQUALTO,
  LESSTHAN,
  LESSTHANOREQUALTO,
  IS_NULL,
  IS_NOT_NULL
};

class sirius_physical_table_scan : public sirius_physical_operator {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::INSERTION_ORDER;
  }

  static constexpr const SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::TABLE_SCAN;

 public:
  //! Table scan that immediately projects out filter columns that are unused in the remainder of
  //! the query plan
  sirius_physical_table_scan(duckdb::vector<sirius::logical_type> types,
                             duckdb::BoundTableFunction function,
                             duckdb::unique_ptr<duckdb::FunctionData> bind_data,
                             duckdb::vector<sirius::logical_type> returned_types,
                             duckdb::vector<duckdb::ColumnIndex> column_ids,
                             duckdb::vector<std::size_t> projection_ids,
                             duckdb::vector<std::string> names,
                             duckdb::unique_ptr<duckdb::TableFilterSet> table_filters,
                             std::size_t estimated_cardinality,
                             duckdb::ExtraOperatorInfo extra_info,
                             duckdb::vector<duckdb::Value> parameters,
                             duckdb::virtual_column_map_t virtual_columns,
                             std::size_t projected_output_count,
                             duckdb::vector<duckdb::LogicalType> duckdb_types = {});

  ~sirius_physical_table_scan() override;

  std::unique_ptr<scan::iceberg_ingestible_table_info> prepared_iceberg_info;
  std::shared_ptr<scan::gpu_ingestible> prepared_ingestible;

  //! The table function
  duckdb::BoundTableFunction function;
  //! Exact DuckDB output types, including nested child metadata, for the scan contract.
  duckdb::vector<duckdb::LogicalType> duckdb_types;
  //! Bind data of the function
  duckdb::unique_ptr<duckdb::FunctionData> bind_data;
  //! The types of ALL columns that can be returned by the table function
  duckdb::vector<sirius::logical_type> returned_types;
  //! The column ids used within the table function
  duckdb::vector<duckdb::ColumnIndex> column_ids;
  //! The projected-out column ids
  duckdb::vector<std::size_t> projection_ids;
  /// Number of projected entries that belong to the scan output, before Sirius
  /// appends columns needed only by pushed-down filters.
  std::size_t projected_output_count = 0;
  //! The names of the columns
  duckdb::vector<std::string> names;
  //! The table filters
  duckdb::unique_ptr<duckdb::TableFilterSet> table_filters;
  //! Currently stores info related to filters pushed down into MultiFileLists and sample rate
  //! pushed down into the table scan
  duckdb::ExtraOperatorInfo extra_info;
  //! Parameters
  duckdb::vector<duckdb::Value> parameters;
  //! Named parameters of the table function
  duckdb::named_argument_map_t named_parameters;
  std::shared_ptr<sirius::op::sirius_dynamic_filter_set> sirius_dynamic_filters;
  //! Virtual columns
  duckdb::virtual_column_map_t virtual_columns;

  duckdb::PhysicalTableScan* physical_table_scan;

  duckdb::unique_ptr<duckdb::ColumnDataCollection> collection;

  uint64_t* column_size;

  uint64_t* mask_size;

  bool* already_cached;

  duckdb::vector<sirius::logical_type> scanned_types;

  duckdb::vector<std::size_t> scanned_ids;

  duckdb::unique_ptr<duckdb::TableFilterSet> fake_table_filters;

  //! Whether it's required to generate a separate row id column (e.g., in some select *)
  bool gen_row_id_column;

  //! Only used in optimized table scan
  bool exhausted = false;

  //! When true, execute() is a no-op passthrough. Set for parquet scan
  //! pipelines where filter and projection are handled in parquet_scan_task.
  bool passthrough = false;

  //! The composite filter expression from the table filter set, if any
  std::unique_ptr<sirius::ast::node> filter_expr;

  //! Persistent provenance: the physical sidecar `sirius_plan_get` installed on this scan came
  //! from a GPU-resident pinned entry, so serving pays no host-to-GPU upload. Stamped once at
  //! install time and never cleared, even when a later pass empties the sidecar — consumers (the
  //! planner's `apply_tier_narrowing_policy`) additionally check `has_physical_overrides()`.
  //! Host-tier-backed and never-sidecared scans leave it false.
  bool sidecar_from_gpu_tier_pin = false;

  //! The physical sidecar marks unpinned DuckDB-native columns the reader returns as
  //! DICTIONARY32. Like a GPU-tier pin's, such a carrier costs nothing to produce, so the tier
  //! narrowing policy decides which of them earn their keep; the reader is asked only for those
  //! that remain.
  bool sidecar_from_source_dictionaries = false;

  //! Whether the reader returns output column @p output_idx as a source DICTIONARY32 carrier.
  [[nodiscard]] bool carries_source_dictionary(std::size_t output_idx) const
  {
    return sidecar_from_source_dictionaries && has_physical_overrides() &&
           output_idx < get_physical_types().size() &&
           get_physical_types()[output_idx].id() == cudf::type_id::DICTIONARY32;
  }

  //! Candidate binding captured from the exact scan object lowered at S1.
  std::shared_ptr<sirius::op::scan::bound_read_view const> bound_view;
  std::vector<std::string> contract_file_paths;
  scan::leaf_set semantic_columns;
  uint64_t delete_preparation_time_us = 0;
  std::shared_ptr<sirius::transparent::read_view_registry> read_views;
  uint64_t scan_node_id                          = 0;
  duckdb::idx_t table_index                      = duckdb::DConstants::INVALID_INDEX;
  sirius::op::scan::scan_contract_id contract_id = 0;
  // Stamped while building the node so a pre-declined scan can receive a
  // registry record without resolving or capturing a candidate read view.
  std::optional<uint64_t> contract_window_id;
  uint64_t contract_finalize_generation = 0;
  bool host_export_available            = true;
  std::optional<scan::pre_decline> pre_declined;
  /// Distributed: this worker's share of the table by key range, which replaces its byte range.
  std::shared_ptr<sirius::planner::key_range_split const> key_range;
  /// The key column its batches are checked ascending on (enable_batch_properties).
  std::shared_ptr<sirius::planner::scan_key_order const> key_order;
  /// Bounds on its output columns from the files\' statistics (enable_batch_properties).
  std::shared_ptr<sirius::planner::scan_column_bounds const> column_bounds;
  std::optional<scan::iceberg_delete_inventory> delete_inventory;
  //! Set by the plan gate when an Iceberg scan reads a row-lineage column.
  std::optional<scan::bound_row_lineage> row_lineage;

  std::unique_ptr<operator_data> get_next_task_input_data() override;

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

 public:
  bool is_source() const override { return true; }
};

}  // namespace op
}  // namespace sirius
