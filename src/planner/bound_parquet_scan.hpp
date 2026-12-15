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
#include "planner/sirius_physical_plan_generator.hpp"

#include <duckdb/common/unique_ptr.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
class SiriusContext;
}  // namespace duckdb

namespace sirius::planner {

struct bound_parquet_column {
  std::string name;  ///< Top-level column name in the files.
  sirius::logical_type type;
  bool nullable = true;  ///< Required columns must be REQUIRED in the footer.
};

struct bound_parquet_file {
  std::string path;  ///< Absolute local path.
  /// Byte ranges `(start, length)`; empty reads the whole file. A row group belongs to the range
  /// its start offset falls in. A range that ends past the end of the file fails the scan when
  /// the file is opened.
  std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
};

/**
 * @brief A Parquet scan described by its caller instead of bound by DuckDB
 *
 * The declaration is authoritative: every file is checked against all of @ref columns when it is
 * opened, and a file that contradicts it fails the scan.
 */
struct bound_parquet_scan {
  std::vector<bound_parquet_file> files;
  std::vector<bound_parquet_column> columns;  ///< The read schema, in declared order.
  std::vector<std::size_t> output;            ///< Positions in @ref columns, in output order.
};

/// Check the description's columns, output positions, paths and ranges without file I/O.
/// Throws invalid_input_exception for malformed descriptions and not_implemented_exception
/// for unsupported types or paths. No scan registry or planning provenance is needed.
void validate_bound_parquet_scan(bound_parquet_scan const& scan);

/// What the plan under construction lends to its scans.
struct bound_scan_planning {
  /// The plan's one registry: every scan and stream source of a plan shares it.
  std::shared_ptr<transparent::read_view_registry> read_views;
  std::uint64_t scan_node_id = 0;  ///< Unique in @ref read_views.
  scan_contract_provenance provenance;
};

/**
 * @brief Builds the GPU scan of a bound Parquet description
 *
 * Opens no file. Registers the scan's contract in @p planning's registry and returns the scan
 * operator, or a typed empty source without a contract when the description has no file.
 * @p runtime may be null; it must otherwise outlive the operator.
 *
 * @throws sirius::invalid_input_exception for a malformed description or invalid provenance
 * @throws sirius::not_implemented_exception for a column type or a path this scan does not read
 */
duckdb::unique_ptr<op::sirius_physical_operator> make_bound_parquet_scan(
  bound_parquet_scan description,
  bound_scan_planning const& planning,
  operator_params const& params,
  duckdb::SiriusContext* runtime);

}  // namespace sirius::planner
