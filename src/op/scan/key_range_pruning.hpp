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

// Skipping Parquet row groups with the key range of a join's dynamic filter.
//
// A membership filter built from a whole build side carries the smallest and largest key
// (`dynamic_filter_key_range`). A row group whose footer statistics put every value of the probe
// column outside that range holds no row the filter keeps, so the scan leaves it out of the read:
// its bytes are neither fetched nor decoded. Host-only; nothing here touches the GPU.

#include "helper/logical_type.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "op/scan/scan_plan.hpp"

#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>

#include <span>
#include <string>
#include <vector>

namespace sirius::op::scan {

/// One column of a scan that a published key range restricts.
struct key_range_column {
  std::string name;    ///< Parquet column name
  cudf::type_id type;  ///< cuDF type the scan decodes the column to
  sirius::op::dynamic_filter_key_range range;
};

/**
 * @brief The key ranges of @p filters that restrict a data column of @p plan
 *
 * One entry per filter that carries a range, does not keep NULL probe rows, and targets a column
 * the reader produces (hive partitions and virtual columns have no footer statistics). Two filters
 * on one column give two entries; a row group must pass both.
 *
 * @param returned_types The scan's DuckDB schema, indexed by `scan_plan::data_column::primary_idx`
 */
[[nodiscard]] std::vector<key_range_column> key_range_columns(
  sirius::op::dynamic_filter_snapshot const& filters,
  scan_plan const& plan,
  std::span<sirius::logical_type const> returned_types);

/**
 * @brief The row groups of @p row_groups that may hold a value inside every range of @p columns
 *
 * A row group is dropped only when its footer proves it: the column is a top-level signed INT32 or
 * INT64 leaf (plain integers or DATE) that decodes to the type the scan reads it as, both bounds
 * are present, and they lie wholly below or above the range. Anything else keeps the row group: a
 * missing or malformed statistic, another physical or logical type, a nested or repeated column, a
 * file whose column type differs from the scan's.
 *
 * @return The kept row groups, in the order given
 */
[[nodiscard]] std::vector<cudf::size_type> row_groups_within_key_ranges(
  cudf::io::parquet::FileMetaData const& metadata,
  std::span<cudf::size_type const> row_groups,
  std::span<key_range_column const> columns);

}  // namespace sirius::op::scan
