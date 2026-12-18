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

#include <duckdb/common/typedefs.hpp>

#include <cstddef>
#include <vector>

namespace duckdb {
class ClientContext;
class LogicalGet;
}  // namespace duckdb

namespace sirius::planner {

/// The output positions of the scan @p get that are each proven to hold no value twice and no
/// NULL: a column the pinned copy of a Parquet scan's files proved distinct at pin time, which
/// counts only with pin_table_prove_unique_keys, or a native table's single-column PRIMARY KEY.
/// Empty when nothing is proven. A filter or a projection above the scan keeps the fact: a subset
/// of distinct values is distinct.
std::vector<std::size_t> proven_unique_scan_outputs(duckdb::ClientContext& context,
                                                    duckdb::LogicalGet& get);

/// The positions among @p outputs of the scan @p get that hold no value twice and no NULL in its
/// files, read now through the host's Parquet reader: the same fact as a pin's, proven by reading
/// the column. Only a plain Parquet scan of at most @p max_rows rows, which its footers count, is
/// read. A covering pin can serve older rows, so the current files prove nothing for that scan.
/// Empty when nothing is proven or the files cannot be read.
std::vector<duckdb::idx_t> read_unique_scan_outputs(duckdb::ClientContext& context,
                                                    duckdb::LogicalGet& get,
                                                    std::vector<duckdb::idx_t> const& outputs,
                                                    duckdb::idx_t max_rows);

}  // namespace sirius::planner
