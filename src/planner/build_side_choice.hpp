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

#include <duckdb/main/client_context.hpp>
#include <duckdb/planner/logical_operator.hpp>

#include <cstdint>
#include <vector>

namespace sirius::planner {

/// Gives a build that is too large to hold to the other side of its join, for two kinds of join
/// whose build side DuckDB picks from an estimate that is far off.
///
/// Inner joins: the filtered side becomes the build when the unfiltered side is the larger one.
///
/// DuckDB chooses the build side by estimated bytes, and its row estimate for a filter it cannot
/// rate is a fifth of the table. TPC-H q9 at SF100000 then builds its last join on all of orders
/// (150 billion rows, held until the lineitem side arrives) and probes with the 33 billion rows
/// that survive the part filter. Swapped, orders is scanned once, behind the join's Bloom filter.
///
/// A join is swapped only when its build has no filter at all, its probe has one, and the
/// build's estimated rows times the bytes of the columns it returns reach @p min_build_bytes.
/// The build is the side a join holds whole until its probe arrives, and it runs to its end
/// before the probe side starts, so a build that fits in GPU memory keeps the side DuckDB chose.
///
/// The two sides' sizes are not compared: DuckDB's estimate for the filtered side is too high
/// (7 times for q9 at SF100000).
///
/// RIGHT_ANTI joins, built on the rows they keep: the other side becomes the build (ANTI) when the
/// kept side is a Parquet scan joined with a second table under an equality filter and the range of
/// the scan's join key, from its footers (transparent::parquet_scan_value_span), puts it above @p
/// min_build_bytes and above the other side, which must be a scan without a filter. DuckDB spreads
/// the second table's keys over that table's whole range. TPC-DS q78 at SF100000 keeps one year of
/// store_sales, estimated from 200 years of date_dim at 1.7 billion rows: about 55 billion rows,
/// more than the 29 billion of store_returns. The new estimate is too high when the second table's
/// keys lie outside the scan's range; the join then builds on a side that is larger than the kept
/// one.
///
/// @return The zero-based positions of the swapped comparison joins, in postorder of the
/// original tree. Distributed workers compare these even when both sides scan the same files.
std::vector<std::uint64_t> swap_large_builds(duckdb::ClientContext& context,
                                             duckdb::LogicalOperator& plan,
                                             std::uint64_t min_build_bytes);

}  // namespace sirius::planner
