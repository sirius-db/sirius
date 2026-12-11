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

#include "catch.hpp"
#include "op/scan/scan_admission_hint.hpp"
#include "planner/gpu_admission.hpp"
#include "transparent/parquet_footer_statistics.hpp"
#include "utils/parquet_fixture_utils.hpp"

#include <duckdb.hpp>  // IWYU pragma: keep
#include <duckdb/common/exception.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/storage/statistics/base_statistics.hpp>
#include <duckdb/storage/statistics/node_statistics.hpp>
#include <parquet_types.h>

#include <cstdint>
#include <limits>
#include <new>
#include <optional>
#include <string>
#include <vector>

using sirius::logical_type;
using sirius::type_id;
using sirius::op::scan::scan_admission_hint;
using sirius::planner::accumulate_scan_bytes;
using sirius::planner::admission_estimate_needed;
using sirius::planner::admission_row_count;
using sirius::planner::apply_gpu_cap;
using sirius::planner::blended_string_width;
using sirius::planner::column_bytes_per_row;
using sirius::planner::estimate_bytes_per_row;
using sirius::planner::footer_string_width;
using sirius::planner::gpu_count_for_bytes;
using sirius::planner::kept_side_fits;
using sirius::planner::rows_in_value_range;
using sirius::planner::scan_bytes_per_row;
using sirius::planner::scan_estimate;
using sirius::planner::stream_admission_row_count;
using sirius::planner::total_scan_bytes;

namespace {
constexpr uint64_t k_avg_var = 32;

duckdb::LogicalGet* find_admission_get(duckdb::LogicalOperator& node)
{
  if (node.type == duckdb::LogicalOperatorType::LOGICAL_GET) {
    return &node.Cast<duckdb::LogicalGet>();
  }
  for (auto& child : node.children) {
    if (auto* found = find_admission_get(*child)) { return found; }
  }
  return nullptr;
}
}  // namespace

TEST_CASE("apply_gpu_cap with no cap admits every GPU", "[gpu_admission]")
{
  const std::vector<int> all{0, 1, 2, 3};
  REQUIRE(apply_gpu_cap(all, 0) == all);
}

TEST_CASE("apply_gpu_cap takes a prefix of the sorted list", "[gpu_admission]")
{
  const std::vector<int> all{0, 1, 2, 3};
  REQUIRE(apply_gpu_cap(all, 1) == std::vector<int>{0});
  REQUIRE(apply_gpu_cap(all, 2) == std::vector<int>{0, 1});
  REQUIRE(apply_gpu_cap(all, 3) == std::vector<int>{0, 1, 2});
}

TEST_CASE("apply_gpu_cap at the fleet size is a no-op", "[gpu_admission]")
{
  const std::vector<int> all{0, 1, 2, 3};
  REQUIRE(apply_gpu_cap(all, 4) == all);
}

TEST_CASE("apply_gpu_cap above the fleet size clamps to what exists", "[gpu_admission]")
{
  // Asking for more GPUs than the host has yields every GPU rather than failing.
  const std::vector<int> all{0, 1};
  REQUIRE(apply_gpu_cap(all, 8) == all);
}

TEST_CASE("apply_gpu_cap preserves non-contiguous device ids", "[gpu_admission]")
{
  // CUDA_VISIBLE_DEVICES / explicit gpu_ids can leave gaps; the cap is positional.
  const std::vector<int> sparse{2, 5, 7};
  REQUIRE(apply_gpu_cap(sparse, 2) == std::vector<int>{2, 5});
}

TEST_CASE("apply_gpu_cap treats a negative cap as no cap", "[gpu_admission]")
{
  // Config load rejects negatives; this is the defensive path.
  const std::vector<int> all{0, 1, 2, 3};
  REQUIRE(apply_gpu_cap(all, -1) == all);
}

TEST_CASE("apply_gpu_cap on an empty fleet stays empty", "[gpu_admission]")
{
  REQUIRE(apply_gpu_cap({}, 2).empty());
}

TEST_CASE("estimate_bytes_per_row sums fixed-width carrier widths", "[admission_estimator]")
{
  // 1 + 2 + 4 + 8 = 15
  const std::vector<logical_type> types{logical_type::make(type_id::TINYINT),
                                        logical_type::make(type_id::SMALLINT),
                                        logical_type::make(type_id::INTEGER),
                                        logical_type::make(type_id::BIGINT)};
  REQUIRE(estimate_bytes_per_row(types, k_avg_var) == 15);
}

TEST_CASE("estimate_bytes_per_row charges 128-bit integers their cuDF carrier width",
          "[admission_estimator]")
{
  // HUGEINT is carried as DECIMAL128 (16 bytes); get_cudf_type still narrows UHUGEINT to UINT64,
  // so it costs 8 bytes on device rather than its DuckDB width of 16.
  REQUIRE(estimate_bytes_per_row({logical_type::make(type_id::HUGEINT)}, k_avg_var) == 16);
  REQUIRE(estimate_bytes_per_row({logical_type::make(type_id::UHUGEINT)}, k_avg_var) == 8);
}

TEST_CASE("estimate_bytes_per_row treats unsigned types as their signed width",
          "[admission_estimator]")
{
  const std::vector<logical_type> signed_types{logical_type::make(type_id::TINYINT),
                                               logical_type::make(type_id::SMALLINT),
                                               logical_type::make(type_id::INTEGER),
                                               logical_type::make(type_id::BIGINT)};
  const std::vector<logical_type> unsigned_types{logical_type::make(type_id::UTINYINT),
                                                 logical_type::make(type_id::USMALLINT),
                                                 logical_type::make(type_id::UINTEGER),
                                                 logical_type::make(type_id::UBIGINT)};
  REQUIRE(estimate_bytes_per_row(signed_types, k_avg_var) ==
          estimate_bytes_per_row(unsigned_types, k_avg_var));
}

TEST_CASE("estimate_bytes_per_row sizes DECIMAL from its precision", "[admission_estimator]")
{
  // Precision selects the cuDF carrier: DECIMAL32/64/128. There is no DECIMAL16, so the
  // narrowest precisions still cost 4 bytes.
  REQUIRE(estimate_bytes_per_row({logical_type::make_decimal(4, 2)}, k_avg_var) == 4);
  REQUIRE(estimate_bytes_per_row({logical_type::make_decimal(9, 2)}, k_avg_var) == 4);
  REQUIRE(estimate_bytes_per_row({logical_type::make_decimal(18, 2)}, k_avg_var) == 8);
  REQUIRE(estimate_bytes_per_row({logical_type::make_decimal(38, 2)}, k_avg_var) == 16);
}

TEST_CASE("estimate_bytes_per_row charges variable-width columns the configured average",
          "[admission_estimator]")
{
  const std::vector<logical_type> types{logical_type::make(type_id::VARCHAR),
                                        logical_type::make(type_id::LIST)};
  REQUIRE(estimate_bytes_per_row(types, k_avg_var) == 2 * k_avg_var);
  // The fallback is configurable, so the same schema scales with it.
  REQUIRE(estimate_bytes_per_row(types, 8) == 16);
}

TEST_CASE("estimate_bytes_per_row sizes a fixed-size ARRAY from its element type and length",
          "[admission_estimator]")
{
  auto const f32       = logical_type::make(type_id::FLOAT);
  auto const embedding = logical_type::make_array(f32, 768);
  REQUIRE(column_bytes_per_row(embedding, k_avg_var) == 4 + 768 * 4);
  REQUIRE(estimate_bytes_per_row({embedding}, k_avg_var) == 3076);
  REQUIRE(estimate_bytes_per_row({embedding}, 8) == 3076);
  REQUIRE(estimate_bytes_per_row(
            {logical_type::make(type_id::BIGINT), embedding, logical_type::make(type_id::VARCHAR)},
            k_avg_var) == 8 + 3076 + k_avg_var);

  CHECK(column_bytes_per_row(logical_type::make_array(logical_type::make(type_id::DOUBLE), 3),
                             k_avg_var) == 4 + 3 * 8);
  CHECK(column_bytes_per_row(logical_type::make_array(logical_type::make(type_id::BOOLEAN), 5),
                             k_avg_var) == 4 + 5);
  CHECK(column_bytes_per_row(logical_type::make_array(logical_type::make_decimal(38, 2), 2),
                             k_avg_var) == 4 + 2 * 16);
  CHECK(column_bytes_per_row(logical_type::make_array(logical_type::make(type_id::HUGEINT), 2),
                             k_avg_var) == 4 + 2 * 16);
}

TEST_CASE("estimate_bytes_per_row sizes nested and variable-width ARRAY elements",
          "[admission_estimator]")
{
  auto const f32 = logical_type::make(type_id::FLOAT);
  // FLOAT[4][3]: each inner array has an offset of its own.
  CHECK(column_bytes_per_row(logical_type::make_array(logical_type::make_array(f32, 4), 3),
                             k_avg_var) == 4 + 3 * (4 + 4 * 4));
  CHECK(column_bytes_per_row(logical_type::make_array(logical_type::make(type_id::VARCHAR), 3),
                             k_avg_var) == 4 + 3 * k_avg_var);
  CHECK(column_bytes_per_row(logical_type::make_array(logical_type::make(type_id::LIST), 3), 10) ==
        4 + 3 * 10);
  CHECK(column_bytes_per_row(logical_type::make_array(logical_type::make(type_id::STRUCT), 2),
                             k_avg_var) == 4 + 2 * k_avg_var);

  // No recorded size or element type: nothing to size from.
  CHECK(column_bytes_per_row(logical_type::make_array(f32, 0), k_avg_var) == k_avg_var);
  CHECK(column_bytes_per_row(logical_type::make(type_id::ARRAY), k_avg_var) == k_avg_var);
  CHECK(column_bytes_per_row(logical_type::make(type_id::LIST), k_avg_var) == k_avg_var);
  CHECK(column_bytes_per_row(logical_type::make(type_id::STRUCT), k_avg_var) == k_avg_var);
}

TEST_CASE("an ARRAY width saturates instead of wrapping", "[admission_estimator]")
{
  constexpr auto k_max      = std::numeric_limits<uint64_t>::max();
  constexpr auto k_max_size = std::numeric_limits<uint32_t>::max();
  auto const varchar        = logical_type::make(type_id::VARCHAR);
  auto const huge           = logical_type::make_array(varchar, k_max_size);
  CHECK(column_bytes_per_row(huge, k_max / 2) == k_max);
  // Nesting multiplies the element counts past 2^64.
  auto deep = logical_type::make(type_id::FLOAT);
  for (int level = 0; level < 4; ++level) {
    deep = logical_type::make_array(deep, k_max_size);
  }
  CHECK(column_bytes_per_row(deep, k_avg_var) == k_max);
  CHECK(estimate_bytes_per_row({deep, logical_type::make(type_id::BIGINT)}, k_avg_var) == k_max);
  // The offset is part of the sum that must fit.
  CHECK(column_bytes_per_row(logical_type::make_array(varchar, 1), k_max - 5) == k_max - 1);
  CHECK(column_bytes_per_row(logical_type::make_array(varchar, 1), k_max - 3) == k_max);
  // A saturated width resolves to every GPU, not to one.
  auto const total = total_scan_bytes({{1000, estimate_bytes_per_row({deep}, k_avg_var)}});
  REQUIRE(total.has_value());
  CHECK(gpu_count_for_bytes(*total, 1024, 4) == 4);
}

TEST_CASE("an ARRAY column changes the admitted GPU count", "[admission_estimator]")
{
  // At the 32-byte average the same rows are 40 MB, which is one GPU.
  constexpr uint64_t rows    = 1'000'000;
  constexpr uint64_t per_gpu = 1ULL << 30;
  const std::vector<logical_type> types{
    logical_type::make(type_id::BIGINT),
    logical_type::make_array(logical_type::make(type_id::FLOAT), 768)};
  auto const total = total_scan_bytes({{rows, estimate_bytes_per_row(types, k_avg_var)}});
  REQUIRE(total == std::optional<uint64_t>{rows * 3084});
  CHECK(gpu_count_for_bytes(*total, per_gpu, 4) == 3);
  CHECK(gpu_count_for_bytes(rows * (8 + k_avg_var), per_gpu, 4) == 1);

  scan_admission_hint hint;
  hint.filter_only_columns = {{types[1], std::nullopt}};
  CHECK(scan_bytes_per_row({types[0]}, hint, k_avg_var) == 8 + 3076);
}

TEST_CASE("total_scan_bytes counts a closed stream's bytes as they are", "[admission_estimator]")
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  // The bytes are the size: no row count is read, and none is needed.
  CHECK(total_scan_bytes({{.measured_bytes = 12'000'000}}) == std::optional<uint64_t>{12'000'000});
  CHECK(total_scan_bytes({{.rows = 0, .bytes_per_row = 0, .measured_bytes = 4096}}) ==
        std::optional<uint64_t>{4096});
  // Joined to a small scan: the stream decides the count, as a declared one did.
  auto const total = total_scan_bytes({{.measured_bytes = 12'000'000}, {25, 8}});
  REQUIRE(total == std::optional<uint64_t>{12'000'200});
  CHECK(gpu_count_for_bytes(*total, 4ULL << 20, 4) == 3);
  // A closed stream that holds nothing is empty, not unknown: the rest of the plan is still
  // sized. An estimated input of zero rows next to it is still unknown.
  CHECK(total_scan_bytes({{.measured_bytes = 0}, {25, 8}}) == std::optional<uint64_t>{200});
  CHECK(total_scan_bytes({{.measured_bytes = 0}}) == std::optional<uint64_t>{0});
  CHECK(gpu_count_for_bytes(0, 4ULL << 20, 4) == 4);
  CHECK_FALSE(total_scan_bytes({{.measured_bytes = 12'000'000}, {0, 8}}).has_value());
  // Saturates like the estimated inputs.
  CHECK(total_scan_bytes({{.measured_bytes = k_max}, {.measured_bytes = 1}}) ==
        std::optional<uint64_t>{k_max});
  CHECK(total_scan_bytes({{.measured_bytes = k_max - 100}, {25, 8}}) ==
        std::optional<uint64_t>{k_max});
}

TEST_CASE("stream_admission_row_count sizes an open stream from its declared row count only",
          "[admission_estimator]")
{
  // DuckDB plans a stream that declared no row count as one row, which is not a size.
  CHECK(stream_admission_row_count(1, std::nullopt) == 0);
  CHECK(stream_admission_row_count(1'000'000, std::nullopt) == 0);
  CHECK_FALSE(
    total_scan_bytes({{stream_admission_row_count(1, std::nullopt), 12}, {25, 8}}).has_value());
  CHECK(stream_admission_row_count(1'000'000, uint64_t{1'000'000}) == 1'000'000);
  CHECK(stream_admission_row_count(10, uint64_t{1'000'000}) == 1'000'000);
  CHECK(stream_admission_row_count(2'000'000, uint64_t{1'000'000}) == 2'000'000);
  // Zero rows declared reads as unsized, as a scan of zero rows does.
  CHECK(stream_admission_row_count(0, uint64_t{0}) == 0);
  // A large stream joined to a small scan needs more GPUs than the scan alone.
  auto const total =
    total_scan_bytes({{stream_admission_row_count(1'000'000, uint64_t{1'000'000}), 12}, {25, 8}});
  REQUIRE(total == std::optional<uint64_t>{12'000'200});
  CHECK(gpu_count_for_bytes(*total, 4ULL << 20, 4) == 3);
  CHECK(gpu_count_for_bytes(25 * 8, 4ULL << 20, 4) == 1);
}

TEST_CASE("estimate_bytes_per_row mixes fixed and variable widths", "[admission_estimator]")
{
  // BIGINT(8) + VARCHAR(32) + DATE(4) = 44
  const std::vector<logical_type> types{logical_type::make(type_id::BIGINT),
                                        logical_type::make(type_id::VARCHAR),
                                        logical_type::make(type_id::DATE)};
  REQUIRE(estimate_bytes_per_row(types, k_avg_var) == 44);
}

TEST_CASE("estimate_bytes_per_row returns zero for an empty projection", "[admission_estimator]")
{
  REQUIRE(estimate_bytes_per_row({}, k_avg_var) == 0);
}

TEST_CASE("estimate_bytes_per_row takes a known width for a variable-width column",
          "[admission_estimator]")
{
  // VARCHAR with a source-reported width of 5 (a one-character string plus its offset word)
  // instead of the 32-byte fallback; BIGINT keeps its carrier width.
  const std::vector<logical_type> types{logical_type::make(type_id::VARCHAR),
                                        logical_type::make(type_id::BIGINT)};
  const std::vector<std::optional<uint64_t>> known{uint64_t{5}, std::nullopt};
  REQUIRE(estimate_bytes_per_row(types, k_avg_var, known) == 5 + 8);
}

TEST_CASE("estimate_bytes_per_row ignores a known width on a fixed-width column",
          "[admission_estimator]")
{
  // A Parquet footer's encoded size for an INT64 column can be far below 8 bytes per value
  // (dictionary, RLE); the cuDF carrier is 8 regardless.
  const std::vector<logical_type> types{logical_type::make(type_id::BIGINT)};
  const std::vector<std::optional<uint64_t>> known{uint64_t{1}};
  REQUIRE(estimate_bytes_per_row(types, k_avg_var, known) == 8);
}

TEST_CASE("estimate_bytes_per_row falls back where no width is known", "[admission_estimator]")
{
  const std::vector<logical_type> types{logical_type::make(type_id::VARCHAR),
                                        logical_type::make(type_id::VARCHAR),
                                        logical_type::make(type_id::VARCHAR)};
  // Shorter vector: the third column is covered by the fallback; unset entries too.
  const std::vector<std::optional<uint64_t>> known{uint64_t{10}, std::nullopt};
  REQUIRE(estimate_bytes_per_row(types, k_avg_var, known) == 10 + k_avg_var + k_avg_var);
  REQUIRE(estimate_bytes_per_row(types, k_avg_var, {}) == estimate_bytes_per_row(types, k_avg_var));
}

TEST_CASE("scan_bytes_per_row counts the columns a scan reads only for its filters",
          "[admission_estimator]")
{
  // TPC-H Q13's scan of orders: two keys out, and a comment column read for a NOT LIKE.
  const std::vector<logical_type> output{logical_type::make(type_id::BIGINT),
                                         logical_type::make(type_id::INTEGER)};
  scan_admission_hint hint;
  // No filter-only columns: the output columns alone.
  REQUIRE(scan_bytes_per_row(output, hint, k_avg_var) == 8 + 4);
  // A filter-only string is charged the configured average ...
  hint.filter_only_columns = {{logical_type::make(type_id::VARCHAR), std::nullopt}};
  REQUIRE(scan_bytes_per_row(output, hint, k_avg_var) == 8 + 4 + k_avg_var);
  // ... or its known width.
  hint.filter_only_columns = {{logical_type::make(type_id::VARCHAR), uint64_t{53}}};
  REQUIRE(scan_bytes_per_row(output, hint, k_avg_var) == 8 + 4 + 53);
  // A fixed-width filter column keeps its carrier width.
  hint.filter_only_columns = {{logical_type::make(type_id::DATE), uint64_t{1}}};
  REQUIRE(scan_bytes_per_row(output, hint, k_avg_var) == 8 + 4 + 4);
  // Several filter-only columns add up.
  hint.filter_only_columns = {{logical_type::make(type_id::VARCHAR), uint64_t{53}},
                              {logical_type::make(type_id::VARCHAR), std::nullopt}};
  REQUIRE(scan_bytes_per_row(output, hint, k_avg_var) == 8 + 4 + 53 + k_avg_var);
}

TEST_CASE("scan_bytes_per_row saturates instead of wrapping", "[admission_estimator]")
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  const std::vector<logical_type> varchar{logical_type::make(type_id::VARCHAR)};
  scan_admission_hint hint;
  hint.column_widths       = {k_max - 1};
  hint.filter_only_columns = {{logical_type::make(type_id::VARCHAR), uint64_t{2}}};
  REQUIRE(scan_bytes_per_row(varchar, hint, k_avg_var) == k_max);
}

TEST_CASE("blended_string_width charges the average only to the rows without a known size",
          "[admission_estimator]")
{
  // Every row known: decoded bytes per row, rounded up, plus the four-byte offset.
  CHECK(blended_string_width(1000, 40, 40, k_avg_var) == uint64_t{25 + 4});
  CHECK(blended_string_width(1001, 40, 40, k_avg_var) == uint64_t{26 + 4});
  // Empty and all-null strings still need offsets.
  CHECK(blended_string_width(0, 10, 10, k_avg_var) == uint64_t{4});
  // 30 of 40 rows known at 30 bytes each: (900 + 30 * 4 + 10 * 32) / 40 = 33.5.
  CHECK(blended_string_width(900, 30, 40, k_avg_var) == uint64_t{34});
  // A long column keeps what it knows: 4 GiB over 1M known rows is not priced at 32 bytes a row
  // because another 1M rows state nothing. (4 GiB + 1M * 4 + 1M * 32) / 2M = 2165.5.
  constexpr uint64_t million = 1'000'000;
  CHECK(blended_string_width(4ULL << 30, million, 2 * million, k_avg_var) == uint64_t{2166});
  // Nothing known: the caller keeps the configured average.
  CHECK_FALSE(blended_string_width(0, 0, 40, k_avg_var).has_value());
  // More known rows than the scan is said to have: the known rows stand.
  CHECK(blended_string_width(1000, 40, 10, k_avg_var) == uint64_t{25 + 4});
  // Overflowing metadata is rejected rather than wrapped into a small width.
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  CHECK_FALSE(blended_string_width(k_max, 2, 2, k_avg_var).has_value());
  CHECK_FALSE(blended_string_width(0, k_max / 2, k_max / 2, k_avg_var).has_value());
  CHECK_FALSE(blended_string_width(0, 1, k_max, k_avg_var).has_value());
}

TEST_CASE("footer_string_width sizes a scalar string column only", "[admission_estimator]")
{
  // 100 bytes over 10 rows, all stated: 10 bytes a row plus the four-byte offset.
  CHECK(footer_string_width(logical_type::make(type_id::VARCHAR), 100, 10, 10, k_avg_var) ==
        uint64_t{14});
  // A nested column needs more than string offsets, whatever its leaf states.
  for (auto const nested : {type_id::LIST, type_id::STRUCT, type_id::ARRAY}) {
    CHECK_FALSE(
      footer_string_width(logical_type::make(nested), 100, 10, 10, k_avg_var).has_value());
  }
  // Nothing stated: the caller keeps the configured average.
  CHECK_FALSE(
    footer_string_width(logical_type::make(type_id::VARCHAR), 0, 0, 10, k_avg_var).has_value());
}

TEST_CASE("admission collects scan facts only for a query it will size", "[gpu_admission]")
{
  constexpr uint64_t per_gpu = 1ULL << 30;
  // Off: nothing is estimated, whatever the host.
  CHECK_FALSE(admission_estimate_needed(0, 4, false));
  CHECK_FALSE(admission_estimate_needed(0, 4, true));
  // On, and the estimate can narrow the GPU set.
  CHECK(admission_estimate_needed(per_gpu, 2, false));
  CHECK(admission_estimate_needed(per_gpu, 4, true));
  // A single GPU: only for the DEBUG line.
  CHECK_FALSE(admission_estimate_needed(per_gpu, 1, false));
  CHECK(admission_estimate_needed(per_gpu, 1, true));
  // No GPU at all.
  CHECK_FALSE(admission_estimate_needed(per_gpu, 0, true));
}

TEST_CASE("admission_row_count never goes below the planner estimate", "[admission_estimator]")
{
  // The unfiltered count raises an under-estimated filtered scan ...
  REQUIRE(admission_row_count(120'000'000, uint64_t{600'000'000}) == 600'000'000);
  // ... but never lowers one the planner already sized larger (appended rows, unions).
  REQUIRE(admission_row_count(700'000'000, uint64_t{600'000'000}) == 700'000'000);
  // Without a table count the planner estimate stands.
  REQUIRE(admission_row_count(120'000'000, std::nullopt) == 120'000'000);
  REQUIRE(admission_row_count(0, uint64_t{600'000'000}) == 600'000'000);
}

TEST_CASE("gpu_count_for_bytes rounds up to cover the total", "[admission_estimator]")
{
  constexpr uint64_t per_gpu = 100;
  REQUIRE(gpu_count_for_bytes(100, per_gpu, 4) == 1);  // exactly one GPU's worth
  REQUIRE(gpu_count_for_bytes(101, per_gpu, 4) == 2);  // one byte over spills to a second
  REQUIRE(gpu_count_for_bytes(250, per_gpu, 4) == 3);
  REQUIRE(gpu_count_for_bytes(400, per_gpu, 4) == 4);
}

TEST_CASE("gpu_count_for_bytes clamps to the available GPUs", "[admission_estimator]")
{
  // A query far larger than the fleet still only gets what exists.
  REQUIRE(gpu_count_for_bytes(1'000'000, 100, 4) == 4);
}

TEST_CASE("gpu_count_for_bytes always admits at least one GPU", "[admission_estimator]")
{
  REQUIRE(gpu_count_for_bytes(1, 1'000'000, 4) == 1);
}

TEST_CASE("gpu_count_for_bytes falls back to the full fleet when disabled", "[admission_estimator]")
{
  // bytes_per_gpu == 0 means estimation is off.
  REQUIRE(gpu_count_for_bytes(500, 0, 4) == 4);
  // Nothing to size against.
  REQUIRE(gpu_count_for_bytes(0, 100, 4) == 4);
}

TEST_CASE("gpu_count_for_bytes is a no-op on a single-GPU host", "[admission_estimator]")
{
  REQUIRE(gpu_count_for_bytes(1'000'000, 100, 1) == 1);
}

TEST_CASE("gpu_count_for_bytes survives a total near the 64-bit ceiling", "[admission_estimator]")
{
  // (total + per_gpu - 1) would wrap here, and a wrapped quotient narrowed to int can go
  // negative — clamping the largest possible query down to a single GPU.
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  REQUIRE(gpu_count_for_bytes(k_max, 1, 8) == 8);
  REQUIRE(gpu_count_for_bytes(k_max, 1024, 4) == 4);
  REQUIRE(gpu_count_for_bytes(k_max - 1, 2, 2) == 2);
}

TEST_CASE("gpu_count_for_bytes clamps a quotient wider than int", "[admission_estimator]")
{
  // required is ~1.8e19, far past INT_MAX; the clamp must happen in 64-bit.
  REQUIRE(gpu_count_for_bytes(std::numeric_limits<uint64_t>::max(), 1, 3) == 3);
}

TEST_CASE("accumulate_scan_bytes sums the ordinary case", "[admission_estimator]")
{
  REQUIRE(accumulate_scan_bytes(0, 100, 8) == 800);
  REQUIRE(accumulate_scan_bytes(800, 50, 4) == 1000);
}

TEST_CASE("accumulate_scan_bytes ignores empty contributions", "[admission_estimator]")
{
  REQUIRE(accumulate_scan_bytes(500, 0, 8) == 500);
  REQUIRE(accumulate_scan_bytes(500, 100, 0) == 500);
}

TEST_CASE("accumulate_scan_bytes saturates instead of wrapping", "[admission_estimator]")
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  // A bogus cardinality must not wrap the total into a small number, which would read as a
  // tiny query and admit it onto one GPU.
  REQUIRE(accumulate_scan_bytes(0, k_max, 64) == k_max);
  REQUIRE(accumulate_scan_bytes(k_max - 10, 100, 8) == k_max);
  // Saturated totals still resolve to the full fleet downstream.
  REQUIRE(gpu_count_for_bytes(accumulate_scan_bytes(0, k_max, 64), 1024, 4) == 4);
}

TEST_CASE("total_scan_bytes sums sized scans", "[admission_estimator]")
{
  const std::vector<scan_estimate> scans{{100, 8}, {50, 4}};
  auto const total = total_scan_bytes(scans);
  REQUIRE(total.has_value());
  CHECK(*total == 1000);
}

TEST_CASE("total_scan_bytes reports unsized when any scan has no row estimate",
          "[admission_estimator]")
{
  // Zero is ambiguous — provably empty, or simply unestimated — and Sirius reads it as
  // "cannot size" (sirius_physical_sort_sample gates on estimated_cardinality > 0). One
  // unsized scan makes the whole plan unsized, so a large query is never admitted onto a
  // small subset off the back of the scans that happened to carry estimates.
  CHECK_FALSE(total_scan_bytes({{0, 8}}).has_value());
  CHECK_FALSE(total_scan_bytes({{1'000'000, 8}, {0, 4}}).has_value());
  CHECK_FALSE(total_scan_bytes({{0, 4}, {1'000'000, 8}}).has_value());
}

TEST_CASE("total_scan_bytes reports unsized for a plan with no scans", "[admission_estimator]")
{
  CHECK_FALSE(total_scan_bytes({}).has_value());
}

TEST_CASE("total_scan_bytes saturates rather than wrapping", "[admission_estimator]")
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  auto const total     = total_scan_bytes({{k_max, 64}, {10, 8}});
  REQUIRE(total.has_value());
  CHECK(*total == k_max);
}

TEST_CASE("estimate_bytes_per_row saturates instead of wrapping", "[admission_estimator]")
{
  constexpr auto k_max = std::numeric_limits<uint64_t>::max();
  const std::vector<logical_type> two_var{logical_type::make(type_id::VARCHAR),
                                          logical_type::make(type_id::VARCHAR)};

  // Two columns at 2^63+1 sum to 2^64+2, wrapping the row width to 2.
  CHECK(estimate_bytes_per_row(two_var, (k_max / 2) + 2) == k_max);

  const std::vector<logical_type> mixed{logical_type::make(type_id::BIGINT),
                                        logical_type::make(type_id::VARCHAR)};
  CHECK(estimate_bytes_per_row(mixed, k_max) == k_max);

  // A saturated width still resolves to the full fleet downstream, not to one GPU.
  auto const total = total_scan_bytes({{1000, k_max}});
  REQUIRE(total.has_value());
  CHECK(gpu_count_for_bytes(*total, 1024, 4) == 4);
}

TEST_CASE("admission uses the largest available callback row count", "[gpu_admission]")
{
  using sirius::planner::detail::reported_row_count;
  CHECK_FALSE(reported_row_count(duckdb::NodeStatistics{}).has_value());
  CHECK(reported_row_count(duckdb::NodeStatistics{0}) == 0);
  CHECK(reported_row_count(duckdb::NodeStatistics{120}) == 120);
  // Pinned DuckDB reports stored rows as estimated and transaction-local rows in max.
  CHECK(reported_row_count(duckdb::NodeStatistics{100, 120}) == 120);
  // Other callbacks may report the two counts in the opposite order.
  CHECK(reported_row_count(duckdb::NodeStatistics{120, 100}) == 120);
  duckdb::NodeStatistics max_only;
  max_only.has_max_cardinality = true;
  max_only.max_cardinality     = 120;
  CHECK(reported_row_count(max_only) == 120);
}

namespace {
duckdb_parquet::RowGroup admission_string_group(int64_t rows,
                                                std::optional<int64_t> chars,
                                                duckdb_parquet::Encoding::type encoding,
                                                duckdb::vector<std::string> path = {"note"})
{
  duckdb_parquet::ColumnMetaData meta;
  meta.__set_type(duckdb_parquet::Type::BYTE_ARRAY);
  meta.__set_path_in_schema(path);
  meta.__set_num_values(rows);
  meta.__set_encodings({encoding});
  meta.__set_total_uncompressed_size(10);  // deliberately smaller than the decoded strings
  if (chars) {
    duckdb_parquet::SizeStatistics sizes;
    sizes.__set_unencoded_byte_array_data_bytes(*chars);
    meta.__set_size_statistics(sizes);
  }
  duckdb_parquet::ColumnChunk chunk;
  chunk.__set_meta_data(meta);
  duckdb_parquet::RowGroup group;
  group.__set_num_rows(rows);
  group.__set_columns({chunk});
  return group;
}
}  // namespace

TEST_CASE("admission reads a DuckDB table's longest string from its statistics", "[gpu_admission]")
{
  using sirius::planner::detail::table_function_max_string_bytes;
  // Plain DuckDB with Sirius disabled: the width is a property of the table function.
  sirius::test::scoped_sirius_disable disable;
  duckdb::DuckDB db{nullptr};
  duckdb::Connection con{db};
  // `note` is 40 to 42 bytes long, wider than the 32-byte default for a string column.
  REQUIRE_FALSE(con
                  .Query("CREATE TABLE admission_native AS SELECT i::INTEGER AS id, "
                         "repeat('x', 40 + i % 3) AS note FROM range(1000) r(i)")
                  ->HasError());
  // The statistics callbacks need a transaction.
  REQUIRE_FALSE(con.Query("BEGIN TRANSACTION")->HasError());
  auto plan = con.ExtractPlan("SELECT id, note FROM admission_native");
  REQUIRE(plan);
  auto* get = find_admission_get(*plan);
  REQUIRE(get != nullptr);
  auto& context         = *con.context;
  auto const* bind_data = get->bind_data.get();

  // DuckDB's table scan registers `statistics_extended` and not `statistics`, so a lookup that
  // asks only the latter finds nothing here.
  CHECK(table_function_max_string_bytes(context, get->function, bind_data, 1) ==
        std::optional<uint64_t>{42});
  // An INTEGER column has numeric statistics, which state no string length.
  CHECK_FALSE(table_function_max_string_bytes(context, get->function, bind_data, 0).has_value());
  CHECK_FALSE(table_function_max_string_bytes(context, get->function, nullptr, 1).has_value());
  auto no_statistics                = get->function;
  no_statistics.statistics          = nullptr;
  no_statistics.statistics_extended = nullptr;
  CHECK_FALSE(table_function_max_string_bytes(context, no_statistics, bind_data, 1).has_value());

  // A callback that fails with an ordinary error leaves the width unknown ...
  auto unavailable = get->function;
  unavailable.statistics_extended =
    [](duckdb::ClientContext&,
       duckdb::TableFunctionGetStatisticsInput&) -> duckdb::unique_ptr<duckdb::BaseStatistics> {
    throw duckdb::IOException("statistics unavailable");
  };
  CHECK_FALSE(table_function_max_string_bytes(context, unavailable, bind_data, 1).has_value());
  // ... but a cancelled query is not a missing statistic, and neither is an internal error.
  auto interrupted = get->function;
  interrupted.statistics_extended =
    [](duckdb::ClientContext&,
       duckdb::TableFunctionGetStatisticsInput&) -> duckdb::unique_ptr<duckdb::BaseStatistics> {
    throw duckdb::InterruptException();
  };
  CHECK_THROWS_AS(table_function_max_string_bytes(context, interrupted, bind_data, 1),
                  duckdb::InterruptException);
  auto broken = get->function;
  broken.statistics_extended =
    [](duckdb::ClientContext&,
       duckdb::TableFunctionGetStatisticsInput&) -> duckdb::unique_ptr<duckdb::BaseStatistics> {
    throw duckdb::Exception(duckdb::ExceptionType::INTERNAL, "statistics are inconsistent");
  };
  CHECK_THROWS_AS(table_function_max_string_bytes(context, broken, bind_data, 1),
                  duckdb::Exception);
  // Nor is a failed allocation, under either of its names.
  auto exhausted = get->function;
  exhausted.statistics_extended =
    [](duckdb::ClientContext&,
       duckdb::TableFunctionGetStatisticsInput&) -> duckdb::unique_ptr<duckdb::BaseStatistics> {
    throw std::bad_alloc();
  };
  CHECK_THROWS_AS(table_function_max_string_bytes(context, exhausted, bind_data, 1),
                  std::bad_alloc);
  exhausted.statistics_extended =
    [](duckdb::ClientContext&,
       duckdb::TableFunctionGetStatisticsInput&) -> duckdb::unique_ptr<duckdb::BaseStatistics> {
    throw duckdb::OutOfMemoryException("statistics do not fit in memory");
  };
  CHECK_THROWS_AS(table_function_max_string_bytes(context, exhausted, bind_data, 1),
                  duckdb::OutOfMemoryException);
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("admission reads a table function's row count from its cardinality callback",
          "[gpu_admission]")
{
  using sirius::planner::detail::table_function_row_count;
  using row_count_result = duckdb::unique_ptr<duckdb::NodeStatistics>;
  // Plain DuckDB with Sirius disabled: the row count is a property of the table function.
  sirius::test::scoped_sirius_disable disable;
  duckdb::DuckDB db{nullptr};
  duckdb::Connection con{db};
  REQUIRE_FALSE(
    con.Query("CREATE TABLE admission_counted AS SELECT i::INTEGER AS id FROM range(1000) r(i)")
      ->HasError());
  // The cardinality callback of a DuckDB table needs a transaction.
  REQUIRE_FALSE(con.Query("BEGIN TRANSACTION")->HasError());
  auto plan = con.ExtractPlan("SELECT id FROM admission_counted");
  REQUIRE(plan);
  auto* get = find_admission_get(*plan);
  REQUIRE(get != nullptr);
  auto& context         = *con.context;
  auto const* bind_data = get->bind_data.get();

  CHECK(table_function_row_count(context, get->function, bind_data) ==
        std::optional<uint64_t>{1000});
  CHECK_FALSE(table_function_row_count(context, get->function, nullptr).has_value());
  auto no_cardinality        = get->function;
  no_cardinality.cardinality = nullptr;
  CHECK_FALSE(table_function_row_count(context, no_cardinality, bind_data).has_value());

  // Zero rows and no answer are both "unknown" ...
  auto empty        = get->function;
  empty.cardinality = [](duckdb::ClientContext&, const duckdb::FunctionData*) -> row_count_result {
    return duckdb::make_uniq<duckdb::NodeStatistics>(duckdb::idx_t{0});
  };
  CHECK_FALSE(table_function_row_count(context, empty, bind_data).has_value());
  empty.cardinality = [](duckdb::ClientContext&, const duckdb::FunctionData*) -> row_count_result {
    return nullptr;
  };
  CHECK_FALSE(table_function_row_count(context, empty, bind_data).has_value());
  // ... and so is a callback that fails with an ordinary error.
  auto unavailable        = get->function;
  unavailable.cardinality = [](duckdb::ClientContext&,
                               const duckdb::FunctionData*) -> row_count_result {
    throw duckdb::IOException("row count unavailable");
  };
  CHECK_FALSE(table_function_row_count(context, unavailable, bind_data).has_value());

  // A cancelled query is not a missing row count, and neither is a failed allocation, under
  // either of its names.
  auto interrupted        = get->function;
  interrupted.cardinality = [](duckdb::ClientContext&,
                               const duckdb::FunctionData*) -> row_count_result {
    throw duckdb::InterruptException();
  };
  CHECK_THROWS_AS(table_function_row_count(context, interrupted, bind_data),
                  duckdb::InterruptException);
  auto exhausted        = get->function;
  exhausted.cardinality = [](duckdb::ClientContext&,
                             const duckdb::FunctionData*) -> row_count_result {
    throw duckdb::OutOfMemoryException("row count does not fit in memory");
  };
  CHECK_THROWS_AS(table_function_row_count(context, exhausted, bind_data),
                  duckdb::OutOfMemoryException);
  exhausted.cardinality = [](duckdb::ClientContext&,
                             const duckdb::FunctionData*) -> row_count_result {
    throw std::bad_alloc();
  };
  CHECK_THROWS_AS(table_function_row_count(context, exhausted, bind_data), std::bad_alloc);
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
}

TEST_CASE("Parquet admission reads the decoded string sizes a footer states", "[gpu_admission]")
{
  using duckdb_parquet::Encoding;
  using sirius::transparent::string_size;
  using sirius::transparent::detail::parquet_string_sizes;
  // What the Parquet reader reads the file's one column as.
  std::vector<duckdb::LogicalType> const k_varchar{
    duckdb::LogicalType{duckdb::LogicalTypeId::VARCHAR}};
  duckdb_parquet::FileMetaData metadata;
  metadata.__set_row_groups({admission_string_group(10, 100, Encoding::PLAIN),
                             admission_string_group(30, 900, Encoding::RLE_DICTIONARY)});
  auto sizes = parquet_string_sizes(metadata, k_varchar);
  REQUIRE(sizes.size() == 1);
  CHECK(sizes[0] == string_size{1000, 40});

  SECTION("a row group without the size leaves the others counted")
  {
    metadata.row_groups[1] = admission_string_group(30, std::nullopt, Encoding::PLAIN);
    CHECK(parquet_string_sizes(metadata, k_varchar)[0] == string_size{100, 10});
  }
  SECTION("encoded-only chunks state nothing")
  {
    for (auto encoding : {Encoding::PLAIN,
                          Encoding::DELTA_LENGTH_BYTE_ARRAY,
                          Encoding::DELTA_BYTE_ARRAY,
                          Encoding::RLE_DICTIONARY}) {
      metadata.__set_row_groups({admission_string_group(10, std::nullopt, encoding)});
      CHECK(parquet_string_sizes(metadata, k_varchar)[0] == string_size{});
    }
  }
  SECTION("decoded statistics work for delta-encoded strings")
  {
    metadata.__set_row_groups({admission_string_group(10, 101, Encoding::DELTA_BYTE_ARRAY)});
    CHECK(parquet_string_sizes(metadata, k_varchar)[0] == string_size{101, 10});
  }
  SECTION("empty and all-null strings are counted with zero bytes")
  {
    metadata.__set_row_groups({admission_string_group(10, 0, Encoding::PLAIN)});
    CHECK(parquet_string_sizes(metadata, k_varchar)[0] == string_size{0, 10});
  }
  SECTION("a row group without rows says nothing either way")
  {
    metadata.row_groups.push_back(admission_string_group(0, std::nullopt, Encoding::PLAIN));
    CHECK(parquet_string_sizes(metadata, k_varchar)[0] == string_size{1000, 40});
  }
  SECTION("the single leaf of a nested column is not a string column")
  {
    // LIST<VARCHAR> with one element per row, and STRUCT<x VARCHAR>: one leaf, one value per
    // row, decoded sizes stated.
    for (auto const& path : {duckdb::vector<std::string>{"tags", "list", "element"},
                             duckdb::vector<std::string>{"s", "x"}}) {
      metadata.__set_row_groups({admission_string_group(10, 100, Encoding::PLAIN, path)});
      auto const nested = parquet_string_sizes(metadata, k_varchar);
      REQUIRE(nested.size() == 1);
      CHECK(nested[0] == string_size{});
    }
  }
  SECTION("a byte array the reader does not read as a string states no string size")
  {
    // One top-level byte-array leaf with one value per row and a decoded size, which is all the
    // footer's column metadata shows. What the bytes are is in the type the reader derives from
    // the schema: a DECIMAL(38, 0) stored as a byte array decodes to 16 bytes a row whatever its
    // encoded length, a BLOB changes size when cast to VARCHAR, and `repeated binary tags (UTF8)`
    // is the one-level encoding of a LIST<VARCHAR>.
    metadata.__set_row_groups({admission_string_group(10, 10, Encoding::PLAIN)});
    CHECK(parquet_string_sizes(metadata, k_varchar)[0] == string_size{10, 10});
    std::vector<duckdb::LogicalType> const not_strings{
      duckdb::LogicalType::DECIMAL(38, 0),
      duckdb::LogicalType{duckdb::LogicalTypeId::BLOB},
      duckdb::LogicalType::LIST(duckdb::LogicalType{duckdb::LogicalTypeId::VARCHAR})};
    for (auto const& type : not_strings) {
      auto const sizes_as = parquet_string_sizes(metadata, std::vector<duckdb::LogicalType>{type});
      REQUIRE(sizes_as.size() == 1);
      CHECK(sizes_as[0] == string_size{});
    }
    // The scan's own type is checked as well: a file that holds the column as a string can sit
    // in a scan that bound it as a list from another file.
    CHECK_FALSE(
      footer_string_width(logical_type::make(type_id::LIST), 100, 10, 10, k_avg_var).has_value());
  }
  SECTION("malformed and multi-leaf metadata cannot supply a size")
  {
    CHECK(parquet_string_sizes(metadata, std::vector<duckdb::LogicalType>(2, k_varchar.front()))
            .empty());
    metadata.row_groups[1].columns.clear();
    CHECK(parquet_string_sizes(metadata, k_varchar).empty());
  }
}

TEST_CASE("Parquet admission sums a string column's size over every file of a scan",
          "[gpu_admission]")
{
  using sirius::transparent::string_size;
  using sirius::transparent::detail::combined_string_size;
  CHECK(combined_string_size({string_size{1000, 40}, string_size{110, 10}}) ==
        string_size{1110, 50});
  CHECK(combined_string_size({string_size{1000, 40}}) == string_size{1000, 40});
  // A file that states no size adds nothing; its rows are the ones admission prices at the
  // configured average.
  CHECK(combined_string_size({string_size{1000, 40}, string_size{}}) == string_size{1000, 40});
  CHECK(combined_string_size({}) == string_size{});
  // Overflowing metadata is rejected rather than wrapped into a small size.
  constexpr auto k_max = std::numeric_limits<std::uint64_t>::max();
  CHECK(combined_string_size({string_size{k_max, 1}, string_size{1, 1}}) == string_size{});
  CHECK(combined_string_size({string_size{1, k_max}, string_size{1, 1}}) == string_size{});
}

TEST_CASE("kept_side_fits compares one process's share of the kept side with its budget",
          "[admission_estimator]")
{
  constexpr uint64_t gib = uint64_t{1} << 30;
  // One process keeps the whole kept side.
  CHECK(kept_side_fits(63 * gib, 1, 64 * gib));
  CHECK_FALSE(kept_side_fits(64 * gib, 1, 64 * gib));
  CHECK(kept_side_fits(63 * gib, 0, 64 * gib));
  // Four workers each keep a quarter of a hash-exchanged kept side.
  CHECK_FALSE(kept_side_fits(120 * gib, 1, 64 * gib));
  CHECK(kept_side_fits(120 * gib, 4, 64 * gib));
  CHECK_FALSE(kept_side_fits(256 * gib, 4, 64 * gib));
  // A budget of 0 turns the kept-side build off.
  CHECK_FALSE(kept_side_fits(0, 4, 0));
}

TEST_CASE("rows_in_value_range keeps the range's share of an evenly spread column",
          "[admission_estimator]")
{
  // 92 days of a column that holds 2406: TPC-H Q4's quarter of o_orderdate.
  CHECK(rows_in_value_range(150'000'000'000, 8035, 10440, 8582, 8673) == 5'735'660'848);
  // The whole column, and a range wider than it.
  CHECK(rows_in_value_range(1000, 1, 100, 1, 100) == 1000);
  CHECK(rows_in_value_range(1000, 1, 100, -50, 500) == 1000);
  // One bound: the column's other end closes the range.
  CHECK(rows_in_value_range(1000, 1, 100, 91, 100) == 100);
  // One value, and a share that is not whole rounds up.
  CHECK(rows_in_value_range(1000, 1, 100, 7, 7) == 10);
  CHECK(rows_in_value_range(10, 1, 3, 2, 2) == 4);
  // A range outside the column, or an empty one, keeps nothing.
  CHECK(rows_in_value_range(1000, 1, 100, 101, 200) == 0);
  CHECK(rows_in_value_range(1000, 1, 100, 60, 40) == 0);
  // Bounds past 2^53 stay exact: one of eight values keeps an eighth of the rows.
  constexpr int64_t base = int64_t{1} << 53;
  CHECK(rows_in_value_range(8000, base, base + 7, base, base) == 1000);
  // A count near 2^64 stays exact and within uint64_t, where a double rounds it up to 2^64.
  constexpr uint64_t all = std::numeric_limits<uint64_t>::max();
  constexpr __int128 top = __int128{1} << 63;
  CHECK(rows_in_value_range(all, 0, top, 1, top) == all - 1);
  CHECK(rows_in_value_range(all, 0, all, 0, all) == all);
}
