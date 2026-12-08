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

#include "helper/type_conversions.hpp"
#include "log/logging.hpp"
#include "mgpu_test_utils.hpp"
#include "op/join/output_slices.hpp"
#include "op/join/probe_ranges.hpp"
#include "operator_test_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <cudf/dictionary/encode.hpp>
#include <cudf/table/table_view.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <sirius_config.hpp>
#include <unistd.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace duckdb;
using namespace sirius::op;
using namespace sirius::test::operator_utils;

namespace {

constexpr uint64_t one_slice  = 1ULL << 40;
constexpr uint64_t tiny_batch = 4096;

using nullable_keys = std::vector<std::optional<int32_t>>;

struct join_fixture {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius_physical_hash_join> hash_join;
};

//! `left.key = right.key` with left {key INTEGER, payload VARCHAR} and right {key INTEGER, value
//! INTEGER}. INNER and LEFT output every left and right column; SEMI outputs the left columns.
join_fixture make_join(duckdb::JoinType join_type, uint64_t hash_partition_bytes)
{
  join_fixture f;
  f.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(join_type);
  f.logical_join->types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::VARCHAR};
  if (join_type != duckdb::JoinType::SEMI) {
    f.logical_join->types.push_back(duckdb::LogicalType::INTEGER);
    f.logical_join->types.push_back(duckdb::LogicalType::INTEGER);
  }

  auto left_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                duckdb::LogicalType::VARCHAR}),
    0);
  auto right_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                duckdb::LogicalType::INTEGER}),
    0);

  duckdb::vector<duckdb::JoinCondition> conditions;
  conditions.emplace_back(
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::ExpressionType::COMPARE_EQUAL);

  f.hash_join = duckdb::make_uniq<sirius_physical_hash_join>(
    *f.logical_join,
    std::move(left_child),
    std::move(right_child),
    sirius::wrap_join_conditions(std::move(conditions)),
    join_type,
    duckdb::vector<duckdb::idx_t>{},
    duckdb::vector<duckdb::idx_t>{},
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),
    1000,
    sirius::config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES,
    dynamic_filter_publish_plan{},
    hash_partition_bytes);
  f.hash_join->operator_id              = 0;
  f.hash_join->children[0]->operator_id = 1;
  f.hash_join->children[1]->operator_id = 2;
  return f;
}

//! @p left_keys with payload "left row <i> ...", and @p right_keys with value 1000 + i.
std::vector<std::shared_ptr<cucascade::data_batch>> make_inputs(
  cucascade::memory::memory_space& space,
  nullable_keys const& left_keys,
  std::vector<int32_t> const& right_keys)
{
  std::vector<int32_t> key_values;
  std::vector<bool> key_valids;
  std::vector<std::string> payloads;
  for (std::size_t i = 0; i < left_keys.size(); ++i) {
    key_values.push_back(left_keys[i].value_or(0));
    key_valids.push_back(left_keys[i].has_value());
    payloads.push_back("left row " + std::to_string(i) + " with a longer payload");
  }
  std::vector<int32_t> right_values;
  for (std::size_t i = 0; i < right_keys.size(); ++i) {
    right_values.push_back(1000 + static_cast<int32_t>(i));
  }
  auto left = concatenate_batches_horizontal(
    {make_numeric_batch_with_nulls<int32_t>(space, key_values, key_valids, cudf::type_id::INT32),
     make_string_batch(space, payloads)},
    space);
  auto right = make_two_column_batch<int32_t, int32_t>(
    space, right_keys, right_values, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);
  return {left, right};
}

//! Keys 0..9, repeated: 20 left rows and 5 right rows per key.
nullable_keys repeated_left_keys()
{
  nullable_keys keys;
  for (int32_t i = 0; i < 200; ++i) {
    keys.push_back(i % 10);
  }
  return keys;
}

std::vector<int32_t> repeated_right_keys()
{
  std::vector<int32_t> keys;
  for (int32_t i = 0; i < 50; ++i) {
    keys.push_back(i % 10);
  }
  return keys;
}

//! The tasks a join took, its output batches, and its output rows, sorted because the order of a
//! hash join's matches is unspecified. A NULL cell renders as "NULL".
struct join_output {
  std::size_t num_tasks   = 0;
  std::size_t num_batches = 0;
  std::vector<std::string> rows;
};

void append_rows(operator_data const& output, join_output& result)
{
  auto const& batches = dynamic_cast<const pipelineable_operator_data&>(output).get_data_batches();
  result.num_batches += batches.size();
  for (auto const& batch : batches) {
    auto const view = sirius::get_cudf_table_view(*batch);
    std::vector<std::string> rows(view.num_rows());
    for (cudf::size_type col = 0; col < view.num_columns(); ++col) {
      auto const valids = copy_validity_to_host(view.column(col));
      std::vector<std::string> cells;
      if (col == 1) {
        cells = copy_column_to_host<std::string>(view.column(col));
      } else {
        for (auto const value : copy_column_to_host<int32_t>(view.column(col))) {
          cells.push_back(std::to_string(value));
        }
      }
      for (std::size_t row = 0; row < rows.size(); ++row) {
        rows[row] += (valids[row] ? cells[row] : std::string{"NULL"}) + "|";
      }
    }
    result.rows.insert(result.rows.end(), rows.begin(), rows.end());
  }
}

//! Runs the join's task for the inputs, then every probe range task it leaves, as the task creator
//! would.
join_output run(sirius_physical_hash_join& join,
                cucascade::memory::memory_space& space,
                nullable_keys const& left_keys,
                std::vector<int32_t> const& right_keys)
{
  join_output result;
  append_rows(*join.execute(pipelineable_operator_data(make_inputs(space, left_keys, right_keys)),
                            default_stream()),
              result);
  result.num_tasks = 1;
  while (auto range_task = join.next_probe_range_task()) {
    append_rows(*join.execute(*range_task, default_stream()), result);
    ++result.num_tasks;
  }
  std::sort(result.rows.begin(), result.rows.end());
  return result;
}

//! Lets probe ranges hold as little as `hash_partition_bytes` of output while in scope.
struct scoped_no_probe_range_floor {
  scoped_no_probe_range_floor()
  {
    sirius_physical_hash_join::set_min_probe_range_bytes_for_testing(0);
  }
  ~scoped_no_probe_range_floor()
  {
    sirius_physical_hash_join::set_min_probe_range_bytes_for_testing(
      sirius_physical_hash_join::default_min_probe_range_bytes);
  }
  scoped_no_probe_range_floor(scoped_no_probe_range_floor const&)            = delete;
  scoped_no_probe_range_floor& operator=(scoped_no_probe_range_floor const&) = delete;
};

struct bounded_and_whole {
  join_output bounded;
  join_output whole;
};

//! Runs @p join_type over the inputs with @p batch_bytes and with no bound, and checks that both
//! give the same rows and that the unbounded join takes one task and one batch.
bounded_and_whole check_bounded_matches_whole(duckdb::JoinType join_type,
                                              uint64_t batch_bytes,
                                              nullable_keys const& left_keys,
                                              std::vector<int32_t> const& right_keys)
{
  scoped_no_probe_range_floor const no_floor;
  auto& space  = *get_default_gpu_space();
  auto whole   = make_join(join_type, one_slice);
  auto bounded = make_join(join_type, batch_bytes);

  bounded_and_whole result{run(*bounded.hash_join, space, left_keys, right_keys),
                           run(*whole.hash_join, space, left_keys, right_keys)};
  REQUIRE(result.whole.num_tasks == 1);
  REQUIRE(result.whole.num_batches == 1);
  CHECK(result.bounded.rows == result.whole.rows);
  CHECK(bounded.hash_join->next_probe_range_task() == nullptr);
  return result;
}

std::vector<cudf::size_type> plan(std::vector<cudf::size_type> const& counts,
                                  std::size_t pairs_per_range)
{
  auto const stream = default_stream();
  rmm::device_uvector<cudf::size_type> device_counts(counts.size(), stream);
  REQUIRE(cudaMemcpyAsync(device_counts.data(),
                          counts.data(),
                          counts.size() * sizeof(cudf::size_type),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  return sirius::op::join::plan_probe_ranges(device_counts, pairs_per_range, stream);
}

bool log_dir_contains(std::filesystem::path const& log_dir, std::string const& needle)
{
  (void)sirius::log::get_sink()->flush();
  std::error_code ec;
  for (auto const& entry : std::filesystem::recursive_directory_iterator(log_dir, ec)) {
    if (!entry.is_regular_file()) { continue; }
    std::ifstream in(entry.path());
    std::stringstream contents;
    contents << in.rdbuf();
    if (contents.str().find(needle) != std::string::npos) { return true; }
  }
  return false;
}

}  // namespace

namespace {

//! A gather map on the device; the returned view is valid while @p storage lives.
cudf::column_view device_map(std::vector<cudf::size_type> const& rows,
                             std::unique_ptr<rmm::device_uvector<cudf::size_type>>& storage)
{
  auto const stream = default_stream();
  storage           = std::make_unique<rmm::device_uvector<cudf::size_type>>(rows.size(), stream);
  REQUIRE(cudaMemcpyAsync(storage->data(),
                          rows.data(),
                          rows.size() * sizeof(cudf::size_type),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  stream.sync();
  return cudf::column_view(cudf::data_type{cudf::type_id::INT32},
                           static_cast<cudf::size_type>(rows.size()),
                           storage->data(),
                           nullptr,
                           0);
}

}  // namespace

TEST_CASE("plan_output_slices sizes slices by the rows each output row gathers",
          "[hash_join_output_slices]")
{
  auto& space = *get_default_gpu_space();
  // Right row 0 holds a 10,000-character string; the other right rows hold one character.
  std::vector<std::string> right_values(10, "x");
  right_values[0]        = std::string(10'000, 'w');
  auto const right_batch = make_string_batch(space, right_values);
  auto const left_batch =
    make_numeric_batch<int32_t>(space, std::vector<int32_t>(100, 7), cudf::type_id::INT32);
  auto const left  = sirius::get_cudf_table_view(*left_batch);
  auto const right = sirius::get_cudf_table_view(*right_batch);

  // Output rows 0..9 gather the wide right row (a hot key); rows 10..99 gather narrow ones.
  std::vector<cudf::size_type> left_rows(100), right_rows(100);
  for (cudf::size_type i = 0; i < 100; ++i) {
    left_rows[i]  = i;
    right_rows[i] = i < 10 ? 0 : 1 + i % 9;
  }
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> left_storage, right_storage;
  auto const left_map  = device_map(left_rows, left_storage);
  auto const right_map = device_map(right_rows, right_storage);
  auto const stream    = default_stream();
  using ends           = std::vector<cudf::size_type>;

  SECTION("every wide row gets a slice of its own and the narrow rows share one")
  {
    CHECK(sirius::op::join::plan_output_slices(left, &left_map, right, &right_map, 4096, stream) ==
          ends{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100});
  }
  SECTION("an output within the bound is one slice")
  {
    CHECK(sirius::op::join::plan_output_slices(
            left, &left_map, right, &right_map, 1 << 20, stream) == ends{100});
  }
  SECTION("a side without a map adds no bytes")
  {
    CHECK(sirius::op::join::plan_output_slices(left, &left_map, right, nullptr, 4096, stream) ==
          ends{100});
  }
  SECTION("an unmatched row adds only a NULL row for its missing side")
  {
    std::vector<cudf::size_type> unmatched(100, INT_MIN);
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> unmatched_storage;
    auto const unmatched_map = device_map(unmatched, unmatched_storage);
    CHECK(sirius::op::join::plan_output_slices(
            left, &left_map, right, &unmatched_map, 4096, stream) == ends{100});
  }
  SECTION("a target below every row gives each row its own slice")
  {
    auto const slices =
      sirius::op::join::plan_output_slices(left, &left_map, right, &right_map, 1, stream);
    ends expected(100);
    std::iota(expected.begin(), expected.end(), 1);
    CHECK(slices == expected);
  }
}

TEST_CASE("plan_output_slices measures each slice from the previous cut",
          "[hash_join_output_slices]")
{
  auto& space = *get_default_gpu_space();
  // Three 40,000-byte rows at a 65,536-byte target: no two fit together.
  auto const right_batch =
    make_string_batch(space, std::vector<std::string>(3, std::string(40'000, 'x')));
  auto const left_batch = make_numeric_batch<int32_t>(space, {0, 1, 2}, cudf::type_id::INT32);
  std::vector<cudf::size_type> rows{0, 1, 2};
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> left_storage, right_storage;
  auto const left_map  = device_map(rows, left_storage);
  auto const right_map = device_map(rows, right_storage);
  CHECK(sirius::op::join::plan_output_slices(sirius::get_cudf_table_view(*left_batch),
                                             &left_map,
                                             sirius::get_cudf_table_view(*right_batch),
                                             &right_map,
                                             65'536,
                                             default_stream()) ==
        std::vector<cudf::size_type>{1, 2, 3});
}

TEST_CASE("plan_output_slices sizes a dictionary column by its codes and its keys",
          "[hash_join_output_slices]")
{
  auto& space  = *get_default_gpu_space();
  auto const s = default_stream();
  // 100 rows over 10 distinct 1,000-character keys: about 10,000 key bytes and 4 bytes per code.
  std::vector<std::string> values(100);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = std::string(1'000, static_cast<char>('a' + i % 10));
  }
  auto const strings    = make_string_batch(space, values);
  auto const dictionary = cudf::dictionary::encode(
    sirius::get_cudf_table_view(*strings).column(0), cudf::data_type{cudf::type_id::INT32}, s);
  cudf::table_view const right({dictionary->view()});
  auto const left_batch =
    make_numeric_batch<int32_t>(space, std::vector<int32_t>(100, 7), cudf::type_id::INT32);
  std::vector<cudf::size_type> rows(100);
  std::iota(rows.begin(), rows.end(), 0);
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> left_storage, right_storage;
  auto const left_map  = device_map(rows, left_storage);
  auto const right_map = device_map(rows, right_storage);
  auto const left      = sirius::get_cudf_table_view(*left_batch);
  using ends           = std::vector<cudf::size_type>;

  // The codes of all 100 rows fit in 1 KiB, so only the keys could split them.
  CHECK(sirius::op::join::plan_output_slices(left, &left_map, right, &right_map, 1 << 20, s) ==
        ends{100});
  // The keys exceed a 400-byte target, leaving half of it: 25 rows of 8 bytes.
  CHECK(sirius::op::join::plan_output_slices(left, &left_map, right, &right_map, 400, s) ==
        ends{25, 50, 75, 100});
  // The 10,040 key bytes and a row fit in 10,440 bytes, so the rows get the 400 left: 50 rows.
  CHECK(sirius::op::join::plan_output_slices(left, &left_map, right, &right_map, 10'440, s) ==
        ends{50, 100});
}

TEST_CASE("plan_output_slices counts the NULL row an unmatched outer-join row gathers",
          "[hash_join_output_slices]")
{
  auto& space  = *get_default_gpu_space();
  auto const s = default_stream();
  auto const left_batch =
    make_numeric_batch<int32_t>(space, std::vector<int32_t>(2048, 7), cudf::type_id::INT32);
  auto const right_batch =
    make_numeric_batch<int64_t>(space, std::vector<int64_t>(3, 1), cudf::type_id::INT64);
  std::vector<cudf::size_type> left_rows(2048);
  std::iota(left_rows.begin(), left_rows.end(), 0);
  std::vector<cudf::size_type> unmatched(2048, INT_MIN);
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> left_storage, right_storage;
  auto const left_map  = device_map(left_rows, left_storage);
  auto const right_map = device_map(unmatched, right_storage);
  // Each row takes 4 left bytes and a NULL BIGINT slot with its validity bit: 13 bytes, so 315 rows
  // fit in 4,096 bytes.
  auto const slices =
    sirius::op::join::plan_output_slices(sirius::get_cudf_table_view(*left_batch),
                                         &left_map,
                                         sirius::get_cudf_table_view(*right_batch),
                                         &right_map,
                                         4096,
                                         s);
  REQUIRE(slices.size() == 7);
  CHECK(slices.front() == 315);
  CHECK(slices.back() == 2048);
}

TEST_CASE("average_row_bytes counts a dictionary column by its codes", "[hash_join_probe_ranges]")
{
  auto& space  = *get_default_gpu_space();
  auto const s = default_stream();
  auto const strings =
    make_string_batch(space, std::vector<std::string>(100, std::string(1'000, 'k')));
  auto const dictionary = cudf::dictionary::encode(
    sirius::get_cudf_table_view(*strings).column(0), cudf::data_type{cudf::type_id::INT32}, s);
  CHECK(sirius::op::join::average_row_bytes(cudf::table_view({dictionary->view()}), s) == 4);
}

TEST_CASE("plan_probe_ranges splits probe rows by their matches", "[hash_join_probe_ranges]")
{
  using ends = std::vector<cudf::size_type>;

  SECTION("no probe rows") { CHECK(plan({}, 3).empty()); }
  SECTION("all matches in one range") { CHECK(plan({1, 2, 0, 3}, 6) == ends{4}); }
  SECTION("equal counts")
  {
    CHECK(plan(std::vector<cudf::size_type>(10, 1), 3) == ends{3, 6, 9, 10});
  }
  SECTION("a heavy row shares a range only with rows after it")
  {
    CHECK(plan({1, 10, 1, 1}, 3) == ends{1, 3, 4});
  }
  SECTION("rows without matches") { CHECK(plan({0, 0, 5, 0, 0}, 2) == ends{2, 5}); }
  SECTION("more matches than cudf::size_type holds")
  {
    CHECK(plan(std::vector<cudf::size_type>(4, 1 << 30), std::size_t{1} << 30) == ends{1, 2, 3, 4});
  }
}

TEST_CASE(
  "an INNER probe batch with more matches than hash_partition_bytes is joined in range tasks",
  "[physical_hash_join][hash_join_probe_ranges]")
{
  auto const output = check_bounded_matches_whole(
    duckdb::JoinType::INNER, tiny_batch, repeated_left_keys(), repeated_right_keys());
  CHECK(output.whole.rows.size() == 200 * 5);
  CHECK(output.bounded.num_tasks > 1);
}

TEST_CASE("a small hash_partition_bytes does not split a join below the probe range floor",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  auto& space       = *get_default_gpu_space();
  auto join         = make_join(duckdb::JoinType::INNER, tiny_batch);
  auto const output = run(*join.hash_join, space, repeated_left_keys(), repeated_right_keys());
  CHECK(output.num_tasks == 1);
  CHECK(output.rows.size() == 200 * 5);
}

TEST_CASE("LEFT probe range tasks pad each unmatched row once",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  // Keys 10 and 11 have no right rows.
  nullable_keys left_keys;
  for (int32_t i = 0; i < 240; ++i) {
    left_keys.push_back(i % 12);
  }
  auto const output = check_bounded_matches_whole(
    duckdb::JoinType::LEFT, tiny_batch, left_keys, repeated_right_keys());
  CHECK(output.whole.rows.size() == 200 * 5 + 40);
  CHECK(std::count_if(output.whole.rows.begin(),
                      output.whole.rows.end(),
                      [](std::string const& row) { return row.ends_with("|NULL|NULL|"); }) == 40);
  CHECK(output.bounded.num_tasks > 1);
}

TEST_CASE("probe range tasks drop NULL keys from INNER and keep them in LEFT",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  auto left_keys = repeated_left_keys();
  for (std::size_t i = 0; i < left_keys.size(); i += 7) {
    left_keys[i] = std::nullopt;
  }
  auto const null_keys =
    static_cast<std::size_t>(std::count(left_keys.begin(), left_keys.end(), std::nullopt));

  SECTION("INNER")
  {
    auto const output = check_bounded_matches_whole(
      duckdb::JoinType::INNER, tiny_batch, left_keys, repeated_right_keys());
    CHECK(output.whole.rows.size() == (200 - null_keys) * 5);
    CHECK(output.bounded.num_tasks > 1);
  }
  SECTION("LEFT")
  {
    auto const output = check_bounded_matches_whole(
      duckdb::JoinType::LEFT, tiny_batch, left_keys, repeated_right_keys());
    CHECK(output.whole.rows.size() == (200 - null_keys) * 5 + null_keys);
    CHECK(output.bounded.num_tasks > 1);
  }
}

TEST_CASE("probe range tasks handle a join without matches",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  std::vector<int32_t> const unmatched_right_keys = {100, 101, 102};

  SECTION("INNER emits one empty batch")
  {
    auto const output = check_bounded_matches_whole(
      duckdb::JoinType::INNER, tiny_batch, repeated_left_keys(), unmatched_right_keys);
    CHECK(output.whole.rows.empty());
    CHECK(output.bounded.num_tasks == 1);
    CHECK(output.bounded.num_batches == 1);
  }
  SECTION("LEFT pads every left row")
  {
    auto const output = check_bounded_matches_whole(
      duckdb::JoinType::LEFT, tiny_batch, repeated_left_keys(), unmatched_right_keys);
    CHECK(output.whole.rows.size() == 200);
    CHECK(output.bounded.num_tasks > 1);
  }
}

TEST_CASE("a probe row with more matches than a range gets its output gathered in slices",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  // Left row 50 matches the 400 right rows with key 0; every other row matches one right row.
  nullable_keys left_keys;
  for (int32_t i = 0; i < 100; ++i) {
    left_keys.push_back(i == 50 ? 0 : 1 + i % 9);
  }
  std::vector<int32_t> right_keys(400, 0);
  for (int32_t key = 1; key <= 9; ++key) {
    right_keys.push_back(key);
  }
  auto const output =
    check_bounded_matches_whole(duckdb::JoinType::INNER, tiny_batch, left_keys, right_keys);
  CHECK(output.whole.rows.size() == 400 + 99);
  CHECK(output.bounded.num_tasks > 1);
  CHECK(output.bounded.num_batches > output.bounded.num_tasks);
}

TEST_CASE("SEMI join output slices gather only the left side",
          "[physical_hash_join][hash_join_output_slices]")
{
  auto const output = check_bounded_matches_whole(
    duckdb::JoinType::SEMI, 512, repeated_left_keys(), repeated_right_keys());
  CHECK(output.whole.rows.size() == 200);
  CHECK(output.bounded.num_tasks == 1);
  CHECK(output.bounded.num_batches > 1);
}

namespace {

//! Runs `probe <join> build ON <condition>` for INNER and LEFT on one GPU with a 64 KiB
//! hash_partition_bytes, compares each with DuckDB, and checks that the join ran in @p join_mode
//! and in probe range tasks.
void check_probe_ranges_match_duckdb(std::string const& tag,
                                     std::string const& condition,
                                     std::string const& join_mode)
{
  namespace fs   = std::filesystem;
  namespace mgpu = sirius::test::mgpu;

  auto const tmp = fs::temp_directory_path() /
                   ("sirius-join-probe-ranges-" + tag + "-" + std::to_string(::getpid()));
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  // A small build side with 10 rows per key, so each probe row matches up to 10 build rows. Probe
  // keys 40..49 have no build rows, and every 13th probe key is NULL.
  mgpu::generate_parquet_surface(
    tmp / "build", "SELECT range % 40 AS k, range AS v FROM range(400)", /*num_files=*/1);
  mgpu::generate_parquet_surface(
    tmp / "probe",
    "SELECT CASE WHEN range % 13 = 0 THEN NULL ELSE range % 50 END AS k, range AS v "
    "FROM range(4000)",
    /*num_files=*/1);

  mgpu::mgpu_env_params params{};
  params.num_gpus             = 1;
  params.hash_partition_bytes = 64 * 1024;
  write_mgpu_yaml(tmp / "sirius.yaml", params);

  {
    scoped_no_probe_range_floor const no_floor;
    mgpu::scoped_log_dir const logs(tmp / "logs", "debug");
    mgpu::scoped_mgpu_env env(tmp / "sirius.yaml");
    auto con = env.make_connection();

    for (std::string const join : {"", "LEFT"}) {
      INFO("join: " << (join.empty() ? "INNER" : join));
      auto const query = "SELECT probe.k, probe.v, build.v AS build_v FROM read_parquet('" +
                         mgpu::parquet_glob(tmp / "probe") + "') AS probe " + join +
                         " JOIN read_parquet('" + mgpu::parquet_glob(tmp / "build") +
                         "') AS build ON " + condition;
      mgpu::require_gpu_matches_cpu(con, query, /*force_cpu_reference=*/true);
      // TOP_N and LIMIT run in the join's pipeline, so they see each range task's output slices.
      mgpu::require_gpu_matches_cpu(
        con, query + " ORDER BY probe.k, probe.v, build_v LIMIT 100", /*force_cpu_reference=*/true);
      mgpu::require_gpu_matches_cpu(con,
                                    query + " ORDER BY build_v DESC NULLS FIRST, probe.v LIMIT 50",
                                    /*force_cpu_reference=*/true);
      mgpu::require_gpu_matches_cpu(con,
                                    "SELECT count(*) FROM (" + query + " LIMIT 1000)",
                                    /*force_cpu_reference=*/true);
    }

    // A GPU filter that keeps only empty lists leaves a VARCHAR[] payload whose strings have no
    // rows.
    mgpu::generate_parquet_surface(tmp / "tags",
                                   "SELECT range % 40 AS k, range % 7 = 0 AS untagged, CASE WHEN "
                                   "range % 7 = 0 THEN []::VARCHAR[] ELSE ['a' || range, 'b'] END "
                                   "AS tags FROM range(400)",
                                   /*num_files=*/1);
    mgpu::require_gpu_matches_cpu(
      con,
      "SELECT probe.k, probe.v, tagged.tags FROM read_parquet('" +
        mgpu::parquet_glob(tmp / "probe") + "') AS probe JOIN (SELECT k, tags FROM read_parquet('" +
        mgpu::parquet_glob(tmp / "tags") + "') WHERE untagged) AS tagged ON probe.k = tagged.k",
      /*force_cpu_reference=*/true);

    CHECK(log_dir_contains(logs.path(), "Join Mode: " + join_mode));
    CHECK(log_dir_contains(logs.path(), "probe range tasks"));
  }
  fs::remove_all(tmp, ec);
}

}  // namespace

TEST_CASE("BUILD_PROBE probe range tasks match DuckDB", "[hash_join_probe_ranges][gpu_execution]")
{
  check_probe_ranges_match_duckdb("build-probe", "probe.k = build.k", "BUILD_PROBE");
}

TEST_CASE("MIXED_JOIN probe range tasks match DuckDB", "[hash_join_probe_ranges][gpu_execution]")
{
  check_probe_ranges_match_duckdb(
    "mixed", "probe.k = build.k AND probe.v % 400 > build.v", "MIXED_JOIN");
}
