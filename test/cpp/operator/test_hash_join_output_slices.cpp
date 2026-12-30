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
#include "utils/ambient_device_resource.hpp"
#include "utils/test_physical_operator.hpp"

#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>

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
#include <map>
#include <numeric>
#include <optional>
#include <set>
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

//! `left.key = right.key` over the first column of each side, outputting every left column and,
//! unless SEMI, every right column.
join_fixture make_typed_join(duckdb::JoinType join_type,
                             uint64_t hash_partition_bytes,
                             duckdb::vector<duckdb::LogicalType> const& left_types,
                             duckdb::vector<duckdb::LogicalType> const& right_types)
{
  join_fixture f;
  f.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(join_type);
  f.logical_join->types = left_types;
  if (join_type != duckdb::JoinType::SEMI) {
    f.logical_join->types.insert(
      f.logical_join->types.end(), right_types.begin(), right_types.end());
  }

  auto left_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION, sirius::from_duckdb_vec(left_types), 0);
  auto right_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION, sirius::from_duckdb_vec(right_types), 0);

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

//! `left.key = right.key` with left {key INTEGER, payload VARCHAR} and right {key INTEGER, value
//! INTEGER}. INNER and LEFT output every left and right column; SEMI outputs the left columns.
join_fixture make_join(duckdb::JoinType join_type, uint64_t hash_partition_bytes)
{
  return make_typed_join(join_type,
                         hash_partition_bytes,
                         {duckdb::LogicalType::INTEGER, duckdb::LogicalType::VARCHAR},
                         {duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER});
}

//! @p left_keys with payload "left row <i> ..." unless @p left_payloads gives them, and
//! @p right_keys with value 1000 + i.
std::vector<std::shared_ptr<cucascade::data_batch>> make_inputs(
  cucascade::memory::memory_space& space,
  nullable_keys const& left_keys,
  std::vector<int32_t> const& right_keys,
  std::vector<std::string> left_payloads = {})
{
  std::vector<int32_t> key_values;
  std::vector<bool> key_valids;
  auto payloads = std::move(left_payloads);
  for (std::size_t i = 0; i < left_keys.size(); ++i) {
    key_values.push_back(left_keys[i].value_or(0));
    key_valids.push_back(left_keys[i].has_value());
    if (payloads.size() == i) {
      payloads.push_back("left row " + std::to_string(i) + " with a longer payload");
    }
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
  //! Each task's output bytes, as cudf::row_bit_count sizes its rows.
  std::vector<int64_t> task_bytes;
  //! Each task's output rows.
  std::vector<std::size_t> task_rows;
};

void append_rows(operator_data const& output, join_output& result)
{
  auto const& batches = dynamic_cast<const pipelineable_operator_data&>(output).get_data_batches();
  result.num_batches += batches.size();
  int64_t bytes         = 0;
  std::size_t task_rows = 0;
  for (auto const& batch : batches) {
    auto const view = sirius::get_cudf_table_view(*batch);
    task_rows += view.num_rows();
    if (view.num_rows() > 0) {
      auto const bits = cudf::row_bit_count(view, default_stream());
      for (auto const row_bits : copy_column_to_host<int32_t>(bits->view())) {
        bytes += (row_bits + 7) / 8;
      }
    }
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
  result.task_bytes.push_back(bytes);
  result.task_rows.push_back(task_rows);
}

//! Runs the join's task for the inputs, then every probe range task it leaves, as the task creator
//! would.
join_output run(sirius_physical_hash_join& join,
                cucascade::memory::memory_space& space,
                nullable_keys const& left_keys,
                std::vector<int32_t> const& right_keys,
                std::vector<std::string> const& left_payloads = {})
{
  join_output result;
  append_rows(*join.execute(pipelineable_operator_data(
                              make_inputs(space, left_keys, right_keys, left_payloads)),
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
                                              std::vector<int32_t> const& right_keys,
                                              std::vector<std::string> const& left_payloads = {})
{
  scoped_no_probe_range_floor const no_floor;
  auto& space  = *get_default_gpu_space();
  auto whole   = make_join(join_type, one_slice);
  auto bounded = make_join(join_type, batch_bytes);

  bounded_and_whole result{run(*bounded.hash_join, space, left_keys, right_keys, left_payloads),
                           run(*whole.hash_join, space, left_keys, right_keys, left_payloads)};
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

//! Reads what the log files under a directory gained since the previous read.
class log_reader {
 public:
  explicit log_reader(std::filesystem::path log_dir) : _log_dir(std::move(log_dir)) {}

  std::string read_new()
  {
    (void)sirius::log::get_sink()->flush();
    std::string text;
    std::error_code ec;
    for (auto const& entry : std::filesystem::recursive_directory_iterator(_log_dir, ec)) {
      if (!entry.is_regular_file()) { continue; }
      std::ifstream in(entry.path(), std::ios::binary | std::ios::ate);
      auto const size = static_cast<std::size_t>(in.tellg());
      auto& offset    = _offsets[entry.path()];
      if (size < offset) { offset = 0; }
      std::string added(size - offset, '\0');
      in.seekg(static_cast<std::streamoff>(offset));
      in.read(added.data(), static_cast<std::streamsize>(added.size()));
      offset = size;
      text += added;
    }
    return text;
  }

 private:
  std::filesystem::path _log_dir;
  std::map<std::filesystem::path, std::size_t> _offsets;
};

bool contains(std::string const& text, std::string const& needle)
{
  return text.find(needle) != std::string::npos;
}

//! Whether every output row of the test join pairs rows with equal keys: "key|payload|key|value|".
bool keys_match(std::vector<std::string> const& rows)
{
  return std::all_of(rows.begin(), rows.end(), [](std::string const& row) {
    std::vector<std::string> cells;
    std::stringstream in(row);
    for (std::string cell; std::getline(in, cell, '|');) {
      cells.push_back(cell);
    }
    return cells.size() == 4 && cells[0] == cells[2];
  });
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

TEST_CASE("plan_output_slices takes no memory per output row for rows of one size",
          "[hash_join_output_slices]")
{
  auto& space                        = *get_default_gpu_space();
  auto const s                       = default_stream();
  constexpr cudf::size_type num_rows = 1 << 20;
  auto const batch =
    make_numeric_batch<int64_t>(space, std::vector<int64_t>(num_rows, 7), cudf::type_id::INT64);
  auto const table = sirius::get_cudf_table_view(*batch);
  std::vector<cudf::size_type> rows(num_rows);
  std::iota(rows.begin(), rows.end(), 0);
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> storage;
  auto const map = device_map(rows, storage);
  using ends     = std::vector<cudf::size_type>;

  // Running totals would take eight bytes per output row, 8 MiB here.
  sirius::test::ambient_device_resource ambient;
  ambient.install();
  SECTION("an output that fits one slice")
  {
    CHECK(sirius::op::join::plan_output_slices(table, &map, table, nullptr, 16 << 20, s) ==
          ends{num_rows});
  }
  SECTION("an output cut into slices")
  {
    // Eight bytes per row: 131,072 rows fit in 1 MiB.
    ends expected;
    for (cudf::size_type end = 1 << 17; end <= num_rows; end += 1 << 17) {
      expected.push_back(end);
    }
    CHECK(sirius::op::join::plan_output_slices(table, &map, table, nullptr, 1 << 20, s) ==
          expected);
  }
  SECTION("a slice smaller than a row takes one row")
  {
    std::unique_ptr<rmm::device_uvector<cudf::size_type>> few_storage;
    auto const few = device_map({0, 1, 2}, few_storage);
    CHECK(sirius::op::join::plan_output_slices(table, &few, table, nullptr, 4, s) == ends{1, 2, 3});
  }
  CHECK(ambient.peak_bytes() < num_rows);
}

TEST_CASE("plan_output_slices cuts fixed-width rows of two sizes by their running totals",
          "[hash_join_output_slices]")
{
  auto& space  = *get_default_gpu_space();
  auto const s = default_stream();
  auto const left_batch =
    make_numeric_batch<int32_t>(space, std::vector<int32_t>(2048, 7), cudf::type_id::INT32);
  auto const right_batch =
    make_numeric_batch<int64_t>(space, std::vector<int64_t>(3, 1), cudf::type_id::INT64);
  // The first 1,000 rows gather a BIGINT (12 bytes with the left side); the others gather its
  // NULL row, which adds a validity bit (13 bytes).
  constexpr cudf::size_type matched = 1000;
  std::vector<cudf::size_type> left_rows(2048), right_rows(2048, INT_MIN);
  std::iota(left_rows.begin(), left_rows.end(), 0);
  for (cudf::size_type i = 0; i < matched; ++i) {
    right_rows[i] = i % 3;
  }
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> left_storage, right_storage;
  auto const left_map  = device_map(left_rows, left_storage);
  auto const right_map = device_map(right_rows, right_storage);

  std::vector<cudf::size_type> expected;
  int64_t slice_bytes = 0;
  for (cudf::size_type i = 0; i < 2048; ++i) {
    auto const row_bytes = i < matched ? 12 : 13;
    if (slice_bytes + row_bytes > 4096) {
      expected.push_back(i);
      slice_bytes = 0;
    }
    slice_bytes += row_bytes;
  }
  expected.push_back(2048);
  CHECK(sirius::op::join::plan_output_slices(sirius::get_cudf_table_view(*left_batch),
                                             &left_map,
                                             sirius::get_cudf_table_view(*right_batch),
                                             &right_map,
                                             4096,
                                             s) == expected);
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

TEST_CASE("row sizes counted on the host match cudf::row_bit_count for a sliced table",
          "[hash_join_probe_ranges]")
{
  auto& space      = *get_default_gpu_space();
  auto const s     = default_stream();
  auto const batch = concatenate_batches_horizontal(
    {make_numeric_batch_with_nulls<int32_t>(
       space, {1, 2, 3, 4, 5}, {true, false, true, true, true}, cudf::type_id::INT32),
     make_string_batch(space, {"a", "bb", "ccc", "dddd", "eeeee"})},
    space);
  auto const table = cudf::slice(sirius::get_cudf_table_view(*batch), {1, 4})[0];
  int64_t bits     = 0;
  int64_t max_bits = 0;
  for (auto const row_bits : copy_column_to_host<int32_t>(cudf::row_bit_count(table, s)->view())) {
    bits += row_bits;
    max_bits = std::max<int64_t>(max_bits, row_bits);
  }
  auto const bytes = static_cast<std::size_t>((bits + 7) / 8);
  CHECK(sirius::op::join::average_row_bytes(table, s) == (bytes + 2) / 3);
  CHECK(sirius::op::join::max_row_bytes(table, s) == static_cast<std::size_t>((max_bits + 7) / 8));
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
  SECTION("a heavy row gets a range of its own") { CHECK(plan({1, 10, 1, 1}, 3) == ends{1, 2, 4}); }
  SECTION("rows without matches") { CHECK(plan({0, 0, 5, 0, 0}, 2) == ends{2, 3, 5}); }
  SECTION("each range is measured from the previous cut")
  {
    CHECK(plan({1, 10, 9}, 10) == ends{1, 2, 3});
    CHECK(plan({INT_MAX - 1, 1, 1}, std::size_t{1} << 24) == ends{1, 3});
  }
  SECTION("more matches than cudf::size_type holds")
  {
    CHECK(plan(std::vector<cudf::size_type>(4, 1 << 30), std::size_t{1} << 30) == ends{1, 2, 3, 4});
  }
  SECTION("a target beyond cudf::size_type is capped so every range fits one column")
  {
    CHECK(plan(std::vector<cudf::size_type>(3, INT_MAX / 2), std::size_t{1} << 40) == ends{2, 3});
  }
  SECTION("ranges cover every row and hold at most the target or a single row")
  {
    std::vector<cudf::size_type> counts(1000);
    for (std::size_t i = 0; i < counts.size(); ++i) {
      counts[i] = static_cast<cudf::size_type>((i * 7919) % 23 == 0 ? 50 : i % 5);
    }
    std::size_t const target = 17;
    auto const range_ends    = plan(counts, target);
    REQUIRE(!range_ends.empty());
    CHECK(range_ends.back() == static_cast<cudf::size_type>(counts.size()));
    cudf::size_type begin = 0;
    for (auto const end : range_ends) {
      REQUIRE(end > begin);
      auto const pairs = std::accumulate(counts.begin() + begin, counts.begin() + end, int64_t{0});
      CHECK((pairs <= static_cast<int64_t>(target) || end - begin == 1));
      // Each range stops only where the next row would not fit.
      if (end < static_cast<cudf::size_type>(counts.size())) {
        CHECK(pairs + counts[end] > static_cast<int64_t>(target));
      }
      begin = end;
    }
  }
}

TEST_CASE("fit_probe_rows keeps the leading probe rows whose output fits",
          "[hash_join_probe_ranges]")
{
  auto& space = *get_default_gpu_space();
  // Probe rows 0..3 hold 1,000-character strings; each matches build rows 0 and 1 (4 bytes each).
  auto const probe_batch =
    make_string_batch(space, std::vector<std::string>(4, std::string(1'000, 'p')));
  auto const build_batch = make_numeric_batch<int32_t>(space, {1, 2}, cudf::type_id::INT32);
  std::vector<cudf::size_type> probe_rows{0, 0, 1, 1, 2, 2, 3, 3};
  std::vector<cudf::size_type> build_rows{0, 1, 0, 1, 0, 1, 0, 1};
  std::unique_ptr<rmm::device_uvector<cudf::size_type>> probe_storage, build_storage;
  auto const probe_map = device_map(probe_rows, probe_storage);
  auto const build_map = device_map(build_rows, build_storage);
  auto const probe     = sirius::get_cudf_table_view(*probe_batch);
  auto const build     = sirius::get_cudf_table_view(*build_batch);
  auto const fit       = [&](std::size_t max_bytes) {
    return sirius::op::join::fit_probe_rows(
      probe, probe_map, build, build_map, 4, max_bytes, 0, false, default_stream());
  };
  // Each output row takes 1,000 characters, a string offset and an INTEGER: 1,008 bytes, so each
  // probe row's two take 2,016.
  CHECK(fit(1 << 20) == 4);
  CHECK(fit(5'000) == 2);
  CHECK(fit(2'500) == 1);
  CHECK(fit(1) == 1);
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
  // Left row 250 matches the 400 right rows with key 0; every other row matches one right row.
  // With more left rows than right rows, the INNER join probes with the left side.
  nullable_keys left_keys;
  for (int32_t i = 0; i < 500; ++i) {
    left_keys.push_back(i == 250 ? 0 : 1 + i % 9);
  }
  std::vector<int32_t> right_keys(400, 0);
  for (int32_t key = 1; key <= 9; ++key) {
    right_keys.push_back(key);
  }
  auto const output =
    check_bounded_matches_whole(duckdb::JoinType::INNER, tiny_batch, left_keys, right_keys);
  CHECK(output.whole.rows.size() == 400 + 499);
  CHECK(output.bounded.num_tasks > 1);
  CHECK(output.bounded.num_batches > output.bounded.num_tasks);
}

namespace {

constexpr uint64_t range_bytes = 64 * 1024;

//! Checks that no task of @p output gathered more than range_bytes, allowing a byte per row for the
//! validity bits a gather may add.
void check_task_bytes(join_output const& output)
{
  REQUIRE(output.task_bytes.size() == output.num_tasks);
  for (std::size_t task = 0; task < output.num_tasks; ++task) {
    INFO("task " << task << " of " << output.num_tasks << ": " << output.task_rows[task]
                 << " rows");
    CHECK(output.task_bytes[task] <= static_cast<int64_t>(range_bytes + output.task_rows[task]));
  }
}

}  // namespace

TEST_CASE("wide probe rows that match often split their probe range by output bytes",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  // 1,000 probe rows over keys 0..49 and 10 build rows per key. The first 20 probe rows carry
  // 2,000-character payloads, so a range planned by the average row holds about 400 KiB of output.
  nullable_keys left_keys;
  std::vector<std::string> payloads;
  for (int32_t i = 0; i < 1000; ++i) {
    left_keys.push_back(i % 50);
    payloads.push_back(i < 20 ? std::string(2'000, 'w') : "left row " + std::to_string(i));
  }
  std::vector<int32_t> right_keys;
  for (int32_t i = 0; i < 500; ++i) {
    right_keys.push_back(i % 50);
  }

  for (auto const join_type : {duckdb::JoinType::INNER, duckdb::JoinType::LEFT}) {
    INFO("join: " << duckdb::JoinTypeToString(join_type));
    auto const output =
      check_bounded_matches_whole(join_type, range_bytes, left_keys, right_keys, payloads);
    CHECK(output.whole.rows.size() == 1000 * 10);
    CHECK(keys_match(output.whole.rows));
    CHECK(output.bounded.num_tasks > 1);
    check_task_bytes(output.bounded);
  }
}

TEST_CASE("wide build rows that match often split their probe range by output bytes",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  // An INNER join builds its table over the smaller side: the 50 left rows, of which keys 0..4
  // carry 4,000-character payloads. The first 1,000 of the 2,000 probe rows match those, so a
  // range planned by the average row holds about 580 KiB of output.
  nullable_keys left_keys;
  std::vector<std::string> payloads;
  for (int32_t i = 0; i < 50; ++i) {
    left_keys.push_back(i);
    payloads.push_back(i < 5 ? std::string(4'000, 'w') : "left row " + std::to_string(i));
  }
  std::vector<int32_t> right_keys;
  for (int32_t i = 0; i < 2000; ++i) {
    right_keys.push_back(i < 1000 ? i % 5 : 5 + i % 45);
  }

  auto const output = check_bounded_matches_whole(
    duckdb::JoinType::INNER, range_bytes, left_keys, right_keys, payloads);
  CHECK(output.whole.rows.size() == 2000);
  CHECK(keys_match(output.whole.rows));
  CHECK(output.bounded.num_tasks > 1);
  check_task_bytes(output.bounded);
}

TEST_CASE("wide probe rows diluted by many unmatched rows still split at the default floor",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  // 100 probe rows with 16 KiB payloads match all 200 build rows: 20,000 output rows of about
  // 312.5 MiB. The 9,900 unmatched probe rows bring the average row down so far that the matches
  // alone would plan one range above the 256 MiB target.
  constexpr uint64_t target = 256ULL << 20;
  nullable_keys left_keys(10'000, 1);
  std::vector<std::string> payloads(10'000);
  for (std::size_t i = 0; i < 100; ++i) {
    left_keys[i] = 0;
    payloads[i]  = std::string(16'384, 'x');
  }
  std::vector<int32_t> const right_keys(200, 0);

  auto& space       = *get_default_gpu_space();
  auto join         = make_join(duckdb::JoinType::INNER, target);
  auto const output = run(*join.hash_join, space, left_keys, right_keys, payloads);
  CHECK(output.rows.size() == 20'000);
  CHECK(output.num_tasks > 1);
  for (std::size_t task = 0; task < output.num_tasks; ++task) {
    INFO("task " << task << " of " << output.num_tasks);
    CHECK(output.task_bytes[task] <= static_cast<int64_t>(target + output.task_rows[task]));
  }
}

namespace {

constexpr uint64_t task_target = 256ULL << 20;

struct task_bytes_output {
  std::size_t num_tasks  = 0;
  std::size_t total_rows = 0;
};

//! Joins @p num_probe_rows probe rows, each matching 100 build rows, whose payload is a dictionary
//! over @p num_keys distinct 1 KiB strings, gathering output in 512 KiB batches. Checks that each
//! task holds at most task_target bytes: three INTEGERs and a code per row, and each distinct copy
//! of the keys.
task_bytes_output run_dictionary_join(std::size_t num_probe_rows, std::size_t num_keys)
{
  auto& space       = *get_default_gpu_space();
  auto const stream = default_stream();
  std::vector<std::string> payloads(num_probe_rows);
  for (std::size_t i = 0; i < payloads.size(); ++i) {
    payloads[i] = std::to_string(i % num_keys);
    payloads[i].resize(1024, 'x');
  }
  auto const strings = make_string_batch(space, payloads);
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(cudf::dictionary::encode(sirius::get_cudf_table_view(*strings).column(0),
                                             cudf::data_type{cudf::type_id::INT32},
                                             stream));
  auto const dictionary = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                                  space,
                                                  stream,
                                                  sirius::telemetry::batch_telemetry_info{});
  auto const left       = concatenate_batches_horizontal(
    {make_numeric_batch<int32_t>(
       space, std::vector<int32_t>(payloads.size(), 0), cudf::type_id::INT32),
           dictionary},
    space);
  std::vector<int32_t> right_values(100);
  std::iota(right_values.begin(), right_values.end(), 0);
  auto const right = make_two_column_batch<int32_t, int32_t>(space,
                                                             std::vector<int32_t>(100, 0),
                                                             right_values,
                                                             cudf::type_id::INT32,
                                                             std::nullopt,
                                                             cudf::type_id::INT32);

  auto join   = make_join(duckdb::JoinType::INNER, 512ULL << 10);
  auto output = join.hash_join->execute(pipelineable_operator_data({left, right}), stream);
  task_bytes_output result;
  while (output) {
    ++result.num_tasks;
    std::size_t bytes = 0;
    std::set<char const*> key_buffers;
    for (auto const& batch :
         dynamic_cast<pipelineable_operator_data&>(*output).get_data_batches()) {
      auto const view = sirius::get_cudf_table_view(*batch);
      REQUIRE(view.column(1).type().id() == cudf::type_id::DICTIONARY32);
      auto const keys = cudf::dictionary_column_view(view.column(1)).keys();
      cudf::strings_column_view const key_strings(keys);
      if (key_buffers.insert(key_strings.chars_begin(stream)).second) {
        bytes += key_strings.chars_size(stream) + (keys.size() + 1) * sizeof(int32_t);
      }
      bytes += static_cast<std::size_t>(view.num_rows()) * 4 * sizeof(int32_t);
      result.total_rows += view.num_rows();
    }
    INFO("task " << result.num_tasks << ": " << key_buffers.size() << " key copies");
    CHECK(bytes <= task_target);
    auto next = join.hash_join->next_probe_range_task();
    if (!next) { break; }
    output = join.hash_join->execute(*next, stream);
  }
  return result;
}

}  // namespace

TEST_CASE("a task's output counts the dictionary keys each of its slices copies",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  // 4,915,200 output rows of 16 bytes, 75 MiB. Each 512 KiB batch also copies the 384 keys of
  // 1 KiB, so a single task would hold about 304 MiB.
  auto const output = run_dictionary_join(49'152, 384);
  CHECK(output.num_tasks > 1);
  CHECK(output.total_rows == 4'915'200);
}

TEST_CASE("dictionary keys larger than an output slice leave the rows half of each slice",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  // The 512 keys of 1 KiB exceed a 512 KiB slice, so each slice holds 256 KiB of rows: the 51,200
  // output rows of 16 bytes take four slices and fit in one task.
  auto const output = run_dictionary_join(512, 512);
  CHECK(output.num_tasks == 1);
  CHECK(output.total_rows == 51'200);
}

TEST_CASE("a LEFT join's task counts the validity masks its NULL padding adds",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  // 1,850,000 probe rows match none of the 2 build rows. The output takes an INTEGER per side and
  // 128 TINYINTs, 136 bytes per row, plus the validity masks the NULL padding gives the 129 build
  // columns: about 281 MiB, more than one task's 256 MiB.
  constexpr std::size_t num_probe_rows = 1'850'000;
  constexpr int num_tinyints           = 128;
  auto& space                          = *get_default_gpu_space();
  auto const stream                    = default_stream();
  duckdb::vector<duckdb::LogicalType> right_types{duckdb::LogicalType::INTEGER};
  std::vector<std::shared_ptr<cucascade::data_batch>> right_columns{
    make_numeric_batch<int32_t>(space, {0, 0}, cudf::type_id::INT32)};
  for (int i = 0; i < num_tinyints; ++i) {
    right_types.push_back(duckdb::LogicalType::TINYINT);
    right_columns.push_back(make_numeric_batch<int8_t>(space, {1, 2}, cudf::type_id::INT8));
  }
  auto const right = concatenate_batches_horizontal(right_columns, space);
  auto const left  = make_numeric_batch<int32_t>(
    space, std::vector<int32_t>(num_probe_rows, 1), cudf::type_id::INT32);

  auto join = make_typed_join(
    duckdb::JoinType::LEFT, task_target, {duckdb::LogicalType::INTEGER}, right_types);
  auto output = join.hash_join->execute(pipelineable_operator_data({left, right}), stream);
  std::size_t num_tasks  = 0;
  std::size_t total_rows = 0;
  while (output) {
    ++num_tasks;
    std::size_t bytes = 0;
    for (auto const& batch :
         dynamic_cast<pipelineable_operator_data&>(*output).get_data_batches()) {
      total_rows += sirius::get_cudf_table_view(*batch).num_rows();
      bytes += batch->to_read_only().get_data()->get_size_in_bytes();
    }
    INFO("task " << num_tasks);
    CHECK(bytes <= task_target);
    auto next = join.hash_join->next_probe_range_task();
    if (!next) { break; }
    output = join.hash_join->execute(*next, stream);
  }
  CHECK(num_tasks > 1);
  CHECK(total_rows == num_probe_rows);
}

TEST_CASE("an INNER join probing with its right side pairs the rows of each side correctly",
          "[physical_hash_join][hash_join_probe_ranges]")
{
  // 20 left rows, so the table is built over them and the 400 right rows probe it.
  nullable_keys left_keys;
  for (int32_t i = 0; i < 20; ++i) {
    left_keys.push_back(i % 10);
  }
  std::vector<int32_t> right_keys;
  for (int32_t i = 0; i < 400; ++i) {
    right_keys.push_back(i % 12);
  }
  auto const output =
    check_bounded_matches_whole(duckdb::JoinType::INNER, tiny_batch, left_keys, right_keys);
  // Each right row with a key below 10 matches 2 left rows.
  std::size_t expected = 0;
  for (auto const key : right_keys) {
    if (key < 10) { expected += 2; }
  }
  CHECK(output.whole.rows.size() == expected);
  CHECK(keys_match(output.whole.rows));
  CHECK(output.bounded.num_tasks > 1);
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
//! hash_partition_bytes, compares each with DuckDB, and checks from the log each query wrote that
//! its join ran in @p join_mode and in probe range tasks. Then checks that at the default probe
//! range floor one task gathers its output in several batches for TOP_N.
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

  auto const query_for = [&](std::string const& join) {
    return "SELECT probe.k, probe.v, build.v AS build_v FROM read_parquet('" +
           mgpu::parquet_glob(tmp / "probe") + "') AS probe " + join + " JOIN read_parquet('" +
           mgpu::parquet_glob(tmp / "build") + "') AS build ON " + condition;
  };

  {
    mgpu::scoped_log_dir const logs(tmp / "logs", "debug");
    mgpu::scoped_mgpu_env env(tmp / "sirius.yaml");
    auto con = env.make_connection();
    log_reader log(logs.path());

    {
      scoped_no_probe_range_floor const no_floor;
      for (std::string const join : {"INNER", "LEFT"}) {
        INFO("join: " << join);
        auto const query = query_for(join);
        (void)log.read_new();
        mgpu::require_gpu_matches_cpu(con, query, /*force_cpu_reference=*/true);
        auto const fresh = log.read_new();
        CHECK(contains(fresh, "Join Type: " + join + ". Join Mode: " + join_mode));
        CHECK(contains(fresh, "probe range tasks"));
        // TOP_N and LIMIT run in the join's pipeline, so they see each range task's output.
        mgpu::require_gpu_matches_cpu(con,
                                      query + " ORDER BY probe.k, probe.v, build_v LIMIT 100",
                                      /*force_cpu_reference=*/true);
        mgpu::require_gpu_matches_cpu(
          con,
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
                                     "range % 7 = 0 THEN []::VARCHAR[] ELSE ['a' || range, 'b'] "
                                     "END AS tags FROM range(400)",
                                     /*num_files=*/1);
      mgpu::require_gpu_matches_cpu(con,
                                    "SELECT probe.k, probe.v, tagged.tags FROM read_parquet('" +
                                      mgpu::parquet_glob(tmp / "probe") +
                                      "') AS probe JOIN (SELECT k, tags FROM read_parquet('" +
                                      mgpu::parquet_glob(tmp / "tags") +
                                      "') WHERE untagged) AS tagged ON probe.k = tagged.k",
                                    /*force_cpu_reference=*/true);
    }

    // At the default floor the probe batch is one range, and its task hands TOP_N its output in
    // several batches, the latest probe rows (the winners) among the later ones.
    for (std::string const join : {"INNER", "LEFT"}) {
      INFO("join at the default floor: " << join);
      (void)log.read_new();
      mgpu::require_gpu_matches_cpu(con,
                                    query_for(join) + " ORDER BY probe.v DESC, build_v LIMIT 50",
                                    /*force_cpu_reference=*/true);
      auto const fresh = log.read_new();
      CHECK(contains(fresh, "HASH_JOIN: gathering"));
      CHECK(!contains(fresh, "probe range tasks"));
    }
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
