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

#include "helper/type_conversions.hpp"
#include "operator_test_utils.hpp"
#include "utils/log_test_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <rmm/cuda_stream.hpp>

#include <catch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <op/sirius_physical_order.hpp>
#include <op/sirius_physical_passthrough_sink.hpp>
#include <pipeline/sirius_pipeline.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sirius::op;
using sirius::op::operator_data;
using sirius::op::pipelineable_operator_data;
using namespace cucascade;
using namespace cucascade::memory;
using namespace sirius::test::operator_utils;

namespace {

duckdb::BoundOrderByNode make_order(
  duckdb::idx_t col_idx,
  duckdb::LogicalType type,
  duckdb::OrderType dir         = duckdb::OrderType::ASCENDING,
  duckdb::OrderByNullType nulls = duckdb::OrderByNullType::NULLS_LAST)
{
  return duckdb::BoundOrderByNode(
    dir, nulls, duckdb::make_uniq<duckdb::BoundReferenceExpression>(std::move(type), col_idx));
}

std::shared_ptr<data_batch> make_1col_batch(memory_space& space, const std::vector<int64_t>& vals)
{
  return make_numeric_batch<int64_t>(space, vals, cudf::type_id::INT64);
}

std::shared_ptr<data_batch> make_2col_batch(memory_space& space,
                                            const std::vector<int64_t>& col0,
                                            const std::vector<int64_t>& col1)
{
  return make_two_column_batch<int64_t, int64_t>(
    space, col0, col1, cudf::type_id::INT64, std::nullopt);
}

std::shared_ptr<data_batch> make_3col_batch(memory_space& space,
                                            const std::vector<int64_t>& col0,
                                            const std::vector<int64_t>& col1,
                                            const std::vector<int64_t>& col2)
{
  auto mr     = get_resource_ref(space);
  auto stream = default_stream();
  auto size   = static_cast<cudf::size_type>(col0.size());

  auto make_col = [&](const std::vector<int64_t>& vals) {
    auto col = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT64}, size, cudf::mask_state::UNALLOCATED, stream, mr);
    cudaMemcpy(col->mutable_view().data<int64_t>(),
               vals.data(),
               sizeof(int64_t) * vals.size(),
               cudaMemcpyHostToDevice);
    return col;
  };

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(make_col(col0));
  cols.push_back(make_col(col1));
  cols.push_back(make_col(col2));
  auto table = std::make_unique<cudf::table>(std::move(cols));

  auto gpu_repr =
    std::make_unique<gpu_table_representation>(std::move(table), space, cudf::get_default_stream());
  auto batch_id = ::sirius::get_next_batch_id();
  return data_batch::make(batch_id, std::move(gpu_repr));
}

}  // namespace

// ---------------------------------------------------------------------------
// 1-column tests
// ---------------------------------------------------------------------------

TEST_CASE("sirius_physical_order sorts 1 column ascending", "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  auto batch = make_1col_batch(*space, {5, 1, 9, 3, 7, 2, 8});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));

  duckdb::vector<duckdb::idx_t> projections{0};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  auto out = op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);

  auto table = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  auto col0 = copy_column_to_host<int64_t>(table.column(0));

  std::vector<int64_t> expected{1, 2, 3, 5, 7, 8, 9};
  REQUIRE(col0 == expected);
}

TEST_CASE("sirius_physical_order sorts 1 column descending", "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  auto batch = make_1col_batch(*space, {5, 1, 9, 3, 7, 2, 8});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::DESCENDING));

  duckdb::vector<duckdb::idx_t> projections{0};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  auto out = op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);

  auto table = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  auto col0 = copy_column_to_host<int64_t>(table.column(0));

  std::vector<int64_t> expected{9, 8, 7, 5, 3, 2, 1};
  REQUIRE(col0 == expected);
}

// ---------------------------------------------------------------------------
// 2-column tests
// ---------------------------------------------------------------------------

TEST_CASE("sirius_physical_order sorts by col0, returns both columns", "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  //                          col0           col1 (payload)
  auto batch = make_2col_batch(*space, {3, 1, 4, 1, 5}, {30, 10, 40, 11, 50});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));

  duckdb::vector<duckdb::idx_t> projections{0, 1};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  auto out = op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);

  auto view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  auto out_c0 = copy_column_to_host<int64_t>(view.column(0));
  auto out_c1 = copy_column_to_host<int64_t>(view.column(1));

  // Stable sort not guaranteed — only check order keys are sorted
  REQUIRE(std::is_sorted(out_c0.begin(), out_c0.end()));
  REQUIRE(out_c0.size() == 5);
  REQUIRE(out_c1.size() == 5);
}

TEST_CASE("sirius_physical_order sorts by 2 keys (asc, desc)", "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  //                          col0           col1
  auto batch = make_2col_batch(*space, {2, 2, 1, 1, 3}, {10, 20, 30, 40, 50});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));
  orders.push_back(make_order(
    1, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::DESCENDING));

  duckdb::vector<duckdb::idx_t> projections{0, 1};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  auto out = op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);

  auto view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  auto out_c0 = copy_column_to_host<int64_t>(view.column(0));
  auto out_c1 = copy_column_to_host<int64_t>(view.column(1));

  // Expected: (1,40), (1,30), (2,20), (2,10), (3,50)
  std::vector<int64_t> expected_c0{1, 1, 2, 2, 3};
  std::vector<int64_t> expected_c1{40, 30, 20, 10, 50};
  REQUIRE(out_c0 == expected_c0);
  REQUIRE(out_c1 == expected_c1);
}

TEST_CASE("sirius_physical_order projects only col1 when sorting by col0", "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  auto batch = make_2col_batch(*space, {3, 1, 2}, {30, 10, 20});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));

  // Only project col1 (payload), not col0 (sort key)
  duckdb::vector<duckdb::idx_t> projections{1};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  auto out = op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);

  auto view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  REQUIRE(view.num_columns() == 1);

  auto out_c0 = copy_column_to_host<int64_t>(view.column(0));
  std::vector<int64_t> expected{10, 20, 30};
  REQUIRE(out_c0 == expected);
}

// ---------------------------------------------------------------------------
// 3-column tests
// ---------------------------------------------------------------------------

TEST_CASE("sirius_physical_order 3 columns, sort by col0 asc, return all", "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  auto batch = make_3col_batch(*space, {3, 1, 2}, {30, 10, 20}, {300, 100, 200});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));

  duckdb::vector<duckdb::idx_t> projections{0, 1, 2};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  auto out = op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);

  auto view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  auto out_c0 = copy_column_to_host<int64_t>(view.column(0));
  auto out_c1 = copy_column_to_host<int64_t>(view.column(1));
  auto out_c2 = copy_column_to_host<int64_t>(view.column(2));

  REQUIRE(out_c0 == std::vector<int64_t>{1, 2, 3});
  REQUIRE(out_c1 == std::vector<int64_t>{10, 20, 30});
  REQUIRE(out_c2 == std::vector<int64_t>{100, 200, 300});
}

TEST_CASE("sirius_physical_order 3 columns, sort by col0 asc + col1 desc, return all",
          "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  //  col0  col1  col2
  //   1     20   100
  //   1     10   200
  //   2     30   300
  //   2     40   400
  //   3     50   500
  auto batch =
    make_3col_batch(*space, {1, 1, 2, 2, 3}, {20, 10, 30, 40, 50}, {100, 200, 300, 400, 500});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));
  orders.push_back(make_order(
    1, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::DESCENDING));

  duckdb::vector<duckdb::idx_t> projections{0, 1, 2};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  auto out = op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);

  auto view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  auto out_c0 = copy_column_to_host<int64_t>(view.column(0));
  auto out_c1 = copy_column_to_host<int64_t>(view.column(1));
  auto out_c2 = copy_column_to_host<int64_t>(view.column(2));

  // Expected: (1,20,100), (1,10,200), (2,40,400), (2,30,300), (3,50,500)
  REQUIRE(out_c0 == std::vector<int64_t>{1, 1, 2, 2, 3});
  REQUIRE(out_c1 == std::vector<int64_t>{20, 10, 40, 30, 50});
  REQUIRE(out_c2 == std::vector<int64_t>{100, 200, 400, 300, 500});
}

TEST_CASE("sirius_physical_order 3 columns, sort by col0, project col1 and col2 only",
          "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  auto batch = make_3col_batch(*space, {3, 1, 2}, {30, 10, 20}, {300, 100, 200});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));

  duckdb::vector<duckdb::idx_t> projections{1, 2};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  auto out = op.execute(pipelineable_operator_data({batch}), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);

  auto view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  REQUIRE(view.num_columns() == 2);

  auto out_c0 = copy_column_to_host<int64_t>(view.column(0));
  auto out_c1 = copy_column_to_host<int64_t>(view.column(1));

  REQUIRE(out_c0 == std::vector<int64_t>{10, 20, 30});
  REQUIRE(out_c1 == std::vector<int64_t>{100, 200, 300});
}

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

TEST_CASE("sirius_physical_order handles multiple batches", "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  auto batch1 = make_1col_batch(*space, {5, 3, 1});
  auto batch2 = make_1col_batch(*space, {4, 2, 6});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));

  duckdb::vector<duckdb::idx_t> projections{0};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  auto out = op.execute(pipelineable_operator_data({batch1, batch2}), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 2);

  // Each batch is independently sorted
  auto t1 = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  auto col1 = copy_column_to_host<int64_t>(t1.column(0));
  REQUIRE(col1 == std::vector<int64_t>{1, 3, 5});

  auto t2 = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[1]);
  auto col2 = copy_column_to_host<int64_t>(t2.column(0));
  REQUIRE(col2 == std::vector<int64_t>{2, 4, 6});
}

TEST_CASE("sirius_physical_order handles null input batches", "[physical_order]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  auto batch = make_1col_batch(*space, {3, 1, 2});

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));

  duckdb::vector<duckdb::idx_t> projections{0};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  std::vector<std::shared_ptr<data_batch>> inputs{nullptr, batch, nullptr};
  auto out = op.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);

  auto table = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches()[0]);
  auto col0 = copy_column_to_host<int64_t>(table.column(0));
  REQUIRE(col0 == std::vector<int64_t>{1, 2, 3});
}

TEST_CASE("sirius_physical_order returns empty for all-null inputs", "[physical_order]")
{
  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));

  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(
    0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::ASCENDING));

  duckdb::vector<duckdb::idx_t> projections{0};

  sirius_physical_order op(
    sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);

  std::vector<std::shared_ptr<data_batch>> inputs{nullptr, nullptr};
  auto out = op.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().empty());
}

// ---------------------------------------------------------------------------
// Run coalescing: which batches form one sorted run
// ---------------------------------------------------------------------------

namespace {

using parked_batch = sirius_physical_order::parked_batch;

parked_batch parked(uint64_t id, std::size_t bytes, std::size_t rows, int device = 0)
{
  return parked_batch{.id = id, .bytes = bytes, .rows = rows, .device = device};
}

sort_run_limits limits_of(std::size_t bytes)
{
  sort_run_limits limits;
  limits.max_run_bytes = bytes;
  return limits;
}

std::vector<std::size_t> indices(std::initializer_list<std::size_t> values) { return values; }

}  // namespace

TEST_CASE("sirius_physical_order run planning waits for a full group", "[physical_order][coalesce]")
{
  std::vector<parked_batch> batches{parked(1, 40, 4), parked(2, 40, 4)};
  // 80 of 100 bytes: more may arrive, so no group yet.
  CHECK(sirius_physical_order::plan_next_run(batches, limits_of(100), false, false).empty());
  // The producer finished: the remainder is one group.
  CHECK(sirius_physical_order::plan_next_run(batches, limits_of(100), false, true) ==
        indices({0, 1}));
  // Nothing parked.
  CHECK(sirius_physical_order::plan_next_run({}, limits_of(100), false, true).empty());
}

TEST_CASE("sirius_physical_order run planning closes a group at the byte limit",
          "[physical_order][coalesce]")
{
  // The third batch would take the group past the limit: it starts the next group.
  std::vector<parked_batch> batches{parked(1, 40, 4), parked(2, 40, 4), parked(3, 40, 4)};
  CHECK(sirius_physical_order::plan_next_run(batches, limits_of(100), false, false) ==
        indices({0, 1}));
  // A group that reaches the limit exactly is complete without waiting for another batch.
  CHECK(sirius_physical_order::plan_next_run(batches, limits_of(80), false, false) ==
        indices({0, 1}));
  // A batch larger than the limit is a group of one.
  std::vector<parked_batch> big{parked(1, 500, 4), parked(2, 10, 1)};
  CHECK(sirius_physical_order::plan_next_run(big, limits_of(100), false, false) == indices({0}));
  // A small batch followed by an oversized one: the small one closes alone.
  std::vector<parked_batch> small_big{parked(1, 10, 1), parked(2, 500, 4)};
  CHECK(sirius_physical_order::plan_next_run(small_big, limits_of(100), false, false) ==
        indices({0}));
}

TEST_CASE("sirius_physical_order run planning respects the row and string limits",
          "[physical_order][coalesce]")
{
  auto limits         = limits_of(1000);
  limits.max_run_rows = 10;
  std::vector<parked_batch> batches{parked(1, 10, 6), parked(2, 10, 3), parked(3, 10, 2)};
  // 6 + 3 rows fit, 2 more do not.
  CHECK(sirius_physical_order::plan_next_run(batches, limits, false, false) == indices({0, 1}));
  // An unknown row count does not close a group; execute() checks the real tables.
  std::vector<parked_batch> unknown{
    parked_batch{.id = 1, .bytes = 10, .rows = std::nullopt, .device = 0}, parked(2, 10, 3)};
  CHECK(sirius_physical_order::plan_next_run(unknown, limits, false, false).empty());

  // With a string column the decoded bytes of a group stay within the string limit.
  auto string_limits                    = limits_of(1000);
  string_limits.max_string_column_bytes = 50;
  std::vector<parked_batch> strings{parked(1, 30, 1), parked(2, 30, 1)};
  CHECK(sirius_physical_order::plan_next_run(strings, string_limits, true, false) == indices({0}));
  CHECK(sirius_physical_order::plan_next_run(strings, string_limits, false, false).empty());
}

TEST_CASE("sirius_physical_order run planning groups batches by device",
          "[physical_order][coalesce]")
{
  // Device 0 and device 1 alternate; device 1 fills first.
  std::vector<parked_batch> batches{parked(1, 30, 1, 0),
                                    parked(2, 60, 1, 1),
                                    parked(3, 30, 1, 0),
                                    parked(4, 60, 1, 1),
                                    parked(5, 30, 1, -1)};
  CHECK(sirius_physical_order::plan_next_run(batches, limits_of(100), false, false) ==
        indices({1}));
  // At the end the remainder is packed in repository order, whatever its device.
  std::vector<parked_batch> tail{parked(1, 30, 1, 0), parked(3, 30, 1, 1), parked(5, 30, 1, -1)};
  CHECK(sirius_physical_order::plan_next_run(tail, limits_of(100), false, false).empty());
  CHECK(sirius_physical_order::plan_next_run(tail, limits_of(100), false, true) ==
        indices({0, 1, 2}));
  CHECK(sirius_physical_order::plan_next_run(tail, limits_of(70), false, true) == indices({0, 1}));
}

TEST_CASE("sirius_physical_order run planning consumes every batch exactly once",
          "[physical_order][coalesce]")
{
  // Drain a mixed repository the way the task creator does and check the partition of the ids.
  std::vector<parked_batch> remaining;
  for (uint64_t id = 0; id < 97; ++id) {
    remaining.push_back(parked(id, 7 + (id * 13) % 50, 1 + id % 9, static_cast<int>(id % 3) - 1));
  }
  auto limits         = limits_of(120);
  limits.max_run_rows = 40;
  std::vector<uint64_t> claimed;
  std::size_t groups = 0;
  while (!remaining.empty()) {
    auto const group = sirius_physical_order::plan_next_run(remaining, limits, false, true);
    REQUIRE_FALSE(group.empty());
    std::size_t bytes = 0;
    std::size_t rows  = 0;
    for (auto const index : group) {
      bytes += remaining[index].bytes;
      rows += *remaining[index].rows;
      claimed.push_back(remaining[index].id);
    }
    if (group.size() > 1) {
      CHECK(bytes <= limits.max_run_bytes);
      CHECK(rows <= limits.max_run_rows);
    }
    for (auto it = group.rbegin(); it != group.rend(); ++it) {
      remaining.erase(remaining.begin() + static_cast<std::ptrdiff_t>(*it));
    }
    ++groups;
  }
  std::sort(claimed.begin(), claimed.end());
  REQUIRE(claimed.size() == 97);
  for (uint64_t id = 0; id < 97; ++id) {
    CHECK(claimed[id] == id);
  }
  CHECK(groups < 97);
}

TEST_CASE("sirius_physical_order run planning bounds strings by their own bytes",
          "[physical_order][coalesce]")
{
  auto limits                    = limits_of(1000);
  limits.max_string_column_bytes = 100;
  auto const with_strings        = [](uint64_t id, std::size_t bytes, std::size_t string_bytes) {
    auto batch         = parked(id, bytes, 10);
    batch.string_bytes = string_bytes;
    return batch;
  };
  // 300 decoded bytes each, 40 of them characters: two batches fit under the string limit, the
  // third starts the next group.
  std::vector<parked_batch> batches{
    with_strings(1, 300, 40), with_strings(2, 300, 40), with_strings(3, 300, 40)};
  CHECK(sirius_physical_order::plan_next_run(batches, limits, true, false) == indices({0, 1}));
  // Without a string column the bound does not apply and the byte limit closes the group.
  CHECK(sirius_physical_order::plan_next_run(batches, limits, false, false).empty());
  CHECK(sirius_physical_order::plan_next_run(batches, limits, false, true) == indices({0, 1, 2}));
  // A group that reaches the string limit exactly is complete.
  std::vector<parked_batch> exact{with_strings(1, 300, 50), with_strings(2, 300, 50)};
  CHECK(sirius_physical_order::plan_next_run(exact, limits, true, false) == indices({0, 1}));
  // A batch without a bound of its own counts with all its bytes.
  std::vector<parked_batch> unbounded{with_strings(1, 300, 40), parked(2, 300, 10)};
  CHECK(sirius_physical_order::plan_next_run(unbounded, limits, true, false) == indices({0}));
}

TEST_CASE("sirius_physical_order run planning holds a group back while its GPU sorts enough",
          "[physical_order][coalesce]")
{
  auto limits                 = limits_of(100);
  limits.max_concurrent_bytes = 200;
  std::vector<parked_batch> batches{parked(1, 60, 1, 0), parked(2, 60, 1, 0), parked(3, 60, 1, 0)};

  using sorting = sirius_physical_order::sorting_bytes_by_device;
  // Nothing sorting, or room for the group: it is claimed.
  CHECK(sirius_physical_order::plan_next_run(batches, limits, false, false, sorting{}) ==
        indices({0}));
  CHECK(sirius_physical_order::plan_next_run(batches, limits, false, false, sorting{{0, 140}}) ==
        indices({0}));
  // No room on device 0: its group waits, also when the producer has finished.
  CHECK(
    sirius_physical_order::plan_next_run(batches, limits, false, false, sorting{{0, 141}}).empty());
  CHECK(
    sirius_physical_order::plan_next_run(batches, limits, false, true, sorting{{0, 141}}).empty());
  // What another device sorts does not count.
  CHECK(sirius_physical_order::plan_next_run(batches, limits, false, false, sorting{{1, 500}}) ==
        indices({0}));
  // A device that is not sorting takes a group larger than the limit.
  std::vector<parked_batch> big{parked(1, 900, 1, 0)};
  CHECK(sirius_physical_order::plan_next_run(big, limits, false, false, sorting{{0, 0}}) ==
        indices({0}));
  CHECK(sirius_physical_order::plan_next_run(big, limits, false, false, sorting{{0, 1}}).empty());

  // The group of a busy device is passed over for the complete group of another one.
  std::vector<parked_batch> two_devices{parked(1, 60, 1, 0),
                                        parked(2, 60, 1, 0),
                                        parked(3, 60, 1, 1),
                                        parked(4, 60, 1, 0),
                                        parked(5, 60, 1, 1)};
  CHECK(sirius_physical_order::plan_next_run(
          two_devices, limits, false, false, sorting{{0, 190}}) == indices({2}));
  // Without the limit what a device sorts does not matter.
  CHECK(sirius_physical_order::plan_next_run(
          two_devices, limits_of(100), false, false, sorting{{0, 190}}) == indices({0}));

  // The tail counts against the device holding most of it.
  std::vector<parked_batch> tail{parked(1, 30, 1, 0), parked(2, 40, 1, 1), parked(3, 20, 1, -1)};
  CHECK(sirius_physical_order::run_device(tail, {0, 1, 2}) == 1);
  CHECK(sirius_physical_order::run_device(tail, {2}) == -1);
  CHECK(sirius_physical_order::plan_next_run(tail, limits, false, true, sorting{{1, 150}}).empty());
  CHECK(sirius_physical_order::plan_next_run(tail, limits, false, true, sorting{{0, 150}}) ==
        indices({0, 1, 2}));

  // A group with no batch on a GPU gets its GPU when its task is created: it needs room beside
  // the GPU that sorts the most.
  std::vector<parked_batch> spilled{parked(1, 60, 1, -1), parked(2, 60, 1, -1)};
  CHECK(sirius_physical_order::plan_next_run(spilled, limits, false, false, sorting{}) ==
        indices({0}));
  CHECK(sirius_physical_order::plan_next_run(
          spilled, limits, false, false, sorting{{0, 140}, {1, 20}}) == indices({0}));
  CHECK(
    sirius_physical_order::plan_next_run(spilled, limits, false, false, sorting{{0, 20}, {1, 141}})
      .empty());
  // Until its task runs, what was claimed there counts against every GPU.
  CHECK(
    sirius_physical_order::plan_next_run(spilled, limits, false, false, sorting{{-1, 100}, {0, 41}})
      .empty());
  CHECK(sirius_physical_order::plan_next_run(
          spilled, limits, false, false, sorting{{-1, 100}, {0, 40}}) == indices({0}));
  CHECK(sirius_physical_order::plan_next_run(batches, limits, false, false, sorting{{-1, 141}})
          .empty());
  CHECK(sirius_physical_order::plan_next_run(
          batches, limits, false, false, sorting{{-1, 100}, {0, 40}, {1, 500}}) == indices({0}));
}

TEST_CASE("sirius_physical_order run limits from the engine sizes", "[physical_order][coalesce]")
{
  auto const gib = std::size_t{1} << 30;
  // Two full runs at a time: a run is half the share, the share bounds the sorts running at
  // once, and the producer is held back at twice the share of every GPU.
  auto const limits = sirius::op::make_sort_run_limits(80 * gib, 1, 8, 0.25, 2, true);
  REQUIRE(limits);
  CHECK(limits->max_run_bytes == 10 * gib);
  CHECK(limits->max_concurrent_bytes == 20 * gib);
  CHECK(limits->max_backlog_bytes == 40 * gib);
  CHECK(limits->gpu_bytes == 80 * gib);
  CHECK(sirius::op::make_sort_run_limits(80 * gib, 4, 8, 0.25, 2, true)->max_backlog_bytes ==
        160 * gib);
  // The backlog limit exceeds what the groups still being filled can hold (one per GPU and one
  // for batches that are not on a GPU), so a complete group exists whenever it is reached.
  for (std::size_t gpus : {1, 2, 4, 8}) {
    for (std::size_t runs : {1, 2, 8}) {
      auto const l = sirius::op::make_sort_run_limits(80 * gib, gpus, 8, 0.25, runs, true);
      REQUIRE(l);
      CHECK(l->max_backlog_bytes >= (gpus + 1) * l->max_run_bytes);
    }
  }
  // 0 concurrent runs: one run per executor thread, no bound on the sorts running at once.
  auto const per_thread = sirius::op::make_sort_run_limits(80 * gib, 1, 8, 0.25, 0, false);
  REQUIRE(per_thread);
  CHECK(per_thread->max_run_bytes == 20 * gib / 8);
  CHECK(per_thread->max_concurrent_bytes == 0);
  CHECK(per_thread->max_backlog_bytes == 0);
  // No backpressure: the producer is never held back, whatever the concurrency.
  CHECK(sirius::op::make_sort_run_limits(80 * gib, 1, 8, 0.25, 2, false)->max_backlog_bytes == 0);
  // A run would be empty.
  CHECK_FALSE(sirius::op::make_sort_run_limits(0, 1, 8, 0.25, 2, true));
  CHECK_FALSE(sirius::op::make_sort_run_limits(4, 1, 8, 0.25, 2, true));
}

TEST_CASE("sirius_physical_order bytes per row that are not string characters",
          "[physical_order][coalesce]")
{
  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::INTEGER));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::VARCHAR));
  auto const logical = sirius::from_duckdb_vec(std::move(types));
  // 8 + 4 and a 32-bit offset per string.
  CHECK(sirius_physical_order::non_character_row_bytes(logical, {}) == 16);
  // A narrower physical carrier counts at its own width, a wider one at the logical width.
  CHECK(sirius_physical_order::non_character_row_bytes(logical,
                                                       {cudf::data_type{cudf::type_id::INT32},
                                                        cudf::data_type{cudf::type_id::INT64},
                                                        cudf::data_type{cudf::type_id::STRING}}) ==
        12);
}

TEST_CASE("sirius_physical_order coalescing sorts a task's batches as one run",
          "[physical_order][coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  auto make_op = [](sort_run_limits limits) {
    duckdb::vector<duckdb::LogicalType> types;
    types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
    types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
    duckdb::vector<duckdb::BoundOrderByNode> orders;
    orders.push_back(make_order(
      0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT), duckdb::OrderType::DESCENDING));
    duckdb::vector<duckdb::idx_t> projections{0, 1};
    auto op = std::make_unique<sirius_physical_order>(
      sirius::from_duckdb_vec(std::move(types)), std::move(orders), std::move(projections), 0);
    op->enable_run_coalescing(limits);
    return op;
  };
  auto make_input = [&] {
    return std::vector<std::shared_ptr<data_batch>>{
      make_2col_batch(*space, {5, 3, 1}, {50, 30, 10}),
      nullptr,
      make_2col_batch(*space, {4, 2, 6}, {40, 20, 60}),
      make_2col_batch(*space, {9, 0}, {90, 0})};
  };
  auto column = [](const operator_data& out, std::size_t batch, cudf::size_type col) {
    auto table = sirius::get_cudf_table_view(
      *dynamic_cast<const pipelineable_operator_data&>(out).get_data_batches()[batch]);
    return copy_column_to_host<int64_t>(table.column(col));
  };

  SECTION("one run when the limits allow")
  {
    auto op  = make_op(limits_of(1 << 20));
    auto out = op->execute(pipelineable_operator_data(make_input()), cudf::get_default_stream());
    REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);
    CHECK(column(*out, 0, 0) == std::vector<int64_t>{9, 6, 5, 4, 3, 2, 1, 0});
    // The payload follows its key.
    CHECK(column(*out, 0, 1) == std::vector<int64_t>{90, 60, 50, 40, 30, 20, 10, 0});
    auto const counters = op->counters();
    CHECK(counters.tasks == 1);
    CHECK(counters.input_batches == 3);
    CHECK(counters.runs == 1);
    CHECK(counters.concatenated_bytes > 0);
  }

  SECTION("the row limit splits the task into several runs")
  {
    auto limits         = limits_of(1 << 20);
    limits.max_run_rows = 6;
    auto op             = make_op(limits);
    auto out = op->execute(pipelineable_operator_data(make_input()), cudf::get_default_stream());
    // 3 + 3 rows, then 2: every row is in exactly one run and every run is sorted.
    REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 2);
    CHECK(column(*out, 0, 0) == std::vector<int64_t>{6, 5, 4, 3, 2, 1});
    CHECK(column(*out, 1, 0) == std::vector<int64_t>{9, 0});
    CHECK(op->counters().input_batches == 3);
    CHECK(op->counters().runs == 2);
  }

  SECTION("a single batch is sorted without a concatenation")
  {
    auto op = make_op(limits_of(1 << 20));
    auto out =
      op->execute(pipelineable_operator_data({make_2col_batch(*space, {2, 3, 1}, {20, 30, 10})}),
                  cudf::get_default_stream());
    REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 1);
    CHECK(column(*out, 0, 0) == std::vector<int64_t>{3, 2, 1});
    CHECK(op->counters().runs == 1);
    CHECK(op->counters().concatenated_bytes == 0);
  }

  SECTION("batches with different column types are separate runs")
  {
    auto op = make_op(limits_of(1 << 20));
    std::vector<std::shared_ptr<data_batch>> mixed{
      make_2col_batch(*space, {2, 3, 1}, {20, 30, 10}),
      make_two_column_batch<int64_t, int32_t>(*space, {7, 8}, {70, 80}, cudf::type_id::INT32)};
    auto out = op->execute(pipelineable_operator_data(mixed), cudf::get_default_stream());
    REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 2);
    CHECK(column(*out, 0, 0) == std::vector<int64_t>{3, 2, 1});
    CHECK(column(*out, 1, 0) == std::vector<int64_t>{8, 7});
    CHECK(op->counters().concatenated_bytes == 0);
  }

  SECTION("no input batch leaves no run")
  {
    auto op = make_op(limits_of(1 << 20));
    std::vector<std::shared_ptr<data_batch>> inputs{nullptr, nullptr};
    auto out = op->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
    CHECK(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().empty());
    CHECK(op->counters().tasks == 1);
    CHECK(op->counters().runs == 0);
  }
}

TEST_CASE("sirius_physical_order per batch counts one run for every input batch",
          "[physical_order][coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT)));
  sirius_physical_order op(sirius::from_duckdb_vec(std::move(types)),
                           std::move(orders),
                           duckdb::vector<duckdb::idx_t>{0},
                           0);
  REQUIRE_FALSE(op.run_coalescing_enabled());

  auto out = op.execute(pipelineable_operator_data(
                          {make_1col_batch(*space, {5, 3, 1}), make_1col_batch(*space, {4, 2})}),
                        cudf::get_default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*out).get_data_batches().size() == 2);
  auto const counters = op.counters();
  CHECK(counters.tasks == 1);
  CHECK(counters.input_batches == 2);
  CHECK(counters.runs == 2);
  CHECK(counters.concatenated_bytes == 0);
}

TEST_CASE("sirius_physical_order rejects a zero run size", "[physical_order][coalesce]")
{
  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT)));
  sirius_physical_order op(sirius::from_duckdb_vec(std::move(types)),
                           std::move(orders),
                           duckdb::vector<duckdb::idx_t>{0},
                           0);
  CHECK_FALSE(op.run_coalescing_enabled());
  CHECK_THROWS_AS(op.enable_run_coalescing(sort_run_limits{}), std::invalid_argument);
  CHECK_FALSE(op.run_coalescing_enabled());
}

// ---------------------------------------------------------------------------
// Run coalescing: the input port
// ---------------------------------------------------------------------------

namespace {

duckdb::vector<sirius::logical_type> bigint_schema()
{
  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  return sirius::from_duckdb_vec(types);
}

duckdb::vector<duckdb::BoundOrderByNode> ascending_key()
{
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(make_order(0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT)));
  return orders;
}

/// The pipeline that produces a sort's input; the test says when it has finished.
class producer_pipeline final : public sirius::pipeline::sirius_pipeline {
 public:
  producer_pipeline() : sirius_pipeline{sirius::pipeline::pipeline_build_context{nullptr}} {}
  [[nodiscard]] bool is_pipeline_finished() const override { return finished; }
  bool finished = false;
};

/// A coalescing ORDER_BY over one BIGINT column, ascending, with the input port repository wiring
/// gives it: the repository that the PASSTHROUGH_SINK ending the producer pipeline fills.
struct coalescing_sort {
  explicit coalescing_sort(sort_run_limits limits)
    : coalescing_sort(limits, bigint_schema(), ascending_key(), duckdb::vector<duckdb::idx_t>{0})
  {
  }

  /// The same over the columns @p schema, sorted on @p keys.
  coalescing_sort(sort_run_limits limits,
                  duckdb::vector<sirius::logical_type> schema,
                  duckdb::vector<duckdb::BoundOrderByNode> keys,
                  duckdb::vector<duckdb::idx_t> projections)
    : producer_sink(schema, 0, "default"), op(schema, std::move(keys), std::move(projections), 0)
  {
    op.enable_run_coalescing(limits);
    sirius::pipeline::sirius_pipeline_build_state state;
    state.add_pipeline_operator(*producer, producer_sink);
    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = op.input_barrier_for(producer_sink);
    port->repo         = &repo;
    port->src_pipeline = producer;
    port->residency    = op.input_residency_policy("default");
    op.add_port("default", std::move(port));
  }

  /// The batches of a task input, in input order.
  static const std::vector<std::shared_ptr<data_batch>>& batches_of(const operator_data& input)
  {
    return dynamic_cast<const pipelineable_operator_data&>(input).get_data_batches();
  }

  /// Runs the task of @p input and returns the first column of its only run.
  std::vector<int64_t> sorted_run(const operator_data& input)
  {
    auto out = op.execute(input, cudf::get_default_stream());
    REQUIRE(batches_of(*out).size() == 1);
    return copy_column_to_host<int64_t>(
      sirius::get_cudf_table_view(*batches_of(*out).front()).column(0));
  }

  cucascade::shared_data_repository repo;
  std::shared_ptr<producer_pipeline> producer = std::make_shared<producer_pipeline>();
  sirius_physical_passthrough_sink producer_sink;
  sirius_physical_order op;
};

}  // namespace

TEST_CASE("sirius_physical_order coalescing claims a group of parked batches once it is complete",
          "[physical_order][coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  // Six rows make a run; the byte limit closes no group here.
  auto limits         = limits_of(std::size_t{1} << 30);
  limits.max_run_rows = 6;
  coalescing_sort sort(limits);
  auto& op = sort.op;

  // Nothing parked: the sort waits for the head of its producer's pipeline.
  auto hint = op.get_next_task_hint();
  REQUIRE(hint);
  CHECK(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(hint->producer == &sort.producer_sink);
  CHECK(op.get_next_task_input_data() == nullptr);

  // Half a run: more may arrive.
  auto first_half = make_1col_batch(*space, {5, 1, 9});
  op.push_data_batch("default", first_half);
  hint = op.get_next_task_hint();
  REQUIRE(hint);
  CHECK(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(op.get_next_task_input_data() == nullptr);
  CHECK(sort.repo.total_size() == 1);

  // The run is complete while the producer is still running.
  auto second_half = make_1col_batch(*space, {4, 8, 2});
  op.push_data_batch("default", second_half);
  hint = op.get_next_task_hint();
  REQUIRE(hint);
  CHECK(hint->hint == TaskCreationHint::READY);
  CHECK(hint->producer == &op);

  // A later batch belongs to the next run.
  auto remainder = make_1col_batch(*space, {7, 3});
  op.push_data_batch("default", remainder);
  auto first = op.get_next_task_input_data();
  REQUIRE(first);
  REQUIRE(coalescing_sort::batches_of(*first).size() == 2);
  CHECK(coalescing_sort::batches_of(*first)[0].get() == first_half.get());
  CHECK(coalescing_sort::batches_of(*first)[1].get() == second_half.get());
  // The sort reads its input on the GPU.
  CHECK(dynamic_cast<const pipelineable_operator_data&>(*first).materializes_on_gpu());
  CHECK(sort.repo.total_size() == 1);
  hint = op.get_next_task_hint();
  REQUIRE(hint);
  CHECK(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(op.get_next_task_input_data() == nullptr);

  // Nothing more will arrive: what is left is the last run.
  sort.producer->finished = true;
  hint                    = op.get_next_task_hint();
  REQUIRE(hint);
  CHECK(hint->hint == TaskCreationHint::READY);
  auto last = op.get_next_task_input_data();
  REQUIRE(last);
  REQUIRE(coalescing_sort::batches_of(*last).size() == 1);
  CHECK(coalescing_sort::batches_of(*last)[0].get() == remainder.get());
  CHECK(sort.repo.total_size() == 0);
  CHECK_FALSE(op.get_next_task_hint().has_value());
  CHECK(op.get_next_task_input_data() == nullptr);

  // Each claimed group is sorted as one run.
  CHECK(sort.sorted_run(*first) == std::vector<int64_t>{1, 2, 4, 5, 8, 9});
  CHECK(sort.sorted_run(*last) == std::vector<int64_t>{3, 7});
  auto const counters = op.counters();
  CHECK(counters.tasks == 2);
  CHECK(counters.input_batches == 3);
  CHECK(counters.runs == 2);
  CHECK(counters.concatenated_bytes > 0);
}

TEST_CASE("sirius_physical_order coalescing starts a run only within what its GPU may sort at once",
          "[physical_order][coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  // Every batch is a full run, and no run fits beside one that is being sorted.
  auto limits                 = limits_of(std::size_t{1} << 30);
  limits.max_run_rows         = 3;
  limits.max_concurrent_bytes = 1;
  coalescing_sort sort(limits);
  auto& op = sort.op;
  op.push_data_batch("default", make_1col_batch(*space, {3, 1, 2}));
  op.push_data_batch("default", make_1col_batch(*space, {6, 4, 5}));

  // A GPU that sorts nothing takes a run of any size.
  auto first = op.get_next_task_input_data();
  REQUIRE(first);
  REQUIRE(coalescing_sort::batches_of(*first).size() == 1);

  // The second run waits for the first one's task, also once the producer has finished.
  CHECK(op.get_next_task_input_data() == nullptr);
  auto hint = op.get_next_task_hint();
  REQUIRE(hint);
  CHECK(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  sort.producer->finished = true;
  CHECK_FALSE(op.get_next_task_hint().has_value());
  CHECK(op.get_next_task_input_data() == nullptr);
  CHECK(sort.repo.total_size() == 1);

  // The task runs on a copy of its batch that has another ID, as a task retried on another GPU
  // does. Its claim is still the one filed when the batch was claimed.
  auto const& claimed = dynamic_cast<const pipelineable_operator_data&>(*first);
  auto const original = claimed.get_data_batches().front()->get_batch_id();
  auto const moved    = claimed.with_batches_preserving_rows({make_1col_batch(*space, {3, 1, 2})});
  REQUIRE(moved->get_data_batches().front()->get_batch_id() != original);
  REQUIRE(moved->original_batch_ids() == std::vector<std::uint64_t>{original});
  CHECK(sort.sorted_run(*moved) == std::vector<int64_t>{1, 2, 3});

  // The finished task released its claim: the second run may be sorted.
  hint = op.get_next_task_hint();
  REQUIRE(hint);
  CHECK(hint->hint == TaskCreationHint::READY);
  auto second = op.get_next_task_input_data();
  REQUIRE(second);
  CHECK(sort.repo.total_size() == 0);
  CHECK(sort.sorted_run(*second) == std::vector<int64_t>{4, 5, 6});
}

TEST_CASE("sirius_physical_order retries a claimed group as separate runs and releases its claim",
          "[physical_order][coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);

  auto limits                 = limits_of(std::size_t{1} << 30);
  limits.max_run_rows         = 6;
  limits.max_concurrent_bytes = 1;
  coalescing_sort sort(limits);
  auto& op = sort.op;
  op.push_data_batch("default", make_1col_batch(*space, {5, 1, 9}));
  op.push_data_batch("default", make_1col_batch(*space, {4, 8, 2}));
  op.push_data_batch("default", make_1col_batch(*space, {7, 3, 6}));
  op.push_data_batch("default", make_1col_batch(*space, {10, 12, 11}));
  auto input = op.get_next_task_input_data();
  REQUIRE(input);
  REQUIRE(coalescing_sort::batches_of(*input).size() == 2);
  CHECK(op.get_next_task_input_data() == nullptr);

  input->set_delivery({.original_task_id = 1, .retry_count = 1});
  auto output         = op.execute(*input, cudf::get_default_stream());
  auto const& batches = coalescing_sort::batches_of(*output);
  REQUIRE(batches.size() == 2);
  CHECK(copy_column_to_host<int64_t>(sirius::get_cudf_table_view(*batches[0]).column(0)) ==
        std::vector<int64_t>{1, 5, 9});
  CHECK(copy_column_to_host<int64_t>(sirius::get_cudf_table_view(*batches[1]).column(0)) ==
        std::vector<int64_t>{2, 4, 8});
  CHECK(op.counters().concatenated_bytes == 0);
  REQUIRE(op.get_next_task_input_data());
}

TEST_CASE("sirius_physical_order counts a spilled group against the GPU that sorts it",
          "[physical_order][coalesce]")
{
  tiered_memory_fixture fixture;
  REQUIRE(fixture.setup());
  rmm::cuda_stream stream;  // the GPU -> HOST conversion needs a stream of its own

  // Every batch is a full run, and no run fits beside one that is being sorted.
  auto limits                 = limits_of(1);
  limits.max_concurrent_bytes = 1;
  coalescing_sort sort(limits);
  auto& op           = sort.op;
  auto const spilled = fixture.make_host_batch(stream);
  op.push_data_batch("default", spilled);
  op.push_data_batch("default", fixture.make_gpu_batch(stream));

  // The spilled batch is claimed where it is: on no GPU.
  auto first = op.get_next_task_input_data();
  REQUIRE(first);
  REQUIRE(coalescing_sort::batches_of(*first).size() == 1);
  CHECK(coalescing_sort::batches_of(*first)[0].get() == spilled.get());
  // Its task may be sent to any GPU, so the run that is on a GPU waits for it.
  CHECK(op.get_next_task_input_data() == nullptr);

  // The task runs on another GPU: this one may sort its own run.
  op.place_claim(spilled->get_batch_id(), fixture.gpu0->get_device_id() + 1);
  auto second = op.get_next_task_input_data();
  REQUIRE(second);
  CHECK(sort.repo.total_size() == 0);
}

TEST_CASE("sirius_physical_order sizes a first task for the encoded sort of narrow rows",
          "[physical_order][coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);
  auto const estimate = [](
                          sirius_physical_order const& op, std::size_t batches, std::size_t bytes) {
    return op.no_history_peak_memory_estimate({.num_batches = batches, .bytes = bytes});
  };
  constexpr std::size_t rows  = 1000;
  constexpr std::size_t bytes = 1 << 20;
  std::vector<int64_t> values(rows);
  std::iota(values.begin(), values.end(), 0);

  // One 64-bit key, which cuDF radix-sorts itself: the concatenation, the sort's scratch and the
  // sorted copy, whatever the row width.
  coalescing_sort one_key(limits_of(std::size_t{1} << 30));
  one_key.op.push_data_batch("default", make_1col_batch(*space, values));
  CHECK(estimate(one_key.op, 2, bytes) == 3 * bytes);
  CHECK(estimate(one_key.op, 1, bytes) == 2 * bytes);

  // Two keys, which the encoded sort takes at 32 bytes a row.
  duckdb::vector<duckdb::LogicalType> types;
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  types.push_back(duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT));
  duckdb::vector<duckdb::BoundOrderByNode> keys;
  keys.push_back(make_order(0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT)));
  keys.push_back(make_order(1, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT)));
  coalescing_sort two_keys(limits_of(std::size_t{1} << 30),
                           sirius::from_duckdb_vec(types),
                           std::move(keys),
                           duckdb::vector<duckdb::idx_t>{0, 1});
  // No batch measured yet: the row width is not known.
  CHECK(estimate(two_keys.op, 2, bytes) == 3 * bytes);
  auto const batch       = make_2col_batch(*space, values, values);
  auto const batch_bytes = batch->to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
  two_keys.op.push_data_batch("default", batch);
  // The task's rows at the width measured, and the encoded sort's memory for them: more than
  // the input for rows of two BIGINT columns.
  auto const task_rows = (bytes * rows + batch_bytes - 1) / batch_bytes;
  auto const encoded   = 32 * task_rows;
  REQUIRE(encoded > bytes);
  CHECK(estimate(two_keys.op, 2, bytes) == 2 * bytes + encoded);
  CHECK(estimate(two_keys.op, 1, bytes) == bytes + encoded);

  // The encoded sort takes at most a quarter of the GPU: past that cuDF sorts, as for one key.
  auto const sort_under = [&](std::size_t gpu_bytes) {
    duckdb::vector<duckdb::BoundOrderByNode> both;
    both.push_back(make_order(0, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT)));
    both.push_back(make_order(1, duckdb::LogicalType(duckdb::LogicalTypeId::BIGINT)));
    auto limits      = limits_of(std::size_t{1} << 30);
    limits.gpu_bytes = gpu_bytes;
    auto sort        = std::make_unique<coalescing_sort>(
      limits, sirius::from_duckdb_vec(types), std::move(both), duckdb::vector<duckdb::idx_t>{0, 1});
    sort->op.push_data_batch("default", make_2col_batch(*space, values, values));
    return sort;
  };
  CHECK(estimate(sort_under(4 * encoded)->op, 2, bytes) == 2 * bytes + encoded);
  CHECK(estimate(sort_under(4 * encoded - 1)->op, 2, bytes) == 3 * bytes);
}

TEST_CASE("sirius_physical_order reports a backlog of unsorted input", "[physical_order][coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);
  auto batch       = make_1col_batch(*space, {5, 1, 9, 3});
  auto const bytes = batch->to_read_only().get_data()->get_uncompressed_data_size_in_bytes();
  REQUIRE(bytes > 0);

  SECTION("never without a backlog limit")
  {
    coalescing_sort sort(limits_of(std::size_t{1} << 30));
    CHECK_FALSE(sort.op.runs_ahead_of_producer());
    sort.op.push_data_batch("default", batch);
    sort.producer->mark_task_created();
    CHECK_FALSE(sort.op.input_backlogged("default"));
  }

  SECTION("the parked batches and the producer's unfinished tasks count against the limit")
  {
    auto limits              = limits_of(std::size_t{1} << 30);
    limits.max_backlog_bytes = 2 * bytes;
    coalescing_sort sort(limits);
    auto& op = sort.op;
    CHECK(op.runs_ahead_of_producer());

    // Nothing waits.
    CHECK_FALSE(op.input_backlogged("default"));
    // One batch is half the limit.
    op.push_data_batch("default", batch);
    CHECK_FALSE(op.input_backlogged("default"));
    // A producer task that has not finished delivers about one more batch of the average size.
    sort.producer->mark_task_created();
    CHECK(op.input_backlogged("default"));
    // A producer that has finished is not held back.
    sort.producer->finished = true;
    CHECK_FALSE(op.input_backlogged("default"));
  }
}

TEST_CASE("sirius_physical_order input port policy follows the sort mode",
          "[physical_order][coalesce]")
{
  sirius_physical_passthrough_sink sink(bigint_schema(), 0, "default");
  test_physical_operator projection(SiriusPhysicalOperatorType::PROJECTION, bigint_schema(), 0);
  input_stats const one_batch{.num_batches = 1, .bytes = 100};
  input_stats const three_batches{.num_batches = 3, .bytes = 100};

  SECTION("per batch")
  {
    sirius_physical_order op(bigint_schema(), ascending_key(), duckdb::vector<duckdb::idx_t>{0}, 0);
    CHECK_FALSE(op.run_coalescing_enabled());
    CHECK_FALSE(op.runs_ahead_of_producer());
    CHECK_FALSE(op.input_backlogged("default"));
    CHECK(op.input_residency_policy("default") == port_residency_policy{});
    CHECK(op.input_barrier_for(sink) == MemoryBarrierType::FULL);
    // The sort's scratch and the sorted copy.
    CHECK(op.no_history_peak_memory_estimate(three_batches) == 200);
  }

  SECTION("coalescing")
  {
    sirius_physical_order op(bigint_schema(), ascending_key(), duckdb::vector<duckdb::idx_t>{0}, 0);
    auto limits                 = limits_of(std::size_t{1} << 20);
    limits.max_concurrent_bytes = std::size_t{1} << 21;
    op.enable_run_coalescing(limits);
    CHECK(op.run_coalescing_enabled());
    CHECK(op.run_limits().max_run_bytes == std::size_t{1} << 20);
    CHECK(op.run_limits().max_concurrent_bytes == std::size_t{1} << 21);
    // Groups are sorted while the producer runs; any other producer is waited for.
    CHECK(op.input_barrier_for(sink) == MemoryBarrierType::PARTIAL);
    CHECK(op.input_barrier_for(projection) == MemoryBarrierType::FULL);
    // Without a backlog limit the sort keeps plan order and the ordinary place in the spill order.
    CHECK_FALSE(op.runs_ahead_of_producer());
    CHECK(op.input_residency_policy("default") == port_residency_policy{});
    // Several batches are concatenated before they are sorted.
    CHECK(op.no_history_peak_memory_estimate(three_batches) == 300);
    CHECK(op.no_history_peak_memory_estimate(one_batch) == 200);
  }

  SECTION("coalescing with a backlog limit")
  {
    sirius_physical_order op(bigint_schema(), ascending_key(), duckdb::vector<duckdb::idx_t>{0}, 0);
    auto limits              = limits_of(std::size_t{1} << 20);
    limits.max_backlog_bytes = std::size_t{1} << 22;
    op.enable_run_coalescing(limits);
    CHECK(op.runs_ahead_of_producer());
    // Unsorted input is read on the GPU and spilled after the other repositories.
    auto const policy = op.input_residency_policy("default");
    CHECK(policy.materialize_inputs_on_gpu);
    CHECK(policy.downgrade_priority == -50);
  }
}

TEST_CASE("sirius_physical_order logs what its sorts did when its pipeline finishes",
          "[physical_order][coalesce]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space);
  auto const stats_lines = [](const sirius::test::scoped_recording_log_sink& log) {
    std::vector<std::string> lines;
    for (auto const& record : log.records()) {
      if (!record.message.starts_with("[order_by][stats]")) { continue; }
      CHECK(record.level == sirius::log::level::info);
      lines.push_back(record.message);
    }
    return lines;
  };
  auto const make_input = [&] {
    return pipelineable_operator_data(
      {make_1col_batch(*space, {5, 3, 1}), make_1col_batch(*space, {4, 2})});
  };

  SECTION("per batch")
  {
    sirius_physical_order op(bigint_schema(), ascending_key(), duckdb::vector<duckdb::idx_t>{0}, 0);
    static_cast<void>(op.execute(make_input(), cudf::get_default_stream()));
    sirius::test::scoped_recording_log_sink log{"info"};
    op.finalize_operator();
    auto const lines = stats_lines(log);
    REQUIRE(lines.size() == 1);
    CHECK(lines.front() ==
          "[order_by][stats] op=- coalesce=0 max_run_bytes=0 max_concurrent_bytes=0 "
          "max_backlog_bytes=0 tasks=1 batches_in=2 runs_out=2 concat_bytes=0");
  }

  SECTION("coalescing")
  {
    sirius_physical_order op(bigint_schema(), ascending_key(), duckdb::vector<duckdb::idx_t>{0}, 0);
    auto limits                 = limits_of(1048576);
    limits.max_concurrent_bytes = 2097152;
    limits.max_backlog_bytes    = 4194304;
    op.enable_run_coalescing(limits);
    op.operator_id = 7;
    static_cast<void>(op.execute(make_input(), cudf::get_default_stream()));
    sirius::test::scoped_recording_log_sink log{"info"};
    op.finalize_operator();
    auto const lines = stats_lines(log);
    REQUIRE(lines.size() == 1);
    INFO(lines.front());
    CHECK(lines.front().starts_with(
      "[order_by][stats] op=7 coalesce=1 max_run_bytes=1048576 max_concurrent_bytes=2097152 "
      "max_backlog_bytes=4194304 tasks=1 batches_in=2 runs_out=1 concat_bytes="));
    // The two batches were concatenated.
    CHECK_FALSE(lines.front().ends_with("concat_bytes=0"));
  }
}
