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

#include "catch.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "helper/type_conversions.hpp"
#include "op/cudf_order_modifier.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_sort_partition.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "planner/sirius_plan_sort_exchange.hpp"
#include "sirius_config.hpp"
#include "utils/test_physical_operator.hpp"

#include <stdexcept>
#include <type_traits>
#include <utility>

using sirius::op::SiriusPhysicalOperatorType;

namespace {

duckdb::unique_ptr<sirius::op::sirius_physical_order> make_two_key_order(
  duckdb::vector<std::size_t> projections)
{
  auto types = sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
    duckdb::LogicalType::INTEGER, duckdb::LogicalType::BIGINT, duckdb::LogicalType::DOUBLE});
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.emplace_back(duckdb::OrderType::ASCENDING,
                      duckdb::OrderByNullType::NULLS_FIRST,
                      duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                        duckdb::LogicalType::INTEGER, duckdb::idx_t{0}));
  orders.emplace_back(duckdb::OrderType::DESCENDING,
                      duckdb::OrderByNullType::NULLS_LAST,
                      duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                        duckdb::LogicalType::BIGINT, duckdb::idx_t{1}));
  duckdb::vector<sirius::logical_type> output_types;
  for (auto idx : projections) {
    output_types.push_back(types[idx]);
  }
  auto order = duckdb::make_uniq<sirius::op::sirius_physical_order>(
    std::move(output_types), std::move(orders), std::move(projections), 100);
  order->children.push_back(duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION, types, 100));
  return order;
}

using sirius::op::split_equal_keys;
using sirius::planner::sort_exchange_options;

// Whether equal keys may be split has no default, in the options or in their factory.
static_assert(!std::is_default_constructible_v<sort_exchange_options>);
static_assert(!std::is_aggregate_v<sort_exchange_options>);
static_assert(!std::is_convertible_v<split_equal_keys, sort_exchange_options>);
static_assert(!std::is_constructible_v<sort_exchange_options, bool>);
static_assert(std::is_constructible_v<sort_exchange_options, split_equal_keys>);
static_assert(
  !std::is_invocable_v<decltype(&sort_exchange_options::from), sirius::operator_params const&>);
static_assert(!std::is_invocable_v<decltype(&sort_exchange_options::from),
                                   sirius::operator_params const&,
                                   bool>);
static_assert(std::is_invocable_v<decltype(&sort_exchange_options::from),
                                  sirius::operator_params const&,
                                  split_equal_keys>);

}  // namespace

TEST_CASE("Sirius order modifiers preserve absolute NULL placement in cuDF",
          "[planner][sort_exchange]")
{
  using sirius::ast::null_placement;
  using sirius::ast::sort_direction;
  using sirius::op::to_cudf_sort_order;

  CHECK(to_cudf_sort_order({sort_direction::ascending, null_placement::first}) ==
        std::pair{cudf::order::ASCENDING, cudf::null_order::BEFORE});
  CHECK(to_cudf_sort_order({sort_direction::ascending, null_placement::last}) ==
        std::pair{cudf::order::ASCENDING, cudf::null_order::AFTER});
  CHECK(to_cudf_sort_order({sort_direction::descending, null_placement::first}) ==
        std::pair{cudf::order::DESCENDING, cudf::null_order::AFTER});
  CHECK(to_cudf_sort_order({sort_direction::descending, null_placement::last}) ==
        std::pair{cudf::order::DESCENDING, cudf::null_order::BEFORE});
}

TEST_CASE("to_duckdb_order inverts the cuDF order mapping", "[planner][sort_exchange]")
{
  for (auto type : {duckdb::OrderType::ASCENDING, duckdb::OrderType::DESCENDING}) {
    for (auto nulls : {duckdb::OrderByNullType::NULLS_FIRST, duckdb::OrderByNullType::NULLS_LAST}) {
      auto const back = sirius::op::to_duckdb_order(sirius::op::to_cudf_order(type),
                                                    sirius::op::to_cudf_null_order(type, nulls));
      CHECK(back.type == type);
      CHECK(back.null_order == nulls);
    }
  }
}

TEST_CASE("cuDF sort adapters preserve the fallback for unspecified order",
          "[planner][sort_exchange]")
{
  using duckdb::OrderByNullType;
  using duckdb::OrderType;
  for (auto type : {OrderType::ORDER_DEFAULT, OrderType::INVALID}) {
    CHECK(sirius::op::to_cudf_order(type) == cudf::order::ASCENDING);
    CHECK(sirius::op::to_cudf_null_order(type, OrderByNullType::NULLS_FIRST) ==
          cudf::null_order::BEFORE);
    for (auto nulls :
         {OrderByNullType::NULLS_LAST, OrderByNullType::ORDER_DEFAULT, OrderByNullType::INVALID}) {
      CHECK(sirius::op::to_cudf_null_order(type, nulls) == cudf::null_order::AFTER);
    }
  }
  for (auto nulls : {OrderByNullType::ORDER_DEFAULT, OrderByNullType::INVALID}) {
    CHECK(sirius::op::to_cudf_null_order(OrderType::ASCENDING, nulls) == cudf::null_order::AFTER);
    CHECK(sirius::op::to_cudf_null_order(OrderType::DESCENDING, nulls) == cudf::null_order::BEFORE);
  }
}

TEST_CASE("build_sort_exchange builds the distributed sort chain", "[planner][sort_exchange]")
{
  // As the input of a framed window: equal keys stay together.
  auto options = sort_exchange_options{split_equal_keys::no};
  SECTION("default options use every key and keep an identity projection")
  {
    auto root = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options);
    REQUIRE(root->type == SiriusPhysicalOperatorType::MERGE_SORT);
    CHECK(root->types.size() == 3);
    auto& partition = root->children[0]->Cast<sirius::op::sirius_physical_sort_partition>();
    auto& sample    = partition.children[0]->Cast<sirius::op::sirius_physical_sort_sample>();
    REQUIRE(sample.range_layout() != nullptr);
    CHECK(partition.range_layout() == sample.range_layout());
    CHECK(sample.boundary_key_count() == 2);
    CHECK(sample.split_equal_keys() == sirius::op::split_equal_keys::no);
    auto& key_sample = *sample.children[0];
    REQUIRE(key_sample.type == SiriusPhysicalOperatorType::SORT_KEY_SAMPLE);
    REQUIRE(key_sample.children[0]->type == SiriusPhysicalOperatorType::ORDER_BY);
    CHECK(key_sample.children[0]->children[0]->type == SiriusPhysicalOperatorType::PROJECTION);
  }
  SECTION("a boundary prefix reaches the sample and a projection moves to MERGE_SORT")
  {
    options.boundary_key_count = 1;
    auto root = sirius::planner::build_sort_exchange(make_two_key_order({2, 0}), options);
    REQUIRE(root->type == SiriusPhysicalOperatorType::MERGE_SORT);
    REQUIRE(root->types.size() == 2);
    CHECK(root->types[0] == sirius::from_duckdb(duckdb::LogicalType::DOUBLE));
    auto& sample = root->children[0]->children[0]->Cast<sirius::op::sirius_physical_sort_sample>();
    CHECK(sample.boundary_key_count() == 1);
    CHECK(sample.split_equal_keys() == sirius::op::split_equal_keys::no);
    auto& order = sample.children[0]->children[0]->Cast<sirius::op::sirius_physical_order>();
    CHECK(order.projections == duckdb::vector<std::size_t>{0, 1, 2});
    CHECK(order.types.size() == 3);
  }
  SECTION("each split policy reaches the sample")
  {
    for (auto split : {split_equal_keys::no, split_equal_keys::yes}) {
      auto root = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}),
                                                       sort_exchange_options{split});
      auto& sample =
        root->children[0]->children[0]->Cast<sirius::op::sirius_physical_sort_sample>();
      CHECK(sample.split_equal_keys() == split);
      CHECK(sample.boundary_key_count() == 2);
    }
    sirius::operator_params params;
    params.sort_sample_bytes        = 12345;
    params.max_sort_partition_bytes = 678;
    for (auto split : {split_equal_keys::no, split_equal_keys::yes}) {
      auto const from = sort_exchange_options::from(params, split);
      CHECK(from.split_equal_keys == split);
      CHECK(from.sort_sample_bytes == 12345);
      CHECK(from.max_partition_bytes == 678);
      CHECK_FALSE(from.boundary_key_count.has_value());
    }
  }
  SECTION("splitting equal keys is rejected on a boundary prefix")
  {
    auto split               = sort_exchange_options{split_equal_keys::yes};
    split.boundary_key_count = 1;
    CHECK_THROWS_AS(sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), split),
                    std::invalid_argument);
    // Naming every key is not a prefix.
    split.boundary_key_count = 2;
    auto root = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), split);
    CHECK(root->children[0]
            ->children[0]
            ->Cast<sirius::op::sirius_physical_sort_sample>()
            .split_equal_keys() == split_equal_keys::yes);
  }
  SECTION("invalid input throws")
  {
    options.boundary_key_count = 3;
    CHECK_THROWS_AS(sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options),
                    std::invalid_argument);
    auto childless = make_two_key_order({0, 1, 2});
    childless->children.clear();
    CHECK_THROWS_AS(sirius::planner::build_sort_exchange(
                      std::move(childless), sort_exchange_options{split_equal_keys::no}),
                    std::invalid_argument);
  }
}
