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
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "helper/type_conversions.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_sort_partition.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "op/window/range_index.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_sort_exchange.hpp"
#include "planner/sirius_plan_window.hpp"
#include "sirius_config.hpp"
#include "utils/test_physical_operator.hpp"

#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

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

/// A sort key on column @p index of type @p type, ascending.
duckdb::BoundOrderByNode column_key(duckdb::LogicalType type, duckdb::idx_t index)
{
  return duckdb::BoundOrderByNode(
    duckdb::OrderType::ASCENDING,
    duckdb::OrderByNullType::NULLS_LAST,
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(std::move(type), index));
}

/// An ORDER_BY on @p keys that passes on every column of its input, a PROJECTION of @p types.
duckdb::unique_ptr<sirius::op::sirius_physical_order> make_order_over(
  duckdb::vector<sirius::logical_type> types, duckdb::vector<duckdb::BoundOrderByNode> keys)
{
  duckdb::vector<std::size_t> projections;
  for (std::size_t column = 0; column < types.size(); ++column) {
    projections.push_back(column);
  }
  auto order = duckdb::make_uniq<sirius::op::sirius_physical_order>(
    types, std::move(keys), std::move(projections), 100);
  order->children.push_back(duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION, types, 100));
  return order;
}

/// (INTEGER, VARCHAR) sorted on the column at @p key.
duckdb::unique_ptr<sirius::op::sirius_physical_order> make_string_schema_order(duckdb::idx_t key)
{
  duckdb::vector<duckdb::LogicalType> const types{duckdb::LogicalType::INTEGER,
                                                  duckdb::LogicalType::VARCHAR};
  duckdb::vector<duckdb::BoundOrderByNode> keys;
  keys.push_back(column_key(types[key], key));
  return make_order_over(sirius::from_duckdb_vec(types), std::move(keys));
}

/// The limits of one run a sort that coalesces is built with.
sirius::op::sort_run_limits some_run_limits()
{
  sirius::op::sort_run_limits limits;
  limits.max_run_bytes        = std::size_t{64} << 20;
  limits.max_concurrent_bytes = std::size_t{128} << 20;
  limits.max_backlog_bytes    = std::size_t{256} << 20;
  return limits;
}

/// The ORDER_BY of the sort chain under @p root, once every operator knows its parent, which is
/// what says where a pipeline starts and ends.
sirius::op::sirius_physical_order& local_sort_of(sirius::op::sirius_physical_operator& root)
{
  sirius::planner::sirius_physical_plan_generator::set_parent_ops(root, nullptr);
  REQUIRE(root.type == SiriusPhysicalOperatorType::MERGE_SORT);
  auto& key_sample = *root.children[0]->children[0]->children[0];
  REQUIRE(key_sample.type == SiriusPhysicalOperatorType::SORT_KEY_SAMPLE);
  return key_sample.children[0]->Cast<sirius::op::sirius_physical_order>();
}

/// Requires that @p order sorts every input batch on its own, inside its input's pipeline.
void require_per_batch(sirius::op::sirius_physical_order& order)
{
  CHECK_FALSE(order.run_coalescing_enabled());
  CHECK_FALSE(order.is_source());
  CHECK_FALSE(order.is_sink());
  CHECK_FALSE(order.runs_ahead_of_producer());
  REQUIRE(order.children.size() == 1);
  CHECK(order.children[0]->type == SiriusPhysicalOperatorType::PROJECTION);
}

/// Requires that @p order sorts groups of input batches, which it reads through a
/// PASSTHROUGH_SINK that ends its input's pipeline. Returns that sink.
sirius::op::sirius_physical_operator& require_coalescing(sirius::op::sirius_physical_order& order)
{
  CHECK(order.run_coalescing_enabled());
  // ORDER_BY starts the pipeline that SORT_KEY_SAMPLE ends.
  CHECK(order.is_source());
  CHECK_FALSE(order.is_sink());
  REQUIRE(order.children.size() == 1);
  auto& sink = *order.children[0];
  REQUIRE(sink.type == SiriusPhysicalOperatorType::PASSTHROUGH_SINK);
  CHECK(sink.is_sink());
  CHECK(order.input_port_for(sink) == "default");
  CHECK(order.input_barrier_for(sink) == sirius::op::MemoryBarrierType::PARTIAL);
  REQUIRE(sink.children.size() == 1);
  CHECK(sink.children[0]->type == SiriusPhysicalOperatorType::PROJECTION);
  return sink;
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
  SECTION("MERGE_SORT merges one-shot unless the options name another route")
  {
    auto root   = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options);
    auto& merge = root->Cast<sirius::op::sirius_physical_merge_sort>();
    CHECK(merge.get_merge_settings().mode == sirius::sort_merge_mode::one_shot);
    CHECK_FALSE(merge.has_device_budget_provider());

    sirius::operator_params params;
    params.sort_merge_mode_setting = sirius::sort_merge_mode::windowed;
    params.sort_merge_max_fan_in   = 4;
    auto from                      = sort_exchange_options::from(params, split_equal_keys::yes);
    CHECK(from.merge.mode == sirius::sort_merge_mode::windowed);
    CHECK(from.merge.max_fan_in == 4);
    CHECK_FALSE(static_cast<bool>(from.device_budget));
    from.device_budget = [](const cucascade::memory::memory_space*) {
      return sirius::op::merge::device_budget{};
    };
    auto windowed_root = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), from);
    auto& windowed     = windowed_root->Cast<sirius::op::sirius_physical_merge_sort>();
    CHECK(windowed.get_merge_settings().mode == sirius::sort_merge_mode::windowed);
    CHECK(windowed.get_merge_settings().max_fan_in == 4);
    CHECK(windowed.has_device_budget_provider());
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

TEST_CASE("the sort under a framed window merges one-shot whatever the merge mode",
          "[planner][sort_exchange][window_framed]")
{
  // A framed window evaluates one batch per task, so MERGE_SORT must publish each range as one
  // batch. Only the one-shot route does.
  auto types = sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
    duckdb::LogicalType::INTEGER, duckdb::LogicalType::BIGINT, duckdb::LogicalType::DOUBLE});
  sirius::op::window_order order;
  order.columns    = {1};
  order.directions = {cudf::order::ASCENDING};
  order.nulls      = {cudf::null_order::BEFORE};

  for (auto mode : {sirius::sort_merge_mode::automatic,
                    sirius::sort_merge_mode::windowed,
                    sirius::sort_merge_mode::one_shot}) {
    sirius::operator_params params;
    params.sort_merge_mode_setting = mode;
    auto options                   = sort_exchange_options::from(params, split_equal_keys::no);
    REQUIRE(options.merge.mode == mode);
    auto root = sirius::planner::build_window_sort_exchange(
      duckdb::make_uniq<sirius::op::test_physical_operator>(
        SiriusPhysicalOperatorType::PROJECTION, types, 100),
      {duckdb::idx_t{0}},
      order,
      100,
      options);
    REQUIRE(root->type == SiriusPhysicalOperatorType::MERGE_SORT);
    auto& merge = root->Cast<sirius::op::sirius_physical_merge_sort>();
    CHECK(merge.get_merge_settings().mode == sirius::sort_merge_mode::one_shot);
    // Runs of a one-shot merge are materialized on the GPU and spilled in the ordinary order.
    CHECK(merge.input_residency_policy("default") == sirius::op::port_residency_policy{});
    // The settings give this sort no run limits, though sort_coalesce_runs is on: its local sort
    // makes one run of every input batch.
    REQUIRE(params.sort_coalesce_runs);
    require_per_batch(local_sort_of(*root));

    // The full-key route puts WINDOW_INDEX on the sort, which records one batch per range.
    auto indexed = sirius::planner::build_window_sort_exchange(
      duckdb::make_uniq<sirius::op::test_physical_operator>(
        SiriusPhysicalOperatorType::PROJECTION, types, 100),
      {duckdb::idx_t{0}},
      order,
      100,
      sort_exchange_options::from(params, split_equal_keys::yes),
      std::make_shared<sirius::op::window_range_index>());
    REQUIRE(indexed->type == SiriusPhysicalOperatorType::WINDOW_INDEX);
    REQUIRE(indexed->children.size() == 1);
    REQUIRE(indexed->children[0]->type == SiriusPhysicalOperatorType::MERGE_SORT);
    auto& indexed_merge = indexed->children[0]->Cast<sirius::op::sirius_physical_merge_sort>();
    CHECK(indexed_merge.get_merge_settings().mode == sirius::sort_merge_mode::one_shot);
  }
}

TEST_CASE("build_sort_exchange with run limits has ORDER_BY read groups of batches from a port",
          "[planner][sort_exchange][sort_coalesce]")
{
  auto options       = sort_exchange_options{split_equal_keys::yes};
  options.run_limits = some_run_limits();

  SECTION("a PASSTHROUGH_SINK ends the input's pipeline and ORDER_BY starts the next one")
  {
    auto root   = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options);
    auto& order = local_sort_of(*root);
    auto& sink  = require_coalescing(order);
    // The limits are the ones the options carry.
    CHECK(order.run_limits().max_run_bytes == options.run_limits->max_run_bytes);
    CHECK(order.run_limits().max_concurrent_bytes == options.run_limits->max_concurrent_bytes);
    CHECK(order.run_limits().max_backlog_bytes == options.run_limits->max_backlog_bytes);
    CHECK(order.runs_ahead_of_producer());
    // The sink passes the input on as it is.
    CHECK(sink.types == sink.children[0]->types);
    CHECK(sink.types == order.types);
    CHECK(sink.estimated_cardinality == 100);
    CHECK_FALSE(sink.has_physical_overrides());
    // The rest of the chain is the one a sort per batch has.
    auto& sample = root->children[0]->children[0]->Cast<sirius::op::sirius_physical_sort_sample>();
    CHECK(sample.boundary_key_count() == 2);
    CHECK(sample.split_equal_keys() == split_equal_keys::yes);
  }

  SECTION("the sink carries the physical types of the input")
  {
    std::vector<cudf::data_type> const narrow{cudf::data_type{cudf::type_id::INT8},
                                              cudf::data_type{cudf::type_id::INT32},
                                              cudf::data_type{cudf::type_id::FLOAT64}};
    auto order = make_two_key_order({0, 1, 2});
    order->children[0]->set_physical_types(narrow);
    auto root  = sirius::planner::build_sort_exchange(std::move(order), options);
    auto& sink = require_coalescing(local_sort_of(*root));
    CHECK(sink.get_physical_types() == narrow);
    CHECK(sink.children[0]->get_physical_types() == narrow);
  }

  SECTION("a projection the sort held still moves to MERGE_SORT")
  {
    auto root = sirius::planner::build_sort_exchange(make_two_key_order({2, 0}), options);
    REQUIRE(root->types.size() == 2);
    CHECK(root->types[0] == sirius::from_duckdb(duckdb::LogicalType::DOUBLE));
    auto& order = local_sort_of(*root);
    auto& sink  = require_coalescing(order);
    CHECK(order.projections == duckdb::vector<std::size_t>{0, 1, 2});
    CHECK(sink.types.size() == 3);
  }

  SECTION("without a backlog limit the sort keeps plan order")
  {
    options.run_limits->max_backlog_bytes = 0;
    auto root   = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options);
    auto& order = local_sort_of(*root);
    require_coalescing(order);
    CHECK_FALSE(order.runs_ahead_of_producer());
  }

  SECTION("a string column that is not a sort key does not keep the sort per batch")
  {
    REQUIRE_FALSE(options.coalesce_string_keys);
    auto root = sirius::planner::build_sort_exchange(make_string_schema_order(0), options);
    require_coalescing(local_sort_of(*root));
  }

  SECTION("a string sort key is coalesced when the options say so")
  {
    options.coalesce_string_keys = true;
    auto root = sirius::planner::build_sort_exchange(make_string_schema_order(1), options);
    require_coalescing(local_sort_of(*root));
  }
}

TEST_CASE("build_sort_exchange keeps the local sort per batch where runs cannot be coalesced",
          "[planner][sort_exchange][sort_coalesce]")
{
  auto options = sort_exchange_options{split_equal_keys::yes};
  // Empty by default, and no string keys either.
  REQUIRE_FALSE(options.run_limits.has_value());
  REQUIRE_FALSE(options.coalesce_string_keys);

  SECTION("without run limits")
  {
    auto root = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options);
    require_per_batch(local_sort_of(*root));
  }

  SECTION("with a string sort key")
  {
    options.run_limits = some_run_limits();
    auto root          = sirius::planner::build_sort_exchange(make_string_schema_order(1), options);
    require_per_batch(local_sort_of(*root));
  }

  SECTION("with a nested column")
  {
    options.run_limits           = some_run_limits();
    options.coalesce_string_keys = true;
    auto types                   = sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
      duckdb::LogicalType::INTEGER, duckdb::LogicalType::BIGINT});
    types.push_back(sirius::logical_type::make(sirius::type_id::LIST));
    duckdb::vector<duckdb::BoundOrderByNode> keys;
    keys.push_back(column_key(duckdb::LogicalType::INTEGER, 0));
    auto root =
      sirius::planner::build_sort_exchange(make_order_over(types, std::move(keys)), options);
    require_per_batch(local_sort_of(*root));
  }

  SECTION("with a sort key that is not a column")
  {
    options.run_limits           = some_run_limits();
    options.coalesce_string_keys = true;
    duckdb::vector<duckdb::BoundOrderByNode> keys;
    keys.push_back(column_key(duckdb::LogicalType::INTEGER, 0));
    keys.emplace_back(
      duckdb::OrderType::ASCENDING,
      duckdb::OrderByNullType::NULLS_LAST,
      duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::INTEGER(1)));
    auto root = sirius::planner::build_sort_exchange(
      make_order_over(sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
                        duckdb::LogicalType::INTEGER, duckdb::LogicalType::BIGINT}),
                      std::move(keys)),
      options);
    require_per_batch(local_sort_of(*root));
  }
}

TEST_CASE("sort_runs_coalescible reads the schema and the sort keys", "[planner][sort_exchange]")
{
  auto const fixed       = sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
    duckdb::LogicalType::INTEGER, duckdb::LogicalType::BIGINT, duckdb::LogicalType::DOUBLE});
  auto const with_string = sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
    duckdb::LogicalType::INTEGER, duckdb::LogicalType::VARCHAR});
  using sirius::planner::sort_runs_coalescible;

  // Fixed-width columns and plain column keys, whatever the string-key choice.
  auto const two_keys = make_two_key_order({0, 1, 2});
  CHECK(sort_runs_coalescible(*two_keys, fixed, false));
  CHECK(sort_runs_coalescible(*two_keys, fixed, true));

  // A string is concatenated like any other column; as a sort key it needs the choice.
  auto const fixed_key  = make_string_schema_order(0);
  auto const string_key = make_string_schema_order(1);
  CHECK(sort_runs_coalescible(*fixed_key, with_string, false));
  CHECK_FALSE(sort_runs_coalescible(*string_key, with_string, false));
  CHECK(sort_runs_coalescible(*string_key, with_string, true));

  // A nested column anywhere in the input keeps the sort per batch.
  auto nested = fixed;
  nested.push_back(sirius::logical_type::make(sirius::type_id::LIST));
  CHECK_FALSE(sort_runs_coalescible(*two_keys, nested, true));

  // So does a key that is not a column, or one outside the input.
  duckdb::vector<duckdb::BoundOrderByNode> constant_key;
  constant_key.emplace_back(
    duckdb::OrderType::ASCENDING,
    duckdb::OrderByNullType::NULLS_LAST,
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::INTEGER(1)));
  auto const on_constant = make_order_over(fixed, std::move(constant_key));
  CHECK_FALSE(sort_runs_coalescible(*on_constant, fixed, true));
  duckdb::vector<duckdb::BoundOrderByNode> outside_key;
  outside_key.push_back(column_key(duckdb::LogicalType::INTEGER, 3));
  auto const outside = make_order_over(fixed, std::move(outside_key));
  CHECK_FALSE(sort_runs_coalescible(*outside, fixed, true));
}

TEST_CASE("sort_exchange_options::from takes the string-key choice and no run limits",
          "[planner][sort_exchange][sort_coalesce]")
{
  sirius::operator_params params;
  REQUIRE(params.sort_coalesce_runs);
  REQUIRE(params.sort_coalesce_string_keys);
  REQUIRE(params.sort_key_encoding);

  // String keys are coalesced only while they are sorted through the encoded key.
  CHECK(sort_exchange_options::from(params, split_equal_keys::yes).coalesce_string_keys);
  params.sort_key_encoding = false;
  CHECK_FALSE(sort_exchange_options::from(params, split_equal_keys::yes).coalesce_string_keys);
  params.sort_key_encoding         = true;
  params.sort_coalesce_string_keys = false;
  CHECK_FALSE(sort_exchange_options::from(params, split_equal_keys::yes).coalesce_string_keys);

  // A run is sized from the engine's GPUs, which the settings do not know: the caller sets it.
  for (auto split : {split_equal_keys::no, split_equal_keys::yes}) {
    for (bool const coalesce : {true, false}) {
      params.sort_coalesce_runs = coalesce;
      CHECK_FALSE(sort_exchange_options::from(params, split).run_limits.has_value());
    }
  }
}

TEST_CASE("build_sort_exchange hands SORT_SAMPLE its range policy and backlog bound",
          "[planner][sort_exchange]")
{
  auto options = sort_exchange_options{split_equal_keys::yes};
  auto const sample_of =
    [](sirius::op::sirius_physical_operator& root) -> sirius::op::sirius_physical_sort_sample& {
    return root.children[0]->children[0]->Cast<sirius::op::sirius_physical_sort_sample>();
  };

  SECTION("default options: a share of the free memory, and no bound")
  {
    auto root = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options);
    auto const& sample = sample_of(*root);
    auto const& policy = sample.range_policy();
    CHECK_FALSE(policy.auto_sizing);
    // The merge mode of default options.
    CHECK(policy.one_shot_only);
    CHECK_FALSE(policy.windowed_only);
    CHECK(policy.merge_concurrency == 0);
    CHECK(policy.num_gpus == 1);
    CHECK(policy.auto_one_shot_range_bytes == 0);
    CHECK(sample.input_backlog_bytes() == 0);
    CHECK_FALSE(sample.runs_ahead_of_producer());
  }

  SECTION("auto sizing, the merge mode and the bound reach the operator")
  {
    options.auto_range_sizing   = true;
    options.merge.mode          = sirius::sort_merge_mode::windowed;
    options.input_backlog_bytes = std::size_t{1} << 20;
    auto root = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options);
    auto const& sample = sample_of(*root);
    CHECK(sample.range_policy().auto_sizing);
    CHECK(sample.range_policy().windowed_only);
    CHECK_FALSE(sample.range_policy().one_shot_only);
    CHECK(sample.input_backlog_bytes() == std::size_t{1} << 20);
    CHECK(sample.runs_ahead_of_producer());
  }

  SECTION("the device budget gives the GPUs, the merge threads and the one-shot threshold of auto")
  {
    sirius::op::merge::device_budget budget;
    budget.gpu_available_bytes = std::size_t{60} << 30;
    budget.gpu_total_bytes     = std::size_t{80} << 30;
    budget.concurrent_tasks    = 4;
    budget.num_devices         = 2;
    options.auto_range_sizing  = true;
    options.device_budget = [budget](const cucascade::memory::memory_space*) { return budget; };

    options.merge.mode = sirius::sort_merge_mode::automatic;
    auto root   = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options);
    auto policy = sample_of(*root).range_policy();
    CHECK(policy.merge_concurrency == 4);
    CHECK(policy.num_gpus == 2);
    CHECK_FALSE(policy.one_shot_only);
    CHECK_FALSE(policy.windowed_only);
    // 'auto' merges a range whole while the range and its output fit this share of the GPU.
    auto const config = sirius::op::merge::derive_merge_config(options.merge, budget, 1, 1);
    CHECK(policy.auto_one_shot_range_bytes ==
          static_cast<std::size_t>(config.one_shot_fraction *
                                   static_cast<double>(budget.gpu_total_bytes) / 2.0));
    CHECK(policy.auto_one_shot_range_bytes > 0);

    // A fixed route needs no threshold.
    options.merge.mode = sirius::sort_merge_mode::windowed;
    root   = sirius::planner::build_sort_exchange(make_two_key_order({0, 1, 2}), options);
    policy = sample_of(*root).range_policy();
    CHECK(policy.merge_concurrency == 4);
    CHECK(policy.num_gpus == 2);
    CHECK(policy.auto_one_shot_range_bytes == 0);
  }
}

TEST_CASE(
  "sort_exchange_options::from leaves range auto sizing and the backlog bound to its caller",
  "[planner][sort_exchange]")
{
  sirius::operator_params params;
  REQUIRE(params.sort_partition_auto_sizing);
  REQUIRE(params.sort_input_backpressure);
  auto const options = sort_exchange_options::from(params, split_equal_keys::yes);
  CHECK_FALSE(options.auto_range_sizing);
  CHECK(options.input_backlog_bytes == 0);
}

TEST_CASE("the sort under a framed window keeps the free-memory range sizing and no backlog bound",
          "[planner][sort_exchange][window_framed]")
{
  auto types = sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
    duckdb::LogicalType::INTEGER, duckdb::LogicalType::BIGINT, duckdb::LogicalType::DOUBLE});
  sirius::op::window_order order;
  order.columns    = {1};
  order.directions = {cudf::order::ASCENDING};
  order.nulls      = {cudf::null_order::BEFORE};

  // Also when the caller asks for the sizing and the bound of a query ORDER BY.
  auto options = sort_exchange_options::from(sirius::operator_params{}, split_equal_keys::no);
  options.auto_range_sizing   = GENERATE(false, true);
  options.input_backlog_bytes = options.auto_range_sizing ? std::size_t{1} << 20 : 0;
  auto root                   = sirius::planner::build_window_sort_exchange(
    duckdb::make_uniq<sirius::op::test_physical_operator>(
      SiriusPhysicalOperatorType::PROJECTION, types, 100),
    {duckdb::idx_t{0}},
    order,
    100,
    options);
  REQUIRE(root->type == SiriusPhysicalOperatorType::MERGE_SORT);
  auto& sample = root->children[0]->children[0]->Cast<sirius::op::sirius_physical_sort_sample>();
  CHECK_FALSE(sample.range_policy().auto_sizing);
  CHECK(sample.range_policy().one_shot_only);
  CHECK(sample.input_backlog_bytes() == 0);
  CHECK_FALSE(sample.runs_ahead_of_producer());
}
