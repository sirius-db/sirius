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

// Tests for the sirius::ast::aggregate node, the sirius::aggregate_id name
// mappers, and the BOUND_AGGREGATE arm of sirius::ast::from_duckdb.
//
// Covers the id mapper round-trips + unsupported-name nullopt, direct
// aggregate-node construction, and translation of a directly-constructed
// duckdb::BoundAggregateExpression (sum, count/count_star with no children,
// COUNT(DISTINCT struct_pack(a, b)) recursion + distinct flag, ORDER BY keys,
// and the unsupported-name -> nullptr fallback).

#include "catch.hpp"
#include "expression/ast/from_duckdb.hpp"

// sirius — node accessors and per-node struct types
#include "expression/aggregate_id.hpp"
#include "expression/ast/aggregate.hpp"
#include "expression/ast/function_call.hpp"
#include "expression/ast/node.hpp"
#include "expression/ast/reference.hpp"
#include "expression/function_id.hpp"
#include "helper/logical_type.hpp"
#include "sirius/exception.hpp"

// duckdb — direct-ctor construction surface
#include <duckdb/common/enums/order_type.hpp>
#include <duckdb/common/types.hpp>
#include <duckdb/function/aggregate_function.hpp>
#include <duckdb/function/scalar_function.hpp>
#include <duckdb/planner/bound_result_modifier.hpp>
#include <duckdb/planner/expression/bound_aggregate_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_function_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>

// standard library
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

using duckdb::AggregateFunction;
using duckdb::AggregateType;
using duckdb::BoundAggregateExpression;
using duckdb::BoundFunctionExpression;
using duckdb::BoundReferenceExpression;
using duckdb::LogicalType;
using duckdb::LogicalTypeId;
using duckdb::ScalarFunction;

using sirius::aggregate_id;
using sirius::from_duckdb_aggregate_name;
using sirius::to_duckdb_aggregate_name;
using sirius::ast::aggregate;
using sirius::ast::function_call;
using sirius::ast::node;
using sirius::ast::null_placement;
using sirius::ast::order_modifier;
using sirius::ast::reference;
using sirius::ast::sort_direction;

namespace {

// Minimal AggregateFunction stub: only `.name` is read by from_duckdb; the
// callback function pointers are never invoked during translation.
AggregateFunction make_dummy_aggregate(std::string const& name,
                                       duckdb::vector<LogicalType> const& args,
                                       LogicalType const& ret_type)
{
  return AggregateFunction(duckdb::Identifier(name),
                           args,
                           ret_type,
                           nullptr,
                           nullptr,
                           nullptr,
                           nullptr,
                           nullptr,
                           duckdb::FunctionNullHandling::DEFAULT_NULL_HANDLING);
}

}  // namespace

// ============================================================================
// Compile-time invariants (locked ABI)
// ============================================================================

static_assert(std::is_enum_v<aggregate_id>, "sirius::aggregate_id must be an enum class.");
static_assert(sizeof(aggregate_id) == 2, "sirius::aggregate_id is uint16_t-backed (locked ABI).");
static_assert(static_cast<uint16_t>(aggregate_id::list) + 1 == 10,
              "sirius::aggregate_id has exactly 10 entries (locked ABI).");

// ============================================================================
// aggregate_id name mapper round-trips
// ============================================================================

TEST_CASE("ast_aggregate - every supported aggregate name maps to its id", "[ast_aggregate]")
{
  struct entry {
    std::string_view name;
    aggregate_id id;
  };
  entry const cases[] = {
    {"sum", aggregate_id::sum},
    {"sum_no_overflow", aggregate_id::sum_no_overflow},
    {"count", aggregate_id::count},
    {"count_star", aggregate_id::count_star},
    {"min", aggregate_id::min},
    {"max", aggregate_id::max},
    {"avg", aggregate_id::avg},
    {"first", aggregate_id::first},
    {"stddev_samp", aggregate_id::stddev_samp},
    {"list", aggregate_id::list},
  };
  for (auto const& c : cases) {
    auto const id = from_duckdb_aggregate_name(c.name);
    REQUIRE(id.has_value());
    REQUIRE(*id == c.id);
    // Round-trip back to the canonical DuckDB name.
    REQUIRE(to_duckdb_aggregate_name(*id) == c.name);
  }
}

TEST_CASE("ast_aggregate - unsupported aggregate name returns std::nullopt", "[ast_aggregate]")
{
  REQUIRE_FALSE(from_duckdb_aggregate_name("stddev").has_value());
  REQUIRE_FALSE(from_duckdb_aggregate_name("").has_value());
}

// ============================================================================
// Direct aggregate-node construction
// ============================================================================

TEST_CASE("ast_aggregate - direct node construction reads back fields", "[ast_aggregate]")
{
  std::vector<std::unique_ptr<node>> args;
  args.push_back(std::make_unique<node>(reference{/*column_index=*/3}));

  auto agg_node =
    std::make_unique<node>(aggregate{aggregate_id::sum,
                                     std::move(args),
                                     sirius::logical_type::make(sirius::type_id::BIGINT),
                                     /*distinct=*/true,
                                     /*order=*/{},
                                     /*filtered=*/false});

  REQUIRE(agg_node->holds<aggregate>());
  auto const& agg = agg_node->get<aggregate>();
  REQUIRE(agg.function() == aggregate_id::sum);
  REQUIRE(agg.arguments().size() == 1);
  REQUIRE(agg.return_type().id() == sirius::type_id::BIGINT);
  REQUIRE(agg.distinct() == true);
  REQUIRE(agg.order().empty());
}

TEST_CASE("ast_aggregate - ORDER BY keys are trailing arguments", "[ast_aggregate][distinct]")
{
  auto const integer  = sirius::logical_type::make(sirius::type_id::INTEGER);
  auto make_arguments = [&](std::size_t count) {
    std::vector<std::unique_ptr<node>> args;
    for (std::size_t i = 0; i < count; ++i) {
      args.push_back(std::make_unique<node>(reference{static_cast<std::uint32_t>(i), integer}));
    }
    return args;
  };
  std::vector<order_modifier> const order{{sort_direction::descending, null_placement::first},
                                          {sort_direction::ascending, null_placement::last}};

  aggregate const agg{aggregate_id::first, make_arguments(3), integer, false, order, false};
  REQUIRE(agg.arguments().size() == 3);
  REQUIRE(agg.order() == order);

  // Two keys need a value argument ahead of them.
  REQUIRE_THROWS_AS(
    (aggregate{aggregate_id::first, make_arguments(2), integer, false, order, false}),
    sirius::internal_exception);
}

TEST_CASE("ast_aggregate - a FILTER mask is the last argument", "[ast_aggregate][row_selector]")
{
  auto const integer  = sirius::logical_type::make(sirius::type_id::INTEGER);
  auto make_arguments = [&](std::size_t count) {
    std::vector<std::unique_ptr<node>> args;
    for (std::size_t i = 0; i < count; ++i) {
      args.push_back(std::make_unique<node>(reference{static_cast<std::uint32_t>(i), integer}));
    }
    return args;
  };
  std::vector<order_modifier> const order{{sort_direction::ascending, null_placement::last}};

  aggregate const agg{aggregate_id::first, make_arguments(3), integer, false, order, true};
  CHECK(agg.filtered());
  CHECK(agg.order() == order);

  // A key and a mask need a value argument ahead of them; so does a mask alone.
  REQUIRE_THROWS_AS(
    (aggregate{aggregate_id::first, make_arguments(2), integer, false, order, true}),
    sirius::internal_exception);
  REQUIRE_THROWS_AS((aggregate{aggregate_id::first, make_arguments(1), integer, false, {}, true}),
                    sirius::internal_exception);
}

// ============================================================================
// from_duckdb(BOUND_AGGREGATE)
// ============================================================================

TEST_CASE("ast_aggregate - sum over a single reference translates to aggregate node",
          "[ast_aggregate]")
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType{LogicalTypeId::INTEGER}, 0));
  auto fn = make_dummy_aggregate(
    "sum", {LogicalType{LogicalTypeId::INTEGER}}, LogicalType{LogicalTypeId::BIGINT});
  auto expr = duckdb::make_uniq<BoundAggregateExpression>(duckdb::BoundAggregateFunction(fn),
                                                          std::move(children),
                                                          nullptr,
                                                          nullptr,
                                                          AggregateType::NON_DISTINCT);

  auto out = sirius::ast::from_duckdb(*expr);
  REQUIRE(out);
  REQUIRE(out->holds<aggregate>());
  auto const& agg = out->get<aggregate>();
  REQUIRE(agg.function() == aggregate_id::sum);
  REQUIRE(agg.arguments().size() == 1);
  REQUIRE(agg.arguments()[0]->holds<reference>());
  REQUIRE(agg.distinct() == false);
}

TEST_CASE("ast_aggregate - row counts with no children translate to count_star", "[ast_aggregate]")
{
  auto const* name = GENERATE("count", "count_star");
  CAPTURE(name);
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;  // empty
  auto fn   = make_dummy_aggregate(name, {}, LogicalType{LogicalTypeId::BIGINT});
  auto expr = duckdb::make_uniq<BoundAggregateExpression>(duckdb::BoundAggregateFunction(fn),
                                                          std::move(children),
                                                          nullptr,
                                                          nullptr,
                                                          AggregateType::NON_DISTINCT);

  std::unique_ptr<node> out;
  REQUIRE_NOTHROW(out = sirius::ast::from_duckdb(*expr));
  REQUIRE(out);
  REQUIRE(out->holds<aggregate>());
  auto const& agg = out->get<aggregate>();
  REQUIRE(agg.function() == aggregate_id::count_star);
  REQUIRE(agg.arguments().empty());
  REQUIRE(agg.return_type().id() == sirius::type_id::BIGINT);
  REQUIRE_FALSE(agg.distinct());
}

TEST_CASE("ast_aggregate - count over a reference preserves its argument and distinct flag",
          "[ast_aggregate]")
{
  bool const distinct = GENERATE(false, true);
  CAPTURE(distinct);
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 2));
  auto fn   = make_dummy_aggregate("count", {LogicalType::INTEGER}, LogicalType::BIGINT);
  auto expr = duckdb::make_uniq<BoundAggregateExpression>(
    duckdb::BoundAggregateFunction(fn),
    std::move(children),
    nullptr,
    nullptr,
    distinct ? AggregateType::DISTINCT : AggregateType::NON_DISTINCT);

  auto out = sirius::ast::from_duckdb(*expr);
  REQUIRE(out);
  REQUIRE(out->holds<aggregate>());
  auto const& agg = out->get<aggregate>();
  REQUIRE(agg.function() == aggregate_id::count);
  REQUIRE(agg.arguments().size() == 1);
  REQUIRE(agg.arguments()[0]->holds<reference>());
  REQUIRE(agg.arguments()[0]->get<reference>().column_index == 2);
  REQUIRE(agg.return_type().id() == sirius::type_id::BIGINT);
  REQUIRE(agg.distinct() == distinct);
}

TEST_CASE("ast_aggregate - count distinct without arguments is rejected", "[ast_aggregate]")
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  auto fn   = make_dummy_aggregate("count", {}, LogicalType::BIGINT);
  auto expr = duckdb::make_uniq<BoundAggregateExpression>(duckdb::BoundAggregateFunction(fn),
                                                          std::move(children),
                                                          nullptr,
                                                          nullptr,
                                                          AggregateType::DISTINCT);

  REQUIRE_FALSE(sirius::ast::from_duckdb(*expr));
}

TEST_CASE("ast_aggregate - COUNT(DISTINCT struct_pack(a, b)) recurses children and sets distinct",
          "[ast_aggregate]")
{
  // Inner struct_pack(a, b): a BoundFunctionExpression over two references.
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> struct_children;
  struct_children.push_back(
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType{LogicalTypeId::INTEGER}, 0));
  struct_children.push_back(
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType{LogicalTypeId::INTEGER}, 1));
  auto struct_return_type = LogicalType::STRUCT(
    {{"a", LogicalType{LogicalTypeId::INTEGER}}, {"b", LogicalType{LogicalTypeId::INTEGER}}});
  ScalarFunction struct_fn(
    "struct_pack", duckdb::vector<LogicalType>{}, struct_return_type, /*function=*/nullptr);
  auto struct_pack_expr =
    duckdb::make_uniq<BoundFunctionExpression>(duckdb::BoundScalarFunction(struct_fn),
                                               std::move(struct_children),
                                               /*bind_info=*/nullptr);

  // Outer count(DISTINCT struct_pack(a, b)).
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> agg_children;
  agg_children.push_back(std::move(struct_pack_expr));
  auto fn = make_dummy_aggregate("count", {struct_return_type}, LogicalType{LogicalTypeId::BIGINT});
  auto expr = duckdb::make_uniq<BoundAggregateExpression>(duckdb::BoundAggregateFunction(fn),
                                                          std::move(agg_children),
                                                          nullptr,
                                                          nullptr,
                                                          AggregateType::DISTINCT);

  auto out = sirius::ast::from_duckdb(*expr);
  REQUIRE(out);
  REQUIRE(out->holds<aggregate>());
  auto const& agg = out->get<aggregate>();
  REQUIRE(agg.function() == aggregate_id::count);
  REQUIRE(agg.distinct() == true);
  REQUIRE(agg.arguments().size() == 1);
  // The single argument recursed through from_duckdb into a struct_pack function_call.
  REQUIRE(agg.arguments()[0]->holds<function_call>());
  REQUIRE(agg.arguments()[0]->get<function_call>().function() == sirius::function_id::struct_pack);
}

TEST_CASE("ast_aggregate - unsupported aggregate name yields nullptr fallback (no throw)",
          "[ast_aggregate]")
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType{LogicalTypeId::DOUBLE}, 0));
  auto fn = make_dummy_aggregate(
    "stddev", {LogicalType{LogicalTypeId::DOUBLE}}, LogicalType{LogicalTypeId::DOUBLE});
  auto expr = duckdb::make_uniq<BoundAggregateExpression>(duckdb::BoundAggregateFunction(fn),
                                                          std::move(children),
                                                          nullptr,
                                                          nullptr,
                                                          AggregateType::NON_DISTINCT);

  std::unique_ptr<node> out;
  REQUIRE_NOTHROW(out = sirius::ast::from_duckdb(*expr));
  REQUIRE(out == nullptr);
}

TEST_CASE("ast_aggregate - an aggregate ORDER BY translates to trailing key arguments",
          "[ast_aggregate][distinct]")
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0));
  auto fn        = make_dummy_aggregate("first", {LogicalType::INTEGER}, LogicalType::INTEGER);
  auto expr      = duckdb::make_uniq<BoundAggregateExpression>(duckdb::BoundAggregateFunction(fn),
                                                          std::move(children),
                                                          nullptr,
                                                          nullptr,
                                                          AggregateType::NON_DISTINCT);
  auto order_bys = duckdb::make_uniq<duckdb::BoundOrderModifier>();
  order_bys->orders.emplace_back(
    duckdb::OrderType::DESCENDING,
    duckdb::OrderByNullType::NULLS_FIRST,
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType::DOUBLE, 2));
  order_bys->orders.emplace_back(
    duckdb::OrderType::ASCENDING,
    duckdb::OrderByNullType::NULLS_LAST,
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 1));
  expr->GetOrderBysMutable() = std::move(order_bys);

  auto out = sirius::ast::from_duckdb(*expr);
  REQUIRE(out);
  auto const& agg = out->get<aggregate>();
  REQUIRE(agg.function() == aggregate_id::first);
  REQUIRE(agg.arguments().size() == 3);
  CHECK(agg.arguments()[0]->get<reference>().column_index == 0);
  CHECK(agg.arguments()[1]->get<reference>().column_index == 2);
  CHECK(agg.arguments()[2]->get<reference>().column_index == 1);
  CHECK(agg.order() ==
        std::vector<order_modifier>{{sort_direction::descending, null_placement::first},
                                    {sort_direction::ascending, null_placement::last}});
}

TEST_CASE("ast_aggregate - an unresolved ORDER BY modifier yields nullptr",
          "[ast_aggregate][distinct]")
{
  bool const default_direction = GENERATE(false, true);
  CAPTURE(default_direction);
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0));
  auto fn        = make_dummy_aggregate("first", {LogicalType::INTEGER}, LogicalType::INTEGER);
  auto expr      = duckdb::make_uniq<BoundAggregateExpression>(duckdb::BoundAggregateFunction(fn),
                                                          std::move(children),
                                                          nullptr,
                                                          nullptr,
                                                          AggregateType::NON_DISTINCT);
  auto order_bys = duckdb::make_uniq<duckdb::BoundOrderModifier>();
  order_bys->orders.emplace_back(
    default_direction ? duckdb::OrderType::ORDER_DEFAULT : duckdb::OrderType::ASCENDING,
    default_direction ? duckdb::OrderByNullType::NULLS_LAST
                      : duckdb::OrderByNullType::ORDER_DEFAULT,
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 1));
  expr->GetOrderBysMutable() = std::move(order_bys);

  REQUIRE(sirius::ast::from_duckdb(*expr) == nullptr);
}

TEST_CASE("ast_aggregate - a FILTER that reads a BOOLEAN column translates to a trailing mask",
          "[ast_aggregate][row_selector]")
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0));
  auto fn   = make_dummy_aggregate("first", {LogicalType::INTEGER}, LogicalType::INTEGER);
  auto expr = duckdb::make_uniq<BoundAggregateExpression>(
    duckdb::BoundAggregateFunction(fn),
    std::move(children),
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType::BOOLEAN, 4),
    nullptr,
    AggregateType::NON_DISTINCT);
  auto order_bys = duckdb::make_uniq<duckdb::BoundOrderModifier>();
  order_bys->orders.emplace_back(
    duckdb::OrderType::ASCENDING,
    duckdb::OrderByNullType::NULLS_LAST,
    duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 2));
  expr->GetOrderBysMutable() = std::move(order_bys);

  auto out = sirius::ast::from_duckdb(*expr);
  REQUIRE(out);
  auto const& agg = out->get<aggregate>();
  CHECK(agg.filtered());
  REQUIRE(agg.arguments().size() == 3);
  CHECK(agg.arguments()[1]->get<reference>().column_index == 2);
  CHECK(agg.arguments()[2]->get<reference>().column_index == 4);
}

TEST_CASE("ast_aggregate - any other surviving FILTER yields nullptr",
          "[ast_aggregate][row_selector]")
{
  enum class surviving_filter { constant, integer_reference, boolean_reference_on_sum };
  auto const shape = GENERATE(surviving_filter::constant,
                              surviving_filter::integer_reference,
                              surviving_filter::boolean_reference_on_sum);
  CAPTURE(shape);
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 0));
  auto fn =
    make_dummy_aggregate(shape == surviving_filter::boolean_reference_on_sum ? "sum" : "first",
                         {LogicalType::INTEGER},
                         LogicalType::INTEGER);
  duckdb::unique_ptr<duckdb::Expression> filter;
  switch (shape) {
    case surviving_filter::constant:
      filter = duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BOOLEAN(true));
      break;
    case surviving_filter::integer_reference:
      filter = duckdb::make_uniq<BoundReferenceExpression>(LogicalType::INTEGER, 1);
      break;
    case surviving_filter::boolean_reference_on_sum:
      filter = duckdb::make_uniq<BoundReferenceExpression>(LogicalType::BOOLEAN, 1);
      break;
  }
  auto expr = duckdb::make_uniq<BoundAggregateExpression>(duckdb::BoundAggregateFunction(fn),
                                                          std::move(children),
                                                          std::move(filter),
                                                          nullptr,
                                                          AggregateType::NON_DISTINCT);
  REQUIRE(sirius::ast::from_duckdb(*expr) == nullptr);
}
