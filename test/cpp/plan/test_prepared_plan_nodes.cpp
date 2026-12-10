// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/plan_internal.hpp"
#include "planner/prepared_plan_binding.hpp"
#include "sirius/exception.hpp"

#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <limits>

namespace {
namespace ir    = sirius::c_api::plan;
namespace bound = sirius::planner;

template <class T, class F, class... Args>
ir::owner<T> make(F function, Args... args)
{
  T* result = nullptr;
  REQUIRE(function(args..., &result, nullptr) == SIRIUS_SUCCESS);
  return ir::owner<T>(result);
}

auto scan(std::string_view path = "missing.parquet")
{
  const sirius_field fields[] = {{"key", 3, SIRIUS_TYPE_STRING, 1},
                                 {"value", 5, SIRIUS_TYPE_FLOAT32, 1},
                                 {"units", 5, SIRIUS_TYPE_INT64, 1},
                                 {"day", 3, SIRIUS_TYPE_DATE32, 1}};
  auto schema = make<sirius_schema>(sirius_schema_create, fields, std::size(fields));
  return make<sirius_plan_node>(sirius_plan_scan_parquet, path.data(), path.size(), schema.get());
}

auto finish(const sirius_plan_node* node)
{
  auto output = make<sirius_plan_node>(sirius_plan_output, node, "result", std::size_t{6});
  return make<sirius_plan>(sirius_plan_from_root, output.get());
}

auto bind(const sirius_plan_node* node)
{
  // prepared_output contains references, so keep the public plan alive beside it.
  auto plan    = finish(node);
  auto binding = bound::bind_prepared_plan(*plan, SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW);
  return std::pair{std::move(plan), std::move(binding)};
}
}  // namespace

TEST_CASE("Public binding preserves every unary node and binds the scan underneath without IO",
          "[public_plan][prepared_nodes]")
{
  auto input = scan();
  auto key   = make<sirius_expression>(sirius_expression_column, input.get(), std::size_t{0});
  auto value = make<sirius_expression>(sirius_expression_column, input.get(), std::size_t{1});
  const sirius_named_expression columns[] = {{key.get(), "key", 3}, {value.get(), "value", 5}};
  auto project =
    make<sirius_plan_node>(sirius_plan_project, input.get(), columns, std::size(columns));
  const std::size_t keys[]        = {0};
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_AVG, 1, "mean", 4}};
  auto aggregate                  = make<sirius_plan_node>(sirius_plan_aggregate,
                                          project.get(),
                                          sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                          keys,
                                          std::size(keys),
                                          measures,
                                          std::size(measures));
  const sirius_sort_key order[]   = {{1, SIRIUS_SORT_DESCENDING, SIRIUS_NULLS_FIRST}};
  auto sorted = make<sirius_plan_node>(sirius_plan_sort, aggregate.get(), order, std::size(order));
  auto top =
    make<sirius_plan_node>(sirius_plan_top_n, sorted.get(), uint64_t{2}, order, std::size(order));
  auto [plan, output] = bind(top.get());
  const auto& limit   = std::get<bound::prepared_top_n>(output.input->binding);
  CHECK(limit.limit == 2);
  CHECK(limit.keys[0].column == 1);
  CHECK(limit.keys[0].descending);
  CHECK(limit.keys[0].nulls_first);
  REQUIRE(std::holds_alternative<bound::prepared_sort>(limit.input->binding));
  const auto* node  = output.input.get();
  std::size_t depth = 0;
  while (const auto* next = bound::prepared_input(*node)) {
    node = next;
    ++depth;
  }
  CHECK(depth == 4);
  const auto& source = std::get<bound::bound_parquet_scan>(node->binding);
  CHECK(source.files[0].path == (std::filesystem::current_path() / "missing.parquet").native());
  CHECK(source.columns[0].type.id() == sirius::type_id::VARCHAR);
  CHECK(source.columns[3].type.id() == sirius::type_id::DATE);
}

TEST_CASE("Public aggregate binding widens Float32 once and checks integer SUM at finalization",
          "[public_plan][prepared_nodes]")
{
  auto input                      = scan();
  const std::size_t keys[]        = {0};
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_AVG, 1, "mean", 4},
                                     {SIRIUS_AGGREGATE_MIN, 3, "first_day", 9},
                                     {SIRIUS_AGGREGATE_SUM, 1, "total", 5},
                                     {SIRIUS_AGGREGATE_SUM, 2, "units", 5},
                                     {SIRIUS_AGGREGATE_COUNT_STAR, 999, "rows", 4}};
  auto aggregate                  = make<sirius_plan_node>(sirius_plan_aggregate,
                                          input.get(),
                                          sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                          keys,
                                          std::size(keys),
                                          measures,
                                          std::size(measures));
  auto [plan, output]             = bind(aggregate.get());
  const auto& binding             = std::get<bound::prepared_aggregate>(output.input->binding);
  REQUIRE(binding.input_columns.size() == 5);
  CHECK(binding.input_columns.back()->get<sirius::ast::cast>().target_type.id() ==
        sirius::type_id::DOUBLE);
  CHECK(binding.measures[0]->get<sirius::ast::aggregate>().function() == sirius::aggregate_id::avg);
  CHECK(binding.measures[0]
          ->get<sirius::ast::aggregate>()
          .arguments()[0]
          ->get<sirius::ast::reference>()
          .column_index == 4);
  CHECK(binding.measures[2]
          ->get<sirius::ast::aggregate>()
          .arguments()[0]
          ->get<sirius::ast::reference>()
          .column_index == 4);
  CHECK(binding.measures.back()->get<sirius::ast::aggregate>().arguments().empty());
  CHECK(binding.types[4].id() == sirius::type_id::HUGEINT);
  REQUIRE(binding.output_columns.size() == 6);
  const auto& cast = binding.output_columns[4]->get<sirius::ast::cast>();
  CHECK(cast.target_type.id() == sirius::type_id::BIGINT);
  CHECK_FALSE(cast.try_cast);
  CHECK(cast.child->get<sirius::ast::reference>().return_type().id() == sirius::type_id::HUGEINT);
}

TEST_CASE("Public preparation refuses top-N limits before the engine can narrow them",
          "[public_plan][prepared_nodes]")
{
  auto input                    = scan();
  const sirius_sort_key order[] = {{1, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST}};
  auto top                      = make<sirius_plan_node>(
    sirius_plan_top_n, input.get(), std::numeric_limits<uint64_t>::max(), order, std::size(order));
  CHECK_THROWS_AS(bind(top.get()), sirius::not_implemented_exception);
  CHECK_THROWS_AS(bind(scan("s3://bucket/key").get()), sirius::not_implemented_exception);
}

TEST_CASE("Public projection expression expansion is bounded across its columns",
          "[public_plan][prepared_nodes]")
{
  auto input      = scan();
  auto expression = make<sirius_expression>(sirius_expression_literal_boolean, uint32_t{1});
  for (int i = 0; i < 15; ++i) {
    expression = make<sirius_expression>(sirius_expression_compare,
                                         expression.get(),
                                         sirius_comparison{SIRIUS_COMPARISON_EQUAL},
                                         expression.get());
  }
  CHECK(expression->expanded_nodes < ir::max_expanded_nodes);
  const sirius_named_expression columns[] = {{expression.get(), "a", 1},
                                             {expression.get(), "b", 1}};
  auto project =
    make<sirius_plan_node>(sirius_plan_project, input.get(), columns, std::size(columns));
  CHECK_THROWS_AS(bind(project.get()), sirius::not_implemented_exception);
}

TEST_CASE("Public binding accepts every constructible SINGLE measure over all public types",
          "[public_plan][prepared_nodes]")
{
  const sirius_field fields[] = {{"boolean", 7, SIRIUS_TYPE_BOOLEAN, 1},
                                 {"i32", 3, SIRIUS_TYPE_INT32, 1},
                                 {"i64", 3, SIRIUS_TYPE_INT64, 1},
                                 {"f32", 3, SIRIUS_TYPE_FLOAT32, 1},
                                 {"f64", 3, SIRIUS_TYPE_FLOAT64, 1},
                                 {"text", 4, SIRIUS_TYPE_STRING, 1},
                                 {"date", 4, SIRIUS_TYPE_DATE32, 1}};
  auto schema = make<sirius_schema>(sirius_schema_create, fields, std::size(fields));
  auto input  = make<sirius_plan_node>(
    sirius_plan_scan_parquet, "missing.parquet", std::size_t{15}, schema.get());
  for (std::size_t col = 0; col < std::size(fields); ++col) {
    for (auto function : {SIRIUS_AGGREGATE_COUNT_STAR,
                          SIRIUS_AGGREGATE_COUNT,
                          SIRIUS_AGGREGATE_MIN,
                          SIRIUS_AGGREGATE_MAX,
                          SIRIUS_AGGREGATE_SUM,
                          SIRIUS_AGGREGATE_AVG}) {
      const bool numeric = col >= 1 && col <= 4;
      if (!numeric && (function == SIRIUS_AGGREGATE_SUM || function == SIRIUS_AGGREGATE_AVG))
        continue;
      CAPTURE(col, function);
      const sirius_measure measure{static_cast<sirius_aggregate_function>(function), col, "m", 1};
      auto node           = make<sirius_plan_node>(sirius_plan_aggregate,
                                         input.get(),
                                         sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                         static_cast<const std::size_t*>(nullptr),
                                         std::size_t{0},
                                         &measure,
                                         std::size_t{1});
      auto [plan, output] = bind(node.get());
      const auto& binding = std::get<bound::prepared_aggregate>(output.input->binding);
      CHECK(binding.groups.empty());
      REQUIRE(binding.measures.size() == 1);
      CHECK(binding.measures[0]->get<sirius::ast::aggregate>().arguments().size() ==
            (function == SIRIUS_AGGREGATE_COUNT_STAR ? 0 : 1));
    }
  }
  const std::size_t keys[] = {0, 5, 6};
  auto distinct            = make<sirius_plan_node>(sirius_plan_aggregate,
                                         input.get(),
                                         sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                         keys,
                                         std::size(keys),
                                         static_cast<const sirius_measure*>(nullptr),
                                         std::size_t{0});
  auto [plan, output]      = bind(distinct.get());
  const auto& binding      = std::get<bound::prepared_aggregate>(output.input->binding);
  CHECK(binding.groups.size() == 3);
  CHECK(binding.measures.empty());
}

TEST_CASE("Public projection binding lowers logical CASE null string and date expressions",
          "[public_plan][prepared_nodes]")
{
  auto input   = scan();
  auto text    = make<sirius_expression>(sirius_expression_column, input.get(), std::size_t{0});
  auto day     = make<sirius_expression>(sirius_expression_column, input.get(), std::size_t{3});
  auto missing = make<sirius_expression>(sirius_expression_is_null, text.get());
  auto present = make<sirius_expression>(sirius_expression_is_not_null, text.get());
  auto negated = make<sirius_expression>(sirius_expression_not, missing.get());
  const sirius_expression* predicates[] = {missing.get(), present.get(), negated.get()};
  auto any                              = make<sirius_expression>(sirius_expression_logical,
                                     sirius_logical{SIRIUS_LOGICAL_OR},
                                     predicates,
                                     std::size(predicates));
  const sirius_case_branch branches[]   = {{missing.get(), present.get()}};
  auto choice =
    make<sirius_expression>(sirius_expression_case, branches, std::size(branches), negated.get());
  auto pattern = make<sirius_expression>(sirius_expression_literal_string, "g%", std::size_t{2});
  const sirius_expression* like_args[] = {text.get(), pattern.get()};
  auto like                            = make<sirius_expression>(
    sirius_expression_call, "like", std::size_t{4}, like_args, std::size(like_args));
  auto start  = make<sirius_expression>(sirius_expression_literal_int32, int32_t{1});
  auto length = make<sirius_expression>(sirius_expression_literal_int32, int32_t{2});
  const sirius_expression* substring_args[] = {text.get(), start.get(), length.get()};
  auto substring                            = make<sirius_expression>(
    sirius_expression_call, "substring", std::size_t{9}, substring_args, std::size(substring_args));
  const sirius_expression* year_args[] = {day.get()};
  auto year                            = make<sirius_expression>(
    sirius_expression_call, "year", std::size_t{4}, year_args, std::size(year_args));
  const sirius_named_expression columns[] = {{any.get(), "any", 3},
                                             {choice.get(), "choice", 6},
                                             {like.get(), "like", 4},
                                             {substring.get(), "substring", 9},
                                             {year.get(), "year", 4}};
  auto project =
    make<sirius_plan_node>(sirius_plan_project, input.get(), columns, std::size(columns));
  auto [plan, output] = bind(project.get());
  const auto& binding = std::get<bound::prepared_project>(output.input->binding);
  CHECK(binding.columns[0]->get<sirius::ast::conjunction>().children.size() == 3);
  CHECK(binding.columns[1]->get<sirius::ast::case_expr>().cases.size() == 1);
  CHECK_FALSE(binding.columns[1]->get<sirius::ast::case_expr>().eager);
  CHECK(binding.columns[2]->get<sirius::ast::function_call>().function() ==
        sirius::function_id::like);
  CHECK(binding.columns[3]->get<sirius::ast::function_call>().function() ==
        sirius::function_id::substring);
  CHECK(binding.columns[4]->get<sirius::ast::function_call>().function() ==
        sirius::function_id::year);
}

TEST_CASE("Preparation bounds arithmetic DAG expansion even without cached size accounting",
          "[public_plan][prepared_nodes]")
{
  auto input      = scan();
  auto expression = make<sirius_expression>(sirius_expression_literal_int64, int64_t{1});
  for (int i = 0; i < 17; ++i)
    expression = make<sirius_expression>(sirius_expression_binary,
                                         expression.get(),
                                         sirius_binary_operator{SIRIUS_BINARY_ADD},
                                         expression.get());
  const sirius_named_expression columns[] = {{expression.get(), "sum", 3}};
  auto project =
    make<sirius_plan_node>(sirius_plan_project, input.get(), columns, std::size(columns));
  CHECK_THROWS_AS(bind(project.get()), sirius::not_implemented_exception);
}

TEST_CASE("Public preparation rejects explicit aggregate states instead of computing SINGLE",
          "[public_plan][prepared_nodes]")
{
  auto input                      = scan();
  const std::size_t keys[]        = {0};
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_AVG, 1, "mean", 4}};
  auto partial                    = make<sirius_plan_node>(sirius_plan_aggregate,
                                        input.get(),
                                        sirius_aggregate_phase{SIRIUS_AGGREGATE_PARTIAL},
                                        keys,
                                        std::size(keys),
                                        measures,
                                        std::size(measures));
  const sirius_measure merged[]   = {{SIRIUS_AGGREGATE_AVG, 1, "mean", 4}};
  auto final                      = make<sirius_plan_node>(sirius_plan_aggregate,
                                      partial.get(),
                                      sirius_aggregate_phase{SIRIUS_AGGREGATE_FINAL},
                                      keys,
                                      std::size(keys),
                                      merged,
                                      std::size(merged));
  CHECK_THROWS_AS(bind(partial.get()), sirius::not_implemented_exception);
  CHECK_THROWS_AS(bind(final.get()), sirius::not_implemented_exception);
}
