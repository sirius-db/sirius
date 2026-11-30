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

/**
 * @file filter_set_test_utils.hpp
 * @brief What an operator test needs to show that the operator evaluates its predicate as a Filter
 * Set: a pipeline that selects `NVRTC_JIT`, the only strategy that reports Overflow Poison, and the
 * two filters `CAST(#0 AS INTEGER) = 100` and `#1 < 2` over a BIGINT and an INTEGER column.
 *
 * The cast is the first filter. As the predicate of a FILTER operator, whose operands run in their
 * written order, the AND of the two raises for a row whose BIGINT does not fit an INTEGER; as a
 * Filter Set it raises only when `#1 < 2` does not exclude that row.
 */

#pragma once

#include <duckdb/planner/expression.hpp>
#include <duckdb/planner/expression/bound_cast_expression.hpp>
#include <duckdb/planner/expression/bound_comparison_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <expression_evaluator/expression_evaluator_strategy.hpp>
#include <pipeline/pipeline_build_context.hpp>
#include <pipeline/sirius_pipeline.hpp>
#include <sirius_config.hpp>

#include <cstdint>
#include <memory>
#include <utility>

namespace sirius::test::operator_utils {

/** @brief A BIGINT that `CAST(.. AS INTEGER)` overflows on. */
inline constexpr std::int64_t beyond_integer = std::int64_t{1} << 40;

/** @brief What the error names when the cast of `narrowing_cast_is_100` overflows. */
inline constexpr char const* narrowing_cast_site = "CAST(BIGINT AS INTEGER)";

/** @brief Returns a pipeline whose operators evaluate their expressions with `NVRTC_JIT`. */
[[nodiscard]] inline std::shared_ptr<sirius::pipeline::sirius_pipeline> make_nvrtc_jit_pipeline()
{
  auto params                 = std::make_shared<sirius::operator_params>();
  params->expression_strategy = sirius::expression_evaluator_strategy::NVRTC_JIT;
  return std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr, true, 1, std::move(params)});
}

/** @brief Returns `CAST(#column AS INTEGER) = 100` over the BIGINT column at @p column. */
[[nodiscard]] inline duckdb::unique_ptr<duckdb::Expression> narrowing_cast_is_100(
  duckdb::idx_t column)
{
  return duckdb::BoundComparisonExpression::Create(
    duckdb::ExpressionType::COMPARE_EQUAL,
    duckdb::BoundCastExpression::AddDefaultCastToType(
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BIGINT, column),
      duckdb::LogicalType::INTEGER),
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::INTEGER(100)));
}

/** @brief Returns `#column < 2` over the INTEGER column at @p column. */
[[nodiscard]] inline duckdb::unique_ptr<duckdb::Expression> is_below_2(duckdb::idx_t column)
{
  return duckdb::BoundComparisonExpression::Create(
    duckdb::ExpressionType::COMPARE_LESSTHAN,
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::INTEGER, column),
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::INTEGER(2)));
}

}  // namespace sirius::test::operator_utils
