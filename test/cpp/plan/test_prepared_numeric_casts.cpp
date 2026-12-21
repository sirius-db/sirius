// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/plan_internal.hpp"
#include "expression/ast/node.hpp"
#include "planner/prepared_expression_lowering.hpp"
#include "sirius/exception.hpp"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <limits>

TEST_CASE("Public numeric literals and casts lower to typed strict execution expressions",
          "[public_plan][prepared_numeric_casts]")
{
  namespace plan                                      = sirius::c_api::plan;
  const sirius_data_type types[]                      = {SIRIUS_TYPE_BOOLEAN,
                                                         SIRIUS_TYPE_INT32,
                                                         SIRIUS_TYPE_INT64,
                                                         SIRIUS_TYPE_FLOAT32,
                                                         SIRIUS_TYPE_FLOAT64};
  const sirius::type_id engine_types[]                = {sirius::type_id::BOOLEAN,
                                                         sirius::type_id::INTEGER,
                                                         sirius::type_id::BIGINT,
                                                         sirius::type_id::FLOAT,
                                                         sirius::type_id::DOUBLE};
  std::array<sirius_expression::value_type, 5> values = {true, int32_t{3}, int64_t{4}, 0.1f, 0.2};
  for (size_t from = 0; from < 5; ++from) {
    sirius_expression input(types[from], false, {}, std::move(values[from]), 1);
    auto literal = sirius::planner::lower_prepared_expression(input);
    CHECK(literal->get<sirius::ast::constant>().return_type().id() == engine_types[from]);
    if (from == 3) CHECK(std::get<float>(literal->get<sirius::ast::constant>().payload) == 0.1f);
    for (size_t to = 0; to < 5; ++to) {
      if (from == to) continue;
      CAPTURE(from, to);
      for (bool null_input : {false, true}) {
        sirius_expression null(types[from], true, {}, plan::null_literal{}, 1);
        sirius_expression* raw = nullptr;
        REQUIRE(sirius_expression_cast(null_input ? &null : &input, types[to], &raw, nullptr) ==
                SIRIUS_SUCCESS);
        const plan::owner<sirius_expression> converted(raw);
        auto lowered     = sirius::planner::lower_prepared_expression(*converted);
        const auto& cast = lowered->get<sirius::ast::cast>();
        CHECK(cast.target_type.id() == engine_types[to]);
        CHECK_FALSE(cast.try_cast);
        CHECK(cast.kind == sirius::ast::cast_kind::semantic);
        const auto& constant = cast.child->get<sirius::ast::constant>();
        CHECK(constant.return_type().id() == engine_types[from]);
        CHECK(std::holds_alternative<sirius::null_value>(constant.payload) == null_input);
      }
    }
  }
}

TEST_CASE("Public casts preserve expanded expression limits and saturate their size",
          "[public_plan][prepared_numeric_casts]")
{
  namespace plan         = sirius::c_api::plan;
  sirius_expression* raw = nullptr;
  REQUIRE(sirius_expression_literal_boolean(1, &raw, nullptr) == SIRIUS_SUCCESS);
  plan::owner<sirius_expression> input(raw);
  for (int i = 0; i < 255; ++i) {
    REQUIRE(sirius_expression_compare(
              input.get(), SIRIUS_COMPARISON_EQUAL, input.get(), &raw, nullptr) == SIRIUS_SUCCESS);
    // Test both an ordinary oversized DAG and a saturating DAG without exceeding depth.
    if (i == 19 || i == 100) {
      plan::owner<sirius_expression> expression(raw);
      REQUIRE(sirius_expression_cast(expression.get(), SIRIUS_TYPE_INT32, &raw, nullptr) ==
              SIRIUS_SUCCESS);
      plan::owner<sirius_expression> converted(raw);
      const auto maximum = std::numeric_limits<size_t>::max();
      CHECK(converted->expanded_nodes ==
            (expression->expanded_nodes == maximum ? maximum : expression->expanded_nodes + 1));
      CHECK_THROWS_AS(sirius::planner::lower_prepared_expression(*converted),
                      sirius::not_implemented_exception);
      input = std::move(expression);
    } else {
      input.reset(raw);
    }
  }
}
