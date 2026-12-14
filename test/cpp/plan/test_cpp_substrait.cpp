// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "substrait_fixture.h"

#include <catch2/catch_test_macros.hpp>
#include <sirius/plan/plan.hpp>

#include <algorithm>
#include <iterator>
#include <span>
#include <vector>

extern "C" int sirius_test_c_substrait(void);

TEST_CASE("C99 Substrait import preserves ownership and reports failures", "[public_substrait]")
{
  CHECK(sirius_test_c_substrait() == 0);
}

TEST_CASE("C++ Substrait plans own their decoded data", "[public_substrait]")
{
  auto root = [] {
    std::vector<std::uint8_t> bytes(std::begin(substrait_scan_bytes),
                                    std::end(substrait_scan_bytes));
    auto plan = sirius::Plan::from_substrait(bytes);
    REQUIRE(plan.has_value());
    std::fill(bytes.begin(), bytes.end(), 0xff);
    auto copy        = *plan;
    copy             = *plan;
    auto description = copy.describe();
    REQUIRE(description.has_value());
    CHECK(description->find("/does-not-exist/sirius orders.parquet") != std::string::npos);
    return copy.root();
  }();
  CHECK(root.kind() == sirius::PlanNodeKind::filter);
  auto input = root.input();
  REQUIRE(input.has_value());
  CHECK(input->kind() == sirius::PlanNodeKind::parquet_scan);
  auto schema = root.schema();
  REQUIRE(schema.size() == 1);
  auto field = schema.field(0);
  REQUIRE(field.has_value());
  CHECK(field->name == "id");
  CHECK(field->type == sirius::DataType::int64);
  CHECK(field->nullable);
}

TEST_CASE("C++ Substrait import returns owned diagnostics", "[public_substrait]")
{
  const std::uint8_t malformed[]   = {0xff};
  const std::uint8_t unsupported[] = {0x32, 0x00};
  for (auto bytes : {std::span<const std::uint8_t>{},
                     std::span<const std::uint8_t>{malformed},
                     std::span<const std::uint8_t>{unsupported}}) {
    auto plan = sirius::Plan::from_substrait(bytes);
    REQUIRE_FALSE(plan.has_value());
    CHECK(plan.error().code == sirius::ErrorCode::invalid_argument);
    CHECK_FALSE(plan.error().message.empty());
  }
}
