// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "expression/ast/node.hpp"
#include "planner/bound_parquet_scan.hpp"

#include <sirius-c/plan/prepare.h>

#include <memory>
#include <variant>

struct sirius_plan_node;

namespace sirius::planner {

struct prepared_node;

struct prepared_filter {
  std::unique_ptr<const prepared_node> input;
  std::unique_ptr<const ast::node> predicate;
};

struct prepared_output {
  sirius_output_delivery delivery;
  const sirius_plan_node& plan_node;
  std::unique_ptr<const prepared_node> input;
};

struct prepared_node {
  const sirius_plan_node& plan_node;  ///< Original node, retained by the prepared plan.
  std::variant<bound_parquet_scan, prepared_filter> binding;
};

}  // namespace sirius::planner
