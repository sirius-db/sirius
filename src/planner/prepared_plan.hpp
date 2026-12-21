// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "expression/ast/node.hpp"
#include "planner/bound_parquet_scan.hpp"

#include <sirius-c/plan/prepare.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <variant>
#include <vector>

struct sirius_plan_node;

namespace sirius::planner {

struct prepared_node;

struct prepared_filter {
  std::unique_ptr<const prepared_node> input;
  std::unique_ptr<const ast::node> predicate;
};

struct prepared_project {
  std::unique_ptr<const prepared_node> input;
  std::vector<std::unique_ptr<const ast::node>> columns;
};

struct prepared_aggregate {
  std::unique_ptr<const prepared_node> input;
  // Identity input columns followed by Float32-to-Float64 casts needed by SUM/AVG.
  std::vector<std::unique_ptr<const ast::node>> input_columns;
  std::vector<std::unique_ptr<const ast::node>> groups;
  std::vector<std::unique_ptr<const ast::node>> measures;
  std::vector<logical_type> types;
  // Restore the public result types after the engine's wide-integer SUM.
  std::vector<std::unique_ptr<const ast::node>> output_columns;
};

struct prepared_sort_key {
  std::size_t column;
  bool descending;
  bool nulls_first;
};

struct prepared_sort {
  std::unique_ptr<const prepared_node> input;
  std::vector<prepared_sort_key> keys;
};

struct prepared_top_n {
  std::unique_ptr<const prepared_node> input;
  std::vector<prepared_sort_key> keys;
  std::size_t limit;
};

struct prepared_output {
  sirius_output_delivery delivery;
  const sirius_plan_node& plan_node;
  std::unique_ptr<const prepared_node> input;
};

struct prepared_node {
  const sirius_plan_node& plan_node;  ///< Original node, retained by the prepared plan.
  std::variant<bound_parquet_scan,
               prepared_filter,
               prepared_project,
               prepared_aggregate,
               prepared_sort,
               prepared_top_n>
    binding;
};

// The only leaf is a bound scan; all other prepared nodes have one input.
inline const prepared_node* prepared_input(const prepared_node& node)
{
  return std::visit(
    []<class T>(const T& binding) -> const prepared_node* {
      if constexpr (std::is_same_v<T, bound_parquet_scan>)
        return nullptr;
      else
        return binding.input.get();
    },
    node.binding);
}

}  // namespace sirius::planner
