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

#include "planner/sirius_plan_sort_exchange.hpp"

#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "op/sirius_physical_passthrough_sink.hpp"
#include "op/sirius_physical_sort_key_sample.hpp"
#include "op/sirius_physical_sort_partition.hpp"
#include "op/sirius_physical_sort_sample.hpp"

#include <stdexcept>
#include <utility>

namespace sirius::planner {

sort_exchange_options sort_exchange_options::from(operator_params const& params,
                                                  op::split_equal_keys split)
{
  sort_exchange_options options{split};
  options.sort_sample_bytes             = params.sort_sample_bytes;
  options.max_partition_bytes           = params.max_sort_partition_bytes;
  options.max_partition_memory_fraction = params.max_sort_partition_memory_fraction;
  options.merge                         = op::merge::merge_settings::from(params);
  options.coalesce_string_keys = params.sort_coalesce_string_keys && params.sort_key_encoding;
  return options;
}

bool sort_runs_coalescible(op::sirius_physical_order const& order,
                           duckdb::vector<logical_type> const& input_types,
                           bool coalesce_string_keys)
{
  for (auto const& type : input_types) {
    if (!type.is_fixed_width() && !type.is_varchar()) { return false; }
  }
  for (auto const& key : order.orders) {
    if (key.expression->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
      return false;
    }
    auto const index = key.expression->Cast<duckdb::BoundReferenceExpression>().Index();
    if (index >= input_types.size()) { return false; }
    if (input_types[index].is_varchar() && !coalesce_string_keys) { return false; }
  }
  return true;
}

duckdb::unique_ptr<op::sirius_physical_operator> build_sort_exchange(
  duckdb::unique_ptr<op::sirius_physical_order> order, sort_exchange_options const& options)
{
  if (!order || order->children.empty()) {
    throw std::invalid_argument("Sort exchange requires an ORDER_BY with a child input");
  }
  auto* order_ptr = order.get();

  auto original_projections = order_ptr->projections;
  auto const& child_types   = order_ptr->children[0]->types;

  duckdb::vector<std::size_t> identity_proj;
  identity_proj.reserve(child_types.size());
  for (std::size_t col_idx = 0; col_idx < child_types.size(); col_idx++) {
    identity_proj.push_back(col_idx);
  }
  order_ptr->projections = std::move(identity_proj);
  order_ptr->types       = child_types;

  if (options.run_limits &&
      sort_runs_coalescible(*order_ptr, child_types, options.coalesce_string_keys)) {
    auto input = std::move(order_ptr->children[0]);
    order_ptr->enable_run_coalescing(*options.run_limits, input->get_physical_types());
    auto sink = duckdb::make_uniq<op::sirius_physical_passthrough_sink>(
      input->types, input->estimated_cardinality, "default");
    if (input->has_physical_overrides()) { sink->set_physical_types(input->get_physical_types()); }
    sink->children.push_back(std::move(input));
    order_ptr->children[0] = std::move(sink);
  }

  auto sample =
    duckdb::make_uniq<op::sirius_physical_sort_sample>(order_ptr,
                                                       options.split_equal_keys,
                                                       options.sort_sample_bytes,
                                                       options.max_partition_bytes,
                                                       options.max_partition_memory_fraction);
  if (options.boundary_key_count) { sample->set_boundary_key_count(*options.boundary_key_count); }
  {
    // What the range count is derived from besides the data size: which merge every range
    // takes (a one-shot merge must hold a whole range on one GPU), how many GPUs there are and
    // how many merge tasks each runs at once.
    op::sort_range_policy policy;
    policy.auto_sizing   = options.auto_range_sizing;
    policy.one_shot_only = options.merge.mode == sort_merge_mode::one_shot;
    policy.windowed_only = options.merge.mode == sort_merge_mode::windowed;
    if (options.device_budget) {
      auto const budget        = options.device_budget(nullptr);
      policy.merge_concurrency = budget.concurrent_tasks;
      policy.num_gpus          = budget.num_devices;
      if (!policy.one_shot_only && !policy.windowed_only) {
        // 'auto': MERGE_SORT takes the one-shot merge when a range and its output fit this
        // share of the GPU (merge::choose_route); the output is as large as the range.
        auto const merge_config = op::merge::derive_merge_config(options.merge, budget, 1, 1);
        policy.auto_one_shot_range_bytes = static_cast<std::size_t>(
          merge_config.one_shot_fraction * static_cast<double>(budget.gpu_total_bytes) / 2.0);
      }
    }
    sample->set_range_policy(policy);
  }
  sample->set_input_backlog_bytes(options.input_backlog_bytes);
  auto* sample_ptr = sample.get();
  auto key_sample =
    duckdb::make_uniq<op::sirius_physical_sort_key_sample>(order_ptr, sample_ptr->key_sample());
  key_sample->children.push_back(std::move(order));
  sample->children.push_back(std::move(key_sample));

  auto partition = duckdb::make_uniq<op::sirius_physical_sort_partition>(order_ptr);
  partition->set_range_layout(sample_ptr->range_layout());
  partition->children.push_back(std::move(sample));

  auto merge = duckdb::make_uniq<op::sirius_physical_merge_sort>(order_ptr);
  merge->set_merge_settings(options.merge);
  if (options.device_budget) { merge->set_device_budget_provider(options.device_budget); }

  bool is_identity = (original_projections.size() == order_ptr->types.size());
  if (is_identity) {
    for (std::size_t i = 0; i < original_projections.size(); i++) {
      if (original_projections[i] != i) {
        is_identity = false;
        break;
      }
    }
  }
  if (!is_identity) {
    duckdb::vector<logical_type> output_types;
    output_types.reserve(original_projections.size());
    for (auto idx : original_projections) {
      output_types.push_back(order_ptr->types[idx]);
    }
    merge->set_final_projections(std::move(original_projections), std::move(output_types));
  }

  merge->children.push_back(std::move(partition));
  return merge;
}

}  // namespace sirius::planner
