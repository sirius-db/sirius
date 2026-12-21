// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/prepared_plan_lowering.hpp"

#include "c_api/engine_type.hpp"
#include "c_api/plan_internal.hpp"
#include "expression/ast/utils.hpp"
#include "helper/type_conversions.hpp"
#include "op/partition/consumer_partition_policy.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_top_n.hpp"
#include "op/sirius_physical_top_n_merge.hpp"
#include "op/sirius_physical_ungrouped_aggregate.hpp"
#include "op/sirius_physical_ungrouped_aggregate_merge.hpp"
#include "planner/prepared_plan.hpp"
#include "planner/sirius_plan_sort_exchange.hpp"
#include "transparent/read_view_registry.hpp"

#include <duckdb/planner/expression/bound_reference_expression.hpp>

#include <numeric>
#include <variant>

namespace sirius::planner {
namespace {

duckdb::unique_ptr<op::sirius_physical_operator> lower_filter(
  const prepared_filter& filter, duckdb::unique_ptr<op::sirius_physical_operator> input)
{
  auto result = duckdb::make_uniq<op::sirius_physical_filter>(
    input->types, ast::clone(*filter.predicate), input->estimated_cardinality);
  result->children.push_back(std::move(input));
  return result;
}

using operator_ptr = duckdb::unique_ptr<op::sirius_physical_operator>;

duckdb::vector<logical_type> output_types(const sirius_plan_node& node)
{
  duckdb::vector<logical_type> result;
  for (const auto& field : node.schema->fields)
    result.push_back(c_api::engine_type(field.type));
  return result;
}

duckdb::vector<std::unique_ptr<ast::node>> clone_columns(
  const std::vector<std::unique_ptr<const ast::node>>& columns)
{
  duckdb::vector<std::unique_ptr<ast::node>> result;
  for (const auto& column : columns)
    result.push_back(ast::clone(*column));
  return result;
}

operator_ptr projection(duckdb::vector<logical_type> types,
                        const std::vector<std::unique_ptr<const ast::node>>& columns,
                        operator_ptr input)
{
  auto result = duckdb::make_uniq<op::sirius_physical_projection>(
    std::move(types), clone_columns(columns), input->estimated_cardinality);
  result->children.push_back(std::move(input));
  return result;
}

duckdb::vector<duckdb::BoundOrderByNode> order_keys(const prepared_node& node,
                                                    const std::vector<prepared_sort_key>& keys)
{
  duckdb::vector<duckdb::BoundOrderByNode> result;
  for (const auto& key : keys)
    result.emplace_back(
      key.descending ? duckdb::OrderType::DESCENDING : duckdb::OrderType::ASCENDING,
      key.nulls_first ? duckdb::OrderByNullType::NULLS_FIRST : duckdb::OrderByNullType::NULLS_LAST,
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(
        to_duckdb(c_api::engine_type(node.plan_node.schema->fields[key.column].type)), key.column));
  return result;
}

operator_ptr lower_aggregate(const sirius_plan_node& node,
                             const prepared_aggregate& aggregate,
                             operator_ptr input,
                             const operator_params& options,
                             duckdb::SiriusContext& runtime)
{
  if (!aggregate.input_columns.empty()) {
    duckdb::vector<logical_type> types;
    for (const auto& column : aggregate.input_columns)
      types.push_back(column->return_type());
    input = projection(std::move(types), aggregate.input_columns, std::move(input));
  }
  duckdb::vector<logical_type> types(aggregate.types.begin(), aggregate.types.end());
  operator_ptr result;
  if (aggregate.groups.empty()) {
    auto local = duckdb::make_uniq<op::sirius_physical_ungrouped_aggregate>(
      types, clone_columns(aggregate.measures), 0);
    local->children.push_back(std::move(input));
    auto merge   = duckdb::make_uniq<op::sirius_physical_ungrouped_aggregate_merge>(local.get());
    local->types = local->get_local_output_types();
    merge->children.push_back(std::move(local));
    result = std::move(merge);
  } else {
    auto local = duckdb::make_uniq<op::sirius_physical_grouped_aggregate>(
      types, clone_columns(aggregate.measures), clone_columns(aggregate.groups), 0);
    local->children.push_back(std::move(input));
    auto merge = duckdb::make_uniq<op::sirius_physical_grouped_aggregate_merge>(
      local.get(), options.hash_partition_bytes);
    local->types   = local->local_types;
    auto alternate = local->wide_integer_sum_partial_types();
    local->set_alternate_physical_types(alternate);
    auto partition = duckdb::make_uniq<op::sirius_physical_partition>(
      local->types,
      0,
      op::partition_spec{local->get_output_grouping_indices(), {}, true},
      op::MemoryBarrierType::FULL,
      &runtime,
      options.enable_runtime_size_estimation);
    partition->set_alternate_physical_types(std::move(alternate));
    partition->children.push_back(std::move(local));
    op::bind_partition_input(*merge, *partition);
    merge->children.push_back(std::move(partition));
    result = std::move(merge);
  }
  if (!aggregate.output_columns.empty())
    result = projection(output_types(node), aggregate.output_columns, std::move(result));
  return result;
}

duckdb::unique_ptr<op::sirius_physical_operator> lower_node(
  const prepared_node& node,
  const operator_params& options,
  duckdb::SiriusContext& runtime,
  const std::shared_ptr<transparent::read_view_registry>& read_views,
  const scan_contract_provenance& provenance,
  uint64_t& next_scan_id)
{
  auto lower_input = [&](const prepared_node& child) {
    return lower_node(child, options, runtime, read_views, provenance, next_scan_id);
  };
  return std::visit(
    [&]<class T>(const T& binding) -> operator_ptr {
      if constexpr (std::is_same_v<T, bound_parquet_scan>) {
        return make_bound_parquet_scan(
          binding, {read_views, next_scan_id++, provenance}, options, &runtime);
      } else if constexpr (std::is_same_v<T, prepared_filter>) {
        return lower_filter(binding, lower_input(*binding.input));
      } else if constexpr (std::is_same_v<T, prepared_project>) {
        return projection(
          output_types(node.plan_node), binding.columns, lower_input(*binding.input));
      } else if constexpr (std::is_same_v<T, prepared_aggregate>) {
        return lower_aggregate(
          node.plan_node, binding, lower_input(*binding.input), options, runtime);
      } else if constexpr (std::is_same_v<T, prepared_sort>) {
        auto types = output_types(node.plan_node);
        duckdb::vector<std::size_t> identity(types.size());
        std::iota(identity.begin(), identity.end(), 0);
        auto order = duckdb::make_uniq<op::sirius_physical_order>(
          std::move(types), order_keys(node, binding.keys), std::move(identity), 0);
        order->children.push_back(lower_input(*binding.input));
        return build_sort_exchange(std::move(order),
                                   sort_exchange_options::from(options, op::split_equal_keys::yes));
      } else {
        static_assert(std::is_same_v<T, prepared_top_n>);
        auto local = duckdb::make_uniq<op::sirius_physical_top_n>(output_types(node.plan_node),
                                                                  order_keys(node, binding.keys),
                                                                  binding.limit,
                                                                  0,
                                                                  nullptr,
                                                                  0);
        local->children.push_back(lower_input(*binding.input));
        auto merge = duckdb::make_uniq<op::sirius_physical_top_n_merge>(local.get());
        merge->children.push_back(std::move(local));
        return merge;
      }
    },
    node.binding);
}

}  // namespace

duckdb::unique_ptr<op::sirius_physical_operator> lower_single_aggregate(
  const sirius_plan_node& node,
  const prepared_aggregate& aggregate,
  duckdb::unique_ptr<op::sirius_physical_operator> input,
  const operator_params& options,
  duckdb::SiriusContext& runtime)
{
  return lower_aggregate(node, aggregate, std::move(input), options, runtime);
}

duckdb::unique_ptr<op::sirius_physical_arrow_result_collector> lower_prepared_plan(
  const prepared_output& collector,
  const operator_params& options,
  duckdb::SiriusContext& runtime,
  std::shared_ptr<output::arrow_result_state> result,
  op::arrow_batch_observer observe,
  output::host_buffer_allocator allocate)
{
  auto provenance                  = standalone_scan_contract_provenance();
  provenance.host_export_available = false;
  uint64_t next_scan_id            = 0;
  const auto read_views            = std::make_shared<transparent::read_view_registry>();
  auto input = lower_node(*collector.input, options, runtime, read_views, provenance, next_scan_id);
  return duckdb::make_uniq<op::sirius_physical_arrow_result_collector>(
    std::move(input), std::move(result), std::move(observe), std::move(allocate));
}

}  // namespace sirius::planner
