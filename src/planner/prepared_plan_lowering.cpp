// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/prepared_plan_lowering.hpp"

#include "c_api/plan_internal.hpp"
#include "expression/ast/node.hpp"
#include "op/sirius_physical_filter.hpp"
#include "planner/prepared_expression_lowering.hpp"
#include "planner/prepared_plan.hpp"
#include "sirius/exception.hpp"
#include "transparent/read_view_registry.hpp"

namespace sirius::planner {
namespace {

duckdb::unique_ptr<op::sirius_physical_operator> lower_filter(
  const prepared_node& node, duckdb::unique_ptr<op::sirius_physical_operator> input)
{
  const auto& filter = std::get<c_api::plan::filter>(node.plan_node.value);
  auto result        = duckdb::make_uniq<op::sirius_physical_filter>(
    input->types, lower_prepared_expression(*filter.predicate), input->estimated_cardinality);
  result->children.push_back(std::move(input));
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
  if (const auto* scan = std::get_if<bound_parquet_scan>(&node.binding)) {
    return make_bound_parquet_scan(
      *scan, {read_views, next_scan_id++, provenance}, options, &runtime);
  } else if (const auto* filter = std::get_if<prepared_filter>(&node.binding)) {
    return lower_filter(
      node, lower_node(*filter->input, options, runtime, read_views, provenance, next_scan_id));
  } else {
    throw not_implemented_exception("Execution does not support lowering this prepared plan node");
  }
}

}  // namespace

duckdb::unique_ptr<op::sirius_physical_operator> lower_prepared_plan(const prepared_node& root,
                                                                     const operator_params& options,
                                                                     duckdb::SiriusContext& runtime)
{
  auto provenance                  = standalone_scan_contract_provenance();
  provenance.host_export_available = false;
  uint64_t next_scan_id            = 0;
  return lower_node(root,
                    options,
                    runtime,
                    std::make_shared<transparent::read_view_registry>(),
                    provenance,
                    next_scan_id);
}

}  // namespace sirius::planner
