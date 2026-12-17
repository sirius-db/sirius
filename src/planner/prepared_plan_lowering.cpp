// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/prepared_plan_lowering.hpp"

#include "expression/ast/utils.hpp"
#include "op/sirius_physical_filter.hpp"
#include "planner/prepared_plan.hpp"
#include "sirius/exception.hpp"
#include "transparent/read_view_registry.hpp"

#include <variant>

namespace sirius::planner {
namespace {

template <class... F>
struct overloaded : F... {
  using F::operator()...;
};

duckdb::unique_ptr<op::sirius_physical_operator> lower_filter(
  const prepared_filter& filter, duckdb::unique_ptr<op::sirius_physical_operator> input)
{
  auto result = duckdb::make_uniq<op::sirius_physical_filter>(
    input->types, ast::clone(*filter.predicate), input->estimated_cardinality);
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
  return std::visit(
    overloaded{[&](const bound_parquet_scan& scan) {
                 return make_bound_parquet_scan(
                   scan, {read_views, next_scan_id++, provenance}, options, &runtime);
               },
               [&](const prepared_filter& filter) {
                 return lower_filter(
                   filter,
                   lower_node(
                     *filter.input, options, runtime, read_views, provenance, next_scan_id));
               },
               [](const prepared_arrow_result_collector&)
                 -> duckdb::unique_ptr<op::sirius_physical_operator> {
                 throw internal_exception("Arrow result collector must be the prepared root");
               }},
    node.binding);
}

duckdb::unique_ptr<op::sirius_physical_arrow_result_collector> lower_arrow_result_collector(
  const prepared_arrow_result_collector& collector,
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

}  // namespace

duckdb::unique_ptr<op::sirius_physical_arrow_result_collector> lower_prepared_plan(
  const prepared_node& root,
  const operator_params& options,
  duckdb::SiriusContext& runtime,
  std::shared_ptr<output::arrow_result_state> result,
  op::arrow_batch_observer observe,
  output::host_buffer_allocator allocate)
{
  const auto* collector = std::get_if<prepared_arrow_result_collector>(&root.binding);
  if (!collector) {
    throw internal_exception("Prepared plan root is missing an Arrow result collector");
  }
  return lower_arrow_result_collector(
    *collector, options, runtime, std::move(result), std::move(observe), std::move(allocate));
}

}  // namespace sirius::planner
