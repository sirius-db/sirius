/*
 * Copyright 2025, Sirius Contributors.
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

#include "op/sirius_physical_filter.hpp"

#include "data/batch_properties.hpp"
#include "data/data_batch_utils.hpp"
#include "expression_evaluator/expression_evaluator.hpp"
#include "sirius_config.hpp"
#include "telemetry/nvtx.hpp"

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>

namespace sirius {
namespace op {

sirius_physical_filter::sirius_physical_filter(duckdb::vector<sirius::logical_type> types,
                                               std::unique_ptr<sirius::ast::node> expression_p,
                                               std::size_t estimated_cardinality,
                                               std::vector<cudf::size_type> output_indices_p)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::FILTER, std::move(types), estimated_cardinality),
    expression(std::move(expression_p))
{
  D_ASSERT(expression != nullptr);
  if (output_indices_p.empty()) {
    output_columns = passthrough{};
  } else {
    output_columns = std::move(output_indices_p);
  }
}

sirius_physical_filter::sirius_physical_filter(duckdb::vector<sirius::logical_type> types,
                                               std::unique_ptr<sirius::ast::node> expression_p,
                                               std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::FILTER, std::move(types), estimated_cardinality),
    expression(std::move(expression_p)),
    output_columns(passthrough{})
{
  D_ASSERT(expression != nullptr);
}

std::unique_ptr<operator_data> sirius_physical_filter::execute(const operator_data& input_data,
                                                               ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_filter::execute"};
  const auto& input         = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();

  auto const make_evaluator = [&](auto predicate) {
    return sirius::expression_evaluator(predicate,
                                        cudf::get_current_device_resource_ref(),
                                        stream,
                                        expression_policy(),
                                        expression_evaluator::default_min_ast_size,
                                        like_swar_fastpath_enabled(),
                                        expression_caches());
  };
  auto evaluator = is_filter_set ? make_evaluator(sirius::filter_set_predicate{expression.get()})
                                 : make_evaluator(expression.get());
  // The predicate's operands are in plan order, which DuckDB's filter keeps whenever an operand
  // can raise, so an AND or OR evaluates each operand only on the rows still undecided, as there.
  // DuckDB runs the filters of a Filter Set in an order of its own instead.
  if (!is_filter_set) { evaluator.enable_short_circuit(); }

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(input_batches.size());

  for (auto const& batch : input_batches) {
    auto view = batch.get_data()->cast<cucascade::gpu_table_representation>().get_table_view();
    auto filtered_table = std::visit(
      [&](const auto& indices) {
        using IndicesType = std::decay_t<decltype(indices)>;
        if constexpr (std::is_same_v<IndicesType, passthrough>) {
          return evaluator.select(view);
        } else {
          return evaluator.select(view, indices);
        }
      },
      output_columns);
    // Selecting rows keeps their order and their values' bounds; only the kept columns' positions
    // change.
    data::batch_properties_ptr ordering;
    if (operator_options().enable_batch_properties) {
      if (auto const input_ordering = data::properties_of(batch)) {
        if (auto const* indices = std::get_if<std::vector<cudf::size_type>>(&output_columns)) {
          ordering = data::remap_properties(*input_ordering, *indices);
        } else {
          ordering = input_ordering;
        }
      }
    }
    if (ordering && operator_options().batch_properties_verify) {
      data::verify_properties(filtered_table->view(), *ordering, "filter output", stream);
    }
    output_batches.push_back(sirius::make_data_batch(std::move(filtered_table),
                                                     *batch.get_memory_space(),
                                                     stream,
                                                     batch_telemetry(),
                                                     std::move(ordering)));
  }
  return std::make_unique<pipelineable_operator_data>(output_batches, input.get_position());
}

}  // namespace op
}  // namespace sirius
