// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/prepared_plan_binding.hpp"

#include "c_api/engine_type.hpp"
#include "c_api/plan_internal.hpp"
#include "planner/prepared_expression_lowering.hpp"
#include "sirius/exception.hpp"

#include <filesystem>
#include <limits>
#include <map>
#include <utility>

namespace sirius::planner {
namespace {
namespace plan = c_api::plan;

std::unique_ptr<ast::node> column(const sirius_schema& schema, std::size_t index)
{
  if (!std::in_range<std::uint32_t>(index))
    throw not_implemented_exception("Prepared column index is too large to lower");
  return std::make_unique<ast::node>(ast::reference{static_cast<std::uint32_t>(index),
                                                    c_api::engine_type(schema.fields[index].type)});
}

std::vector<prepared_sort_key> sort_keys(const std::vector<plan::sort_key>& keys)
{
  std::vector<prepared_sort_key> result;
  for (const auto& key : keys)
    result.push_back({key.column, key.descending, key.nulls_first});
  return result;
}

std::unique_ptr<const prepared_node> bind_node(const sirius_plan_node& node)
{
  // Validate intermediate schemas too, including columns not selected by the output.
  for (const auto& field : node.schema->fields)
    c_api::engine_type(field.type);
  if (const auto* scan = std::get_if<plan::parquet_scan>(&node.value)) {
    const auto* local = std::get_if<plan::local_file>(&scan->source());
    if (!local) throw not_implemented_exception("Parquet scan: S3 sources are unsupported");
    std::filesystem::path path(local->path);
    if (!path.is_absolute()) {
      std::error_code error;
      auto cwd = std::filesystem::current_path(error);
      if (error)
        throw invalid_input_exception("Parquet scan: cannot resolve the working directory: " +
                                      error.message());
      path = cwd / path;  // Preserve '..' and symlinks for resolution at open.
    }
    bound_parquet_scan description;
    description.files.push_back({path.native(), {}});
    for (const auto& field : node.schema->fields) {
      description.output.push_back(description.columns.size());
      description.columns.push_back({field.name, c_api::engine_type(field.type), field.nullable});
    }
    return std::make_unique<prepared_node>(prepared_node{node, std::move(description)});
  }
  if (const auto* filter = std::get_if<plan::filter>(&node.value)) {
    return std::make_unique<prepared_node>(prepared_node{
      node,
      prepared_filter{bind_node(*filter->input), lower_prepared_expression(*filter->predicate)}});
  }
  if (const auto* project = std::get_if<plan::project>(&node.value)) {
    prepared_project binding{bind_node(*project->input), {}};
    std::size_t remaining = plan::max_expanded_nodes;
    for (const auto& expression : project->columns)
      binding.columns.push_back(lower_prepared_expression(*expression, remaining));
    return std::make_unique<prepared_node>(prepared_node{node, std::move(binding)});
  }
  if (const auto* aggregate = std::get_if<plan::aggregate>(&node.value)) {
    if (aggregate->phase != SIRIUS_AGGREGATE_SINGLE)
      throw not_implemented_exception(
        "Public preparation supports only SINGLE aggregates; "
        "PARTIAL and FINAL require fragment preparation");
    auto binding  = bind_single_aggregate(node);
    binding.input = bind_node(*aggregate->input);
    return std::make_unique<prepared_node>(prepared_node{node, std::move(binding)});
  }

  if (const auto* sort = std::get_if<plan::sort>(&node.value))
    return std::make_unique<prepared_node>(
      prepared_node{node, prepared_sort{bind_node(*sort->input), sort_keys(sort->keys)}});
  if (const auto* top = std::get_if<plan::top_n>(&node.value)) {
    // The engine narrows limit to a signed 32-bit cuDF row count.
    if (top->limit > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
      throw not_implemented_exception("TopN limit exceeds the engine's 32-bit row limit");
    return std::make_unique<prepared_node>(prepared_node{
      node,
      prepared_top_n{
        bind_node(*top->input), sort_keys(top->keys), static_cast<std::size_t>(top->limit)}});
  }
  throw not_implemented_exception("Preparation does not support this plan node");
}
}  // namespace

prepared_aggregate bind_single_aggregate(const sirius_plan_node& node)
{
  const auto* aggregate = std::get_if<plan::aggregate>(&node.value);
  if (!aggregate || aggregate->phase != SIRIUS_AGGREGATE_SINGLE)
    throw not_implemented_exception("SINGLE aggregate binding requires a SINGLE aggregate");
  prepared_aggregate binding{nullptr, {}, {}, {}, {}, {}};
  const auto& in = *aggregate->input->schema;
  for (auto key : aggregate->keys)
    binding.groups.push_back(column(in, key));
  std::map<std::size_t, std::uint32_t> widened;
  std::size_t output = aggregate->keys.size();
  for (const auto& field : node.schema->fields)
    binding.types.push_back(c_api::engine_type(field.type));
  for (const auto& measure : aggregate->measures) {
    constexpr aggregate_id functions[] = {aggregate_id::count_star,
                                          aggregate_id::sum,
                                          aggregate_id::avg,
                                          aggregate_id::min,
                                          aggregate_id::max,
                                          aggregate_id::count};
    std::vector<std::unique_ptr<ast::node>> arguments;
    if (measure.function != SIRIUS_AGGREGATE_COUNT_STAR) {
      auto argument = column(in, measure.column);
      if ((measure.function == SIRIUS_AGGREGATE_SUM || measure.function == SIRIUS_AGGREGATE_AVG) &&
          in.fields[measure.column].type == SIRIUS_TYPE_FLOAT32) {
        auto found = widened.find(measure.column);
        if (found == widened.end()) {
          if (binding.input_columns.empty()) {
            for (std::size_t i = 0; i < in.fields.size(); ++i)
              binding.input_columns.push_back(column(in, i));
          }
          if (!std::in_range<std::uint32_t>(binding.input_columns.size()))
            throw not_implemented_exception("Aggregate has too many input columns");
          const auto index = static_cast<std::uint32_t>(binding.input_columns.size());
          binding.input_columns.push_back(std::make_unique<ast::node>(
            ast::cast{std::move(argument), logical_type::make(type_id::DOUBLE)}));
          found = widened.emplace(measure.column, index).first;
        }
        argument = std::make_unique<ast::node>(
          ast::reference{found->second, logical_type::make(type_id::DOUBLE)});
      }
      arguments.push_back(std::move(argument));
    }
    if (measure.function == SIRIUS_AGGREGATE_SUM &&
        node.schema->fields[output].type == SIRIUS_TYPE_INT64)
      binding.types[output] = logical_type::make(type_id::HUGEINT);
    binding.measures.push_back(std::make_unique<ast::node>(
      ast::aggregate{functions[measure.function - SIRIUS_AGGREGATE_COUNT_STAR],
                     std::move(arguments),
                     binding.types[output],
                     false,
                     {}}));
    ++output;
  }
  if (widened.empty()) binding.input_columns.clear();
  bool narrow = false;
  for (std::size_t i = 0; i < binding.types.size(); ++i) {
    auto value =
      std::make_unique<ast::node>(ast::reference{static_cast<std::uint32_t>(i), binding.types[i]});
    auto type = c_api::engine_type(node.schema->fields[i].type);
    if (binding.types[i] != type) {
      value  = std::make_unique<ast::node>(ast::cast{std::move(value), type});
      narrow = true;
    }
    binding.output_columns.push_back(std::move(value));
  }
  if (!narrow) binding.output_columns.clear();
  return binding;
}

prepared_output bind_prepared_plan(const sirius_plan& plan, sirius_output_delivery delivery)
{
  const auto* collector = std::get_if<c_api::plan::output>(&plan.root->value);
  if (!collector) throw not_implemented_exception("Plan root must be an output terminal");
  for (const auto& field : plan.root->schema->fields)
    c_api::arrow_format(field.type);
  return {delivery, *plan.root, bind_node(*collector->input)};
}
}  // namespace sirius::planner
