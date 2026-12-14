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

#include "helper/type_conversions.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "operator_test_utils.hpp"
#include "utils/ambient_device_resource.hpp"
#include "utils/test_physical_operator.hpp"

#include <catch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <duckdb/common/exception.hpp>
#include <duckdb/common/operator/comparison_operators.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <op/sirius_physical_nested_loop_join.hpp>
#include <pipeline/sirius_pipeline.hpp>
#include <utils/gpu_execution_fixture.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <optional>

using namespace duckdb;
using namespace sirius::op;
using namespace cucascade;
using namespace cucascade::memory;

namespace {

using namespace sirius::test::operator_utils;

//===----------------------------------------------------------------------===//
// Fixture helpers
//===----------------------------------------------------------------------===//

/**
 * @brief Holds the LogicalComparisonJoin and hash join needed for mark join tests.
 * The logical_join must outlive the hash_join because hash_join stores op.types by reference.
 */
struct mark_join_fixture {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius_physical_hash_join> hash_join;
};

struct finishable_mark_pipeline : sirius::pipeline::sirius_pipeline {
  explicit finishable_mark_pipeline(const sirius::pipeline::pipeline_build_context& ctx)
    : sirius_pipeline(ctx)
  {
  }

  [[nodiscard]] bool is_pipeline_finished() const override { return finished; }

  bool finished = false;
};

//! Depth-first, root-first numbering of a bare operator tree, standing in for
//! pipeline::assign_operator_ids in fixtures that never build pipelines.
void number_operator_tree(sirius::op::sirius_physical_operator& op, size_t& next_id)
{
  op.operator_id = next_id++;
  for (auto& child : op.children) {
    if (child) { number_operator_tree(*child, next_id); }
  }
}

struct nlj_projection_fixture {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius_physical_nested_loop_join> nlj;
};

struct projected_nlj_result {
  std::unique_ptr<operator_data> outputs;
  cudf::table_view view;
};

/**
 * @brief Create a mark join operator with two INT32 key columns joined by @p comparison
 * (left col[0] <comparison> right col[0]).
 * Left child has types {INTEGER, INTEGER} (key + payload), right child has {INTEGER} (key only).
 */
mark_join_fixture create_mark_join(
  duckdb::ExpressionType comparison = duckdb::ExpressionType::COMPARE_EQUAL)
{
  mark_join_fixture f;

  f.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(duckdb::JoinType::MARK);
  f.logical_join->types = {
    duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER, duckdb::LogicalType::BOOLEAN};

  auto left_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                duckdb::LogicalType::INTEGER}),
    0);
  auto right_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    0);

  duckdb::vector<duckdb::JoinCondition> conditions;
  duckdb::JoinCondition cond(
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    comparison);
  conditions.push_back(std::move(cond));

  f.hash_join = duckdb::make_uniq<sirius_physical_hash_join>(
    *f.logical_join,
    std::move(left_child),
    std::move(right_child),
    sirius::wrap_join_conditions(std::move(conditions)),
    duckdb::JoinType::MARK,
    duckdb::vector<duckdb::idx_t>{},  // left_projection_map (empty = all)
    duckdb::vector<duckdb::idx_t>{},  // right_projection_map (not used by MARK)
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),  // delim_types
    1000);

  // No pipelines exist in this fixture, so the converter's assign_operator_ids never runs.
  // Number the tree here — operator code reads get_operator_id(), which rejects the sentinel.
  size_t next_id = 0;
  number_operator_tree(*f.hash_join, next_id);

  return f;
}

/**
 * @brief Create the MARK join of a correlated IN / ANY with one correlated column:
 * `left.g IS NOT DISTINCT FROM right.g AND left.v <in_comparison> right.v`.
 * Left child has types {INTEGER, INTEGER, INTEGER} (g, v, id), right child has {INTEGER, INTEGER}
 * (g, v).
 */
mark_join_fixture create_correlated_mark_join(
  duckdb::ExpressionType in_comparison  = duckdb::ExpressionType::COMPARE_EQUAL,
  const duckdb::LogicalType& group_type = duckdb::LogicalType::INTEGER)
{
  mark_join_fixture f;

  f.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(duckdb::JoinType::MARK);
  f.logical_join->types = {group_type,
                           duckdb::LogicalType::INTEGER,
                           duckdb::LogicalType::INTEGER,
                           duckdb::LogicalType::BOOLEAN};

  auto left_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
      group_type, duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER}),
    0);
  auto right_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(
      duckdb::vector<duckdb::LogicalType>{group_type, duckdb::LogicalType::INTEGER}),
    0);

  duckdb::vector<duckdb::JoinCondition> conditions;
  duckdb::JoinCondition group_cond(duckdb::make_uniq<BoundReferenceExpression>(group_type, 0),
                                   duckdb::make_uniq<BoundReferenceExpression>(group_type, 0),
                                   duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM);
  conditions.push_back(std::move(group_cond));
  duckdb::JoinCondition value_cond(
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 1),
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 1),
    in_comparison);
  conditions.push_back(std::move(value_cond));

  f.hash_join = duckdb::make_uniq<sirius_physical_hash_join>(
    *f.logical_join,
    std::move(left_child),
    std::move(right_child),
    sirius::wrap_join_conditions(std::move(conditions)),
    duckdb::JoinType::MARK,
    duckdb::vector<duckdb::idx_t>{},  // left_projection_map (empty = all)
    duckdb::vector<duckdb::idx_t>{},  // right_projection_map (not used by MARK)
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{group_type}),  // delim_types
    1000);

  size_t next_id = 0;
  number_operator_tree(*f.hash_join, next_id);

  return f;
}

memory_space* get_shared_mem_space()
{
  static auto manager = sirius::test::operator_utils::initialize_memory_manager();
  return manager->get_memory_space(Tier::GPU, 0);
}

using nullable_ints = std::vector<std::optional<int32_t>>;

//! One INT32 column per argument; a nullopt entry is NULL.
std::shared_ptr<cucascade::data_batch> make_nullable_int32_batch(
  memory_space& space, const std::vector<nullable_ints>& columns)
{
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  for (auto const& column : columns) {
    std::vector<int32_t> values;
    std::vector<bool> valids;
    for (auto const& value : column) {
      values.push_back(value.value_or(0));
      valids.push_back(value.has_value());
    }
    batches.push_back(
      make_numeric_batch_with_nulls<int32_t>(space, values, valids, cudf::type_id::INT32));
  }
  return concatenate_batches_horizontal(batches, space);
}

//! A mark column on the host; nullopt is a NULL mark.
std::vector<std::optional<bool>> copy_marks_to_host(const cudf::column_view& mark)
{
  auto const valids = copy_validity_to_host(mark);
  auto const values = copy_column_to_host<bool>(mark);
  std::vector<std::optional<bool>> marks;
  for (std::size_t i = 0; i < values.size(); ++i) {
    marks.push_back(valids[i] ? std::optional<bool>{static_cast<bool>(values[i])} : std::nullopt);
  }
  return marks;
}

/**
 * @brief The correlated MARK join of `create_correlated_mark_join`, fed through its ports and
 * placed as a single BUILD_PROBE slot on GPU 0.
 */
struct correlated_mark_build_probe {
  mark_join_fixture f;
  std::unique_ptr<cucascade::shared_data_repository> build_repo =
    std::make_unique<cucascade::shared_data_repository>();
  std::unique_ptr<cucascade::shared_data_repository> probe_repo =
    std::make_unique<cucascade::shared_data_repository>();
  sirius::pipeline::pipeline_build_context ctx{nullptr};
  std::shared_ptr<finishable_mark_pipeline> build_pipeline =
    std::make_shared<finishable_mark_pipeline>(ctx);
  std::shared_ptr<finishable_mark_pipeline> probe_pipeline =
    std::make_shared<finishable_mark_pipeline>(ctx);
  sirius::pipeline::sirius_pipeline_build_state build_state;

  explicit correlated_mark_build_probe(
    const duckdb::LogicalType& group_type = duckdb::LogicalType::INTEGER)
    : f(create_correlated_mark_join(duckdb::ExpressionType::COMPARE_EQUAL, group_type))
  {
    build_state.add_pipeline_operator(*build_pipeline, *f.hash_join->children[1]);
    build_state.add_pipeline_operator(*probe_pipeline, *f.hash_join->children[0]);
    attach_port("build", *build_repo, build_pipeline);
    attach_port("default", *probe_repo, probe_pipeline);

    // A small build on one GPU: a single BUILD_PROBE slot.
    f.hash_join->set_active_gpu_ids({0});
    constexpr uint64_t build_bytes = 1024;
    auto const strategy            = f.hash_join->get_partition_strategy(
      {build_bytes, true, true, build_bytes, 4, 4, build_bytes});
    REQUIRE(strategy.num_partitions == 1);
    REQUIRE(strategy.build_probe);
    f.hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  }

 private:
  void attach_port(std::string_view name,
                   cucascade::shared_data_repository& repo,
                   std::shared_ptr<finishable_mark_pipeline> source)
  {
    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = MemoryBarrierType::PARTIAL;
    port->repo         = &repo;
    port->src_pipeline = std::move(source);
    f.hash_join->add_port(name, std::move(port));
  }
};

std::shared_ptr<cucascade::data_batch> make_three_int32_batch(memory_space& space,
                                                              const std::vector<int32_t>& col0,
                                                              const std::vector<int32_t>& col1,
                                                              const std::vector<int32_t>& col2)
{
  auto b0 = make_numeric_batch<int32_t>(space, col0, cudf::type_id::INT32);
  auto b1 = make_numeric_batch<int32_t>(space, col1, cudf::type_id::INT32);
  auto b2 = make_numeric_batch<int32_t>(space, col2, cudf::type_id::INT32);
  return concatenate_batches_horizontal({b0, b1, b2}, space);
}

nlj_projection_fixture create_projected_nlj(duckdb::JoinType join_type,
                                            duckdb::ExpressionType comparison)
{
  nlj_projection_fixture f;

  f.logical_join = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(join_type);
  if (join_type == duckdb::JoinType::MARK) {
    f.logical_join->types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::BOOLEAN};
  } else if (join_type == duckdb::JoinType::RIGHT || join_type == duckdb::JoinType::INNER) {
    f.logical_join->types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER};
  } else {
    f.logical_join->types = {duckdb::LogicalType::INTEGER};
  }

  auto left_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
      duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER}),
    0);
  auto right_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    0);

  duckdb::vector<duckdb::JoinCondition> conditions;
  duckdb::JoinCondition cond(
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    comparison);
  conditions.push_back(std::move(cond));

  f.nlj = duckdb::make_uniq<sirius_physical_nested_loop_join>(
    *f.logical_join,
    std::move(left_child),
    std::move(right_child),
    sirius::wrap_join_conditions(std::move(conditions)),
    join_type,
    1000,
    duckdb::vector<std::size_t>{1},  // left_projection_map: output only payload column
    duckdb::vector<std::size_t>{});

  return f;
}

// Two-condition NLJ MARK fixture: (left.col0 <cmp0> right.col0) AND (left.col2 <cmp1> right.col1).
// Left child {INT,INT,INT} (col0, payload col1, col2), right child {INT,INT}. Outputs the payload
// column plus the mark. Used to exercise three-valued conjunction semantics (NULL AND FALSE=FALSE)
// and mixed null-safe/null-propagating conjunctions.
nlj_projection_fixture create_projected_nlj_two_cond(duckdb::ExpressionType comparison0,
                                                     duckdb::ExpressionType comparison1)
{
  nlj_projection_fixture f;

  f.logical_join        = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(duckdb::JoinType::MARK);
  f.logical_join->types = {duckdb::LogicalType::INTEGER, duckdb::LogicalType::BOOLEAN};

  auto left_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
      duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER}),
    0);
  auto right_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                duckdb::LogicalType::INTEGER}),
    0);

  duckdb::vector<duckdb::JoinCondition> conditions;
  duckdb::JoinCondition cond0(
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    comparison0);
  conditions.push_back(std::move(cond0));
  duckdb::JoinCondition cond1(
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 2),
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 1),
    comparison1);
  conditions.push_back(std::move(cond1));

  f.nlj = duckdb::make_uniq<sirius_physical_nested_loop_join>(
    *f.logical_join,
    std::move(left_child),
    std::move(right_child),
    sirius::wrap_join_conditions(std::move(conditions)),
    duckdb::JoinType::MARK,
    1000,
    duckdb::vector<std::size_t>{1},  // left_projection_map: output only payload column
    duckdb::vector<std::size_t>{});

  return f;
}

projected_nlj_result execute_projected_nlj(sirius_physical_nested_loop_join& nlj,
                                           std::shared_ptr<cucascade::data_batch> left,
                                           std::shared_ptr<cucascade::data_batch> right)
{
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{std::move(left), std::move(right)};
  auto outputs = nlj.execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  auto const& output_data = dynamic_cast<const pipelineable_operator_data&>(*outputs);
  REQUIRE(output_data.get_data_batches().size() == 1);
  auto view = sirius::get_cudf_table_view(*output_data.get_data_batches()[0]);
  return projected_nlj_result{std::move(outputs), view};
}

}  // namespace

//===----------------------------------------------------------------------===//
// Mark join tests
//===----------------------------------------------------------------------===//

TEST_CASE("sirius_physical_hash_join mark join - partial match", "[physical_mark_join]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  std::vector<int32_t> left_ids     = {10, 20, 30, 40, 50};
  std::vector<int32_t> left_payload = {1, 2, 3, 4, 5};
  auto left_batch                   = make_two_column_batch<int32_t, int32_t>(
    *space, left_ids, left_payload, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);

  // Only {20, 40} exist on the right — rows 1 and 3 should be marked
  std::vector<int32_t> right_ids = {20, 40};
  auto right_batch = make_numeric_batch<int32_t>(*space, right_ids, cudf::type_id::INT32);

  auto f = create_mark_join();
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left_batch, right_batch};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_view.num_columns() == 3);
  REQUIRE(out_view.num_rows() == static_cast<cudf::size_type>(left_ids.size()));

  REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == left_ids);
  REQUIRE(copy_column_to_host<int32_t>(out_view.column(1)) == left_payload);
  REQUIRE(copy_column_to_host<bool>(out_view.column(2)) ==
          std::vector<bool>{false, true, false, true, false});
}

TEST_CASE("sirius_physical_hash_join mark join - all rows match", "[physical_mark_join]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  std::vector<int32_t> left_ids     = {10, 20, 30};
  std::vector<int32_t> left_payload = {1, 2, 3};
  auto left_batch                   = make_two_column_batch<int32_t, int32_t>(
    *space, left_ids, left_payload, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);

  // Right contains every left key — all marks should be true
  std::vector<int32_t> right_ids = {10, 20, 30};
  auto right_batch = make_numeric_batch<int32_t>(*space, right_ids, cudf::type_id::INT32);

  auto f = create_mark_join();
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left_batch, right_batch};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_view.num_rows() == static_cast<cudf::size_type>(left_ids.size()));

  REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == left_ids);
  REQUIRE(copy_column_to_host<int32_t>(out_view.column(1)) == left_payload);
  REQUIRE(copy_column_to_host<bool>(out_view.column(2)) == std::vector<bool>{true, true, true});
}

TEST_CASE("sirius_physical_hash_join mark join - no rows match", "[physical_mark_join]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  std::vector<int32_t> left_ids     = {10, 20, 30};
  std::vector<int32_t> left_payload = {1, 2, 3};
  auto left_batch                   = make_two_column_batch<int32_t, int32_t>(
    *space, left_ids, left_payload, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);

  // Right has completely disjoint keys — all marks should be false
  std::vector<int32_t> right_ids = {40, 50, 60};
  auto right_batch = make_numeric_batch<int32_t>(*space, right_ids, cudf::type_id::INT32);

  auto f = create_mark_join();
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left_batch, right_batch};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_view.num_rows() == static_cast<cudf::size_type>(left_ids.size()));

  REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == left_ids);
  REQUIRE(copy_column_to_host<int32_t>(out_view.column(1)) == left_payload);
  REQUIRE(copy_column_to_host<bool>(out_view.column(2)) == std::vector<bool>{false, false, false});
}

TEST_CASE("sirius_physical_hash_join mark join - empty right side", "[physical_mark_join]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  const bool null_probe             = GENERATE(false, true);
  std::vector<int32_t> left_ids     = {10, 20, 30};
  std::vector<int32_t> left_payload = {1, 2, 3};
  auto left_keys                    = make_numeric_batch_with_nulls<int32_t>(
    *space, left_ids, {true, !null_probe, true}, cudf::type_id::INT32);
  auto payload    = make_numeric_batch<int32_t>(*space, left_payload, cudf::type_id::INT32);
  auto left_batch = concatenate_batches_horizontal({left_keys, payload}, *space);

  // Empty right table — semi_indices will be empty, all marks should be false
  std::vector<int32_t> right_ids = {};
  auto right_batch = make_numeric_batch<int32_t>(*space, right_ids, cudf::type_id::INT32);

  auto f = create_mark_join();
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left_batch, right_batch};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_view.num_rows() == static_cast<cudf::size_type>(left_ids.size()));

  REQUIRE(copy_validity_to_host(out_view.column(0)) == std::vector<bool>{true, !null_probe, true});
  if (!null_probe) { REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == left_ids); }
  REQUIRE(copy_column_to_host<int32_t>(out_view.column(1)) == left_payload);
  // Even NULL IN (empty) is a definite FALSE; NOT IN must therefore be TRUE.
  REQUIRE(out_view.column(2).null_count() == 0);
  REQUIRE(copy_column_to_host<bool>(out_view.column(2)) == std::vector<bool>{false, false, false});
}

TEST_CASE("MARK join drains probe batches when its build pipeline emits no batches",
          "[physical_mark_join][build_probe]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  auto f          = create_mark_join();
  auto build_repo = std::make_unique<cucascade::shared_data_repository>();
  auto probe_repo = std::make_unique<cucascade::shared_data_repository>();
  sirius::pipeline::pipeline_build_context ctx{nullptr};
  auto build_pipeline = std::make_shared<finishable_mark_pipeline>(ctx);
  auto probe_pipeline = std::make_shared<finishable_mark_pipeline>(ctx);
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*build_pipeline, *f.hash_join->children[1]);
  build_state.add_pipeline_operator(*probe_pipeline, *f.hash_join->children[0]);

  auto attach_port = [&](std::string_view name,
                         cucascade::shared_data_repository& repo,
                         std::shared_ptr<finishable_mark_pipeline> source) {
    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = MemoryBarrierType::PARTIAL;
    port->repo         = &repo;
    port->src_pipeline = std::move(source);
    f.hash_join->add_port(name, std::move(port));
  };
  attach_port("build", *build_repo, build_pipeline);
  attach_port("default", *probe_repo, probe_pipeline);

  // Before either side is sized, the build producer is the next source of work.
  auto hint = f.hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(hint->producer == f.hash_join->children[1].get());

  // The upstream PARTITION normally installs this for an empty build side.
  f.hash_join->set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  // The build finishes without ever publishing a batch. The join must switch to the probe
  // producer, then process each probe batch without trying to build a hash table.
  build_pipeline->finished = true;
  hint                     = f.hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(hint->producer == f.hash_join->children[0].get());

  auto probe_key = make_numeric_batch_with_nulls<int32_t>(
    *space, {1, 0, 2}, {true, false, true}, cudf::type_id::INT32);
  auto payload = make_numeric_batch<int32_t>(*space, {10, 20, 30}, cudf::type_id::INT32);
  probe_repo->add_data_batch(concatenate_batches_horizontal({probe_key, payload}, *space));

  hint = f.hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);
  auto input = f.hash_join->get_next_task_input_data();
  REQUIRE(input != nullptr);
  auto output         = f.hash_join->execute(*input, cudf::get_default_stream());
  auto const& batches = dynamic_cast<const pipelineable_operator_data&>(*output).get_data_batches();
  REQUIRE(batches.size() == 1);
  auto view = sirius::get_cudf_table_view(*batches[0]);
  REQUIRE(copy_column_to_host<int32_t>(view.column(1)) == std::vector<int32_t>{10, 20, 30});
  REQUIRE(view.column(2).null_count() == 0);
  REQUIRE(copy_column_to_host<bool>(view.column(2)) == std::vector<bool>{false, false, false});

  // A second poll must wait for more probe work, and both finished inputs end the join.
  hint = f.hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(hint->producer == f.hash_join->children[0].get());

  probe_repo->add_data_batch(make_two_column_batch<int32_t, int32_t>(
    *space, {7}, {70}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32));
  hint = f.hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);
  auto second_input = f.hash_join->get_next_task_input_data();
  REQUIRE(second_input != nullptr);
  auto second_output = f.hash_join->execute(*second_input, cudf::get_default_stream());
  auto second_view   = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*second_output).get_data_batches()[0]);
  REQUIRE(copy_column_to_host<bool>(second_view.column(2)) == std::vector<bool>{false});

  probe_pipeline->finished = true;
  REQUIRE_FALSE(f.hash_join->get_next_task_hint().has_value());
}

// get_next_task_hint reads the build pipeline's state twice: the empty-build latch can see it
// unfinished, then refresh_cross_schedule sees it finished and issues a STANDARD orphan task
// (probe + synthesized empty build). A later hint latches the empty build before that task runs;
// the queued task must still produce definite FALSE marks rather than fail the query.
TEST_CASE("MARK join runs an orphan task issued before the empty-build latch",
          "[physical_mark_join][cross_schedule]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  auto f          = create_mark_join();
  auto build_repo = std::make_unique<cucascade::shared_data_repository>();
  auto probe_repo = std::make_unique<cucascade::shared_data_repository>();
  sirius::pipeline::pipeline_build_context ctx{nullptr};
  auto build_pipeline = std::make_shared<finishable_mark_pipeline>(ctx);
  auto probe_pipeline = std::make_shared<finishable_mark_pipeline>(ctx);
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*build_pipeline, *f.hash_join->children[1]);
  build_state.add_pipeline_operator(*probe_pipeline, *f.hash_join->children[0]);
  auto attach_port = [&](std::string_view name,
                         cucascade::shared_data_repository& repo,
                         std::shared_ptr<finishable_mark_pipeline> source) {
    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = MemoryBarrierType::PARTIAL;
    port->repo         = &repo;
    port->src_pipeline = std::move(source);
    f.hash_join->add_port(name, std::move(port));
  };
  attach_port("build", *build_repo, build_pipeline);
  attach_port("default", *probe_repo, probe_pipeline);
  f.hash_join->set_placement(
    std::make_shared<const partition_placement>(partition_placement::unpinned(1)));

  // Two probe batches, the probe finished, the build not yet finished: no hint latches.
  auto probe_key = make_numeric_batch_with_nulls<int32_t>(
    *space, {1, 0, 2}, {true, false, true}, cudf::type_id::INT32);
  probe_repo->add_data_batch(concatenate_batches_horizontal(
    {probe_key, make_numeric_batch<int32_t>(*space, {10, 20, 30}, cudf::type_id::INT32)}, *space));
  probe_repo->add_data_batch(make_two_column_batch<int32_t, int32_t>(
    *space, {7}, {70}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32));
  probe_pipeline->finished = true;
  auto hint                = f.hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(hint->producer == f.hash_join->children[1].get());

  // The build finishes empty between the latch check and the cross schedule: the issued task is a
  // STANDARD orphan carrying a synthesized empty build batch.
  build_pipeline->finished = true;
  auto orphan              = f.hash_join->get_next_task_input_data();
  REQUIRE(orphan != nullptr);
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*orphan).get_data_batches().size() == 2);

  // The next hint latches the empty build while the orphan task is still queued.
  hint = f.hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);

  auto mark_of = [&](operator_data const& input) {
    auto output = f.hash_join->execute(input, cudf::get_default_stream());
    auto view   = sirius::get_cudf_table_view(
      *dynamic_cast<const pipelineable_operator_data&>(*output).get_data_batches()[0]);
    auto mark = view.column(view.num_columns() - 1);
    REQUIRE(mark.null_count() == 0);
    return copy_column_to_host<bool>(mark);
  };
  std::vector<std::vector<bool>> marks;
  marks.push_back(mark_of(*orphan));
  auto latched = f.hash_join->get_next_task_input_data();
  REQUIRE(latched != nullptr);
  marks.push_back(mark_of(*latched));
  std::sort(
    marks.begin(), marks.end(), [](auto const& a, auto const& b) { return a.size() < b.size(); });
  // Every mark against an empty build is a definite FALSE, NULL probe keys included.
  REQUIRE(marks[0] == std::vector<bool>{false});
  REQUIRE(marks[1] == std::vector<bool>{false, false, false});
  REQUIRE_FALSE(f.hash_join->get_next_task_hint().has_value());
}

TEST_CASE("sirius_physical_hash_join mark join - duplicate keys on right side",
          "[physical_mark_join]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  std::vector<int32_t> left_ids     = {10, 20, 30};
  std::vector<int32_t> left_payload = {1, 2, 3};
  auto left_batch                   = make_two_column_batch<int32_t, int32_t>(
    *space, left_ids, left_payload, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);

  // Right has key 20 repeated three times — left row 1 should still get mark=true exactly once
  std::vector<int32_t> right_ids = {20, 20, 20};
  auto right_batch = make_numeric_batch<int32_t>(*space, right_ids, cudf::type_id::INT32);

  auto f = create_mark_join();
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left_batch, right_batch};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_view.num_rows() == static_cast<cudf::size_type>(left_ids.size()));

  REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == left_ids);
  REQUIRE(copy_column_to_host<int32_t>(out_view.column(1)) == left_payload);
  REQUIRE(copy_column_to_host<bool>(out_view.column(2)) == std::vector<bool>{false, true, false});
}

TEST_CASE("sirius_physical_hash_join mark join - build-on-left (cudf::mark_join) path",
          "[physical_mark_join]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  std::vector<int32_t> left_ids     = {10, 20, 30, 40};
  std::vector<int32_t> left_payload = {1, 2, 3, 4};
  auto left_batch                   = make_two_column_batch<int32_t, int32_t>(
    *space, left_ids, left_payload, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);

  // Right (probe) side is larger than the left (output) side; only {20, 40} match.
  std::vector<int32_t> right_ids = {20, 40, 11, 12, 13, 14, 15, 16};
  auto right_batch = make_numeric_batch<int32_t>(*space, right_ids, cudf::type_id::INT32);

  auto f = create_mark_join();
  // Force the adaptive switch: with ratio 1.0 and right_rows (8) >= left_rows (4), the join must
  // build on the left via cudf::mark_join and probe with the right. Output must stay identical to
  // the filtered_join path.
  f.hash_join->mark_join_build_switch_ratio = 1.0;

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left_batch, right_batch};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);
  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_view.num_columns() == 3);
  REQUIRE(out_view.num_rows() == static_cast<cudf::size_type>(left_ids.size()));

  REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == left_ids);
  REQUIRE(copy_column_to_host<int32_t>(out_view.column(1)) == left_payload);
  REQUIRE(copy_column_to_host<bool>(out_view.column(2)) ==
          std::vector<bool>{false, true, false, true});
}

// Issue #1076: MARK joins must emit a NULL mark (not false) for an unmatched left row when the
// build/right side contains a NULL join key. left {1,2,3} vs right {2, NULL} -> [NULL, true, NULL].
TEST_CASE("sirius_physical_hash_join mark join - right side has NULL key", "[physical_mark_join]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  std::vector<int32_t> left_ids     = {1, 2, 3};
  std::vector<int32_t> left_payload = {10, 20, 30};
  auto left_batch                   = make_two_column_batch<int32_t, int32_t>(
    *space, left_ids, left_payload, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);

  // Right key column = {2, NULL}: only 2 is a real key; the NULL taints every non-match to NULL.
  auto right_batch =
    make_numeric_batch_with_nulls<int32_t>(*space, {2, 0}, {true, false}, cudf::type_id::INT32);

  auto f = create_mark_join();
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left_batch, right_batch};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_view.num_rows() == 3);

  auto mark = out_view.column(2);
  REQUIRE(mark.null_count() == 2);
  REQUIRE(copy_validity_to_host(mark) == std::vector<bool>{false, true, false});
  REQUIRE(copy_column_to_host<bool>(mark)[1] == true);  // the one matched row
}

// Issue #1076: an unmatched left row with a NULL probe key is NULL, not false, even when the build
// side has no NULL key. left {1, NULL, 2} vs right {2} -> [false, NULL, true].
TEST_CASE("sirius_physical_hash_join mark join - probe side has NULL key", "[physical_mark_join]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  // Left key column carries a NULL at row 1; payload is a plain column.
  auto left_key = make_numeric_batch_with_nulls<int32_t>(
    *space, {1, 0, 2}, {true, false, true}, cudf::type_id::INT32);
  auto left_payload = make_numeric_batch<int32_t>(*space, {10, 20, 30}, cudf::type_id::INT32);
  auto left_batch   = concatenate_batches_horizontal({left_key, left_payload}, *space);

  auto right_batch = make_numeric_batch<int32_t>(*space, {2}, cudf::type_id::INT32);

  auto f = create_mark_join();
  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left_batch, right_batch};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_view.num_rows() == 3);

  auto mark = out_view.column(2);
  REQUIRE(mark.null_count() == 1);
  REQUIRE(copy_validity_to_host(mark) == std::vector<bool>{true, false, true});
  auto values = copy_column_to_host<bool>(mark);
  REQUIRE(values[0] == false);  // 1 has no match, probe valid, right clean -> false
  REQUIRE(values[2] == true);   // 2 matches -> true
}

// Issue #1076: the same NULL semantics must hold on the build-on-left (cudf::mark_join) path.
TEST_CASE("sirius_physical_hash_join mark join - right NULL key on build-on-left path",
          "[physical_mark_join]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  std::vector<int32_t> left_ids     = {10, 20, 30, 40};
  std::vector<int32_t> left_payload = {1, 2, 3, 4};
  auto left_batch                   = make_two_column_batch<int32_t, int32_t>(
    *space, left_ids, left_payload, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);

  // Right (probe) side larger than left to trigger the switch; {20, 40} match and a NULL is
  // present.
  auto right_batch =
    make_numeric_batch_with_nulls<int32_t>(*space,
                                           {20, 40, 0, 11, 12, 13, 14},
                                           {true, true, false, true, true, true, true},
                                           cudf::type_id::INT32);

  auto f                                    = create_mark_join();
  f.hash_join->mark_join_build_switch_ratio = 1.0;

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left_batch, right_batch};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());

  auto out_view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(out_view.num_rows() == 4);

  auto mark = out_view.column(2);
  REQUIRE(mark.null_count() == 2);
  REQUIRE(copy_validity_to_host(mark) == std::vector<bool>{false, true, false, true});
}

// A MARK join carrying a plain equality and an inequality condition (the shape that would
// otherwise select MIXED_JOIN) has a join-wide NULL rule with no mixed-join form, so it is rejected
// at construction rather than silently mis-executed. Only a correlated ANY runs as a mixed join.
// No GPU is needed: the constructor makes the mode decision from the conditions alone.
TEST_CASE("sirius_physical_hash_join mark join - mixed conditions are unsupported",
          "[physical_mark_join]")
{
  auto logical_join   = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(duckdb::JoinType::MARK);
  logical_join->types = {
    duckdb::LogicalType::INTEGER, duckdb::LogicalType::INTEGER, duckdb::LogicalType::BOOLEAN};

  auto left_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER,
                                                                duckdb::LogicalType::INTEGER}),
    0);
  auto right_child = duckdb::make_uniq<sirius::op::test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    0);

  // Equality (left.col0 = right.col0) + inequality (left.col1 < right.col0) => mixed shape.
  duckdb::vector<duckdb::JoinCondition> conditions;
  duckdb::JoinCondition eq(
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::ExpressionType::COMPARE_EQUAL);
  conditions.push_back(std::move(eq));
  duckdb::JoinCondition lt(
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 1),
    duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
    duckdb::ExpressionType::COMPARE_LESSTHAN);
  conditions.push_back(std::move(lt));

  REQUIRE_THROWS_AS(duckdb::make_uniq<sirius_physical_hash_join>(
                      *logical_join,
                      std::move(left_child),
                      std::move(right_child),
                      sirius::wrap_join_conditions(std::move(conditions)),
                      duckdb::JoinType::MARK,
                      duckdb::vector<duckdb::idx_t>{},
                      duckdb::vector<duckdb::idx_t>{},
                      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),
                      1000),
                    std::runtime_error);
}

//===----------------------------------------------------------------------===//
// Nested-loop join projection-map regression tests
//===----------------------------------------------------------------------===//

TEST_CASE("sirius_physical_nested_loop_join MARK honors the left projection map",
          "[physical_nested_loop_join][projection][mark]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  auto left  = make_three_int32_batch(*space,
                                     /*key*/ {1, 2, 3},
                                     /*payload selected by left_projection_map*/ {10, 20, 30},
                                     /*unprojected sentinel*/ {100, 200, 300});
  auto right = make_numeric_batch<int32_t>(*space, {3}, cudf::type_id::INT32);

  auto f = create_projected_nlj(duckdb::JoinType::MARK, duckdb::ExpressionType::COMPARE_LESSTHAN);
  auto result   = execute_projected_nlj(*f.nlj, left, right);
  auto out_view = result.view;

  REQUIRE(out_view.num_columns() == 2);
  REQUIRE(out_view.num_rows() == 3);
  REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == std::vector<int32_t>{10, 20, 30});
  REQUIRE(copy_column_to_host<bool>(out_view.column(1)) == std::vector<bool>{true, true, false});
}

TEST_CASE("sirius_physical_nested_loop_join MARK empty side honors the left projection map",
          "[physical_nested_loop_join][projection][mark]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  SECTION("empty right side marks projected left rows false")
  {
    auto left  = make_three_int32_batch(*space, {1, 2, 3}, {10, 20, 30}, {100, 200, 300});
    auto right = make_numeric_batch<int32_t>(*space, {}, cudf::type_id::INT32);

    auto f = create_projected_nlj(duckdb::JoinType::MARK, duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    REQUIRE(out_view.num_columns() == 2);
    REQUIRE(out_view.num_rows() == 3);
    REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == std::vector<int32_t>{10, 20, 30});
    REQUIRE(copy_column_to_host<bool>(out_view.column(1)) ==
            std::vector<bool>{false, false, false});
  }

  SECTION("empty left side still exposes the projected-left-plus-mark schema")
  {
    auto left  = make_three_int32_batch(*space, {}, {}, {});
    auto right = make_numeric_batch<int32_t>(*space, {1, 2}, cudf::type_id::INT32);

    auto f = create_projected_nlj(duckdb::JoinType::MARK, duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    REQUIRE(out_view.num_columns() == 2);
    REQUIRE(out_view.num_rows() == 0);
  }
}

// Issue #1119: the NLJ (conditional) MARK path must emit a NULL mark for an unmatched left row
// when the predicate was never TRUE but was UNKNOWN (NULL) for some right row.
TEST_CASE("sirius_physical_nested_loop_join MARK emits NULL under three-valued logic",
          "[physical_nested_loop_join][projection][mark]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  // Predicate is left.col0 < right.col0 — a pure inequality, the shape that reaches the NLJ in
  // production plans.
  auto make_left = [&](const std::vector<int32_t>& a,
                       const std::vector<bool>& a_valid,
                       const std::vector<int32_t>& payload) {
    auto col0 = a_valid.empty() ? make_numeric_batch<int32_t>(*space, a, cudf::type_id::INT32)
                                : make_numeric_batch_with_nulls<int32_t>(
                                    *space, a, a_valid, cudf::type_id::INT32);
    auto col1 = make_numeric_batch<int32_t>(*space, payload, cudf::type_id::INT32);
    auto col2 =
      make_numeric_batch<int32_t>(*space, std::vector<int32_t>(a.size(), 0), cudf::type_id::INT32);
    return concatenate_batches_horizontal({col0, col1, col2}, *space);
  };

  SECTION("right NULL taints an otherwise-false row to NULL")
  {
    auto left = make_left({1, 5, 10}, {}, {10, 20, 30});
    auto right =
      make_numeric_batch_with_nulls<int32_t>(*space, {8, 0}, {true, false}, cudf::type_id::INT32);

    auto f = create_projected_nlj(duckdb::JoinType::MARK, duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    REQUIRE(out_view.num_rows() == 3);
    auto mark = out_view.column(1);
    REQUIRE(mark.null_count() == 1);
    REQUIRE(copy_validity_to_host(mark) == std::vector<bool>{true, true, false});
    auto values = copy_column_to_host<bool>(mark);
    REQUIRE(values[0] == true);
    REQUIRE(values[1] == true);
  }

  SECTION("NULL probe key is NULL, not false")
  {
    auto left  = make_left({1, 0, 20}, {true, false, true}, {10, 20, 30});
    auto right = make_numeric_batch<int32_t>(*space, {10}, cudf::type_id::INT32);

    auto f = create_projected_nlj(duckdb::JoinType::MARK, duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    REQUIRE(out_view.num_rows() == 3);
    auto mark = out_view.column(1);
    REQUIRE(mark.null_count() == 1);
    REQUIRE(copy_validity_to_host(mark) == std::vector<bool>{true, false, true});
    auto values = copy_column_to_host<bool>(mark);
    REQUIRE(values[0] == true);   // 1 < 10
    REQUIRE(values[2] == false);  // 20 < 10 is definitively false
  }

  SECTION("definitely-false rows with no nulls stay false")
  {
    auto left  = make_left({20, 30}, {}, {10, 20});
    auto right = make_numeric_batch<int32_t>(*space, {10}, cudf::type_id::INT32);

    auto f = create_projected_nlj(duckdb::JoinType::MARK, duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    auto mark = out_view.column(1);
    REQUIRE(mark.null_count() == 0);
    REQUIRE(copy_column_to_host<bool>(mark) == std::vector<bool>{false, false});
  }
}

// Issue #1119: with a conjunction, a NULL in one comparison must be absorbed by a FALSE in another
// (NULL AND FALSE == FALSE) — a naive "any referenced null -> NULL" would be wrong here.
TEST_CASE("sirius_physical_nested_loop_join MARK conjunction absorbs NULL with FALSE",
          "[physical_nested_loop_join][projection][mark]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  // Predicate: (left.col0 < right.col0) AND (left.col2 < right.col1).
  auto make_left = [&](int32_t a, int32_t payload, int32_t c) {
    auto col0 = make_numeric_batch<int32_t>(*space, {a}, cudf::type_id::INT32);
    auto col1 = make_numeric_batch<int32_t>(*space, {payload}, cudf::type_id::INT32);
    auto col2 = make_numeric_batch<int32_t>(*space, {c}, cudf::type_id::INT32);
    return concatenate_batches_horizontal({col0, col1, col2}, *space);
  };
  auto make_right = [&](const std::vector<int32_t>& b,
                        const std::vector<bool>& b_valid,
                        const std::vector<int32_t>& d,
                        const std::vector<bool>& d_valid) {
    auto col0 = make_numeric_batch_with_nulls<int32_t>(*space, b, b_valid, cudf::type_id::INT32);
    auto col1 = make_numeric_batch_with_nulls<int32_t>(*space, d, d_valid, cudf::type_id::INT32);
    return concatenate_batches_horizontal({col0, col1}, *space);
  };

  SECTION("every right row has a FALSE conjunct -> mark FALSE despite the NULLs")
  {
    auto left = make_left(/*a*/ 100, /*payload*/ 10, /*c*/ 100);
    // r0=(b=NULL,d=5): (100<NULL)=NULL AND (100<5)=FALSE -> FALSE
    // r1=(b=10,d=NULL): (100<10)=FALSE AND (100<NULL)=NULL -> FALSE
    auto right = make_right({0, 10}, {false, true}, {5, 0}, {true, false});

    auto f        = create_projected_nlj_two_cond(duckdb::ExpressionType::COMPARE_LESSTHAN,
                                           duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    auto mark = out_view.column(1);
    REQUIRE(mark.null_count() == 0);
    REQUIRE(copy_column_to_host<bool>(mark) == std::vector<bool>{false});
  }

  SECTION("a right row that is TRUE-then-NULL (no FALSE conjunct) yields NULL")
  {
    auto left = make_left(/*a*/ 100, /*payload*/ 10, /*c*/ 1);
    // r0=(b=NULL,d=5): (100<NULL)=NULL AND (1<5)=TRUE -> NULL, and there is no TRUE match anywhere.
    auto right = make_right({0}, {false}, {5}, {true});

    auto f        = create_projected_nlj_two_cond(duckdb::ExpressionType::COMPARE_LESSTHAN,
                                           duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    auto mark = out_view.column(1);
    REQUIRE(mark.null_count() == 1);
    REQUIRE(copy_validity_to_host(mark) == std::vector<bool>{false});
  }
}

// Issue #1119 (review): the null-safe comparisons IS [NOT] DISTINCT FROM yield a definite
// TRUE/FALSE for NULL operands, never UNKNOWN — their rows must not be tainted into NULL marks.
TEST_CASE("sirius_physical_nested_loop_join MARK null-safe comparisons yield definite marks",
          "[physical_nested_loop_join][projection][mark]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  // Left col0 (the key) = {NULL, 5}, payload = {10, 20}; predicate col0 <cmp> right.col0.
  // Every section expects a mark column with no NULLs.
  auto make_left = [&](const std::vector<int32_t>& a,
                       const std::vector<bool>& a_valid,
                       const std::vector<int32_t>& payload) {
    auto col0 = make_numeric_batch_with_nulls<int32_t>(*space, a, a_valid, cudf::type_id::INT32);
    auto col1 = make_numeric_batch<int32_t>(*space, payload, cudf::type_id::INT32);
    auto col2 =
      make_numeric_batch<int32_t>(*space, std::vector<int32_t>(a.size(), 0), cudf::type_id::INT32);
    return concatenate_batches_horizontal({col0, col1, col2}, *space);
  };
  auto run = [&](duckdb::ExpressionType cmp, std::shared_ptr<cucascade::data_batch> right) {
    auto left = make_left({0, 5}, {false, true}, {10, 20});  // col0 = {NULL, 5}
    auto f    = create_projected_nlj(duckdb::JoinType::MARK, cmp);
    return execute_projected_nlj(*f.nlj, std::move(left), std::move(right));
  };

  SECTION("IS NOT DISTINCT FROM, right {5}: NULL vs 5 FALSE, 5 vs 5 TRUE")
  {
    auto result = run(duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM,
                      make_numeric_batch<int32_t>(*space, {5}, cudf::type_id::INT32));
    auto mark   = result.view.column(1);
    REQUIRE(mark.null_count() == 0);
    REQUIRE(copy_column_to_host<bool>(mark) == std::vector<bool>{false, true});
  }

  SECTION("IS NOT DISTINCT FROM, right {NULL}: NULL vs NULL TRUE, 5 vs NULL FALSE")
  {
    auto result =
      run(duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM,
          make_numeric_batch_with_nulls<int32_t>(*space, {0}, {false}, cudf::type_id::INT32));
    auto mark = result.view.column(1);
    REQUIRE(mark.null_count() == 0);
    REQUIRE(copy_column_to_host<bool>(mark) == std::vector<bool>{true, false});
  }

  SECTION("IS DISTINCT FROM, right {5}: NULL vs 5 TRUE, 5 vs 5 FALSE")
  {
    auto result = run(duckdb::ExpressionType::COMPARE_DISTINCT_FROM,
                      make_numeric_batch<int32_t>(*space, {5}, cudf::type_id::INT32));
    auto mark   = result.view.column(1);
    REQUIRE(mark.null_count() == 0);
    REQUIRE(copy_column_to_host<bool>(mark) == std::vector<bool>{true, false});
  }

  SECTION("IS DISTINCT FROM, right {NULL}: NULL vs NULL FALSE, 5 vs NULL TRUE")
  {
    auto result =
      run(duckdb::ExpressionType::COMPARE_DISTINCT_FROM,
          make_numeric_batch_with_nulls<int32_t>(*space, {0}, {false}, cudf::type_id::INT32));
    auto mark = result.view.column(1);
    REQUIRE(mark.null_count() == 0);
    REQUIRE(copy_column_to_host<bool>(mark) == std::vector<bool>{false, true});
  }
}

// Issue #1119 (review): the realistic reachable path — a mixed conjunction that pairs a null-safe
// comparison (IS NOT DISTINCT FROM) with a null-propagating one (<). Only the propagating conjunct
// may be null-tainted; the null-safe conjunct must keep its definite TRUE/FALSE.
TEST_CASE("sirius_physical_nested_loop_join MARK mixed null-safe + null-propagating conjunction",
          "[physical_nested_loop_join][projection][mark]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  // Predicate: (left.col0 IS NOT DISTINCT FROM right.col0) AND (left.col2 < right.col1).
  auto make_left = [&](int32_t a, bool a_valid, int32_t payload, int32_t c, bool c_valid) {
    auto col0 =
      make_numeric_batch_with_nulls<int32_t>(*space, {a}, {a_valid}, cudf::type_id::INT32);
    auto col1 = make_numeric_batch<int32_t>(*space, {payload}, cudf::type_id::INT32);
    auto col2 =
      make_numeric_batch_with_nulls<int32_t>(*space, {c}, {c_valid}, cudf::type_id::INT32);
    return concatenate_batches_horizontal({col0, col1, col2}, *space);
  };
  auto make_right = [&](int32_t b, int32_t d) {
    auto col0 = make_numeric_batch<int32_t>(*space, {b}, cudf::type_id::INT32);
    auto col1 = make_numeric_batch<int32_t>(*space, {d}, cudf::type_id::INT32);
    return concatenate_batches_horizontal({col0, col1}, *space);
  };

  SECTION("null-safe conjunct is a definite FALSE -> whole predicate FALSE, mark FALSE")
  {
    // (NULL IS NOT DISTINCT FROM 5) = FALSE, (1 < 100) = TRUE -> FALSE AND TRUE = FALSE.
    auto left  = make_left(/*a*/ 0, /*a_valid*/ false, /*payload*/ 10, /*c*/ 1, /*c_valid*/ true);
    auto right = make_right(/*b*/ 5, /*d*/ 100);

    auto f        = create_projected_nlj_two_cond(duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM,
                                           duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    auto mark = out_view.column(1);
    REQUIRE(mark.null_count() == 0);
    REQUIRE(copy_column_to_host<bool>(mark) == std::vector<bool>{false});
  }

  SECTION("null-safe conjunct TRUE but propagating conjunct UNKNOWN -> mark NULL")
  {
    // (5 IS NOT DISTINCT FROM 5) = TRUE, (NULL < 100) = UNKNOWN -> TRUE AND UNKNOWN = UNKNOWN.
    auto left  = make_left(/*a*/ 5, /*a_valid*/ true, /*payload*/ 10, /*c*/ 0, /*c_valid*/ false);
    auto right = make_right(/*b*/ 5, /*d*/ 100);

    auto f        = create_projected_nlj_two_cond(duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM,
                                           duckdb::ExpressionType::COMPARE_LESSTHAN);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    auto mark = out_view.column(1);
    REQUIRE(mark.null_count() == 1);
    REQUIRE(copy_validity_to_host(mark) == std::vector<bool>{false});
  }
}

// DuckDB's PhysicalNestedLoopJoin::IsSupported admits RIGHT_SEMI, RIGHT_ANTI and SINGLE, which
// used to survive planning and then hit the execute switch's `default:` throw mid-query.
TEST_CASE("sirius_physical_nested_loop_join rejects join types it cannot execute",
          "[physical_nested_loop_join][join_type]")
{
  using JT = duckdb::JoinType;

  for (auto join_type : {JT::INNER, JT::LEFT, JT::RIGHT, JT::SEMI, JT::ANTI, JT::MARK, JT::OUTER}) {
    INFO("join type " << duckdb::JoinTypeToString(join_type));
    REQUIRE(sirius_physical_nested_loop_join::is_join_type_supported(join_type));
  }

  for (auto join_type : {JT::RIGHT_SEMI, JT::RIGHT_ANTI, JT::SINGLE}) {
    INFO("join type " << duckdb::JoinTypeToString(join_type));
    REQUIRE_FALSE(sirius_physical_nested_loop_join::is_join_type_supported(join_type));
    // The DuckDB-mirroring condition check must agree, so neither entry point can admit them.
    REQUIRE_FALSE(sirius_physical_nested_loop_join::is_supported(
      duckdb::vector<sirius::join_condition>{}, join_type));
    // Backstop: constructing one anyway throws inside plan generation (which falls back to CPU)
    // rather than aborting the query from execute().
    REQUIRE_THROWS_AS(create_projected_nlj(join_type, duckdb::ExpressionType::COMPARE_EQUAL),
                      duckdb::NotImplementedException);
  }
}

// are_conditions_supported folds in the join-type screen so the planner rejects what no GPU
// join executes.
TEST_CASE("sirius_physical_hash_join rejects join types it cannot execute",
          "[physical_hash_join][join_type]")
{
  using JT = duckdb::JoinType;

  for (auto join_type : {JT::INNER,
                         JT::LEFT,
                         JT::RIGHT,
                         JT::SEMI,
                         JT::ANTI,
                         JT::RIGHT_SEMI,
                         JT::RIGHT_ANTI,
                         JT::MARK,
                         JT::OUTER,
                         JT::SINGLE}) {
    INFO("join type " << duckdb::JoinTypeToString(join_type));
    REQUIRE(sirius_physical_hash_join::is_join_type_supported(join_type));
  }
  REQUIRE_FALSE(sirius_physical_hash_join::is_join_type_supported(JT::INVALID));

  // A plain equality condition the hash join would otherwise accept.
  auto make_conditions = [](duckdb::ExpressionType comparison) {
    duckdb::vector<duckdb::JoinCondition> conditions;
    duckdb::JoinCondition cond(
      duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
      duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, 0),
      comparison);
    conditions.push_back(std::move(cond));
    return sirius::wrap_join_conditions(std::move(conditions));
  };

  auto equal_conditions = make_conditions(duckdb::ExpressionType::COMPARE_EQUAL);
  REQUIRE(sirius_physical_hash_join::are_conditions_supported(equal_conditions, JT::INNER));
  REQUIRE(sirius_physical_hash_join::are_conditions_supported(equal_conditions, JT::MARK));
  REQUIRE(sirius_physical_hash_join::are_conditions_supported(equal_conditions, JT::SINGLE));
  // Rejected on the join type alone, not the conditions.
  REQUIRE_FALSE(sirius_physical_hash_join::are_conditions_supported(equal_conditions, JT::INVALID));

  // An all-null-safe MARK is supported: one EQUAL covers every key and the marks are definite.
  auto null_safe_conditions = make_conditions(duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM);
  REQUIRE(sirius_physical_hash_join::are_conditions_supported(null_safe_conditions, JT::INNER));
  REQUIRE(sirius_physical_hash_join::are_conditions_supported(null_safe_conditions, JT::MARK));

  // One condition per comparison, on successive columns.
  auto make_key_list = [](std::initializer_list<duckdb::ExpressionType> comparisons) {
    duckdb::vector<duckdb::JoinCondition> conditions;
    for (auto comparison : comparisons) {
      auto const idx = static_cast<duckdb::idx_t>(conditions.size());
      duckdb::JoinCondition cond(
        duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, idx),
        duckdb::make_uniq<BoundReferenceExpression>(duckdb::LogicalType::INTEGER, idx),
        comparison);
      conditions.push_back(std::move(cond));
    }
    return sirius::wrap_join_conditions(std::move(conditions));
  };

  // Mixing the two is not, since one null_equality cannot express both policies.
  auto mixed_conditions = make_key_list(
    {duckdb::ExpressionType::COMPARE_EQUAL, duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM});
  REQUIRE(sirius_physical_hash_join::are_conditions_supported(mixed_conditions, JT::INNER));
  REQUIRE_FALSE(sirius_physical_hash_join::are_conditions_supported(mixed_conditions, JT::MARK));

  // The exception is a correlated IN: one null-safe key per correlated column, then the plain IN
  // key.
  auto correlated_conditions = make_key_list(
    {duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM, duckdb::ExpressionType::COMPARE_EQUAL});
  REQUIRE(sirius_physical_hash_join::are_conditions_supported(correlated_conditions, JT::MARK, 1));
  // The correlated column count must account for every key but the last.
  REQUIRE_FALSE(
    sirius_physical_hash_join::are_conditions_supported(correlated_conditions, JT::MARK));
  REQUIRE_FALSE(
    sirius_physical_hash_join::are_conditions_supported(correlated_conditions, JT::MARK, 2));
  // The IN key must come last.
  REQUIRE_FALSE(sirius_physical_hash_join::are_conditions_supported(mixed_conditions, JT::MARK, 1));

  // A correlated ANY / ALL compares the IN key with an inequality, which runs as a mixed join.
  for (auto comparison : {duckdb::ExpressionType::COMPARE_NOTEQUAL,
                          duckdb::ExpressionType::COMPARE_LESSTHAN,
                          duckdb::ExpressionType::COMPARE_LESSTHANOREQUALTO,
                          duckdb::ExpressionType::COMPARE_GREATERTHAN,
                          duckdb::ExpressionType::COMPARE_GREATERTHANOREQUALTO}) {
    auto any_conditions =
      make_key_list({duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM, comparison});
    REQUIRE(sirius_physical_hash_join::are_conditions_supported(any_conditions, JT::MARK, 1));
    REQUIRE_FALSE(sirius_physical_hash_join::are_conditions_supported(any_conditions, JT::MARK));
  }
  // Not a null-safe IN key: its comparison is never UNKNOWN, so the rule does not apply.
  auto distinct_conditions = make_key_list({duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM,
                                            duckdb::ExpressionType::COMPARE_DISTINCT_FROM});
  REQUIRE_FALSE(
    sirius_physical_hash_join::are_conditions_supported(distinct_conditions, JT::MARK, 1));
  // Nor an inequality IN key on a correlation key's column, which a mixed join cannot take.
  auto const int_type = sirius::logical_type::make(sirius::type_id::INTEGER);
  auto ref            = [&](uint32_t index) {
    return std::make_unique<sirius::ast::node>(sirius::ast::reference{index, int_type});
  };
  duckdb::vector<sirius::join_condition> overlapping;
  overlapping.push_back({ref(0), ref(0), sirius::comparison_type::not_distinct_from});
  overlapping.push_back({ref(0), ref(1), sirius::comparison_type::gt});
  REQUIRE_FALSE(sirius_physical_hash_join::are_conditions_supported(overlapping, JT::MARK, 1));
}

// An all-null-safe MARK runs under EQUAL: NULL matches NULL and no comparison is UNKNOWN, so the
// mark column carries no nulls. Under the previous UNEQUAL pin a NULL probe key produced NULL.
TEST_CASE("sirius_physical_hash_join MARK with all null-safe keys emits definite marks",
          "[physical_hash_join][mark][nulls]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  // compare_nulls()/mark_is_null_safe() are internal, so assert the semantics instead: NULL
  // matching NULL proves EQUAL, a null-free mark column proves definiteness.
  auto f = create_mark_join(duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM);

  // Left keys {NULL, 5, 7} with payload; right (build) keys {NULL, 5}.
  auto left_key = make_numeric_batch_with_nulls<int32_t>(
    *space, {0, 5, 7}, {false, true, true}, cudf::type_id::INT32);
  auto left_payload = make_numeric_batch<int32_t>(*space, {10, 20, 30}, cudf::type_id::INT32);
  auto left         = concatenate_batches_horizontal({left_key, left_payload}, *space);
  auto right =
    make_numeric_batch_with_nulls<int32_t>(*space, {0, 5}, {false, true}, cudf::type_id::INT32);

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left, right};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  auto const& output_data = dynamic_cast<const pipelineable_operator_data&>(*outputs);
  REQUIRE(output_data.get_data_batches().size() == 1);
  auto view = sirius::get_cudf_table_view(*output_data.get_data_batches()[0]);

  // NULL matches NULL, 5 matches 5, 7 matches nothing -- and the miss is FALSE, never NULL.
  auto mark = view.column(view.num_columns() - 1);
  REQUIRE(mark.null_count() == 0);
  REQUIRE(copy_column_to_host<bool>(mark) == std::vector<bool>{true, true, false});
}

// A hash-partitioned all-null-safe MARK runs one STANDARD task per partition on the same operator.
// Partition builds legitimately differ in whether they hold a NULL key; with null-safe keys that
// is irrelevant (NULL only matches NULL, which hashes to the same partition on both sides), so
// each probe row's mark depends only on its own partition and is always definite.
TEST_CASE("sirius_physical_hash_join null-safe MARK is correct across hash partitions",
          "[physical_hash_join][mark][nulls][partition]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  auto f = create_mark_join(duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM);

  auto run_partition = [&](std::shared_ptr<cucascade::data_batch> left,
                           std::shared_ptr<cucascade::data_batch> right) {
    std::vector<std::shared_ptr<cucascade::data_batch>> inputs{std::move(left), std::move(right)};
    auto outputs =
      f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
    auto const& output_data = dynamic_cast<const pipelineable_operator_data&>(*outputs);
    REQUIRE(output_data.get_data_batches().size() == 1);
    auto view = sirius::get_cudf_table_view(*output_data.get_data_batches()[0]);
    auto mark = view.column(view.num_columns() - 1);
    REQUIRE(mark.null_count() == 0);
    return copy_column_to_host<bool>(mark);
  };

  // Partition 0: build {NULL, 5}; probe {NULL, 5, 7} -> NULL and 5 match, 7 is a definite miss.
  auto p0_key = make_numeric_batch_with_nulls<int32_t>(
    *space, {0, 5, 7}, {false, true, true}, cudf::type_id::INT32);
  auto p0_left = concatenate_batches_horizontal(
    {p0_key, make_numeric_batch<int32_t>(*space, {10, 20, 30}, cudf::type_id::INT32)}, *space);
  auto p0_right =
    make_numeric_batch_with_nulls<int32_t>(*space, {0, 5}, {false, true}, cudf::type_id::INT32);
  REQUIRE(run_partition(p0_left, p0_right) == std::vector<bool>{true, true, false});

  // Partition 1: build {8} has no NULL key, unlike partition 0. This used to trip the global
  // build_has_null consistency check; for null-safe keys it must not, and 9 is FALSE, not NULL.
  auto p1_left = make_two_column_batch<int32_t, int32_t>(
    *space, {8, 9}, {40, 50}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);
  auto p1_right = make_numeric_batch<int32_t>(*space, {8}, cudf::type_id::INT32);
  REQUIRE(run_partition(p1_left, p1_right) == std::vector<bool>{true, false});

  // Partition 2 received no build rows: every probe row is a definite miss.
  auto p2_left = make_two_column_batch<int32_t, int32_t>(
    *space, {11, 12}, {60, 70}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32);
  auto p2_right = make_numeric_batch<int32_t>(*space, {}, cudf::type_id::INT32);
  REQUIRE(run_partition(p2_left, p2_right) == std::vector<bool>{false, false});
}

// A null-propagating ('=') MARK on a hash-partitioned build. Each partition holds only its share of
// the build, but SQL's IN rule is global: an unmatched non-NULL probe key is NULL when ANY build
// key is NULL, and a NULL probe key is NULL whenever the build is non-empty. The build PARTITION
// observes every build batch (observe_partitioned_build_batch) before the join sees one, and no
// pair is scheduled until the whole build pipeline has finished.
TEST_CASE(
  "sirius_physical_hash_join null-propagating MARK uses global build facts across partitions",
  "[physical_hash_join][mark][nulls][partition]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  // With a NULL build key (in partition 1, away from the probe rows of partitions 0 and 2), or
  // with none.
  bool const build_has_null = GENERATE(true, false);
  CAPTURE(build_has_null);

  auto f          = create_mark_join();
  auto build_repo = std::make_unique<cucascade::shared_data_repository>();
  auto probe_repo = std::make_unique<cucascade::shared_data_repository>();
  sirius::pipeline::pipeline_build_context ctx{nullptr};
  auto build_pipeline = std::make_shared<finishable_mark_pipeline>(ctx);
  auto probe_pipeline = std::make_shared<finishable_mark_pipeline>(ctx);
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*build_pipeline, *f.hash_join->children[1]);
  build_state.add_pipeline_operator(*probe_pipeline, *f.hash_join->children[0]);
  auto attach_port = [&](std::string_view name,
                         cucascade::shared_data_repository& repo,
                         std::shared_ptr<finishable_mark_pipeline> source) {
    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = MemoryBarrierType::PARTIAL;
    port->repo         = &repo;
    port->src_pipeline = std::move(source);
    f.hash_join->add_port(name, std::move(port));
  };
  attach_port("build", *build_repo, build_pipeline);
  attach_port("default", *probe_repo, probe_pipeline);

  // Size the join as the build PARTITION would: a build far over the resident budget runs
  // STANDARD at its natural (multi-partition) count.
  constexpr uint64_t build_bytes = 8 * sirius::config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES;
  auto const strategy            = f.hash_join->get_partition_strategy(
    {build_bytes, true, true, build_bytes, 1000, 1000, build_bytes});
  REQUIRE(strategy.num_partitions >= 3);
  REQUIRE_FALSE(strategy.build_probe);
  REQUIRE_FALSE(strategy.broadcast);
  f.hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  f.hash_join->note_build_observer_attached();

  // The whole build, as the PARTITION saw it before scattering: {2, X} with X = NULL or 5.
  auto whole_build = make_numeric_batch_with_nulls<int32_t>(
    *space, {2, 5}, {true, !build_has_null}, cudf::type_id::INT32);
  f.hash_join->observe_partitioned_build_batch(whole_build->to_read_only());

  // Partition 0: build {2}, probe {1, 2, NULL}. Partition 1: build {X}, probe {3}. Partition 2 has
  // no build rows at all, probe {4, NULL}.
  build_repo->add_data_batch(make_numeric_batch<int32_t>(*space, {2}, cudf::type_id::INT32), 0);
  build_repo->add_data_batch(
    make_numeric_batch_with_nulls<int32_t>(*space, {5}, {!build_has_null}, cudf::type_id::INT32),
    1);
  auto p0_key = make_numeric_batch_with_nulls<int32_t>(
    *space, {1, 2, 0}, {true, true, false}, cudf::type_id::INT32);
  probe_repo->add_data_batch(
    concatenate_batches_horizontal(
      {p0_key, make_numeric_batch<int32_t>(*space, {10, 20, 30}, cudf::type_id::INT32)}, *space),
    0);
  probe_repo->add_data_batch(
    make_two_column_batch<int32_t, int32_t>(
      *space, {3}, {40}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32),
    1);
  auto p2_key =
    make_numeric_batch_with_nulls<int32_t>(*space, {4, 0}, {true, false}, cudf::type_id::INT32);
  probe_repo->add_data_batch(
    concatenate_batches_horizontal(
      {p2_key, make_numeric_batch<int32_t>(*space, {50, 60}, cudf::type_id::INT32)}, *space),
    2);

  // Pairs exist, but no mark may be computed before the whole build pipeline has finished.
  auto hint = f.hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  REQUIRE(hint->producer == f.hash_join->children[1].get());
  REQUIRE(f.hash_join->get_next_task_input_data() == nullptr);

  build_pipeline->finished = true;
  probe_pipeline->finished = true;

  // Drain every task (two pairs and one orphan probe) and collect marks by partition.
  std::map<std::size_t, std::pair<std::vector<bool>, std::vector<bool>>> marks;
  while (auto input = f.hash_join->get_next_task_input_data()) {
    auto const& partitioned = dynamic_cast<const partitioned_operator_data&>(*input);
    REQUIRE(partitioned.get_partition_idx().has_value());
    auto output = f.hash_join->execute(*input, cudf::get_default_stream());
    auto view   = sirius::get_cudf_table_view(
      *dynamic_cast<const pipelineable_operator_data&>(*output).get_data_batches()[0]);
    auto mark                               = view.column(2);
    marks[*partitioned.get_partition_idx()] = {copy_validity_to_host(mark),
                                               copy_column_to_host<bool>(mark)};
  }
  REQUIRE(marks.size() == 3);

  if (build_has_null) {
    // Only the matched row is definite; every miss and every NULL probe key is NULL.
    REQUIRE(marks[0].first == std::vector<bool>{false, true, false});
    REQUIRE(marks[0].second[1] == true);
    REQUIRE(marks[1].first == std::vector<bool>{false});
    REQUIRE(marks[2].first == std::vector<bool>{false, false});
  } else {
    // No NULL build key: misses are FALSE; a NULL probe key is NULL (the build is non-empty
    // globally, even in partition 2 whose own build is empty).
    REQUIRE(marks[0].first == std::vector<bool>{true, true, false});
    REQUIRE(marks[0].second[0] == false);
    REQUIRE(marks[0].second[1] == true);
    REQUIRE(marks[1].first == std::vector<bool>{true});
    REQUIRE(marks[1].second[0] == false);
    REQUIRE(marks[2].first == std::vector<bool>{true, false});
    REQUIRE(marks[2].second[0] == false);
  }
}

// The BUILD_PROBE counterpart: on two GPUs a build that fits one hash table per GPU, but is too
// large to broadcast, is hash-partitioned into one BUILD_PROBE slot per GPU. Each slot's hash
// table holds only its share of the build, so its marks must also use the join-wide build facts.
TEST_CASE(
  "sirius_physical_hash_join null-propagating MARK uses global build facts across BUILD_PROBE "
  "partitions",
  "[physical_hash_join][mark][nulls][partition][build_probe]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  bool const build_has_null = GENERATE(true, false);
  CAPTURE(build_has_null);

  auto f          = create_mark_join();
  auto build_repo = std::make_unique<cucascade::shared_data_repository>();
  auto probe_repo = std::make_unique<cucascade::shared_data_repository>();
  sirius::pipeline::pipeline_build_context ctx{nullptr};
  auto build_pipeline = std::make_shared<finishable_mark_pipeline>(ctx);
  auto probe_pipeline = std::make_shared<finishable_mark_pipeline>(ctx);
  sirius::pipeline::sirius_pipeline_build_state build_state;
  build_state.add_pipeline_operator(*build_pipeline, *f.hash_join->children[1]);
  build_state.add_pipeline_operator(*probe_pipeline, *f.hash_join->children[0]);
  auto attach_port = [&](std::string_view name,
                         cucascade::shared_data_repository& repo,
                         std::shared_ptr<finishable_mark_pipeline> source) {
    auto port          = std::make_unique<sirius_physical_operator::port>();
    port->type         = MemoryBarrierType::PARTIAL;
    port->repo         = &repo;
    port->src_pipeline = std::move(source);
    f.hash_join->add_port(name, std::move(port));
  };
  attach_port("build", *build_repo, build_pipeline);
  attach_port("default", *probe_repo, probe_pipeline);

  // Size the join on two GPUs: half the build per GPU fits the hash-table budget, the whole build
  // is far over the broadcast limit. Tasks run on this test's device; only the sizing is 2-GPU.
  f.hash_join->set_active_gpu_ids({0, 1});
  constexpr uint64_t build_bytes = 2 * sirius::config::DEFAULT_HASH_PARTITION_BYTES;
  auto const strategy            = f.hash_join->get_partition_strategy(
    {build_bytes, true, true, build_bytes, 1000, 1000, build_bytes});
  REQUIRE(strategy.num_partitions == 2);
  REQUIRE(strategy.build_probe);
  REQUIRE_FALSE(strategy.broadcast);
  f.hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
  f.hash_join->note_build_observer_attached();

  // The whole build {2, X} (X = NULL or 5) as the PARTITION saw it; X lands in partition 1.
  auto whole_build = make_numeric_batch_with_nulls<int32_t>(
    *space, {2, 5}, {true, !build_has_null}, cudf::type_id::INT32);
  f.hash_join->observe_partitioned_build_batch(whole_build->to_read_only());
  build_repo->add_data_batch(make_numeric_batch<int32_t>(*space, {2}, cudf::type_id::INT32), 0);
  build_repo->add_data_batch(
    make_numeric_batch_with_nulls<int32_t>(*space, {5}, {!build_has_null}, cudf::type_id::INT32),
    1);
  // Partition 0 probes {1, 2, NULL} (1 is an unmatched non-NULL key); partition 1 probes {3}.
  auto p0_key = make_numeric_batch_with_nulls<int32_t>(
    *space, {1, 2, 0}, {true, true, false}, cudf::type_id::INT32);
  probe_repo->add_data_batch(
    concatenate_batches_horizontal(
      {p0_key, make_numeric_batch<int32_t>(*space, {10, 20, 30}, cudf::type_id::INT32)}, *space),
    0);
  probe_repo->add_data_batch(
    make_two_column_batch<int32_t, int32_t>(
      *space, {3}, {40}, cudf::type_id::INT32, std::nullopt, cudf::type_id::INT32),
    1);
  build_pipeline->finished = true;
  probe_pipeline->finished = true;

  // One build-and-probe task per slot.
  std::map<std::size_t, std::pair<std::vector<bool>, std::vector<bool>>> marks;
  for (auto hint = f.hash_join->get_next_task_hint();
       hint.has_value() && hint->hint == TaskCreationHint::READY;
       hint = f.hash_join->get_next_task_hint()) {
    auto input = f.hash_join->get_next_task_input_data();
    REQUIRE(input != nullptr);
    auto const& partitioned = dynamic_cast<const partitioned_operator_data&>(*input);
    REQUIRE(partitioned.get_partition_idx().has_value());
    REQUIRE(partitioned.get_data_batches().size() == 2);
    auto output = f.hash_join->execute(*input, cudf::get_default_stream());
    auto view   = sirius::get_cudf_table_view(
      *dynamic_cast<const pipelineable_operator_data&>(*output).get_data_batches()[0]);
    auto mark                               = view.column(2);
    marks[*partitioned.get_partition_idx()] = {copy_validity_to_host(mark),
                                               copy_column_to_host<bool>(mark)};
  }
  REQUIRE(f.hash_join->is_build_probe_mode());
  REQUIRE(marks.size() == 2);

  if (build_has_null) {
    // The NULL build key sits in partition 1, yet partition 0's miss (1) and NULL key are NULL.
    REQUIRE(marks[0].first == std::vector<bool>{false, true, false});
    REQUIRE(marks[0].second[1] == true);
    REQUIRE(marks[1].first == std::vector<bool>{false});
  } else {
    REQUIRE(marks[0].first == std::vector<bool>{true, true, false});
    REQUIRE(marks[0].second[0] == false);
    REQUIRE(marks[0].second[1] == true);
    REQUIRE(marks[1].first == std::vector<bool>{true});
    REQUIRE(marks[1].second[0] == false);
  }
}

// `l.v IN (SELECT r.v FROM r WHERE r.g = l.g)`: `g` is the null-safe correlation key, `v` the plain
// IN key. See sirius_physical_hash_join::mark_is_correlated for the rule.
TEST_CASE("sirius_physical_hash_join correlated MARK applies the IN rule per group",
          "[physical_hash_join][mark][nulls][correlated]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  auto f = create_correlated_mark_join();
  // Both build sides of the STANDARD path (see mark_join_build_switch_ratio).
  bool const build_on_left = GENERATE(false, true);
  CAPTURE(build_on_left);
  f.hash_join->mark_join_build_switch_ratio = build_on_left ? 0.1 : 0.0;

  // Group 1 has no NULL IN key, group 2 has one, group NULL is matched null-safely, group 3 is
  // empty.
  auto right =
    make_nullable_int32_batch(*space, {{1, 1, 2, 2, std::nullopt}, {10, 20, 10, std::nullopt, 30}});
  nullable_ints const left_g{1, 1, 1, 2, 2, 2, 3, 3, std::nullopt, std::nullopt, std::nullopt};
  nullable_ints const left_v{
    10, 99, std::nullopt, 10, 99, std::nullopt, 10, std::nullopt, 30, 99, std::nullopt};
  nullable_ints const left_id{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  auto left = make_nullable_int32_batch(*space, {left_g, left_v, left_id});

  std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left, right};
  auto outputs =
    f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
  auto view = sirius::get_cudf_table_view(
    *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  REQUIRE(view.num_columns() == 4);

  std::vector<std::optional<bool>> const expected{
    true,           // (1, 10) matches
    false,          // (1, 99): group 1 holds no NULL
    std::nullopt,   // (1, NULL): group 1 is not empty
    true,           // (2, 10) matches
    std::nullopt,   // (2, 99): group 2 holds a NULL
    std::nullopt,   // (2, NULL)
    false,          // (3, 10): group 3 is empty
    false,          // (3, NULL): an empty group, even for a NULL IN key
    true,           // (NULL, 30): NULL groups match
    false,          // (NULL, 99)
    std::nullopt};  // (NULL, NULL)
  REQUIRE(copy_marks_to_host(view.column(3)) == expected);
}

// Each NULL source is resolved on its own: a build with no NULL IN key needs only the empty-group
// test, a probe batch with no NULL IN key only the NULL-group test, and with neither every mark is
// definite.
TEST_CASE("sirius_physical_hash_join correlated MARK handles each NULL source alone",
          "[physical_hash_join][mark][nulls][correlated]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  auto f = create_correlated_mark_join();

  auto run = [&](std::shared_ptr<cucascade::data_batch> left,
                 std::shared_ptr<cucascade::data_batch> right) {
    std::vector<std::shared_ptr<cucascade::data_batch>> inputs{std::move(left), std::move(right)};
    auto outputs =
      f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
    auto view = sirius::get_cudf_table_view(
      *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
    auto mark = view.column(3);
    return std::pair{copy_marks_to_host(mark), mark.null_count()};
  };

  SECTION("only the probe side has a NULL IN key")
  {
    auto right = make_nullable_int32_batch(*space, {{1, 1}, {10, 20}});
    auto left  = make_nullable_int32_batch(
      *space, {{1, 1, 3, 1}, {10, std::nullopt, std::nullopt, 99}, {0, 1, 2, 3}});
    REQUIRE(run(left, right).first ==
            std::vector<std::optional<bool>>{true, std::nullopt, false, false});
  }

  SECTION("only the build side has a NULL IN key")
  {
    auto right = make_nullable_int32_batch(*space, {{1, 2}, {10, std::nullopt}});
    auto left  = make_nullable_int32_batch(*space, {{1, 1, 2, 3}, {10, 99, 99, 99}, {0, 1, 2, 3}});
    REQUIRE(run(left, right).first ==
            std::vector<std::optional<bool>>{true, false, std::nullopt, false});
  }

  SECTION("no NULL IN key on either side")
  {
    auto right = make_nullable_int32_batch(*space, {{1, std::nullopt}, {10, 30}});
    auto left =
      make_nullable_int32_batch(*space, {{1, 1, std::nullopt, 3}, {10, 99, 30, 10}, {0, 1, 2, 3}});
    auto const result = run(left, right);
    REQUIRE(result.second == 0);
    REQUIRE(result.first == std::vector<std::optional<bool>>{true, false, true, false});
  }

  SECTION("an empty build")
  {
    auto right = make_nullable_int32_batch(*space, {{}, {}});
    auto left  = make_nullable_int32_batch(*space, {{1, std::nullopt}, {10, std::nullopt}, {0, 1}});
    auto const result = run(left, right);
    REQUIRE(result.second == 0);
    REQUIRE(result.first == std::vector<std::optional<bool>>{false, false});
  }
}

// `l.v <> ANY (SELECT r.v FROM r WHERE r.g = l.g)`: the same per-group rule with an inequality IN
// key, which is the predicate of a mixed join hashed on the correlation key. The operator takes
// any comparison, though DuckDB plans the ordered ones as aggregates.
TEST_CASE("sirius_physical_hash_join correlated MARK applies an inequality ANY per group",
          "[physical_hash_join][mark][nulls][correlated]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  // Group 1 has no NULL IN key, group 2 has one, group NULL is matched null-safely, group 3 is
  // empty.
  auto right =
    make_nullable_int32_batch(*space, {{1, 1, 2, 2, std::nullopt}, {10, 20, 10, std::nullopt, 30}});
  nullable_ints const left_g{1, 1, 1, 2, 2, 2, 3, 3, std::nullopt, std::nullopt, std::nullopt};
  nullable_ints const left_v{
    15, 10, std::nullopt, 15, 10, std::nullopt, 15, std::nullopt, 40, 30, std::nullopt};
  nullable_ints const left_id{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  auto left = make_nullable_int32_batch(*space, {left_g, left_v, left_id});

  auto run = [&](duckdb::ExpressionType comparison) {
    auto f = create_correlated_mark_join(comparison);
    std::vector<std::shared_ptr<cucascade::data_batch>> inputs{left, right};
    auto outputs =
      f.hash_join->execute(pipelineable_operator_data(inputs), cudf::get_default_stream());
    auto view = sirius::get_cudf_table_view(
      *dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
    return copy_marks_to_host(view.column(3));
  };

  SECTION("greater than")
  {
    std::vector<std::optional<bool>> const expected{
      true,           // (1, 15) > 10
      false,          // (1, 10): no smaller IN key, and group 1 holds no NULL
      std::nullopt,   // (1, NULL): group 1 is not empty
      true,           // (2, 15) > 10
      std::nullopt,   // (2, 10): group 2 holds a NULL
      std::nullopt,   // (2, NULL)
      false,          // (3, 15): group 3 is empty
      false,          // (3, NULL): an empty group, even for a NULL IN key
      true,           // (NULL, 40) > 30
      false,          // (NULL, 30)
      std::nullopt};  // (NULL, NULL)
    REQUIRE(run(duckdb::ExpressionType::COMPARE_GREATERTHAN) == expected);
  }

  SECTION("not equal")
  {
    std::vector<std::optional<bool>> const expected{
      true,           // (1, 15) <> 10
      true,           // (1, 10) <> 20
      std::nullopt,   // (1, NULL)
      true,           // (2, 15) <> 10
      std::nullopt,   // (2, 10): equals the only non-NULL IN key, and group 2 holds a NULL
      std::nullopt,   // (2, NULL)
      false,          // (3, 15)
      false,          // (3, NULL)
      true,           // (NULL, 40) <> 30
      false,          // (NULL, 30): equals the only IN key of the NULL group
      std::nullopt};  // (NULL, NULL)
    REQUIRE(run(duckdb::ExpressionType::COMPARE_NOTEQUAL) == expected);
  }
}

// Partitioning on the correlation key alone keeps a group's rows, whatever their IN keys, in one
// partition.
TEST_CASE("sirius_physical_hash_join correlated MARK partitions on its correlation keys",
          "[physical_hash_join][mark][correlated][partition]")
{
  auto const in_comparison =
    GENERATE(duckdb::ExpressionType::COMPARE_EQUAL, duckdb::ExpressionType::COMPARE_GREATERTHAN);
  auto f           = create_correlated_mark_join(in_comparison);
  auto const& keys = f.hash_join->prepared_keys();
  REQUIRE(keys.size() == 1);
  REQUIRE(keys[0].left_index == 0);
  REQUIRE(keys[0].right_index == 0);
}

// BUILD_PROBE keeps one build per partition and streams probe batches against it. The filter over
// every group is built only by the first probe batch that holds a NULL IN key. Under per-thread
// tracking, as the engine runs, the slot's tables and that filter are leased, so no task is left
// charged for them.
TEST_CASE("sirius_physical_hash_join correlated MARK streams probe batches in BUILD_PROBE",
          "[physical_hash_join][mark][nulls][correlated][build_probe][held_gpu_state]")
{
  bool const per_thread_tracking = GENERATE(false, true);
  CAPTURE(per_thread_tracking);
  auto manager = sirius::test::operator_utils::initialize_memory_manager(
    1, {.per_stream_tracking = !per_thread_tracking});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream                = cudf::get_default_stream();
  bool const build_has_null_in_key = GENERATE(false, true);
  CAPTURE(build_has_null_in_key);

  correlated_mark_build_probe h;
  auto& f = h.f;

  // Groups 1 and 2; group 2 holds a NULL IN key in one variant.
  h.build_repo->add_data_batch(
    make_nullable_int32_batch(
      *space,
      {{1, 1, 2, 2},
       {10,
        20,
        10,
        build_has_null_in_key ? std::optional<int32_t>{} : std::optional<int32_t>{20}}}),
    0);
  // The first probe batch has no NULL IN key, the second has two.
  h.probe_repo->add_data_batch(
    make_nullable_int32_batch(*space, {{1, 2, 3}, {10, 99, 10}, {0, 1, 2}}), 0);
  h.probe_repo->add_data_batch(
    make_nullable_int32_batch(*space,
                              {{1, 3, 2}, {std::nullopt, std::nullopt, 10}, {100, 101, 102}}),
    0);
  h.build_pipeline->finished = true;
  h.probe_pipeline->finished = true;

  // One build-and-probe task, then one probe-only task; keyed by each batch's first id. Each runs
  // under a reservation attached to its thread, as a pipeline task does. Inputs stay alive past
  // the checks, so freeing them is not credited to a task.
  std::map<int32_t, std::vector<std::optional<bool>>> marks;
  std::vector<std::unique_ptr<operator_data>> inputs;
  for (auto hint = f.hash_join->get_next_task_hint();
       hint.has_value() && hint->hint == TaskCreationHint::READY;
       hint = f.hash_join->get_next_task_hint()) {
    inputs.push_back(f.hash_join->get_next_task_input_data());
    REQUIRE(inputs.back() != nullptr);
    REQUIRE(
      allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(1 << 20)));
    {
      auto output = f.hash_join->execute(*inputs.back(), stream);
      auto view   = sirius::get_cudf_table_view(
        *dynamic_cast<const pipelineable_operator_data&>(*output).get_data_batches()[0]);
      marks[copy_column_to_host<int32_t>(view.column(2)).front()] =
        copy_marks_to_host(view.column(3));
    }
    // With its output gone, a task holds nothing: what the slot keeps was leased.
    if (per_thread_tracking) { CHECK(allocator->get_allocated_bytes(stream) == 0); }
    allocator->reset_stream_reservation(stream);
  }
  REQUIRE(f.hash_join->is_build_probe_mode());
  REQUIRE(marks.size() == 2);

  // (1, 10) matches; (2, 99) misses a group that may hold a NULL; group 3 is empty.
  REQUIRE(marks[0] == std::vector<std::optional<bool>>{
                        true,
                        build_has_null_in_key ? std::optional<bool>{} : std::optional<bool>{false},
                        false});
  // (1, NULL) is NULL, (3, NULL) is FALSE because group 3 is empty, (2, 10) matches.
  REQUIRE(marks[100] == std::vector<std::optional<bool>>{std::nullopt, false, true});
}

// The lease for what a BUILD_PROBE slot keeps is sized before the build. A correlated MARK keeps
// one filter over the build's rows and, when rows hold a NULL IN key, a second over those rows with
// a copy of their group keys. The lease sizes the copy's fixed-width columns: without room for
// them it is refused, and the task builds once under its own reservation. A string column is not
// sized, so that build outgrows its lease and runs again under the task's reservation.
TEST_CASE("sirius_physical_hash_join correlated MARK leases what its BUILD_PROBE slot builds",
          "[physical_hash_join][mark][nulls][correlated][build_probe][held_gpu_state]")
{
  constexpr std::size_t rows        = std::size_t{1} << 16;
  constexpr std::size_t table_bytes = rows * sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;

  // COVERED: no NULL IN key, so one filter, which the lease covers.
  // REFUSED: a NULL IN key in every row and INT32 group keys: two filters and a copy of the keys
  //          that the lease sizes and the space has no room for.
  // OUTGROWN: the same with string group keys, whose copy the lease does not size.
  enum class lease { COVERED, REFUSED, OUTGROWN };
  auto const expected = GENERATE(lease::COVERED, lease::REFUSED, lease::OUTGROWN);
  CAPTURE(static_cast<int>(expected));
  bool const null_in_keys = expected != lease::COVERED;
  bool const string_keys  = expected == lease::OUTGROWN;
  // With a NULL IN key in every row, reservations may take the whole GPU, so what the lease has
  // no room for finds no capacity outside the task's reservation.
  auto manager = sirius::test::operator_utils::initialize_memory_manager(
    1, {.gpu_reservation_fraction = null_in_keys ? 1.0 : 0.75, .per_stream_tracking = false});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream = cudf::get_default_stream();

  correlated_mark_build_probe h(string_keys ? duckdb::LogicalType::VARCHAR
                                            : duckdb::LogicalType::INTEGER);
  // One group per build row; the probe's last group is not in the build.
  nullable_ints groups(rows);
  std::vector<std::string> group_names(rows);
  nullable_ints in_keys(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    groups[i]      = static_cast<int32_t>(i);
    group_names[i] = std::to_string(i);
    if (!null_in_keys) { in_keys[i] = static_cast<int32_t>(i); }
  }
  if (string_keys) {
    h.build_repo->add_data_batch(
      concatenate_batches_horizontal(
        {make_string_batch(*space, group_names), make_nullable_int32_batch(*space, {in_keys})},
        *space),
      0);
    h.probe_repo->add_data_batch(
      concatenate_batches_horizontal({make_string_batch(*space, {"1", "2", "-1"}),
                                      make_nullable_int32_batch(*space, {{1, 99, 1}, {0, 1, 2}})},
                                     *space),
      0);
  } else {
    h.build_repo->add_data_batch(make_nullable_int32_batch(*space, {groups, in_keys}), 0);
    h.probe_repo->add_data_batch(
      make_nullable_int32_batch(*space, {{1, 2, -1}, {1, 99, 1}, {0, 1, 2}}), 0);
  }
  h.build_pipeline->finished = true;
  h.probe_pipeline->finished = true;

  // The task runs as a pipeline task does, under a reservation attached to its thread. It takes
  // all the space can still reserve but room for the lease: a table for each filter the slot
  // keeps, and a sixteenth of a table to spare.
  auto const filters    = null_in_keys ? std::size_t{2} : std::size_t{1};
  auto const lease_room = filters * table_bytes + table_bytes / 16;
  auto const reservable = space->get_max_memory() - allocator->get_total_allocated_bytes();
  REQUIRE(reservable > lease_room);
  REQUIRE(allocator->attach_reservation_to_tracker(
    stream, space->make_reservation_or_null(reservable - lease_room)));
  auto const total_before = allocator->get_total_allocated_bytes();

  auto const hint = h.f.hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);
  // The input stays alive past the checks, so freeing it is not credited to the task.
  auto const input = h.f.hash_join->get_next_task_input_data();
  REQUIRE(input != nullptr);
  std::vector<std::optional<bool>> marks;
  {
    auto output = h.f.hash_join->execute(*input, stream);
    auto view   = sirius::get_cudf_table_view(
      *dynamic_cast<const pipelineable_operator_data&>(*output).get_data_batches()[0]);
    marks = copy_marks_to_host(view.column(3));
  }
  REQUIRE(h.f.hash_join->is_build_probe_mode());

  // The task's allocations come out of its reservation, so only a granted lease raises the total.
  auto const peak = allocator->get_peak_total_allocated_bytes();
  if (expected == lease::REFUSED) {
    CHECK(peak < total_before + table_bytes);
  } else {
    CHECK(peak >= total_before + filters * table_bytes);
  }
  // What the task still holds once its output is gone.
  auto const held_by_task = allocator->get_allocated_bytes(stream);
  if (null_in_keys) {
    // The build ran under the task's reservation, which is charged: at once when the lease was
    // refused, a second time when the build outgrew it.
    CHECK(held_by_task >= filters * table_bytes);
    // Every group in the build holds a NULL IN key.
    CHECK(marks == std::vector<std::optional<bool>>{std::nullopt, std::nullopt, false});
  } else {
    CHECK(held_by_task == 0);
    // (1, 1) matches; (2, 99) misses a group without a NULL.
    CHECK(marks == std::vector<std::optional<bool>>{true, false, false});
  }
  allocator->reset_stream_reservation(stream);
}

// What a correlated MARK's BUILD_PROBE slot keeps comes from the allocator of the build's space,
// where its leases are, whatever device resource is current: the two filters the build task makes,
// and the filter over every group that the first probe batch with a NULL IN key makes.
TEST_CASE(
  "sirius_physical_hash_join correlated MARK keeps its BUILD_PROBE state in the build's space",
  "[physical_hash_join][mark][nulls][correlated][build_probe][held_gpu_state]")
{
  constexpr std::size_t rows        = std::size_t{1} << 16;
  constexpr std::size_t table_bytes = rows * sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;

  auto manager =
    sirius::test::operator_utils::initialize_memory_manager(1, {.per_stream_tracking = false});
  auto* space = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto* allocator = space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  auto const stream = cudf::get_default_stream();
  sirius::test::ambient_device_resource ambient;

  correlated_mark_build_probe h;
  // One group per build row; every other row holds a NULL IN key.
  nullable_ints groups(rows);
  nullable_ints in_keys(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    groups[i] = static_cast<int32_t>(i);
    if (i % 2 == 0) { in_keys[i] = static_cast<int32_t>(i); }
  }
  h.build_repo->add_data_batch(make_nullable_int32_batch(*space, {groups, in_keys}), 0);
  // The second probe batch holds a NULL IN key.
  h.probe_repo->add_data_batch(
    make_nullable_int32_batch(*space, {{1, 2, -1}, {1, 2, 1}, {0, 1, 2}}), 0);
  h.probe_repo->add_data_batch(
    make_nullable_int32_batch(*space, {{2, -1}, {std::nullopt, std::nullopt}, {100, 101}}), 0);
  h.build_pipeline->finished = true;
  h.probe_pipeline->finished = true;
  ambient.install();

  // One build-and-probe task, then one probe-only task, each under a reservation attached to its
  // thread as a pipeline task's is. Inputs stay alive past the checks.
  auto const before = allocator->get_total_allocated_bytes();
  std::vector<std::unique_ptr<operator_data>> inputs;
  for (auto hint = h.f.hash_join->get_next_task_hint();
       hint.has_value() && hint->hint == TaskCreationHint::READY;
       hint = h.f.hash_join->get_next_task_hint()) {
    inputs.push_back(h.f.hash_join->get_next_task_input_data());
    REQUIRE(inputs.back() != nullptr);
    REQUIRE(
      allocator->attach_reservation_to_tracker(stream, space->make_reservation_or_null(16 << 20)));
    REQUIRE(h.f.hash_join->execute(*inputs.back(), stream) != nullptr);
    allocator->reset_stream_reservation(stream);
  }
  REQUIRE(inputs.size() == 2);

  // The filter over the build's rows and the one over every group are counted in the space, and
  // nothing the slot keeps is with the current resource but cuDF's column descriptors.
  CHECK(allocator->get_total_allocated_bytes() - before >= 2 * table_bytes);
  CHECK(ambient.allocated_bytes() < 1024);
}

TEST_CASE("sirius_physical_nested_loop_join SEMI and ANTI honor the left projection map",
          "[physical_nested_loop_join][projection][semi][anti]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  SECTION("SEMI normal path projects only selected left columns")
  {
    auto left  = make_three_int32_batch(*space, {1, 2, 3}, {10, 20, 30}, {100, 200, 300});
    auto right = make_numeric_batch<int32_t>(*space, {2}, cudf::type_id::INT32);

    auto f = create_projected_nlj(duckdb::JoinType::SEMI, duckdb::ExpressionType::COMPARE_EQUAL);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    REQUIRE(out_view.num_columns() == 1);
    REQUIRE(out_view.num_rows() == 1);
    REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == std::vector<int32_t>{20});
  }

  SECTION("ANTI normal path projects only selected left columns")
  {
    auto left  = make_three_int32_batch(*space, {1, 2, 3}, {10, 20, 30}, {100, 200, 300});
    auto right = make_numeric_batch<int32_t>(*space, {2}, cudf::type_id::INT32);

    auto f = create_projected_nlj(duckdb::JoinType::ANTI, duckdb::ExpressionType::COMPARE_EQUAL);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    REQUIRE(out_view.num_columns() == 1);
    REQUIRE(out_view.num_rows() == 2);
    REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == std::vector<int32_t>{10, 30});
  }

  SECTION("SEMI empty-side arm keeps the projected schema")
  {
    auto left  = make_three_int32_batch(*space, {1, 2, 3}, {10, 20, 30}, {100, 200, 300});
    auto right = make_numeric_batch<int32_t>(*space, {}, cudf::type_id::INT32);

    auto f = create_projected_nlj(duckdb::JoinType::SEMI, duckdb::ExpressionType::COMPARE_EQUAL);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    REQUIRE(out_view.num_columns() == 1);
    REQUIRE(out_view.num_rows() == 0);
  }

  SECTION("ANTI empty-side arm projects all preserved left rows")
  {
    auto left  = make_three_int32_batch(*space, {1, 2, 3}, {10, 20, 30}, {100, 200, 300});
    auto right = make_numeric_batch<int32_t>(*space, {}, cudf::type_id::INT32);

    auto f = create_projected_nlj(duckdb::JoinType::ANTI, duckdb::ExpressionType::COMPARE_EQUAL);
    auto result   = execute_projected_nlj(*f.nlj, left, right);
    auto out_view = result.view;

    REQUIRE(out_view.num_columns() == 1);
    REQUIRE(out_view.num_rows() == 3);
    REQUIRE(copy_column_to_host<int32_t>(out_view.column(0)) == std::vector<int32_t>{10, 20, 30});
  }
}

TEST_CASE("sirius_physical_nested_loop_join RIGHT keeps asymmetric predicate sides",
          "[physical_nested_loop_join][projection][right]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);

  auto left  = make_three_int32_batch(*space, {1, 1, 5}, {10, 11, 50}, {100, 101, 500});
  auto right = make_numeric_batch_with_nulls<int32_t>(
    *space, {0, 3, 0}, {true, true, false}, cudf::type_id::INT32);
  auto f = create_projected_nlj(duckdb::JoinType::RIGHT, duckdb::ExpressionType::COMPARE_LESSTHAN);
  // Preserve the asymmetric comparison through nested semantic conversion.
  auto const native_operands = GENERATE(false, true);
  if (native_operands) {
    auto const integer = sirius::logical_type::make(sirius::type_id::INTEGER);
    auto const bigint  = sirius::logical_type::make(sirius::type_id::BIGINT);
    auto const real    = sirius::logical_type::make(sirius::type_id::DOUBLE);
    auto operand       = [&] {
      return std::make_unique<sirius::ast::node>(sirius::ast::cast{
        std::make_unique<sirius::ast::node>(sirius::ast::cast{
          std::make_unique<sirius::ast::node>(sirius::ast::reference{0, integer}), bigint}),
        real});
    };
    f.nlj->conditions[0].left  = operand();
    f.nlj->conditions[0].right = operand();
  }
  auto result = execute_projected_nlj(*f.nlj, left, right);
  REQUIRE(result.view.num_columns() == 2);
  REQUIRE(result.view.num_rows() == 4);
  auto payload       = copy_column_to_host<int32_t>(result.view.column(0));
  auto keys          = copy_column_to_host<int32_t>(result.view.column(1));
  auto payload_valid = copy_validity_to_host(result.view.column(0));
  auto keys_valid    = copy_validity_to_host(result.view.column(1));
  std::vector<int32_t> matched_payload;
  size_t unmatched_zero = 0;
  size_t unmatched_null = 0;
  for (size_t i = 0; i < payload.size(); ++i) {
    if (payload_valid[i]) {
      REQUIRE(keys_valid[i]);
      REQUIRE(keys[i] == 3);
      matched_payload.push_back(payload[i]);
    } else if (keys_valid[i]) {
      REQUIRE(keys[i] == 0);
      ++unmatched_zero;
    } else {
      ++unmatched_null;
    }
  }
  std::sort(matched_payload.begin(), matched_payload.end());
  REQUIRE(matched_payload == std::vector<int32_t>{10, 11});
  REQUIRE(unmatched_zero == 1);
  REQUIRE(unmatched_null == 1);
}

TEST_CASE("native mixed join admission keeps reference overlap local to each side",
          "[physical_hash_join][native_join_analysis]")
{
  auto const type = sirius::logical_type::make(sirius::type_id::INTEGER);
  auto ref        = [&](uint32_t index) {
    return std::make_unique<sirius::ast::node>(sirius::ast::reference{index, type});
  };
  auto const left_overlap  = GENERATE(false, true);
  auto const right_overlap = GENERATE(false, true);
  duckdb::vector<sirius::join_condition> conditions;
  conditions.push_back({ref(0), ref(1), sirius::comparison_type::equal});
  // Wrap the residual references in casts: collection must reach their children and must
  // retain each side's original index space, even when the opposite side uses that index.
  conditions.push_back(
    {std::make_unique<sirius::ast::node>(sirius::ast::cast{ref(left_overlap ? 0 : 1), type}),
     std::make_unique<sirius::ast::node>(sirius::ast::cast{ref(right_overlap ? 1 : 0), type}),
     sirius::comparison_type::lt});
  CHECK(sirius_physical_hash_join::are_conditions_supported(conditions, JoinType::INNER) ==
        !(left_overlap || right_overlap));
}

TEST_CASE("native nested-loop support retains nested type and join type gates",
          "[native_join_analysis]")
{
  auto const id   = GENERATE(sirius::type_id::INTEGER,
                           sirius::type_id::STRUCT,
                           sirius::type_id::LIST,
                           sirius::type_id::ARRAY);
  auto const type = sirius::logical_type::make(id);
  duckdb::vector<sirius::join_condition> conditions;
  conditions.push_back({std::make_unique<sirius::ast::node>(sirius::ast::reference{0, type}),
                        std::make_unique<sirius::ast::node>(sirius::ast::reference{0, type}),
                        sirius::comparison_type::lt});
  CHECK(sirius_physical_nested_loop_join::is_supported(conditions, JoinType::INNER) ==
        (id == sirius::type_id::INTEGER));
  CHECK(sirius_physical_nested_loop_join::is_supported(conditions, JoinType::MARK));
  if (id == sirius::type_id::INTEGER) {
    CHECK(sirius_physical_nested_loop_join::is_supported(conditions, JoinType::SEMI));
    CHECK(sirius_physical_nested_loop_join::is_supported(conditions, JoinType::ANTI));
    conditions.push_back({std::make_unique<sirius::ast::node>(sirius::ast::reference{1, type}),
                          std::make_unique<sirius::ast::node>(sirius::ast::reference{1, type}),
                          sirius::comparison_type::gt});
    CHECK_FALSE(sirius_physical_nested_loop_join::is_supported(conditions, JoinType::SEMI));
    CHECK_FALSE(sirius_physical_nested_loop_join::is_supported(conditions, JoinType::ANTI));
  }
}

TEST_CASE("native nested-loop operands restore carriers and retain distinct conversions",
          "[physical_nested_loop_join][native_join_operands]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  auto left = make_numeric_batch_with_nulls<int16_t>(
    *space, {1, 5, 0}, {true, true, false}, cudf::type_id::INT16);
  auto right =
    make_numeric_batch_with_nulls<int32_t>(*space, {3, 0}, {true, false}, cudf::type_id::INT32);
  auto f = create_projected_nlj(JoinType::INNER, ExpressionType::COMPARE_LESSTHAN);
  // Output just the key; the physical input remains a narrowed INT16 carrier.
  f.nlj->left_output_col_idxs = {0};
  auto const integer          = sirius::logical_type::make(sirius::type_id::INTEGER);
  auto const bigint           = sirius::logical_type::make(sirius::type_id::BIGINT);
  auto const real             = sirius::logical_type::make(sirius::type_id::DOUBLE);
  auto ref                    = [&] {
    return std::make_unique<sirius::ast::node>(sirius::ast::reference{0, integer});
  };
  auto const restore        = GENERATE(false, true);
  f.nlj->conditions[0].left = restore
                                ? std::make_unique<sirius::ast::node>(sirius::ast::cast{
                                    ref(), integer, false, sirius::ast::cast_kind::carrier_restore})
                                : ref();
  // Repeated equivalent operands and a different nested conversion have separate slots.
  f.nlj->conditions.push_back({ref(), ref(), sirius::comparison_type::lt});
  f.nlj->conditions.push_back(
    {std::make_unique<sirius::ast::node>(sirius::ast::cast{
       std::make_unique<sirius::ast::node>(sirius::ast::cast{ref(), bigint}), real}),
     std::make_unique<sirius::ast::node>(sirius::ast::cast{ref(), real}),
     sirius::comparison_type::lt});
  auto result = execute_projected_nlj(*f.nlj, left, right);
  REQUIRE(result.view.num_columns() == 2);
  REQUIRE(result.view.num_rows() == 1);
  CHECK(copy_column_to_host<int16_t>(result.view.column(0)) == std::vector<int16_t>{1});
  CHECK(copy_column_to_host<int32_t>(result.view.column(1)) == std::vector<int32_t>{3});
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "native nested-loop converted operands match CPU execution",
                 "[integration][gpu_execution][native_join_operands]")
{
  run_ok("SET gpu_execution = false");
  run_ok("CREATE TABLE nlj_left (k INTEGER, v INTEGER)");
  run_ok("CREATE TABLE nlj_right (k INTEGER)");
  run_ok("INSERT INTO nlj_left VALUES (1, 10), (1, 11), (5, 50), (NULL, 99)");
  run_ok("INSERT INTO nlj_right VALUES (0), (3), (NULL)");
  run_ok("CHECKPOINT");
  compare_gpu_vs_cpu(
    "SELECT l.v, r.k FROM nlj_left l RIGHT JOIN nlj_right r "
    "ON CAST(CAST(l.k AS BIGINT) AS DOUBLE) < CAST(r.k AS DOUBLE)");
  compare_gpu_vs_cpu(
    "SELECT l.v, r.k FROM nlj_left l JOIN nlj_right r "
    "ON CAST(l.k AS DOUBLE) < CAST(r.k AS DOUBLE) "
    "AND CAST(l.k AS DOUBLE) < CAST(r.k AS DOUBLE) "
    "AND COALESCE(CAST(l.v AS BIGINT), 100) > COALESCE(CAST(r.k AS BIGINT), -100)");
}

TEST_CASE("native nested-loop semantic timestamp casts retain checked overflow",
          "[physical_nested_loop_join][native_join_operands][timestamp_bounds]")
{
  auto* space = get_shared_mem_space();
  REQUIRE(space);
  auto make_timestamps = [&](int64_t tick, cudf::type_id type) {
    auto mr     = get_resource_ref(*space);
    auto stream = default_stream();
    auto col    = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT64}, 1, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(
              col->mutable_view().data<int64_t>(), &tick, sizeof(tick), cudaMemcpyHostToDevice) ==
            cudaSuccess);
    auto view = cudf::bit_cast(col->view(), cudf::data_type{type});
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::make_unique<cudf::column>(view, stream, mr));
    return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                   *space,
                                   stream,
                                   sirius::telemetry::batch_telemetry_info{});
  };
  auto left          = make_timestamps(std::numeric_limits<int64_t>::max() / 1000000 + 1,
                              cudf::type_id::TIMESTAMP_SECONDS);
  auto right         = make_timestamps(0, cudf::type_id::TIMESTAMP_MICROSECONDS);
  auto f             = create_projected_nlj(JoinType::INNER, ExpressionType::COMPARE_LESSTHAN);
  auto const seconds = sirius::logical_type::make(sirius::type_id::TIMESTAMP_SEC);
  auto const micros  = sirius::logical_type::make(sirius::type_id::TIMESTAMP);
  f.nlj->conditions[0].left = std::make_unique<sirius::ast::node>(sirius::ast::cast{
    std::make_unique<sirius::ast::node>(sirius::ast::reference{0, seconds}), micros});
  f.nlj->conditions[0].right =
    std::make_unique<sirius::ast::node>(sirius::ast::reference{0, micros});
  REQUIRE_THROWS_AS(execute_projected_nlj(*f.nlj, left, right), sirius::invalid_input_exception);
}

TEST_CASE("Nested-loop floating comparisons follow DuckDB NaN and NULL semantics",
          "[physical_mark_join][nan_comparison]")
{
  auto& space           = *get_shared_mem_space();
  auto single_precision = GENERATE(false, true);
  auto comparison       = GENERATE(ExpressionType::COMPARE_EQUAL,
                             ExpressionType::COMPARE_NOTEQUAL,
                             ExpressionType::COMPARE_GREATERTHAN,
                             ExpressionType::COMPARE_GREATERTHANOREQUALTO,
                             ExpressionType::COMPARE_LESSTHAN,
                             ExpressionType::COMPARE_LESSTHANOREQUALTO,
                             ExpressionType::COMPARE_DISTINCT_FROM,
                             ExpressionType::COMPARE_NOT_DISTINCT_FROM);
  auto join_type        = GENERATE(JoinType::INNER,
                            JoinType::LEFT,
                            JoinType::RIGHT,
                            JoinType::OUTER,
                            JoinType::SEMI,
                            JoinType::ANTI,
                            JoinType::MARK);
  CAPTURE(single_precision, comparison, join_type);
  double const inf = std::numeric_limits<double>::infinity();
  std::vector<double> domain{-inf, -1, 0, inf, std::numeric_limits<double>::quiet_NaN(), 0};
  std::vector<bool> valid{true, true, true, true, true, false};
  std::vector<int32_t> ids{0, 1, 2, 3, 4, 5};
  auto make_input = [&] {
    auto keys =
      single_precision
        ? make_numeric_batch_with_nulls<float>(
            space, std::vector<float>(domain.begin(), domain.end()), valid, cudf::type_id::FLOAT32)
        : make_numeric_batch_with_nulls<double>(space, domain, valid, cudf::type_id::FLOAT64);
    auto payload = make_numeric_batch<int32_t>(space, ids, cudf::type_id::INT32);
    return concatenate_batches_horizontal({keys, payload}, space);
  };
  auto const type = single_precision ? LogicalType::FLOAT : LogicalType::DOUBLE;
  auto child      = [&] {
    return duckdb::make_uniq<test_physical_operator>(
      SiriusPhysicalOperatorType::PROJECTION,
      sirius::from_duckdb_vec(duckdb::vector<LogicalType>{type, LogicalType::INTEGER}),
      domain.size());
  };
  LogicalComparisonJoin logical(join_type);
  logical.types = {LogicalType::INTEGER};
  if (join_type == JoinType::MARK)
    logical.types.push_back(LogicalType::BOOLEAN);
  else if (join_type != JoinType::SEMI && join_type != JoinType::ANTI)
    logical.types.push_back(LogicalType::INTEGER);
  duckdb::vector<JoinCondition> conditions;
  conditions.emplace_back(duckdb::make_uniq<BoundReferenceExpression>(type, 0),
                          duckdb::make_uniq<BoundReferenceExpression>(type, 0),
                          comparison);
  sirius_physical_nested_loop_join join(logical,
                                        child(),
                                        child(),
                                        sirius::wrap_join_conditions(std::move(conditions)),
                                        join_type,
                                        domain.size(),
                                        duckdb::vector<std::size_t>{1},
                                        duckdb::vector<std::size_t>{1});

  // Use DuckDB's own floating comparison operators as the oracle. NULL produces UNKNOWN
  // except for the two null-safe comparisons; NaN remains a valid floating value.
  auto matches = [&](size_t i, size_t j) -> std::optional<bool> {
    bool const eq      = Equals::Operation(domain[i], domain[j]);
    bool const null_eq = (!valid[i] || !valid[j]) ? valid[i] == valid[j] : eq;
    if (comparison == ExpressionType::COMPARE_NOT_DISTINCT_FROM) return null_eq;
    if (comparison == ExpressionType::COMPARE_DISTINCT_FROM) return !null_eq;
    if (!valid[i] || !valid[j]) return std::nullopt;
    switch (comparison) {
      case ExpressionType::COMPARE_EQUAL: return eq;
      case ExpressionType::COMPARE_NOTEQUAL: return !eq;
      case ExpressionType::COMPARE_GREATERTHAN: return GreaterThan::Operation(domain[i], domain[j]);
      case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
        return GreaterThanEquals::Operation(domain[i], domain[j]);
      case ExpressionType::COMPARE_LESSTHAN: return LessThan::Operation(domain[i], domain[j]);
      case ExpressionType::COMPARE_LESSTHANOREQUALTO:
        return LessThanEquals::Operation(domain[i], domain[j]);
      default: FAIL("Unexpected comparison"); return false;
    }
  };
  // Compare projected row identities, so an incorrect match cannot hide behind an equal row count.
  // -1 denotes NULL or the absent second column of a semi/anti join.
  std::vector<std::pair<int32_t, int32_t>> expected;
  std::vector<bool> right_matched(domain.size(), false);
  for (size_t i = 0; i < domain.size(); ++i) {
    bool matched = false, unknown = false;
    for (size_t j = 0; j < domain.size(); ++j) {
      auto match = matches(i, j);
      unknown |= !match.has_value();
      if (!match.value_or(false)) continue;
      matched          = true;
      right_matched[j] = true;
      if (join_type != JoinType::SEMI && join_type != JoinType::ANTI && join_type != JoinType::MARK)
        expected.emplace_back(ids[i], ids[j]);
    }
    if (join_type == JoinType::MARK)
      expected.emplace_back(ids[i], matched ? 1 : unknown ? -1 : 0);
    else if ((join_type == JoinType::SEMI && matched) ||
             (join_type == JoinType::ANTI && !matched) ||
             ((join_type == JoinType::LEFT || join_type == JoinType::OUTER) && !matched))
      expected.emplace_back(ids[i], -1);
  }
  if (join_type == JoinType::RIGHT || join_type == JoinType::OUTER)
    for (size_t j = 0; j < domain.size(); ++j)
      if (!right_matched[j]) expected.emplace_back(-1, ids[j]);

  auto result = execute_projected_nlj(join, make_input(), make_input());
  REQUIRE(result.view.num_columns() == logical.types.size());
  auto left_ids   = copy_column_to_host<int32_t>(result.view.column(0));
  auto left_valid = copy_validity_to_host(result.view.column(0));
  std::vector<std::pair<int32_t, int32_t>> actual;
  std::vector<int32_t> right_ids(left_ids.size(), -1);
  if (result.view.num_columns() == 2) {
    auto col         = result.view.column(1);
    auto right_valid = copy_validity_to_host(col);
    if (join_type == JoinType::MARK) {
      auto marks = copy_column_to_host<bool>(col);
      for (size_t i = 0; i < marks.size(); ++i)
        right_ids[i] = right_valid[i] ? int32_t(marks[i]) : -1;
    } else {
      right_ids = copy_column_to_host<int32_t>(col);
      for (size_t i = 0; i < right_ids.size(); ++i)
        if (!right_valid[i]) right_ids[i] = -1;
    }
  }
  for (size_t i = 0; i < left_ids.size(); ++i)
    actual.emplace_back(left_valid[i] ? left_ids[i] : -1, right_ids[i]);
  std::sort(actual.begin(), actual.end());
  std::sort(expected.begin(), expected.end());
  REQUIRE(actual == expected);
}
