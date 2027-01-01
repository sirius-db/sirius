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

#pragma once

#include "cudf/aggregation.hpp"
#include "cudf/types.hpp"
#include "duckdb/execution/operator/aggregate/distinct_aggregate_data.hpp"
#include "duckdb/execution/operator/aggregate/grouped_aggregate_data.hpp"
#include "duckdb/execution/operator/aggregate/physical_hash_aggregate.hpp"
#include "duckdb/execution/physical_operator.hpp"
#include "duckdb/execution/radix_partitioned_hashtable.hpp"
#include "duckdb/parser/group_by_node.hpp"
#include "duckdb/storage/data_table.hpp"
#include "expression/ast/node.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/partition/partition_sizing.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"

#include <memory>
#include <numeric>
#include <variant>

namespace sirius {
namespace planner {
class sirius_physical_plan_generator;
}  // namespace planner
namespace op {

class sirius_physical_grouped_aggregate_merge : public sirius_physical_partition_consumer_operator {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  static constexpr const SiriusPhysicalOperatorType TYPE =
    SiriusPhysicalOperatorType::MERGE_GROUP_BY;

 public:
  sirius_physical_grouped_aggregate_merge(
    sirius_physical_grouped_aggregate* grouped_aggregate,
    uint64_t hash_partition_bytes = config::DEFAULT_HASH_PARTITION_BYTES);

  sirius_physical_grouped_aggregate_merge(
    duckdb::vector<sirius::logical_type> types,
    std::vector<int> group_idx,
    std::vector<cudf::aggregation::Kind> cudf_aggregates,
    std::vector<int> cudf_aggregate_idx,
    std::vector<std::vector<int>> cudf_aggregate_struct_col_indices,
    std::vector<aggregate_slot> aggregate_slots,
    bool has_avg,
    bool has_count_distinct,
    std::size_t estimated_cardinality);

  sirius_physical_grouped_aggregate_merge(
    duckdb::vector<sirius::logical_type> types,
    duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
    duckdb::vector<std::unique_ptr<sirius::ast::node>> groups,
    std::size_t estimated_cardinality);

  sirius_physical_grouped_aggregate_merge(
    duckdb::vector<sirius::logical_type> types,
    duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
    duckdb::vector<std::unique_ptr<sirius::ast::node>> groups,
    duckdb::vector<duckdb::GroupingSet> grouping_sets,
    duckdb::vector<duckdb::unsafe_vector<std::size_t>> grouping_functions,
    std::size_t estimated_cardinality);

  duckdb::vector<duckdb::GroupingSet> grouping_sets;

  // Grouped aggregatge definitions for cudf compute
  std::vector<int> group_idx;
  std::vector<cudf::aggregation::Kind> cudf_aggregates;
  std::vector<int> cudf_aggregate_idx;
  std::vector<std::vector<int>> cudf_aggregate_struct_col_indices;

  // AVG, COUNT DISTINCT and FIRST slot metadata
  std::vector<aggregate_slot> aggregate_slots;
  bool has_avg            = false;
  bool has_count_distinct = false;

  /// Parallel to cudf_aggregates: true for the SUM of a wide integer SUM or AVG.
  /// Derived from aggregate_slots (wide_integer_sum_mask).
  std::vector<bool> cudf_aggregate_is_wide_integer_sum;

  /// Number of group columns after the `group_idx` keys: the set id and GROUPING() columns of
  /// an aggregate over several grouping sets, see
  /// `sirius_physical_grouped_aggregate::has_grouping_sets()`.
  std::size_t num_grouping_set_columns = 0;

  std::size_t current_partition_index = 0;

 public:
  /// Number of leading input and output columns that the merge groups by.
  [[nodiscard]] std::size_t num_output_group_columns() const noexcept
  {
    return group_idx.size() + num_grouping_set_columns;
  }

  std::vector<int> get_output_grouping_indices() const
  {
    std::vector<int> indices(num_output_group_columns());
    std::iota(indices.begin(), indices.end(), 0);
    return indices;
  }

  //! Whether the partial batch already has the final output's slot order and types.
  [[nodiscard]] bool partials_are_output() const noexcept
  {
    return partial_layout().matches_output(aggregate_slots);
  }

  [[nodiscard]] bool has_first() const { return has_slot<first_slot>(aggregate_slots); }

  [[nodiscard]] grouped_aggregate_layout partial_layout() const
  {
    return {num_output_group_columns(), cudf_aggregates.size(), aggregate_slots};
  }

  // Source interface
  bool is_source() const override { return true; }

  // Sink interface
  bool is_sink() const override { return true; }

  //! Whether this merge joins its downstream pipeline.
  [[nodiscard]] bool fuse_into_parent() const noexcept { return _fuse_into_parent; }

  void build_pipelines(pipeline::sirius_pipeline& current,
                       pipeline::sirius_meta_pipeline& meta_pipeline) override;

  std::unique_ptr<operator_data> get_next_task_input_data() override;

  //! Decide the partition count for the upstream PARTITION operator that feeds this merge
  partition_strategy get_partition_strategy(const partition_sizing_input& in);

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

  /**
   * @brief Merges at least two batches of partials into one, in the partials' own layout.
   *
   * The result holds one row per group and can be merged again.
   *
   * @throws If a 128-bit partial sum could pass its range
   */
  [[nodiscard]] std::shared_ptr<::cucascade::data_batch> merge_partials(
    std::vector<::cucascade::read_only_data_batch> const& batches, ::cuda::stream_ref stream);

  /// Whether PARTITION may merge this aggregate's partials before all of them have arrived. Not for
  /// COUNT(DISTINCT) sets or FIRST rows, nor for a single key, whose merge can use sorted input.
  [[nodiscard]] bool supports_early_merge() const
  {
    return num_output_group_columns() > 1 && !has_count_distinct && !has_first();
  }

 private:
  /// The largest number of partials of one key in a batch from PARTITION; 0 when unknown.
  [[nodiscard]] std::size_t max_partials_per_key() const;

  /// Consumer-owned sizing target; batch-only receivers have no sizing configuration.
  uint64_t _hash_partition_bytes = config::DEFAULT_HASH_PARTITION_BYTES;

  friend class sirius::planner::sirius_physical_plan_generator;
  void set_fuse_into_parent(bool fuse) noexcept { _fuse_into_parent = fuse; }

  bool _fuse_into_parent = false;
};

}  // namespace op
}  // namespace sirius
