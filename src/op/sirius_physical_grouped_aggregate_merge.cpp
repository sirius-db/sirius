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
#include "op/sirius_physical_grouped_aggregate_merge.hpp"

#include "cucascade/utils/overloaded.hpp"
#include "data/data_batch_utils.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/aggregate/average.hpp"
#include "op/aggregate/stddev.hpp"
#include "op/merge/gpu_merge_impl.hpp"
#include "op/sirius_physical_partition.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <limits>
#include <variant>

namespace sirius {
namespace op {

namespace {

// Target average rows per partition, leaving headroom below cuDF's 2^31 row limit.
// Hash skew can still put an individual partition over the limit.
constexpr uint64_t GROUPED_MERGE_TARGET_ROWS_PER_PARTITION = uint64_t{1} << 30;

// max(1, ceil(total_rows / target)), saturating at INT_MAX.
constexpr int grouped_merge_min_partitions_for_rows(uint64_t total_rows)
{
  uint64_t const parts = total_rows / GROUPED_MERGE_TARGET_ROWS_PER_PARTITION +
                         (total_rows % GROUPED_MERGE_TARGET_ROWS_PER_PARTITION != 0 ? 1 : 0);
  uint64_t const clamped = std::max<uint64_t>(
    1, std::min<uint64_t>(parts, static_cast<uint64_t>(std::numeric_limits<int>::max())));
  return static_cast<int>(clamped);
}

}  // namespace

// Helpers create_group_chunk_types / copy_expressions were used by the original grouping-sets
// initialization path (now dead) and by the merge clone-from-parent ctor (which now takes pre-
// converted cuDF definitions instead of DuckDB expressions). Both helpers have no remaining
// callers in Super Sirius and have been removed.

// Helper to convert vector<vector<idx_t>> to vector<unsafe_vector<idx_t>>
[[maybe_unused]] static duckdb::vector<duckdb::unsafe_vector<std::size_t>>
convert_grouping_functions(const duckdb::vector<duckdb::vector<std::size_t>>& src)
{
  duckdb::vector<duckdb::unsafe_vector<std::size_t>> result;
  result.reserve(src.size());
  for (const auto& inner : src) {
    duckdb::unsafe_vector<std::size_t> converted;
    for (auto val : inner) {
      converted.push_back(val);
    }
    result.push_back(std::move(converted));
  }
  return result;
}

void sirius_physical_grouped_aggregate_merge::build_pipelines(
  pipeline::sirius_pipeline& current, pipeline::sirius_meta_pipeline& meta_pipeline)
{
  // The child sink still creates the upstream pipeline boundary.
  if (fuse_into_parent()) {
    D_ASSERT(children.size() == 1);
    meta_pipeline.get_state().add_pipeline_operator(current, *this);
    children[0]->build_pipelines(current, meta_pipeline);
    return;
  }
  sirius_physical_operator::build_pipelines(current, meta_pipeline);
}

sirius_physical_grouped_aggregate_merge::sirius_physical_grouped_aggregate_merge(
  sirius_physical_grouped_aggregate* grouped_aggregate, uint64_t hash_partition_bytes)
  : sirius_physical_grouped_aggregate_merge(grouped_aggregate->types,
                                            grouped_aggregate->group_idx,
                                            grouped_aggregate->cudf_aggregates,
                                            grouped_aggregate->cudf_aggregate_idx,
                                            grouped_aggregate->cudf_aggregate_struct_col_indices,
                                            grouped_aggregate->aggregate_slots,
                                            grouped_aggregate->has_avg,
                                            grouped_aggregate->has_count_distinct,
                                            grouped_aggregate->estimated_cardinality)
{
  _hash_partition_bytes = hash_partition_bytes;
  num_grouping_set_columns =
    grouped_aggregate->num_output_group_columns() - grouped_aggregate->group_idx.size();
}

sirius_physical_grouped_aggregate_merge::sirius_physical_grouped_aggregate_merge(
  duckdb::vector<sirius::logical_type> types,
  std::vector<int> group_idx,
  std::vector<cudf::aggregation::Kind> cudf_aggregates,
  std::vector<int> cudf_aggregate_idx,
  std::vector<std::vector<int>> cudf_aggregate_struct_col_indices,
  std::vector<aggregate_slot> aggregate_slots,
  bool has_avg,
  bool has_count_distinct,
  std::size_t estimated_cardinality)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::MERGE_GROUP_BY, std::move(types), estimated_cardinality),
    group_idx(std::move(group_idx)),
    cudf_aggregates(std::move(cudf_aggregates)),
    cudf_aggregate_idx(std::move(cudf_aggregate_idx)),
    cudf_aggregate_struct_col_indices(std::move(cudf_aggregate_struct_col_indices)),
    aggregate_slots(std::move(aggregate_slots)),
    has_avg(has_avg),
    has_count_distinct(has_count_distinct),
    cudf_aggregate_is_wide_integer_sum(
      wide_integer_sum_mask(this->aggregate_slots, this->cudf_aggregates.size())),
    carried_layout(make_carried_block_layout(this->aggregate_slots))
{
}

sirius_physical_grouped_aggregate_merge::sirius_physical_grouped_aggregate_merge(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups_p,
  std::size_t estimated_cardinality)
  : sirius_physical_grouped_aggregate_merge(std::move(types),
                                            std::move(expressions),
                                            std::move(groups_p),
                                            {},
                                            {},
                                            estimated_cardinality,
                                            duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES,
                                            duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES)
{
}

// The parameters, as for the sirius_physical_grouped_aggregate constructor:
// - expressions: the aggregates, each over bound_ref expressions to its input columns
// - groups_p: the group by keys, each a bound_ref expression
// - grouping_sets_p: the grouping sets, each a set of positions in groups_p
// - grouping_functions_p: unused
// This constructor supports a single grouping set. A merge for several grouping sets is
// constructed from its sirius_physical_grouped_aggregate.
sirius_physical_grouped_aggregate_merge::sirius_physical_grouped_aggregate_merge(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups_p,
  duckdb::vector<duckdb::GroupingSet> grouping_sets_p,
  duckdb::vector<duckdb::unsafe_vector<std::size_t>> /*grouping_functions_p*/,
  std::size_t estimated_cardinality,
  duckdb::TupleDataValidityType /*group_validity*/,
  duckdb::TupleDataValidityType /*distinct_validity*/)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::MERGE_GROUP_BY, std::move(types), estimated_cardinality),
    grouping_sets(std::move(grouping_sets_p))
{
  // Convert input parameters to cudf compute definitions BEFORE moving them
  auto cudf_defs                    = convert_duckdb_aggregates_to_cudf(groups_p, expressions);
  group_idx                         = std::move(cudf_defs.group_idx);
  cudf_aggregates                   = std::move(cudf_defs.cudf_aggregates);
  cudf_aggregate_idx                = std::move(cudf_defs.cudf_aggregate_idx);
  cudf_aggregate_struct_col_indices = std::move(cudf_defs.cudf_aggregate_struct_col_indices);
  aggregate_slots                   = std::move(cudf_defs.aggregate_slots);
  has_avg                           = cudf_defs.has_avg;
  has_count_distinct                = cudf_defs.has_count_distinct;
  cudf_aggregate_is_wide_integer_sum =
    wide_integer_sum_mask(aggregate_slots, cudf_aggregates.size());
  carried_layout = make_carried_block_layout(aggregate_slots);
}

partition_strategy sirius_physical_grouped_aggregate_merge::get_partition_strategy(
  const partition_sizing_input& in)
{
  int const natural = natural_num_partitions(in.total_bytes, _hash_partition_bytes, num_gpus());
  // The merge concatenates its partition's input and a cuDF column holds fewer than 2^31 rows.
  // Raise the byte-based count to target at most 2^30 rows per partition on average. This is a
  // sizing safeguard for large byte targets, not a per-partition bound under hash skew.
  int const count = std::max(natural, grouped_merge_min_partitions_for_rows(in.total_rows));
  if (count > natural) {
    SIRIUS_LOG_DEBUG(
      "merge_group_by raised the partition count from {} to {} for {} estimated rows, targeting "
      "at most {} rows per partition on average",
      natural,
      count,
      in.total_rows,
      GROUPED_MERGE_TARGET_ROWS_PER_PARTITION);
  }
  // Pre-size this merge's single input repository so every partition slot exists before batches
  // arrive (grouping is never broadcast / build-probe). Guarded on strictly-greater to respect the
  // repository's set_num_partitions contract.
  if (count > 1) {
    std::lock_guard<std::mutex> lg(lock);
    if (!ports.empty()) {
      auto& repo = ports.begin()->second->repo;
      if (repo != nullptr && static_cast<std::size_t>(count) > repo->num_partitions()) {
        repo->set_num_partitions(static_cast<std::size_t>(count));
      }
    }
  }
  return partition_strategy{count,
                            /*broadcast=*/false,
                            /*build_probe=*/false,
                            count == 1 ? partition_placement::unpinned(1)
                                       : partition_placement::round_robin(
                                           static_cast<std::size_t>(count), active_gpu_ids())};
}

std::unique_ptr<operator_data> sirius_physical_grouped_aggregate_merge::get_next_task_input_data()
{
  // we need to lock, then pull all the batches from one partition and return them, and increment
  // the partition index
  std::lock_guard<std::mutex> lg(lock);
  if (current_partition_index < ports.begin()->second->repo->num_partitions()) {
    std::vector<::std::shared_ptr<::cucascade::data_batch>> input_batch;
    bool found_batch       = true;
    auto this_partition_id = current_partition_index;
    while (found_batch) {
      auto batch = ports.begin()->second->repo->pop_next_data_batch(current_partition_index);
      if (batch) {
        input_batch.push_back(std::move(batch));
      } else {
        found_batch = false;
      }
    }
    current_partition_index++;
    if (input_batch.empty()) { return nullptr; }
    // Each partition is drained into one task; its merge state is task-local. A lone partition
    // follows input locality, while multiple partitions retain round-robin placement.
    auto const placement = this->placement();
    return std::make_unique<partitioned_operator_data>(
      std::move(input_batch), this_partition_id, *placement);
  } else {
    return nullptr;
  }
}

std::unique_ptr<operator_data> sirius_physical_grouped_aggregate_merge::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_grouped_aggregate_merge::execute"};
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();
  if (input_batches.size() == 0) {
    throw std::runtime_error(
      "We expect at least one input batch for grouped aggregate merge operator");
  }

  auto const layout         = partial_layout();
  auto const num_group_cols = static_cast<int>(layout.num_keys());
  // An aggregate whose result is HUGEINT but whose sum stayed INT64 is widened to HUGEINT's
  // DECIMAL128 carrier in the post-merge projection; a DECIMAL128 one passes through.
  auto const has_int64_hugeint = [&](cudf::table_view const& view) {
    return std::ranges::any_of(aggregate_slots, [&](auto const& slot) {
      auto const* plain = std::get_if<plain_slot>(&slot);
      return plain && plain->returns_hugeint &&
             view.column(layout.partial_column(plain->partial_idx)).type().id() ==
               cudf::type_id::INT64;
    });
  };

  // HASH_GROUP_BY emits one partial per full key (including the grouping set id). Each
  // PARTITION input can therefore contribute at most one row to that key. An intervening
  // exchange loses this guarantee.
  auto const* partition = children.size() == 1
                            ? dynamic_cast<sirius_physical_partition const*>(children[0].get())
                            : nullptr;
  auto const max_inputs = partition ? partition->max_input_batches_per_output() : 0;
  bool const local_partials =
    partition && partition->children.size() == 1 &&
    partition->children[0]->type == SiriusPhysicalOperatorType::HASH_GROUP_BY;

  // A single combined batch still needs a merge.
  bool const skip_merge = input_batches.size() == 1 && max_inputs <= 1;
  if (skip_merge && partials_are_output() &&
      !has_int64_hugeint(get_cudf_table_view(input_batches[0]))) {
    return std::make_unique<pipelineable_operator_data>(input.get_data_batches());
  }

  std::shared_ptr<::cucascade::data_batch> merged;
  if (skip_merge) {
    const auto clone_batch_id = sirius::get_next_batch_id();
    merged                    = input_batches[0].clone(
      clone_batch_id,
      stream,
      telemetry::quent_data_batch_probe::create(batch_telemetry(), clone_batch_id));
  } else {
    // Check before cuDF adds the partials because its SUM wraps past 128 bits.
    for (auto const& slot : aggregate_slots) {
      std::optional<std::size_t> sum_idx;
      if (auto const* plain = std::get_if<plain_slot>(&slot);
          plain && plain->sums_decimal128_input) {
        sum_idx = plain->partial_idx;
      } else if (auto const* avg = std::get_if<avg_slot>(&slot);
                 avg && avg->sums_decimal128_input) {
        sum_idx = avg->sum_idx;
      }
      if (!sum_idx) { continue; }
      std::vector<cudf::column_view> partials;
      for (auto const& batch : input_batches) {
        partials.push_back(get_cudf_table_view(batch).column(layout.partial_column(*sum_idx)));
      }
      require_decimal128_partial_sums_in_range(
        partials,
        stream,
        input_batches[0].get_memory_space()->get_default_allocator(),
        local_partials ? max_inputs : 0);
    }
    merged = gpu_merge_impl::merge_grouped_aggregate(input_batches,
                                                     num_group_cols,
                                                     cudf_aggregates,
                                                     static_cast<int>(layout.num_carried()),
                                                     carried_layout.selectors,
                                                     stream,
                                                     *input_batches[0].get_memory_space(),
                                                     batch_telemetry(),
                                                     cudf_aggregate_is_wide_integer_sum);
  }

  // If no post-processing needed, return merged result directly
  if (partials_are_output() && !has_int64_hugeint(get_cudf_table_view(merged->to_read_only()))) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<::cucascade::data_batch>>{merged});
  }

  // Post-merge projection: handle AVG (SUM/COUNT), STDDEV_SAMP (finalized state), COUNT DISTINCT
  // (list element count) and carried FIRST columns (moved into declared order).
  // Release ownership of the merged table's columns so we can move (not copy) them.
  // Acquire EXCLUSIVE lock since release_table() is a mutating operation
  auto merged_mut  = merged->to_mutable();
  auto* space      = merged_mut.get_memory_space();
  auto mr          = space->get_default_allocator();
  auto& gpu_rep    = merged_mut.get_data()->cast<cucascade::gpu_table_representation>();
  auto merged_cols = gpu_rep.release_table(stream)->release();

  std::vector<std::unique_ptr<cudf::column>> output_cols;

  // Move group key columns (zero-copy)
  for (int i = 0; i < num_group_cols; ++i) {
    output_cols.push_back(std::move(merged_cols[i]));
  }

  auto const finalize = cucascade::utils::overloaded{
    [&](plain_slot const& slot) {
      auto column = std::move(merged_cols[layout.partial_column(slot.partial_idx)]);
      // INT64 is widened to HUGEINT's carrier; DECIMAL128 passes through.
      if (slot.returns_hugeint) { return to_hugeint_carrier(std::move(column), stream, mr); }
      return column;
    },
    [&](avg_slot const& slot) {
      auto sum_view   = merged_cols[layout.partial_column(slot.sum_idx)]->view();
      auto count_view = merged_cols[layout.partial_column(slot.sum_idx + 1)]->view();

      std::unique_ptr<cudf::column> avg_col;
      bool is_decimal = cudf::is_fixed_point(slot.output_type);
      if (is_decimal) {
        // DECIMAL: divide directly in fixed-point to preserve precision
        avg_col = cudf::binary_operation(
          sum_view, count_view, cudf::binary_operator::DIV, slot.output_type, stream, mr);
      } else {
        avg_col = average_as_double(sum_view, count_view, stream, mr);
      }
      return avg_col;
    },
    [&](stddev_samp_slot const& slot) {
      return finalize_stddev(
        merged_cols[layout.partial_column(slot.partial_idx)]->view(), stream, mr);
    },
    [&](count_distinct_slot const& slot) {
      // The merged column is a LIST column (output of MERGE_SETS). Count elements per row to
      // produce the final distinct count, then cast to INT64.
      auto list_view =
        cudf::lists_column_view(merged_cols[layout.partial_column(slot.partial_idx)]->view());
      auto count_int32 = cudf::lists::count_elements(list_view, stream, mr);
      return cudf::cast(count_int32->view(), cudf::data_type{cudf::type_id::INT64}, stream, mr);
    },
    [&](first_slot const& slot) {
      return std::move(merged_cols[layout.carried_column(slot.carried_idx)]);
    },
  };
  for (auto const& slot : aggregate_slots) {
    output_cols.push_back(std::visit(finalize, slot));
  }

  auto output_table = std::make_unique<cudf::table>(std::move(output_cols));
  auto result = sirius::make_data_batch(std::move(output_table), *space, stream, batch_telemetry());
  return std::make_unique<pipelineable_operator_data>(
    std::vector<std::shared_ptr<::cucascade::data_batch>>{result});
}
}  // namespace op
}  // namespace sirius
