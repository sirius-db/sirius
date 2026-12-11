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

#include "op/sirius_physical_top_n.hpp"

#include "data/data_batch_utils.hpp"
#include "duckdb/common/value_operations/value_operations.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/table_filter_functions.hpp"
#include "helper/cudf_scalar_to_value.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_top_n_merge.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>

#include <rmm/resource_ref.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>

#include <algorithm>
#include <limits>
#include <memory>

namespace sirius {
namespace op {

namespace {

// Unsupported boundary types leave the optional filter uninitialized.
duckdb::Value top_n_boundary(cudf::scalar const& scalar, ::cuda::stream_ref stream)
{
  if (!scalar.is_valid(stream)) return duckdb::Value();
  switch (scalar.type().id()) {
    case cudf::type_id::INT8:
    case cudf::type_id::INT16:
    case cudf::type_id::INT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT8:
    case cudf::type_id::UINT16:
    case cudf::type_id::UINT32:
    case cudf::type_id::UINT64:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
    case cudf::type_id::STRING: return cudf_scalar_to_value(scalar, stream);
    default: return duckdb::Value();
  }
}

void publish_top_n_boundary(cudf::table_view sorted,
                            duckdb::vector<duckdb::BoundOrderByNode> const& orders,
                            size_t limit,
                            size_t offset,
                            duckdb::shared_ptr<duckdb::DynamicFilterData> const& filter,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
{
  // A partial batch can establish a safe bound only after retaining LIMIT + OFFSET rows.
  if (!filter || !limit || offset > std::numeric_limits<size_t>::max() - limit ||
      static_cast<size_t>(sorted.num_rows()) < limit + offset || orders.empty())
    return;
  auto const& order = orders.front();
  if (order.null_order != duckdb::OrderByNullType::NULLS_LAST ||
      order.expression->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF)
    return;
  auto index  = order.expression->Cast<duckdb::BoundReferenceExpression>().Index();
  auto scalar = cudf::get_element(
    sorted.column(index), limit + offset - 1, stream, cudf::memory_resources{mr, mr});
  auto value  = top_n_boundary(*scalar, stream);
  if (value.IsNull() || value.type() != order.expression->GetReturnType()) return;
  bool ascending = order.type == duckdb::OrderType::ASCENDING;
  duckdb::annotated_lock_guard<duckdb::annotated_shared_mutex> guard(filter->lock);
  // Internal key compression can change the sort value's domain.
  if (value.type() != filter->constant.type()) return;
  auto comparison = filter->comparison_type;
  bool compatible = ascending
                      ? (comparison == duckdb::ExpressionType::COMPARE_LESSTHAN ||
                         comparison == duckdb::ExpressionType::COMPARE_LESSTHANOREQUALTO)
                      : (comparison == duckdb::ExpressionType::COMPARE_GREATERTHAN ||
                         comparison == duckdb::ExpressionType::COMPARE_GREATERTHANOREQUALTO);
  if (!compatible) return;
  // A leading-key-only bound must retain ties for the remaining ordering keys.
  if (orders.size() > 1 && (comparison == duckdb::ExpressionType::COMPARE_LESSTHAN ||
                            comparison == duckdb::ExpressionType::COMPARE_GREATERTHAN))
    return;
  if (!filter->initialized ||
      (ascending ? duckdb::ValueOperations::LessThan(value, filter->constant)
                 : duckdb::ValueOperations::GreaterThan(value, filter->constant))) {
    filter->constant    = std::move(value);
    filter->initialized = true;
    SIRIUS_LOG_DEBUG("Top-N published boundary: {}", filter->constant.ToString());
  }
}

//! Selects the first `keep_rows` rows of `input` under the given lexicographic ordering.
//!
//! Sorting the keys into a permutation and gathering only the surviving rows is much cheaper than
//! `cudf::sort_by_key` for a top-N: the sort materializes an int32 index column rather than a fully
//! sorted copy of every payload column, and the gather touches `keep_rows` rows instead of all of
//! them. Unlike `cudf::top_k_order` this honors SQL NULLS FIRST/LAST, so it is the fallback for
//! nullable and multi-key orderings.
std::unique_ptr<cudf::table> sorted_order_top_k(cudf::table_view input,
                                                cudf::table_view keys,
                                                std::vector<cudf::order> const& key_orders,
                                                std::vector<cudf::null_order> const& null_orders,
                                                cudf::size_type keep_rows,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref memory_resource)
{
  auto indices = cudf::sorted_order(keys,
                                    key_orders,
                                    null_orders,
                                    stream,
                                    cudf::memory_resources{memory_resource, memory_resource});

  auto indices_view = indices->view();
  if (keep_rows < indices_view.size()) {
    // Views into `indices`, which outlives the gather below.
    indices_view = cudf::slice(indices_view, {0, keep_rows}, stream).front();
  }

  return cudf::gather(input,
                      indices_view,
                      cudf::out_of_bounds_policy::DONT_CHECK,
                      stream,
                      cudf::memory_resources{memory_resource, memory_resource});
}

std::unique_ptr<cudf::table> compute_top_n_table(
  cudf::table_view input,
  duckdb::vector<duckdb::BoundOrderByNode> const& orders,
  std::size_t limit,
  std::size_t offset,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref memory_resource)
{
  if (limit == 0 || input.num_rows() == 0) { return cudf::empty_like(input); }
  if (orders.empty()) { throw internal_exception("TopN requires at least one ordering key"); }

  auto const keep_rows =
    std::min<cudf::size_type>(input.num_rows(), static_cast<cudf::size_type>(offset + limit));
  if (keep_rows == 0) { return cudf::empty_like(input); }

  std::unique_ptr<cudf::table> kept;
  if (orders.size() == 1) {
    auto const& ord = orders[0];
    if (ord.expression->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
      throw not_implemented_exception("TopN only supports bound reference expressions");
    }
    auto const idx = static_cast<cudf::size_type>(
      ord.expression->Cast<duckdb::BoundReferenceExpression>().Index());
    if (idx < 0 || idx >= input.num_columns()) {
      throw internal_exception("TopN order index out of range");
    }

    auto order    = to_cudf_order(ord.type);
    auto null_ord = to_cudf_null_order(ord.type, ord.null_order);
    if (input.column(idx).has_nulls()) {
      // cudf::top_k_order takes no null_order, so it cannot honor SQL NULLS FIRST/LAST when
      // selecting which rows are in the top k (it treats NULLs as the largest value). For a
      // nullable key, fall back to a sort that honors null placement, then take the top k.
      kept = sorted_order_top_k(input,
                                cudf::table_view({input.column(idx)}),
                                {order},
                                {null_ord},
                                keep_rows,
                                stream,
                                memory_resource);
    } else {
      auto indices  = cudf::top_k_order(input.column(idx),
                                       keep_rows,
                                       order,
                                       stream,
                                       cudf::memory_resources{memory_resource, memory_resource});
      auto gathered = cudf::gather(input,
                                   indices->view(),
                                   cudf::out_of_bounds_policy::DONT_CHECK,
                                   stream,
                                   cudf::memory_resources{memory_resource, memory_resource});
      // top_k_order does not guarantee sorted output — sort the gathered rows
      kept = cudf::sort_by_key(gathered->view(),
                               cudf::table_view({gathered->view().column(idx)}),
                               {order},
                               {null_ord},
                               stream,
                               cudf::memory_resources{memory_resource, memory_resource});
    }
  } else {
    // Multi-key: cudf::top_k_order is single-column only, so sort the key tuple and take the top k.
    std::vector<cudf::column_view> key_views;
    key_views.reserve(orders.size());
    std::vector<cudf::order> key_orders;
    key_orders.reserve(orders.size());
    std::vector<cudf::null_order> null_orders;
    null_orders.reserve(orders.size());

    for (auto const& ord : orders) {
      if (ord.expression->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
        throw not_implemented_exception("TopN only supports bound reference expressions");
      }
      auto const idx = static_cast<cudf::size_type>(
        ord.expression->Cast<duckdb::BoundReferenceExpression>().Index());
      if (idx < 0 || idx >= input.num_columns()) {
        throw internal_exception("TopN order index out of range");
      }
      key_views.push_back(input.column(idx));
      key_orders.push_back(to_cudf_order(ord.type));
      null_orders.push_back(to_cudf_null_order(ord.type, ord.null_order));
    }

    kept = sorted_order_top_k(input,
                              cudf::table_view(key_views),
                              key_orders,
                              null_orders,
                              keep_rows,
                              stream,
                              memory_resource);
  }

  return kept;
}

//! The columns of @p orders' keys, which must be bound references into a table of
//! @p num_columns columns.
std::vector<cudf::size_type> order_key_columns(
  duckdb::vector<duckdb::BoundOrderByNode> const& orders, cudf::size_type num_columns)
{
  if (orders.empty()) { throw internal_exception("TopN requires at least one ordering key"); }
  std::vector<cudf::size_type> columns;
  columns.reserve(orders.size());
  for (auto const& ord : orders) {
    if (ord.expression->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
      throw not_implemented_exception("TopN only supports bound reference expressions");
    }
    auto const idx = static_cast<cudf::size_type>(
      ord.expression->Cast<duckdb::BoundReferenceExpression>().Index());
    if (idx < 0 || idx >= num_columns) {
      throw internal_exception("TopN order index out of range");
    }
    columns.push_back(idx);
  }
  return columns;
}

//! The top N rows of several batches, one table per batch that holds any, in no particular order:
//! MERGE_TOP_N orders them. Only the sort keys and each row's batch and row index take part in the
//! merges, and each batch's surviving rows are gathered once, so the payload is copied once.
std::vector<std::unique_ptr<cudf::table>> compute_top_n_of_batches(
  std::vector<cudf::table_view> const& batches,
  duckdb::vector<duckdb::BoundOrderByNode> const& orders,
  std::size_t limit,
  std::size_t offset,
  duckdb::shared_ptr<duckdb::DynamicFilterData> const& filter,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const key_columns = order_key_columns(orders, batches.front().num_columns());
  auto const num_keys    = static_cast<cudf::size_type>(key_columns.size());
  // The candidates are the keys, renumbered 0..num_keys-1, then the batch and the row index.
  duckdb::vector<duckdb::BoundOrderByNode> candidate_orders;
  for (cudf::size_type k = 0; k < num_keys; ++k) {
    candidate_orders.emplace_back(orders[k].type,
                                  orders[k].null_order,
                                  duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                                    orders[k].expression->GetReturnType(), duckdb::idx_t(k)));
  }

  std::unique_ptr<cudf::table> candidates;
  for (std::size_t b = 0; b < batches.size(); ++b) {
    auto const& batch = batches[b];
    if (batch.num_rows() == 0) { continue; }
    auto const row_index = cudf::sequence(
      batch.num_rows(),
      cudf::numeric_scalar<cudf::size_type>(0, true, stream, cudf::memory_resources{mr, mr}),
      stream,
      cudf::memory_resources{mr, mr});
    auto const batch_index = cudf::make_column_from_scalar(
      cudf::numeric_scalar<cudf::size_type>(
        static_cast<cudf::size_type>(b), true, stream, cudf::memory_resources{mr, mr}),
      batch.num_rows(),
      stream,
      cudf::memory_resources{mr, mr});
    std::vector<cudf::column_view> columns;
    for (auto const idx : key_columns) {
      columns.push_back(batch.column(idx));
    }
    columns.push_back(batch_index->view());
    columns.push_back(row_index->view());
    auto batch_top =
      compute_top_n_table(cudf::table_view(columns), candidate_orders, limit, offset, stream, mr);
    if (!candidates) {
      candidates = std::move(batch_top);
      continue;
    }
    auto const combined =
      cudf::concatenate(std::vector<cudf::table_view>{candidates->view(), batch_top->view()},
                        stream,
                        cudf::memory_resources{mr, mr});
    batch_top.reset();
    candidates = compute_top_n_table(combined->view(), candidate_orders, limit, offset, stream, mr);
  }
  std::vector<std::unique_ptr<cudf::table>> pieces;
  if (!candidates) {
    pieces.push_back(cudf::empty_like(batches.front()));
    return pieces;
  }
  // The candidates are sorted, so their keys carry the boundary.
  publish_top_n_boundary(candidates->view(), candidate_orders, limit, offset, filter, stream, mr);

  auto const batch_of = candidates->view().column(num_keys);
  auto const row_of   = candidates->view().column(num_keys + 1);
  for (std::size_t b = 0; b < batches.size(); ++b) {
    auto const in_batch = cudf::binary_operation(
      batch_of,
      cudf::numeric_scalar<cudf::size_type>(
        static_cast<cudf::size_type>(b), true, stream, cudf::memory_resources{mr, mr}),
      cudf::binary_operator::EQUAL,
      cudf::data_type{cudf::type_id::BOOL8},
      stream,
      cudf::memory_resources{mr, mr});
    auto const selected = cudf::apply_boolean_mask(
      cudf::table_view({row_of}), in_batch->view(), stream, cudf::memory_resources{mr, mr});
    if (selected->num_rows() == 0) { continue; }
    pieces.push_back(cudf::gather(batches[b],
                                  selected->view().column(0),
                                  cudf::out_of_bounds_policy::DONT_CHECK,
                                  stream,
                                  cudf::memory_resources{mr, mr}));
  }
  return pieces;
}

}  // namespace

sirius_physical_top_n::sirius_physical_top_n(
  duckdb::vector<sirius::logical_type> types_p,
  duckdb::vector<duckdb::BoundOrderByNode> orders,
  std::size_t limit,
  std::size_t offset,
  duckdb::shared_ptr<duckdb::DynamicFilterData> dynamic_filter_p,
  std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::TOP_N, std::move(types_p), estimated_cardinality),
    orders(std::move(orders)),
    limit(limit),
    offset(offset),
    dynamic_filter(std::move(dynamic_filter_p))
{
  if (dynamic_filter) dynamic_filter->Reset();
}

sirius_physical_top_n::~sirius_physical_top_n() {}

std::unique_ptr<operator_data> sirius_physical_top_n::execute(const operator_data& input_data,
                                                              ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_top_n::execute"};
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();
  if (limit == 0) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{});
  }

  if (input_batches.empty()) { return std::make_unique<pipelineable_operator_data>(); }

  auto* space = input_batches[0].get_memory_space();
  if (space == nullptr) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{});
  }

  // An operator ahead of this one in the pipeline can emit several batches per task (a hash join
  // gathers a large output in slices).
  auto const mr = space->get_default_allocator();
  std::vector<cudf::table_view> batch_views;
  batch_views.reserve(input_batches.size());
  for (auto const& batch : input_batches) {
    batch_views.push_back(
      batch.get_data()->cast<cucascade::gpu_table_representation>().get_table_view());
  }
  std::vector<std::unique_ptr<cudf::table>> output_tables;
  if (batch_views.size() == 1) {
    output_tables.push_back(
      compute_top_n_table(batch_views.front(), orders, limit, offset, stream, mr));
    publish_top_n_boundary(
      output_tables.front()->view(), orders, limit, offset, dynamic_filter, stream, mr);
  } else {
    output_tables =
      compute_top_n_of_batches(batch_views, orders, limit, offset, dynamic_filter, stream, mr);
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> outputs;
  outputs.reserve(output_tables.size());
  for (auto& output_table : output_tables) {
    // STREAM-LINEAGE: compute_top_n_table writes the output table on `stream`;
    // the constructor records the writer event so cross-device readers honor
    // the producer-consumer ordering.
    std::unique_ptr<cucascade::idata_representation> output_data =
      std::make_unique<cucascade::gpu_table_representation>(
        std::move(output_table), *space, stream);
    auto const batch_id = ::sirius::get_next_batch_id();
    outputs.push_back(cucascade::data_batch::make(
      batch_id,
      std::move(output_data),
      telemetry::quent_data_batch_probe::create(batch_telemetry(), batch_id)));
  }
  return std::make_unique<pipelineable_operator_data>(outputs);
}

void sirius_physical_top_n_merge::build_pipelines(pipeline::sirius_pipeline& current,
                                                  pipeline::sirius_meta_pipeline& meta_pipeline)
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

sirius_physical_top_n_merge::sirius_physical_top_n_merge(sirius_physical_top_n* top_n)
  : sirius_physical_top_n_merge(
      top_n->types,                // copied by value
      copy_orders(top_n->orders),  // deep copy
      top_n->limit,                // primitive
      top_n->offset,               // primitive
      top_n->dynamic_filter,       // shared_ptr - shares ownership (reference count increases)
      top_n->estimated_cardinality)
{
  child_op = top_n;
}

sirius_physical_top_n_merge::sirius_physical_top_n_merge(
  duckdb::vector<sirius::logical_type> types_p,
  duckdb::vector<duckdb::BoundOrderByNode> orders,
  std::size_t limit,
  std::size_t offset,
  duckdb::shared_ptr<duckdb::DynamicFilterData> dynamic_filter_p,
  std::size_t estimated_cardinality)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::MERGE_TOP_N, std::move(types_p), estimated_cardinality),
    orders(std::move(orders)),
    limit(limit),
    offset(offset),
    dynamic_filter(std::move(dynamic_filter_p))
{
}

std::unique_ptr<operator_data> sirius_physical_top_n_merge::execute(const operator_data& input_data,
                                                                    ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_top_n_merge::execute"};
  auto& input               = dynamic_cast<const pipelineable_operator_data&>(input_data);
  const auto& input_batches = input.get_read_only_batches();
  if (limit == 0) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{});
  }

  // INVARIANT: all input batches arrive on target_space via
  // gpu_pipeline_task::execute_pipeline_task_round ->
  // pipelineable_operator_data::prepare_for_processing -> lock_or_prepare_batch.
  // batches[0]->get_memory_space() == target_space here.
  if (input_batches.empty()) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{});
  }
  auto* space = input_batches.front().get_memory_space();

  // Read-only accessors held in a vector for the duration of cudf::concatenate
  // so the underlying table_views remain valid.
  std::vector<cucascade::read_only_data_batch> ro_views;
  ro_views.reserve(input_batches.size());
  std::vector<cudf::table_view> concat_views;
  for (auto const& batch : input_batches) {
    concat_views.push_back(
      batch.get_data()->cast<cucascade::gpu_table_representation>().get_table_view());
  }

  if (concat_views.empty()) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{});
  }

  std::unique_ptr<cudf::table> combined;
  if (concat_views.size() == 1) {
    combined = std::make_unique<cudf::table>(
      concat_views.front(),
      stream,
      cudf::memory_resources{space->get_default_allocator(), space->get_default_allocator()});
  } else {
    combined = cudf::concatenate(
      concat_views,
      stream,
      cudf::memory_resources{space->get_default_allocator(), space->get_default_allocator()});
  }

  auto output_table = compute_top_n_table(
    combined->view(), orders, limit, offset, stream, space->get_default_allocator());
  publish_top_n_boundary(output_table->view(),
                         orders,
                         limit,
                         offset,
                         dynamic_filter,
                         stream,
                         space->get_default_allocator());
  if (output_table->num_rows() <= static_cast<cudf::size_type>(offset)) {
    output_table = cudf::empty_like(output_table->view());
  } else if (offset > 0) {
    auto out_start = static_cast<cudf::size_type>(offset);
    auto out_slices =
      cudf::slice(output_table->view(), {out_start, output_table->num_rows()}, stream);
    output_table = std::make_unique<cudf::table>(
      out_slices.front(),
      stream,
      cudf::memory_resources{space->get_default_allocator(), space->get_default_allocator()});
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> outputs;
  // STREAM-LINEAGE: compute_top_n_table + slice write on `stream`; the
  // constructor records the writer event for downstream cross-device readers.
  auto output_repr =
    std::make_unique<cucascade::gpu_table_representation>(std::move(output_table), *space, stream);
  std::unique_ptr<cucascade::idata_representation> output_data = std::move(output_repr);
  auto const batch_id                                          = ::sirius::get_next_batch_id();
  outputs.push_back(cucascade::data_batch::make(
    batch_id,
    std::move(output_data),
    telemetry::quent_data_batch_probe::create(batch_telemetry(), batch_id)));
  return std::make_unique<pipelineable_operator_data>(outputs, 0);
}

std::unique_ptr<operator_data> sirius_physical_top_n_merge::get_next_task_input_data()
{
  // we need to lock, then pull all the batches from one partition and return them, and increment
  // the partition index
  std::lock_guard<std::mutex> lg(lock);
  std::vector<::std::shared_ptr<::cucascade::data_batch>> input_batch;
  bool found_batch = true;
  while (found_batch) {
    auto batch = ports.begin()->second->repo->pop_next_data_batch();
    if (batch) {
      input_batch.push_back(std::move(batch));
    } else {
      found_batch = false;
    }
  }
  if (input_batch.empty()) { return nullptr; }
  return std::make_unique<pipelineable_operator_data>(input_batch);
}

}  // namespace op
}  // namespace sirius
