// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/sirius_physical_arrow_result_collector.hpp"

#include "data/data_batch_utils.hpp"
#include "output/arrow_result_state.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "sirius/exception.hpp"

namespace sirius::op {

sirius_physical_arrow_result_collector::sirius_physical_arrow_result_collector(
  duckdb::unique_ptr<sirius_physical_operator> input,
  std::shared_ptr<output::arrow_result_state> result,
  arrow_batch_observer observe,
  output::host_buffer_allocator allocate)
  : sirius_physical_operator(SiriusPhysicalOperatorType::ARROW_RESULT_COLLECTOR,
                             input->types,
                             input->estimated_cardinality),
    result_(std::move(result)),
    observe_(std::move(observe)),
    allocate_(std::move(allocate))
{
  children.push_back(std::move(input));
}

void sirius_physical_arrow_result_collector::build_pipelines(
  pipeline::sirius_pipeline& current, pipeline::sirius_meta_pipeline& meta_pipeline)
{
  meta_pipeline.build_terminal(current, *this, *children.front());
}

std::unique_ptr<operator_data> sirius_physical_arrow_result_collector::execute(
  const operator_data& data, ::cuda::stream_ref)
{
  const auto& input = dynamic_cast<const pipelineable_operator_data&>(data);
  return input.forward_with_read_only_locks(input.get_position());
}

void sirius_physical_arrow_result_collector::sink(const operator_data& data,
                                                  ::cuda::stream_ref stream)
{
  const auto& input = dynamic_cast<const pipelineable_operator_data&>(data);
  uint64_t rows     = 0;
  uint64_t batches  = 0;
  pipelineable_operator_data::readers transient;
  for (const auto& batch : input.read_only_batch_view(transient)) {
    const auto* data = batch.get_data();
    if (!data) throw internal_exception("Host Arrow output batch has no data representation");
    const auto& gpu  = data->cast<cucascade::gpu_table_representation>();
    const auto table = gpu.get_table_view();
    if (observe_) observe_(batch, stream, stop_);
    if (table.num_rows() == 0) continue;
    rows += table.num_rows();
    ++batches;
    if (auto permit = result_->try_export(stop_)) {
      gpu.wait_for_writer(stream);
      try {
        permit->publish(output::export_host_arrow(table, stream, allocate_));
      } catch (const std::bad_alloc&) {
        if (permit->failure_is_observable()) throw;
      }
    }
  }
  result_->rows.fetch_add(rows, std::memory_order_relaxed);
  result_->batch_count.fetch_add(batches, std::memory_order_relaxed);
}

}  // namespace sirius::op
