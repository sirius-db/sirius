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

#include "op/sirius_physical_streaming_source.hpp"

#include "creator/task_creator.hpp"
#include "data/data_batch_utils.hpp"
#include "memory/size_arithmetic.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius/exception.hpp"
#include "transparent/read_view_registry.hpp"

#include <cucascade/data/data_batch.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace sirius::op {

sirius_physical_streaming_source::sirius_physical_streaming_source(
  duckdb::vector<sirius::logical_type> types,
  std::size_t estimated_cardinality,
  std::shared_ptr<cucascade::shared_data_repository> input_repository,
  std::set<exec::sender_id_t> expected_senders,
  std::shared_ptr<sirius::transparent::read_view_registry> read_views,
  scan::scan_contract_id contract_id)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::STREAMING_SOURCE, std::move(types), estimated_cardinality),
    _read_views(std::move(read_views)),
    _contract_id(contract_id)
{
  if (!input_repository) {
    throw sirius::invalid_input_exception(
      "sirius_physical_streaming_source: input_repository must not be null");
  }
  _input =
    std::make_shared<exec::batch_stream>(std::move(input_repository), std::move(expected_senders));
}

scan::bound_table_scan const& sirius_physical_streaming_source::scan_contract() const
{
  if (!_read_views || _contract_id == 0) {
    throw sirius::internal_exception("streaming source has no bound scan contract");
  }
  return scan::contract_of(*_read_views, _contract_id);
}

std::optional<std::uint64_t> sirius_physical_streaming_source::closed_input_bytes() const
{
  // A terminal stream refuses every later push, so the queue can only shrink from here, and
  // only a consumer shrinks it.
  if (!_input->terminal()) { return std::nullopt; }
  auto const& repository = *_input->repository();
  std::size_t total      = 0;
  for (std::size_t partition = 0; partition < repository.num_partitions(); ++partition) {
    for (auto const batch_id : repository.get_batch_ids(partition)) {
      // Null when a consumer popped the batch since the ids were listed.
      auto const batch = repository.get_data_batch_by_id(batch_id, partition);
      if (!batch) { continue; }
      total = memory::saturating_add(total, sirius::get_batch_rows_and_bytes(*batch).bytes);
    }
  }
  return std::uint64_t{total};
}

void sirius_physical_streaming_source::set_pipeline(
  std::shared_ptr<pipeline::sirius_pipeline> pipeline)
{
  sirius_physical_operator::set_pipeline(pipeline);

  // Weak: callbacks run on producer threads.
  std::weak_ptr<pipeline::sirius_pipeline> weak_pipeline = pipeline;

  // Empty/late-closed stream finishes with no task in flight; original_pipeline=false re-arms
  // downstream consumers.
  _input->set_on_end_of_stream([weak_pipeline] {
    if (auto p = weak_pipeline.lock()) { p->update_pipeline_status(false); }
  });

  // Self-nomination (on_data → schedule(head)); schedule() only enqueues.
  _input->set_on_data([weak_pipeline] {
    auto p = weak_pipeline.lock();
    if (!p) { return; }
    auto* creator = p->get_task_creator();
    auto head     = p->get_source();
    if (creator && head) { creator->schedule(head.get()); }
  });
}

bool sirius_physical_streaming_source::push(std::shared_ptr<cucascade::data_batch> batch)
{
  return _input->push(std::move(batch));
}

void sirius_physical_streaming_source::close_input(exec::sender_id_t sender)
{
  _input->close(sender);
}

void sirius_physical_streaming_source::fail_input(std::exception_ptr error)
{
  _input->fail(std::move(error));
}

std::optional<task_creation_hint> sirius_physical_streaming_source::get_next_task_hint()
{
  switch (_input->classify()) {
    case exec::batch_stream::availability::END_OF_STREAM: return std::nullopt;
    case exec::batch_stream::availability::HAS_DATA:
      return task_creation_hint{TaskCreationHint::READY, this};
    case exec::batch_stream::availability::WAITING: break;
  }
  return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, nullptr};
}

bool sirius_physical_streaming_source::all_ports_empty() { return _input->drained(); }

std::unique_ptr<operator_data> sirius_physical_streaming_source::get_next_task_input_data()
{
  auto batch = _input->try_pull();
  if (!batch) return nullptr;

  std::vector<std::shared_ptr<cucascade::data_batch>> batches{std::move(batch)};
  return std::make_unique<pipelineable_operator_data>(std::move(batches));
}

std::unique_ptr<operator_data> sirius_physical_streaming_source::execute(
  const operator_data& input, ::cuda::stream_ref /*stream*/)
{
  const auto& pod = dynamic_cast<const pipelineable_operator_data&>(input);
  return std::make_unique<pipelineable_operator_data>(pod.get_data_batches());
}

std::size_t sirius_physical_streaming_source::no_history_peak_memory_estimate(
  const input_stats& stats) const
{
  // Pass-through: avoid default 2× reserve.
  return stats.bytes;
}

}  // namespace sirius::op
