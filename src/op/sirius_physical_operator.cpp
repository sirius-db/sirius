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

#include "op/sirius_physical_operator.hpp"

#include "cucascade/utils/overloaded.hpp"
#include "log/logging.hpp"
#include "pipeline/batch_lock_utils.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius/exception.hpp"
#include "telemetry/data_batch_probe.hpp"

#include <cucascade/data/data_batch.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sirius {
namespace op {

//===--------------------------------------------------------------------===//
// operator_data
//===--------------------------------------------------------------------===//

std::vector<std::uint64_t> pipelineable_operator_data::original_ids_by_position() const
{
  // The ID each batch has now, then the recorded replacements over them: one pass each, where a
  // search of the replacements per position is quadratic for a group that was cloned whole.
  std::vector<std::uint64_t> ids(_data_batches.size());
  for (std::size_t position = 0; position < _data_batches.size(); ++position) {
    if (_data_batches[position]) { ids[position] = _data_batches[position]->get_batch_id(); }
  }
  for (auto const& [position, original] : _replaced_batch_ids) {
    ids[position] = original;
  }
  return ids;
}

std::vector<std::uint64_t> pipelineable_operator_data::original_batch_ids() const
{
  auto ids         = original_ids_by_position();
  std::size_t kept = 0;
  for (std::size_t position = 0; position < _data_batches.size(); ++position) {
    if (_data_batches[position]) { ids[kept++] = ids[position]; }
  }
  ids.resize(kept);
  return ids;
}

void pipelineable_operator_data::adopt_row_identity(pipelineable_operator_data const& source)
{
  auto const same_positions = std::ranges::equal(
    _data_batches, source._data_batches, [](auto const& replacement, auto const& original) {
      return (replacement == nullptr) == (original == nullptr);
    });
  if (!same_positions) {
    throw std::invalid_argument(
      "pipelineable_operator_data: a row-preserving replacement must replace each batch in place");
  }
  if (auto const device = source.get_preferred_device_id()) { set_preferred_device_id(*device); }
  _position         = source._position;
  _whole_row_groups = source._whole_row_groups;
  // The replacement holds the same rows for the same consumer, so it is read the same way.
  _materialize_on_gpu = source._materialize_on_gpu;
  _replaced_batch_ids.clear();
  auto const originals = source.original_ids_by_position();
  for (std::size_t position = 0; position < _data_batches.size(); ++position) {
    if (!_data_batches[position]) { continue; }
    if (_data_batches[position]->get_batch_id() != originals[position]) {
      _replaced_batch_ids.emplace_back(position, originals[position]);
    }
  }
}

std::unique_ptr<pipelineable_operator_data>
pipelineable_operator_data::with_batches_preserving_rows(
  std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const
{
  auto replacement = std::make_unique<pipelineable_operator_data>(std::move(batches));
  replacement->adopt_row_identity(*this);
  return replacement;
}

//===--------------------------------------------------------------------===//
// partitioned_operator_data
//===--------------------------------------------------------------------===//

void partitioned_operator_data::adopt_partition_identity(partitioned_operator_data const& source)
{
  adopt_row_identity(source);
  _partition_idx = source._partition_idx;
}

std::unique_ptr<pipelineable_operator_data> partitioned_operator_data::with_batches_preserving_rows(
  std::vector<std::shared_ptr<::cucascade::data_batch>> batches) const
{
  auto replacement = std::make_unique<partitioned_operator_data>(std::move(batches));
  replacement->adopt_partition_identity(*this);
  return replacement;
}

const std::vector<std::shared_ptr<::cucascade::data_batch>>&
pipelineable_operator_data::get_data_batches() const
{
  return _data_batches;
}

std::shared_ptr<pipelineable_operator_data::readers::value_type const>
pipelineable_operator_data::share_prepared_reader(std::size_t index) const
{
  if (_prepared.empty()) return {};
  auto& slot = _prepared.at(index);
  if (auto* ro = std::get_if<readers::value_type>(&slot)) {
    // Allocation precedes the noexcept move. Failure leaves the input pinned.
    slot = std::make_shared<readers::value_type const>(std::move(*ro));
  }
  return std::get<shared_reader>(slot);
}

std::size_t pipelineable_operator_data::find_batch(cucascade::data_batch const* batch,
                                                   std::size_t hint) const
{
  if (hint < _data_batches.size() && _data_batches[hint].get() == batch) return hint;
  return std::ranges::find(_data_batches, batch, [](auto const& b) { return b.get(); }) -
         _data_batches.begin();
}

pipelineable_operator_data::readers::value_type const&
pipelineable_operator_data::read_output_batch(std::size_t index,
                                              pipelineable_operator_data const* input,
                                              readers& transient) const
{
  auto const& batch = _data_batches.at(index);
  if (!batch) throw std::invalid_argument("cannot read a null output batch");
  if (!_prepared.empty()) return prepared_reader(index);
  if (input && !input->_prepared.empty()) {
    auto const source = input->find_batch(batch.get(), index);
    if (source < input->_prepared.size()) return input->prepared_reader(source);
  }
  return transient.emplace_back(batch->to_read_only());
}

pipelineable_operator_data::readers pipelineable_operator_data::get_read_only_batches() const
{
  readers result;
  result.reserve(_data_batches.size());
  for (std::size_t i = 0; i < _data_batches.size(); ++i) {
    if (!_data_batches[i]) continue;
    if (_prepared.empty())
      result.push_back(_data_batches[i]->to_read_only());
    else
      result.push_back(prepared_reader(i));
  }
  return result;
}

std::unique_ptr<pipelineable_operator_data>
pipelineable_operator_data::forward_with_read_only_locks(std::optional<std::size_t> position) const
{
  return forward_with_read_only_locks(_data_batches, position);
}

std::unique_ptr<pipelineable_operator_data>
pipelineable_operator_data::forward_with_read_only_locks(
  std::vector<std::shared_ptr<::cucascade::data_batch>> batches,
  std::optional<std::size_t> position) const
{
  if (std::ranges::find(_data_batches, nullptr) != _data_batches.end() ||
      std::ranges::find(batches, nullptr) != batches.end())
    throw std::invalid_argument("cannot forward a null batch");
  auto output = std::make_unique<pipelineable_operator_data>(std::move(batches), position);
  output->_prepared.reserve(output->_data_batches.size());
  for (auto const& batch : output->_data_batches) {
    auto const index = output->_prepared.size();
    if (!_prepared.empty()) {
      auto const source = find_batch(batch.get(), index);
      if (source < _prepared.size()) {
        output->_prepared.emplace_back(share_prepared_reader(source));
        continue;
      }
    }
    // A repeated target may reuse a lock already acquired by this output.
    auto const previous = output->find_batch(batch.get(), 0);
    if (previous < index)
      output->_prepared.emplace_back(output->share_prepared_reader(previous));
    else
      output->_prepared.emplace_back(batch->to_read_only());
  }
  return output;
}

void pipelineable_operator_data::prepare_for_processing(
  const ::cucascade::memory::memory_space* requested_memory_space, ::cuda::stream_ref stream)
{
  remove_read_only_lock();

  std::vector<reader_slot> ro_batches;
  ro_batches.reserve(_data_batches.size());
  // The positions replaced before this call, as a retry's are: looked up once, not per clone.
  std::vector<bool> replaced(_data_batches.size());
  for (auto const& entry : _replaced_batch_ids) {
    replaced[entry.first] = true;
  }

  for (std::size_t position = 0; position < _data_batches.size(); ++position) {
    auto& batch = _data_batches[position];
    if (not batch) {
      throw sirius::internal_exception(
        "pipelineable_operator_data: null batch encountered during prepare_for_processing");
    }
    try {
      // An input the consumer reads itself is read-locked where it is: no conversion, no
      // cross-GPU clone.
      if (std::optional<pipeline::lock_and_prepare_batch_result> maybe_result =
            _materialize_on_gpu
              ? pipeline::lock_and_prepare_batch(
                  batch, requested_memory_space, stream, preparation_stop())
              : pipeline::lock_batch_in_place(batch, requested_memory_space, stream)) {
        std::visit(
          cucascade::utils::overloaded{
            [&ro_batches](pipeline::lock_to_existing_batch& result) {
              ro_batches.push_back(std::move(result.ro_lock));
            },
            [this, position, &batch, &ro_batches, &replaced](pipeline::lock_to_new_batch& result) {
              // result has returned a read_only accessor to a clone (for the case of
              // cross-GPU input/target_mem_space), so the ro_lock accessor here references
              // a different batch than `batch` from `_data_batches`. Update the vector so
              // _data_batches now holds the new updated batch, upholding the invariant
              // that _data_batches[i] is the batch underlying accessor
              // _prepared[i]. The first replacement keeps the original ID.
              if (!replaced[position]) {
                _replaced_batch_ids.emplace_back(position, batch->get_batch_id());
              }
              batch = std::move(result.new_batch);
              ro_batches.push_back(std::move(result.ro_lock));
            },
          },
          *maybe_result);
      } else {
        throw sirius::internal_exception(
          "pipelineable_operator_data: failed to lock batch {} for processing, state: {}",
          batch->get_batch_id(),
          static_cast<int>(batch->get_state()));
      }
    } catch (const rmm::out_of_memory&) {
      // A diagnostic that throws must not replace the exception being rethrown.
      log::log_noexcept([&] {
        SIRIUS_LOG_ERROR(
          "pipelineable_operator_data: OOM at batch {} preparing for processing, state: {}",
          batch->get_batch_id(),
          static_cast<int>(batch->get_state()));
      });
      throw;
    } catch (const sirius::wait_stopped& e) {
      // The query already failed or was cancelled; this task only stopped waiting for a batch.
      log::log_noexcept([&] {
        SIRIUS_LOG_DEBUG("pipelineable_operator_data: stopped preparing batch {}: {}",
                         batch->get_batch_id(),
                         e.what());
      });
      throw;
    } catch (const std::exception& e) {
      log::log_noexcept([&] {
        SIRIUS_LOG_ERROR(
          "pipelineable_operator_data: Unknown error at batch {} preparing for processing, "
          "state: {}: {}",
          batch->get_batch_id(),
          static_cast<int>(batch->get_state()),
          e.what());
      });
      throw;
    }
  }
  _prepared = std::move(ro_batches);
}

std::string sirius_physical_operator::get_name() const
{
  return SiriusPhysicalOperatorToString(type);
}

std::string sirius_physical_operator::to_string() const { return get_name() + params_to_string(); }

void sirius_physical_operator::print() const { std::cout << to_string() << std::endl; }

sirius::OrderPreservationType sirius_physical_operator::output_order() const
{
  const auto preservation = output_order_preservation();
  if (preservation != sirius::OrderPreservationType::INSERTION_ORDER) { return preservation; }

  const auto inputs = get_children();
  // A CTE's first child materializes a definition; only its consumer child produces the
  // enclosing plan's result. Do not let an ORDER BY inside an unused definition affect it.
  if (type == SiriusPhysicalOperatorType::CTE) {
    if (inputs.size() != 2) { throw internal_exception("CTE ordering requires two children"); }
    return inputs[1].get().output_order();
  }
  if (inputs.empty()) { return sirius::OrderPreservationType::INSERTION_ORDER; }
  if (inputs.size() != 1) {
    throw internal_exception("Order-preserving operator requires one output-driving child");
  }
  return inputs.front().get().output_order();
}

duckdb::vector<duckdb::const_reference<sirius_physical_operator>>
sirius_physical_operator::get_children() const
{
  duckdb::vector<duckdb::const_reference<sirius_physical_operator>> result;
  for (auto& child : children) {
    result.push_back(*child);
  }
  return result;
}
std::string_view sirius_physical_operator::input_port_for(
  sirius_physical_operator const& /*producer*/) const
{
  return "default";
}

MemoryBarrierType sirius_physical_operator::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  // Sorted batches are read as they arrive: from ORDER_BY, or from the SORT_KEY_SAMPLE that ends
  // its pipeline.
  return producer.type == SiriusPhysicalOperatorType::ORDER_BY ||
             producer.type == SiriusPhysicalOperatorType::SORT_KEY_SAMPLE
           ? MemoryBarrierType::PIPELINE
           : MemoryBarrierType::FULL;
}

//===--------------------------------------------------------------------===//
// Pipeline Construction
//===--------------------------------------------------------------------===//
void sirius_physical_operator::build_pipelines(pipeline::sirius_pipeline& current,
                                               pipeline::sirius_meta_pipeline& meta_pipeline)
{
  auto& state = meta_pipeline.get_state();
  if (is_sink()) {
    // Sink: build a pipeline. Leaf-sinks (scans) terminate their own one-operator pipeline.
    D_ASSERT(children.size() <= 1);

    // create_child_meta_pipeline pre-populates [*this] in the child_meta; source/sink
    // derive from operators[] in `is_ready`, so no set_pipeline_source here.

    // we create a new pipeline starting from the child (or just [*this] for leaf-sinks)
    auto& child_meta_pipeline = meta_pipeline.create_child_meta_pipeline(current, *this);
    if (!children.empty()) { child_meta_pipeline.build(*children[0]); }
  } else {
    // operator is not a sink! recurse in children
    if (children.empty()) {
      // source-leaf. Append: source-leaves land at operators[0] post-reverse.
      state.add_pipeline_operator(current, *this);
    } else {
      if (children.size() != 1) {
        throw internal_exception("Operator not supported in build_pipelines");
      }
      state.add_pipeline_operator(current, *this);
      children[0]->build_pipelines(current, meta_pipeline);
    }
  }
}

duckdb::vector<duckdb::const_reference<sirius_physical_operator>>
sirius_physical_operator::get_sources() const
{
  duckdb::vector<duckdb::const_reference<sirius_physical_operator>> result;
  if (is_sink()) {
    result.push_back(*this);
    return result;
  } else {
    if (children.empty()) {
      // source
      result.push_back(*this);
      return result;
    } else {
      if (children.size() != 1) {
        throw internal_exception("Operator not supported in get_sources");
      }
      return children[0]->get_sources();
    }
  }
}

void sirius_physical_operator::verify()
{
#ifdef DEBUG
  auto sources = get_sources();
  D_ASSERT(!sources.empty());
  for (auto& child : children) {
    child->verify();
  }
#endif
}

void sirius_physical_operator::add_port(std::string_view port_id, std::unique_ptr<port> p)
{
  // Insert into _ports_list in sorted order by src_pipeline->get_pipeline_id().
  // Using std::list so that all previously stored raw pointers remain valid.
  port* raw = p.get();
  auto insert_pos =
    std::lower_bound(_ports_list.begin(),
                     _ports_list.end(),
                     p,
                     [](const std::unique_ptr<port>& a, const std::unique_ptr<port>& b) {
                       size_t id_a = (a->src_pipeline) ? a->src_pipeline->get_pipeline_id() : 0;
                       size_t id_b = (b->src_pipeline) ? b->src_pipeline->get_pipeline_id() : 0;
                       return id_a < id_b;
                     });
  _ports_list.insert(insert_pos, std::move(p));
  ports[std::string(port_id)] = raw;
}

sirius_physical_operator::port* sirius_physical_operator::try_get_port(std::string_view port_id)
{
  auto it = ports.find(std::string(port_id));
  return it == ports.end() ? nullptr : it->second;
}

const sirius_physical_operator::port* sirius_physical_operator::try_get_port(
  std::string_view port_id) const
{
  auto it = ports.find(std::string(port_id));
  return it == ports.end() ? nullptr : it->second;
}

sirius_physical_operator::port* sirius_physical_operator::get_port(std::string_view port_id)
{
  if (auto* found = try_get_port(port_id); found != nullptr) { return found; }
  std::string ports_string = "";
  for (auto& [port_name, port_ptr] : ports) {
    ports_string += port_name + ", ";
  }
  throw internal_exception("Port " + std::string(port_id) + " not found in operator " + get_name() +
                           " existing ports are: " + ports_string);
}

void sirius_physical_operator::sink(const operator_data& output_data, ::cuda::stream_ref stream)
{
  auto& pipelineable_output = dynamic_cast<const pipelineable_operator_data&>(output_data);
  auto position             = pipelineable_output.get_position();
  if (position && pipelineable_output.get_data_batches().size() != 1) {
    throw internal_exception("Positioned publication requires exactly one output batch");
  }
  for (auto& batch : pipelineable_output.get_data_batches()) {
    for (auto& next_port_info : next_port_after_sink) {
      if (position) {
        next_port_info.next_operator->push_data_batch_at_position(
          next_port_info.next_operator_port_name, batch, *position);
      } else {
        next_port_info.next_operator->push_data_batch(next_port_info.next_operator_port_name,
                                                      batch);
      }
    }
  }
}

std::unique_ptr<operator_data> sirius_physical_operator::execute(const operator_data& input_data,
                                                                 ::cuda::stream_ref stream)
{
  // not doing anything for now
  return std::make_unique<pipelineable_operator_data>(
    std::vector<std::shared_ptr<::cucascade::data_batch>>{});
}

void sirius_physical_operator::on_input_batch_pushed(std::string_view /*port_id*/,
                                                     ::cucascade::data_batch& /*batch*/)
{
}

void sirius_physical_operator::push_data_batch_partitioned(
  std::string_view port_id, std::shared_ptr<cucascade::data_batch> batch, std::size_t partition_idx)
{
  auto* p = get_port(port_id);
  if (p && p->repo) {
    if (batch) { on_input_batch_pushed(port_id, *batch); }
    p->repo->add_data_batch(std::move(batch), partition_idx);
  }
}

void sirius_physical_operator::push_data_batch(std::string_view port_id,
                                               std::shared_ptr<::cucascade::data_batch> batch)
{
  auto* p = get_port(port_id);
  if (p && p->repo) {
    if (batch) { on_input_batch_pushed(port_id, *batch); }
    p->repo->add_data_batch(std::move(batch));
  }
}

void sirius_physical_operator::push_data_batch_at_position(
  std::string_view port_id,
  std::shared_ptr<::cucascade::data_batch> batch,
  std::size_t position,
  std::size_t partition_idx)
{
  auto* p = get_port(port_id);
  if (p && p->repo) {
    if (batch) { on_input_batch_pushed(port_id, *batch); }
    p->repo->add_data_batch_at_position(std::move(batch), position, partition_idx);
  }
}

void sirius_physical_operator::add_next_port_after_sink(next_port_info port_info)
{
  port_info.pseudo_sink_port_uuid = quent::now_v7();
  next_port_after_sink.push_back(port_info);
}

const std::vector<sirius_physical_operator::next_port_info>&
sirius_physical_operator::get_next_ports_after_sink() const
{
  return next_port_after_sink;
}

std::optional<task_creation_hint> sirius_physical_operator::get_next_task_hint()
{
  if (ports.empty()) { return std::nullopt; }

  // look at the input ports and see if there are any unfinished hard barriers
  auto unfinished_barrier = std::find_if(_ports_list.begin(), _ports_list.end(), [](const auto& p) {
    return p->type == MemoryBarrierType::FULL && p->src_pipeline &&
           !p->src_pipeline->is_pipeline_finished();
  });

  if (unfinished_barrier != _ports_list.end()) {
    auto* producer = &((*unfinished_barrier)->src_pipeline->get_operators()[0].get());
    return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
  }

  // if no unfinished barriers, then is this operator ready to create a task?
  if (std::all_of(_ports_list.begin(), _ports_list.end(), [](const auto& p) {
        if (!p->repo) { return true; }  // dependency-only port; not data-gating
        return (p->type != MemoryBarrierType::FULL && p->repo->total_size() > 0) ||
               (p->type == MemoryBarrierType::FULL && p->repo->total_size() > 0 &&
                p->src_pipeline && p->src_pipeline->is_pipeline_finished());
      })) {
    return task_creation_hint{TaskCreationHint::READY, this};
  }

  // if not scan from dependent pipelines
  auto unfinished_pipeline =
    std::find_if(_ports_list.begin(), _ports_list.end(), [](const auto& p) {
      return p->type != MemoryBarrierType::FULL && p->src_pipeline &&
             !p->src_pipeline->is_pipeline_finished();
    });

  if (unfinished_pipeline != _ports_list.end()) {
    auto* producer = &((*unfinished_pipeline)->src_pipeline->get_operators()[0].get());
    return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
  }

  // nothing to do
  return std::nullopt;
}

std::unique_ptr<operator_data> sirius_physical_operator::get_next_task_input_data()
{
  // take one data batch from each port and schedule a task (a task takes one data batch from each
  // port), do this repeatedly until all ports are empty
  std::vector<::std::shared_ptr<::cucascade::data_batch>> input_batch;
  std::optional<std::size_t> position;
  // The materialize flag covers the whole task input, so the input skips GPU materialization only
  // if every port that contributed a batch opted out (port::residency.materialize_inputs_on_gpu ==
  // false). One contributing port that wants its batches on the GPU makes the whole input
  // materialize. Ports that contributed nothing have no say.
  bool materialize_on_gpu = false;
  for (auto& [port_name, port_ptr] : ports) {
    if (!port_ptr->repo) { continue; }  // dependency-only port; nothing to pop
    // For Pipeline barrier: need at least one data batch in the port's repository
    // TODO: later on we will adjust to the new data repository interface in cuCascade
    auto [batch, batch_position] = port_ptr->repo->pop_next_data_batch_with_position();
    if (batch) {
      if (!input_batch.empty() && (position || batch_position)) {
        throw internal_exception("Cannot combine independent positioned inputs in one task");
      }
      position = batch_position;
      input_batch.push_back(std::move(batch));
      materialize_on_gpu = materialize_on_gpu || port_ptr->residency.materialize_inputs_on_gpu;
    }
  }
  if (input_batch.empty()) { return nullptr; }
  // Deferred columns are restored from GPU tables, so an operator that restores them takes its
  // input on the GPU whatever its ports ask for.
  if (!_port_directive.empty()) { materialize_on_gpu = true; }
  auto input = std::make_unique<pipelineable_operator_data>(input_batch, position);
  input->set_materialize_on_gpu(materialize_on_gpu);
  return input;
}

bool sirius_physical_operator::all_ports_empty()
{
  for (auto& [port_name, port_ptr] : ports) {
    if (!port_ptr->repo) { continue; }  // dependency-only port; always empty
    if (port_ptr->repo->total_size() != 0) { return false; }
  }
  return true;
}

bool sirius_physical_operator::is_source_pipeline_finished()
{
  for (auto& [port_name, port_ptr] : ports) {
    // A port with no src_pipeline cannot gate on an upstream pipeline — treat
    // it as non-blocking, mirroring get_next_task_hint()'s null guards. The
    // zero-task finish guard now calls this on source operators too
    //.
    if (port_ptr->src_pipeline && !port_ptr->src_pipeline->is_pipeline_finished()) { return false; }
  }
  return true;
}

bool sirius_physical_operator::has_full_barrier_from(const pipeline::sirius_pipeline* src) const
{
  for (auto& p : _ports_list) {
    if (p->src_pipeline.get() == src && p->type == MemoryBarrierType::FULL) { return true; }
  }
  return false;
}

std::shared_ptr<pipeline::sirius_pipeline> sirius_physical_operator::get_pipeline() const noexcept
{
  return _pipeline;
}

void sirius_physical_operator::set_pipeline(std::shared_ptr<pipeline::sirius_pipeline> pipeline)
{
  assert(pipeline != nullptr);
  _pipeline = std::move(pipeline);
}

expression_query_policy sirius_physical_operator::expression_policy() const noexcept
{
  return _pipeline ? _pipeline->get_operator_params().expression_policy()
                   : expression_query_policy{};
}

const sirius::operator_params& sirius_physical_operator::operator_options() const noexcept
{
  static const sirius::operator_params defaults;
  return _pipeline ? _pipeline->get_operator_params() : defaults;
}

bool sirius_physical_operator::like_swar_fastpath_enabled() const noexcept
{
  return _pipeline != nullptr && _pipeline->get_operator_params().like_swar_fastpath;
}

std::shared_ptr<expression_query_caches const> sirius_physical_operator::expression_caches()
  const noexcept
{
  return _pipeline != nullptr ? _pipeline->get_expression_query_caches() : nullptr;
}

telemetry::batch_telemetry_info sirius_physical_operator::batch_telemetry() const
{
  if (not _pipeline) { return {nullptr, quent::Uuid{}}; }
  return {_pipeline->get_telemetry_context(), _pipeline->pipeline_uuid()};
}

// implement get_all_ports
std::vector<std::string_view> sirius_physical_operator::get_port_ids()
{
  std::vector<std::string_view> result;
  for (auto& [port_name, port_ptr] : ports) {
    result.push_back(port_name);
  }
  return result;
}

}  // namespace op
}  // namespace sirius
