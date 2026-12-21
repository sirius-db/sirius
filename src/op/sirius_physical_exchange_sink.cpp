/*
 * Copyright 2026, Sirius Contributors.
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

#include "op/sirius_physical_exchange_sink.hpp"

#include "data/batch_positions.hpp"
#include "data/data_batch_utils.hpp"
#include "data/gpu_batch_handoff.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/wire.hpp"
#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "op/sort_equal_key_cut.hpp"
#include "sirius/exception.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>

#include <cucascade/data/data_batch.hpp>

#include <algorithm>
#include <exception>
#include <optional>
#include <utility>

namespace sirius::op {
namespace {

struct null_key_split {
  std::shared_ptr<cucascade::data_batch> null_keys;  ///< Rows with a NULL in a key column.
  std::shared_ptr<cucascade::data_batch> keyed;      ///< The other rows.
};

/// Splits @p batch by whether a row has a NULL in any of @p key_columns; nullopt when none does.
std::optional<null_key_split> split_null_keys(cucascade::read_only_data_batch const& batch,
                                              std::vector<int> const& key_columns,
                                              ::cuda::stream_ref stream,
                                              telemetry::batch_telemetry_info const& telemetry)
{
  auto const table = get_cudf_table_view(batch);
  auto const keys  = table.select(key_columns);
  if (!cudf::has_nulls(keys)) { return std::nullopt; }
  auto* space = batch.get_memory_space();
  if (space == nullptr) {
    throw sirius::internal_exception("exchange sink: the input batch is not resident");
  }
  auto const mr = space->get_default_allocator();
  auto keyed    = cudf::is_valid(keys.column(0), stream, mr);
  for (cudf::size_type k = 1; k < keys.num_columns(); ++k) {
    auto const valid = cudf::is_valid(keys.column(k), stream, mr);
    keyed            = cudf::binary_operation(keyed->view(),
                                   valid->view(),
                                   cudf::binary_operator::LOGICAL_AND,
                                   cudf::data_type{cudf::type_id::BOOL8},
                                   stream,
                                   mr);
  }
  auto const null_keys =
    cudf::unary_operation(keyed->view(), cudf::unary_operator::NOT, stream, mr);
  return null_key_split{
    make_data_batch(
      cudf::apply_boolean_mask(table, null_keys->view(), stream, mr), *space, stream, telemetry),
    make_data_batch(
      cudf::apply_boolean_mask(table, keyed->view(), stream, mr), *space, stream, telemetry)};
}

}  // namespace

sirius_physical_exchange_sink::sirius_physical_exchange_sink(
  duckdb::vector<sirius::logical_type> types,
  std::size_t estimated_cardinality,
  std::shared_ptr<exchange::exchange_service> service,
  exchange::stream_id stream,
  exchange_spec spec)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::EXCHANGE_SINK, std::move(types), estimated_cardinality),
    _service(std::move(service)),
    _stream(stream),
    _spec(std::move(spec))
{
  using mode = exchange_spec::mode;
  if (!_service) { throw sirius::invalid_input_exception("exchange sink: no exchange service"); }
  bool const keyed = _spec.routing == mode::hash || _spec.routing == mode::range;
  if (keyed == _spec.key_columns.empty()) {
    throw sirius::invalid_input_exception(
      "exchange sink: hash and range routing need key columns; broadcast and gather take none");
  }
  for (auto const key : _spec.key_columns) {
    if (key < 0 || static_cast<std::size_t>(key) >= this->types.size()) {
      throw sirius::invalid_input_exception(
        "exchange sink: key column {} of a {}-column input", key, this->types.size());
    }
  }
  if (!_spec.key_cast_types.empty() && _spec.key_cast_types.size() != _spec.key_columns.size()) {
    throw sirius::invalid_input_exception("exchange sink: {} cast types for {} key columns",
                                          _spec.key_cast_types.size(),
                                          _spec.key_columns.size());
  }
  if (_spec.routing == mode::range && (_spec.column_order.size() != _spec.key_columns.size() ||
                                       _spec.null_precedence.size() != _spec.key_columns.size())) {
    throw sirius::invalid_input_exception("exchange sink: range routing needs an order per key");
  }
  if (_spec.null_keys_to_every_worker && _spec.routing != mode::hash) {
    throw sirius::invalid_input_exception(
      "exchange sink: null keys go to every worker only in hash routing");
  }
  if (_spec.routing == mode::gather && _spec.target >= _service->world_size()) {
    throw sirius::invalid_input_exception(
      "exchange sink: gather to worker {} of {}", _spec.target, _service->world_size());
  }
  if (_spec.ordered && _spec.routing != mode::gather) {
    throw sirius::invalid_input_exception("exchange sink: only a gather is ordered");
  }
}

MemoryBarrierType sirius_physical_exchange_sink::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  if (producer.type == SiriusPhysicalOperatorType::HASH_GROUP_BY) {
    return MemoryBarrierType::PIPELINE;
  }
  return sirius_physical_operator::input_barrier_for(producer);
}

std::unique_ptr<operator_data> sirius_physical_exchange_sink::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  auto const& input   = dynamic_cast<const pipelineable_operator_data&>(input_data);
  auto const& handles = input.get_data_batches();
  // Idle reader construction skips nulls. Require the same dense input as
  // prepare_for_processing before pairing readers with their original owners.
  if (std::ranges::find(handles, nullptr) != handles.end())
    throw sirius::internal_exception("exchange sink: null input batch");
  std::vector<cucascade::read_only_data_batch> transient;
  auto const batches = input.read_only_batch_view(transient);
  std::vector<std::shared_ptr<cucascade::data_batch>> slices;
  std::vector<std::size_t> workers;
  bool row_to_every_worker = false;
  if (!batches.empty()) {
    std::lock_guard lock{_input_schema_mutex};
    if (!_input_schema) { _input_schema = cudf::empty_like(get_cudf_table_view(batches.front())); }
  }
  for (std::size_t b = 0; b < handles.size(); ++b) {
    // Nothing to send, and a range exchange's boundaries may not exist when no worker has rows.
    if (get_cudf_table_view(batches[b]).num_rows() == 0) { continue; }
    if (_spec.null_keys_to_every_worker && !row_to_every_worker &&
        !_every_worker_has_a_row.load(std::memory_order_acquire)) {
      auto* space = batches[b].get_memory_space();
      if (space == nullptr) {
        throw sirius::internal_exception("exchange sink: the input batch is not resident");
      }
      auto const first = cudf::slice(get_cudf_table_view(batches[b]), {0, 1}, stream);
      auto row         = make_data_batch(
        std::make_unique<cudf::table>(first.front(), stream, space->get_default_allocator()),
        *space,
        stream,
        batch_telemetry());
      for (exchange::worker_t r = 0; r < _service->world_size(); ++r) {
        slices.push_back(row);
        workers.push_back(r);
      }
      row_to_every_worker = true;
    }
    std::vector<std::shared_ptr<cucascade::data_batch>> routed;
    auto split = _spec.null_keys_to_every_worker
                   ? split_null_keys(batches[b], _spec.key_columns, stream, batch_telemetry())
                   : std::nullopt;
    if (!split) {
      routed = route(batches[b], handles[b], stream);
    } else {
      for (exchange::worker_t r = 0; r < _service->world_size(); ++r) {
        slices.push_back(split->null_keys);
        workers.push_back(r);
      }
      auto const keyed = split->keyed->to_read_only();
      if (get_cudf_table_view(keyed).num_rows() > 0) {
        routed = route(keyed, split->keyed, stream);
      }
    }
    for (exchange::worker_t r = 0; r < routed.size(); ++r) {
      if (!routed[r]) { continue; }
      slices.push_back(std::move(routed[r]));
      workers.push_back(r);
    }
  }
  // An ordered gather sends a batch under its position, which names one batch: MERGE_SORT emits
  // one per position, and what follows it in the pipeline keeps that.
  auto const position = _spec.ordered ? input.get_position() : std::nullopt;
  batch_positions::check_batch_count(position, slices.size());
  return std::make_unique<routed_operator_data>(std::move(slices), std::move(workers), position);
}

std::unique_ptr<cudf::table> sirius_physical_exchange_sink::empty_like_input() const
{
  std::lock_guard lock{_input_schema_mutex};
  if (!_input_schema) { return nullptr; }
  return cudf::empty_like(_input_schema->view());
}

std::vector<std::shared_ptr<cucascade::data_batch>> sirius_physical_exchange_sink::route(
  cucascade::read_only_data_batch const& batch,
  std::shared_ptr<cucascade::data_batch> const& handle,
  ::cuda::stream_ref stream)
{
  using mode         = exchange_spec::mode;
  auto const workers = _service->world_size();
  std::vector<std::shared_ptr<cucascade::data_batch>> slices(workers);
  auto* space = batch.get_memory_space();
  if (!space) throw sirius::internal_exception("exchange sink: the input batch is not resident");
  // Route once, before publishing to any destination. An unsliced projection
  // can still own the source's thread-bound read lock. Even self delivery and
  // the one-worker shortcut must not export that owner.
  auto const whole = [&]() {
    auto const& gpu = batch.get_data()->cast<cucascade::gpu_table_representation>();
    if (gpu.owns_table() && !exchange::is_sliced(gpu.get_table_view())) return handle;
    // execute() accepts CUDA's implicit default stream. Name that stream
    // explicitly at the producer boundary, where null means no stream.
    auto writer = stream.get() ? stream : ::cuda::stream_ref{cudaStreamLegacy};
    return gpu_handoff::copy_for_exchange(batch, *space, writer, batch_telemetry());
  };
  if (_spec.routing == mode::gather) {
    slices[_spec.target] = whole();
    return slices;
  }
  if (_spec.routing == mode::broadcast || workers == 1) {
    std::fill(slices.begin(), slices.end(), whole());
    return slices;
  }
  if (_spec.routing == mode::hash) {
    auto parts = gpu_partition_impl::hash_partition(batch,
                                                    _spec.key_columns,
                                                    _spec.key_cast_types,
                                                    static_cast<int>(workers),
                                                    stream,
                                                    *space,
                                                    batch_telemetry(),
                                                    _spec.hash_seed);
    for (std::size_t r = 0; r < parts.size(); ++r) {
      // Hash produces fresh tables, including empty partitions. Only these
      // need a row check. Whole-table routing may alias the locked input.
      if (get_cudf_table_view(*parts[r]).num_rows() != 0) slices[r] = std::move(parts[r]);
    }
    return slices;
  }

  // Range: the batch is sorted on the keys, so each worker's rows are one contiguous run. Worker i
  // starts at the first row not below boundary i - 1: a row equal to a boundary goes to the
  // higher worker, as SORT_PARTITION splits, and each run stays sorted. With equal-key fractions
  // the cut moves into the rows equal to the boundary, again as SORT_PARTITION splits: those rows
  // are equal on every key, so the run on either side stays sorted.
  auto const [boundaries, fractions] =
    _range_layout ? _range_layout->exchange() : sort_range_layout::exchange_cuts{};
  if (!boundaries) {
    throw sirius::internal_exception("exchange sink: range routing before its boundaries are set");
  }
  if (boundaries->num_rows() != static_cast<cudf::size_type>(workers) - 1 ||
      boundaries->num_columns() != static_cast<cudf::size_type>(_spec.key_columns.size())) {
    throw sirius::invalid_input_exception(
      "exchange sink: range boundaries must be {} rows of the {} key columns",
      workers - 1,
      _spec.key_columns.size());
  }
  bool const fractions_fit =
    fractions.empty() || (fractions.size() == static_cast<std::size_t>(workers) - 1 &&
                          std::all_of(fractions.begin(), fractions.end(), [](double fraction) {
                            return fraction >= 0 && fraction < 1;
                          }));
  if (!fractions_fit) {
    throw sirius::invalid_input_exception(
      "exchange sink: equal-key fractions must be one in [0, 1) for each of the {} boundaries",
      workers - 1);
  }
  auto const table  = get_cudf_table_view(batch);
  auto const keys   = table.select(_spec.key_columns);
  auto const starts = cudf::lower_bound(keys,
                                        boundaries->view(),
                                        _spec.column_order,
                                        _spec.null_precedence,
                                        stream,
                                        space->get_default_allocator());
  // With a fraction, also where the rows equal to each boundary end. Both searches are read
  // back after one wait for the stream.
  std::unique_ptr<cudf::column> ends;
  if (splits_equal_keys(fractions)) {
    ends = cudf::upper_bound(keys,
                             boundaries->view(),
                             _spec.column_order,
                             _spec.null_precedence,
                             stream,
                             space->get_default_allocator());
  }
  std::vector<cudf::size_type> split(workers - 1);
  std::vector<cudf::size_type> past(ends ? workers - 1 : 0);
  CUDF_CUDA_TRY(cudaMemcpyAsync(split.data(),
                                starts->view().data<cudf::size_type>(),
                                split.size() * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  if (ends) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(past.data(),
                                  ends->view().data<cudf::size_type>(),
                                  past.size() * sizeof(cudf::size_type),
                                  cudaMemcpyDeviceToHost,
                                  stream.get()));
  }
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  if (ends) {
    cut_within_equal_keys(split, past, fractions, batch_cut_offset(batch.get_batch_id()));
  }
  std::vector<cudf::size_type> bounds{0};
  for (auto const at : split) {
    bounds.push_back(at);
    bounds.push_back(at);
  }
  bounds.push_back(table.num_rows());
  auto const pieces = cudf::slice(table, bounds, stream);
  for (std::size_t r = 0; r < workers; ++r) {
    if (pieces[r].num_rows() == 0) { continue; }
    auto owned = std::make_unique<cudf::table>(pieces[r], stream, space->get_default_allocator());
    slices[r]  = make_data_batch(std::move(owned), *space, stream, batch_telemetry());
  }
  return slices;
}

void sirius_physical_exchange_sink::sink(const operator_data& input_data,
                                         ::cuda::stream_ref /*stream*/)
{
  auto const& routed  = dynamic_cast<const routed_operator_data&>(input_data);
  auto const& batches = routed.get_data_batches();
  auto const self     = _service->worker();
  auto const number   = routed.get_position();
  // A broadcast or NULL-key batch is one data_batch for every worker. This worker's copy lands in a
  // spillable repository, and a spilled batch can no longer be sent, so the peers go first: each
  // peer's send holds a read lock until its frames are staged. Order per destination is kept.
  for (std::size_t i = 0; i < batches.size(); ++i) {
    auto const to = static_cast<exchange::worker_t>(routed.destinations()[i]);
    if (to != self) { _service->send(_stream, to, batches[i], /*wait_for_room=*/true, number); }
  }
  for (std::size_t i = 0; i < batches.size(); ++i) {
    auto const to = static_cast<exchange::worker_t>(routed.destinations()[i]);
    if (to == self) { _service->send(_stream, to, batches[i], /*wait_for_room=*/true, number); }
  }
  // A routed result can still be discarded before publication. Mark the
  // build nonempty only after sending. Concurrent extra markers are harmless.
  if (_spec.null_keys_to_every_worker && !batches.empty()) {
    _every_worker_has_a_row.store(true, std::memory_order_release);
  }
}

std::size_t sirius_physical_exchange_sink::no_history_peak_memory_estimate(
  const input_stats& stats) const
{
  // First-run estimate only. A gather/broadcast may duplicate projected
  // columns, so allow a full output copy even for self delivery. The task
  // records the actual peak and raises its reservation floor on retry.
  using mode = exchange_spec::mode;
  if (_spec.routing == mode::gather || _spec.routing == mode::broadcast) return stats.bytes;
  return memory::saturating_mul(stats.bytes, _spec.null_keys_to_every_worker ? 3 : 2);
}

void sirius_physical_exchange_sink::on_finalize_operator()
{
  // A pre-closed streaming source can finalize this sink before set_pipeline() reaches it.
  // The plan already has parent links, and only a root sink lacks a paired source to report errors.
  bool const standalone = get_parent_op() == nullptr;
  std::exception_ptr first_error;
  auto const close_failed = [&](exchange::worker_t r, char const* reason) {
    if (standalone && !first_error) { first_error = std::current_exception(); }
    log::log_noexcept([&] {
      SIRIUS_LOG_WARN("exchange sink: stream {} not closed to worker {}: {}", _stream, r, reason);
    });
    try {
      _service->abort(exchange::query_of(_stream), reason);
    } catch (std::exception const& e) {
      log::log_noexcept(
        [&] { SIRIUS_LOG_WARN("exchange sink: stream {} not aborted: {}", _stream, e.what()); });
    } catch (...) {
      log::log_noexcept(
        [&] { SIRIUS_LOG_WARN("exchange sink: stream {} not aborted: unknown error", _stream); });
      if (!standalone) { throw; }
    }
  };
  auto const end_to = [&](exchange::worker_t r) {
    try {
      _service->close(_stream, r);
    } catch (std::exception const& e) {
      close_failed(r, e.what());
    } catch (...) {
      // A paired sink must not replace a non-standard exception with a generic abort.
      if (!standalone) { throw; }
      close_failed(r, "unknown error");
    }
  };
  if (_spec.routing == exchange_spec::mode::gather) {
    end_to(_spec.target);
  } else {
    for (exchange::worker_t r = 0; r < _service->world_size(); ++r) {
      end_to(r);
    }
  }
  if (first_error) { std::rethrow_exception(first_error); }
}

}  // namespace sirius::op
