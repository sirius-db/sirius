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
#include "exchange/exchange_service.hpp"
#include "exchange/wire.hpp"
#include "log/logging.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "sirius/exception.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>

#include <cucascade/data/data_batch.hpp>

#include <algorithm>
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
  bool const sorted = _spec.routing == mode::range || _spec.routing == mode::ghost;
  bool const keyed  = _spec.routing == mode::hash || sorted;
  if (keyed == _spec.key_columns.empty()) {
    throw sirius::invalid_input_exception(
      "exchange sink: hash, range and ghost routing need key columns; broadcast and gather "
      "take none");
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
  if (sorted && (_spec.column_order.size() != _spec.key_columns.size() ||
                 _spec.null_precedence.size() != _spec.key_columns.size())) {
    throw sirius::invalid_input_exception(
      "exchange sink: range and ghost routing need an order per key");
  }
  if (_spec.routing == mode::ghost) {
    if (_spec.key_columns.size() != 1 || _spec.column_order[0] != cudf::order::ASCENDING ||
        this->types[_spec.key_columns[0]].id() != sirius::type_id::BIGINT) {
      throw sirius::invalid_input_exception(
        "exchange sink: ghost routing takes one ascending BIGINT key");
    }
    if (_spec.preceding < 0 || _spec.following < 0) {
      throw sirius::invalid_input_exception(
        "exchange sink: ghost routing takes offsets of 0 or more, not {} PRECEDING and {} "
        "FOLLOWING",
        _spec.preceding,
        _spec.following);
    }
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

void sirius_physical_exchange_sink::set_range_boundaries(
  std::shared_ptr<cudf::table const> boundaries)
{
  auto const workers = static_cast<cudf::size_type>(_service->world_size());
  if (!boundaries || boundaries->num_rows() != workers - 1 ||
      boundaries->num_columns() != static_cast<cudf::size_type>(_spec.key_columns.size())) {
    throw sirius::invalid_input_exception(
      "exchange sink: range boundaries must be {} rows of the {} key columns",
      workers - 1,
      _spec.key_columns.size());
  }
  if (_spec.routing == exchange_spec::mode::ghost && workers > 1) {
    auto const keys = boundaries->view().column(0);
    if (keys.type().id() != cudf::type_id::INT64 || keys.has_nulls()) {
      throw sirius::invalid_input_exception(
        "exchange sink: ghost boundaries must be BIGINT keys without NULLs");
    }
    // Boundary i ends worker i's range and starts worker i + 1's. The frames of a worker below
    // this one reach `following` past the end of its range, those of a worker above it from
    // `preceding` before the start of its range: route() cuts at the boundaries moved that far.
    std::vector<std::int64_t> reach(workers - 1);
    auto const bytes = reach.size() * sizeof(std::int64_t);
    CUDF_CUDA_TRY(
      cudaMemcpy(reach.data(), keys.data<std::int64_t>(), bytes, cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < reach.size(); ++i) {
      bool const past_limit = i < _service->worker()
                                ? __builtin_add_overflow(reach[i], _spec.following, &reach[i])
                                : __builtin_sub_overflow(reach[i], _spec.preceding, &reach[i]);
      if (past_limit) {
        throw sirius::invalid_input_exception(
          "exchange sink: a ghost offset carries boundary {} past the limits of BIGINT", i);
      }
    }
    auto moved = std::make_unique<cudf::table>(boundaries->view());
    CUDF_CUDA_TRY(cudaMemcpy(moved->mutable_view().column(0).data<std::int64_t>(),
                             reach.data(),
                             bytes,
                             cudaMemcpyHostToDevice));
    boundaries = std::move(moved);
  }
  std::lock_guard lock{_boundaries_mutex};
  _boundaries = std::move(boundaries);
}

std::unique_ptr<operator_data> sirius_physical_exchange_sink::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  auto const& input   = dynamic_cast<const pipelineable_operator_data&>(input_data);
  auto const& handles = input.get_data_batches();
  auto const batches  = input.get_read_only_batches();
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
      if (!routed[r] || get_cudf_table_view(*routed[r]).num_rows() == 0) { continue; }
      slices.push_back(std::move(routed[r]));
      workers.push_back(r);
    }
  }
  // Only now: a task rescheduled after an OOM above must send its row again. Two tasks racing
  // may both send one, which is harmless.
  if (row_to_every_worker) { _every_worker_has_a_row.store(true, std::memory_order_release); }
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
  // The transport sends whole buffers: a sliced batch going to a peer is copied here, once,
  // under the task's reservation, rather than by the transport once per peer.
  auto const whole = [&]() -> std::shared_ptr<cucascade::data_batch> {
    auto const view = get_cudf_table_view(batch);
    if (!exchange::is_sliced(view)) { return handle; }
    auto* space = batch.get_memory_space();
    auto owned  = std::make_unique<cudf::table>(view, stream, space->get_default_allocator());
    return make_data_batch(std::move(owned), *space, stream, batch_telemetry());
  };
  if (_spec.routing == mode::gather) {
    slices[_spec.target] = _spec.target == _service->worker() ? handle : whole();
    return slices;
  }
  // A world of one has no other worker to send a ghost row to.
  if (_spec.routing == mode::ghost && workers == 1) { return slices; }
  if (_spec.routing == mode::broadcast || workers == 1) {
    // Each worker's transport copies what it sends; this worker keeps the batch itself.
    std::fill(slices.begin(), slices.end(), workers == 1 ? handle : whole());
    return slices;
  }
  auto* space = batch.get_memory_space();
  if (space == nullptr) {
    throw sirius::internal_exception("exchange sink: the input batch is not resident");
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
      slices[r] = std::move(parts[r]);
    }
    return slices;
  }

  // Range: the batch is sorted on the keys, so each worker's rows are one contiguous run. Worker i
  // starts at the first row not below boundary i - 1: a row equal to a boundary goes to the
  // higher worker, as SORT_PARTITION splits, and each run stays sorted.
  std::shared_ptr<cudf::table const> boundaries;
  {
    std::lock_guard lock{_boundaries_mutex};
    boundaries = _boundaries;
  }
  if (!boundaries) {
    throw sirius::internal_exception("exchange sink: range routing before its boundaries are set");
  }
  auto const table  = get_cudf_table_view(batch);
  auto const starts = cudf::lower_bound(table.select(_spec.key_columns),
                                        boundaries->view(),
                                        _spec.column_order,
                                        _spec.null_precedence,
                                        stream,
                                        space->get_default_allocator());
  std::vector<cudf::size_type> split(workers - 1);
  CUDF_CUDA_TRY(cudaMemcpyAsync(split.data(),
                                starts->view().data<cudf::size_type>(),
                                split.size() * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  std::vector<cudf::size_type> bounds;
  if (_spec.routing == mode::ghost) {
    if (table.column(_spec.key_columns[0]).has_nulls()) {
      throw sirius::invalid_input_exception("exchange sink: ghost routing takes no NULL keys");
    }
    // Ghost: the boundaries were moved by the frame's offsets when they were set. A lower worker's
    // frames reach the rows before its cut and a higher worker's the rows from its cut on, so a
    // row can go to several workers. None goes to this one.
    auto const self = _service->worker();
    for (std::size_t r = 0; r < workers; ++r) {
      bounds.push_back(r <= self ? 0 : split[r - 1]);
      bounds.push_back(r < self ? split[r] : r == self ? 0 : table.num_rows());
    }
  } else {
    bounds.push_back(0);
    for (auto const at : split) {
      bounds.push_back(at);
      bounds.push_back(at);
    }
    bounds.push_back(table.num_rows());
  }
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
}

std::size_t sirius_physical_exchange_sink::no_history_peak_memory_estimate(
  const input_stats& stats) const
{
  // Hash and range hold a partitioned copy beside their input, and a NULL-key split one more
  // before it; broadcast and gather send the input itself.
  using mode        = exchange_spec::mode;
  bool const splits = _spec.routing == mode::hash || _spec.routing == mode::range;
  // A ghost slice is small under a narrow frame; a wide one copies the batch for every peer.
  if (_spec.routing == mode::ghost) { return stats.bytes * _service->world_size(); }
  if (!splits) { return 0; }
  return stats.bytes * (_spec.null_keys_to_every_worker ? 3 : 2);
}

void sirius_physical_exchange_sink::on_finalize_operator()
{
  // Every worker is told, even after a close to another fails. A failed close aborts the query on
  // every worker, so no receiver waits for an end that will not come; rethrowing instead would
  // leave this pipeline half finalized.
  auto const end_to = [this](exchange::worker_t r) {
    try {
      _service->close(_stream, r);
    } catch (std::exception const& e) {
      SIRIUS_LOG_WARN("exchange sink: stream {} not closed to worker {}: {}", _stream, r, e.what());
      try {
        _service->abort(exchange::query_of(_stream), e.what());
      } catch (std::exception const& abort_error) {
        SIRIUS_LOG_WARN("exchange sink: stream {} not aborted: {}", _stream, abort_error.what());
      }
    }
  };
  if (_spec.routing == exchange_spec::mode::gather) {
    end_to(_spec.target);
    return;
  }
  for (exchange::worker_t r = 0; r < _service->world_size(); ++r) {
    end_to(r);
  }
}

}  // namespace sirius::op
