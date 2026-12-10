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

#include "exec/streaming_fragment.hpp"

#include "data/data_batch_utils.hpp"
#include "exchange/fragment_edges.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"
#include "sirius_engine.hpp"
#include "sirius_interface.hpp"  // sirius_prepared_statement_data

#include <cudf/types.hpp>

#include <duckdb/main/query_result.hpp>

#include <algorithm>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace sirius::exec {

namespace {

constexpr const char* kFragmentQueryLabel = "sirius_streaming_fragment";

// Whether a body the caller built sends on the exchange from inside: the plans of one process
// as one fragment have each plan's sink under the source that reads it, and the fragment's
// spec states none of them as its output.
bool holds_exchange_sink(const sirius::op::sirius_physical_operator& node)
{
  if (node.type == sirius::op::SiriusPhysicalOperatorType::EXCHANGE_SINK) { return true; }
  return std::ranges::any_of(node.children,
                             [](auto const& child) { return holds_exchange_sink(*child); });
}

// Per-key cuDF cast type so independently planned senders hash the same logical value.
// Planners may bind a column to INT32 in one fragment and INT64 in another, and cuDF murmur3
// hashes bytes, so matching keys would otherwise land in different partitions.
cudf::data_type derive_key_cast_type(const sirius::logical_type& t)
{
  switch (t.id()) {
    case sirius::type_id::TINYINT:
    case sirius::type_id::SMALLINT:
    case sirius::type_id::INTEGER:
    // HUGEINT's DECIMAL128 carrier hashes 16 bytes; its INT64 wrap matches a BIGINT key exactly for
    // every value a BIGINT can equal, and equal out-of-range values still wrap alike.
    case sirius::type_id::HUGEINT: return cudf::data_type{cudf::type_id::INT64};
    case sirius::type_id::BIGINT:
    case sirius::type_id::BOOLEAN:
    case sirius::type_id::VARCHAR:
    // A host states one type for a DATE or DOUBLE key on every sender, so they hash as they are.
    case sirius::type_id::DATE:
    case sirius::type_id::DOUBLE: return cudf::data_type{cudf::type_id::EMPTY};
    case sirius::type_id::DECIMAL: return cudf::data_type{cudf::type_id::FLOAT64};
    default:
      throw sirius::invalid_input_exception(
        "streaming_fragment: unsupported partition key type — only integer, boolean, varchar, "
        "date, double, and decimal columns may be used as hash partition keys");
  }
}

// Fill partition_spec::key_cast_types when the caller left it empty.
void normalize_key_cast_types(op::partition_spec& spec,
                              const duckdb::vector<sirius::logical_type>& output_types)
{
  if (!spec.key_cast_types.empty()) { return; }
  spec.key_cast_types = hash_key_cast_types(spec.key_columns, output_types);
}

duckdb::shared_ptr<duckdb::PreparedStatementData> synthesize_prepared(
  const duckdb::vector<sirius::logical_type>& types)
{
  auto prepared =
    duckdb::make_shared_ptr<duckdb::PreparedStatementData>(duckdb::StatementType::SELECT_STATEMENT);
  prepared->types = sirius::to_duckdb_vec(types);
  prepared->names.reserve(types.size());
  for (duckdb::idx_t i = 0; i < types.size(); ++i) {
    prepared->names.emplace_back("col_" + std::to_string(i));
  }
  return prepared;
}

}  // namespace

std::vector<cudf::data_type> hash_key_cast_types(
  const std::vector<int>& key_columns, const duckdb::vector<sirius::logical_type>& output_types)
{
  std::vector<cudf::data_type> cast_types;
  cast_types.reserve(key_columns.size());
  for (int key : key_columns) {
    // The sink checks key ranges too, but is constructed after this; a bad key would index
    // output_types first.
    if (key < 0 || static_cast<std::size_t>(key) >= output_types.size()) {
      throw sirius::invalid_input_exception("streaming_fragment: partition key column " +
                                            std::to_string(key) + " is out of range for a " +
                                            std::to_string(output_types.size()) + "-column output");
    }
    cast_types.push_back(derive_key_cast_type(output_types[key]));
  }
  return cast_types;
}

namespace {

duckdb::SiriusContext& sirius_context_of(duckdb::ClientContext& context)
{
  auto sirius_ctx = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  if (sirius_ctx == nullptr) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: Sirius is not registered on this connection");
  }
  return *sirius_ctx;
}

}  // namespace

streaming_fragment::streaming_fragment(duckdb::ClientContext& context, fragment_spec spec)
  : _context(context), _spec(std::move(spec))
{
  if (static_cast<bool>(_spec.plan_source) == static_cast<bool>(_spec.operators)) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: exactly one of a plan source and an operator source is required");
  }
  exchange::validate_fragment_edges(_spec);
  if (_spec.partitioning.has_value() && _spec.outputs.size() < 2) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: a partition spec needs at least two output streams; this fragment has " +
      std::to_string(_spec.outputs.size()));
  }
  if (_spec.outputs.size() > 1 && !_spec.partitioning.has_value()) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: " + std::to_string(_spec.outputs.size()) +
      " output streams need a partition spec; a gather fragment has exactly one");
  }

  for (auto id : _spec.outputs) {
    if (_output_repos.count(id) != 0) {
      throw sirius::invalid_input_exception("streaming_fragment: duplicate output stream id " +
                                            std::to_string(id));
    }
    _output_repos[id] = std::make_shared<cucascade::shared_data_repository>();
  }
}

streaming_fragment::~streaming_fragment()
{
  if (_driver.joinable()) {
    request_stop(query_group_stop{std::make_exception_ptr(sirius::invalid_input_exception(
                                    "streaming_fragment: destroyed while it ran")),
                                  false});
    _driver.join();
  }
}

void streaming_fragment::require_built(const char* what) const
{
  auto const current = _phase.load();
  if (current == phase::declared || current == phase::build_failed) {
    throw sirius::invalid_input_exception(std::string("streaming_fragment: ") + what +
                                          " requires build()");
  }
}

void streaming_fragment::poison_outputs(std::exception_ptr cause) noexcept
{
  for (auto id : _spec.outputs) {
    try {
      _session.fail_output(id, cause);
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
  }
}

void streaming_fragment::register_sources()
{
  auto catalog = catalog_for(_context);
  for (const auto& [id, input] : _spec.inputs) {
    auto* built = catalog->get(id).built;
    if (built == nullptr) {
      // Declared but unread would hang. Fail here.
      throw sirius::invalid_input_exception("streaming_fragment: input stream " +
                                            std::to_string(id) +
                                            " was declared but the plan does not read it");
    }
    // Nothing in this process feeds an exchange source, so the session has no part in it.
    if (input.exchange) { continue; }
    _session.add_source(id, built->Cast<op::sirius_physical_streaming_source>());
  }
}

duckdb::unique_ptr<op::sirius_physical_operator> streaming_fragment::make_streaming_sink(
  duckdb::unique_ptr<op::sirius_physical_operator> subtree)
{
  auto types       = subtree->types;
  auto cardinality = subtree->estimated_cardinality;
  _sink_types      = types;

  std::vector<std::shared_ptr<cucascade::shared_data_repository>> sink_repos;
  sink_repos.reserve(_spec.outputs.size());
  for (auto id : _spec.outputs) {
    sink_repos.push_back(_output_repos.at(id));
  }

  duckdb::unique_ptr<op::sirius_physical_streaming_sink> sink;
  if (_spec.partitioning.has_value()) {
    normalize_key_cast_types(*_spec.partitioning, types);
    sink = duckdb::make_uniq<op::sirius_physical_streaming_sink>(
      std::move(types), cardinality, std::move(sink_repos), *_spec.partitioning);
  } else {
    sink = duckdb::make_uniq<op::sirius_physical_streaming_sink>(
      std::move(types), cardinality, sink_repos.front());
  }
  sink->children.push_back(std::move(subtree));
  _session.add_sink(_spec.outputs, *sink);
  return sink;
}

duckdb::unique_ptr<op::sirius_physical_operator> streaming_fragment::make_exchange_sink(
  duckdb::unique_ptr<op::sirius_physical_operator> subtree)
{
  _sink_types = subtree->types;
  return exchange::make_fragment_sink(_spec, std::move(subtree));
}

duckdb::unique_ptr<op::sirius_physical_operator> streaming_fragment::make_result_collector(
  duckdb::unique_ptr<op::sirius_physical_operator> subtree,
  duckdb::shared_ptr<duckdb::PreparedStatementData> prepared)
{
  if (!prepared) { prepared = synthesize_prepared(subtree->types); }
  // The collector decodes GPU output with prepared->types; a mismatch would misread it.
  _sink_types = sirius::from_duckdb_vec(prepared->types);
  if (!std::equal(
        _sink_types.begin(), _sink_types.end(), subtree->types.begin(), subtree->types.end())) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: prepared result types do not match the physical plan's " +
      std::to_string(subtree->types.size()) + " output column(s)");
  }

  _result_plan = duckdb::make_shared_ptr<sirius::sirius_prepared_statement_data>(
    std::move(prepared), std::move(subtree));
  return duckdb::make_uniq_base<op::sirius_physical_result_collector,
                                op::sirius_physical_materialized_collector>(*_result_plan,
                                                                            _context);
}

void streaming_fragment::build()
{
  if (_phase == phase::build_failed) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: a failed build() cannot be retried; create a new fragment");
  }
  if (_phase != phase::declared) {
    throw sirius::invalid_input_exception("streaming_fragment: already built");
  }

  duckdb::shared_ptr<stream_bind_catalog> catalog;
  // Only bind and create_plan read these ids. Erase them on every exit so no stale binding
  // reaches the next fragment on this connection.
  auto erase_declared = [&]() noexcept {
    if (!catalog) { return; }
    for (const auto& [id, _] : _spec.inputs) {
      try {
        catalog->erase(id);
      } catch (...) {  // NOLINT(bugprone-empty-catch)
      }
    }
  };

  try {
    auto& sirius_ctx = sirius_context_of(_context);
    catalog          = catalog_for(_context);
    // declare() replaces any earlier binding of the id.
    for (const auto& [id, input] : _spec.inputs) {
      catalog->declare(id,
                       stream_input_binding{input.names,
                                            input.types,
                                            std::make_shared<cucascade::shared_data_repository>(),
                                            input.expected_senders,
                                            nullptr,
                                            input.estimated_rows,
                                            exchange::bind_fragment_input(_spec, input)});
    }

    bound_plan bound;
    if (_spec.plan_source) {
      bound = _spec.plan_source(_context);
      if (!bound.plan) {
        throw sirius::invalid_input_exception("streaming_fragment: plan source produced no plan");
      }
    }

    duckdb::unique_ptr<op::sirius_physical_operator> subtree;
    {
      // create_plan, and a scan the caller built, read the pinned-table registry, which only the
      // slot keeps stable. run() opens the window and compares this epoch to detect a stale plan.
      // Planning access, as on the transparent path: it keeps pins and unpins out and lets other
      // fragments run, the members of this one's group among them.
      duckdb::SiriusContext::SlotGuard plan_slot(
        sirius_ctx, _context, sirius::exec::query_admission::access::planning);
      _planned_pin_epoch = sirius_ctx.get_scan_manager().pin_registry_epoch();
      if (_spec.operators) {
        subtree = _spec.operators(_context);
        if (!subtree) {
          throw sirius::invalid_input_exception(
            "streaming_fragment: operator source produced no operator");
        }
        _sinks_in_body = holds_exchange_sink(*subtree);
      } else {
        sirius::planner::sirius_physical_plan_generator generator(_context);
        // A fragment publishes cuDF batches directly; it has no DuckDB host exporter.
        generator.contract_provenance.host_export_available = false;
        subtree = generator.create_plan(std::move(bound.plan));
      }
    }

    _plan_root = _spec.exchange_output ? make_exchange_sink(std::move(subtree))
                 : is_result()
                   ? make_result_collector(std::move(subtree), std::move(bound.prepared))
                   : make_streaming_sink(std::move(subtree));
    register_sources();
  } catch (...) {
    // The session keeps partial registrations, so the fragment is single-shot.
    _phase = phase::build_failed;
    erase_declared();
    throw;
  }
  erase_declared();
  _phase = phase::built;
}

void streaming_fragment::start()
{
  require_built("start()");
  switch (_phase.load()) {
    case phase::built: break;
    case phase::run_failed:
      throw sirius::invalid_input_exception(
        "streaming_fragment: a previous run() failed; create a new fragment");
    case phase::running:
      throw sirius::invalid_input_exception("streaming_fragment: already running");
    default: throw sirius::invalid_input_exception("streaming_fragment: already run");
  }
  // Waiting on an open input would hold the query window, and so every other query on this
  // engine, until another thread closed it.
  for (auto id : _session.input_streams()) {
    if (!_session.input_closed(id)) {
      throw sirius::invalid_input_exception(
        "streaming_fragment: run() needs every input closed first; input stream " +
        std::to_string(id) + " is still open");
    }
  }

  // The switch above reports the state; the CAS catches a concurrent start().
  auto expected = phase::built;
  if (!_phase.compare_exchange_strong(expected, phase::running)) {
    throw sirius::invalid_input_exception("streaming_fragment: already running");
  }
  try {
    if (_spec.group) {
      auto& groups = sirius_context_of(_context).query_groups();
      try {
        _member = groups.join(_spec.group->id, _spec.group->options);
      } catch (...) {
        // Refused because the host ended the query: the run is cancelled, as a member's is, and
        // not a failure for the query's other workers.
        if (groups.ended_normally(_spec.group->id)) {
          std::lock_guard lock(_stop_mutex);
          _stop = query_group_stop{std::current_exception(), true};
        }
        throw;
      }
      if (_spec.edges) { _member->uses_exchange(_spec.edges->service, _spec.edges->query); }
    }
    _driver = std::thread([this] { drive(); });
  } catch (...) {
    end_failed(fail_outputs(std::current_exception()));
    throw;
  }
}

void streaming_fragment::drive()
{
  std::optional<duckdb::SiriusContext::StandaloneQueryScope> window;
  try {
    auto& sirius_ctx = sirius_context_of(_context);
    sirius::exec::query_admission::permit member_permit;
    if (_member) {
      _member->on_stop([this](const query_group_stop& stop) { request_stop(stop); });
      member_permit = _member->await_admission();
    }
    // A stop that came before this thread's first statement: that statement cleared the
    // connection's interrupt.
    if (stop_requested()) {
      throw sirius::invalid_input_exception("streaming_fragment: stopped before it ran");
    }
    if (_member) {
      window.emplace(sirius_ctx, _context, kFragmentQueryLabel, std::move(member_permit));
    } else {
      window.emplace(sirius_ctx, _context, kFragmentQueryLabel);
    }
    if (sirius_ctx.get_scan_manager().pin_registry_epoch() != _planned_pin_epoch) {
      throw sirius::invalid_input_exception(
        "streaming_fragment: a table was pinned or unpinned between build() and run(); "
        "create a new fragment");
    }
    _engine =
      std::make_unique<sirius::sirius_engine>(_context, window->query_id(), kFragmentQueryLabel);
    _engine->initialize(std::move(_plan_root));
    _engine->execute();
    exchange::settle_fragment_sends(_spec, _sinks_in_body);
    if (is_result()) { _result = _engine->get_result(); }
    // finish() closes the window, before the member retires, here as on a failure.
    std::move(*window).finish();
    if (_result && _result->HasError()) { _result->ThrowError(); }
  } catch (...) {
    // Fail every output before the window closes. Otherwise a peer in wait() blocks forever.
    auto const error = fail_outputs(std::current_exception());
    // Close the window before the member retires: the group may release its permit then.
    window.reset();
    end_failed(error);
    return;
  }
  _phase = phase::ran;
  if (_member) { _member->retire(nullptr); }
}

std::exception_ptr streaming_fragment::fail_outputs(std::exception_ptr error) noexcept
{
  // A stop is why the run failed, whatever the engine raised when it was interrupted.
  auto const stop = stop_requested();
  if (stop && stop->cause) { error = stop->cause; }
  poison_outputs(error);
  exchange::abort_fragment_query(_spec, error, stop && stop->normal_end);
  _result.reset();
  return error;
}

void streaming_fragment::end_failed(std::exception_ptr error) noexcept
{
  auto const stop = stop_requested();
  _run_cancelled  = stop && stop->normal_end;
  if (!_run_cancelled) { _run_error = std::move(error); }
  _phase = phase::run_failed;
  if (_member) { _member->retire(_run_error); }
}

void streaming_fragment::request_stop(const query_group_stop& stop) noexcept
{
  try {
    {
      std::lock_guard lock(_stop_mutex);
      if (!_stop) { _stop = stop; }
    }
    _context.Interrupt();
    exchange::abort_fragment_query(
      _spec,
      stop.cause
        ? stop.cause
        : std::make_exception_ptr(sirius::invalid_input_exception("streaming_fragment: stopped")),
      stop.normal_end);
  } catch (...) {  // NOLINT(bugprone-empty-catch) best effort: the run ends at its next check
  }
}

std::optional<query_group_stop> streaming_fragment::stop_requested() const
{
  std::lock_guard lock(_stop_mutex);
  return _stop;
}

fragment_outcome streaming_fragment::wait()
{
  auto const current = _phase.load();
  if (current == phase::declared || current == phase::build_failed || current == phase::built) {
    throw sirius::invalid_input_exception("streaming_fragment: wait() requires start()");
  }
  std::lock_guard lock(_wait_mutex);
  if (_driver.joinable()) { _driver.join(); }
  if (_run_error) { std::rethrow_exception(_run_error); }
  return _run_cancelled ? fragment_outcome::cancelled : fragment_outcome::completed;
}

void streaming_fragment::run()
{
  start();
  if (wait() == fragment_outcome::cancelled) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: the run was cancelled at the end of its query");
  }
}

std::size_t streaming_fragment::relay_from(streaming_fragment& source,
                                           stream_id_t source_stream_id,
                                           stream_id_t input_stream_id,
                                           sender_id_t sender_id)
{
  require_built("relay_from()");
  auto const source_phase = source._phase.load();
  if (source_phase == phase::declared || source_phase == phase::build_failed) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: relay_from() requires the source fragment to have been built");
  }
  if (source_phase == phase::run_failed) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: relay_from() source fragment's run() failed; its output is poisoned");
  }
  if (source_phase != phase::ran) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: relay_from() requires the source fragment to have run — call "
      "source.run() first, otherwise an empty stream is indistinguishable from a finished one "
      "and the input would be closed early");
  }
  if (_phase != phase::built) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: relay_from() must run before this fragment's run()");
  }
  if (&source._context != &_context) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: relay_from() requires both fragments to share a ClientContext");
  }
  if (source.is_result()) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: relay source has no output streams — a result fragment produces a "
      "QueryResult via take_result(), not a relayable stream");
  }

  auto declared_it = _spec.inputs.find(input_stream_id);
  if (declared_it == _spec.inputs.end()) {
    throw sirius::invalid_input_exception("streaming_fragment: relay target input stream " +
                                          std::to_string(input_stream_id) +
                                          " was never declared on this fragment");
  }
  const auto& declared_senders = declared_it->second.expected_senders;
  if (!declared_senders.empty() && declared_senders.count(sender_id) == 0) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: sender " + std::to_string(sender_id) +
      " is not in the expected set for input stream " + std::to_string(input_stream_id));
  }

  {
    const auto& declared = declared_it->second.types;
    const auto& produced = source.sink_types();
    if (produced.size() != declared.size()) {
      throw sirius::invalid_input_exception(
        "streaming_fragment: relay into stream " + std::to_string(input_stream_id) + " expects " +
        std::to_string(declared.size()) + " declared columns but the source sink produces " +
        std::to_string(produced.size()));
    }
    for (std::size_t i = 0; i < declared.size(); ++i) {
      if (produced[i] != declared[i]) {
        throw sirius::invalid_input_exception(
          "streaming_fragment: relay into stream " + std::to_string(input_stream_id) + " column " +
          std::to_string(i) + " is declared " + declared[i].to_string() +
          " but the source sink produces " + produced[i].to_string());
      }
    }
  }

  std::size_t moved = 0;
  while (auto batch = source._session.pull(source_stream_id)) {
    if (!_session.push(input_stream_id, *batch)) {
      throw sirius::invalid_input_exception("streaming_fragment: input stream " +
                                            std::to_string(input_stream_id) +
                                            " refused a batch; it had already ended");
    }
    ++moved;
  }
  _session.close_input(input_stream_id, sender_id);
  return moved;
}

void streaming_fragment::close_input(stream_id_t id, sender_id_t sender)
{
  require_built("close_input()");
  _session.close_input(id, sender);
}

std::optional<std::shared_ptr<cucascade::data_batch>> streaming_fragment::pull(stream_id_t id)
{
  require_built("pull()");
  // After a failed run() the outputs are poisoned, so pulling rethrows the cause.
  auto const current = _phase.load();
  if (current != phase::ran && current != phase::run_failed) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: pull() requires run() first, otherwise an empty stream is "
      "indistinguishable from a finished one");
  }
  return _session.pull(id);
}

bool streaming_fragment::drained(stream_id_t id) const
{
  require_built("drained()");
  return _session.drained(id);
}

duckdb::unique_ptr<duckdb::QueryResult> streaming_fragment::take_result()
{
  if (!is_result()) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: take_result() is only valid on a fragment with no output streams");
  }
  if (_phase != phase::ran) {
    throw sirius::invalid_input_exception(
      "streaming_fragment: run() must complete before take_result()");
  }
  if (!_result) {
    throw sirius::invalid_input_exception("streaming_fragment: the result was already taken");
  }
  return std::move(_result);
}

const duckdb::vector<sirius::logical_type>& streaming_fragment::sink_types() const
{
  require_built("sink_types()");
  return _sink_types;
}

std::size_t streaming_fragment::output_batch_count(stream_id_t id) const
{
  require_built("output_batch_count()");
  auto it = _output_repos.find(id);
  if (it == _output_repos.end()) {
    throw sirius::invalid_input_exception("streaming_fragment: no output stream with id " +
                                          std::to_string(id));
  }
  return it->second->total_size();
}

std::uint64_t streaming_fragment::output_row_count(stream_id_t id) const
{
  require_built("output_row_count()");
  auto it = _output_repos.find(id);
  if (it == _output_repos.end()) {
    throw sirius::invalid_input_exception("streaming_fragment: no output stream with id " +
                                          std::to_string(id));
  }
  const auto& repository = *it->second;

  std::uint64_t rows = 0;
  for (std::size_t partition = 0; partition < repository.num_partitions(); ++partition) {
    for (auto batch_id : repository.get_batch_ids(partition)) {
      auto batch = repository.get_data_batch_by_id(batch_id, partition);
      if (!batch) { continue; }
      auto read_only = batch->to_read_only();
      if (read_only.get_current_tier() != cucascade::memory::Tier::GPU) {
        throw sirius::invalid_input_exception(
          "streaming_fragment: batch on output stream " + std::to_string(id) +
          " is not GPU-resident; counting a spilled batch's rows is not supported yet");
      }
      rows += static_cast<std::uint64_t>(sirius::get_cudf_table_view(read_only).num_rows());
    }
  }
  return rows;
}

}  // namespace sirius::exec
