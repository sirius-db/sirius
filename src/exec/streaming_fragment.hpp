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

#include "exec/query_group.hpp"
#include "exec/stream_bind_catalog.hpp"
#include "exec/stream_session.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_streaming_sink.hpp"

#include <duckdb/main/client_context.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/planner/logical_operator.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace duckdb {
class QueryResult;
}  // namespace duckdb

namespace sirius {
class sirius_engine;
class sirius_prepared_statement_data;
}  // namespace sirius

namespace sirius::exec {

/// An input that arrives through exchange `exchange_id` of the fragment's query, from
/// `sender_count` workers.
struct exchange_input {
  std::uint32_t exchange_id;
  std::size_t sender_count;
};

/// A fragment's output sent through exchange `exchange_id` of its query, to the workers `routing`
/// names.
struct exchange_output {
  std::uint32_t exchange_id;
  op::exchange_spec routing;
};

/// The exchange a fragment's edges go through, and the query they belong to: the number the host
/// gives every fragment of one query on every worker, so both ends of an edge name the same stream.
struct exchange_edges {
  std::shared_ptr<exchange::exchange_service> service;
  std::uint64_t query;
};

/// The query group a fragment's run joins: the fragments of one host query in this engine, which
/// share one admission permit, one cancel, one deadline and one first failure. The id is the
/// host's, and need not be the query number of the fragment's exchange edges.
struct group_membership {
  std::uint64_t id;
  query_group_options options;
};

/// How a run ended when it did not fail.
enum class fragment_outcome : std::uint8_t {
  completed,
  /// Stopped because the host ended its query normally; the outputs are poisoned.
  cancelled
};

struct stream_input_spec {
  std::vector<std::string> names;
  duckdb::vector<sirius::logical_type> types;
  /// Sender-set EOS: stream ends only once all have closed.
  std::set<sender_id_t> expected_senders;
  /// Row count the optimizer plans with. nullopt keeps DuckDB's default of 1.
  std::optional<std::uint64_t> estimated_rows;
  /// Set: the input is read from the exchange and takes no push, close or relay.
  std::optional<exchange_input> exchange;
};

/// Bound, optimized DuckDB logical plan from Substrait bytes, SQL, or similar.
struct bound_plan {
  duckdb::unique_ptr<duckdb::LogicalOperator> plan;
  /// Column names and types for a RESULT_COLLECTOR terminal. When null, build() synthesizes
  /// names (`col_0`, `col_1`, ...) from the physical plan types. Ignored by a streaming sink.
  duckdb::shared_ptr<duckdb::PreparedStatementData> prepared;
};

/// Called once by build(), after the input streams are declared in the connection's
/// stream_bind_catalog, so the plan can bind `sirius_stream_source(<id>)`.
using logical_plan_source = std::function<bound_plan(duckdb::ClientContext&)>;

/// The fragment's body as physical operators, built by the caller: no logical plan and no plan
/// generator, so the body runs as the caller stated it. Called once by build(), after the input
/// streams are declared in the connection's stream_bind_catalog, so the caller can make the leaf
/// of an exchange input with exchange::make_fragment_source().
using operator_source =
  std::function<duckdb::unique_ptr<op::sirius_physical_operator>(duckdb::ClientContext&)>;

struct fragment_spec {
  /// Exactly one of `plan_source` and `operators` is set.
  logical_plan_source plan_source;
  operator_source operators;
  std::map<stream_id_t, stream_input_spec> inputs;
  /// Positional: outputs[i] addresses partition i. Empty = RESULT_COLLECTOR terminal.
  std::vector<stream_id_t> outputs;
  /// Absent = gather (single destination, no partitioning). Illegal when outputs.size() < 2.
  std::optional<op::partition_spec> partitioning;
  /// Set: the root is an EXCHANGE_SINK. Exclusive with `outputs` and `partitioning`.
  std::optional<exec::exchange_output> exchange_output;
  /// Required when an input or the output goes through the exchange.
  std::optional<exchange_edges> edges;
  /// Set: the run is a member of this query group. Unset: the run is admitted alone.
  std::optional<group_membership> group;
};

/// The cuDF type each hash key is cast to before hashing, so senders that planned a key with
/// different widths route equal values alike. EMPTY hashes the key as it is.
/// @throws sirius::invalid_input_exception on a key outside @p output_types or of a type that
///         cannot be a hash key.
[[nodiscard]] std::vector<cudf::data_type> hash_key_cast_types(
  const std::vector<int>& key_columns, const duckdb::vector<sirius::logical_type>& output_types);

/// Owns repositories, plan, engine, and session for one fragment. The query window exists only
/// inside run(). Repositories outlive data_repository_manager_ cleanup, so queued batches
/// survive run(). The engine owns the plan after run(), so the sink stays pullable.
class streaming_fragment {
 public:
  /// Validates the spec and creates one repository per output stream.
  /// @throws sirius::invalid_input_exception unless exactly one of plan_source and operators
  ///         is set, when N>1 outputs have no
  ///         partitioning, partitioning is set on fewer than two outputs, on a duplicate
  ///         output id, or on exchange edges that exchange::validate_fragment_edges() refuses.
  ///         Empty outputs (a result fragment) are allowed.
  streaming_fragment(duckdb::ClientContext& context, fragment_spec spec);

  ~streaming_fragment();

  streaming_fragment(const streaming_fragment&)            = delete;
  streaming_fragment& operator=(const streaming_fragment&) = delete;

  /// Declare inputs, lower to STREAMING_SOURCE plus STREAMING_SINK or RESULT_COLLECTOR (or to
  /// the exchange operators, for edges that go through the exchange), and register with the
  /// session. Holds the engine's query-lifecycle slot only while generating the physical plan,
  /// so any number of fragments may be built before any runs. Inputs can be filled after this
  /// returns.
  /// @throws sirius::invalid_input_exception when already built, after a failed build() (no
  ///         retry; create a new fragment), no catalog, no Sirius state, null plan, a declared
  ///         input the plan never reads, or bound_plan::prepared types that do not match the
  ///         plan's output types.
  /// @throws whatever the plan source, binder, or plan generator raises.
  void build();

  /// Starts the run on a thread of its own and returns: it waits neither for admission nor for
  /// rows. With fragment_spec::group the run joins that group first, and runs under the group's
  /// permit; without, it takes a permit of its own. Every input must already be closed, except
  /// one read from the exchange, which the run waits for. The run opens the query window,
  /// executes, and closes the window. On failure it poisons every output before the window
  /// closes, and aborts the query of its exchange edges on every worker; a run that its group
  /// stopped at a normal end of the query fails that query's streams on this worker only. A
  /// member's exchange edges are the group's to end: see query_group_member::uses_exchange().
  /// @throws sirius::invalid_input_exception before build(), when an input is still open (the
  ///         fragment stays runnable), when already started, or after a failed run (create a
  ///         new fragment).
  /// @throws what joining the group raises (see query_group_registry::join()); the fragment
  ///         has then failed, or was cancelled when the host had ended the group at a normal
  ///         end of its query. wait() says which.
  void start();

  /// Blocks until the run that start() began is over, and reports how it ended. It returns no
  /// rows: a result fragment's are read with take_result(). May be called again, and gives the
  /// same answer.
  /// @throws sirius::invalid_input_exception before start().
  /// @throws the cause of the stop, when its group stopped on a failure, a cancel or its
  ///         deadline; the result's error for a result fragment whose query failed;
  ///         sirius::invalid_input_exception when a table was pinned or unpinned since build();
  ///         otherwise whatever the engine's execution raised.
  fragment_outcome wait();

  /// start(), then wait().
  /// @throws as start() and wait(), and sirius::invalid_input_exception when the run was
  ///         cancelled at a normal end of its query.
  void run();

  /// Move every parked batch on `source`'s output `source_stream_id` into this fragment's
  /// input `input_stream_id`, then close `sender_id` on it. Checks schema, shared context,
  /// sender, and phase (source ran, this fragment built but not run) before any data moves.
  /// @return number of batches moved.
  std::size_t relay_from(streaming_fragment& source,
                         stream_id_t source_stream_id,
                         stream_id_t input_stream_id,
                         sender_id_t sender_id);

  /// @throws sirius::invalid_input_exception before build(), or on an unknown id or sender.
  void close_input(stream_id_t id, sender_id_t sender);

  /// nullopt means no batch is parked now, not EOS; use drained(id) for EOS.
  /// @throws sirius::invalid_input_exception before run() or on an unknown id.
  /// @throws the output's poison error, which after a failed run() is that run's cause.
  std::optional<std::shared_ptr<cucascade::data_batch>> pull(stream_id_t id);

  /// False while batches remain, before EOS, and on a poisoned output.
  /// @throws sirius::invalid_input_exception before build() or on an unknown id.
  [[nodiscard]] bool drained(stream_id_t id) const;

  /// Take the materialized QueryResult of a result fragment. Valid once, after a successful run.
  /// @throws sirius::invalid_input_exception on a streaming fragment, before a successful run(),
  ///         or when the result was already taken.
  duckdb::unique_ptr<duckdb::QueryResult> take_result();

  /// Physical output column types of the plan root, set during build().
  /// Relay uses this to check schema agreement before any data moves.
  /// @throws sirius::invalid_input_exception when build() has not run.
  [[nodiscard]] const duckdb::vector<sirius::logical_type>& sink_types() const;

  /// Batches currently parked on output stream `id`.
  /// @throws sirius::invalid_input_exception before build() or on an unknown id, including
  ///         any id on a result fragment.
  [[nodiscard]] std::size_t output_batch_count(stream_id_t id) const;

  /// Total rows parked on output stream `id`, without draining it.
  /// @throws sirius::invalid_input_exception before build(), on an unknown id, or on a parked
  ///         batch that is not GPU-resident.
  [[nodiscard]] std::uint64_t output_row_count(stream_id_t id) const;

  [[nodiscard]] bool is_result() const
  {
    return _spec.outputs.empty() && !_spec.exchange_output.has_value();
  }

 private:
  enum class phase : std::uint8_t { declared, build_failed, built, running, ran, run_failed };

  void require_built(const char* what) const;
  duckdb::unique_ptr<op::sirius_physical_operator> make_streaming_sink(
    duckdb::unique_ptr<op::sirius_physical_operator> subtree);
  duckdb::unique_ptr<op::sirius_physical_operator> make_exchange_sink(
    duckdb::unique_ptr<op::sirius_physical_operator> subtree);
  duckdb::unique_ptr<op::sirius_physical_operator> make_result_collector(
    duckdb::unique_ptr<op::sirius_physical_operator> subtree,
    duckdb::shared_ptr<duckdb::PreparedStatementData> prepared);
  void register_sources();
  void poison_outputs(std::exception_ptr cause) noexcept;
  // The run, on its thread.
  void drive();
  // The two halves of a failed run, around the close of its window: fail what peers wait on
  // (returns the error the run reports), then record the outcome and retire from the group.
  [[nodiscard]] std::exception_ptr fail_outputs(std::exception_ptr error) noexcept;
  void end_failed(std::exception_ptr error) noexcept;
  // Asks the run to stop; the first request is the one the run reports.
  void request_stop(const query_group_stop& stop) noexcept;
  [[nodiscard]] std::optional<query_group_stop> stop_requested() const;

  duckdb::ClientContext& _context;
  fragment_spec _spec;

  // Declaration order is the lifetime contract (destroyed in reverse): repositories and
  // `_result_plan` (referenced by a RESULT_COLLECTOR) outlive the plan, and `_session` dies
  // before the operators it borrows. `_plan_root` holds the plan from build() until run() moves
  // it into `_engine`.
  std::map<stream_id_t, std::shared_ptr<cucascade::shared_data_repository>> _output_repos;
  duckdb::shared_ptr<sirius::sirius_prepared_statement_data> _result_plan;
  duckdb::unique_ptr<duckdb::QueryResult> _result;
  duckdb::unique_ptr<op::sirius_physical_operator> _plan_root;
  std::unique_ptr<sirius::sirius_engine> _engine;
  stream_session _session;

  // Atomic because pull() may be called from a thread other than the one in run().
  std::atomic<phase> _phase{phase::declared};
  // Pinned-table registry epoch the plan was generated against; run() rejects a changed one.
  std::uint64_t _planned_pin_epoch{0};
  duckdb::vector<sirius::logical_type> _sink_types;
  // The body sends on the exchange from sinks of its own, so the run waits for its sends.
  bool _sinks_in_body{false};

  // The run's thread, from start() until a wait() or the destructor joins it.
  std::thread _driver;
  std::mutex _wait_mutex;
  // Written by the run's thread before it ends, read after the join.
  std::exception_ptr _run_error;
  bool _run_cancelled{false};
  std::shared_ptr<query_group_member> _member;
  mutable std::mutex _stop_mutex;
  std::optional<query_group_stop> _stop;
};

}  // namespace sirius::exec
