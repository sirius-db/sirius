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

#include "exec/cancel_token.hpp"
#include "exec/query_admission.hpp"
#include "exec/stream_bind_catalog.hpp"
#include "exec/stream_session.hpp"
#include "op/sirius_physical_streaming_sink.hpp"
#include "transparent/replay_admission.hpp"

#include <duckdb/main/client_context.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/planner/logical_operator.hpp>

#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace duckdb {
class QueryResult;
class SiriusContext;
}  // namespace duckdb

namespace sirius {
class sirius_engine;
class sirius_prepared_statement_data;
}  // namespace sirius

namespace sirius::exec {

struct stream_input_spec {
  std::vector<std::string> names;
  duckdb::vector<sirius::logical_type> types;
  /// Sender-set EOS: stream ends only once all have closed.
  std::set<sender_id_t> expected_senders;
  /// Row count the optimizer plans with. nullopt keeps DuckDB's default of 1.
  std::optional<std::uint64_t> estimated_rows;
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

/// Check the current transaction before committing a fragment or its bindings.
/// A connection COMMIT can silently roll back, while a direct commit skips this check.
void check_fragment_transaction(duckdb::ClientContext& context);

struct fragment_spec {
  logical_plan_source plan_source;
  std::map<stream_id_t, stream_input_spec> inputs;
  /// Positional: outputs[i] addresses partition i. Empty = RESULT_COLLECTOR terminal.
  std::vector<stream_id_t> outputs;
  /// Absent = gather (single destination, no partitioning). Illegal when outputs.size() < 2.
  std::optional<op::partition_spec> partitioning;
  /// Opt into a host-owned attempt for planning and execution on this runtime.
  /// A credential alone does not retain its slot. Keep the owner open through admission.
  std::optional<query_admission::shared_handle> admission{};
};

/// The execution window ends before run() or wait() returns. The fragment owns the
/// repositories and the engine (including the plan), keeping queued output pullable.
/// Keep the owning Connection, its ClientContext and the registered SiriusContext alive
/// through fragment destruction. The engine still borrows the runtime in its destructor.
class streaming_fragment {
 public:
  /// Validates the spec and creates one repository per output stream.
  /// @throws sirius::invalid_input_exception when plan_source is unset, N>1 outputs have no
  ///         partitioning, partitioning is set on fewer than two outputs, or on a duplicate
  ///         output id. Empty outputs (a result fragment) are allowed.
  streaming_fragment(duckdb::ClientContext& context, fragment_spec spec);

  ~streaming_fragment();

  streaming_fragment(const streaming_fragment&)            = delete;
  streaming_fragment& operator=(const streaming_fragment&) = delete;

  /// Declare inputs, lower to STREAMING_SOURCE plus STREAMING_SINK or RESULT_COLLECTOR, and
  /// register with the session. Physical planning takes shared planning access, not a query
  /// permit, and can overlap execution on another connection. Inputs can be filled after this
  /// returns. With shared admission the guard also covers plan_source. Nested
  /// admission on the connection or synchronously on that runtime is rejected.
  /// @throws sirius::invalid_input_exception when already built, after a failed build() (no
  ///         retry; create a new fragment), no catalog, no Sirius state, null plan, a declared
  ///         input the plan never reads, or bound_plan::prepared types that do not match the
  ///         plan's output types.
  /// @throws whatever the plan source, binder, or plan generator raises.
  void build();

  /// A gate must wake on stop and return a real continuation or throw.
  using activation_gate = std::function<query_admission::shared_handle(std::stop_token)>;

  /// Acquire planning protection before any binding side effects. Without a
  /// credential, pending maintenance rejects this attempt before make_spec.
  static std::unique_ptr<streaming_fragment> prepare_parked(
    duckdb::ClientContext& context,
    const std::optional<query_admission::shared_handle>& admission,
    const std::function<fragment_spec()>& make_spec,
    const std::function<void()>& validate,
    activation_gate activate);

  /// Open the query window, execute, and block; the window closes before this returns. Every
  /// input must already be closed. Execution failure poisons outputs before window cleanup.
  /// An adapter owning the transaction can commit after retirement and before publication.
  /// A failed commit also poisons outputs and discards any materialized result.
  /// @throws sirius::invalid_input_exception before build(), when an input is still open (the
  ///         fragment stays runnable), when already run, after a failed run() (create a new
  ///         fragment), or when a table was pinned or unpinned since build().
  /// @throws the result's error for a result fragment whose query failed.
  /// @throws whatever the engine's execution raises.
  void run(std::function<void()> commit = {});

  /// Lend an idle connection exclusively from start() through the join in wait() or
  /// destruction. Submission resets the previous query's interrupt state. After acceptance
  /// only Interrupt() may use the connection concurrently. Use the token for earlier stops.
  /// The host may share the token across executions. Destroying this fragment stops only
  /// its own execution and leaves the host token unchanged.
  /// Synchronous rejection leaves the phase unchanged and skips on_complete.
  /// Once accepted, the execution owner calls on_complete once after transaction cleanup,
  /// possibly before start() returns. The callback may signal other threads, but must not
  /// wait on, destroy or otherwise access this fragment. Its exceptions are contained.
  void start(std::function<void(std::exception_ptr)> on_complete = {}, cancel_token token = {});

  /// Join once, including the callback, then rethrow any final error. The connection may
  /// be reused after joining. The fragment retains its engine and outputs as after run().
  /// Dropping an outstanding fragment requests stop and joins before destroying either.
  void wait();

  /// Owner-thread access for adapters that distinguish join errors from worker failures.
  /// The connection remains lent until join() returns, even if the worker has finished.
  [[nodiscard]] bool joinable() const noexcept { return _worker.joinable(); }
  struct execution_outcome {
    std::exception_ptr error;
    std::exception_ptr open_error;
    // The worker records the throwing boundary without wrapping the exception.
    bool commit_failed{};
    transparent::late_failure_cause cause = transparent::late_failure_cause::other;
  };
  [[nodiscard]] execution_outcome join();

  /// Embedders with a private connection per fragment can opt in to relay within one runtime.
  enum class relay_scope { connection, runtime };

  /// Move every parked batch on `source`'s output `source_stream_id` into this fragment's
  /// input `input_stream_id`, then close `sender_id` on it. Checks schema, shared context,
  /// sender, and phase (source ran, this fragment built but not run) before any data moves.
  /// @return number of batches moved.
  std::size_t relay_from(streaming_fragment& source,
                         stream_id_t source_stream_id,
                         stream_id_t input_stream_id,
                         sender_id_t sender_id,
                         relay_scope scope = relay_scope::connection);

  /// @throws sirius::invalid_input_exception before build(), or on an unknown id or sender.
  void close_input(stream_id_t id, sender_id_t sender);

  /// nullopt means no batch is parked now, not EOS; use drained(id) for EOS.
  /// @throws sirius::invalid_input_exception before run() or on an unknown id.
  /// @throws the output's poison error, which after a failed run() is that run's cause.
  std::optional<std::shared_ptr<cucascade::data_batch>> pull(stream_id_t id);

  /// True only after successful execution and clean EOS with no batches left. For start(),
  /// success includes transaction completion. Use wait() to join the worker and callback.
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

  [[nodiscard]] bool is_result() const { return _spec.outputs.empty(); }

 private:
  enum class phase : std::uint8_t { declared, build_failed, built, running, ran, run_failed };

  void build_impl(const std::function<void()>& validate_preparation);
  duckdb::SiriusContext& claim_execution(const char* operation);
  void execute(duckdb::SiriusContext& runtime, std::optional<cancel_token> token);
  void fail(std::exception_ptr error) noexcept;
  void require_built(const char* what) const;
  duckdb::unique_ptr<op::sirius_physical_operator> make_streaming_sink(
    duckdb::unique_ptr<op::sirius_physical_operator> subtree);
  duckdb::unique_ptr<op::sirius_physical_operator> make_result_collector(
    duckdb::unique_ptr<op::sirius_physical_operator> subtree,
    duckdb::shared_ptr<duckdb::PreparedStatementData> prepared);
  void register_sources();
  void poison_outputs(std::exception_ptr cause) noexcept;

  duckdb::ClientContext& _context;
  fragment_spec _spec;
  // Fixed during preparation. The worker calls it before opening a transaction.
  activation_gate _activate;

  // Declaration order is the lifetime contract (destroyed in reverse): repositories outlive the
  // plan, and `_session` dies before the operators it borrows. A RESULT_COLLECTOR owns its
  // prepared plan. `_plan_root` holds the plan from build() until execution moves it into
  // `_engine`. Joining releases the connection loan but leaves these members intact.
  std::map<stream_id_t, std::shared_ptr<cucascade::shared_data_repository>> _output_repos;
  duckdb::unique_ptr<duckdb::QueryResult> _result;
  duckdb::unique_ptr<op::sirius_physical_operator> _plan_root;
  std::unique_ptr<sirius::sirius_engine> _engine;
  stream_session _session;

  // Atomic because pull() may be called from a thread other than the one in run().
  std::atomic<phase> _phase{phase::declared};
  // Pinned-table registry epoch the plan was generated against; run() rejects a changed one.
  std::uint64_t _planned_pin_epoch{0};
  duckdb::vector<sirius::logical_type> _sink_types;
  execution_outcome _outcome;
  std::jthread _worker;  // Last so destruction stops and joins before any borrowed state dies.
};

}  // namespace sirius::exec
