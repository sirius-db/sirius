# Fragments

A fragment is one runnable piece of a query: a bound plan, the input and output streams it
declares, and the code that builds, runs, and drains it. [Streaming
Sessions](streaming-sessions.md) covers the primitives underneath (`exec::batch_stream`,
`STREAMING_SOURCE` / `STREAMING_SINK`, `exec::stream_session`). This document covers how a plan
becomes a fragment, how declared streams get a schema before bind, and how `relay_from()` chains
fragments.

The **embedder** is the process that embeds Sirius through `sirius::ffi::Context` plus
`sirius::ffi::Fragment` (the Rust compute node, C++ tests).

| | `exec::streaming_fragment` | `sirius::ffi::Fragment` |
|---|---|---|
| **Files** | `src/exec/streaming_fragment.{hpp,cpp}` | `include/sirius/ffi.hpp`, `src/sirius_ffi.cpp` |
| **Caller** | C++ with a live `duckdb::ClientContext`: `sirius::ffi` and tests | Code that must not include DuckDB or cuDF headers, such as the Rust bindings |
| **Connection** | Borrows the caller's `ClientContext` | One connection per fragment on the embedded database |
| **Transaction** | The caller supplies one for `build()` and `run()` | `build()` and `run()` each run in their own |
| **Query window** | Opened by `run()` or the worker submitted by `start()` | Same driver and admission limit |

`sirius::ffi::Fragment` and `Context::execute_substrait` hold no plan of their own: both lower
Substrait and hand it to one `streaming_fragment`, which builds either terminal.

```mermaid
flowchart LR
  HP["Embedder<br/>sirius::ffi::Context + Fragment"]
  SF["streaming_fragment"]
  HP -->|always one| SF

  subgraph ResultPath["Result · zero outputs"]
    RC["RESULT_COLLECTOR"]
    AR["Arrow"]
    RC --> AR
  end

  subgraph Intermediate["Intermediate · local GPU pipeline"]
    SES["stream_session"]
    OP["SOURCE / SINK"]
    REPO["shared_data_repository"]
    SES --> OP --> REPO
  end

  SF -->|zero outputs| RC
  SF -->|declare_output| SES
```

## Quick path

```cpp
// exec::streaming_fragment: the caller owns the DuckDB transaction.
fragment_spec spec;
spec.plan_source = my_plan_source;     // ClientContext& -> bound_plan
spec.outputs     = {0};                // omit for a result fragment
streaming_fragment frag(client, std::move(spec));
frag.build();                          // shared planning access during create_plan
frag.run();                            // opens the query window, blocks, closes it
drain(frag, 0);                        // pull() until drained
```

```cpp
// Each FFI fragment owns a connection.
auto ctx = make_context();
auto sender = make_fragment(*ctx);
sender->declare_output(0);
sender->build(substrait_plan_bytes);

auto receiver = make_fragment(*ctx);   // may be built before the sender runs
receiver->declare_input_column(0, "a", "BIGINT");
receiver->build(other_plan_bytes);     // reads view sirius_stream_0

sender->run();
receiver->relay_from(*sender, /*source_stream_id=*/0, /*input_stream_id=*/0, /*sender_id=*/0);
receiver->run();                       // every input must be closed; relay_from closed sender 0
```

## `stream_bind_catalog` and `sirius_stream_source`

**Files:** `src/exec/stream_bind_catalog.{hpp,cpp}`, `src/exec/stream_plan_bindings.{hpp,cpp}`

Input streams are not DuckDB tables, so the binder has nothing to look up.
`sirius_stream_source(id)` is a table function that stands in: bind resolves the declared names
and types, the body never runs, and the physical plan generator replaces the scan with a
`STREAMING_SOURCE`. Plans read it through a view, whose name `stream_view_name(id)` returns:

```sql
CREATE OR REPLACE VIEW main.sirius_stream_<id> AS SELECT * FROM sirius_stream_source(<id>)
```

Bind and physical planning both look up the schema in `stream_bind_catalog`, a per-connection
`duckdb::ClientContextState`:

```cpp
class stream_bind_catalog : public duckdb::ClientContextState {
 public:
  static constexpr const char* kStateKey = "sirius_stream_catalog";
  void declare(stream_id_t id, stream_input_binding binding);  // overwrites same-id entry
  void erase(stream_id_t id);                                   // no-op if absent
  const stream_input_binding& get(stream_id_t id) const;        // @throws if undeclared
  void set_built(stream_id_t id, op::sirius_physical_streaming_source* built);
};

duckdb::shared_ptr<stream_bind_catalog> catalog_for(duckdb::ClientContext& context);
```

```
streaming_fragment::build()      ── declare(id) ──►  catalog
stream_source_bind()             ◄── get(id) ──      catalog   (DuckDB bind)
create_streaming_source_plan()   ◄── get(id) ──      catalog   (builds STREAMING_SOURCE, set_built)
streaming_fragment::build()      ◄── get(id).built   → session add_source(id, *built)
streaming_fragment::build() exit ── erase(id) ──►    catalog   (success or failure)
```

`create_plan()` does not return the operator to the fragment layer; `set_built()` is how it reaches
the session.

- **A declaration lives only for its fragment's `build()`.** `build()` erases its ids on every
  exit, so fragments on one connection can reuse an id without seeing a stale schema.
- **A declared stream may be read by at most one plan leaf.** `set_built()` rejects a second bind.
  Otherwise the first leaf would never see a push or close, and its pipeline would wait forever.
  Give each reader its own stream id.
- **The catalog must exist before bind.** `SiriusContextExtensionCallback::OnConnectionOpened`
  installs it on transparent-path connections (and removes it on close);
  `sirius::ffi::Context::Impl::bring_up()` installs it for the embedder. Without it, `catalog_for()`
  throws.

## `exec::streaming_fragment`

```cpp
struct bound_plan {
  duckdb::unique_ptr<duckdb::LogicalOperator> plan;
  duckdb::shared_ptr<duckdb::PreparedStatementData> prepared;  // optional; result names/types
};

struct fragment_spec {
  logical_plan_source plan_source;                   // ClientContext& -> bound_plan, called once
  std::map<stream_id_t, stream_input_spec> inputs;    // schema + expected senders per input
  std::vector<stream_id_t> outputs;                   // outputs[i] = partition i; empty = result
  std::optional<op::partition_spec> partitioning;     // illegal when outputs.size() < 2
  std::optional<query_admission::shared_handle> admission;  // optional host credential
};
```

**Constructor.** A plan source is required. Empty `outputs` is a `RESULT_COLLECTOR`. More than one
output requires `partitioning` (a gather to N outputs would leave N-1 empty). `partitioning` on
fewer than two outputs is rejected, so `declare_output_broadcast()` or `declare_output_hash_key()`
on 0 or 1 outputs fails at `build()` instead of silently routing every row to one destination.

**`build()`** declares the inputs on fresh repositories, runs `plan_source`, generates the
physical plan, and roots it in a `sirius_physical_streaming_sink` or
`sirius_physical_materialized_collector`. The root stays in `_plan_root` until engine initialization.

- **No query window.** `build()` takes shared planning access while it records the pinned-table
  registry's epoch and calls `create_plan()`. This excludes pin changes but allows execution on
  another connection to continue. Independent fragments run `plan_source` before taking this
  guard. A [shared fragment](#sharing-admission) takes it before calling `plan_source` and
  keeps it through physical planning. Callers that write the same catalog view must coordinate
  those transactions through commit or rollback.
- **Queued maintenance blocks new planning.** Even with a spare query slot, ordinary planning
  waits behind pending exclusive maintenance. An existing guarded writer or an admitted
  attempt with a valid shared handle can continue planning to finish its work.
  See [Admission, planning and maintenance](concurrent-queries.md#admission-planning-and-maintenance).
- **Planning resource limitation.** The [fragment planning target (#2987)](https://github.com/sirius-db/sirius/issues/2987)
  is to require neither remote reads nor GPU allocations. Shared access alone does not meet that
  target. Iceberg equality deletes can require remote reads and GPU tables, and distributed
  planning allocates GPU buffers to compare plan descriptions across workers. These allocations
  can compete with an active execution for GPU memory.
- **A failed `build()` cannot be retried.** The session keeps partial registrations; create a new
  fragment.
- **Every declared input must be read by the plan.** An unread input throws; nothing would ever
  close it.
- **`prepared` types must match the plan's output types**, because the collector decodes GPU
  output with them.
- **Hash-key cast types.** cuDF `murmur3` hashes raw bytes, so an `INT32` and an `INT64` sender
  would split matching keys. When `partitioning.key_cast_types` is empty, `build()` fills one per
  key: `TINYINT`, `SMALLINT`, `INTEGER`, `HUGEINT` → `INT64` (a HUGEINT key's DECIMAL128 carrier
  hashes as its INT64 wrap, which matches a BIGINT key); `BIGINT`, `BOOLEAN`, `VARCHAR` → `EMPTY`
  (as-is);
  `DECIMAL` → `FLOAT64`; any other type throws. An out-of-range key column throws first.

**`run()`**

- Requires every input closed; otherwise it throws and the fragment stays runnable. Waiting inside
  the window could occupy the last slot needed by a producer.
- Opens a `StandaloneQueryScope`, rejects the plan if a table was pinned or unpinned since
  `build()`, builds the `sirius_engine` on the window's query id, executes, and calls `finish()`
  before returning. Runs on separate connections obey the configured query limit; a second
  `run()` of the same fragment throws.
- On an exception it poisons every output, then closes the window and rethrows; otherwise a peer
  in `wait()` would block forever (the S2/S3 hazard in
  [Streaming Sessions](streaming-sessions.md#execbatch_stream)). A result whose `QueryResult`
  carries an error also fails the run. A failed `run()` is final, and `pull()` rethrows its cause.
- Both execution modes keep the session's borrowed operators alive across window cleanup.
  The engine binds directly to `_plan_root` during initialization. If allocating the shared
  control block fails, `_plan_root` still owns the plan. Once the transfer succeeds, the
  fragment's engine owns it even if registration or pipeline construction fails. Either
  owner keeps the sink available to report the original error through `pull()`.

Do not open a `StandaloneQueryScope` around `build()` or `run()`: both reject an active
execution window on the same connection. Moving the call to another thread is not sufficient.

**`relay_from(source, source_stream, input_stream, sender)`** moves every batch parked on
`source`'s output into this fragment's input, then closes `sender`. Before anything moves it
checks: both fragments built, the source has run successfully, this fragment has not run, a shared
`ClientContext` (or a shared `SiriusContext` when the caller requests `relay_scope::runtime`),
the source is not a result fragment, the input is declared, the sender is in the
input's expected set (when one is declared), and column count and types match
`source.sink_types()`. The source must have run because "nothing parked" on an open stream looks
the same as "ended"; relaying early would close the input after zero batches. One failure comes
after a batch moves: if the input already ended, the first push is refused and that batch is lost.
`pull`, `close_input`, and `drained` wrap the session, which is not public.

`drained(id)` reports clean EOS only after the fragment succeeds and the closed output
has no batches left. A sink can close an empty output while the asynchronous worker is
still committing its transaction. During that interval `drained(id)` returns false and
`pull(id)` rejects the read. If commit fails, the output stays poisoned and `drained(id)`
remains false. Unknown output ids still throw. Use `wait()` to join the worker and callback.

**Member declaration order protects the borrowed operators.** C++ destroys members in
reverse order. The last member, `_worker`, stops and joins first. Then `_session` is
destroyed before the plan it borrows from. The repositories outlive both `_plan_root` and
the engine. A result collector owns its prepared plan for as long as the collector lives.

### Sharing admission

An internal host can build and start dependent fragments incrementally on separate connections.
The host supplies a unique attempt key and chooses a steady-clock deadline, if needed.
Each attempt takes one [logical slot](concurrent-queries.md#sharing-one-admission-across-local-fragments).
The following assumes both specs are ready for planning and each connection is idle.

```cpp
using namespace sirius::exec;
query_admission::attempt_key key{query_hi, query_lo, generation};
auto owner = runtime.acquire_shared_admission({key, stop.get_token(), deadline});
first_spec.admission = owner.bind(key);
streaming_fragment first(a, std::move(first_spec));
a.RunFunctionInTransaction([&] { first.build(); });
first.start();
second_spec.admission = owner.bind(key);
streaming_fragment second(b, std::move(second_spec));
b.RunFunctionInTransaction([&] { second.build(); });
second.start();
second.wait();
first.wait();
owner.finish();
```

Here `a` and `b` are separate DuckDB client contexts on the same runtime. The usual closed-input
requirement applies. Each build checks the credential before calling its plan source. During
binding and physical planning, a nested admission on the same connection or a synchronous
request back into the same runtime fails before it can queue. This includes maintenance
requested by a table-function binder such as `sirius_knn_search`. A recursive build on
the same connection is rejected before changing stream bindings, including when the
callback hands the connection exclusively to another thread. Other connections on other
threads retain their usual admission rules. Do not dispatch work to another thread and wait
for it if it needs the current attempt to release its slot.

After the plan source returns, a shared build checks runtime health, the connection interrupt
and the host's cancellation or deadline again before physical planning. The original guard
remains held. A failed check prevents lowering and makes the fragment unusable.
Ordinary and shared builds recheck the connection interrupt and runtime health after
lowering. Shared builds also recheck the host's stop and deadline. This happens before
distributed planning assigns a query number. These checks do not preempt a running
host callback. The host must arrange for blocking callbacks to return when cancelled.

A submitted worker can still be waiting to enter its window when `start()` returns. Calling
`finish()` then would reject that late entry. Keep the owner open through the joins or until
the host has established that all required windows entered.

The example shows the success path. The host must arrange to stop peers on failure and bound
the wait for missing work. Calling `cancel()`, abandoning an open owner, requesting the supplied
stop or reaching the supplied steady-clock deadline interrupts current users and prevents new
entries. Running windows poll for interruption. The admission monitor observes idle attempts
on its next check, including while another caller waits for capacity or maintenance. There is
no background timer. A successful `finish()` seals the attempt without interrupting its users.
In both cases the slot stays charged until every guard and window releases it.

### Internal asynchronous execution

After the build transaction ends and all inputs are closed, lend the fragment an idle
connection exclusively from `start(on_complete, token)` through the join in `wait()` or
destruction. On the calling thread, `start()` resets the previous query's interrupt state
before creating the worker. This clears a stale interrupt and re-enables interrupts after
an explicit `COMMIT`. Validation or thread creation failure preserves the connection state
and fragment phase, with no notification.

Successful thread creation accepts the execution. Only `Connection::Interrupt()` may use the
connection concurrently after acceptance. Use the token for cancellation before submission.
The worker starts its own transaction without resetting interrupts, waits for admission,
runs the plan and retires the window. The host can share a token across fragments on
separate connections. Cancelling that token stops all listeners. Destroying one fragment
requests a stop only for its own worker and leaves the host token unchanged. A connection
interrupt also applies only to the execution on that connection. These signals work during
admission and execution. Use the join to establish that retirement has finished.

The execution thread invokes the optional callback once after transaction cleanup, with a null
exception pointer on success or the final exception on failure. It can run before `start()`
returns. Use the callback for notification only. It must never access, wait on or destroy the
fragment. A callback exception cannot change the outcome. Call `wait()` once to join and
rethrow any failure, then use `take_result()` or `pull()` as after a successful `run()`.

After the join, the host can reuse the connection, including for another fragment built in
the same transaction. An independent window also returns its slot at retirement. Keep the owning connection,
its DuckDB `ClientContext` and its registered `SiriusContext` alive through fragment destruction.
The fragment keeps its output repositories and the engine that owns the plan. Its stream
session is destroyed before the engine, whose destructor still accesses the runtime. The
repositories outlive the engine. If a caller takes a result or pulls a batch, it must keep
any backing resources that output borrows alive until it releases the output.

Both modes use `exec::execute_once` in `src/exec/execution_driver.hpp`. The Native Plan API
also uses this function and shares `submit_execution` with `start()`. The native engine is local
to the execution scope and dies before retirement. Its Arrow reader waits for the materialized
outcome. A fragment retains its engine and chooses its own output sink. Synchronous `run()`
still executes inline in the caller's transaction, including calls from the embedder API.

## Embedder API: `sirius::ffi::Context` plus `Fragment`

**Files:** `include/sirius/ffi.hpp`, `src/sirius_ffi.cpp`

`Context` owns an embedded database and a shared `SiriusContext`. Direct
`execute_substrait()` calls use the primary connection. Each `make_fragment()` opens
a private connection with its own stream bindings, interrupt state and transaction.
Keep the context alive through fragment destruction. Rust holds a share of the engine
and drops the C++ fragment first.

### Binding and execution

`build()` parses types and declares streams before creating the catalog views and lowering
the Substrait plan. It publishes the built fragment and object-store capture after commit.
A failed build rolls back and can be retried. The binding mutex covers an independent build or
the single transaction of `execute_substrait()`, including its inline execution. This
serializes changes to shared views through commit. Fragment execution and destruction do
not need this mutex.

`run()` executes synchronously in a fresh transaction. Both execution modes publish results
and enable relay only after commit. A failed commit discards any materialized result and
poisons intermediate output. For asynchronous execution,
use `start()` followed by one `wait()`. Both paths require closed inputs and each
execution holds a query permit through retirement. With one query slot, independent
executions still queue. Build and submission can proceed while another fragment runs.

1. `start()` prepares an independent cancellation handle before starting the worker.
   A throw rejects submission. On success the worker owns the transaction and may
   already have finished or still be waiting for admission.
2. Give the returned handle to any thread. `cancel()` is idempotent and touches only
   this submission. Dropping the handle allows execution to continue. A late cancellation
   cannot change a completed outcome or affect another execution.
3. The owner calls `wait()` to join through transaction cleanup, including failed
   admission. An unmatched wait throws. A joined worker returns an `ExecutionStatus`
   and may supply diagnostic text through `execution_error()`. The first window failure
   determines the status. When the window has no classification, the adapter uses the
   original exception type, including failures while opening the window. Source mismatches
   give `SourceError`, exhausted GPU OOM retries give `AllocationFailure`, and other
   exhausted retries give `Failed`. Diagnostics are optional. Destroying the fragment
   with a join outstanding requests a local stop and joins before destroying the plan,
   connection or captured resources.
4. After successful completion use `result_to_arrow()` for results or `relay_from()`
   for intermediate output. The FFI checks that both fragments belong to the same
   `Context` before requesting a same-runtime relay. If either uses shared admission,
   both must have been created by the same `SharedAttempt`. A reused key cannot
   authorize a relay. An ownership mismatch is rejected before moving any batch
   or closing the target sender.
   The default internal relay still requires a single `ClientContext`.

The fragment itself has one owner at a time. While the worker owns the connection, the
owner can wait or destroy the fragment. Share a separate signal with a concurrent waiter.

### Shared admission through the FFI

Use this path when several local fragments need to run together under one logical slot.
The host supplies the complete query ID, a generation, stable workers and any deadline.
It retains the attempt across gaps between submissions and decides which peers to stop.

1. Create one `FragmentFactory` with the context before lending its primary connection.
   Call `shared_attempt()` once per attempt. Run `admit()` exactly once on a
   separate blocking path. It can wait for a slot while other threads prepare fragments.
2. Create each fragment through the attempt. Obtain `execution_control()` before
   submission so an early cancellation has a destination. Declare streams and call
   `prepare_shared()`. A private connection, temporary views and a per-build snapshot
   let this path avoid the primary connection mutex. Catalog and file access can block.
   Before admission, planning excludes maintenance without charging an execution slot.
   Read the control version before preparation. Pending maintenance rolls back the
   preparation and returns `kPendingMaintenance`. Use `wait_for_change()` with the
   saved version. The last maintenance release or withdrawal wakes the control
   even if another query still owns the only slot. A new request may intervene.
   Retry after admission or maintenance changes. An admitted owner can continue through
   pending maintenance. The usual pin epoch check still runs at window entry.
3. Close ordinary inputs and install any independent route probe before `submit_parked()`.
   A throw rejects submission. Success transfers the connection to one joinable worker.
   It holds no transaction or window while parked. This is the point at which the host
   can acknowledge deployment, even if admission and the route are pending.
4. On a scheduler thread, read `version()` before calling `try_activate()`.
   On pending admission or route, call `wait_for_change()` with that version and
   recheck. Notify with `routes_changed()` after publishing a route. An independent
   probe retains its own state and runs outside the control mutex. A concurrent stop
   defeats a stale ready answer. Even while admission is pending, a thrown probe
   error reaches the worker without acquiring a slot. A ready answer still requires
   a grant and is checked again on retry. Only one activation can release the worker. Stops and deadlines can also wake a parked worker.
   A member's control and its execution credential observe the same withdrawal signal.
   A repeated cancel cannot report a stopped control while the signal is still in transit.
   A window already published observes cancellation cooperatively.
5. Join once with `wait()` to obtain the terminal status. Dropping the fragment
   stops and joins its own worker. Controls can outlive the engine. They own no query
   permits. `finish()` seals the attempt after all preparations and submissions
   are dropped or joined. It can withdraw an empty queued attempt. Join that admission
   caller too. Dropping the owner cancels any unfinished attempt.

When registration reduces the host budget, call `SharedAttempt::tighten_deadline(end)`
on the original attempt, outside host locks. Rust takes an absolute `Instant`, C++ a
`steady_clock::time_point`. Rust brackets a native reading with two host readings
and uses the later host reading to avoid extending the original absolute budget.
The accepted bracket spans at most 100 microseconds. Four unsuccessful samples
return `SiriusError::ClockSampling` before creating the native attempt. This applies
even to an initially untimed attempt because subsequent updates use the same offset.
Keep the original absolute deadline on any retry.
The host must merge any updates that raced publication of its handle. A change wakes
the versioned controls and parked workers. A probe already in progress may finish,
but its answer is rechecked. Running work observes cancellation cooperatively.

Read `Fragment::wait_origin()` after the single `wait()`. ActivationDeadline and
ActivationCancelled precede worker credential delivery. ExecutionDeadline and
ExecutionCancelled can arise before window publication or during execution. Commit
identifies an exception thrown by the worker's commit. Other includes success and
untagged errors. These facts belong to the effective exception (opening error first).
A rethrow may carry another member's stop. The host must use evidence of propagation
and its own withdrawal decisions to assign blame. Neither a late read nor a failed
second wait changes the saved fact.

Keep the C++ context alive through factory, attempt and fragment destruction. Rust performs
this retention automatically. No part of this path counts expected members, propagates
a local failure to siblings, supplies a default timeout or imposes a physical window limit.

## Tests

| File | Catch2 tags | Covers |
|---|---|---|
| `test/cpp/exec/test_stream_bind_catalog.cpp` | `[stream_bind_catalog]` | Catalog verbs |
| `test/cpp/exec/test_streaming_fragment.cpp` | `[integration][streaming_fragment]`, `[integration][streaming_fragment_control]` | Spec errors; relay preconditions (FRAG-7); failed runs and single-use calls (FRAG-8); hash partitioning (FRAG-9), with INTEGER and BIGINT senders (FRAG-9b); out-of-order builds and runs (FRAG-10); a window between `build()` and `run()` (FRAG-11); `run()` guards (FRAG-12); runs from two threads (FRAG-13) |
| `test/cpp/exec/test_streaming_fragment.cpp` | `[isolated_context][streaming_fragment]` | Build during execution on another connection with the same input stream ID and different data (FRAG-19); unpin waits for planning, invalidates the plan, and a rebuilt fragment returns the expected rows (FRAG-20) |
| `test/cpp/integration/test_pin_table_mvcc_update.cpp` | `[pin_table_mvcc_update]` | A guarded writer builds a fragment while maintenance waits for the writer to finish |
| `test/cpp/exec/test_sirius_ffi_embedder.cpp` | `[isolated_context][sirius_ffi]` | Public FFI with Substrait built in the test: leaf result, `relay_from` chain, builds before runs (one and two threads), `build()` and `run()` on different threads, drop after `build()`, a failed `build()`, a hash key on one output, concurrent `run()` and `execute_substrait`. The `[ffi_shared]` subset covers parked submission, cancellation races, late routes, maintenance and overlapping windows on one slot. The `[ffi_async]` subset covers queued cancellation and drop, rollback, two-slot overlap and asynchronous relay |
| `test/cpp/exec/test_sirius_ffi_fragment.cpp` | `[isolated_context][sirius_ffi]` | Rollback of a `build()` that fails while resolving input types |

`[isolated_context]` tests bring up their own `SiriusContext` and GPU pools; the listener in
`test/cpp/unittest.cpp` pauses the shared test environments around them.

The opt-in `[fragment_plan_adoption]` test fails the allocation of the plan's shared
control block on both the caller and worker threads. It first checks ownership without
dereferencing a potentially destroyed sink. Run it separately on an unstripped Linux
x86-64 GCC Release build with the default single query slot. The helper matches the
return address of the one direct `operator new` call in `sirius_engine::initialize`.
Recompute the address after each link. If the compiler emits a different sequence,
the address check stops the command.

```bash
pixi run bash <<'SH'
set -euo pipefail
ut=build/release/test/cpp/sirius_unittest
read -r start size < <(nm -SC --defined-only "$ut" |
  awk '/ [Tt] sirius::sirius_engine::initialize\(/ && !/clone/ {print $1, $2}')
pc=$(objdump -Cd --no-show-raw-insn --start-address="0x$start" \
  --stop-address="$((16#$start + 16#$size))" "$ut" |
  awk '/call.*operator new\(unsigned long\)/ {getline; sub(/:$/, "", $1); print $1}')
[[ $pc =~ ^[[:xdigit:]]+$ ]]
SIRIUS_HOST_FAULT_SHELL_RANGE="$pc:1" \
  LD_PRELOAD="$PWD/build/release/libsirius_host_allocation_fault.so" \
  "$ut" '[fragment_plan_adoption]'
SH
```

## Remaining stream operations

Asynchronous execution retains store-and-forward relay. Every declared input must close
before submission. Live Exchange edges and remote worker binding remain separate
[FFI work](https://github.com/sirius-db/sirius/issues/2989).
