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
| **Connection** | Borrows the caller's `ClientContext` | `Context` owns an embedded `duckdb::DuckDB`; each `Fragment` owns a `Connection` to it |
| **Transaction** | The caller supplies one for `build()` and `run()` | `build()` and `run()` each run in their own |
| **Query window** | `run()` opens and closes it | Same; `Fragment` forwards to `streaming_fragment` |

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
frag.build();                          // plans; holds the slot only for create_plan
frag.run();                            // opens the query window, blocks, closes it
drain(frag, 0);                        // pull() until drained
```

```cpp
// Embedder: each Fragment owns its connection.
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
CREATE OR REPLACE TEMP VIEW sirius_stream_<id> AS SELECT * FROM sirius_stream_source(<id>)
```

The view is temporary, so it exists on the connection that created it only. Two fragments that
read the same stream id each create their own. In the database's catalog, two builds at the same
time would fail with a write-write conflict.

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
  `sirius::ffi::Context::Impl::open_connection()` installs it on each of the embedder's
  connections. Without it, `catalog_for()` throws.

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
  std::optional<exchange_output> exchange_output;     // see "Exchange edges"
  std::optional<exchange_edges> edges;                // see "Exchange edges"
};
```

**Constructor.** A plan source is required. Empty `outputs` is a `RESULT_COLLECTOR`. More than one
output requires `partitioning` (a gather to N outputs would leave N-1 empty). `partitioning` on
fewer than two outputs is rejected, so `declare_output_broadcast()` or `declare_output_hash_key()`
on 0 or 1 outputs fails at `build()` instead of silently routing every row to one destination.

**`build()`** declares the inputs on fresh repositories, runs `plan_source`, generates the
physical plan, and roots it in a `sirius_physical_streaming_sink` or
`sirius_physical_materialized_collector`. The root waits in `_plan_root` until `run()`.

- **No query window.** It holds the query-lifecycle slot (`SlotGuard`) only around
  `create_plan()`, which reads the pinned-table registry, and records that registry's epoch. The
  slot is taken with planning access, which is shared: a build waits for a pin or an unpin, not
  for a running query or fragment. The transparent path usually plans this way too, but re-plans
  inside the window when the epoch changed or a prepared statement executes again. Any number of
  fragments can be built before any runs, and a fragment can be built while others run.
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

**`start()`, `wait()`, `cancel()` and `run()`**

- `start()` requires every input closed; otherwise it throws and the fragment stays startable.
  Waiting inside the window would block every other query on the engine. It then starts the run
  on a thread of its own and returns: it waits neither for admission nor for rows. A caller that
  must wrap the run, in a transaction for example, passes a `run_scope`, which is called on the
  run's thread.
- The run opens a `StandaloneQueryScope`, rejects the plan if a table was pinned or unpinned
  since `build()`, builds the `sirius_engine` on the window's query id, executes, and calls
  `finish()`. A fragment without `fragment_spec::group` takes a query admission permit of its
  own for the window: another fragment's run, on another connection, runs beside it while the
  admission limit allows and otherwise waits for a permit. A fragment with a group runs under
  the group's permit (see [Query groups](#query-groups)). A second `start()` of the same
  fragment throws.
- `wait()` blocks until the run is over and reports how it ended: `completed`, or `cancelled`
  when the host ended the query normally. It throws the run's error, or the cause that stopped
  the run. It returns no rows: a result fragment's are read with `take_result()`.
- `cancel(reason)` asks the run to stop from any thread: it interrupts the connection and aborts
  the query of the fragment's exchange edges. A member of a group stops its whole group.
- When the run fails it poisons every output, then closes the window; otherwise a peer in
  `wait()` on an output would block forever (the S2/S3 hazard in
  [Streaming Sessions](streaming-sessions.md#execbatch_stream)). A result whose `QueryResult`
  carries an error also fails the run. A failed run is final, and `pull()` rethrows its cause.
- After the run the engine owns the plan and the fragment owns the engine, so outputs stay
  pullable; query-window cleanup does not destroy them.
- `run()` is `start()` then `wait()`.

Do not open a `StandaloneQueryScope` around `build()` or `run()`: on the same thread both fail
with "nested execution window"; on another thread they wait for the slot.

**`relay_from(source, source_stream, input_stream, sender)`** moves every batch parked on
`source`'s output into this fragment's input, then closes `sender`. Before anything moves it
checks: both fragments built, the source has run successfully, this fragment has not run, a shared
engine (the two fragments may be on different connections of it, since batches and repositories
belong to the engine), the source is not a result fragment, the input is declared, the sender is in the
input's expected set (when one is declared), and column count and types match
`source.sink_types()`. The source must have run because "nothing parked" on an open stream looks
the same as "ended"; relaying early would close the input after zero batches. One failure comes
after a batch moves: if the input already ended, the first push is refused and that batch is lost.
`pull`, `close_input`, and `drained` wrap the session, which is not public.

**Member declaration order is the lifetime contract** (C++ destroys in reverse; reordering is a
use-after-free): repositories, then `_result_plan` (a `RESULT_COLLECTOR` references it), then
`_plan_root` and the engine (one owns the plan, whose operators the session points at), then
`_session`, which is destroyed first.

## Exchange edges

**Files:** `src/exchange/fragment_edges.{hpp,cpp}`

On a [host-planned worker](distributed-sirius.md#host-planned-workers), a fragment's input or output
can go through the exchange instead of a stream of this process. The spec carries the data, and
`fragment_edges` lowers it to the exchange operators:

```cpp
struct exchange_input  { std::uint32_t exchange_id; std::size_t sender_count; };   // stream_input_spec::exchange
struct exchange_output { std::uint32_t exchange_id; op::exchange_spec routing; };  // fragment_spec::exchange_output
struct exchange_edges  {                                                           // fragment_spec::edges
  std::shared_ptr<exchange::exchange_service> service;
  std::uint64_t query;
};
```

| Declared | Lowered to | By |
|---|---|---|
| An input with `exchange` | An unordered `EXCHANGE_SOURCE` with a sender count, in place of the `STREAMING_SOURCE` | `make_fragment_source()`, from `create_streaming_source_plan()` |
| `exchange_output` | An `EXCHANGE_SINK` at the plan's root, in place of the `STREAMING_SINK` | `make_fragment_sink()`, from `build()` |

- **Stream ids.** `query` is the host's number for the query, from 1 to 2^44 - 1: the same for
  every fragment of the query on every worker. Exchange `n` is stream `make_stream_id(query, n)`,
  so the two ends of an edge name the same stream.
- **Spec errors.** An exchange input or output needs `edges`. An exchange output excludes
  `outputs` and `partitioning`.
- **An exchange input takes no push, close or relay.** Its source attaches to the stream in
  `build()`: what the senders sent before is replayed into it, and what arrives later queues on
  it. `start()` does not need it closed. The run waits until `sender_count` workers have ended the
  stream, and holds the query window while it waits. A sender on the same worker runs meanwhile
  on another connection (see [Concurrent fragments](#concurrent-fragments)): under the same
  permit when both are members of one [query group](#query-groups), and otherwise only if the
  admission limit leaves it a permit of its own. The source has no port, so what queues on it stays
  outside any repository and cannot spill (#2376).
- **A failed `build()` loses the input.** The source detaches when its plan is destroyed, and the
  exchange drops what arrives for a detached stream. Abort the query; do not build the fragment
  again.
- **Hash key casts.** A hash routing without `key_cast_types` gets the casts described above for
  the streaming sink, and `normalize_key_casts`, so two exchanges that feed one join route an
  `INTEGER` key and a `BIGINT` key alike.
- **Engine.** A pipeline head that is an `EXCHANGE_SOURCE` without a child is scheduled when the
  query starts, as a `STREAMING_SOURCE` is. A pipeline whose sink is an `EXCHANGE_SINK` without a
  parent is query-terminal: the run ends once the sink has ended its stream to every target.
  Neither occurs in a plan that `distribute_plan()` rewrote, where every `EXCHANGE_SINK` is the
  child of its `EXCHANGE_SOURCE`.

**The host ends the query.** A worker can run several fragments of one query, one after another
or at the same time.
A fragment's window is therefore not tied to the query, and a fragment's end does not retire it:
`exchange_service::forget()` would drop the rows that arrive for the query's next fragment on
this worker.

- `run()` of a fragment with an exchange output waits, up to a minute, until the exchange holds
  none of the batches the query sent. Then the window closes.
- A failed `run()` aborts the query on every worker (`exchange_service::abort()`). A fragment that
  waits for this one then fails with the abort.
- `exchange::end_query(service, query)` waits for sent batches the same way, then forgets the
  query. The host calls it on each worker once the query's fragments there have returned, also
  after an abort: `forget()` drops the abort too. For fragments in a
  [query group](#query-groups) the engine calls it when the group ends.

## Query groups

**Files:** `src/exec/query_group.{hpp,cpp}`, `src/exec/query_admission.hpp`

A host with its own scheduler sends a worker the fragments of one query one at a time, in any
order. A query group is those fragments in one engine. `fragment_spec::group` names it: an id,
which the FFI takes from the fragment's exchange query number, and `query_group_options`, which
every member states alike: how many members the group expects and a timeout.

| Event | What the group does |
|---|---|
| First `start()` | Makes the group and queues it for one `access::query` permit. |
| Later `start()` | Joins. Refused on other options, beyond the expected count, or when the id has ended. A member that joins an admitted group runs at once. |
| A member runs | In a `StandaloneQueryScope` of its own, with a member ticket (`query_admission::member_ticket()`) as its window id and no permit of its own. `admission_counts().active_queries` counts the group once. |
| A member fails | The first failure is the group's cause. Every other member is stopped: one that waits for the permit wakes, one that runs gets its stop request. Each `wait()` throws that cause. |
| `query_group_registry::cancel()` | Stops the group with the host's reason, as a failure or as a normal end. After a normal end a stopped member is `cancelled`, not failed. A cancel that finds no group records the id as ended. |
| Timeout | A watcher thread of the registry stops the group with a deadline error. |
| Last member retires | Once the group is sealed (every expected member joined) or stopped, it ends: the exchange forgets the query, the permit is released, and the id is remembered as ended. |

- **One permit.** A receiver that starts before its sender waits for rows under the group's
  permit, and the sender joins and runs. Outside a group each fragment takes a permit of its
  own, and a limit below the number of fragments a query has on the worker leaves a sender
  waiting for admission behind its receiver.
- **The group holds its permit until it is sealed.** Members that do not overlap, a sender that
  finished before its receiver arrived for example, are still one admission. The timeout bounds
  a group whose expected members never all arrive.
- **Several queries at once.** Each worker admits groups in its own arrival order, and nothing
  admits a query across workers. With a limit below the number of queries the host runs at
  once, two queries can each hold one worker's permit while their fragments on the other worker
  wait for it, until a timeout stops them. The host keeps its concurrent queries at or below
  `sirius.max_concurrent_queries`.
- **What the group knows of a member.** A window ticket, a stop request and an outcome
  (`query_group_member`). It names no fragment and no connection, so another kind of member can
  join the same group.
- **Stopping a run.** A fragment's stop request interrupts its connection and aborts the query
  of its exchange edges. The engine polls the interrupt while it creates and awaits the query;
  a member that waits for rows ends on the abort.

## Embedder API: `sirius::ffi::Context` plus `Fragment`

**Files:** `include/sirius/ffi.hpp`, `src/sirius_ffi.cpp`

`Context` owns one engine (`duckdb::SiriusContext`) and an embedded `duckdb::DuckDB`, shared by
every `Fragment` from `make_fragment()`, and one `Connection` for `execute_substrait`,
`pin_table` and `unpin_table`. Each `Fragment` owns a `Connection` of its own, with its own
`stream_bind_catalog`. `Context::Impl::open_connection()` sets up both kinds alike.
`Fragment` is a PIMPL around one `streaming_fragment` and keeps only its declarations; built, run,
and result state, the relay checks, and output poisoning all live in `streaming_fragment`. No
declared output means a result fragment, drained with `result_to_arrow()`.

```
build():  ┌─ in_transaction ──────────────────────────────────────────────────┐
          │ resolve_inputs()           type-name parsing needs a catalog lookup
          │ streaming_fragment ctor    validates outputs and partition mode
          │ streaming_fragment::build()
          │   declare inputs; plan source: create_stream_views(), lower_substrait()
          │   create_plan under the slot; erase the declared ids
          └───────────────────────────────────────────────────────────────────┘
run():    ┌─ in_transaction ─ streaming_fragment::run() ───────────────────────┐
          └───────────────────────────────────────────────────────────────────┘
```

- **One transaction each.** Type-name parsing, `CREATE VIEW`, lowering, and scans (which read
  DuckDB MVCC state) need one. `execute_substrait` wraps build, run, and `take_result()` in a single
  transaction. Views are created after `build()` declares the streams, so they bind against the
  real schemas.
- **Rollback on failure.** `in_transaction(serial, conn, body)` commits on success and otherwise
  rolls back and rethrows the original error, even if the rollback fails. Rolling back discards
  views a failed `build()` already created. The `streaming_fragment` is handed to `Fragment` only
  after the commit, so a failed FFI `build()` leaves the `Fragment` unbuilt and retryable.
- **One transaction at a time per connection.** A second `BEGIN` on a connection would fail and
  invalidate the open transaction, so `in_transaction` holds the connection's mutex. A `Fragment`
  has its own connection and mutex: its `build()` and `run()` wait for each other only.
  `execute_substrait` uses the `Context`'s connection and its `conn_mutex`.

**Exchange edges.** `make_context_with_exchange()` creates a `Context` that is one worker of a
world. On it, `Fragment::set_exchange_query()` gives the fragment its query number, and
`declare_exchange_input()` and `declare_exchange_output()` declare its
[exchange edges](#exchange-edges) on the exchange the `Context` is connected to.
`Context::end_exchange_query()` ends a query on this worker, and `Context::abort_exchange_query()`
fails one on every worker for a failure the host learns of elsewhere. Neither takes a connection's
mutex, so neither waits for a run in progress. `Fragment::set_query_group()` makes a fragment a
member of the [query group](#query-groups) of its exchange query; `Fragment::start()` and
`wait()` are the engine's lifecycle, with the run's transaction opened on the run's thread; and
`Context::cancel_query()` stops a group, as a failure or as a normal end. A host that uses groups
needs neither `end_exchange_query()` nor a permit per fragment. A fragment's connection starts from the session
options that `make_context_with_exchange()` set on the `Context`'s connection, so it plans as a
host-planned worker of the same world. Each `build()` asks for the exchange through those options;
a world of one connects at the first fragment that asks.

### Concurrent fragments

The fragments of one `Context` can be made, built and run at the same time on different threads,
and beside `execute_substrait`. The case that needs it is a worker that runs both ends of an
exchange: the receiver's `run()` waits for its senders, and a sender on the same `Context` is
built and run meanwhile.

- **`build()` takes no admission permit.** It plans with shared planning access, so it does not
  wait for a fragment that runs.
- **A run in a query group shares the group's permit.** The fragments of one query on the
  worker run at once under one permit, whatever the limit, so the default limit of 1 runs one
  query at a time however many fragments it has.
- **A run outside a group holds a query admission permit of its own** through execution and
  retirement, also while it waits for the senders of an exchange input.
- **The limit is `sirius.max_concurrent_queries`**, 1 by default (see
  [Concurrent SQL queries](concurrent-queries.md)). To run N queries, or N fragments outside a
  group, at once, configure N or more, which requires `per_stream_reservation: false`.
- **A run that finds no permit waits for one**, as a query does. Outside a group, with a limit
  too small, a receiver holds its permit while the senders it waits for are never admitted.
  Nothing detects this. `Context::abort_exchange_query()` fails the receiver, which gives its
  permit back, and each sender then fails once it is admitted.

## Tests

| File | Catch2 tags | Covers |
|---|---|---|
| `test/cpp/exec/test_stream_bind_catalog.cpp` | `[stream_bind_catalog]` | Catalog verbs |
| `test/cpp/exec/test_streaming_fragment.cpp` | `[integration][streaming_fragment]`, `[integration][streaming_fragment_control]` | Spec errors; relay preconditions and a relay between two connections (FRAG-7); failed runs and single-use calls (FRAG-8); hash partitioning (FRAG-9), with INTEGER and BIGINT senders (FRAG-9b); out-of-order builds and runs (FRAG-10); a window between `build()` and `run()` (FRAG-11); `run()` guards (FRAG-12); runs from two threads (FRAG-13); an interrupt stopping a run that retries out-of-memory (FRAG-14) |
| `test/cpp/exchange/test_exchange_fragment_edges.cpp` | `[exchange][fragment_edges]` | Exchange edges between fragments on the workers of one process: hash, gather, a receiver that runs while its sender is built and run on another connection, a `DECIMAL` hash key to two targets, a join of two exchange inputs, three senders run one after another, a failed sender, `end_query()`, spec errors |
| `test/cpp/exec/test_sirius_ffi_embedder.cpp` | `[isolated_context][sirius_ffi]` | Public FFI with Substrait built in the test: leaf result, `relay_from` chain, builds before runs (one and two threads), `build()` and `run()` on different threads, drop after `build()`, a failed `build()`, a hash key on one output, concurrent `run()` and `execute_substrait`, `interrupt()` while idle and during a run, exchange edges in a world of one with `end_exchange_query()` and `abort_exchange_query()`, fragments of one `Context` at the same time (a receiver that runs while its sender is built and run, two builds of one stream id, two runs, `interrupt()` of two runs, a sender that waits for a permit), a result stream that outlives its `Fragment` |
| `test/cpp/exec/test_query_group.cpp` | `[query_group]` | The group alone, over an admission monitor: one permit for all members, a member that joins an admitted group, the permit kept until the group is sealed, refused members, the first failure, a stop that wakes a waiting member, a normal end, a cancel before the first member, the deadline, groups admitted in turn |
| `test/cpp/exec/test_streaming_fragment_group.cpp` | `[integration][streaming_fragment][query_group]` | `start()`, `wait()` and `cancel()` of a fragment; two fragments of a group queued once behind another query; a cancel, a normal end and the deadline of a group; a fragment refused by an ended group |
| `test/cpp/exec/test_sirius_ffi_fragment.cpp` | `[isolated_context][sirius_ffi]` | Rollback of a `build()` that fails while resolving input types |

`[isolated_context]` tests bring up their own `SiriusContext` and GPU pools; the listener in
`test/cpp/unittest.cpp` pauses the shared test environments around them.

## Not yet ported

`Fragment::run()` blocks until `sirius_engine::execute()` finishes, so fragments joined by
in-process streams run store-and-forward and every such input must be closed first. `relay_from()`
only moves batches parked on a finished local source. An [exchange input](#exchange-edges) is
the exception. Remote senders need `push_arrow`, `pull_arrow`, and `drained` on
`sirius::ffi::Fragment`, plus non-blocking execution, tracked in
[#1590](https://github.com/sirius-db/sirius/issues/1590).
