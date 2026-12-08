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
| **Connection** | Borrows the caller's `ClientContext` | `Context` owns an embedded `duckdb::DuckDB` and `Connection` |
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
// Embedder: owns the connection.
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
  operator_source operators;                          // or: ClientContext& -> physical operators
  std::map<stream_id_t, stream_input_spec> inputs;    // schema + expected senders per input
  std::vector<stream_id_t> outputs;                   // outputs[i] = partition i; empty = result
  std::optional<op::partition_spec> partitioning;     // illegal when outputs.size() < 2
  std::optional<exchange_output> exchange_output;     // see "Exchange edges"
  std::optional<exchange_edges> edges;                // see "Exchange edges"
};
```

**Constructor.** Exactly one of `plan_source` and `operators` is required. Empty `outputs` is a `RESULT_COLLECTOR`. More than one
output requires `partitioning` (a gather to N outputs would leave N-1 empty). `partitioning` on
fewer than two outputs is rejected, so `declare_output_broadcast()` or `declare_output_hash_key()`
on 0 or 1 outputs fails at `build()` instead of silently routing every row to one destination.

**`build()`** declares the inputs on fresh repositories, runs `plan_source`, generates the
physical plan, and roots it in a `sirius_physical_streaming_sink` or
`sirius_physical_materialized_collector`. The root waits in `_plan_root` until `run()`.

With `operators` set, `build()` calls it instead: the caller returns the body as physical
operators, and nothing binds, optimizes or plans it. The body then runs the operators, in the
order, that the caller built. `exchange::make_fragment_source()` makes the leaf of an exchange
input; the inputs are already declared when `operators` runs.

- **No query window.** It holds the query-lifecycle slot (`SlotGuard`) only around
  `create_plan()`, which reads the pinned-table registry, and records that registry's epoch. The
  transparent path usually plans this way too, but re-plans inside the window when the epoch
  changed or a prepared statement executes again. Any number of fragments can be built before any runs.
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
  the window would block every other query on the engine.
- Opens a `StandaloneQueryScope`, rejects the plan if a table was pinned or unpinned since
  `build()`, builds the `sirius_engine` on the window's query id, executes, and calls `finish()`
  before returning. Another fragment's concurrent `run()` waits for the slot; a second `run()` of
  the same fragment throws.
- On an exception it poisons every output, then closes the window and rethrows; otherwise a peer
  in `wait()` would block forever (the S2/S3 hazard in
  [Streaming Sessions](streaming-sessions.md#execbatch_stream)). A result whose `QueryResult`
  carries an error also fails the run. A failed `run()` is final, and `pull()` rethrows its cause.
- After `run()` the engine owns the plan and the fragment owns the engine, so outputs stay
  pullable; query-window cleanup does not destroy them.

Do not open a `StandaloneQueryScope` around `build()` or `run()`: on the same thread both fail
with "nested execution window"; on another thread they wait for the slot.

**`relay_from(source, source_stream, input_stream, sender)`** moves every batch parked on
`source`'s output into this fragment's input, then closes `sender`. Before anything moves it
checks: both fragments built, the source has run successfully, this fragment has not run, a shared
`ClientContext`, the source is not a result fragment, the input is declared, the sender is in the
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

For a [host-planned fragment](distributed-sirius.md#host-planned-fragments), an input or the output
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
  it. `run()` does not need it closed. It waits until `sender_count` workers have ended the stream,
  and holds the query window while it waits. The source has no port, so what queues on it stays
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

**The host ends the query.** A worker can run several fragments of one query, one after another.
A fragment's window is therefore not tied to the query, and a fragment's end does not retire it:
`exchange_service::forget()` would drop the rows that arrive for the query's next fragment on
this worker.

- `run()` of a fragment with an exchange output waits, up to a minute, until the exchange holds
  none of the batches the query sent. Then the window closes.
- A failed `run()` aborts the query on every worker (`exchange_service::abort()`). A fragment that
  waits for this one then fails with the abort.
- `exchange::end_query(service, query)` waits for sent batches the same way, then forgets the
  query. The host calls it on each worker once the query's fragments there have returned, also
  after an abort: `forget()` drops the abort too.

## Instance plans

**Files:** `src/plan/lower_instance_plan.{hpp,cpp}`

An instance plan of the public plan API (`sirius_plan_create_instance()`,
`sirius::Plan::create_instance()`) is one stage of a host-planned query as one worker runs it.
The host states no name for a stage. Its name is derived from its terminal: `S<k>` for the sink
of exchange `k` and `S:<name>` for an output.
`plan::lower_instance_plan(plan, bindings)` turns it into a `fragment_spec`:

| Plan node | Lowered to |
|---|---|
| Exchange source | An input with `exchange`: stream id and exchange id are the node's id, the sender count is its sender set's size |
| Exchange sink | `exchange_output`: a hash on its keys to the ranks of its target set, a broadcast to all of them, or a gather to the rank of its one target |
| Output | A result fragment |
| Split scan | `GPU_SCAN` of the splits' files, the schema's columns by name, and each file's byte ranges. With runtime filters, under a `DYNAMIC_FILTER` endpoint that shares its filter channel |
| Partial aggregate | `HASH_GROUP_BY`, whose output is the states |
| Final aggregate | `PARTITION` on the keys under `MERGE_GROUP_BY` of the states |
| Aggregate with keys and no measure | The same operators with no aggregate, which give the distinct keys, as the planner lowers a `DISTINCT` |
| Partial or final aggregate without keys | `UNGROUPED_AGGREGATE`, or `MERGE_AGGREGATE` |
| One-phase aggregate | `HASH_GROUP_BY` under `PARTITION` on the keys under `MERGE_GROUP_BY`, as the planner wraps a `GROUP BY`; without keys, `UNGROUPED_AGGREGATE` under `MERGE_AGGREGATE` |
| Filter | `FILTER` over the predicate as a `sirius::ast::node` |
| Project | `PROJECTION` over its expressions as `sirius::ast::node`s |
| Hash join | `HASH_JOIN` with the first input as probe (`children[0]`) and the second as build (`children[1]`), and the planner's `PARTITION` and `CONCAT` under each side (`planner::make_partitioned_join()`). An inner join is `JoinType::INNER`; a left semi join is `JoinType::SEMI`, whose output is the probe's columns; a left outer join is `JoinType::LEFT`, whose build columns are NULL for a probe row without a match; a right semi join is `JoinType::RIGHT_SEMI`, whose output is the build's columns, and it keeps its build rows and streams its probe rows through them (`set_kept_build_streaming(true)`, set before the wrapping) whatever the sizes of the two; a right anti join is `JoinType::RIGHT_ANTI`, whose output is the build's columns, and it keeps its build rows and streams its probe rows the same way; a right outer join is `JoinType::RIGHT`, whose probe columns are NULL for a build row without a match, and which has the probe rows of a partition whole and streams its build rows; a null-aware left anti join is `JoinType::MARK` with no delimiter types, whose output is the probe's columns and a Boolean mark (true for a probe row with a match, false for one without, NULL for one without whose key or any build key is NULL), under a `FILTER` that keeps the rows whose mark is false and a `PROJECTION` that drops the mark, as DuckDB states a `NOT IN`. The join knows of the NULL build keys it reads, so each worker of the stage reads the whole build input, as a broadcast gives it. The runtime filters it builds are its `dynamic_filter_publish_plan`; a left outer, a right semi, a right anti, a null-aware left anti and a right outer join have none, as the plan API refuses them |
| Nested-loop join | `NESTED_LOOP_JOIN` of type `INNER` without conditions, the planner's cross product (`make_cross_product_join()`), whose tasks aim for `cross_join_task_bytes` of output, with the first input as probe (`children[0]`) and the second as build (`children[1]`) and the planner's `PARTITION` and `CONCAT` under each side (`planner::make_partitioned_join()`). The node states no condition: one on its pairs is a filter node above it, so a `FILTER` over the join's output, as the planner lowers an inner join on any condition. It builds no runtime filter |
| Sort | `ORDER_BY` under `SORT_KEY_SAMPLE`, `SORT_SAMPLE`, `SORT_PARTITION` and `MERGE_SORT`, as the planner wraps a sort (`planner::make_total_sort()`) |
| Top-N | `TOP_N`, which keeps the first rows of each batch, under `MERGE_TOP_N`, which keeps the first of them all, as the planner wraps a top-N |

`instance_bindings` supplies what a plan leaves open: the rank of each worker of a worker set,
this rank's `exchange_service`, and the host's query number. A rank is the exchange's number for
a process (`exchange::worker_t`, which the exchange calls a worker); this section says rank to
keep it apart from the workers of a worker set.

- **Each node becomes the operator it names.** The spec carries an operator source, so the
  fragment runs no DuckDB binder or optimizer and no plan generator: a stage keeps the operators,
  the aggregate phase and the order its host stated. A scan stage of TPC-H query 1 runs
  `GPU_SCAN -> FILTER -> PROJECTION -> HASH_GROUP_BY -> EXCHANGE_SINK`; its final stage runs
  `EXCHANGE_SOURCE -> PARTITION -> MERGE_GROUP_BY -> EXCHANGE_SINK`.
- **The two aggregate halves are the planner's.** `HASH_GROUP_BY` is the local half the planner
  puts under a `PARTITION`, and `MERGE_GROUP_BY` the half above it; the SQL distributed path
  puts its exchange between the same two. A one-phase aggregate (`SIRIUS_AGGREGATE_SINGLE`) is
  both halves in one stage, built by hand as the planner's `wrap_hash_group_by()` builds them.
  The host states it where every row of a group is on one worker: TPC-H query 3 sums the revenue
  by order above a join whose two inputs are hashed on the order key.
- **A scan states its own contract.** A planned scan validates its splits against the contract
  DuckDB's bind gave it. This one allocates a contract from the plan's schema, with no bound
  read view, and reads its columns by name.
- **A join keeps its sides.** The plan says which input builds the hash table, and the lowering
  swaps nothing: no optimizer picks a build side or a join order. The join is made by
  `planner::make_hash_join()`, so it takes the planner's settings from the operator parameters.
- **A runtime filter is a dynamic filter the host placed.** A split scan names the filters it
  applies (`sirius_runtime_filter`: an id, a column and a wait) and a hash join the filters it
  builds (an id and a key position, in its `sirius_join_options`). The lowering wires them with
  the planner's machinery and none of its decisions: the scan gets one `sirius_dynamic_filter_set` channel, a consumer on it and a
  `DYNAMIC_FILTER` endpoint above it, as `assemble_gpu_scan_leaf()` builds a filtered scan, and
  the join gets a `dynamic_filter_publish_plan` with one admitted key per key position a filter
  is built from and one scan-route target per channel, bound to the scan's column. The key's
  domain is left unknown, so no coverage gate drops a filter the host planned. The join
  publishes when its build input arrives whole (one partition, or a broadcast build), also from
  an `EXCHANGE_SOURCE`; otherwise it counts `publications_skipped_build_not_whole` and the scan
  passes every row. For its filters that state `SIRIUS_FILTER_WAIT_BUILD` the scan is a
  `plan::waiting_scan` (`src/plan/waiting_scan.hpp`), a `GPU_SCAN` that makes no task before the
  build input of every join that builds one of those filters is finalized. A listener on that
  build input closes the join's publication and asks the task creator for the scan again. A
  scan whose filters all state `SIRIUS_FILTER_WAIT_NEVER` gets the endpoint and no wait: it
  starts at once, as an engine scan does, and a late filter misses the rows decoded before it.
  An id names one filter of one instance plan: each input of a join is
  lowered on its own, the join takes the scans under its probe input that name its ids, and
  two stages of one worker (`lower_worker_plans()`) can use the same id. The build input is
  lowered before the probe input, the order in which the exchange sources of a worker's chains
  take the stages that go under them. Only
  filters inside one stage are stated; the plan API has no filter that crosses an exchange.
- **An average's state is two columns.** A partial `avg` gives its sum and its count, the layout
  `HASH_GROUP_BY` emits for it, and the final phase reads them in that order. Every other
  measure's state is one column: a `min` or a `max` lowers to the engine's aggregate of that
  name in both halves, and the merge half takes the `min` of the partial `min`s. A count of a
  column's values lowers to `count` in both halves, and the merge half adds the partial counts
  up, as it does those of a count of rows.
- **Expressions are the engine's own tree.** A plan expression becomes a `sirius::ast::node`
  (reference, constant, comparison, conjunction, arithmetic call, `CASE`, `LIKE` call,
  `IS NOT NULL`, `IS NULL`, `NOT`, `year` call, `cast`, `substring` call) with the type the plan
  states; no DuckDB
  expression is bound. A NOT LIKE is a `NOT` over the `LIKE` call. A
  `LIKE` keeps the pattern the plan states: nothing rewrites `'PROMO%'` into a prefix test. An
  Int32 is `INTEGER`: the lowering adds no cast, so a scan states it for a Parquet INT32 column.
  A cast that the plan states, of an Int32 or an Int64 to a Float64, is a `sirius::ast::cast`
  to `DOUBLE`.
  A substring is a `substring` call over the String and two `BIGINT` constants, the start, which
  is 1 for the first character, and the length, as the evaluator reads them.
  The year of a date is a `BIGINT`, the type the call states and the evaluator casts cuDF's
  INT16 to. A NULL literal is a constant without a value, of the type the plan states.
- **One fragment per worker and query.** `plan::lower_worker_plans(plans, bindings)` takes every
  stage of a query that one worker runs. Where a stage reads an exchange that another of them
  sends on, the sender's `EXCHANGE_SINK` becomes the child of the reader's `EXCHANGE_SOURCE`, as
  `distribute_plan()` places a worker's own sink. The worker then runs its part of the query as
  one plan in one execution window: one admission and one arrival ticket per query, and no
  stage waits for a later one to be started. The host ends the query on the worker with
  `exchange::end_query()` when the fragment has returned.
  Stages of one worker can be two or more chains that do not feed one another, where a stage
  between them runs on other workers only. They are still one plan: with the stages given in
  dependency order, the last sink of an earlier chain goes under an exchange source of a later
  chain that only other workers send to. That source gets no row from it and keeps its pipeline
  open until the sink has finished, as the source of a worker that a gather does not target
  does. Without such a source the stages are refused when the fragment is built. A host that
  lowers stage by stage (`lower_instance_plan()`) still gets a window per stage and must run
  the stages in dependency order.
- **Refused by name:** a single-file scan, and a final aggregate whose input is not its keys
  followed by one state per measure (the merge halves read by position).
- **Invalid input:** a plan that is not an instance, a target set without a rank for each of its
  workers, and a sender set whose workers put two workers on one rank: an exchange source counts
  the ranks that ended its stream. When the fragment is built: a join that builds a runtime
  filter no scan under its probe input in the same stage applies, a scan that applies one no
  join of its stage builds, a filter built from a Boolean or Float64 key (the engine's
  membership filters take Int64, Int32, Date32 and String keys, `op::membership_key_supported()`),
  and a filter applied to a scan column whose type is not its key's.

## Embedder API: `sirius::ffi::Context` plus `Fragment`

**Files:** `include/sirius/ffi.hpp`, `src/sirius_ffi.cpp`

`Context` owns one engine (`duckdb::SiriusContext`), an embedded `duckdb::DuckDB` plus
`Connection`, and a `stream_bind_catalog`, shared by every `Fragment` from `make_fragment()`.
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
- **One transaction at a time per `Context`.** Fragments share the connection, and a second
  `BEGIN` would fail and invalidate the open transaction. `in_transaction` holds the `Context`'s
  `conn_mutex`, so concurrent `build()`, `run()`, and `execute_substrait` calls wait for each other.

`run()` holds a query admission permit through execution and retirement. `build()` does not
retain one. The FFI Context still serializes its connection; concurrent SQL admission does not
establish a concurrent streaming producer/consumer contract.

## Tests

| File | Catch2 tags | Covers |
|---|---|---|
| `test/cpp/exec/test_stream_bind_catalog.cpp` | `[stream_bind_catalog]` | Catalog verbs |
| `test/cpp/exec/test_streaming_fragment.cpp` | `[integration][streaming_fragment]`, `[integration][streaming_fragment_control]` | Spec errors; relay preconditions (FRAG-7); failed runs and single-use calls (FRAG-8); hash partitioning (FRAG-9), with INTEGER and BIGINT senders (FRAG-9b); out-of-order builds and runs (FRAG-10); a window between `build()` and `run()` (FRAG-11); `run()` guards (FRAG-12); runs from two threads (FRAG-13) |
| `test/cpp/exchange/test_exchange_fragment_edges.cpp` | `[exchange][fragment_edges]` | Exchange edges between fragments on the workers of one process: hash, gather, a `DECIMAL` hash key to two targets, a join of two exchange inputs, three senders run one after another, a failed sender, `end_query()`, spec errors |
| `test/cpp/plan/test_lower_instance_plan.cpp` | `[plan][lower_plan]` | An instance plan's edges and refusals, with the one-column states of a `min`, a `max` and a count of a column; a lowered leaf stage is `HASH_GROUP_BY` over `GPU_SCAN` and sends the partial counts of its splits through its exchange; a left outer join lowers to a `HASH_JOIN` of type `LEFT` whose first input probes; a right semi join lowers to a `HASH_JOIN` of type `RIGHT_SEMI` that keeps its build rows (`kept_build_streaming()`) and whose output is the build's columns, and a right anti join to one of type `RIGHT_ANTI` that does the same; a right outer join lowers to a `HASH_JOIN` of type `RIGHT` whose first input probes and that does not keep its build rows; a null-aware left anti join lowers to a `PROJECTION` of the probe's columns over a `FILTER` on the `NOT` of the mark over a `HASH_JOIN` of type `MARK` with no delimiter types; a nested-loop join lowers to a `NESTED_LOOP_JOIN` of type `INNER` without conditions, whose first input probes, over the planner's `CONCAT` and `PARTITION`, and a filter above it to a `FILTER` over the join; a scan with a runtime filter lowers under a `DYNAMIC_FILTER` and its join publishes, the runtime filters the lowering refuses, and two stages of one worker that use one filter id |
| `test/cpp/plan/test_tpch_plans.cpp` | `[plan][tpch_plan]` | TPC-H queries 6, 1 and 12 stated with the plan API: one stage on one worker, and stages on 4 workers (query 6: 4 scans with a partial sum, gathered to a final sum; query 1: 4 scans with partial aggregates, hashed on the keys to 4 final aggregates, gathered to a sort; query 12: 4 scans of orders and 4 of lineitem, hashed on the order key to 4 joins with partial counts, hashed on the ship mode to 4 final counts, gathered to a sort; query 12 with the lineitem rows broadcast to 4 joins that each scan orders); the rows equal DuckDB's, the join of query 12 probes with orders and builds from lineitem as its plan says, a lowered leaf of query 6 is `UNGROUPED_AGGREGATE` over `PROJECTION`, `FILTER` and `GPU_SCAN`; a runtime filter of the keys of a few parts, built by a join and applied by the scan of lineitem under it, on 4 workers whose joins build from a broadcast exchange and whose scans do not wait for the filter |
| `test/cpp/plan/test_stage_files.cpp` | `[.][recorded_stages_nixl]` | Run by hand: one worker per process and GPU over NIXL runs the stages of a recorded StarRocks query, read from stage files that `test/cpp/starrocks/stages_from_fragments.py` writes from the frontend's fragments, with the runtime filters that a join builds for a scan of its own fragment. Each process lowers its stages to one fragment; the process with the output writes `result.tsv` |
| `test/cpp/exec/test_sirius_ffi_embedder.cpp` | `[isolated_context][sirius_ffi]` | Public FFI with Substrait built in the test: leaf result, `relay_from` chain, builds before runs (one and two threads), `build()` and `run()` on different threads, drop after `build()`, a failed `build()`, a hash key on one output, concurrent `run()` and `execute_substrait` |
| `test/cpp/exec/test_sirius_ffi_fragment.cpp` | `[isolated_context][sirius_ffi]` | Rollback of a `build()` that fails while resolving input types |

`[isolated_context]` tests bring up their own `SiriusContext` and GPU pools; the listener in
`test/cpp/unittest.cpp` pauses the shared test environments around them.

## Not yet ported

`Fragment::run()` blocks until `sirius_engine::execute()` finishes, so fragments run
store-and-forward and every input must be closed first. `relay_from()` only moves batches parked
on a finished local source. Remote senders need `push_arrow`, `pull_arrow`, and `drained` on
`sirius::ffi::Fragment`, plus non-blocking execution, tracked in
[#1590](https://github.com/sirius-db/sirius/issues/1590).
