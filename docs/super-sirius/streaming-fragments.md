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
  operator_source operators;                         // or: ClientContext& -> physical operators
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
input; the inputs are already declared when `operators` runs. [Prepared plans](#prepared-plans)
are built this way.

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
  hashes as its INT64 wrap, which matches a BIGINT key); `BIGINT`, `BOOLEAN`, `VARCHAR`, `DATE`,
  `DOUBLE` → `EMPTY` (as-is: a host states one type for a `DATE` or `DOUBLE` key on every
  sender); `DECIMAL` → `FLOAT64`; any other type throws. An out-of-range key column throws first.

**`start()`, `wait()` and `run()`**

- `start()` requires every input closed; otherwise it throws and the fragment stays startable.
  Waiting inside the window would block every other query on the engine. It then starts the run
  on a thread of its own and returns: it waits neither for admission nor for rows.
- The run opens a `StandaloneQueryScope`, rejects the plan if a table was pinned or unpinned
  since `build()`, builds the `sirius_engine` on the window's query id, executes, and calls
  `finish()`. A fragment without `fragment_spec::group` takes a query admission permit of its
  own for the window, so another fragment's run waits for the slot. A fragment with a group
  runs under the group's permit (see [Query groups](#query-groups)). A second `start()` of the
  same fragment throws.
- `wait()` blocks until the run is over and reports how it ended: `completed`, or `cancelled`
  when the host ended the query normally. It throws the run's error, or the cause that stopped
  the run. It returns no rows: a result fragment's are read with `take_result()`.
- When the run fails it poisons every output, then closes the window; otherwise a peer in
  `wait()` on an output would block forever (the S2/S3 hazard in
  [Streaming Sessions](streaming-sessions.md#execbatch_stream)). A result whose `QueryResult`
  carries an error also fails the run. A failed run is final, and `pull()` rethrows its cause.
- After the run the engine owns the plan and the fragment owns the engine, so outputs stay
  pullable; query-window cleanup does not destroy them.
- `run()` is `start()` then `wait()`. It throws where `wait()` reports `cancelled`.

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
| An input with `exchange` | An unordered `EXCHANGE_SOURCE` with a sender count, in place of the `STREAMING_SOURCE` | `make_fragment_source()` |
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
  on another connection: under the same permit when both are members of one
  [query group](#query-groups), and otherwise only if the admission limit leaves it a permit of
  its own. The source has no port, so what queues on it stays outside any repository and cannot
  spill (#2376).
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

**A fragment's end does not end the query.** A worker can run several fragments of one query,
one after another. A fragment's window is therefore not tied to the query, and a fragment's end
does not retire it: `exchange_service::forget()` would drop the rows that arrive for the query's
next fragment on this worker. The query ends on a worker when the
[query group](#query-groups) of its fragments there ends, or, for fragments without a group,
when their owner says so.

- The run of a fragment with an exchange output, or whose `operators` built an `EXCHANGE_SINK`
  into the body, waits, up to a minute, until the exchange holds none of the batches the query
  sent. Then the window closes.
- A failed run aborts the query on every worker (`exchange_service::abort()`). A fragment that
  waits for this one then fails with the abort. A run that its group stopped at a normal end of
  the query fails the query's streams on this worker only (`exchange_service::stop()`): the
  other workers' fragments of a query that had what it needed are not failed.
- `exchange::end_query(service, query)` waits for sent batches the same way, then forgets the
  query, also after an abort: `forget()` drops the abort too. A query group calls it when it
  ends, for the exchange and the query that its members' edges name. For fragments without a
  group, their owner calls it on each worker once the query's fragments there have returned.
  For the plans of the plan API that owner is the [`plan::execution`](#executions), so its host
  never calls it.

## Query groups

**Files:** `src/exec/query_group.{hpp,cpp}`, `src/exec/query_admission.hpp`

A host with its own scheduler sends a worker the fragments of one query one at a time, in any
order. A query group is those fragments in one engine. `fragment_spec::group` names it: an id of
the host's, which need not be the query number of the exchange edges, and `query_group_options`,
which every member states alike: how many members the group expects (zero where its owner
seals the group itself, with `query_group_registry::seal()`) and a timeout. A
[prepared plan](#prepared-plans) takes it from `execution_bindings::group`. Each member
runs on a connection of its own, since a connection has one execution window at a time.

| Event | What the group does |
|---|---|
| First `start()` | Makes the group and queues it for one `access::query` permit. |
| Later `start()` | Joins. Refused on other options, beyond the expected count, or when the id has ended. A member that joins an admitted group runs at once. |
| A member runs | In a `StandaloneQueryScope` of its own, opened with a member permit (`query_admission::member_permit()`): a ticket of its own, which is the window's id, and no slot. `admission_counts().active_queries` counts the group once. |
| A member fails | The first failure is the group's cause. Every other member is stopped: one that waits for the permit wakes, one that runs gets its stop request. Each `wait()` throws that cause. |
| `query_group_registry::cancel()` | Stops the group with the host's reason, as a failure or as a normal end. After a normal end a stopped member is `cancelled`, not failed. A cancel that finds no group records the id as ended, and how. |
| Timeout | A watcher thread of the registry stops the group with a deadline error. |
| Last member retires | Once the group is sealed (every expected member joined, or `seal()`) or stopped, it ends: it ends the exchange queries its members named, releases the permit, and remembers the id as ended. |

- **One permit.** A receiver that starts before its sender waits for rows under the group's
  permit, and the sender joins and runs. Outside a group each fragment takes a permit of its
  own, and a limit below the number of fragments a query has on the worker leaves a sender
  waiting for admission behind its receiver.
- **The group holds its permit until it is sealed.** Members that do not overlap, a sender that
  finished before its receiver arrived for example, are still one admission. The timeout bounds
  a group whose expected members never all arrive; without one, such a group keeps its permit
  until the host cancels it.
- **The group ends the query on the exchange.** A member with exchange edges names their
  service and query number to the group (`query_group_member::uses_exchange()`). When the group
  ends it calls `exchange::end_query()` once for each such pair, before it releases its permit,
  whether it completed or was stopped.
- **What the group knows of a member.** A window permit, a stop request, an outcome and the
  exchange queries it named (`query_group_member`). It names no fragment and no connection, so
  another kind of member can join the same group.
- **Stopping a run.** A fragment's stop request interrupts its connection and fails the query of
  its exchange edges: on every worker for a member's failure, a cancel as a failure or the
  deadline, and on this worker only for a cancel at a normal end. The engine polls the interrupt
  while it creates and awaits the query; a member that waits for rows ends when its streams
  fail.
- **A member that arrives after the end.** `start()` of a fragment whose group has ended, or
  was cancelled before its first member, throws. Where the end was a normal one the fragment
  is `cancelled` and fails its query's streams on this worker only; otherwise it has failed, and
  aborts the query on every worker.

## Prepared plans

**Files:** `src/plan/prepare.{hpp,cpp}`, `src/plan/waiting_scan.{hpp,cpp}`

A plan of the public plan API (`sirius_plan_from_root()`, `sirius::Plan::from_root()`) is what
one execution runs. Its exchange sinks and sources are its ports: each states the contract of one
end of an edge (`sirius_port`: the edge id, the partition scheme with its hash function and keys,
the partition count and the sender count). `plan::prepare(plans, bindings)` takes the plans of one
execution that one process runs and returns one `fragment_spec`, or the node the engine cannot
run:

```cpp
struct execution_bindings {
  std::map<std::uint32_t, std::vector<exchange::worker_t>> edge_ranks;  // edge_ranks[edge][p]
  std::shared_ptr<exchange::exchange_service> service;                  // null without ports
  std::string execution_id;                                             // the same on every process
  std::optional<exec::group_membership> group;                          // the fragment's query group
};
struct unsupported { std::string node; std::string reason; };
struct prepared { exec::fragment_spec spec; };

std::variant<prepared, unsupported> prepare(std::span<const sirius_plan* const> plans,
                                            const execution_bindings& bindings);
```

| Plan node | Lowered to |
|---|---|
| Exchange source | An input with `exchange`: stream id and exchange id are the port's edge id, the sender count is the port's |
| Exchange sink | `exchange_output`: partition `p` of the edge goes to rank `edge_ranks[edge][p]`. A `HASH` port hashes its keys to those ranks, a `BROADCAST` port sends every row to each of them, and a `SINGLE` port gathers to `edge_ranks[edge][0]` |
| Output, or any other root | A result fragment |
| Split scan | `GPU_SCAN` of the splits' files, the schema's columns by name, and each file's byte ranges |
| Scan of one local Parquet file | `GPU_SCAN` of the whole file, the schema's columns by name |
| Runtime filter source over a split scan | The scan under a `DYNAMIC_FILTER` endpoint that shares its filter channel. The node itself is no operator |
| Runtime filter sink on the right input of a hash join | The join's `dynamic_filter_publish_plan`. The node itself is no operator: the join builds from what is under it |
| `PARTIAL` aggregate | `HASH_GROUP_BY`, whose output is the states; without keys, `UNGROUPED_AGGREGATE` |
| `FINAL` aggregate | `PARTITION` on the keys under `MERGE_GROUP_BY` of the states; without keys, `MERGE_AGGREGATE` |
| `SINGLE` aggregate | `HASH_GROUP_BY` under `PARTITION` on the keys under `MERGE_GROUP_BY`, as the planner wraps a `GROUP BY`; without keys, `UNGROUPED_AGGREGATE` under `MERGE_AGGREGATE` |
| Aggregate with keys and no measure | The same operators with no aggregate, which give the distinct keys, as the planner lowers a `DISTINCT` |
| Filter | `FILTER` over the predicate as a `sirius::ast::node` |
| Project | `PROJECTION` over its expressions as `sirius::ast::node`s |
| Hash join, build side `RIGHT` | `HASH_JOIN` with the left input as probe (`children[0]`) and the right as build (`children[1]`), and the planner's `PARTITION` and `CONCAT` under each side (`planner::make_partitioned_join()`). An inner join is `JoinType::INNER`; a left semi join is `JoinType::SEMI`; a left outer join is `JoinType::LEFT`; a right semi and a right anti join are `JoinType::RIGHT_SEMI` and `JoinType::RIGHT_ANTI`, which keep their build rows and stream their probe rows through them (`set_kept_build_streaming(true)`, set before the wrapping); a right outer join is `JoinType::RIGHT`; a null-aware left anti join is `JoinType::MARK` with no delimiter types under a `FILTER` that keeps the rows whose mark is false and a `PROJECTION` that drops the mark, as DuckDB states a `NOT IN` |
| Nested-loop join, build side `RIGHT` | `NESTED_LOOP_JOIN` of type `INNER` without conditions, the planner's cross product, whose tasks aim for `cross_join_task_bytes` of output, with the left input as probe and the right as build and the planner's `PARTITION` and `CONCAT` under each side. A condition on its pairs is a filter node above it |
| Sort | `ORDER_BY` under `SORT_KEY_SAMPLE`, `SORT_SAMPLE`, `SORT_PARTITION` and `MERGE_SORT`, as the planner wraps a sort (`planner::make_total_sort()`) |
| Top-N | `TOP_N`, which keeps the first rows of each batch, under `MERGE_TOP_N`, which keeps the first of them all |

- **Each node becomes the operator it names.** The spec carries an operator source, so the
  fragment runs no DuckDB binder or optimizer and no plan generator: a plan keeps the operators,
  the aggregate phase and the order its host stated. A scan plan of TPC-H query 1 runs
  `GPU_SCAN -> FILTER -> PROJECTION -> HASH_GROUP_BY -> EXCHANGE_SINK`; the plan of its final
  aggregates runs `EXCHANGE_SOURCE -> PARTITION -> MERGE_GROUP_BY -> EXCHANGE_SINK`.
- **The two aggregate halves are the planner's.** `HASH_GROUP_BY` is the local half the planner
  puts under a `PARTITION`, and `MERGE_GROUP_BY` the half above it; the SQL distributed path
  puts its exchange between the same two. A `SINGLE` aggregate is both halves in one plan,
  built by hand as the planner's `wrap_hash_group_by()` builds them. The host states it where
  every row of a group is in one process: TPC-H query 3 sums the revenue by order above a join
  whose two inputs are hashed on the order key.
- **States are laid out by the plan API.** A `PARTIAL` aggregate gives one state per measure,
  and a port names the states that cross its edge (`sirius_aggregate_state`). The lowering
  reads which columns hold each state from the builder (`states_of()`,
  `state_column_types()` in `src/c_api/plan_internal.hpp`): an average's state is its sum and
  its count, the layout `HASH_GROUP_BY` emits for it, and every other state is one column. The
  builder refuses a `FINAL` aggregate whose keys and measures are not those states in order,
  so the merge half reads them by position. A `min` or a `max` lowers to the engine's aggregate
  of that name in both halves, and a count of rows or of a column's values is added up by the
  merge half.
- **A `FINAL` aggregate reduces every batch.** The engine's merge half passes a lone batch on,
  because its own local half gave each group one row. The states a `FINAL` aggregate reads are
  another aggregate's: one batch can hold a group more than once, as the states of several
  senders do, and with no measure the input is any rows. Its merge half is therefore built with
  `set_merges_lone_batch(true)` and gives one row per group whatever the batches are.
- **A sum has the type its plan states.** The engine adds Int64 values up in 128 bits, as DuckDB
  does, so its aggregate gives the sum of an Int64 column as a `HUGEINT`. The plan states an
  Int64, so a `SINGLE` or `FINAL` aggregate with such a sum is under a `PROJECTION` that casts
  each of those sums to `BIGINT` and passes the other columns on: the node above reads the
  columns of the plan's schema. A sum that does not fit an Int64 fails the cast. An aggregate
  without an Int64 sum has no `PROJECTION`, and the states of a `PARTIAL` aggregate cross their
  edge as the engine holds them.
- **A scan states its own contract.** A planned scan validates its splits against the contract
  DuckDB's bind gave it. This one allocates a contract from the plan's schema, with no bound
  read view, and reads its columns by name. No file is opened before the fragment runs.
- **A join keeps its inputs.** The plan says which input builds the hash table, and nothing is
  swapped: no optimizer picks a build side or a join order. The engine builds from the right
  input, so a join whose build side is `AUTO` or `LEFT` is `unsupported`. The join is made by
  `planner::make_hash_join()`, so it takes the planner's settings from the operator parameters.
- **A runtime filter is a dynamic filter the host placed.** A filter id names one filter of
  the plans given to `prepare()`: one sink gives it its values and its sources apply it. A sink
  is directly on the right input of a hash join that returns no left row without a match
  (inner, left semi, right, right semi and right anti: the engine's
  `probe_filter_join_type_admissible()`), on one of the join's right keys; several sinks there
  are several filters, and a scan takes one filter of a join key. A source is directly over a split scan,
  or over other sources over one. The lowering wires them with the planner's machinery and none
  of its decisions: the scan gets one `sirius_dynamic_filter_set` channel, a consumer on it and
  a `DYNAMIC_FILTER` endpoint above it, as `assemble_gpu_scan_leaf()` builds a filtered scan,
  and the join gets a `dynamic_filter_publish_plan` with one admitted key per key position a
  filter is built from and one scan-route target per channel, bound to the scan's column. The
  key's domain is left unknown, so no coverage gate drops a filter the host planned. The join
  publishes when its right input arrives whole (one partition, or a broadcast), also from an
  `EXCHANGE_SOURCE`; otherwise it counts `publications_skipped_build_not_whole` and the scan
  passes every row. For its sources that state `SIRIUS_FILTER_WAIT_BUILD` the scan is a
  `plan::waiting_scan`, a `GPU_SCAN` that makes no task before the right input of every join
  that builds one of those filters is finalized. A listener on that input closes the join's
  publication and asks the task creator for the scan again. A scan whose sources all state
  `SIRIUS_FILTER_WAIT_NEVER` gets the endpoint and no wait: it starts at once, as an engine
  scan does, and a late filter misses the rows decoded before it.
- **A filter can cross the plans of one fragment.** The sink and a source of one id can be in
  two plans of the `prepare()` call. The source's plan then sends on an edge that the join
  reads under its left input, so the scan's `EXCHANGE_SINK` is under that `EXCHANGE_SOURCE` and
  the scan is under the join's left input in the fused plan, where the join finds it. A source
  anywhere else is `unsupported`: a scan that waits for the filter under the join's right
  input would wait for its own rows, and one whose rows reach the join through another process
  only could do the same. The key types of the two ends are equal, and one that the engine's
  membership filters take (Int64, Int32, Date32 and String, `op::membership_key_supported()`).
- **Expressions are the engine's own tree.** A plan expression becomes a `sirius::ast::node`
  (reference, constant, comparison, conjunction, arithmetic call, `CASE`, `like` call,
  `IS NOT NULL`, `IS NULL`, `NOT`, `year` call, `cast`, `substring` call) with the type the plan
  states; no DuckDB expression is bound. A `like` keeps the pattern the plan states: nothing
  rewrites `'PROMO%'` into a prefix test. An Int32 is `INTEGER`: nothing adds a cast, so a scan
  states it for a Parquet INT32 column. A substring is a `substring` call over the String and
  two `BIGINT` constants, the start, which is 1 for the first character, and the length. The
  year of a date is a `BIGINT`. A NULL literal is a constant without a value, of the type the
  plan states. An AND or an OR is one conjunction over all its operands, and a `CASE` has one
  `WHEN` per branch.
- **A cast is run only where every expression strategy converts alike.** A cast of a Float64 to
  an Int64 is `unsupported`: the materialize and NVRTC strategies round a half to the even
  integer, as the plan API states, and the cuDF AST strategies drop the fraction where they
  compute the cast in one AST with another operation, as for an operand of a comparison or of
  an arithmetic operation. The other casts of the plan API
  give one value under each strategy, a Float64 to an Int32 included, which rounds a half to the
  even integer. `cast_refusal()` in `src/plan/prepare.cpp` lists what is refused.
- **The execution's number.** The exchange numbers a query from 1 to 2^44 - 1. `prepare()`
  derives that number from `execution_id` with the FNV-1a 64 hash of its bytes, reduced to that
  range, so every process that gets the id names the same streams and no host number is passed.
  It is `spec.edges->query`. A [`plan::execution`](#executions) ends it on the exchange
  itself; code that runs a prepared spec as a fragment of its own gives the number to
  `exchange::end_query()`.
- **One fragment per process and execution.** Where a plan reads an edge that another of
  `plans` sends on, the sender's `EXCHANGE_SINK` becomes the child of the reader's
  `EXCHANGE_SOURCE`, as `distribute_plan()` places a worker's own sink. The process then runs its
  part of the execution as one plan in one execution window: one admission, and no plan waits
  for a later one to be started. The plans are given in any order:
  `plan::in_dependency_order()` puts each after the plans that send on an edge it reads.
  The plans can be two or more chains that no edge joins in this process, where a plan between
  them runs in other processes only. They are still one fragment: the last sink of an earlier
  chain goes under an exchange source of a later chain that no plan of this process sends to.
  That source gets no row from it and keeps its pipeline open until the sink has finished, as
  the source of a worker that a gather does not target does. No edge of this process orders
  such chains, so they keep the order the host hands them over in, and that order decides which
  sink runs under which source: a host hands a chain over before the chain that reads what other
  processes make of its rows.
- **The fragment joins the group of its bindings.** `prepare()` copies
  `execution_bindings::group` to `fragment_spec::group`. Code that prepares the plans of an
  execution one at a time gets a window per plan. Without a group it must run them in
  dependency order and end the execution on the exchange itself. With one
  [query group](#query-groups) in the bindings of every plan, and a connection per plan, it
  starts them in any order, and the group ends the execution on the exchange after the last
  of them. A [`plan::execution`](#executions) with `run_unit::per_plan` does this for a host.
- **`unsupported` is a value.** A valid plan that the engine cannot run is returned as the name
  of its first such node and a reason a host can show, never thrown: an expression tree beyond the shared translation budget, a top-N
  limit above INT32_MAX, a scan of an S3 object, a
  runtime filter that the two bullets above do not allow or whose other end is not in the
  fragment, a join whose build side is `AUTO` or
  `LEFT`, an edge id of 2^20 or more (a stream id numbers the edges of an execution below that),
  a sink whose bindings send two partitions to one rank, two exchange sources of one edge in the
  process, a source with more senders than the exchange has ranks, and chains without an
  exchange source for an earlier chain to go under.
- **Invalid input is the caller's.** `prepare()` throws `sirius::invalid_input_exception` on no
  plan, an empty `execution_id` where a plan has a port, a sink edge without ranks, with a rank
  count other than its partition count or with a rank outside the exchange's world, two plans
  with a result, two plans that send on one edge, two sinks of one runtime filter, plans
  that feed one another in a circle, and a group that states no timeout unless it states one
  member, where a member that never joins or a seal that never comes would hold the group's
  permit for ever.
- **Nothing the plans cause throws in `build()`.** Every check of the plans is in `prepare()`.
  The operator source throws only for what the connection lacks, such as its Sirius state.

## Executions

**Files:** `src/plan/execution.{hpp,cpp}`

A host gets the plans of an execution one at a time and in no fixed order. A `plan::execution`
takes the plans that one process runs, and its `run_unit` says how they run: as the one fragment
`prepare()` makes of the whole set, or as a fragment each. The host chooses the unit when it
makes the execution; `fused` is the default.

```cpp
enum class run_unit { fused, per_plan };

execution(duckdb::ClientContext& context, execution_bindings bindings,
          run_unit unit = run_unit::fused);
std::optional<unsupported> add(const sirius_plan& plan);
[[nodiscard]] std::optional<unsupported> complete();
void wait();
duckdb::unique_ptr<duckdb::QueryResult> take_result();
```

| | `run_unit::fused` (the default) | `run_unit::per_plan` |
|---|---|---|
| `add()` before `complete()` | Retains the plan and starts nothing | Compares the plan's ports with those of the plans added before, prepares the plan alone, builds it and starts its run |
| `complete()` | The host has added every plan of the execution that this process runs: the ends of each edge are compared, `prepare()` lowers the plans to one fragment, and `build()` builds it | States that no more plans come, and seals the group |
| `add()` after `complete()` | Runs the plan as a fragment of its own, as `per_plan` does; needs a group | Refused |
| `wait()` | Runs the fused fragment, then waits for it and for every fragment added meanwhile | Waits for every fragment |
| `take_result()` | The rows of the plan that has the result, once, after `wait()` | The same |

- **The plans come in any order.** `prepare()` orders a fused set from its ports, so a set
  added readers first runs as the same fragment as one added senders first. Chains that no edge
  of this process joins keep the order they are added in, as
  [`prepare()` states](#prepared-plans). Fragments of their own are started in the order they
  are added: one that is started before its sender waits for rows under the group's permit, and
  the rows of one that is started before its reader wait on the exchange.
- **`unsupported` is returned.** A plan that the engine cannot run is the `unsupported` value
  of `prepare()`, returned and not thrown: from `complete()` for a fused set, and from `add()`
  for a plan that runs as a fragment of its own. `add()` returns nothing for a plan it only
  holds. After `unsupported` from `complete()` the execution takes no further plan and cannot
  run. After `unsupported` from `add()` the fragments that run are stopped and `wait()` throws
  it. Either way the host runs that execution elsewhere.
- **What the caller got wrong is thrown.** `sirius::invalid_input_exception` for a
  `complete()` without a plan (the execution stays open) or called again, a `wait()` or a
  `take_result()` before a `complete()` that succeeded, a sink and a source of one edge that
  state different contracts, a second plan with a result, a second plan that sends on one
  edge, `per_plan` without a group in the bindings, a plan after a `per_plan` `complete()`, a
  plan after a fused `complete()` where the bindings state no group or the `complete()` built
  no fragment, a plan after `wait()` has seen the last fragment end, and whatever `prepare()`
  throws for the plans and their bindings. After a `complete()` that threw, the execution
  takes no further plan.
- **The two ends of an edge are compared.** The plan builder checks a port alone, since the
  sink and the sources of an edge are in different plans. Before `prepare()`, `complete()`
  compares each source it holds with the sink of the same edge, where it holds that too
  (`plan::port_difference()`, `src/plan/port_contract.{hpp,cpp}`), and throws with the edge and
  the first difference. A plan that runs as a fragment of its own is compared in `add()` with
  the plans added before it, which the execution retains for that. Compared are the number of
  columns and their types by position (the schema of the sink's input against the schema the
  source declares), the partition scheme, the hash function, the key columns, the partition
  count, the sender count and the aggregate states. Column names and nullability are not: an
  edge matches columns by position, and each end names them for its own plan. An edge whose
  other end is in another process is not compared, since no process holds both of its
  contracts.
- **The execution closes its ports.** The execution ends on the exchange once, and the
  execution sees to it: after the run in `wait()`, whether it succeeded or failed, or in the
  destructor where it has a fragment with ports and `wait()` did not get that far, also where
  `build()` failed. A host never calls `exchange::end_query()` for an execution, and needs no
  number for it. An execution that never made a fragment ends nothing, since only a prepared
  fragment has the execution's number: one whose `complete()` returned `unsupported` or threw
  before it made the fragment, and a `per_plan` one whose every `add()` did. What other
  processes sent it for that execution stays on the exchange.
- **One query group.** With `execution_bindings::group` every fragment of the execution is a
  member of that [query group](#query-groups): one permit, the group's timeout as the one
  deadline, and one stop. The execution states no number of members and seals the group itself
  (`query_group_registry::seal()`), in `complete()` for `per_plan` and when `wait()` has seen
  the last fragment end for `fused`. The group ends the execution on the exchange when its
  last member is over. The execution ends it only where the exchange has not retired it after
  the run or at the destructor: no fragment started, or the group refused them all because the
  host had ended it. Without a group, a fused execution runs its one fragment under a permit
  of its own and ends on the exchange itself; `per_plan` and a plan after `complete()` are
  refused.
- **A connection per fragment.** A plan that runs as a fragment of its own gets a connection
  of its own to the database of the execution's context, with a transaction that lasts as
  long as the fragment, since a connection has one execution window at a time. The fused
  fragment runs on the execution's context, in the caller's transaction. Session settings of
  the caller's connection do not reach the other connections.
- **Failures.** The first failure of a fragment stops the others through the group, and
  `wait()` throws it. A plan that cannot run when it is added, because `add()` threw while it
  was compared, prepared, built or started or because it returned `unsupported`, stops the
  group with that failure too, and `wait()` throws it. Destroying an execution that is not
  over stops its fragments as a failure.
- **A normal end.** Where the host ended the execution normally
  (`query_group_registry::cancel()`), `wait()` returns without a failure and there are no rows
  to take. A plan added after that end is refused and is no failure.
- **What `per_plan` gives up.** Each fragment is a query of its own to the engine, so nothing
  orders the work of one plan against another's, and a plan is prepared alone: a runtime
  filter whose other end is in another plan is `unsupported` when the plan is added (`the sink
  of runtime filter 1 is not in this fragment`), where the fused set runs it. `fused` is the
  unit for a host that holds a process's plans before any starts; `per_plan` is for one that
  withholds plans until others make progress.
- **A late plan and `wait()`.** `add()` may be called while another thread is in `wait()`; no
  other two calls may overlap. Nothing states that no more plans come after a fused
  `complete()`, so a late plan must come before `wait()` has seen the last fragment end:
  before `wait()`, or while a fragment that reads from it or sends to it still runs. After
  that it is refused: the execution has ended on this process.
- **Lifetimes.** A group without a timeout has no deadline, so fragments that wait for a plan
  the host never adds run until the execution is destroyed. The rows of a plan that ran as a
  fragment of its own were made on that fragment's connection and are read while the execution
  lives.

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
| `test/cpp/exchange/test_exchange_fragment_edges.cpp` | `[exchange][fragment_edges]` | Spec errors of exchange edges |
| `test/cpp/plan/test_plan_values.cpp` | `[plan][lower_plan]` | The rows of lowered plans against values worked out by hand. Under each expression strategy: an AND and an OR of three operands in a projection and in a filter; a `CASE` of two branches; each cast, alone and as an operand, with the halves that round to the even integer, and a checked Float64 to Int64 cast nested in each expression kind; Float64 comparisons with NaN, the infinities and -0.0 as literals and as column values. Each measure the builder accepts over each input type, including Float32, by key and without keys, a sum of Int32 values past Int32 included; under each expression strategy, a sum of Int64 values that does not fit in Int64 fails its plan, and one that fits after passing it is right; an aggregate over an input of no rows gives one row of zero counts and NULLs without keys and no row with keys; each of those measures as a partial aggregate on two ranks and a final one on a third, where the state of an integer average is an Int64 sum and a count and a partial sum of Int32 values is past Int32, and a sum that passes Int64 on the way in a partial aggregate |
| `test/cpp/plan/test_prepare.cpp` | `[plan][lower_plan]` | The exchange edges a plan's ports lower to and the execution's number; what `prepare()` throws and what it returns as `unsupported`; hash ports on Date32, Float64 and String keys build; a scan of one file reads it whole; a sum of an Int64 sum returns an Int64, with keys and without; the states of a count of rows, a `min`, a `max`, a count of a column and an Int64 sum cross a port from two partial aggregates to a final one, and the sender is `HASH_GROUP_BY` over `GPU_SCAN`; a final aggregate reduces a batch that holds a group more than once, with keys, without keys and with no measure; a prepared plan sends through a hash port to the prepared plans that read its two partitions on other ranks; a prepared plan joins two edges from other ranks; a failed plan aborts its execution, and an ended execution is not read again; the order `in_dependency_order()` gives plans, with those that no edge orders left as given, and a circle refused; the plans of one process run as one fragment and return the same rows in whatever order they are given, also as chains that another rank joins, where the hand-over order decides; the operators of each join type and of a nested-loop join; a source over a split scan lowers under a `DYNAMIC_FILTER` and the join over its sink publishes, with a scan that waits for the join's right input and one that does not, and two filters on one scan; a right semi join returns DuckDB's rows and pushes its filter to the scan of its left input; the runtime filters `prepare()` refuses; a filter whose sink and source are in two plans of one fragment, each plan alone refused, and a sender that runs under the source of another edge refused; a prepared fragment carries the query group of its bindings, and a group without a timeout is refused unless it states one member; on a connection per member (`[query_group]`): a reader and a sender prepared alone run under one permit with the reader started first, and their ended group refuses a later fragment; a cancel at a normal end of members that wait for their input, which the other rank does not hear; the deadline, which it does; and a member that joins after a normal end, and after a cancel as a failure |
| `test/cpp/plan/test_tpch_plans.cpp` | `[plan][tpch_plan]` | TPC-H queries 6, 1 and 12 stated with the plan API: one plan on one rank, and plans on 4 ranks (query 6: 4 scans with a partial sum, gathered to a final sum; query 1: 4 scans with partial aggregates, hashed on the keys to 4 final aggregates, gathered to a sort; query 12: 4 scans of orders and 4 of lineitem, hashed on the order key to 4 joins with partial counts, hashed on the ship mode to 4 final counts, gathered to a sort; query 12 with the lineitem rows broadcast to 4 joins that each scan orders); the rows equal DuckDB's, the join of query 12 probes with orders and builds from lineitem as its plan says, and the operators of a scan plan and of a final plan of each query are those its plan names; a runtime filter of the keys of a few parts, built by a join and applied by the scan of lineitem under it, on 4 ranks whose joins build from a broadcast edge and whose scans do not wait for the filter, and on one rank where the scan is in another plan of the fragment and waits for it |
| `test/cpp/plan/test_execution.cpp` | `[plan][execution]` | The plans of TPC-H queries 6 and 1 on one rank added to an execution readers first, senders first and shuffled, with DuckDB's rows each time; a plan the engine cannot run returned by `complete()`, after which the execution takes no plan and does not run; what an execution throws: a `complete()` without a plan or called again, a `wait()` or a `take_result()` before a fragment is built, a result taken twice, two plans with a result, `per_plan` and a late plan without a group, and a sink and a source of one edge with different sender counts; ends of one edge in two executions on two ranks are not compared; an execution has retired on its exchange after `wait()`, after a failed run, and after it is destroyed between `complete()` and `wait()`, and not before; with a query group in the bindings (`[query_group]`), which states 4 members, the group ends with the fragment and has ended the execution on the exchange, a second execution that the ended group refuses ends itself there, and so does one destroyed before its fragment joined; the plans of query 1 run as a fragment each, added readers first and senders first, with the rows of the fused run; a plan added after `complete()`, before and during `wait()`, that the fused fragment reads from; a plan whose scan fails, which stops the plan that waits for it; a plan that fails when it is added, with a second result and with another port contract than a plan before it; a runtime filter whose sink is in another plan, which the fused set takes and `add()` returns as `unsupported`; a normal end of the execution before `wait()` |
| `test/cpp/plan/test_port_contract.cpp` | `[plan][port_contract]` | `port_difference()` of a sink and a source: none for one contract, also under other column names and nullability; a difference in the column count, a column type, the partition scheme, the hash function, the key columns, the partition count, the sender count, and the aggregate states by function and by number |
| `test/cpp/exec/test_query_group.cpp` | `[query_group]` | The group alone, over an admission monitor: one permit for all members, member permits that hold no slot, a member that joins an admitted group, the permit kept until the group is sealed, a group without a stated number of members that `seal()` ends, refused members, the first failure, a stop that wakes a waiting member, a normal end and what the registry remembers of it, a cancel before the first member, the deadline, groups admitted in turn |
| `test/cpp/exec/test_streaming_fragment_group.cpp` | `[integration][streaming_fragment][query_group]` | `start()` and `wait()` of a fragment; two fragments of a group queued once behind another query; a cancel, a normal end and the deadline of a group; a fragment refused by an ended group |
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
