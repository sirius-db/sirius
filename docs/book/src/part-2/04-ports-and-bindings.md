# Ports and bindings

A plan runs in one process. Exchanges inside it move rows between that process's GPUs. Where a
query spans processes, each process runs its own plan, and the exchanges at a plan's edge are
**ports** to the plans of other executions. Bindings place a plan on this context's GPUs, and the
host connects the ports. This chapter covers both.

## A plan runs in one process

Q2 (pricing summary) from [Exchanges](03-exchanges.md) runs on one machine with four GPUs. Its plan
has two exchanges, and both stay inside the process:

```text
Plan "q2_pricing_summary"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Exchange x2 gather order=merge[l_returnflag asc, l_linestatus asc] -> set0[1]
   └─ Sort [l_returnflag asc, l_linestatus asc]
      └─ Aggregate final keys=[l_returnflag, l_linestatus]
         └─ Exchange x1 hash(l_returnflag, l_linestatus) -> set1[4]
            └─ Aggregate partial keys=[l_returnflag, l_linestatus] ...
               └─ Project ...
                  └─ Filter l_shipdate <= 1998-09-02
                     └─ Scan lineitem ...  on set1[4]  shards=files_round_robin
```

`set1[4]` is the four-worker set and `set0[1]` the one-worker set. `explain()` numbers sets in the
order they first appear, reading from the root. The code made them with `WorkerSet::create(4)` and
`WorkerSet::create(1)` (see [Workers and scans](02-workers-and-scans.md)).

Everything the plan says happens in this process: `x1` moves partial states between its GPUs, and
`x2` merges the sorted groups onto one of them. To run Q2 on two machines, the host writes one
plan per process and connects them through ports, as in
[the worked example](#worked-example-q2-across-two-processes). Distributed Sirius does the same:
its coordinator writes one plan per process. If a host groups work into stages, the stages live
in the host. Sirius sees plans and ports.

## Bindings: where, never what

A `Bindings` value says where a plan runs in this process:

- it places every worker of every set on one of this context's GPUs;
- it attaches a source to every named `Input` (see
  [Prepare and execute](../part-1/06-prepare-and-execute.md#feeding-completed-inputs)).

It can do nothing else (rule 4, see
[The ownership rule](01-everything-in-the-plan.md#the-ownership-rule)). A binding cannot add an
exchange, change a partition count, swap broadcast for hash, move a filter, change which splits a
worker reads, or name another process. A deployment that needs different communication needs a
different plan.

For a plan that reads only files, `Bindings::local()` is enough:

```cpp
SIRIUS_TRY(prepared, context.prepare(plan, Bindings::local()));
```
```rust
let prepared = context.prepare(&plan, Bindings::local())?;
```

`Bindings::local()` places each set round-robin over this context's GPUs, starting at GPU 0. With
four GPUs, `set1#0..3` run on GPUs 0 to 3, and `set0#0` shares GPU 0 with `set1#0`. They remain two
workers, and the gather `x2` from `set1#0` to `set0#0` is a hand-off on the same device. Between two
GPUs, rows move by a peer copy. Which GPUs a context admits is a context setting; choosing GPUs per
plan is [open question 35](../reference/open-questions.md#35-choosing-gpus-at-admission).

`context.prepare_with(plan, bindings, options)` also takes `PrepareOptions`, such as
`with_source_check(SourceCheck::at_prepare)`. Options tune one execution and never change what it
computes. Prepare accepts any valid plan, reports what this build or these GPUs cannot run as
`unsupported`, and lowers the plan to engine pipelines internally.

### Named inputs

A plan with an `Input` needs a source for it. `Bindings::builder()` starts from the same local
placement and binds inputs by name. A one-worker `Input` takes one source:

```cpp
// batches: the std::vector<RecordBatch> to send, each with the orders schema
SIRIUS_TRY(source, InputSource::completed(schema, std::move(batches)));
SIRIUS_TRY(bindings, Bindings::builder()
                         .input("recent_orders", std::move(source))
                         .build());
SIRIUS_TRY(prepared, context.prepare(plan, std::move(bindings)));
```
```rust
// batches: the Vec<RecordBatch> to send, each with the orders schema
let source = InputSource::completed(&schema, batches)?;
let bindings = Bindings::builder()
    .input("recent_orders", source)
    .build()?;
let prepared = context.prepare(&plan, bindings)?;
```

An `Input` on a set of four workers takes one source per worker, in worker index order:
`.inputs("events", std::move(per_worker))`, where `per_worker[i]` feeds worker `i`. Preparation
fails with `binding_mismatch` if an `Input` is unbound, a name is not in the plan, the number of
sources differs from the set size, or a source's schema differs from the `Input`'s.

## Readers go where the Output lives

`start` returns a `StartedExecution`. Its `outputs` field holds one `OutputReader` per worker of
each non-discarded `Output`, all in this process. Q2's output is on `set0[1]`, so there is one
reader:

```cpp
SIRIUS_TRY(started, std::move(prepared).start());
for (OutputReader& out : started.outputs) {   // one entry: set0#0
  while (true) {
    SIRIUS_TRY(batch, out.reader.next());
    if (!batch) break;   // clean end of stream
    consume(*batch);
  }
}
SIRIUS_TRY(report, std::move(started.execution).wait());
```
```rust
let StartedExecution { execution, mut outputs } = prepared.start()?;
for out in outputs.iter_mut() {   // one entry: set0#0
    for batch in &mut out.reader {
        consume(&batch?);
    }
}
let report = execution.wait()?;
```

With `Output "result" on set1[4]` and no gather, there are four readers: partitioned output,
expressed in the plan. A plan whose only terminals are sink ports has no readers. Its host still
calls `start` and `wait`. `report.workers()` gives the rows, bytes, time and outcome of each worker,
and `report.exchanges()` covers every exchange and port. `ExecutionReport::combine` merges the
reports of the plans of one host query.

## Ports

A **sink port** (`ExchangeSink`) sends rows. A **source port** (`ExchangeSource`) receives
them. The host connects the ports. A plan can send rows to other plans and receive some
of those rows itself.

- `relation.exchange_sink(id, contract)` is a terminal that sends the relation's rows. Every worker
  of the relation's set is a sender.
- `Relation::exchange_source(id, contract, set)` is a leaf that receives rows with the
  contract's schema on the workers of `set`. Like a scan, it defaults to `WorkerSet::local()`.

`id` is an `ExchangeId` that the host chooses, such as `ExchangeId::create(1)`, printed `x1`. Both
ends of an edge use the same id. One plan may hold both a sink and a source port of the same edge:
it can own sender positions and receive partitions. Its header lists the id twice, as `x1 in, x1 out`.
`Plan::create` numbers internal exchanges with the lowest ids no port uses.

A plan with ports is valid on its own. `Plan::create` checks it with the facts its contracts
state: a join over two source ports checks that they are co-partitioned, a final aggregate over a
source port checks that the schema holds the keys and state columns of one partial signature, and
a mark or nested-loop join can require a broadcast source on its build side. The plan never needs
to see its peers to be correct.

### Port contracts

An `ExchangeSpec` describes what every participant agrees on. It fixes the schema (including
aggregate state types), routing mode, total number of senders and versions of the IR, wire format,
types and hash scheme. Every sender and receiver can build the same spec independently.

The routing mode determines what each receiver gets:

- `PortMode::hash(keys, partition_count, scheme)`: rows go to partition
  `h(canon(keys)) mod partition_count` under the hash scheme, such as `HashScheme::v1()`.
- `PortMode::broadcast()`: every receiving port gets every row.
- `PortMode::gather(order)`: one receiving port, on a one-worker set, gets every row, in
  `GatherOrder::any()`, `by_worker()` or `merge(keys)` order.
- `PortMode::round_robin()`: rows are spread over the receivers in no fixed order.

A range exchange and a decided exchange may not sit on a port: both depend on runtime values that
would have to cross plans. A `Choose` arm may contain a port; an arm that loses sends end of stream
on its sink ports.

Build the spec from the schema, mode and a positive sender count. For a hash exchange the keys
must exist in the schema. The spec fixes their types after canonicalization. Here `states` is
the schema of Q2's partial aggregate.

```cpp
std::vector<std::string> keys{"l_returnflag", "l_linestatus"};
SIRIUS_TRY(by_group, PortMode::hash(keys, 4, HashScheme::v1()));
SIRIUS_TRY(edge, ExchangeSpec::create(states, by_group, 8));

SIRIUS_TRY(x1_out, edge.sink(4));                // SinkContract
SIRIUS_TRY(x1_in, edge.source({0, 1, 2, 3}));    // SourceContract
```
```rust
let keys = ["l_returnflag", "l_linestatus"];
let by_group = PortMode::hash(&keys, 4, HashScheme::v1())?;
let edge = ExchangeSpec::try_new(&states, &by_group, 8)?;

let x1_out = edge.sink(4)?;                     // SinkContract
let x1_in = edge.source([0, 1, 2, 3])?;         // SourceContract
```

A **port contract** pairs the spec with one end's claim. Each direction has its own type.
`exchange_sink` takes a `SinkContract` and checks the relation's schema against the spec.
`exchange_source` takes a `SourceContract` and gets its schema from the spec. The constructors
reject invalid claims with `invalid_plan`. Attaching a contract to a relation checks the facts
that need its worker set.

- **Partitions map to workers in order.** A source port deals the partitions it receives to the
  workers of its set: the i-th listed partition goes to worker `i mod |set|`. `edge.source({0, 1, 2, 3})`
  on a four-worker set gives worker 2 partition 2, as an in-plan hash exchange with
  `one_per_worker()` would. Two hash sources, or a hash source and an in-plan hash exchange, are
  co-partitioned when their scheme, key types, partition count, and partition-to-worker map are
  equal and they land on the same set.
  A hash source claims a nonempty list of distinct, in-range partitions. Other modes take an
  empty list (`edge.source({})` in C++, `edge.source([])` in Rust).
- **Senders have positions.** With `edge.sink(k)`, worker `i` is sender `k + i`. Here a set of
  four workers claims positions 4 to 7 of 8. The range must fit the sender count. Each sender
  ends each stream separately, including empty ones. A hash source receiving two partitions
  from eight senders expects sixteen end-of-stream markers.

State types make two-phase aggregation work across plans. A partial aggregate in one plan sends its
states, and a final aggregate in another plan finishes them, because both ends compare the same
state types. How a state type is defined and spelled for hosts outside Sirius is
[open](../reference/open-questions.md#39-state-types-in-port-contracts).

### How ports print

A plan with ports lists them in its header, then prints each port as a node:

```text
ports: x1 out
ExchangeSink x1 hash(l_returnflag, l_linestatus) partitions=4 -> port  senders=4..7/8
```

```text
ports: x1 in
ExchangeSource x1 hash(l_returnflag, l_linestatus) partitions=0..3/4 <- 8 senders  on set1[4]
```

A source that receives one partition prints `partition=2/4`, and a sink with one sender position
prints `senders=2/4`. A sink that is the only sender on its edge prints no `senders=`.
[Plan notation](../reference/plan-notation.md#open-plans) has every rule.

## Value ports

A **value sink** sends this plan's runtime filter shares. A **value source** merges shares
from every sender, including any local ones. For filters within a plan, see
[Runtime filters](05-runtime-filters.md).

A `ValuePortSpec` yields a `ValueSinkContract` for sending and a `ValueSourceContract` for
receiving. The sink adds its first sender position. Both ends share four facts:

- the **filter kind**, from the `RuntimeFilterSpec`: Bloom, min/max, IN-list, or an `or_else`
  chain, with its geometry. A Bloom filter that crosses plans needs `BloomGeometry::fixed`, because
  every sender must build the same geometry before it sees a key;
- the **key types**, in key order;
- the **senders**: how many shares the source merges;
- the **merge rule**, which follows from the kind: OR of the bit arrays for Bloom, union for an
  IN-list, min of mins and max of maxes for min/max.

Here is Q4 (urgent March revenue) with its orders side in another process. That plan builds the
filter on its four workers and sends the shares:

```cpp
SIRIUS_TRY(f1, ValueId::create(1));
SIRIUS_TRY(geometry, BloomGeometry::fixed(8 << 20));
auto spec = RuntimeFilterSpec::bloom(geometry);
SIRIUS_TRY(f1_spec, ValuePortSpec::create(spec, {DataType::int64()}, 4));
SIRIUS_TRY(f1_out, f1_spec.sink(0));

SIRIUS_TRY(built, urgent.build_runtime_filter({"o_orderkey"}, spec));
SIRIUS_TRY(f1_sink, built.filter.value_sink(f1, f1_out));
```
```rust
let f1 = ValueId::try_new(1)?;
let geometry = BloomGeometry::fixed(8 << 20)?;
let spec = RuntimeFilterSpec::bloom(geometry);
let f1_spec = ValuePortSpec::try_new(&spec, vec![DataType::int64()], 4)?;
let f1_out = f1_spec.sink(0)?;

let built = urgent.build_runtime_filter(&["o_orderkey"], spec.clone())?;
let f1_sink = built.filter.value_sink(f1, &f1_out)?;
```

`f1_sink` is a terminal: pass it to `Plan::create` with the plan's other terminals. The plan that
scans `lineitem` receives the four shares and applies the merged filter:

```cpp
SIRIUS_TRY(f1_spec, ValuePortSpec::create(spec, {DataType::int64()}, 4));
auto f1_in = f1_spec.source();
SIRIUS_TRY(filter, RuntimeFilter::value_source(f1, f1_in));
SIRIUS_TRY(probe, lineitem.apply_runtime_filter(filter, {"l_orderkey"},
                                                WaitPolicy::up_to(std::chrono::milliseconds{20})));
```
```rust
let f1_spec = ValuePortSpec::try_new(&spec, vec![DataType::int64()], 4)?;
let f1_in = f1_spec.source();
let filter = RuntimeFilter::value_source(f1, &f1_in)?;
let probe = lineitem.apply_runtime_filter(&filter, &["l_orderkey"],
                                          WaitPolicy::up_to(Duration::from_millis(20)))?;
```

The merged filter has scope `global`, and every worker of the plan that applies it gets the same
one. Value ports print in the `values:` block of the header:

```text
values:
  ValueSink f1 <- f2 spec=bloom(fixed 8MiB) keys=[int64] -> port
```

```text
values:
  f1 = ValueSource spec=bloom(fixed 8MiB) keys=[int64] merge <- 4 senders
```

**A filter that crosses plans is optional.** Only a complete merge can prune rows. The wait policy
bounds the initial delay. If the last share arrives after 20 ms, the scan can still use the
merged filter at subsequent checkpoints. Rows already read pass through unchanged.

Before publishing, the source checks every declared sink's claim against the host's
assignments. Each sender position has one owner across all contexts. Overlapping claims
are a `binding_mismatch`. The source needs a share from every position and counts a
retransmission from the same owner only once.

If a share becomes unavailable, the source immediately records `skipped`. If a share never
arrives, the last consumer to finish releases the source and it records `skipped` then. A
missing share never holds `wait()` open. A sink abandons undeliverable shares when its
receiver closes or the producer finishes, even if the receiver never started. Value ports have no
first-contact deadline. A mismatch detected when peers do connect is still a
`binding_mismatch`.

Other runtime values, such as statistics for a `Decide`, range boundaries or a skew assignment,
cannot cross plans. A host that needs them across processes computes them itself and writes them
into each plan.

## Edge identity

A port edge is named by two ids:

- the **execution id**: an opaque `ExecutionId` from the host, made with
  `ExecutionId::from_bytes(bytes)` from 16 bytes the host chooses, such as its own query id. Every
  plan of one host query uses the same execution id, in every process.
- the **edge id**: the `ExchangeId` or `ValueId` of the port, chosen by the host.

Every message on a port carries both. Two executions of the same plans, with different execution
ids, never mix rows. Inside a plan, exchanges use the same execution id and the ids `Plan::create`
gave them.

## Connecting plans

To run plans that meet at ports, the host does three things for each plan:

1. Chooses an execution id for this run and supplies the peers of each port.
2. Prepares the plan in its process with local bindings.
3. Starts it. The host can start the plans in any order.

For each edge the host assigns every sender position to a single sink and supplies the full
ordered list of receiving ports, including local ones. Each receiving port appears once in
that list. A data edge needs at least one receiver. An empty list or a duplicate broadcast
receiver gives `binding_mismatch`. Once connected, a sink stops when its last receiver closes.

A receiver's position in this list stays fixed for the run. A broadcast reaches every
listed port, which fans out to all its workers. The number of broadcast receivers belongs to the
connection, so changing the list leaves the plan unchanged. A gather needs exactly one receiver.

The connection API is open ([open question 4](../reference/open-questions.md#4-coordination-and-failure)).
In this sketch `PortPeers` describes the sender assignments and ordered receivers. Each
entry identifies one port in one plan execution. The host also tells each local source its
own list position. Two sources in the same process have distinct positions even when their
contracts match.

```cpp
// execution_id: the host's id for this query; x1_peers: the host's addresses for edge x1
auto options = PrepareOptions::defaults()
                   .with_execution(execution_id)                            // sketch
                   .with_port(x1, std::move(x1_peers))                      // sketch
                   .with_first_contact_deadline(std::chrono::seconds{30});  // proposed
SIRIUS_TRY(prepared, context.prepare_with(plan, Bindings::local(), std::move(options)));
```
```rust
// execution_id: the host's id for this query; x1_peers: the host's addresses for edge x1
let options = PrepareOptions::default()
    .with_execution(execution_id)                          // sketch
    .with_port(x1, x1_peers)                               // sketch
    .with_first_contact_deadline(Duration::from_secs(30)); // proposed
let prepared = context.prepare_with(&plan, Bindings::local(), options)?;
```

Port peers stay out of the bindings. A binding places this plan's workers on this process's
GPUs; the peers say where its edges lead.

### First contact

At `start`, each data port contacts its peers. Before a row crosses that edge, Sirius checks
that all participants agree on the `ExchangeSpec`, sender assignments and receiver list. It checks the claims
together. Each sender position belongs to exactly one sink, and each hash partition belongs to
exactly one source. Local delivery follows the same rules as remote delivery, including end of
stream. A disagreement fails the edge with `binding_mismatch` at the port.

```text
binding_mismatch: port x1 in plan "q2_final_side": this end has 4 partitions, sender 5 has 16
```

Within a context, a sender position or hash partition can be claimed only once for a given
execution id and typed edge id. Sender and receiver claims are independent. One plan can send
as position 2 and receive partition 2 on `x1`. The context can reject local duplicates at
prepare time. First contact checks coverage across contexts. Other edges can run independently.

The proposed `PrepareOptions::with_first_contact_deadline` bounds the wait: a data port whose
other end has not answered within the deadline after `start` fails with `transport`. The deadline
is always finite, 60 seconds by default. It covers a peer that never started, crashed, or was
never part of the query. After contact, the transport must eventually report a lost peer and
wake all tasks waiting on it. Value ports have no deadline
([Failure, cancellation and recovery](../part-5/07-failure-cancellation-and-recovery.md#the-first-contact-deadline)).

### Edge lifetime

After first contact, three rules hold for every data port:

- **A failed sender fails its receivers.** A sender that reports failure before completing the
  stream causes `execution` at each receiving source, with the sender diagnostic in the message.
  A lost connection before completion gives `transport`.
- **Close goes upstream.** A satisfied `Limit` or a failed receiver closes its input. Senders
  stop sending to that receiver and continue serving the others. On a clean close they still
  send end of stream. A producer whose outputs all close early ends `closed`.
- **Ports close when the execution ends.** When a plan succeeds, fails, is cancelled or closes,
  all its ports close. A failed receiver's senders see the close and stop sending to it.

## Scheduling and admission

The proposed scheduler runs the ready tasks of many plans on shared GPUs. It admits work
according to available resources, without a fixed query count. Each plan runs independently.
The scheduler neither groups nor fuses plans.

A host may submit the consumer first. While its source waits for first contact, its tasks
must yield without holding a GPU or a memory reservation that its producer needs. Yielding
alone cannot prevent a join's probe batches from filling memory while the build is still running.
The scheduler must also:

- prioritize tasks that unblock other work, such as a join build and the scans that feed it,
- limit speculative production for blocked consumers while leaving a path for their dependencies
  to finish,
- give runnable work a fair turn and keep spill, communication and cancellation moving under
  pressure. If storage runs out, fail the affected execution and release its resources.

[Running at scale](../part-5/08-running-at-scale.md#credits-and-deadlock-freedom) covers waits
created by bounded buffers. The scheduling policy and its effect on spilling across plans are
[open](../reference/open-questions.md#38-scheduling-and-spilling-across-concurrent-plans).

## Failure and recovery

Sirius fails cleanly and leaves recovery to the host. A failure inside a plan fails its
execution. Across ports, a failed sender fails its receivers and every port closes. The host sees
the error from each failed plan's `wait()` and reruns what it chooses, with a new execution id.
Sirius never reruns a plan on its own.

A host that wants to recover part of a query carries the edge itself: the producer's rows leave
through an `Output`, the host stores them, and the consumer reads them through an `Input` (see
[Host-carried edges](#host-carried-edges)). A failed consumer then reruns without its producers.
Sirius streams rows across ports. Buffering and spilling are internal to the engine.
[Open question 41](../reference/open-questions.md#41-spooled-ports) discusses when a host might
need Sirius to retain output.

The engine still retries a task whose memory reservation failed, inside one execution. That is
part of how a plan runs and is unrelated to failure across ports.

## Worked example: Q2 across two processes

Q2 runs on two machines, A and B, with four GPUs each. Each process scans half of the 256
`lineitem` files and computes partial states. Process B also finishes the query. The host writes
three plans:

- `q2_scan_side` in process A: scan 128 files, aggregate partially, and send the states on sink
  port `x1` as senders 0 to 3.
- `q2_scan_side` in process B: the same, over the other 128 files, as senders 4 to 7.
- `q2_final_side` in process B: receive the states on source port `x1`, finish the aggregate, sort,
  and gather the result onto one worker for the `Output`.

```mermaid
flowchart LR
  subgraph A["process A"]
    a1["q2_scan_side · set0[4]<br/>Scan → Filter → Project → Aggregate partial"]
  end
  subgraph B["process B"]
    b1["q2_scan_side · set0[4]<br/>Scan → Filter → Project → Aggregate partial"]
    b2["q2_final_side · set0[1], set1[4]<br/>Aggregate final → Sort → x2 gather → Output"]
  end
  a1 -->|"x1 hash(l_returnflag, l_linestatus) 4 partitions"| b2
  b1 -->|"x1 hash(l_returnflag, l_linestatus) 4 partitions"| b2
```

### The scan side

`lineitem` is this process's half of the files. `price_lineitem` stands for Q2's filter and
projection, and `q2_measures` builds the four measures from
[Exchanges](03-exchanges.md#two-phase-aggregation-end-to-end) on the priced rows.

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

Result<Plan> q2_scan_side(const TableSource& lineitem, std::uint32_t first_sender) {
  SIRIUS_TRY(four, WorkerSet::create(4));
  std::vector<std::string> keys{"l_returnflag", "l_linestatus"};
  SIRIUS_TRY(rows, Relation::scan(lineitem,
      ScanOptions::on(four).with_columns({"l_returnflag", "l_linestatus", "l_quantity",
                                          "l_extendedprice", "l_discount", "l_shipdate"})));
  SIRIUS_TRY(priced, price_lineitem(rows));
  SIRIUS_TRY(measures, q2_measures(priced));
  SIRIUS_TRY(partial, priced.aggregate_partial(keys, measures));

  SIRIUS_TRY(x1, ExchangeId::create(1));
  SIRIUS_TRY(by_group, PortMode::hash(keys, 4, HashScheme::v1()));
  SIRIUS_TRY(x1_spec, ExchangeSpec::create(partial.schema(), by_group, 8));
  SIRIUS_TRY(x1_out, x1_spec.sink(first_sender));
  SIRIUS_TRY(sink, partial.exchange_sink(x1, x1_out));
  return Plan::create({sink});
}
```
```rust
use sirius::prelude::*;

fn q2_scan_side(lineitem: &TableSource, first_sender: u32) -> Result<Plan, PlanError> {
    let four = WorkerSet::try_new(4)?;
    let keys = ["l_returnflag", "l_linestatus"];
    let rows = Relation::scan(lineitem,
        ScanOptions::on(&four).with_columns(&["l_returnflag", "l_linestatus", "l_quantity",
                                              "l_extendedprice", "l_discount", "l_shipdate"]))?;
    let priced = price_lineitem(&rows)?;
    let measures = q2_measures(&priced)?;
    let partial = priced.aggregate_partial(&keys, measures)?;

    let x1 = ExchangeId::try_new(1)?;
    let by_group = PortMode::hash(&keys, 4, HashScheme::v1())?;
    let x1_spec = ExchangeSpec::try_new(&partial.schema(), &by_group, 8)?;
    let x1_out = x1_spec.sink(first_sender)?;
    let sink = partial.exchange_sink(x1, &x1_out)?;
    Plan::try_new(vec![sink], vec![])
}
```

Process A builds it with `first_sender` 0, and process B with 4. B's plan prints:

```text
Plan "q2_scan_side"
worker sets: set0[4]
ports: x1 out
ExchangeSink x1 hash(l_returnflag, l_linestatus) partitions=4 -> port  senders=4..7/8
└─ Aggregate partial keys=[l_returnflag, l_linestatus] ...
   └─ Project ...
      └─ Filter l_shipdate <= 1998-09-02
         └─ Scan lineitem ...  on set0[4]  shards=files_round_robin
```

### The final side

`states` is the schema of the partial aggregate: the two keys, then one state column per measure.
The host has it because it built the scan side too, as `partial.schema()`.

```cpp
Result<Plan> q2_final_side(const Schema& states) {
  SIRIUS_TRY(one, WorkerSet::create(1));
  SIRIUS_TRY(four, WorkerSet::create(4));
  std::vector<std::string> keys{"l_returnflag", "l_linestatus"};
  std::vector<SortKey> order{SortKey::asc("l_returnflag"), SortKey::asc("l_linestatus")};

  SIRIUS_TRY(x1, ExchangeId::create(1));
  SIRIUS_TRY(by_group, PortMode::hash(keys, 4, HashScheme::v1()));
  SIRIUS_TRY(x1_spec, ExchangeSpec::create(states, by_group, 8));
  SIRIUS_TRY(x1_in, x1_spec.source({0, 1, 2, 3}));

  SIRIUS_TRY(received, Relation::exchange_source(x1, x1_in, four));
  SIRIUS_TRY(totals, received.aggregate_final());
  SIRIUS_TRY(sorted, totals.sort(order));
  SIRIUS_TRY(gathered, sorted.exchange(Exchange::gather(one, GatherOrder::merge(order))));
  return Plan::from_root(gathered);
}
```
```rust
fn q2_final_side(states: &Schema) -> Result<Plan, PlanError> {
    let one = WorkerSet::try_new(1)?;
    let four = WorkerSet::try_new(4)?;
    let keys = ["l_returnflag", "l_linestatus"];
    let order = vec![SortKey::asc("l_returnflag"), SortKey::asc("l_linestatus")];

    let x1 = ExchangeId::try_new(1)?;
    let by_group = PortMode::hash(&keys, 4, HashScheme::v1())?;
    let x1_spec = ExchangeSpec::try_new(states, &by_group, 8)?;
    let x1_in = x1_spec.source([0, 1, 2, 3])?;

    let received = Relation::exchange_source(x1, &x1_in, &four)?;
    let totals = received.aggregate_final()?;
    let sorted = totals.sort(order.clone())?;
    let gathered = sorted.exchange(&Exchange::gather(&one, GatherOrder::merge(order)))?;
    Plan::from_root(&gathered, "result")
}
```

```text
Plan "q2_final_side"
worker sets: set0[1], set1[4]
ports: x1 in
Output "result" on set0[1]
└─ Exchange x2 gather order=merge[l_returnflag asc, l_linestatus asc] -> set0[1]
   └─ Sort [l_returnflag asc, l_linestatus asc]
      └─ Aggregate final keys=[l_returnflag, l_linestatus]
         └─ ExchangeSource x1 hash(l_returnflag, l_linestatus) partitions=0..3/4 <- 8 senders  on set1[4]
               -> (l_returnflag string, l_linestatus string, sum_qty sum_state<decimal(38,2)>,
                   sum_revenue sum_state<decimal(38,4)>, avg_price avg_state<decimal(15,2)>,
                   count_order count_state)
```

The port takes `x1`, so `Plan::create` numbers the gather `x2`. The final aggregate needs nothing
but its input schema, because the state types are in it. `Plan::create` checks that schema as it
would after an in-plan exchange.

### Running it

The host gives all three plans the same execution id. Both sinks use the same receiver list
for `x1`, with just the source port in process B. Process B runs two plans on the same four GPUs. It may start
`q2_final_side` first. Its tasks yield until states arrive, and the scan side runs meanwhile.

At first contact, the source port compares its spec with each sink port's: the schema with its
state types, `hash(l_returnflag, l_linestatus)` under `HashScheme::v1()`, 4 partitions and 8 senders.
The two sinks claim sender positions 0 to 3 and 4 to 7, and the source receives all
four partitions, so the edge is complete. Worker `set1#2` of the final side receives partition 2
from all eight senders and finishes those groups after eight ends of stream. Process B reads the
result from its one reader. Process A's plan has no `Output`; its `wait()` returns when its
workers have sent their states.

If process A's plan fails, the final side fails at `x1`, and process B's scan side sees its port
close. The host reruns the query with a new execution id.

## Host-carried edges

A host can also move rows between two plans itself. Rows leave one plan through an `Output`, the
host carries them, and they enter another plan through an `Input`. This is a **host-carried
edge**. Sirius sees two plans with no port between them.

The ownership rule still holds: the plan owns every fact two *workers* must agree on, and here the
two parties are the host's own tasks. The facts they must agree on, such as the partition
function, partition count and row format, are the host's, and the host enforces them. What each
Sirius plan produces is still stated: a partition id is a column, the schema is the `Output`'s,
and both are in the fingerprint.

Two consequences follow:

- **There is no port check.** Port contracts and the first-contact deadline concern port edges.
  A plan without ports never waits for another plan.
- **The host controls materialization and recovery.** It can store a successful producer's
  output and rerun a failed consumer alone, as a new execution.

The consumer binds the carried rows as a
[completed input](../part-1/06-prepare-and-execute.md#feeding-completed-inputs). A Spark shuffle
between two tasks is a host-carried edge
([Bolt under Spark](../part-4/05-plans-from-other-systems.md#one-task-at-a-time-bolt-under-spark)),
and so are the edges of [StarRocks's first step](../part-4/02-starrocks.md#getting-there).
