# Prepare and execute

The proposed API separates a reusable plan from one run of it. `prepare` checks support and binds
resources. `start` gives the host an execution handle and output readers. `wait`
returns the outcome.

The first proposed delivery accepts completed inputs and provides blocking reads of
materialized results. Live writers, polling and bounded channels come later. [Public execution API proposal](https://github.com/sirius-db/sirius/issues/2461)

## The path from plan to report

Boxes are Sirius objects. An edge label names the call that leads to the next one. Dotted edges
belong to the later, live-streaming delivery.

```mermaid
flowchart TB
  B["RecordBatch values"] -->|"InputSource::completed"| SRC["InputSource"]
  W["InputWriter (later)"] -.->|"write, finish"| CH["InputChannel (later)"]
  CH -.-> SRC
  SRC -->|"bound by Bindings, consumed by prepare"| PP["PreparedPlan"]
  PL["Plan"] -->|"context.prepare or plan.prepare"| PP
  PP -->|"consumed by start"| EX["Execution"]
  EX -->|"one per delivered Output worker"| RD["BatchReader"]
  EX -->|"consumed by wait"| RP["ExecutionReport"]
  CA["CancellationHandle"] -->|"request_cancel"| EX
```

The plan, batches and report are immutable. Preparing takes ownership of the input sources.
Starting consumes the prepared plan. Waiting consumes the execution handle.

## Preparing a plan

`context.prepare(plan, bindings)` takes the plan by reference and the bindings by value, and
returns a `PreparedPlan` or an error. `plan.prepare(context, bindings)` is the same call, starting
from the plan. If preparation fails, everything it acquired is released. A prepared plan retains
the plan and the engine, so it stays valid after your `Plan` and `Context` handles are gone.

For a plan that reads only files, `Bindings::local()` is enough. It places the plan's workers on
this context's GPUs, round-robin, so the one worker of `local[1]` runs on your first GPU.

Preparation does four things, in order:

1. **Checks support.** It checks that this engine build supports every node, type, function and
   kind of runtime value in the plan, and that the GPUs the plan is placed on can run it. It
   accepts any valid plan; what this build or these GPUs cannot run fails with `unsupported`
   ([Checking a plan](03-context-and-session.md#checking-a-plan)).
2. **Resolves `auto` properties.** A few worker-local properties may be left `auto` in the plan,
   such as the [build side](07-aggregates-joins-and-ordering.md#the-build-side) of a join.
   Preparation picks each value deterministically from the plan, the engine build and the bound
   GPUs, without a cost search, and the report records it. An explicit value that the engine
   cannot honor fails with `unsupported`.
3. **Binds.** Workers are placed on this context's GPUs, named inputs bound to their sources, and
   each `Output` to its delivery policy. A relative scan path is resolved against the working
   directory. Missing or inconsistent bindings fail with `binding_mismatch`.
4. **Lowers the plan and snapshots resources.** The prepared plan holds an internal
   [pipeline graph](../part-5/01-from-plan-to-pipelines.md#what-lowering-receives) describing
   the operators and their connections, along with the resources needed to start.

`prepare` does not instantiate operators. At `start`, the engine creates the operator instances
and their mutable state for this execution. The scheduler admits the plan's tasks, and each
port the host connected makes first contact with the other end of its edge.

Preparation preserves the plan's nodes, routing and partitioning. It never replans, falls back
or rewrites the plan. Bindings say *where*, never *what*
([Bindings: where, never what](../part-2/04-ports-and-bindings.md#bindings-where-never-what)). To
apply a rewrite such as `rewrite::push_filters_into_scans`, call it on the plan before you prepare
it; see [Plan-to-plan rewrites](../part-5/05-plan-to-plan-rewrites.md).

`prepared.plan()` returns the plan as prepared, with every `auto` resolved: its `explain()` prints
`build=auto->right` where you left the build side open.

`context.prepare_with(plan, bindings, options)`, or `plan.prepare_with(context, bindings,
options)`, also takes `PrepareOptions`. `prepare` is `prepare_with` with
`PrepareOptions::defaults()`. Options control source checks and result delivery for this run.
They leave the rows computed by the plan and its fingerprint unchanged.

A plan with ports needs more from its host: the query's execution id, and the other ends of each
port's edge. The API for that is open. A proposed option, `with_first_contact_deadline`, bounds how
long a port waits after `start` for the other end; see
[Connecting plans](../part-2/04-ports-and-bindings.md#connecting-plans).

### Checking sources early

By default preparation opens no file: each file is checked against the plan when a worker opens it,
during execution ([The source check](05-relations-and-plans.md#the-source-check)). To catch a stale
schema before anything starts, ask for the check at prepare as well:

```cpp
auto options = PrepareOptions::defaults().with_source_check(SourceCheck::at_prepare);
SIRIUS_TRY(prepared, context.prepare_with(plan, Bindings::local(), std::move(options)));
```
```rust
let options = PrepareOptions::default().with_source_check(SourceCheck::AtPrepare);
let prepared = context.prepare_with(&plan, Bindings::local(), options)?;
```

With `SourceCheck::at_prepare`, preparation reads the footer of every Parquet file the plan scans.
It compares the names and types of the scanned columns, and each declared size, with the plan, and
checks that every field the plan declares required is REQUIRED in the footer. A file that does not
match, or cannot be read, fails preparation with `source_mismatch`, located at the scan.

The early check covers the following cases.

- **It skips what it cannot know.** A scan whose splits are claimed at run time
  ([`Shards::dynamic()`](../part-2/02-workers-and-scans.md#shard-kinds)) has none to read
  yet, and the source of a scan kind registered by the host belongs to the host.
- **It reads metadata only.** A required field is checked by its REQUIRED mark in the footer, and
  no values are read.
- **It does not replace the check at open.** A file can change after prepare.

It costs one metadata read per file, so it is off by default (`SourceCheck::at_open`).

## Choosing how to receive results

An `Output` names a result. Its input fixes the schema and worker set. To bring four partitions
together, put a gather exchange before the output. To send rows to another process, use an
`ExchangeSink`. A future file writer would also be a terminal with its own effects. A host
reading batches as they arrive needs only an ordinary `Output`.

At preparation, choose delivery by output name. The choice applies to every worker of that
output. An unknown name fails preparation with `binding_mismatch`.

| Delivery | What the engine does | What the host gets |
|---|---|---|
| Materialized (default) | Stores the complete result independently of reader progress. | A reader per worker. You can wait before reading if no live output needs draining. |
| Streaming (later) | Feeds a bounded queue per worker. A full queue applies backpressure. | A reader per worker to service while the execution runs. |
| Discard | Counts the rows without retaining result batches. | Counts in the report, no reader. The producer still runs to completion. |

The schema is available at start. A materialized reader waits for execution to finish before
returning batches. Failure or cancellation discards the buffered result. A streaming reader
can deliver batches before a later failure. The host must account for rows already delivered.

For example, stream a large result and count the rows of a second output in the same execution.
Here `limits` bounds each streaming queue.

```cpp
auto options = PrepareOptions::defaults()
    .with_output("orders", OutputDelivery::streaming(limits))
    .with_output("audit", OutputDelivery::discard());
```
```rust
let options = PrepareOptions::default()
    .with_output("orders", OutputDelivery::Streaming(limits))
    .with_output("audit", OutputDelivery::Discard);
```

With `orders` on four workers and `audit` on one, the host gets four readers and five output
records in the report. Gather `orders` onto one worker and it gets one reader and two records.
Within a plan, the output name and worker index identify a group of batches. Moving a
worker to a different GPU leaves that identity unchanged. A group can contain rows from
several exchange partitions assigned to the same worker.
Readers are listed in terminal node-id order,
then worker index order. This implies no ordering of rows across workers.

Lowering can use an Arrow collector for host batches. The collector, storage location and
reader interface are implementation or delivery choices. They add no nodes to the plan.

## The quickest path: `collect`

`collect()` starts the execution, drains every reader and waits for completion, as in the
[first chapter](01-hello-plan.md). `consume` stands for your own code.

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

Result<void> run_collected(const Context& context, const Plan& plan) {
  SIRIUS_TRY(prepared, context.prepare(plan, Bindings::local()));
  std::cout << prepared.plan().explain();          // as built, auto resolved
  SIRIUS_TRY(collected, std::move(prepared).collect());
  for (const auto& output : collected.outputs) {
    for (const RecordBatch& batch : output.batches) consume(batch);
  }
  std::cout << collected.report.workers().size() << " workers\n";
  return {};
}
```
```rust
use sirius::prelude::*;

fn run_collected(context: &Context, plan: &Plan) -> sirius::Result<()> {
    let prepared = context.prepare(plan, Bindings::local())?;
    println!("{}", prepared.plan().explain(&ExplainOptions::default()));    // auto resolved
    let collected = prepared.collect()?;
    for output in &collected.outputs {
        for batch in &output.batches { consume(batch); }
    }
    println!("{} workers", collected.report.workers().len());
    Ok(())
}
```

`collect()` returns `Collected{outputs, report}`. Each reader becomes one
`CollectedOutput{output, worker, schema, batches}` in reader order. An empty group keeps
its schema even when there are no batches. Two outputs with the same schema remain distinct.
A plan with only sink ports or discarded outputs returns an empty list and a report.

Collection services all live readers concurrently, preserves batch order within each reader
and waits for the execution. On failure it releases partial results and returns the error.
It holds all delivered batches in memory, so use it for small results and tests.

## Consuming transitions

`collect()` and `start()` *consume* the prepared plan:

```cpp
SIRIUS_TRY(started, std::move(prepared).start());   // prepared is now moved-from
```
```rust
let started = prepared.start()?;                    // prepared is moved; using it again won't compile
```

In every binding, a failed `start()` means no execution was submitted. C++ and Rust reserve
the output list and prepare its names before submission, so returning the handles after
submission only moves already owned values. Once submitted, errors belong to the execution
and reach the host through `wait()`.

A prepared plan is single-use. It is consumed when `start()` succeeds, and also when starting fails
for an operational reason: its resources now belong to the execution or have been released. To run
the plan again, prepare it again with fresh bindings; a plan can be prepared any number of times.

`wait()` consumes the `Execution` in the same way
([Shared API conventions](../conventions.md#shared-api-conventions)).

## Streaming the output

`start()` returns a `StartedExecution` with two fields:

- `execution`: the `Execution`, your handle for progress, cancellation and the final outcome;
- `outputs`: one `OutputReader` per worker of each non-discarded `Output`, all in this
  process. Each has the output's name, the worker it reads from, and a `BatchReader`. A plan whose
  only terminals are sink ports has no readers.

With default delivery, a plan on `local[1]` with one `Output "result"` gives one reader, for `local#0`.

```cpp
SIRIUS_TRY(started, std::move(prepared).start());
BatchReader& reader = started.outputs.front().reader;   // Output "result", worker local#0
while (true) {
  SIRIUS_TRY(batch, reader.next());
  if (!batch) break;                // clean end of stream (not yet success)
  consume(*batch);
}
SIRIUS_TRY(report, std::move(started.execution).wait());
```
```rust
let StartedExecution { execution, mut outputs } = prepared.start()?;
let reader = &mut outputs[0].reader;   // Output "result", worker local#0
for batch in reader {                  // ends at a clean end of stream (not yet success)
    consume(&batch?);
}
let report = execution.wait()?;
```

`next()` blocks until it has a batch, reaches the end of the stream, or sees a failure:

| `next()` returns | Meaning | Later calls |
|---|---|---|
| a batch | One more batch of the output. You own it. | Continue reading. |
| `nullopt` / `None` | Clean end of this stream. | Keep returning end of stream. |
| an `Error` / `Some(Err(error))` | This stream failed; the error carries the cause. | C++ keeps returning the failure. Rust returns `None`. |

Both terminal states are sticky: once a reader has ended or failed, `next()` never returns
another batch. In Rust, `BatchReader` is an `Iterator` over `Result<RecordBatch, ExecutionError>`,
so it yields the failure once and then ends. `wait()` returns the same failure.

### End of stream is not success

**Reaching the end of a reader does not mean the execution succeeded.** A reader reports the end
of *its* stream. The execution may still fail afterwards, for example while another output is
produced or during cleanup. The outcome is what `wait()` returns, so always call it.

If another output fails after this reader has ended, its end stays final. The failure is reported
by `wait()` and by readers that still have work.

### Handing a reader to Arrow

Move one `BatchReader` into `into_arrow_stream()` to hand its remaining batches to an Arrow
C Stream consumer. The stream takes over that cursor. Only the stream can advance or close
it now. Other readers and the execution stay with the host. A native reader keeps typed
errors and supports polling. Arrow consumers use `get_schema`, blocking `get_next` and
`get_last_error`. A successful read with a null array release callback signals end of stream.

An Arrow export can itself fail, for example while allocating a schema. Copy the diagnostic
before the next callback and preserve that error even if the execution succeeds. Release the
stream and keep draining the other live readers, or cancel the execution before waiting.

Releasing the stream closes its reader. Each exported schema and array has its own release
callback and remains valid after stream release. Keep the execution to call `wait()` even
when another library consumes the stream.

### Polling without blocking

`poll()` arrives with the later delivery; until then, read with `next()` or `collect()`.

Use `poll()` to drive several readers from one thread or from an event loop. It never waits, and
returns a batch, `Pending`, `End` or an `Error`. `Pending` means "nothing yet", so an empty queue
is never mistaken for the end of the stream. In Rust the failure is the `Err` of `poll()`, and
`ReadPoll` has the other three.

```cpp
ReadPoll polled = reader.poll();
if (auto* batch = std::get_if<RecordBatch>(&polled)) consume(*batch);
else if (std::holds_alternative<Pending>(polled)) { /* do other work, poll again later */ }
else if (std::holds_alternative<End>(polled)) { /* this stream is done */ }
else return std::unexpected(std::get<Error>(std::move(polled)));
```
```rust
match reader.poll()? {
    ReadPoll::Batch(batch) => consume(&batch),
    ReadPoll::Pending => { /* do other work, poll again later */ }
    ReadPoll::End => { /* this stream is done */ }
    _ => {}   // ReadPoll is non-exhaustive
}
```

`next()` and `poll()` follow the same terminal contract, so you can mix them on one reader.

With two bounded outputs, a producer can fill B while the host waits for A. Neither can
advance if the host insists on finishing A first. The same problem arises when A is
materialized and waits for completion while B is full. Service live outputs before blocking
on a materialized reader. Run blocking consumers concurrently, or
use this loop with native readers on one thread.

1. Call `BatchReader::wait_readable` with the nonempty list of active readers. It borrows
   them until at least one can yield a batch, end or error, and returns the ready indices.
2. Poll each ready reader once. Remove ended readers after the pass. If the execution fails,
   stop reading and obtain its error from `wait()`. If the host itself cannot keep
   reading, cancel before waiting. Cancellation and failure wake blocked calls.
3. Repeat until the list is empty, then call `wait()`.

Keep any live input producers running too. Calling `wait()` first can block forever while a
full output queue waits for space.

## Waiting and the report

`std::move(execution).wait()` blocks until the execution reaches its terminal state, then returns
an `ExecutionReport` or the execution's error. The report is an immutable record of what happened:

| Accessor | Contents |
|---|---|
| `outputs()` | Per named output and worker, including discard, the rows produced and outcome. |
| `workers()` | Per worker: rows, bytes, time and outcome. |
| `exchanges()` | Per sender and receiver of every exchange and every port. |
| `values()` | For every runtime value: its outcome, the kind used, bytes and rows pruned. |
| `decisions()` | Every runtime decision: its label and inputs. |
| `spills()` | What was spilled and where. |
| `resolved_plan()` | The plan with every runtime decision substituted. |

On `local[1]` most of these are short: one worker, no exchanges, no decisions. Part II
uses `decisions()` and `resolved_plan()` to show which alternative an adaptive plan took.

## Feeding completed inputs

Suppose `plan` keeps the urgent orders from the [`Input`](05-relations-and-plans.md#input)
`recent_orders` of the previous chapter:

```text
Output "result" on local[1]
└─ Filter o_orderpriority == "1-URGENT"
   └─ Input "recent_orders" on local[1]
```

A *completed* input supplies every batch before the execution starts; nothing can be added later.
`InputSource::completed(schema, batches)` builds one. It needs no context.

To bind the source, use `Bindings::builder()` instead of `Bindings::local()`. The builder starts
from the same local placement. `input(name, source)` attaches the source to the `Input` with that
name and consumes it.

```cpp
// batches: the std::vector<RecordBatch> to send, each with the orders schema
SIRIUS_TRY(source, InputSource::completed(schema, std::move(batches)));
SIRIUS_TRY(bindings, Bindings::builder()
                         .input("recent_orders", std::move(source))
                         .build());
SIRIUS_TRY(prepared, context.prepare(plan, std::move(bindings)));
SIRIUS_TRY(collected, std::move(prepared).collect());
```
```rust
// batches: the Vec<RecordBatch> to send, each with the orders schema
let source = InputSource::completed(&schema, batches)?;
let bindings = Bindings::builder()
    .input("recent_orders", source)
    .build()?;
let prepared = context.prepare(&plan, bindings)?;
let collected = prepared.collect()?;
```

An `Input` on a set of several workers takes one source per worker, in worker index order:
`inputs(name, sources)`, where `sources[i]` feeds worker `i`. Preparation fails with
`binding_mismatch` if the plan has an `Input` that you did not bind, if you bind a name the plan
does not have, if the number of sources differs from the set size, or if a source's schema differs
from the `Input`'s.

Rows already in Arrow form come in through `RecordBatch::from_arrow(schema, array)`, which adopts
them through the Arrow C Data Interface without a context and without a copy into the engine's
memory pools. `to_arrow` exports a batch. A `RecordBatch` is cheap to copy (`clone()` in Rust) and
a copy shares the same columns, so one set of batches can feed several inputs. The signatures and
the rules for release callbacks, synchronization and lifetimes are in the
[API at a glance](../reference/api-at-a-glance.md#record-batches-and-arrow).

To chain two executions, run the first to completion, then bind its batches as a completed input
of the second. This is a [host-carried edge](../part-2/04-ports-and-bindings.md#host-carried-edges):
the host holds the rows between the two plans and can rerun the second alone.

To connect two live executions, give the first a sink port and the second a source port, and let
the host connect them ([Connecting plans](../part-2/04-ports-and-bindings.md#connecting-plans)).
Sirius checks both ends against the port contract, a failed sender fails its receivers, and the
scheduler never lets a waiting consumer keep its producer from running. Do not bridge two live
executions by hand, from the readers of one to an `InputChannel` of the other. Sirius then sees two
unrelated executions: it checks no contract, and a failure of the producer reaches the consumer
only through your code.

## Feeding live inputs

Everything in this section arrives with the later delivery; until then, use
[completed inputs](#feeding-completed-inputs).

When rows arrive while the query runs, the same plan reads them through an `InputChannel`, which
has two ends:

- one `InputSource`, the consumer end, which you bind into a prepared plan;
- one or more `InputWriter`s, the producer ends, one per producer.

`InputChannel::create(schema, producers, limits)` creates both ends and needs no context. The
`ProducerCount` is fixed at creation (`ProducerCount::from_size(n)` rejects zero), so the channel
knows how many producers must finish before its stream is complete. `BufferLimits` bounds how much
the channel queues. How you construct one is
[open question 21](../reference/open-questions.md#21-input-buffer-limits), so the snippet takes
`limits` as given.

You bind the channel's source like a completed one, with `input(name, source)`.

```cpp
// limits: a BufferLimits (construction is an open question, see Open questions)
SIRIUS_TRY(producers, ProducerCount::from_size(1));
SIRIUS_TRY(channel, InputChannel::create(schema, producers, limits));
SIRIUS_TRY(bindings, Bindings::builder()
                         .input("recent_orders", std::move(channel.source))
                         .build());
SIRIUS_TRY(prepared, context.prepare(plan, std::move(bindings)));
SIRIUS_TRY(started, std::move(prepared).start());   // start before any blocking write
InputWriter writer = std::move(channel.writers.front());
```
```rust
// limits: a BufferLimits (construction is an open question, see Open questions)
let producers = ProducerCount::from_size(1)?;
let InputChannel { source, mut writers } = InputChannel::try_new(&schema, producers, limits)?;
let bindings = Bindings::builder()
    .input("recent_orders", source)
    .build()?;
let prepared = context.prepare(&plan, bindings)?;
let StartedExecution { execution, mut outputs } = prepared.start()?;   // start before any blocking write
let mut writer = writers.remove(0);
```

### Writing and finishing

After `start()`, the producer and consumer can run concurrently. Give each producer one writer.
The producer sends batches, checks the result of each write, then calls `finish()`. With the
default delivery above, the reader blocks until the result is materialized. Choose streaming
for `result` to drain it as the producer runs. Once both finish, `wait()` reports the outcome. If either task fails, cancel the execution before joining any task blocked on the channel.

- **A write accepts the whole batch or returns it.** `write()` blocks until the channel accepts the
  batch. A failure hands the batch back. Acceptance means the channel owns the batch; the plan may
  not have processed it yet.
- **`try_write()` never blocks.** It returns `Accepted`, `WouldBlock` (with your batch) or a
  `WriteFailure` (with the error and your batch). Use it from event loops. The Rust spellings are
  in the [API at a glance](../reference/api-at-a-glance.md#live-inputs).
- **`finish()` consumes the writer.** It marks that producer complete. The writer is consumed even
  when the receiver has already closed.
- **Clean end of input needs every producer.** The `Input` node reaches end of stream only when
  every declared producer has finished and every queued batch has been consumed.
- **A dropped, unfinished writer aborts the input.** It never counts as a clean end of stream.
- **Start before blocking.** A channel buffers batches before the execution starts, up to its
  limits. Once it is full, a blocking write stalls because nothing consumes. Start the execution
  before the first blocking write.
- **Receiver closure is not failure.** If the plan no longer needs the input (for example, a
  `Limit` above it is satisfied), writes fail because the receiver closed. The execution can
  still succeed; `wait()` is the authority.


## Cancelling

`execution.cancellation()` returns a `CancellationHandle`, a small, copyable value with one
method, `request_cancel()`. Use it for a deadline, a Ctrl-C or a host aborting a query.

A host can give its timeout or interrupt handler a copy of the token. The thread reading the
output can continue to drain its readers and then call `wait()`.

```cpp
auto cancel = started.execution.cancellation();
// In the host's timeout handler:
cancel.request_cancel();
```
```rust
let cancel = execution.cancellation();
// In the host's timeout handler:
cancel.request_cancel();
```

A cancellation request:

- is **concurrent and idempotent**: any number of threads can request it, any number of times;
- **wakes blocked readers and writers**: a blocked `next()` or `write()` returns a `cancelled`
  error (this arrives with the later delivery);
- **does not terminate immediately**: workers stop at safe points, and `wait()` returns once they
  have;
- **stays safe after completion**: a token retained by a host timeout handler remains safe to call.

Dropping the `Execution` also requests cancellation, then waits for workers to stop safely, so the
destructor may block. It never throws or terminates the process, and you need not drain readers
first. If the engine cannot confirm that the GPU work finished, the drop still returns, and the
engine keeps that memory and becomes unavailable; see
[How long a context lives](03-context-and-session.md#how-long-a-context-lives).

Dropping a materialized reader frees unread batches and lets the engine skip further
conversion for that reader. The query keeps running and counting rows. Dropping a live reader
stops delivery to that group. If production stops early as a result, its output record
says `closed`. Other consumers keep running.

If one group closes early and the rest finish successfully, the execution succeeds. Inspect
`report.outputs()` to see which group stopped. The execution ends `closed` when all
its terminal work stops early for lack of consumers. Either way, `wait()` returns the
immutable report. Failure or cancellation still returns an error. Releasing stored batches
later cannot change the outcome. See
[Failure, cancellation and recovery](../part-5/07-failure-cancellation-and-recovery.md#how-an-execution-ends).

## Who owns what

The consumer end of an input moves `InputSource -> PreparedPlan -> Execution`. The writers of a
live input stay with your producer tasks.

| Event | What happens |
|---|---|
| An unbound `InputSource` is dropped | A completed source releases its batches. A live channel closes; writers see the receiver closed. |
| Preparation fails after taking a source | The source is released and blocked writers wake. |
| A `PreparedPlan` is dropped without starting | Its bound inputs close, and it releases its hold on the engine. |
| Starting fails | Acquired resources are released and affected channels close. |
| The execution finishes early (for a limit) | Unused inputs close; writers see the closure. |
| The `Execution` is cancelled or dropped | Blocked readers and writers wake and workers stop safely. |

Engine-backed handles and engine-backed batches keep the engine alive, and handles never borrow from
each other. A `PreparedPlan` counts as a user of the engine: for the one-engine-per-process rule,
the engine stays active until the last prepared plan is gone. You can drop handles in any order,
and a drop never throws; see
[How long a context lives](03-context-and-session.md#how-long-a-context-lives).

The thread-safety contracts below are targets, pending an audit:

| Types | Contract |
|---|---|
| `Plan`, `Schema`, `ExecutionReport` | Immutable and shareable (`Send + Sync`) |
| `Context` | Shared between threads |
| `PreparedPlan`, `Execution` | Movable to another thread (`Send`), one caller at a time |
| Each `InputWriter` or `BatchReader` | One caller per reader or writer; different ones run concurrently |
| `CancellationHandle` | Concurrent requests |
| `RecordBatch` | Immutable once built; cheap to copy (`Clone`), movable and shareable (`Send + Sync`) |

## Where did output routing go?

Some execution APIs route outputs at prepare time. Routing decides what each worker ends up with,
so Sirius keeps it in the plan: a single destination, a broadcast or a hash-partitioned result is
an `Exchange` with mode `gather`, `broadcast` or `hash` before the `Output`. Preparation selects
delivery, and on `local[1]` there is nothing to route. The full mapping is in
[Routing moves into the plan](../part-2/01-everything-in-the-plan.md#routing-moves-into-the-plan),
and the exchanges are in [Exchanges](../part-2/03-exchanges.md).

## Errors, by phase

The phase tells you how far you got, and in Rust it also decides the error enum
([Results and errors](../conventions.md#results-and-errors)):

| Phase | Typical codes | Rust enum | What it means |
|---|---|---|---|
| Building relations and plans | `invalid_plan` | `PlanError` | Structure, scope, type or distribution is wrong, or the registry does not know a function. Fix the builder code. |
| `prepare`, `prepare_with` | `unsupported` | `PrepareError` | The plan is valid, but this engine build or the bound GPUs cannot run it or cannot honor an explicit property. |
| `prepare`, `prepare_with` | `binding_mismatch` | `PrepareError` | An input binding is incomplete or inconsistent, or a sender position or hash partition is already claimed locally for this run and edge. |
| First contact on a port | `binding_mismatch` | `ExecutionError` from readers and `wait()` | Participants disagree on the shared spec or receiver list, or the claims overlap or leave gaps ([First contact](../part-2/04-ports-and-bindings.md#first-contact)). No row has crossed the edge. |
| First contact on a port | `transport` | `ExecutionError` from readers and `wait()` | The other end of a port made no contact before the first-contact deadline (the proposed `with_first_contact_deadline`). |
| `prepare_with` with `SourceCheck::at_prepare`, readers, `wait()` | `source_mismatch` | `PrepareError` from `prepare_with`, `ExecutionError` from readers and `wait()` | A scanned file does not match what the plan declares for it. Rebuild the plan from the current files, or fix the files. |
| Readers, `wait()` | `execution`, `transport`, `cancelled` | `ExecutionError` | A data sender that reports failure gives `execution` at the receiver with the sender diagnostic in the message. Losing the peer gives `transport`. Cancelling this execution gives `cancelled`. |
| Operation requiring a healthy engine | `runtime_unavailable` | `ContextError`, `PrepareError` or `ExecutionError`, by the call | The engine is down for this process. Restart the process to use the GPU again. |

When one worker fails, its diagnostic names the worker by set and index, as `set1#2`, and the plan
location where available. A failure at a port names the port. See
[How an execution ends](../part-5/07-failure-cancellation-and-recovery.md#how-an-execution-ends).

`execution` fails this query only; `runtime_unavailable` means the engine is down for the process.
See [How long a context lives](03-context-and-session.md#how-long-a-context-lives) and
[When the device itself fails](../part-5/07-failure-cancellation-and-recovery.md#when-the-device-itself-fails).

An error that refers to a node carries its `NodeId` as the location, so you can find the node in
`explain()` output: `error.location` in C++, `error.location()` in Rust.
