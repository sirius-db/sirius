# Conventions

## Code comes in pairs

Choose the C++ or Rust tab to follow an example. Later snippets in a chapter usually continue
with the variables already in scope. C++ examples use the book's `SIRIUS_TRY` macro to return
an error from the enclosing function. Rust uses `?`.

The examples illustrate the proposed API. For the subset available on upstream
`main`, see [What exists upstream](introduction.md#what-exists-upstream).

### Getting Sirius

The public C++ configuration and context headers live under `<sirius/context/>`. Use C++23
and link the CMake target `sirius::sirius`, or `sirius::sirius_static` for a static build.
The safe Rust crate is `sirius`. Its `ContextConfigBuilder::new()` returns a
`Result`. The umbrella header `<sirius/sirius.hpp>` and `sirius::prelude::*` in the
walkthroughs are proposed conveniences. [Public C++ API](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/docs/api/index.md) · [Rust configuration example](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/rust/crates/sirius/examples/config.rs)

Integrations that share an engine in one process need to link the same shared library. Two
independently linked static copies can each have their own process-wide state.

### Results and errors

The proposed C++ API uses `std::expected<T, Error>`. Match on the error code. The message is
for the reader, and an error may also identify the node, worker or port involved. A worker is
identified by its set and index, as in `set1#2`.

Rust examples that stay in one layer return that layer's error type, for example
`Result<Relation, PlanError>`. Code that crosses layers uses `sirius::Result<T>`.
[API at a glance](reference/api-at-a-glance.md#errors) maps the error codes to Rust variants.

### Shared API conventions

In the proposed API, schemas, expressions, relations and plans are immutable. A transformation
returns a new value. An operation that transfers ownership consumes its handle. For example,
`std::move(prepared).start()` in C++ and `prepared.start()` in Rust each consume one prepared
plan. A builder that produces more than one object names the results.
`build_runtime_filter`, for instance, returns both a relation and a filter.

### Where Rust names differ

In prose, method names use the C++ spelling. These are the corresponding Rust names used in
the examples.

| C++ | Rust | Rule |
|---|---|---|
| `X::create(...)` | `X::try_new(...)` | The proposed plan and context constructors use `try_new`: `WorkerSet::create(4)` is `WorkerSet::try_new(4)`. |
| `ContextConfigBuilder{}` | `ContextConfigBuilder::new()?` | Creating the builder allocates, and Rust returns a failed allocation as an error. |
| `JoinScope::create(...)` | `JoinScope::new(...)` | It cannot fail. |
| `X::defaults()` | `X::default()` | The `Default` trait. |
| `type()` | `data_type()` | `type` is a keyword in Rust. |
| `and_`, `or_`, `not_`, `auto_`, `volatile_`, `union_` | `and`, `or`, `not`, `Auto`, `Volatile`, `Union` | The plain names are reserved in C++. |
| `size()` on a list | `len()` and `is_empty()` | The Rust names for the length of a list. |
| `truncated()` | `is_truncated()` | A predicate starts with `is_`. |
| `reader.next()` returns an optional batch | `BatchReader` is an `Iterator` | A `for` loop reads it. |
| `Result<T>` with the one `Error` | `Result<T, PlanError>` and so on; `sirius::Result<T>` across layers | One error enum per layer; see [Results and errors](#results-and-errors). |
| `ErrorCode::invalid_plan` | `PlanError::Invalid { .. }` | The variant is the code. |
| `error.location`, `error.worker`, `error.port` | `error.location()`, `error.worker()`, `error.port()` | A field in C++, a method in Rust. |
| `ReadPoll` with an `Error` alternative | `Result<ReadPoll, ExecutionError>` | A failure is the `Err` of a `Result`. |
| `WriteFailure`, `TryWriteResult` | `WriteError`, `Result<(), TryWriteError>` | A failure is the `Err` of a `Result`. |
| A `std::vector<std::string>` of column names | `&[&str]` | Names are borrowed: `&["l_orderkey"]`. |
| Any other `std::vector<T>` argument | Any `IntoIterator<Item = T>`; a slice where the call only reads the items (`Expression::call`, `Relation::choose`) | The snippets pass a `Vec` or an array. |
| A default argument | The argument, written out | Rust has no default arguments: `Relation::exchange_source(id, contract)` in C++ is `Relation::exchange_source(id, &contract, &WorkerSet::local())` in Rust. |
| `std::move(x).start()` | `x.start()` | A consuming method takes `self`. |

## The `SIRIUS_TRY` helper

The book defines this helper for C++ examples. It evaluates a fallible expression once,
returns the error on failure, and gives the unwrapped value a local name on success.

```cpp
#define SIRIUS_TRY(name, expr)                                                     \
  auto name##_result_ = (expr);                                                    \
  if (!name##_result_) return std::unexpected(std::move(name##_result_).error()); \
  auto name = std::move(name##_result_).value()
```

Use the macro as a statement in a function returning `std::expected`. It declares the named
variable in the surrounding scope, so an `if` or loop around it needs braces.

## Drawing plans

Plan trees show one plan's operations and their inputs. Diagrams show how plans connect through
their ports. For the full notation, see [Plan notation](reference/plan-notation.md).

### Text trees

A text tree starts with a [header](reference/plan-notation.md#header) that names the plan, then
lists its worker sets and, for a plan with ports, its ports. The book gives each example plan a
descriptive title. The body puts the root first and draws children below it. Here is Q1 (shipped
line revenue) from Part III, in one process with four GPUs:

```text
Plan "q1_shipped_revenue"
worker sets: set0[1], set1[4]
Output "result" on set0[1]
└─ Exchange x1 gather -> set0[1]
   └─ Project [l_orderkey, l_linenumber, revenue = l_extendedprice * (1 - l_discount)]
      └─ Filter l_shipdate <= 1998-09-02
         └─ Scan lineitem [l_orderkey, l_linenumber, l_extendedprice, l_discount, l_shipdate]
                          on set1[4]  shards=files_round_robin
```

Read it from the bottom up, the way rows flow: each worker of the four-worker set `set1[4]` scans,
filters and projects its share of the `lineitem` files, and `x1` gathers the rows onto the one
worker of `set0[1]`, on one of the same process's GPUs, where the output is read.

Worker sets have no names. The code makes them with `WorkerSet::create(1)` and
`WorkerSet::create(4)`, and `explain()` numbers them in the order they first appear, reading from
the root. Prose calls them by size: the one-worker set and the four-worker set. Code variables
are named by size or role, such as `one`, `four` or `gather_set`.

These marks carry most of the meaning:

| Mark | Meaning | Example |
|---|---|---|
| `├─`, `│`, `└─` | Tree rails, three columns per level. Join children: left, then right. | `└─ Filter ...` |
| `set<k>[n]` | Worker set number k of this printout, with n workers. | `set1[4]` |
| `set<k>#i` | Worker i of a set. | `set1#2` |
| `local[1]`, `local#0` | The default set, `WorkerSet::local()`, and its worker. | `on local[1]` |
| `on <set>` | Where a leaf or an `Output` runs. Other nodes run where their input runs. | `on set1[4]` |
| `x<k>` | An exchange id, inside the plan or on a port. | `Exchange x1 gather -> set0[1]` |
| `ports:` | A header line listing the plan's ports and their directions. | `ports: x2 in, f1 in` |
| `-> port` | A sink port: rows leave this plan on that edge. | `ExchangeSink x2 hash(o_orderkey) partitions=4 -> port` |
| `<- n senders` | A source port and the number of workers sending on its edge. | `ExchangeSource x2 hash(o_orderkey) partitions=0..3/4 <- 4 senders  on set1[4]` |
| `partition=p/P` | The partitions a source port receives, out of P. | `partition=2/4`, `partitions=0..3/4` |
| `senders=a..b/n`, `senders=k/n` | The sender positions of a sink port that shares its edge with other plans: a range or one position. | `senders=4..7/8`, `senders=2/4` |
| `~> f1` | This node produces the runtime value `f1`. | `RuntimeFilterBuild ... ~> f1` |
| `<~ f2` | This node consumes the runtime value `f2`. | `RuntimeFilterApply [l_orderkey] <~ f2` |
| `values:` | A header block listing derived runtime values and value ports. | `f2 = ValueExchange merge f1 -> set1[4]` |
| `-> (...)` | A schema, shown only when it matters. | `-> (l_returnflag string, ...)` |
| `type?` | A nullable field in a schema line. A required field has no mark. | `total_revenue sum_state<decimal(38,4)>?` |

Value ids carry a letter for their kind: `f` for filters, `s` for statistics, `b` for
boundaries, `d` for decisions and `a` for assignments. Expressions are infix with bare literals,
such as `l_shipdate <= 1998-09-02` or `c_mktsegment == "BUILDING"`.

A tree shows a plan as built, or *resolved*, with runtime decisions filled in; only the resolved
form labels its header, `Plan "q5_day_revenue" (resolved)`. A tree always shows one plan. Across
processes each process has its own plan, and the trees meet at ports.

### Mermaid diagrams

A Mermaid diagram normally draws one box per plan, labelled with its name and worker sets,
inside a subgraph for its process. The StarRocks diagram groups plans by fragment and gives
each fragment's plan count. Solid arrows are port edges, labelled with the edge id and
partitioning. Dotted arrows are value port edges, labelled with the value they carry. This is Q4
(urgent March revenue) across two processes: process B scans `orders` and sends the urgent orders
and a runtime filter built from them to process A, which applies the filter to its `lineitem` scan
and joins:

```mermaid
flowchart LR
  subgraph B["process B"]
    b1["q4_orders_side · set0[4]<br/>Scan orders → Filter → RuntimeFilterBuild"]
  end
  subgraph A["process A"]
    a1["q4_lineitem_side · set0[1], set1[4]<br/>Scan lineitem → RuntimeFilterApply<br/>Join → Project → Aggregate → Output"]
  end
  b1 -->|"x2 hash(o_orderkey) 4 partitions"| a1
  b1 -.->|"f1 bloom, 4 shares merged"| a1
```

## Naming

`Exchange` names a plan node, `Relation::exchange` the public builder method, and
`EXCHANGE_SINK` an engine operator. A worker such as `set1#2` is a logical execution slot
bound to one GPU of this process. A port is an exchange sink or source that connects a plan to
another execution. A partition is a subset of rows routed by an exchange. A shard is the part
of a scan assigned to a worker. [Glossary](reference/glossary.md)

## Keys are names, values are expressions

The builder API takes two kinds of arguments and never mixes them:

- **Keys are names.** Group keys, window keys, hash keys, join key pairs, runtime-filter keys and
  sort keys name plain columns of the input, as strings.
- **Values are expressions.** Predicates, projections, measure arguments and join residuals are
  scoped `Expression`s, built from `relation.column(...)` and literals.

To group, hash, join or sort on something computed, **project it first**, name it, and use the
name. This example sorts line items by discounted revenue, where `scan` is a scan of `lineitem`:

```cpp
SIRIUS_TRY(price, scan.column("l_extendedprice"));
SIRIUS_TRY(discount, scan.column("l_discount"));
SIRIUS_TRY(unit, Value::decimal("1", 15, 2));
SIRIUS_TRY(one_minus, Expression::literal(unit).sub(discount));
SIRIUS_TRY(revenue, price.mul(one_minus));
SIRIUS_TRY(columns, scan.pass_through({"l_orderkey", "l_linenumber"}));
columns.push_back(revenue.named("revenue"));
SIRIUS_TRY(projected, scan.project(std::move(columns)));
SIRIUS_TRY(sorted, projected.sort({SortKey::desc("revenue")}));
```

```rust
let price = scan.column("l_extendedprice")?;
let discount = scan.column("l_discount")?;
let unit = Value::decimal("1", 15, 2)?;
let one_minus = Expression::literal(unit).sub(&discount)?;
let revenue = price.mul(&one_minus)?;
let mut columns = scan.pass_through(&["l_orderkey", "l_linenumber"])?;
columns.push(revenue.named("revenue"));
let projected = scan.project(columns)?;
let sorted = projected.sort(vec![SortKey::desc("revenue")])?;
```

The plan computes `revenue` once, in the `Project`, and the sort refers to it by name:

```text
Sort [revenue desc]
└─ Project [l_orderkey, l_linenumber, revenue = l_extendedprice * (1 - l_discount)]
   └─ Scan lineitem ...  on local[1]  shards=files_round_robin
```

A downstream join can still use a hash distribution after a projection that passes its key
through unchanged. If the projection computes a different key, the validator needs a new
reason to believe the rows are partitioned on it.

## The C ABI underneath

Given a scan node and its Boolean predicate, the public C builder returns a new filter node
through an output parameter.

```c
#include <sirius-c/plan/plan.h>

#include <stdio.h>

void inspect_filter(const sirius_plan_node* scan, const sirius_expression* predicate) {
    sirius_plan_node* filtered = NULL;
    sirius_error* error = NULL;
    sirius_status status = sirius_plan_filter(scan, predicate, &filtered, &error);
    if (status == SIRIUS_SUCCESS) {
        printf("node kind %u\n", (unsigned)sirius_plan_node_get_kind(filtered));
    } else {
        fprintf(stderr, "filter failed (%u): %s\n", (unsigned)status,
                sirius_error_message(error));
    }
    sirius_error_destroy(error);
    sirius_plan_node_release(filtered);
}
```

Zero means success. A nonzero status is authoritative even if allocating a diagnostic failed.
The node retains the inputs it needs. The caller owns the returned reference and releases it
after use. The same retain/release pattern applies to expressions and plans.
[C plan header](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/include/sirius-c/plan/plan.h)

The engine context has a separate lifetime contract. Releasing the last engine owner and
reporting `runtime_unavailable` after a fatal device failure are part of the proposed
lifecycle. The published context header permits process termination on unrecoverable teardown.
[Current context contract](https://github.com/sirius-db/sirius/blob/ef7eb2951a370f4293784549bc05fc46c7cc64f6/include/sirius-c/context/context.h) · [Proposed contract](https://github.com/sirius-db/sirius/issues/2460)

### Proposed result handles

The C API represents the [started execution](part-1/06-prepare-and-execute.md#streaming-the-output)
with two independent owning handles. The following signatures sketch the ownership transfers.

```c
sirius_status sirius_prepared_plan_start(
    sirius_prepared_plan** prepared, sirius_execution** execution,
    sirius_output_readers** outputs, sirius_error** error);
sirius_status sirius_output_readers_take(
    sirius_output_readers* outputs, size_t index,
    sirius_batch_reader** reader, sirius_error** error);
sirius_status sirius_batch_reader_into_arrow_stream(
    sirius_batch_reader** reader, struct ArrowArrayStream* stream, sirius_error** error);
sirius_status sirius_execution_wait(
    sirius_execution** execution, sirius_execution_report** report, sirius_error** error);
```

A consuming call clears the caller's input pointer when it takes ownership. Allocate the
execution and reader handles before submitting work. Once submitted, the host always gets
both handles and execution failures reach it through `wait`. On success
`start` returns a collection even when its count is zero. Inspect the output name and logical
worker by index. Taking a reader leaves the metadata and indices stable. Taking it twice
fails. Releasing the collection closes only the readers still in it.

The host can read a taken reader directly or transfer it to an Arrow stream. After transfer
the consumer calls the stream's release callback. Exported schemas and arrays are released
independently. The execution remains available for cancellation and `wait`.

`wait` returns an opaque, immutable `sirius_execution_report` on success or early closure.
Accessors expose the outcome and indexed output records, including each output worker's row
count. The caller releases the report. Failure and cancellation use the status and error
channel. An Arrow end marker alone cannot establish that the execution succeeded.
