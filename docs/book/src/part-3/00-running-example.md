# The running example

The examples use four tables from TPC-H. Each plan has four workers for the main computation
and one for results, all in one process with four GPUs. Where it teaches something new, a chapter
also runs its query across two processes, with one plan or more per process, connected through
ports. The query numbers belong to this book.

## The tables

The data is a subset of the TPC-H schema: four tables, all columns `required` (no nulls).

| Table | Columns |
|---|---|
| `nation` | `n_nationkey int32`, `n_name string`, `n_regionkey int32` |
| `customer` | `c_custkey int64`, `c_name string`, `c_nationkey int32`, `c_mktsegment string`, `c_acctbal decimal(15,2)` |
| `orders` | `o_orderkey int64`, `o_custkey int64`, `o_orderstatus string`, `o_totalprice decimal(15,2)`, `o_orderdate date32`, `o_orderpriority string`, `o_shippriority int32` |
| `lineitem` | `l_orderkey int64`, `l_partkey int64`, `l_suppkey int64`, `l_linenumber int32`, `l_quantity decimal(15,2)`, `l_extendedprice decimal(15,2)`, `l_discount decimal(15,2)`, `l_tax decimal(15,2)`, `l_returnflag string`, `l_linestatus string`, `l_shipdate date32` |

The tables live in Parquet files:

| Table | Files | Count |
|---|---|---|
| `nation` | `data/nation.parquet` | 1 |
| `customer` | `data/customer/part-000.parquet` ... `part-015.parquet` | 16 |
| `orders` | `data/orders/part-000.parquet` ... `part-063.parquet` | 64 |
| `lineitem` | `data/lineitem/part-000.parquet` ... `part-255.parquet` | 256 |

File order matters: a scan with `shards=files_round_robin` gives file `i` of its list to worker
`i mod n` (see [Shard kinds](../part-2/02-workers-and-scans.md#shard-kinds)). The plan computes
the assignment from the file list and the set size alone, so `explain()` can print it. Across
processes, the host decides which files each process's plan lists.

The paths are relative to keep the examples short. A relative path resolves against the working
directory of the preparing process, and a process resolves only the files in its own plan. A real
deployment uses absolute URIs
([Declaring a table](../part-1/05-relations-and-plans.md#declaring-a-table)).

## Schemas in code

Each `TableSource` carries an explicit schema, built as in
[Fields and schemas](../part-1/04-schemas-and-expressions.md#fields-and-schemas). This is the
widest one. `nation_schema()`, `customer_schema()` and `orders_schema()` follow the same pattern.

```cpp
#include <sirius/sirius.hpp>
using namespace sirius;

Result<Schema> lineitem_schema() {
  SIRIUS_TRY(money, DataType::decimal(15, 2));
  return Schema::create({
      Field::required("l_orderkey", DataType::int64()),
      Field::required("l_partkey", DataType::int64()),
      Field::required("l_suppkey", DataType::int64()),
      Field::required("l_linenumber", DataType::int32()),
      Field::required("l_quantity", money),
      Field::required("l_extendedprice", money),
      Field::required("l_discount", money),
      Field::required("l_tax", money),
      Field::required("l_returnflag", DataType::string()),
      Field::required("l_linestatus", DataType::string()),
      Field::required("l_shipdate", DataType::date32()),
  });
}
```
```rust
use sirius::prelude::*;

fn lineitem_schema() -> Result<Schema, PlanError> {
    let money = DataType::decimal(15, 2)?;
    Schema::try_new(vec![
        Field::required("l_orderkey", DataType::int64()),
        Field::required("l_partkey", DataType::int64()),
        Field::required("l_suppkey", DataType::int64()),
        Field::required("l_linenumber", DataType::int32()),
        Field::required("l_quantity", money.clone()),
        Field::required("l_extendedprice", money.clone()),
        Field::required("l_discount", money.clone()),
        Field::required("l_tax", money),
        Field::required("l_returnflag", DataType::string()),
        Field::required("l_linestatus", DataType::string()),
        Field::required("l_shipdate", DataType::date32()),
    ])
}
```

## Table sources

The examples use two helpers to list files in a fixed order. `parquet_files` lists a run of
files, and `parquet_table` lists all of a table's files.

```cpp
// Book helper: data/<name>/part-<first>.parquet ... part-<first + count - 1>.parquet, in order.
Result<TableSource> parquet_files(const std::string& name, int first, int count,
                                  const Schema& schema) {
  std::vector<DataFile> files;
  for (int i = first; i < first + count; ++i)
    files.push_back(std::format("data/{}/part-{:03}.parquet", name, i));
  return TableSource::parquet(name, std::move(files), schema);
}

// Book helper: data/<name>/part-000.parquet, part-001.parquet, ... in this order.
Result<TableSource> parquet_table(const std::string& name, int file_count,
                                  const Schema& schema) {
  return parquet_files(name, 0, file_count, schema);
}
```
```rust
// Book helper: data/<name>/part-<first>.parquet ... part-<first + count - 1>.parquet, in order.
fn parquet_files(name: &str, first: usize, count: usize,
                 schema: &Schema) -> Result<TableSource, PlanError> {
    let files = (first..first + count).map(|i| format!("data/{name}/part-{i:03}.parquet"));
    TableSource::parquet(name, files, schema)
}

// Book helper: data/<name>/part-000.parquet, part-001.parquet, ... in this order.
fn parquet_table(name: &str, file_count: usize,
                 schema: &Schema) -> Result<TableSource, PlanError> {
    parquet_files(name, 0, file_count, schema)
}
```

One `Example` value bundles the two worker sets and the four table sources. Q1 to Q3 take the
`Example` and write `ex.four`, `ex.lineitem` and so on. Later chapters pass the sets and sources
as separate arguments.

```cpp
struct Example {
  WorkerSet one, four;
  TableSource nation, customer, orders, lineitem;
};

Result<Example> running_example() {
  SIRIUS_TRY(one, WorkerSet::create(1));
  SIRIUS_TRY(four, WorkerSet::create(4));
  SIRIUS_TRY(nation_fields, nation_schema());
  SIRIUS_TRY(customer_fields, customer_schema());
  SIRIUS_TRY(orders_fields, orders_schema());
  SIRIUS_TRY(lineitem_fields, lineitem_schema());

  SIRIUS_TRY(nation, TableSource::parquet("nation", {"data/nation.parquet"}, nation_fields));
  SIRIUS_TRY(customer, parquet_table("customer", 16, customer_fields));
  SIRIUS_TRY(orders, parquet_table("orders", 64, orders_fields));
  SIRIUS_TRY(lineitem, parquet_table("lineitem", 256, lineitem_fields));
  return Example{one, four, nation, customer, orders, lineitem};
}
```
```rust
pub struct Example {
    pub one: WorkerSet,
    pub four: WorkerSet,
    pub nation: TableSource,
    pub customer: TableSource,
    pub orders: TableSource,
    pub lineitem: TableSource,
}

fn running_example() -> Result<Example, PlanError> {
    let one = WorkerSet::try_new(1)?;
    let four = WorkerSet::try_new(4)?;
    let nation_fields = nation_schema()?;
    let customer_fields = customer_schema()?;
    let orders_fields = orders_schema()?;
    let lineitem_fields = lineitem_schema()?;

    let nation = TableSource::parquet("nation", ["data/nation.parquet"], &nation_fields)?;
    let customer = parquet_table("customer", 16, &customer_fields)?;
    let orders = parquet_table("orders", 64, &orders_fields)?;
    let lineitem = parquet_table("lineitem", 256, &lineitem_fields)?;
    Ok(Example { one, four, nation, customer, orders, lineitem })
}
```

In the proposed API, building and printing these plans needs only the file lists and schemas.

## Two worker sets

The example uses two worker sets (see
[Workers and worker sets](../part-2/02-workers-and-scans.md#workers-and-worker-sets)):

- **The four-worker set**, `ex.four`. The large scans, the joins and most of the aggregation run
  here.
- **The one-worker set**, `ex.one`. Results arrive here, and so do the steps that need every row in
  one place: a global top-N, an ungrouped final aggregate, a merge of sorted runs.

Sets have no names. Each call to `WorkerSet::create` makes a distinct set, and `explain()` numbers
the sets of a plan in the order they first appear, reading from the root. In most plans of Part III
the `Output` is on the one-worker set, so it prints as `set0[1]`, with the worker `set0#0`, and the
four-worker set prints as `set1[4]`, with the workers `set1#0` to `set1#3`. A plan whose output
stays on the four workers prints that set as `set0[4]`.

The one worker coordinates nothing and has no special role: it is the worker the plan sends those
rows to. A worker set names no GPU. `Bindings::local()` places its workers on this context's GPUs
at `prepare`.

## One process, or two

**One process with four GPUs** is the main case. `Bindings::local()` places each set round-robin
over this context's GPUs, starting at GPU 0. For Q1 from the next chapter, the placement reads:

```text
Plan "q1_shipped_revenue"
worker sets: set0[1], set1[4]
...
binding:
  set0#0 -> gpu0
  set1#0 -> gpu0
  set1#1 -> gpu1
  set1#2 -> gpu2
  set1#3 -> gpu3
```

`set0#0` shares GPU 0 with `set1#0`. They remain two workers, and rows between them are a hand-off
on the same device. Between two GPUs, rows move by a peer copy.

**Two processes, A and B, with two GPUs each** run the same query as several plans, one or more
per process. A plan runs in one process, so the host writes each process's plans, and their
exchanges to the other process become ports
([Ports and bindings](../part-2/04-ports-and-bindings.md#ports)). In the examples each process
reads half of each partitioned table, and the four workers of the main computation become two per
process. The host decides that split. One `HalfExample` value per process holds it:

```cpp
struct HalfExample {
  WorkerSet one, two;
  TableSource nation, customer, orders, lineitem;
};

// Process 0 is A, process 1 is B. Each reads half of the files of the partitioned tables.
Result<HalfExample> half_example(int process) {
  SIRIUS_TRY(one, WorkerSet::create(1));
  SIRIUS_TRY(two, WorkerSet::create(2));
  SIRIUS_TRY(nation_fields, nation_schema());
  SIRIUS_TRY(customer_fields, customer_schema());
  SIRIUS_TRY(orders_fields, orders_schema());
  SIRIUS_TRY(lineitem_fields, lineitem_schema());

  SIRIUS_TRY(nation, TableSource::parquet("nation", {"data/nation.parquet"}, nation_fields));
  SIRIUS_TRY(customer, parquet_files("customer", 8 * process, 8, customer_fields));
  SIRIUS_TRY(orders, parquet_files("orders", 32 * process, 32, orders_fields));
  SIRIUS_TRY(lineitem, parquet_files("lineitem", 128 * process, 128, lineitem_fields));
  return HalfExample{one, two, nation, customer, orders, lineitem};
}
```
```rust
pub struct HalfExample {
    pub one: WorkerSet,
    pub two: WorkerSet,
    pub nation: TableSource,
    pub customer: TableSource,
    pub orders: TableSource,
    pub lineitem: TableSource,
}

// Process 0 is A, process 1 is B. Each reads half of the files of the partitioned tables.
fn half_example(process: usize) -> Result<HalfExample, PlanError> {
    let one = WorkerSet::try_new(1)?;
    let two = WorkerSet::try_new(2)?;
    let nation_fields = nation_schema()?;
    let customer_fields = customer_schema()?;
    let orders_fields = orders_schema()?;
    let lineitem_fields = lineitem_schema()?;

    let nation = TableSource::parquet("nation", ["data/nation.parquet"], &nation_fields)?;
    let customer = parquet_files("customer", 8 * process, 8, &customer_fields)?;
    let orders = parquet_files("orders", 32 * process, 32, &orders_fields)?;
    let lineitem = parquet_files("lineitem", 128 * process, 128, &lineitem_fields)?;
    Ok(HalfExample { one, two, nation, customer, orders, lineitem })
}
```

Q1 across two processes has three plans. Each process scans its 128 `lineitem` files and sends
its rows on the gather port `x1`. Process A also runs the plan that receives them and holds the
`Output`:

```mermaid
flowchart LR
  subgraph A["process A · gpu0, gpu1"]
    a1["q1_scan_side · set0[2]<br/>Scan lineitem 0-127 → Filter → Project"]
    a2["q1_result_side · set0[1]<br/>Output result"]
  end
  subgraph B["process B · gpu0, gpu1"]
    b1["q1_scan_side · set0[2]<br/>Scan lineitem 128-255 → Filter → Project"]
  end
  a1 -->|"x1 gather"| a2
  b1 -->|"x1 gather"| a2
```

Every plan is prepared in its own process with `Bindings::local()`. Bindings never name another
process. The host gives every plan of the query the same execution id and connects each port by
its edge id. The exact API for that is open
([Connecting plans](../part-2/04-ports-and-bindings.md#connecting-plans)). As a sketch:

```cpp
// execution_id: the host's id for this run of Q1; x1_peers: the host's addresses for edge x1
auto options = PrepareOptions::defaults()
                   .with_execution(execution_id)          // sketch
                   .with_port(x1, std::move(x1_peers));   // sketch
SIRIUS_TRY(prepared, context.prepare_with(plan, Bindings::local(), std::move(options)));
```
```rust
// execution_id: the host's id for this run of Q1; x1_peers: the host's addresses for edge x1
let options = PrepareOptions::default()
    .with_execution(execution_id) // sketch
    .with_port(x1, x1_peers);     // sketch
let prepared = context.prepare_with(&plan, Bindings::local(), options)?;
```

At first contact the participants compare the schema, mode, partitioning, sender count and
ordered receiver list. They check the sender and partition claims together. A mismatch gives
`binding_mismatch` before a row crosses. A hash port's contract fixes the hash scheme and the
partition count, so both ends agree on which keys go where.

The bindings choose a GPU for each worker and change nothing else in the plan (rule 4,
[Bindings: where, never what](../part-2/04-ports-and-bindings.md#bindings-where-never-what)). Each
process runs its own plans, and each plan has its own fingerprint. One process or two, the query
returns the same rows. Arrival order, filter timing and the rows selected by an unordered limit
can vary between runs.

To run a plan, the host creates a `Context`
([The context](../part-1/03-context-and-session.md)), calls
`context.prepare(plan, Bindings::local())`, or `context.prepare_with(plan, bindings, options)` to
pass `PrepareOptions`, then `collect()` or `start()`
([Prepare and execute](../part-1/06-prepare-and-execute.md)).

## The queries

| Query | The question, in short | What it teaches | Chapter |
|---|---|---|---|
| Q1 (shipped line revenue) | Revenue of every line item shipped by a cutoff date | Shards, gather, partitioned output, filter pushdown, a gather port | [Scan, filter and project](01-scan-filter-project.md) |
| Q2 (pricing summary), Q2b, Q2r, Q3d | Totals per return flag and line status; one grand total; the same with subtotals; distinct customers per priority | Two-phase aggregation, state types, identity rows, grouping sets | [Aggregation](02-aggregation.md) |
| Q3 (BUILDING customers per nation) | Customer count and balance per nation for one segment | Broadcast exchange, broadcast_build joins, a broadcast port | [Broadcast join](03-broadcast-join.md) |
| Q4 (urgent March revenue) | Revenue per urgent order placed in March 1995 | Co-partitioned joins, runtime filters merged across workers | [Partitioned join and runtime filters](04-partitioned-join-and-runtime-filters.md) |
| Q5 (one day's revenue) | Revenue per order for one day, size unknown in advance | `Observe`, `Decide` and decided exchanges | [Adaptive join](05-adaptive-join.md) |
| Q6a, Q6b, Q6c (ordering) | Top 10 orders, all orders sorted, any 100 orders | TopN, also per key, range exchange with Boundaries, Limit and close | [Sort, top-N and limit](06-sort-top-n-and-limit.md) |
| Q7 (shipping priority) | Top 10 orders by revenue for one segment and date window | Broadcast, co-partitioned join, runtime filters and top-N in one plan, then as plans in two processes | [A three-table query](07-a-three-table-query.md) |
