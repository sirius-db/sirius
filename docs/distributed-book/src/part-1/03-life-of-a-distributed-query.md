# Life of a distributed query

Take TPC-H Q12 on four workers: a join of `orders` and `lineitem`, a group-by on `l_shipmode` and an
`ORDER BY`. No worker holds all of either table. Where do rows cross between workers, and who
decides that?

Each worker first builds the ordinary single-GPU plan. A rewrite step, `distribute_plan()`, then
walks that plan and inserts an exchange where the single-GPU plan already partitions its data. A
distributed plan holds the single-process operators plus the two exchange operators, and nothing
else. Through the gateway, worker 0 makes the rewrite's decisions for a read and every worker builds
them (the shared plan); otherwise each worker decides alone.

```mermaid
flowchart TB
    S["Scan own share: lineitem, orders"] -->|"exchange: hash by order key"| J["Join and group-by: partial groups"]
    J -->|"exchange: hash by l_shipmode"| M["Merge groups, then sort sample"]
    M -->|"exchange: range, same boundaries on every worker"| O["Sort its own key range"]
    O -->|"exchange: gather to worker 0"| R["Result on worker 0"]
```

*TPC-H Q12 on any number of workers. A box is work each worker does on its own GPU; an arrow is an exchange step, where rows move between workers (the join's is one exchange for each side). Each exchange is an `EXCHANGE_SINK` that ends the producer's pipeline and an `EXCHANGE_SOURCE` that starts the consumer's. The filter the join sends back to the `orders` scan is in [Filters across workers](05-filters-across-workers.md).*

## The four exchange modes

| Mode | Where each row goes | Used for |
|----|----|----|
| `hash` | To the worker chosen by a hash of the key columns | Joins (both sides by join key), grouped aggregation (by group key) |
| `broadcast` | To every worker | A small join build side; nested-loop joins. The probe side stays where it is |
| `range` | To the worker that owns the key's range | A global `ORDER BY`: every worker derives the same boundaries from a shared sample |
| `gather` | To one worker (worker 0) | Ungrouped aggregates, top-N, and the final result |

## Where the rewrite puts each exchange

| Plan shape | Exchange |
|----|----|
| Hash join; the fused count over an outer join (`DENSE_COUNT_JOIN`) | `hash` on the join keys, below each side's partition step |
| Hash join with a small build side | `broadcast` of the build side. "Small" is an estimated size of at most 1 GiB and at most the probe side's divided by (workers − 1), for join types that emit build rows only with a probe match |
| Nested-loop join | `broadcast` of the build side |
| Grouped aggregation (partial, then merge) | `hash` on the group keys, between the partial and the merge. With `COUNT(DISTINCT)`, below the partial instead |
| Ungrouped aggregate; top-N | `gather` to worker 0 between the partial and the merge |
| Sort (`ORDER BY`) | `range` between the sample and the partitioned sort |
| The result | `gather` to worker 0, in worker order after a distributed sort |

Scans, filters, projections and dynamic filters stay on the worker where their input is.

## Who reads what

```mermaid
flowchart TB
    subgraph T["The table's Parquet files, laid end to end"]
        direction LR
        F1["file 1"] --- F2["file 2"] --- F3["file 3"]
    end
    T --> A["worker 0<br/>first quarter of the bytes"]
    T --> B["worker 1<br/>second quarter"]
    T --> D["worker 2<br/>third quarter"]
    T --> E["worker 3<br/>last quarter"]
```

*Three files and four workers: equal byte spans, one per worker. The cuts do not have to fall on file boundaries, and a worker reads the row groups that start inside its span.*

- **Local Parquet files** of a table are laid end to end and cut into equal byte spans, one per
  worker. A worker reads the row groups whose start falls in its span, so every row group is read
  exactly once and a one-file table still splits. A table of one row group lands on one worker.
- **Remote files** (S3) are not split by bytes: file `i` goes whole to worker `i mod workers`, so a
  remote table needs at least as many files as workers.
- Every worker binds every file, so DuckDB plans every worker from the same statistics.
- **Every worker must see the same files** at the same path, as copies or on a shared file system.
  The workers compare their lists (path, count, order, size) when they plan; if one differs, the
  query returns an error and never runs on one worker's list alone.
- Only Parquet tables read through `read_parquet`'s file list are split. A DuckDB table is refused.

## Two safety checks

- **Description check.** Before running, every worker shares a hash of the description of its plan
  (the operator tree, the exchanges, the join decisions, the sort sample sizes, each scan's files
  and shares) with every other worker. If any differs, every worker fails the query, and no row
  moves before every worker has built its plan.
- **Refusal rather than a wrong answer.** A plan shape the rewrite does not know is refused with a
  "not implemented" error, because running such an operator on each worker's share would return a
  wrong answer. The list is in [Limits](../reference/limits.md).

Source: [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md), "How a query runs" and "The plan rewrite"; [`distributed-gateway.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-gateway.md), "Shared plan"
