# What to expect

How fast is it? These are the figures the documents on `main` report and one run made for this
guide, each with what it was measured on. All are on GB200 nodes, with 4 workers each unless the
row says otherwise; lower is faster.

| Query set | Workers | Seconds | Notes |
|----|----|----|----|
| TPC-H, SF3000, warm run | 8 workers | 68.6 | Each worker on its own CPUs (`node.cpus: auto`). 85.5 s with shared CPUs (`all`) |
| TPC-H, SF3000, warm run | 2 nodes · 8 GPUs | 73.0, 73.7 | NVLink fabric off: direct writes over RDMA, and lanes |
| TPC-H Q12, SF1000, warm | 1 node · 1, 2, 4 GPUs | 2.0 · 1.5 · 0.85 | Measured for this guide at `c422147f6` with the quick start's config and `scripts/distributed_run_sql.sh`, the launcher without a gateway, whose workers share the host's CPUs: two rounds of three runs each. The first run took 3.2 to 3.8 s, 2.2 to 2.5 s and 2.1 to 2.3 s. `lineitem` is 60 files with about 1 million rows per row group, on a shared file system |

Larger scales were measured only on the experimental branch (commit `d9d973a`, November 2026),
before this work moved to `main`. Each figure is the sum of the 22 TPC-H query times in seconds,
with io_uring scans. They were not measured again on `main`, whose planner and scheduler have
changed since: read them as an order of magnitude.

| Scale | 1 node · 4 GPUs | 2 nodes · 8 GPUs | 4 nodes · 16 GPUs |
|----|----|----|----|
| SF10000 (nominal 10 TB) | 237.1 | 128.0 | 72.2 |
| SF30000 (nominal 30 TB) | 720.4 | 384.7 | 208.7 |
| SF100000 (nominal 100 TB) | 3,263.0 | 1,508.9 | 725.8 |

- **How the totals are taken:** SF10000 and SF30000 run each query twice and take the faster run.
  SF100000 runs each query once.
- **SF100000 on one node:** Q9 and Q13 do not fit in memory and spill to disk, so that run has spill
  compression on.
- **SF100000, four nodes:** in the single pass one node's storage reads stopped for about two
  minutes during Q5, and the pass took 849.7 s. Q5 run again alone on the same nodes took 48.2 s,
  which gives the 725.8 s in the table.

> **More GPUs do not help a query that waits for storage.** `distributed-sirius.md` reports an
> earlier run of Q12 at SF1000 that took 6.38 s warm on four GB200 GPUs and 6.4 s on one: it was
> bound by the `lineitem` scan, which every worker read from the same shared storage. On the copy of
> the data used for this guide the same query went from 2.0 s on one worker to 0.85 s on four.
> Measure the storage ceiling first, and report the storage and the row-group layout with every
> number.

Source: [`distributed-gateway.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-gateway.md), "Workers"; [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md), "NIXL fabric" and "Running TPC-H Q12 on 4 GPUs"; the reference runs of the experimental branch
