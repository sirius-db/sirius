# Introduction

You have a query that is too slow on one GPU, or a table that does not fit in one, and several
machines with GPUs. Distributed Sirius (d-Sirius) runs that one SQL query on all of them: you start
a gateway, one worker per GPU and a client, and type plain SQL.

```bash
pixi run sirius-gateway   # on one machine; it needs no GPU
pixi run sirius-node      # on each GPU machine: one worker per GPU
pixi run sirius-client    # a DuckDB shell whose statements go to the gateway
```

Sirius is a GPU SQL engine that runs inside DuckDB as an extension. Distributed Sirius runs one SQL
query across several Sirius processes, one per GPU, on one machine or on several.

- **One endpoint.** You connect a DuckDB shell to a *gateway* and type plain SQL. The gateway sends each
  statement to every GPU process.
- **Same SQL everywhere.** Every process (a *worker*) plans and runs the same statement on its own
  share of each table. For a read, worker 0 decides the distributed plan for all. Worker 0 returns
  the result.
- **Rows move between GPUs.** Where a join, a group-by or a sort needs rows from other workers, the
  plan has an *exchange*. It moves batches GPU to GPU, over NVLink where the hardware has it.

> **Experimental.** Distributed execution is experimental: its settings can change or go away between
> releases. Through the gateway, CPU fallback is off, so a query Sirius cannot run on the GPU fails
> instead of running on the CPU. It needs a build from source: the released extension cannot be a
> worker.

## Where to start

- To learn how one query runs on many GPUs, read Part I from
  [The gateway and the workers](part-1/01-gateway-and-workers.md).
- To start a cluster now, go to [Build](part-2/01-build.md) and then
  [Start a cluster](part-2/02-start-a-cluster.md).
- To look up a word, open the [Glossary](reference/glossary.md). To see what is not supported, open
  [Limits](reference/limits.md).
- One machine with several GPUs does not need any of this for everyday use: `pixi run duckdb` uses
  every visible GPU in one process. The gateway is for several machines.

## What this guide is

This guide describes what runs on `main` today. It summarizes the documents in
[`docs/super-sirius/`](https://github.com/sirius-db/sirius/tree/main/docs/super-sirius) and was
checked against the code at commit `c422147f6` (21 December 2026). Each chapter of Parts I and II ends with
the document it summarizes, which has every key and every detail;
[Where to read more](reference/further-reading.md) lists them. The documents report runs with 4, 8
and 16 workers (one, two and four GB200 nodes with 4 GPUs each).
