# What is on main

The experimental branch is no longer where this work lives. These pull requests brought it to
`main`, grouped by theme. What an open pull request adds is not described in this guide.

| Theme | Pull requests | What it adds | Where |
|----|----|----|----|
| **Distributed execution** | [#2337](https://github.com/sirius-db/sirius/pull/2337) | The wire format for batches, the credit-based transport and the NIXL fabric; `distribute_plan()` and the two exchange operators; the all-gather collective, the distributed sort and the Bloom merge | `src/exchange/`, `src/planner/distributed_plan.*`, `src/op/distributed/` |
| **Gateway** | [#2622](https://github.com/sirius-db/sirius/pull/2622) | One Quack endpoint driving every worker: the fail-stop state, the cancel ladder, self-registering workers, the DDL log kept across restarts; the launchers, the Slurm script and the reader of `sirius.distributed` | `gateway/`, `scripts/`, `pixi.toml` |
| **Exchange between hosts** | [#2623](https://github.com/sirius-db/sirius/pull/2623) | NVLink between nodes through fabric memory, TCP lanes, the choice of path per peer | `src/exchange/fabric_memory.*`, `path_choice.*`, `nixl_fabric.*` |
| **Coordinator and shared plan** | [#2862](https://github.com/sirius-db/sirius/pull/2862) | A statement's life in the gateway: the bind on its own copy of the catalog, the passed-on result, the retry of a read, health calls, the cancel by query number; one plan per read, described by worker 0 and built by every worker | `gateway/src/coordinator.cpp`, `shadow_catalog.cpp`, `src/exchange/worker_control.*` |
| **Distributed sort** | [#2781](https://github.com/sirius-db/sirius/pull/2781), [#2899](https://github.com/sirius-db/sirius/pull/2899), [#2904](https://github.com/sirius-db/sirius/pull/2904), [#2928](https://github.com/sirius-db/sirius/pull/2928), [#2964](https://github.com/sirius-db/sirius/pull/2964), [#2975](https://github.com/sirius-db/sirius/pull/2975) | No GPU worker thread held while samples gather; the merge's order kept through the final gather; rows equal to a boundary split between workers; waiting batches of an ordered gather can spill; merge partitions sized for the rows a worker receives | `src/op/distributed/sample_all_gather_boundaries.*`, `sort_range_sizing.hpp` |
| **Joins and planner** | [#2778](https://github.com/sirius-db/sirius/pull/2778), [#2978](https://github.com/sirius-db/sirius/pull/2978), [#2979](https://github.com/sirius-db/sirius/pull/2979), [#2980](https://github.com/sirius-db/sirius/pull/2980), [#2973](https://github.com/sirius-db/sirius/pull/2973) | A right semi join's kept side sized per worker; narrowing expressions computed below inner joins; `RIGHT` joins streamed; partitioning in groups of input batches, and partial aggregates sent while scans run; large inner joins built on the filtered side; an opt-in late lookup join | `src/planner/`, `src/transparent/`, `src/op/partition/` |
| **Scheduler** | [#2772](https://github.com/sirius-db/sirius/pull/2772) | The best-ranked task runs first, pinned or not; an opt-in ranking that runs pipelines closer to the result first | `src/creator/`, `src/pipeline/task_scheduler.*` |
| **Spill** | [#3035](https://github.com/sirius-db/sirius/pull/3035) | One `[spill_io]` log line per query with what spilling stored and read back | `src/data/spill_io_stats.*` |
| **Tests and documents** |  | The unit tests under `test/cpp/exchange/`, 9 gateway test files on CPU workers and 5 on GPU workers, and the three documents this guide summarizes | `test/cpp/exchange/`, `gateway/test/sql/`, `docs/super-sirius/` |

Three switches a newcomer will see in configs and commands:

| Switch | Default | What |
|----|----|----|
| `operator_params.enable_narrowing_expression_pushdown` | true | Computes a projection's expression below the inner join (TPC-H Q9) |
| `operator_params.enable_late_dimension_join` | false | Experimental: joins a small unfiltered lookup table after the aggregation instead of below the joins (TPC-H Q9's `nation`) |
| `SIRIUS_PRIORITY_DOWNSTREAM_FIRST=1` (environment) | unset | Runs pipelines closer to the result first, so what the scans produced is consumed before more is read |

## Where the documents and the code differ

Checked against the code at `c422147f6`: the documents agree with it on every port, default, setting
name and script that this guide names. Five things a newcomer could trip on:

- **`exchange.mnnvl: off` gives plain rings,** not fabric memory. The settings tables of
  `distributed-gateway.md` and `configuration.md` read otherwise.
- **The path line does not show what UCX did.** A missing `cuda_ipc` on the NVLink path shows as a
  warning about a slow write, not in the path line.
- **Q12's times in `distributed-sirius.md` are from an earlier run** on another copy of the data:
  6.38 s warm on four GPUs, against 0.85 s in [What to expect](../part-2/06-what-to-expect.md).
- **`docs/README.md` still says the gateway plans nothing.** Since [#2862](https://github.com/sirius-db/sirius/pull/2862) it binds statements and
  has worker 0 decide a read's plan.
- **One script carries one cluster's name:** `scripts/distributed_test_nixl_pairs.sh` defaults to a
  Slurm partition called `nvidia-part`. Set `PARTITION` to your own.

Source: the commit history of `main`, 16 November to 21 December 2026
