# Where to read more

All in [`docs/super-sirius/`](https://github.com/sirius-db/sirius/tree/main/docs/super-sirius) on
`main`. Suggested order:

| Document | Read it for |
|----|----|
| 1\. [`distributed-quickstart.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md) | The three commands, every `sirius.distributed` key, recovery, Slurm, a benchmark run from start to checked numbers, the launch errors |
| 2\. [`distributed-gateway.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-gateway.md) | How the gateway routes, binds, numbers and restarts; the coordinator and the shared plan; its SQL functions and settings; its limits |
| 3\. [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md) | How a query runs across workers: layers, plan rewrite, filters, limits, tests, files |
| [`configuration.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/configuration.md) | Every engine key and setting, among them "Distributed Execution" |
| [`optimizations.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/optimizations.md) | The planner rewrites, such as the build side of large inner joins |
| [`architecture-overview.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/architecture-overview.md) | How Sirius works inside one process: component ownership, thread model, execution lifecycle |
| [`docs/README.md`](https://github.com/sirius-db/sirius/blob/main/docs/README.md) | Requirements, installing and building Sirius |
