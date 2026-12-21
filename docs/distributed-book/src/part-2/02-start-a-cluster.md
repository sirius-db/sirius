# Start a cluster

You have the build. A cluster is one gateway, one worker per GPU and at least one client. Pick the
case that fits your machines.

## One machine

The gateway starts the workers itself, worker i on GPU i.

```bash
pixi run sirius-gateway 4      # 4 workers; clients on port 9494
pixi run sirius-client         # in another shell
```

Workers that the gateway starts itself get neither CPUs of their own nor unbound threads. On a host
with 64 CPUs or more, use the commands for several machines on that one host.

## Several machines

The gateway starts no worker. Each GPU machine runs a node, which starts one worker per GPU and
registers it with the gateway.

```bash
pixi run sirius-gateway                        # on one machine; it needs no GPU
pixi run sirius-node --check --data /data/tpch # on each GPU machine: build, GPUs, gateway, data
pixi run sirius-node                           # on each GPU machine: one worker per GPU
pixi run sirius-client                         # on any machine with the build and the shared $HOME
```

`--check` prints one `ok` or `FAIL` line per check and ends with `node ready for gateway <cluster>`.

## Slurm

```bash
sbatch -N2 scripts/sirius_slurm.sbatch         # from the checkout: a gateway and 4 workers per node
SIRIUS_CLUSTER=<job id> pixi run sirius-client
```

The gateway is named after the job id and serves until the job ends. `--ntasks-per-node=2` uses 2
GPUs per node.

> **On a node that Slurm schedules, use Slurm for everything.** Start processes with `sbatch` or
> `srun`, never over `ssh`. A process started outside Slurm there can get the node drained.

## No gateway, one host, for development

```bash
pixi run scripts/distributed_run_sql.sh 4 /tmp/q12.sql
```

It runs a SQL file on 4 local GPUs, worker i on GPU i, and prints worker 0's output. A file for
TPC-H Q12 is in [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md), "Running TPC-H Q12 on 4 GPUs".

Source: [`distributed-quickstart.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md), "Run" and "Slurm"; [`distributed-gateway.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-gateway.md), "Quick path"; [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md), "Running TPC-H Q12 on 4 GPUs"
