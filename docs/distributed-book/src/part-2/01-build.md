# Build

Before the first query, every machine needs the same build of Sirius at the same path, and the data
at the same path. This chapter lists what the machines need, then builds Sirius and the gateway
once.

## What you need

| What | Why |
|----|----|
| Linux, an NVIDIA GPU (Turing or newer), CUDA 13.x or 12.x, `io_uring` enabled, Git, Pixi 0.84.2 or newer | The machine requirements of Sirius itself ([`docs/README.md`](https://github.com/sirius-db/sirius/blob/main/docs/README.md)) |
| The same Sirius checkout at the same path on every machine | Every worker runs the same build, from source: the released extension (`INSTALL sirius`) has no distributed settings. A checkout on a shared file system is built once |
| The data at the same path on every machine, as Parquet, one folder per table | Every worker runs the same SQL, so `read_parquet('/data/...')` must resolve on each |
| A shared `$HOME` | Nodes and clients read the gateway's address, token and TLS fingerprint from `~/.sirius/gateways/<cluster>/gateway.conf`. Without it, pass `--gateway HOST:PORT --token-file FILE --fingerprint F` to `sirius-node` |
| Free TCP ports, open between the machines | The gateway listens on 9494. The worker on a node's i-th GPU listens on 9500 + i (Quack) and 27000 + i (exchange) |
| About 25 GB for the checkout | The tree with its Pixi environment and a build without the unit tests took 22 GB on a GB200 node. Pixi keeps its package cache under `$HOME` unless `PIXI_CACHE_DIR` moves it |

## Build Sirius and the gateway

```bash
export CHECKOUT=<where the checkout goes> DATA=<the dataset> OUT=<a new run folder>   # absolute paths
git clone --no-recurse-submodules https://github.com/sirius-db/sirius.git "$CHECKOUT"
cd "$CHECKOUT" && git submodule update --init --depth=1 --jobs 5 \
  duckdb substrait cucascade sirius-duckdb/duckdb sirius-duckdb/extension-ci-tools
pixi run build-distributed            # once: Sirius (which includes NIXL) and the gateway, without the unit tests
```

With the checkout on a node's RAM disk and a warm compiler cache, the build took 3 minutes on a
GB200 node (144 cores); a first build takes longer. On a cluster that Slurm schedules, run it as a
Slurm job, not on a login node.

Source: [`distributed-quickstart.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md), "Prerequisites"; [`docs/README.md`](https://github.com/sirius-db/sirius/blob/main/docs/README.md)
