# Key-range splits on a Slurm cluster

Measures `distributed_key_range_splits` (off vs on) on every TPC-H query: cold and warm seconds,
the GB each query sends between workers, and whether the two arms answer the same. One Slurm job
is one run, both arms on the same workers.

## 1. Get the code

The branch is not pushed. Copy the two bundles (`sirius-key-range.bundle`,
`cucascade-batch-properties.bundle`) to the cluster, then, on a login node:

```bash
B=<directory holding the bundles>
git clone https://github.com/sirius-db/sirius.git sirius-key-range && cd sirius-key-range
git checkout 803f4e19b                     # the branch's base on main
git submodule update --init --depth=1 --jobs 5 duckdb substrait cucascade sirius-duckdb/duckdb sirius-duckdb/extension-ci-tools
git -C cucascade fetch "$B/cucascade-batch-properties.bundle" proto/batch-properties
git fetch "$B/sirius-key-range.bundle" proto/ordering-metadata:proto/ordering-metadata
git checkout proto/ordering-metadata
git submodule update cucascade             # cucascade 019317e, from the bundle
git log --oneline -1; git -C cucascade log --oneline -1
pixi run build-distributed                 # on a node with the cluster's GPU type, or with the same CUDA arch
```

Build on a compute node, for example
`srun -N1 --gpus=1 --exclusive pixi run build-distributed`, if the login node has no GPU or another
architecture.

## 2. Check the data

Splits only apply to columns whose Parquet row groups, sorted by their minimum, do not overlap.
TPC-H data written in key order (dbgen, then split into files) qualifies; data re-sorted on another
column does not, and then the "on" arm plans like "off".

```bash
pixi run python prototype/cluster/check_clustered.py <DATA>
```

`lineitem.l_orderkey` and `orders.o_orderkey` must say `clustered`; they carry most of the gain.

## 3. Run

```bash
DATA=<tpch parquet dir> SF=<scale factor> OUT=$PWD/runs/kr-$(date +%m%d-%H%M) \
  sbatch -N4 --ntasks-per-node=4 prototype/cluster/key_range.sbatch
```

`--ntasks-per-node` is the GPUs used per node; the job starts one worker per task. Start with a
small run to see that it works, e.g. `-N1 --ntasks-per-node=2` and `QUERIES="3 4 12 18 21"`, then
the full one. Other knobs: `CONFIG=<sirius.yaml>` (default: the quick start's GB200 config, written
to `$OUT/config.yaml`; adjust `host.capacity_bytes` to about 0.6 x RAM / workers per node),
`LINK=<GB/s per worker>` for the transfer estimate (default 65). Drop `--exclusive` from the
script's header if the partition refuses it.

The job ends by itself. Everything is in `$OUT`:

| File | What |
|---|---|
| `summary.md` | The table to send back |
| `env.txt` | Commit, nodes, GPU |
| `clustered.txt` | The data check |
| `client.txt` | Every answer and `Run Time` |
| `log/<host>-<port>/` | Each worker's Sirius log: `exchange: query K ... sent ... GB`, and with splits on `distributed scan: ... split on key range` and `distributed plan: query K ...` |
| `gateway.out`, `nodes.out` | Launch output, for when it fails |

Please send back `summary.md`, `env.txt`, `clustered.txt` and `config.yaml`; the logs too
(`tar czf $OUT.tgz -C $OUT log`) if something looks off.

## Reading the summary

- **GB sent**: bytes the workers sent to other workers (a worker's rows for itself are not
  counted) in the warm run, summed over workers. "Busiest worker" is the largest of any one
  worker's sent or received bytes; "transfer s" is that divided by `LINK`, a lower bound on the
  query's network time if nothing overlapped.
- **answers**: `same` when the "off" and "on" answers match in both runs, numbers compared to six
  significant digits and rows in any order. Q3 and Q18 end in `ORDER BY ... LIMIT`: above about
  SF1430 TPC-H repeats whole orders, so a `DIFFER` there may be a tie at the cut; check that the
  differing rows have the sort values of the last row.
- **exchanges in plan (on)**: exchanges left in worker 0's plan with splits on, including the final
  gather.

## When it goes wrong

- The job fails at once: `gateway.out` (a port in use: another job's gateway on the node), or
  `nodes.out` (`FAIL` lines of the node check, each with a fix).
- The client fails: the last statement in `client.txt` shows the error; `-bail` stops at the
  first one. A worker that died leaves its reason at the end of its log under `log/`.
- `split on key range` count 0 in the summary's first line: the data is not clustered (step 2), or
  the build is not this branch (`env.txt`).
