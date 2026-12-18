# TPC-H on distributed Sirius, one GB200 node

These scripts run the 22 TPC-H queries on distributed Sirius on one GB200 node: a gateway and one
rank per GPU, started by `scripts/sirius_slurm.sbatch`, with the queries sent through the gateway.
They cover SF10000, SF30000 and SF100000 with io_uring scans. They are meant for the nightly benchmark to call.

| File | What it is |
|---|---|
| `run_tpch.sh` | the runner: node check, plan, one Slurm job per session, spill cleanup |
| `bench.py` | the harness that `run_tpch.sh` calls: `plan`, `preflight`, `full`, `report` |
| `build_min.sh` | `pixi run build-distributed` on a GB200 node, for a fresh checkout |
| `settings.sh` | the checkout, spill folder and output folder |
| `health.sh`, `pread.sh` | the node check: GPUs, ECC errors, load and a 64 GiB parallel read |
| `configs/` | the Sirius configs: `sf10k-sf30k.yaml` and `sf100k.yaml` |
| `setup/footer_statistics.sql` | sent before the views; Q9 needs it at SF100000 |

## Datasets

| Scale | Dataset | Expected answers |
|---|---|---|
| `sf10k` | `/scratch/prestouser/tpch-rs-float/scale-10000` | `/scratch/prestouser/tpch-rs-no-delta-expected/scale-10000/qNN.parquet` |
| `sf30k` | `/scratch/prestouser/tpch-rs-float-no-delta/scale-30000` | `/scratch/prestouser/tpch-rs-no-delta-expected/scale-30000/qNN.parquet` |
| `sf100k` | `/scratch/prestouser/tpch-rs-float-no-delta/scale-100000` | `/scratch/prestouser/tpch-rs-no-delta-expected/scale-100000/qNN.parquet` |

The money columns are DOUBLE. The query texts come from DuckDB's `tpch` extension (`tpch_queries()`,
the standard TPC-H parameters): `bench.py preflight` writes them to `<run folder>/queries/` on the
node, with the checkout's Python, and installs the extension there if it is missing. The expected
answers match these texts, not those in `../tpch_queries/orig/` and `../queries.py`, whose parameters
differ. The scripts do not compare the answers yet.

## Set up, once

The Slurm head node does not mount `/scratch`, and the compute nodes build and run the checkout
from `/scratch`. So the scripts run from a copy under `$HOME`, and the checkout lives on `/scratch`.

```bash
cp -r <checkout>/test/performance ~/dsirius-tpch
export CHECKOUT=<checkout on /scratch> SPILL_ROOT=<spill folder on /scratch>
sbatch -p nvidia-part -N1 --exclusive -t 120 -o ~/d-sirius-tpch-runs/build-%j.out \
  --export=ALL ~/dsirius-tpch/distributed/build_min.sh
```

## Run

On the head node:
`run_tpch.sh <run name> <sf10k | sf30k | sf100k> [queries] [runs per query]`.

```bash
setsid nohup ~/dsirius-tpch/distributed/run_tpch.sh nightly-sf10k sf10k \
  > ~/d-sirius-tpch-runs/nightly-sf10k.out 2>&1 < /dev/null &
```

- **A session** is one exclusive Slurm job with fresh ranks. `;` separates sessions, `,` separates
  queries inside one. With no query list, SF10000 and SF30000 run the 22 queries in one session, and
  SF100000 in five, with Q9 alone and last.
- **Runs per query:** two at SF10000 and SF30000, one at SF100000.
- **Statement timeout:** 300 s, 600 s and 900 s by scale; `TIMEOUT=<seconds>` changes it.
- **Node:** the fastest of up to three idle nodes of `nvidia-part` that passes the check: 4 GPUs, 0 uncorrected ECC
  errors, load under 2, and a parallel direct read of 64 GiB at 30 GB/s or more. `CAND=<node,node,...>`
  names the candidates.
- **Times:** a second client writes each answer as a Parquet file, so a query's time has no printing
  of rows in it. It includes the fetch and the write of the file.
- Use a new run name each time; the script refuses a name that exists.
- After the jobs the script deletes the spill files under `SPILL_ROOT/<run name>`; `CLEAN=0` keeps them.

## Results

Under `$OUT_ROOT/<run name>/` (default `~/d-sirius-tpch-runs/<run name>/`):

| File | Content |
|---|---|
| `metadata.json`, `csv/runtimes.csv` | the layout of `../performance_test.py`: engine `d-sirius`, query, iteration from 0, seconds, and a `TOTAL` row per iteration |
| `full/summary.md` | seconds per query, the total, PASS or FAIL, the checks |
| `full/s1/` (`s2`, ...) | one folder per session: `job.out`, `session.sh`, the SQL, the client output, `worker-logs/` |

The Parquet answers go under `$ANSWERS_ROOT/<run name>/s*/answers` (default `full/s*/answers`). A run passes when every query has a time, no client line has an error,
and all ranks are up and ready at the end of each session. `progress.txt` in `$OUT_ROOT` has one line
per step, and `<run name>.log` the harness output.
