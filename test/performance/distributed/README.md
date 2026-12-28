# TPC-H on distributed Sirius, one GB200 node

These scripts run the 22 TPC-H queries on distributed Sirius on one GB200 node: a gateway and one
rank per GPU, started by `scripts/sirius_slurm.sbatch`, with the queries sent through the gateway.
They cover SF10000, SF30000 and SF100000 with io_uring scans. They are meant for the nightly benchmark to call.

| File | What it is |
|---|---|
| `run_tpch.sh` | the runner: node check, plan, one Slurm job per session, spill cleanup |
| `bench.py` | the harness that `run_tpch.sh` calls: `plan`, `preflight`, `full`, `report` |
| `settings.sh` | the checkout, spill folder and output folder; the partition and network devices |
| `health.sh`, `pread.sh` | the node check: GPUs, ECC errors, load and up to 64 GiB of parallel reads from `DATA`'s `lineitem` |
| `configs/` | the Sirius configs: `sf10k-sf30k.yaml` and `sf100k.yaml` |
| `setup/footer_statistics.sql` | sent before the views; Q9 needs it at SF100000 |

## Datasets

`DATA` names the dataset of the scale you run, and `REF` its expected answers (`q01.parquet` to
`q22.parquet`, made with the standard parameters). The dataset is TPC-H in Parquet, one subfolder of files per table
(`lineitem/`, `orders/`, ...), on a file system the compute nodes mount. `preflight` stops if a table has
no Parquet files. Our runs used tpchgen-rs data with the money columns as DOUBLE.

The query texts are those of `../queries.py`, the ones the other TPC-H runners send: DuckDB's
`tpch_queries()`, with the standard TPC-H parameters, and Q11's fraction set to `0.0001 / SF`.
`bench.py preflight` writes them to `<run folder>/queries/`, from the copy of `test/performance`
it runs from, so keep that copy at the checkout's commit. Expected answers made with the standard
parameters match them.

## Answer check

After the queries, `bench.py compare` runs on the node with the checkout's Python and compares
every answer with its file in `REF`, row by row, in DuckDB (`compare_parquet()` of
`../expected_answers.py`). Columns pair by position and rows after a sort, so the order of the rows
does not count. Float values match within a relative 1e-6: GPU sums differ from the expected ones
in the last digits. DECIMAL values match exactly. In Q3 and Q18, the rows tied with the last row on the sort keys
(`revenue, o_orderdate` and `o_totalprice, o_orderdate`) are compared on those keys only, and the
other rows in full: among rows tied at the `LIMIT` boundary, correct runs return different ones.
That holds only when the expected answer fills the `LIMIT` (10 and 100 rows); a shorter one is
compared in full, since the `LIMIT` cut nothing.
`preflight` stops before any query if `REF` lacks the file of a query of the run, if `REF`'s
`manifest.json` names another scale factor or other query texts, or if `DATA`'s `supplier` table
does not have 10,000 rows per unit of the scale factor. A wrong answer fails the run, and
`summary.md` names the query and what differs. Write the manifest once per `REF` folder, on a
machine that mounts it:

```bash
pixi run python test/performance/distributed/bench.py reference --expected <REF> --sf <SF>
```

A single-process run of `performance_test.py` validates against the same folder with
`--engine gpu --expected <REF>`.

## Engine settings

The YAML config of the scale sets memory, threads and operators. `SIRIUS_PRE_SQL`, statements
separated by `;` as `../performance_test.py` takes it, is sent through the client after the setup SQL
and before the views; the gateway runs a `SET` on every worker. A setting the gateway refuses
(`gpu_execution`, `enable_duckdb_fallback`, `sirius_exchange_*`) fails the run.

## Set up, once

The Slurm head node does not mount `/scratch`, and the compute nodes build and run the checkout
from `/scratch`. So the scripts run from a copy under `$HOME`, and the checkout lives on `/scratch`.

Clone the checkout and its submodules as in the [quick start](../../../docs/README.md#quick-start),
then build it on a GB200 node, as its binaries are aarch64:

```bash
cp -r <checkout>/test/performance ~/dsirius-tpch
export CHECKOUT=<checkout on /scratch> SPILL_ROOT=<spill folder on /scratch>
sbatch -p nvidia-part -N1 --exclusive -t 120 -o ~/d-sirius-tpch-runs/build-%j.out \
  --wrap 'export PATH=${PIXI_HOME:-$HOME/.pixi}/bin:$PATH && cd "$CHECKOUT" && pixi run build-distributed'
```

The nightly can build the checkout the way it builds the other benchmarks instead.

## Run

On the head node:
`DATA=<dataset folder> REF=<expected answers> run_tpch.sh <run name> <sf10k | sf30k | sf100k> [queries] [runs per query]`.

```bash
DATA=<SF10000 dataset> REF=<its expected answers> setsid nohup ~/dsirius-tpch/distributed/run_tpch.sh nightly-sf10k sf10k \
  > ~/d-sirius-tpch-runs/nightly-sf10k.out 2>&1 < /dev/null &
```

- **A session** is one exclusive Slurm job with fresh ranks. `;` separates sessions, `,` separates
  queries inside one. With no query list, SF10000 and SF30000 run the 22 queries in one session, and
  SF100000 in five, with Q9 alone and last.
- **Runs per query:** two at SF10000 and SF30000, one at SF100000.
- **Statement timeout:** 300 s, 600 s and 900 s by scale; `TIMEOUT=<seconds>` changes it.
- **Node:** the fastest of up to three idle nodes of `PARTITION` (`nvidia-part`) that passes the check: 4 GPUs,
  0 uncorrected ECC errors, load under 2, and parallel direct reads of up to 64 GiB of `DATA`'s `lineitem`
  files at 30 GB/s or more. `CAND=<node,node,...>` names the candidates. With no healthy idle node
  after 12 minutes, the script exits with 75 without running anything.
- **Times:** a second client writes each answer as a Parquet file, so a query's time has no printing
  of rows in it. It includes the fetch and the write of the file.
- Use a new run name each time; the script refuses a name that exists.
- After the jobs the script deletes the spill files under `SPILL_ROOT/<run name>`; `CLEAN=0` keeps them.
  When it cannot, it logs where they are, and a run that passed exits with 1.
- **Stop** a run with SIGTERM or SIGINT: the running job is cancelled, the spill files are removed, and
  the script exits with 143 or 130. Allow a few minutes before SIGKILL, which leaves the spill files
  behind. After SIGKILL of the script alone, its session sees that it is gone and cancels the job
  within a minute; a job whose session was killed too cancels itself within 11 minutes.
- **Exit status:** 0 the run passed, 1 it failed, `plan`/`preflight` refused it or the spill files were
  not removed, 2 wrong arguments or settings, 75 not started for lack of a healthy node.
- **Inside a Slurm job that holds the node** (the sirius-ci nightly), `LAUNCHER=local` runs each session
  on the machine the script runs on: the gateway and `scripts/sirius_node.sh` (one rank per GPU the job
  sees) instead of a job of its own. The node check is then only written to the log, and the `ss`
  check refuses a session while an old gateway or rank holds the ports.

## Results

Under `$OUT_ROOT/<run name>/` (default `~/d-sirius-tpch-runs/<run name>/`):

| File | Content |
|---|---|
| `metadata.json`, `csv/runtimes.csv` | the layout of `../performance_test.py`: engine `d-sirius`, query, iteration from 0, seconds, and a `TOTAL` row per iteration |
| `validation.csv` | `query,status` as `../performance_test.py` writes it: `success`, `validation` (a run's answer differs) or `error` (an answer was not compared); the worst run of a query sets its status |
| `full/summary.md` | seconds per query, the total, PASS or FAIL, the checks |
| `full/s1/` (`s2`, ...) | one folder per session: `job.out`, `session.sh`, the SQL, the client output, `worker-logs/` |

The Parquet answers go under `$ANSWERS_ROOT/<run name>/s*/answers` (default `full/s*/answers`). Those
that match their expected answer are deleted after the check, and the wrong or unchecked ones stay;
`KEEP_ANSWERS=1` keeps them all. A run passes when every query has a time, every answer matches its expected one, no client line has an error,
and all ranks are up and ready at the end of each session. `progress.txt` in `$OUT_ROOT` has one line
per step, and `<run name>.log` the harness output.
