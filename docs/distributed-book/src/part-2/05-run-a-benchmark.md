# Run a benchmark

Someone asks how long TPC-H takes on two nodes. A number counts only if another person can get it
again and its answers were checked. This is the shape of every run; the quick start has it in full
for a machine Slurm does not schedule.

> **The full recipe is in the quick start.**
> [`Benchmark run`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md#benchmark-run)
> has a config tuned on GB200 nodes, the commands that write `run.sql`, one script (`run.sh`) that
> starts a gateway and the workers on one machine or several and stops them, and the checks. Its
> steps were run at SF100 on one machine and on two.

1. **Check the nodes.** Every node sees the build and the data (run the `ls` even on an idle node),
    no process holds a GPU, and the ports are free. On GB200 NVL, `nvidia-smi -q` must show the
    fabric as `State: Completed` for every GPU; workers reach each other over NVLink only inside one
    NVLink domain (the same `ClusterUUID` and `CliqueId`), otherwise the exchange goes over the
    network.
2. **Write the config** (`$OUT/config.yaml`). Start from the quick start's, which was tuned at
    SF10000 on GB200 nodes with 4 workers each.
3. **Write `run.sql`:** `.timer on`, one view per table over `read_parquet`, then for each query a
    marker statement and the query, twice in a row.
    `python3 test/performance/queries.py render <SF>` writes the 22 query texts for a scale factor.
    End with `FROM sirius_gateway_status();`.
4. **Run it as one job with fresh workers:** start the gateway and workers, send the SQL with
    `sirius-client -bail`, stop everything.
5. **Check the answers** against an independent engine on the same data. The build's shell started
    without Sirius is a plain DuckDB on the CPU:
    `pixi run sirius-duckdb/build/release/duckdb -no-agent < ref.sql`. Compare the rows in any order
    and numbers as numbers; a text `diff` does not work. Q3 and Q18 end in `ORDER BY … LIMIT` and
    may return different rows that tie at the cut.
6. **Check the engine logs:** every peer on the expected path, no error, every worker `up,ready` in
    the final status.
7. **Report** the commit, config and nodes, the dataset path and its row-group layout, cold and
    warm seconds per query, how each answer was checked, and what failed or was not run.

Under Slurm, step 4 is one job, with `CHECKOUT` and `OUT` exported as in [Build](01-build.md):

```bash
export PARTITION=<the GPU partition> NODES=<idle nodes, comma-separated>
export SIRIUS_CONFIG_FILE=$OUT/config.yaml SIRIUS_WORKER_LOG_ROOT=$OUT/worker-logs
export SIRIUS_GATEWAY_STATEMENT_TIMEOUT=300
cd "$CHECKOUT" && git log -1 --oneline > "$OUT/env.txt"
job=$(sbatch --parsable -N"$(tr ',' '\n' <<< "$NODES" | wc -l)" -p "$PARTITION" -w "$NODES" \
  --time=40 -o "$OUT/job.out" scripts/sirius_slurm.sbatch)
until (. "$HOME/.sirius/gateways/$job/gateway.conf" && exec 3<> "/dev/tcp/${gateway%:*}/${gateway##*:}") 2> /dev/null; do   # the port listens
  squeue -j "$job" -h -o %T | grep -q . || { echo "job $job ended: see $OUT/job.out"; exit 1; }
  sleep 5
done
SIRIUS_CLUSTER=$job pixi run sirius-client -bail < "$OUT/run.sql" > "$OUT/client.txt" 2>&1
sleep 5                                              # the workers flush their logs every 3 s
scancel "$job"
```

Rules that save a lost day:

- **Start narrow.** Run the few queries the question is about, cold and warm. Run all 22 only for a
  number that will be quoted.
- **Keep the query order** when comparing runs. "Cold" is a query's first run in the job and "warm"
  its second; the first query of a job is slower still.
- **Report the dataset layout.** Row-group size changes scan times by 2× and more.
- **Q11's fraction must be `0.0001 / SF`,** or it returns no or too few rows. `queries.py render`
  sets it from the scale factor it is given.
- **Say which query parameters you ran.** `queries.py render` writes the TPC-H validation
  parameters, for example Q1 with the date `1998-09-02`. Answers and times are comparable only
  between runs with the same parameters.
- **Repeat a run before quoting it** on a machine other people use.

Source: [`distributed-quickstart.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md), "Benchmark run" and "Slurm"
