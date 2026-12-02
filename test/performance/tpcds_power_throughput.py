# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""TPC-DS power and throughput tests for Sirius, with an unofficial QphDS-style score.

Power test:
    stream 0 runs the selected queries one at a time, in query-number order.
Throughput tests 1 and 2:
    --streams concurrent query streams, each running every selected query once, in
    its own order (a permutation seeded by the stream number). The two tests are
    identical here: the data maintenance runs that the spec places after each one
    are not implemented.

The official metric (TPC-DS v2+) is
    QphDS@SF = floor(SF * Q / (T_PT * T_TT * T_DM * T_LD) ** (1/4))
    Q = Sq * 99, T_PT = T_Power * Sq, T_TT = T_TT1 + T_TT2,
    T_DM = T_DM1 + T_DM2, T_LD = 0.01 * Sq * T_Load, all times in hours.
This runner has no data maintenance and no load test, and its streams run DuckDB's
99 query texts with one fixed set of substitution parameters, where an official run
needs dsqgen's per-stream parameters and order. It reports the geometric mean of the
two terms it measures instead:
    qphds_power_throughput = floor(SF * Q / (T_PT * T_TT) ** (1/2))
That is not QphDS@SF, and is not comparable with published results.

Every stream's results are validated against DuckDB: --duckdb-results names saved
results (performance_test.py --engine cpu, or run_tpcds.sh's
<dataset>_duckdb_results/), and otherwise a CPU pass runs after the timed tests.
Fixed parameters make every stream's expected results the same.

Example:
    pixi run python test/performance/tpcds_power_throughput.py --sf 1 \
        --input test_datasets/tpcds_parquet_sf1 \
        --config test/performance/tpcds_sirius.yaml \
        --duckdb-results test_datasets/tpcds_parquet_sf1_duckdb_results
run_tpcds_power.sh wraps it with run_tpcds.sh's engine settings.
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import threading
import time
from datetime import datetime

from performance_test import (
    DEFAULT_OUTPUT_ROOT,
    _execute_multi,
    _resolve_duckdb_results_dir,
    get_git_info,
    log,
    open_connection,
    query_name,
    validate,
)
from tpcds_workload import Tpcds, parse_queries

HOUR = 3600.0
# Per-cursor settings: SET applies to the cursor's own session.
_GPU_SESSION_SQL = ["SET gpu_execution = true", "SET enable_duckdb_fallback = false"]


def stream_order(stream, queries):
    """Stream 0 runs the queries in order; stream i > 0 in a permutation seeded by i."""
    order = list(queries)
    if stream > 0:
        random.Random(stream).shuffle(order)
    return order


def qphds_power_throughput(sf, streams, query_count, t_power, t_tt1, t_tt2):
    """floor(SF * Q / sqrt(T_PT * T_TT)), the module docstring's unofficial score.

    Times are in seconds. Q = streams * query_count, T_PT = T_Power * streams and
    T_TT = T_TT1 + T_TT2, converted to hours as the spec's metric does.
    """
    t_pt = t_power / HOUR * streams
    t_tt = (t_tt1 + t_tt2) / HOUR
    return math.floor(sf * streams * query_count / math.sqrt(t_pt * t_tt))


class StreamFailed(RuntimeError):
    pass


def session_cursor(con, engine):
    cur = con.cursor()
    if engine == "gpu":
        for stmt in _GPU_SESSION_SQL:
            cur.execute(stmt)
        pre_sql = os.environ.get("SIRIUS_PRE_SQL", "")
        if pre_sql:
            _execute_multi(cur, pre_sql)
    return cur


def write_rows(result_dir, qnum, rows):
    qdir = os.path.join(result_dir, query_name(qnum))
    os.makedirs(qdir, exist_ok=True)
    with open(os.path.join(qdir, "result.txt"), "w") as f:
        for row in rows:
            f.write(repr(row) + "\n")


def write_error(result_dir, qnum, error):
    qdir = os.path.join(result_dir, query_name(qnum))
    os.makedirs(qdir, exist_ok=True)
    with open(os.path.join(qdir, "error.txt"), "w") as f:
        f.write(f"{type(error).__name__}: {error}\n")


class Timings:
    """timings.csv: one row per query run, written as the streams finish them."""

    def __init__(self, path):
        self._file = open(path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["phase", "stream", "query", "seconds"])
        self._lock = threading.Lock()

    def add(self, phase, stream, qnum, seconds):
        with self._lock:
            self._writer.writerow([phase, stream, query_name(qnum), f"{seconds:.6f}"])
            self._file.flush()

    def close(self):
        self._file.close()


def run_stream(cur, texts, order, result_dir, timings, phase, stream):
    """Run @p order on @p cur. Times execute() only, as performance_test.py does.

    Returns {qnum: seconds}. Raises StreamFailed on the first failing query, after
    recording its error.txt.
    """
    times = {}
    for qnum in order:
        start = time.perf_counter()
        try:
            result = cur.execute(texts[qnum])
            elapsed = time.perf_counter() - start
            rows = result.fetchall()
        except Exception as e:  # noqa: BLE001 - recorded, then the stream stops
            write_error(result_dir, qnum, e)
            raise StreamFailed(
                f"{phase} stream {stream} {query_name(qnum)}: {e}"
            ) from e
        times[qnum] = elapsed
        timings.add(phase, stream, qnum, elapsed)
        write_rows(result_dir, qnum, rows)
        log(
            f"  [{phase} s{stream}] {query_name(qnum)}: {elapsed:.4f}s ({len(rows)} rows)"
        )
    return times


def power_test(con, args, texts, run_dir, timings):
    log(f"=== Power test: stream 0, {len(args.query_list)} queries ===")
    cur = session_cursor(con, args.engine)
    try:
        start = time.perf_counter()
        times = run_stream(
            cur,
            texts,
            stream_order(0, args.query_list),
            os.path.join(run_dir, "results", "power"),
            timings,
            "power",
            0,
        )
        elapsed = time.perf_counter() - start
    finally:
        cur.close()
    log(f"T_Power = {elapsed:.2f}s")
    return {
        "elapsed_s": elapsed,
        "query_times": {query_name(q): t for q, t in times.items()},
    }


def throughput_test(con, args, texts, run_dir, timings, test):
    phase = f"throughput{test}"
    log(f"=== Throughput test {test}: {args.streams} concurrent streams ===")
    barrier = threading.Barrier(args.streams + 1)
    errors, elapsed, stream_times = [], {}, {}

    def worker(stream):
        cur = None
        try:
            cur = session_cursor(con, args.engine)
            order = stream_order(stream, args.query_list)
            barrier.wait()
            start = time.perf_counter()
            stream_times[stream] = run_stream(
                cur,
                texts,
                order,
                os.path.join(run_dir, "results", f"{phase}_s{stream}"),
                timings,
                phase,
                stream,
            )
            elapsed[stream] = time.perf_counter() - start
        except threading.BrokenBarrierError:
            pass  # another stream failed before the start and reported why
        except BaseException as e:  # noqa: BLE001 - reported after join
            errors.append(str(e))
            log(f"  [{phase} s{stream}] FAILED: {e}")
            barrier.abort()
        finally:
            if cur is not None:
                cur.close()

    threads = [
        threading.Thread(target=worker, args=(s,), name=f"{phase}-s{s}")
        for s in range(1, args.streams + 1)
    ]
    for t in threads:
        t.start()
    try:
        barrier.wait()
    except threading.BrokenBarrierError:
        pass
    start = time.perf_counter()
    for t in threads:
        t.join()
    interval = time.perf_counter() - start
    if errors:
        raise StreamFailed(f"throughput test {test} failed:\n  " + "\n  ".join(errors))
    log(f"T_TT{test} = {interval:.2f}s")
    return {
        "elapsed_s": interval,
        "stream_elapsed_s": {str(s): elapsed[s] for s in sorted(elapsed)},
        "query_times": {
            str(s): {query_name(q): t for q, t in stream_times[s].items()}
            for s in sorted(stream_times)
        },
    }


def reference_pass(con, args, texts, run_dir):
    """Run the selected queries on DuckDB's CPU engine; returns the result directory."""
    log("=== Reference: DuckDB CPU pass (not timed) ===")
    result_dir = os.path.join(run_dir, "results", "duckdb")
    cur = con.cursor()
    try:
        if args.engine == "gpu":
            cur.execute("SET gpu_execution = false")
        for qnum in args.query_list:
            write_rows(result_dir, qnum, cur.execute(texts[qnum]).fetchall())
    finally:
        cur.close()
    return result_dir


def validate_all(run_dir, reference_dir, args, phases):
    """Validate every phase's result directory; returns {phase: {query: status}}."""
    report = {}
    for phase in phases:
        statuses = validate(
            os.path.join(run_dir, "results", phase), reference_dir, args.query_list
        )
        report[phase] = {
            query_name(q): (
                r["status"] if r["detail"] is None else f"{r['status']}: {r['detail']}"
            )
            for q, r in statuses.items()
        }
    return report


def summary_lines(metrics):
    lines = [
        f"TPC-DS power/throughput (unofficial), SF{metrics['sf']:g}, "
        f"{metrics['streams']} streams, {metrics['query_count']} queries, "
        f"engine={metrics['engine']}",
    ]
    power = metrics.get("power")
    if power:
        lines.append(f"T_Power              {power['elapsed_s']:10.2f} s")
    for test in (1, 2):
        tt = metrics.get(f"throughput{test}")
        if tt:
            lines.append(f"T_TT{test}                {tt['elapsed_s']:10.2f} s")
    if metrics.get("qphds_power_throughput") is not None:
        lines.append(f"qphds_power_throughput {metrics['qphds_power_throughput']:8d}")
    lines.append(f"validation           {metrics['validation_status']}")
    if metrics.get("error"):
        lines.append(f"error                {metrics['error']}")
    return lines


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--sf", type=float, required=True, help="Scale factor of --input")
    p.add_argument(
        "--input",
        required=True,
        help="TPC-DS parquet directory, or a .duckdb file with --data-source duckdb",
    )
    p.add_argument("--data-source", choices=("parquet", "duckdb"), default="parquet")
    p.add_argument(
        "--streams",
        type=int,
        default=4,
        help="Concurrent streams per throughput test (default 4; the spec sets a "
        "minimum for an official run)",
    )
    p.add_argument(
        "--queries",
        default=None,
        help="Query subset, e.g. '1,3,10-20' (default all 99)",
    )
    p.add_argument(
        "--config",
        default=os.environ.get("SIRIUS_CONFIG_FILE", ""),
        help="Sirius config YAML (default: $SIRIUS_CONFIG_FILE)",
    )
    p.add_argument("--pin", choices=("none", "gpu", "host"), default="none")
    p.add_argument(
        "--duckdb-results",
        default=None,
        help="Saved DuckDB results (q<N>/result.txt, or a directory with duckdb/)",
    )
    p.add_argument(
        "--no-validation", dest="validation", action="store_false", default=True
    )
    p.add_argument(
        "--engine",
        choices=("gpu", "cpu"),
        default="gpu",
        help="cpu runs every phase on DuckDB without loading Sirius, to test the runner",
    )
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    args = p.parse_args(argv)
    if args.streams < 1:
        p.error("--streams must be at least 1")
    args.query_list = parse_queries(args.queries)
    return args


def main(argv=None):
    args = parse_args(argv)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sf_label = f"{args.sf:g}"
    run_dir = os.path.join(
        args.output_root, f"tpcds_power_{ts}_sf{sf_label}_s{args.streams}"
    )
    log_dir = os.path.join(run_dir, "logs")
    os.makedirs(log_dir)
    log(f"Output directory: {run_dir}")

    reference_dir = None
    if args.validation and args.duckdb_results:
        reference_dir = _resolve_duckdb_results_dir(
            args.duckdb_results, args.query_list
        )
    if args.engine == "gpu":
        # Sirius reads both when the extension loads.
        os.environ["SIRIUS_LOG_DIR"] = log_dir
        if args.config:
            os.environ["SIRIUS_CONFIG_FILE"] = os.path.abspath(args.config)

    commit, branch = get_git_info()
    metrics = {
        "benchmark": "tpcds_power_throughput",
        "official": False,
        "sf": args.sf,
        "streams": args.streams,
        "query_count": len(args.query_list),
        "queries": [query_name(q) for q in args.query_list],
        "engine": args.engine,
        "input": os.path.abspath(args.input),
        "data_source": args.data_source,
        "pin": args.pin,
        "config": (
            os.environ.get("SIRIUS_CONFIG_FILE") if args.engine == "gpu" else None
        ),
        "sirius_pre_sql": os.environ.get("SIRIUS_PRE_SQL", ""),
        "git_commit": commit,
        "git_branch": branch,
        "timestamp": ts,
        "duckdb_results": reference_dir,
        "qphds_power_throughput": None,
        "validation_status": "skipped" if not args.validation else "not run",
    }

    workload = Tpcds(args.input, args.query_list, args.data_source)
    texts = {q: workload.texts[q] for q in args.query_list}
    timings = Timings(os.path.join(run_dir, "timings.csv"))
    phases = []
    exit_code = 0
    con = open_connection(
        workload.source,
        gpu_execution=args.engine == "gpu",
        data_source=args.data_source,
        workload=workload,
    )
    try:
        if args.pin != "none":
            os.environ["SIRIUS_PIN_TIER"] = args.pin
            start = time.perf_counter()
            _execute_multi(con, workload.pin_all_sql())
            metrics["pin_s"] = time.perf_counter() - start
            log(f"Pinned the selected queries' columns in {metrics['pin_s']:.2f}s")
        try:
            metrics["power"] = power_test(con, args, texts, run_dir, timings)
            phases.append("power")
            for test in (1, 2):
                metrics[f"throughput{test}"] = throughput_test(
                    con, args, texts, run_dir, timings, test
                )
                phases += [f"throughput{test}_s{s}" for s in range(1, args.streams + 1)]
            metrics["qphds_power_throughput"] = qphds_power_throughput(
                args.sf,
                args.streams,
                len(args.query_list),
                metrics["power"]["elapsed_s"],
                metrics["throughput1"]["elapsed_s"],
                metrics["throughput2"]["elapsed_s"],
            )
        except StreamFailed as e:
            metrics["error"] = str(e)
            log(f"FAILED: {e}")
            exit_code = 1
        if args.pin != "none":
            _execute_multi(con, workload.unpin_all_sql())
        if args.validation and phases:
            if reference_dir is None:
                reference_dir = reference_pass(con, args, texts, run_dir)
            report = validate_all(run_dir, reference_dir, args, phases)
            failures = {
                phase: {q: s for q, s in statuses.items() if s != "success"}
                for phase, statuses in report.items()
            }
            failures = {phase: f for phase, f in failures.items() if f}
            metrics["validation"] = report
            metrics["validation_status"] = "failed" if failures else "passed"
            if failures:
                exit_code = 1
                for phase, f in failures.items():
                    log(f"Validation failed in {phase}: {f}")
    finally:
        timings.close()
        workload.close_connection(con)
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
            f.write("\n")
        lines = summary_lines(metrics)
        with open(os.path.join(run_dir, "summary.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        for line in lines:
            log(line)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
