# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""TPC-DS benchmark runs for Sirius: power, throughput and (with the TPC-DS kit)
load and data maintenance tests.

Two modes:

Fixed parameters (--input):
    The power test (stream 0) runs DuckDB's 99 query texts in query-number order;
    throughput tests 1 and 2 run --streams concurrent streams (1..Sq, then
    Sq+1..2Sq), each running every query once in a permutation seeded by its
    stream number. There is no load test and no data maintenance, so the score is
        qphds_power_throughput = floor(SF * Q / (T_PT * T_TT) ** (1/2))
    the geometric mean of the two measured terms of the official formula.

TPC-DS kit (--flat-data, from generate_tpcds_flat.sh):
    The test sequence of TPC-DS v4.0.0 clause 7.4.2: the load test builds a native
    DuckDB database from dsdgen's flat files; dsqgen, seeded with the Load End
    Time, writes query streams 0..2Sq; then the power test, throughput test 1,
    data maintenance test 1 (refresh sets 1..Sq/2), throughput test 2 and data
    maintenance test 2 (sets Sq/2+1..Sq). The score is the spec's formula,
        qphds = floor(SF * Q / (T_PT * T_TT * T_DM * T_LD) ** (1/4))
        Q = Sq * 99, T_PT = T_Power * Sq, T_TT = T_TT1 + T_TT2,
        T_DM = T_DM1 + T_DM2, T_LD = 0.01 * Sq * T_Load, all times in hours,
    reported with "official": false: the run is not audited, the kit's dsdgen and
    dsqgen may not be the version the spec requires, and the load, staging and data
    maintenance run on DuckDB's CPU engine, because Sirius executes queries only.

Every stream's results are validated against DuckDB. With fixed parameters every
stream expects the same results: --duckdb-results names saved ones (performance_test.py
--engine cpu, or run_tpcds.sh's <dataset>_duckdb_results/), and otherwise a CPU pass
runs after the timed tests. In kit mode the parameters change every run, so after
the timed tests a CPU-only replay loads a second database from the same flat files
and runs the same streams and refresh runs in the same order.

Examples:
    pixi run python test/performance/tpcds_power_throughput.py --sf 1 \
        --input test_datasets/tpcds_parquet_sf1 \
        --config test/performance/tpcds_sirius.yaml \
        --duckdb-results test_datasets/tpcds_parquet_sf1_duckdb_results
    pixi run python test/performance/tpcds_power_throughput.py --sf 1 \
        --flat-data test_datasets/tpcds_flat_sf1 \
        --config test/performance/tpcds_sirius.yaml
run_tpcds_power.sh wraps both with run_tpcds.sh's engine settings.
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

import duckdb
import tpcds_kit
from performance_test import (
    DEFAULT_OUTPUT_ROOT,
    EXTENSION_PATH,
    _execute_multi,
    _resolve_duckdb_results_dir,
    _sql_literal,
    get_git_info,
    log,
    open_connection,
    query_name,
    validate,
)
from tpcds_workload import Tpcds, parse_queries

HOUR = 3600.0
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
DEFAULT_KIT = os.path.join(PROJECT_DIR, "test_datasets", "tpcds-kit", "tools")
# Per-cursor settings: SET applies to the cursor's own session.
_GPU_SESSION_SQL = ["SET gpu_execution = true", "SET enable_duckdb_fallback = false"]


def stream_order(stream, queries):
    """Stream 0 runs the queries in order; stream i > 0 in a permutation seeded by i."""
    order = list(queries)
    if stream > 0:
        random.Random(stream).shuffle(order)
    return order


def qphds_power_throughput(sf, streams, query_count, t_power, t_tt1, t_tt2):
    """floor(SF * Q / sqrt(T_PT * T_TT)), the fixed-parameter score.

    Times are in seconds. Q = streams * query_count, T_PT = T_Power * streams and
    T_TT = T_TT1 + T_TT2, converted to hours as the spec's metric does.
    """
    t_pt = t_power / HOUR * streams
    t_tt = (t_tt1 + t_tt2) / HOUR
    return math.floor(sf * streams * query_count / math.sqrt(t_pt * t_tt))


def qphds(sf, streams, query_count, t_power, t_tt1, t_tt2, t_dm1, t_dm2, t_load):
    """QphDS@SF (clause 7.6.3) from times in seconds."""
    t_pt = t_power / HOUR * streams
    t_tt = (t_tt1 + t_tt2) / HOUR
    t_dm = (t_dm1 + t_dm2) / HOUR
    t_ld = 0.01 * streams * t_load / HOUR
    return math.floor(sf * streams * query_count / (t_pt * t_tt * t_dm * t_ld) ** 0.25)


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


def cpu_cursor(con, engine):
    """A cursor that runs on DuckDB: loads, refresh runs and reference passes."""
    cur = con.cursor()
    if engine == "gpu":
        cur.execute("SET gpu_execution = false")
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


def fixed_plans(texts, queries, streams):
    """{stream: [(query, [statement])]} for streams 0..2*@p streams."""
    return {
        s: [(q, [texts[q]]) for q in stream_order(s, queries)]
        for s in range(2 * streams + 1)
    }


def kit_plans(dsqgen_streams, queries):
    """dsqgen's streams, keeping only the templates in @p queries."""
    selected = set(queries)
    return {
        s: [(q, statements) for q, statements in stream if q in selected]
        for s, stream in dsqgen_streams.items()
    }


def run_stream(cur, plan, result_dir, timings, phase, stream):
    """Run @p plan on @p cur. Times execute() only, as performance_test.py does; a
    query with several statements (dsqgen's query14, 23, 24 and 39) sums them and
    records their rows in order.

    Returns {qnum: seconds}. Raises StreamFailed on the first failing query, after
    recording its error.txt.
    """
    times = {}
    for qnum, statements in plan:
        elapsed, rows = 0.0, []
        try:
            for statement in statements:
                start = time.perf_counter()
                result = cur.execute(statement)
                elapsed += time.perf_counter() - start
                rows += result.fetchall()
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


def power_test(con, args, plans, run_dir, timings):
    log(f"=== Power test: stream 0, {len(plans[0])} queries ===")
    cur = session_cursor(con, args.engine)
    try:
        start = time.perf_counter()
        times = run_stream(
            cur,
            plans[0],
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


def throughput_streams(test, streams):
    """Throughput test 1 runs streams 1..Sq, test 2 streams Sq+1..2Sq (clause 4.3.2)."""
    first = (test - 1) * streams + 1
    return list(range(first, first + streams))


def throughput_test(con, args, plans, run_dir, timings, test):
    phase = f"throughput{test}"
    stream_ids = throughput_streams(test, args.streams)
    log(f"=== Throughput test {test}: streams {stream_ids[0]}-{stream_ids[-1]} ===")
    barrier = threading.Barrier(args.streams + 1)
    errors, elapsed, stream_times = [], {}, {}

    def worker(stream):
        cur = None
        try:
            cur = session_cursor(con, args.engine)
            barrier.wait()
            start = time.perf_counter()
            stream_times[stream] = run_stream(
                cur,
                plans[stream],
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
        for s in stream_ids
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


def refresh_sets(test, streams):
    """Data maintenance test 1 uses refresh sets 1..Sq/2, test 2 the rest (7.4.8)."""
    half = streams // 2
    return list(range((test - 1) * half + 1, test * half + 1))


def load_test(con, args, db_label):
    log(f"=== Load test: {args.flat_data}/base into {db_label} ===")
    cur = cpu_cursor(con, args.engine)
    try:
        start = time.perf_counter()
        rows = tpcds_kit.load_database(
            cur, args.kit, os.path.join(args.flat_data, "base")
        )
        if args.pin != "none":
            tpcds_kit.pin_tables(cur, tpcds_kit.queried_tables(rows), args.pin)
        elapsed = time.perf_counter() - start
    finally:
        cur.close()
    log(f"T_Load = {elapsed:.2f}s")
    return {"elapsed_s": elapsed, "rows": rows}


def data_maintenance_test(con, args, test):
    sets = refresh_sets(test, args.streams)
    log(f"=== Data maintenance test {test}: refresh sets {sets[0]}-{sets[-1]} ===")
    cur = cpu_cursor(con, args.engine)
    try:
        elapsed, runs = tpcds_kit.data_maintenance_test(
            cur, args.kit, os.path.join(args.flat_data, "refresh"), sets, log
        )
    finally:
        cur.close()
    log(f"T_DM{test} = {elapsed:.2f}s")
    return {"elapsed_s": elapsed, "rows": {str(n): r for n, r in runs.items()}}


def run_phases(con, args, plans, run_dir, timings, metrics, phases):
    """The timed tests after the load, recording each finished phase."""
    metrics["power"] = power_test(con, args, plans, run_dir, timings)
    phases.append("power")
    for test in (1, 2):
        metrics[f"throughput{test}"] = throughput_test(
            con, args, plans, run_dir, timings, test
        )
        phases += [
            f"throughput{test}_s{s}" for s in throughput_streams(test, args.streams)
        ]
        if args.flat_data:
            metrics[f"data_maintenance{test}"] = data_maintenance_test(con, args, test)
    times = [
        metrics["power"]["elapsed_s"],
        metrics["throughput1"]["elapsed_s"],
        metrics["throughput2"]["elapsed_s"],
    ]
    count = len(args.query_list)
    if args.flat_data:
        metrics["qphds"] = qphds(
            args.sf,
            args.streams,
            count,
            *times,
            metrics["data_maintenance1"]["elapsed_s"],
            metrics["data_maintenance2"]["elapsed_s"],
            metrics["load"]["elapsed_s"],
        )
    metrics["qphds_power_throughput"] = qphds_power_throughput(
        args.sf, args.streams, count, *times
    )


def reference_pass(con, args, plans, run_dir):
    """Run stream 0 on DuckDB's CPU engine; returns the result directory."""
    log("=== Reference: DuckDB CPU pass (not timed) ===")
    result_dir = os.path.join(run_dir, "results", "duckdb")
    cur = cpu_cursor(con, args.engine)
    try:
        for qnum, statements in plans[0]:
            write_rows(result_dir, qnum, cur.execute(statements[0]).fetchall())
    finally:
        cur.close()
    return result_dir


def kit_reference(args, plans, run_dir, phases, metrics):
    """Replay the run on DuckDB's CPU engine in a second database (not timed).

    Returns ({phase: result directory}, [refresh run row count mismatches]).
    """
    log("=== Reference: DuckDB CPU replay (not timed) ===")
    path = os.path.join(run_dir, "reference.duckdb")
    con = duckdb.connect(path)
    cpu = argparse.Namespace(**{**vars(args), "engine": "cpu", "pin": "none"})
    dirs, mismatches = {}, []
    try:
        load_test(con, cpu, path)
        cur = con.cursor()
        for phase in phases:
            stream = 0 if phase == "power" else int(phase.rpartition("_s")[2])
            dirs[phase] = os.path.join(run_dir, "results", "duckdb", phase)
            for qnum, statements in plans[stream]:
                rows = []
                for statement in statements:
                    rows += cur.execute(statement).fetchall()
                write_rows(dirs[phase], qnum, rows)
            last = throughput_streams(1, args.streams)[-1]
            if phase == f"throughput1_s{last}" and "data_maintenance1" in metrics:
                expected = metrics["data_maintenance1"]["rows"]
                got = data_maintenance_test(con, cpu, 1)["rows"]
                if got != expected:
                    mismatches.append(f"data maintenance 1: {got} != {expected}")
        cur.close()
    finally:
        con.close()
        _remove_database(path)
    return dirs, mismatches


def validate_all(run_dir, reference_for, args, phases):
    """Validate every phase's result directory; returns {phase: {query: status}}."""
    report = {}
    for phase in phases:
        statuses = validate(
            os.path.join(run_dir, "results", phase),
            reference_for(phase),
            args.query_list,
        )
        report[phase] = {
            query_name(q): (
                r["status"] if r["detail"] is None else f"{r['status']}: {r['detail']}"
            )
            for q, r in statuses.items()
        }
    return report


def _remove_database(path):
    for p in (path, path + ".wal"):
        if os.path.exists(p):
            os.remove(p)


def summary_lines(metrics):
    mode = "TPC-DS kit" if metrics["flat_data"] else "fixed parameters"
    lines = [
        f"TPC-DS (unofficial, {mode}), SF{metrics['sf']:g}, "
        f"{metrics['streams']} streams, {metrics['query_count']} queries, "
        f"engine={metrics['engine']}",
    ]
    rows = [
        ("T_Load", "load"),
        ("T_Power", "power"),
        ("T_TT1", "throughput1"),
        ("T_DM1", "data_maintenance1"),
        ("T_TT2", "throughput2"),
        ("T_DM2", "data_maintenance2"),
    ]
    for label, key in rows:
        if metrics.get(key):
            lines.append(f"{label:<21}{metrics[key]['elapsed_s']:10.2f} s")
    for key in ("qphds", "qphds_power_throughput"):
        if metrics.get(key) is not None:
            lines.append(f"{key:<22}{metrics[key]:9d}")
    lines.append(f"validation           {metrics['validation_status']}")
    if metrics.get("error"):
        lines.append(f"error                {metrics['error']}")
    return lines


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--sf", type=float, required=True, help="Scale factor of the data")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input",
        help="TPC-DS parquet directory, or a .duckdb file with --data-source duckdb",
    )
    source.add_argument(
        "--flat-data",
        help="generate_tpcds_flat.sh output (base/ and refresh/): runs the load and "
        "data maintenance tests with dsqgen query streams",
    )
    p.add_argument("--data-source", choices=("parquet", "duckdb"), default="parquet")
    p.add_argument(
        "--kit",
        default=DEFAULT_KIT,
        help="TPC-DS kit tools directory with dsqgen (default: test_datasets/tpcds-kit/tools)",
    )
    p.add_argument(
        "--rngseed",
        default=None,
        help="dsqgen seed (default: the Load End Time, as clause 4.3.1 requires)",
    )
    p.add_argument(
        "--streams",
        type=int,
        default=4,
        help="Sq, concurrent streams per throughput test (default 4; an official run "
        "needs an even number of at least 4)",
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
    p.add_argument(
        "--pin",
        choices=("none", "gpu", "host"),
        default=None,
        help="Pin tier (default none; host with --flat-data on the GPU, where the load "
        "test pins every table so scans see the data maintenance changes)",
    )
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
    if args.flat_data:
        if args.streams % 2:
            p.error(
                "--flat-data needs an even --streams: each data maintenance test "
                "runs Sq/2 refresh runs"
            )
        if args.duckdb_results:
            p.error("--duckdb-results needs fixed parameters (--input)")
        if args.engine == "cpu":
            args.pin = "none"
        elif args.pin is None:
            args.pin = "host"
        elif args.pin == "none":
            p.error(
                "--flat-data on the GPU needs --pin gpu or host: an unpinned scan "
                "ignores the rows data maintenance deletes"
            )
        args.flat_data = os.path.abspath(args.flat_data)
    elif args.pin is None:
        args.pin = "none"
        args.kit = os.path.abspath(args.kit)
    args.query_list = parse_queries(args.queries)
    return args


def open_database(path, engine):
    """A new read-write database for the load test, with Sirius loaded for gpu."""
    con = duckdb.connect(path, config={"allow_unsigned_extensions": "true"})
    if engine == "gpu":
        log(f"Loading Sirius extension from {EXTENSION_PATH}")
        con.execute(f"LOAD {_sql_literal(EXTENSION_PATH)}")
    return con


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
        "input": os.path.abspath(args.input) if args.input else None,
        "flat_data": args.flat_data,
        "data_source": "duckdb" if args.flat_data else args.data_source,
        "pin": args.pin,
        "config": (
            os.environ.get("SIRIUS_CONFIG_FILE") if args.engine == "gpu" else None
        ),
        "sirius_pre_sql": os.environ.get("SIRIUS_PRE_SQL", ""),
        "git_commit": commit,
        "git_branch": branch,
        "timestamp": ts,
        "duckdb_results": reference_dir,
        "qphds": None,
        "qphds_power_throughput": None,
        "validation_status": "skipped" if not args.validation else "not run",
    }

    timings = Timings(os.path.join(run_dir, "timings.csv"))
    phases, plans, workload, db_path = [], None, None, None
    exit_code = 0
    if args.flat_data:
        db_path = os.path.join(run_dir, "tpcds.duckdb")
        con = open_database(db_path, args.engine)
    else:
        workload = Tpcds(args.input, args.query_list, args.data_source)
        plans = fixed_plans(workload.texts, args.query_list, args.streams)
        con = open_connection(
            workload.source,
            gpu_execution=args.engine == "gpu",
            data_source=args.data_source,
            workload=workload,
        )
    try:
        if args.pin != "none" and not args.flat_data:
            os.environ["SIRIUS_PIN_TIER"] = args.pin
            start = time.perf_counter()
            _execute_multi(con, workload.pin_all_sql())
            metrics["pin_s"] = time.perf_counter() - start
            log(f"Pinned the selected queries' columns in {metrics['pin_s']:.2f}s")
        try:
            if args.flat_data:
                metrics["load"] = load_test(con, args, db_path)
                seed = args.rngseed or tpcds_kit.rng_seed(datetime.now())
                metrics["rngseed"] = seed
                plans = kit_plans(
                    tpcds_kit.generate_streams(
                        args.kit,
                        args.sf,
                        2 * args.streams,
                        seed,
                        os.path.join(run_dir, "queries"),
                    ),
                    args.query_list,
                )
            run_phases(con, args, plans, run_dir, timings, metrics, phases)
        except (RuntimeError, duckdb.Error, OSError, ValueError) as e:
            metrics["error"] = str(e)
            log(f"FAILED: {e}")
            exit_code = 1
        if args.pin != "none" and not args.flat_data:
            _execute_multi(con, workload.unpin_all_sql())
        elif args.pin != "none" and "load" in metrics:
            tpcds_kit.unpin_tables(
                con, tpcds_kit.queried_tables(metrics["load"]["rows"])
            )
        if args.validation and phases:
            mismatches = []
            if args.flat_data:
                con.close()
                _remove_database(db_path)
                dirs, mismatches = kit_reference(args, plans, run_dir, phases, metrics)
                reference_for = dirs.get
            else:
                if reference_dir is None:
                    reference_dir = reference_pass(con, args, plans, run_dir)
                reference_for = lambda _phase: reference_dir  # noqa: E731
            report = validate_all(run_dir, reference_for, args, phases)
            failures = {
                phase: {q: s for q, s in statuses.items() if s != "success"}
                for phase, statuses in report.items()
            }
            failures = {phase: f for phase, f in failures.items() if f}
            metrics["validation"] = report
            if mismatches:
                metrics["validation_data_maintenance"] = mismatches
            metrics["validation_status"] = (
                "failed" if failures or mismatches else "passed"
            )
            if failures or mismatches:
                exit_code = 1
                for phase, f in failures.items():
                    log(f"Validation failed in {phase}: {f}")
                for m in mismatches:
                    log(f"Validation failed: {m}")
    finally:
        timings.close()
        if workload is not None:
            workload.close_connection(con)
        else:
            con.close()
            _remove_database(db_path)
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
