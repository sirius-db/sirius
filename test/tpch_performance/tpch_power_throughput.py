# =============================================================================
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

"""TPC-H power and throughput runs for Sirius with the RF1/RF2 refresh functions.

Power run (update set 1):
    [clean pass]  RF1  ->  22-query stream 0 (timed; feeds Power@Size)  ->  RF2
                  ->  post-RF2 pass (timed; delete mask active)

Throughput run (update sets 2..N+1):
    N concurrent query streams (spec permutations 1..N) + 1 refresh stream running
    N RF1/RF2 pairs. Client stream count is independent of Sirius admission;
    max_concurrent_queries controls how many queries the shared engine admits.

--mode selects power, throughput, or both. In both mode the throughput run
continues on the same pinned database right after the power run, with no unpin or
repin, so it sees the update-set-1 rows the power run left behind. The single
modes each pin a fresh copy of the input.

--staged-refresh takes the CSV parse off the timed path: every needed update
set is pre-loaded as native staging tables during untimed prep (spec-legal —
TPC-H v3.0.1 clause 2.5.3.1 allows providing the SUT with the RF data before
the benchmark) and the timed RF1/RF2 become INSERT..SELECT plus a hash
semi-join DELETE. Default on; --no-staged-refresh restores the legacy
COPY/read_csv path.

Every stream runs the same fixed substitution parameters by default, which keeps
validation and the clean/post-RF1/post-RF2 comparison meaningful.
--vary-predicates instead runs each stream's own qgen-generated parameters from
--query-dir (see generate_tpch_queries.sh), as an official run requires;
validation is not supported there.

In both mode the throughput streams are validated too: the deferred pure-DuckDB
worker replays the N throughput RF1/RF2 pairs and snapshots the 22 CPU results at
the post-power baseline and after each refresh commit (2N+1 snapshots). Each
stream's GPU rows must match one of them — a concurrent stream observes some
committed refresh state, but which one is a scheduling accident. Throughput-only
mode has no validated power baseline, so it skips this.

Metrics:
    Power@Size      = 3600 * SF / geomean(22 stream-0 query times + T_RF1 + T_RF2)
    Throughput@Size = (N * 22 * 3600 / measurement_interval) * SF
    QphH@Size       = sqrt(Power@Size * Throughput@Size)

The input must be a file-backed .duckdb with native TPC-H tables. Only pinned
duckdb-native tables get the MVCC insert-delta/delete-mask path that makes RF1/RF2
visible on the GPU. Each phase copies the input and mutates the copy, never the
original. Refresh files come from generate_tpch_refresh.sh.

Example:
    export SIRIUS_CONFIG_FILE=$(pwd)/test/cpp/integration/integration.yaml
    pixi run python test/tpch_performance/tpch_power_throughput.py \
        --sf 1 --input test_datasets/tpch_sf1.duckdb \
        --refresh-dir test_datasets/tpch_refresh_sf1
"""

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from datetime import datetime

import duckdb
from performance_test import (
    DEFAULT_OUTPUT_ROOT,
    EXTENSION_PATH,
    TPCH_TABLES,
    VALIDATION_ABS_TOL,
    _rows_match,
    get_git_info,
    log,
)
from queries import queries_for_scale_factor
from tpch_pin_columns import QUERY_COLUMNS, union_columns_by_table
from tpch_query_streams import load_stream
from tpch_stream_permutations import default_streams, stream_order

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def perf_stack_env():
    """The environment knobs that change what a scored run measures.

    Captured into run_info.txt and metrics.json so a score is attributable to
    its exact performance stack (experimental gates, pre-SQL settings, a
    preloaded custom libcudf).
    """
    keys = ["LD_PRELOAD", "SIRIUS_PRE_SQL"]
    keys += sorted(
        k
        for k in os.environ
        if k.startswith(("SIRIUS_EXP_", "SIRIUS_LATE_MAT", "SIRIUS_PIN_TIER"))
    )
    return {k: os.environ[k] for k in keys if os.environ.get(k)}


# Queries that touch neither lineitem nor orders are unchanged by RF1/RF2, so
# refresh validation skips them.
REFRESH_INVARIANT_QUERIES = frozenset(
    q
    for q, tables in QUERY_COLUMNS.items()
    if not ({"lineitem", "orders"} & tables.keys())
)

_write_lock = threading.Lock()


def sql(cur, stmt):
    """Execute a statement and fetch all rows.

    Fetching fully matters: an open DuckDB result holds Sirius's engine-wide
    query lock and blocks the next query on any cursor.
    """
    return cur.execute(stmt).fetchall()


# SIRIUS_PRE_SQL statements, replayed on every benchmark cursor: Sirius settings
# such as expression_evaluator_strategy and enable_dictionary_carrier are
# connection-local, and each DuckDB cursor is a new connection that starts
# from the defaults.
_SESSION_SQL = []


def session_cursor(con):
    cur = con.cursor()
    for stmt in _SESSION_SQL:
        sql(cur, stmt)
    return cur


# ---------------------------------------------------------------------------
# Refresh functions
# ---------------------------------------------------------------------------


def refresh_file(refresh_dir, name):
    path = os.path.join(refresh_dir, name)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise SystemExit(
            f"Refresh file missing or empty: {path}\n"
            "Generate it with test/tpch_performance/generate_tpch_refresh.sh "
            "<SF> <num_sets> (num_sets >= streams + 1)."
        )
    return path


def rf1_statements(refresh_dir, n, staged=False):
    if staged:
        # Insert from the pre-staged native tables (see stage_refresh_sets);
        # the CSV parse already happened in untimed prep.
        return [
            f"INSERT INTO orders SELECT * FROM staging_orders_u{n}",
            f"INSERT INTO lineitem SELECT * FROM staging_lineitem_u{n}",
        ]
    orders = refresh_file(refresh_dir, f"orders.tbl.u{n}")
    lineitem = refresh_file(refresh_dir, f"lineitem.tbl.u{n}")
    return [
        f"COPY orders FROM '{orders}' (HEADER false, DELIMITER '|')",
        f"COPY lineitem FROM '{lineitem}' (HEADER false, DELIMITER '|')",
    ]


def rf2_statements(refresh_dir, n, staged=False):
    if staged:
        # DuckDB plans IN (SELECT ...) as a hash semi-join against the staged
        # key table, so the delete parses nothing and scans each target once.
        keys = f"SELECT orderkey FROM staging_delete_u{n}"
    else:
        delete = refresh_file(refresh_dir, f"delete.{n}")
        # dbgen delete files are "orderkey|" lines; column0 is the key.
        keys = f"SELECT column0 FROM read_csv('{delete}', delim='|', header=false)"
    return [
        f"DELETE FROM lineitem WHERE l_orderkey IN ({keys})",
        f"DELETE FROM orders WHERE o_orderkey IN ({keys})",
    ]


def staging_table_names(n):
    return (
        f"staging_orders_u{n}",
        f"staging_lineitem_u{n}",
        f"staging_delete_u{n}",
    )


def _set_cpu_execution(cur):
    """Route this cursor's statements to plain DuckDB. Tolerates a connection
    without the extension so the pure-DuckDB staging equivalence test can
    drive stage_refresh_sets directly."""
    try:
        sql(cur, "SET gpu_execution = false")
    except duckdb.CatalogException:
        pass


def stage_refresh_sets(con, refresh_dir, sets):
    """Pre-load update sets as native staging tables, before anything is timed.

    TPC-H v3.0.1 clause 2.5.3.1 explicitly permits making the RF1 rows and RF2
    delete keys available to the SUT ahead of the benchmark — only
    pre-executing the refresh functions themselves is banned — so the CSV
    parse moves here and the timed RF1/RF2 (submission to commit, clause
    5.3.7.3) become native-table DML.

    The staging tables must hold exactly what the legacy path would have
    applied: a LIMIT-0 CTAS clones each base table's exact schema and the same
    COPY statement as the unstaged RF1 fills it, so parse semantics are
    identical by construction; the delete keys use the same read_csv the
    unstaged RF2 embeds. Row counts are checked against the files here, which
    keeps power_run's post-RF1 count verification meaningful in staged mode.
    """
    cur = session_cursor(con)
    try:
        _set_cpu_execution(cur)
        start = time.perf_counter()
        for n in sets:
            orders_t, lineitem_t, delete_t = staging_table_names(n)
            for staging, base, path in (
                (orders_t, "orders", refresh_file(refresh_dir, f"orders.tbl.u{n}")),
                (
                    lineitem_t,
                    "lineitem",
                    refresh_file(refresh_dir, f"lineitem.tbl.u{n}"),
                ),
            ):
                sql(cur, f"DROP TABLE IF EXISTS {staging}")
                sql(cur, f"CREATE TABLE {staging} AS SELECT * FROM {base} LIMIT 0")
                sql(cur, f"COPY {staging} FROM '{path}' (HEADER false, DELIMITER '|')")
                rows = sql(cur, f"SELECT count(*) FROM {staging}")[0][0]
                expected = count_lines(path)
                if rows != expected:
                    raise SystemExit(
                        f"Staging {staging} holds {rows} rows but {path} has "
                        f"{expected} lines; the staged refresh would diverge "
                        "from the legacy COPY path."
                    )
            delete_path = refresh_file(refresh_dir, f"delete.{n}")
            sql(cur, f"DROP TABLE IF EXISTS {delete_t}")
            sql(
                cur,
                f"CREATE TABLE {delete_t} AS SELECT column0::BIGINT AS orderkey "
                f"FROM read_csv('{delete_path}', delim='|', header=false)",
            )
            rows = sql(cur, f"SELECT count(*) FROM {delete_t}")[0][0]
            expected = count_lines(delete_path)
            if rows != expected:
                raise SystemExit(
                    f"Staging {delete_t} holds {rows} keys but {delete_path} "
                    f"has {expected} lines."
                )
        log(
            f"Staged update set(s) {list(sets)} as native tables in "
            f"{time.perf_counter() - start:.1f}s (untimed prep)"
        )
    finally:
        cur.close()


def drop_staged_refresh_sets(con, sets):
    cur = session_cursor(con)
    try:
        _set_cpu_execution(cur)
        for n in sets:
            for t in staging_table_names(n):
                sql(cur, f"DROP TABLE IF EXISTS {t}")
    finally:
        cur.close()


@contextlib.contextmanager
def staged_refresh_tables(con, args, sets):
    """Stage the update sets around the timed phases (both ends untimed)."""
    if not sets:
        yield
        return
    stage_refresh_sets(con, args.refresh_dir, sets)
    try:
        yield
    finally:
        # Best-effort: a run that already earned its metrics must not lose
        # them to a teardown failure on a dying database.
        try:
            drop_staged_refresh_sets(con, sets)
        except Exception as e:  # noqa: BLE001 - reported, results still written
            log(f"WARNING: staging teardown failed (continuing): {e}")


def apply_refresh_write_config(cur):
    """Write-path settings for a refresh cursor, best-effort.

    enable_optimistic_write keeps large in-transaction appends flowing to disk
    instead of buffering (backported from duckdb#24194, default true in-tree —
    set explicitly so the run does not depend on the default);
    preserve_insertion_order=false frees the insert/delete pipelines to run in
    parallel. Both are global settings, but the refresh functions are the only
    writers in a run. An engine without a setting keeps its behavior.
    """
    for stmt in (
        "SET enable_optimistic_write = true",
        "SET preserve_insertion_order = false",
    ):
        try:
            sql(cur, stmt)
        except duckdb.Error as e:
            log(f"  refresh write config skipped: {stmt!r} ({e})")


def check_refresh_matches_base(cur, refresh_dir, n):
    """Fail early if update set `n` does not belong to the input database.

    The base tables and the refresh sets come from different generators, so a
    set from the wrong scale factor still parses and inserts cleanly. Comparing
    keys is not enough to catch it: orderkeys are 75% sparse and delete sets
    start at the low end, so a larger set's keys all exist in a smaller
    database too. Sizes do catch it, since each set covers 0.1% of ORDERS.
    """
    keys = (
        f"SELECT column0 FROM read_csv("
        f"'{refresh_file(refresh_dir, f'delete.{n}')}', delim='|', header=false)"
    )
    rows = sql(cur, f"SELECT count(*) FROM ({keys}) t")[0][0]
    base = sql(cur, "SELECT count(*) FROM orders")[0][0]
    expected = base / 1000.0
    if not 0.5 * expected <= rows <= 2.0 * expected:
        raise SystemExit(
            f"Update set {n} does not match --input: delete.{n} holds {rows} "
            f"keys, but ORDERS has {base} rows and each set should cover about "
            f"{expected:.0f}. Check that the database and --refresh-dir are the "
            "same scale factor."
        )
    found = sql(cur, f"SELECT count(*) FROM orders WHERE o_orderkey IN ({keys})")[0][0]
    if found != rows:
        raise SystemExit(
            f"Update set {n} does not match --input: {found} of {rows} "
            f"delete.{n} keys exist in ORDERS."
        )


def run_refresh(cur, statements, label):
    """Run one refresh function as a single transaction and return its wall time."""
    start = time.perf_counter()
    sql(cur, "BEGIN TRANSACTION")
    try:
        for stmt in statements:
            sql(cur, stmt)
        sql(cur, "COMMIT")
    except Exception:
        sql(cur, "ROLLBACK")
        raise
    elapsed = time.perf_counter() - start
    log(f"  {label}: {elapsed:.4f}s")
    return elapsed


# ---------------------------------------------------------------------------
# Query execution / validation helpers
# ---------------------------------------------------------------------------


def _is_select(stmt):
    # DuckDB's parser handles CTE SELECTs (Q15), comments and legacy Q15's
    # CREATE VIEW / SELECT / DROP sequence without mistaking writes for reads.
    return duckdb.extract_statements(stmt)[0].type == duckdb.StatementType.SELECT


def timed_query(cur, statements, timeout_s, label=None, nsys_tag=None):
    """Run one query as a single transaction; return (elapsed_s, rows).

    A query is timed end to end including its transaction, matching the
    reference harness. Read-only queries take a READ ONLY transaction; older
    template sets write q15 as a view create/select/drop trio, which needs a
    writable one. Results are fetched in full because an open result holds
    Sirius's engine-wide query lock and would stall every other stream.

    `label` names the query in Quent telemetry (otherwise every query shows as
    "unnamed_query"): `sirius_set_query_label` sets a pending label on the
    connection, consumed by the next Sirius-intercepted query — the SELECT
    below. Set before the timer starts, so it costs the metric nothing.

    `nsys_tag` (phase, qnum) brackets the query in its own nsys capture range;
    only passed by the sequential power passes (cudaProfilerStart is
    process-global, so concurrent streams must not use it). Start/stop sit
    outside the timer, but an nsys-wrapped run is an analysis run — do not
    quote its metrics as scores.
    """
    if label:
        cur.execute(f"CALL sirius_set_query_label('{label}')").fetchall()
    if nsys_tag is not None:
        _nsys_range_start(cur, *nsys_tag)
    begin = (
        "BEGIN TRANSACTION READ ONLY"
        if all(_is_select(s) for s in statements)
        else "BEGIN TRANSACTION"
    )
    timer = None
    if timeout_s:
        timer = threading.Timer(timeout_s, cur.interrupt)
        timer.daemon = True
        timer.start()
    start = time.perf_counter()
    try:
        cur.execute(begin).fetchall()
        rows = []
        for stmt in statements:
            result = cur.execute(stmt).fetchall()
            if _is_select(stmt):
                rows = result
        cur.execute("COMMIT").fetchall()
    except Exception:
        try:
            cur.execute("ROLLBACK").fetchall()
        except Exception:  # noqa: BLE001 - the original error is what matters
            pass
        raise
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()
    elapsed = time.perf_counter() - start
    # Range closes after the clock stops, so the stop call costs the timing
    # nothing. On exception the range stays open — the run is aborting anyway.
    if nsys_tag is not None:
        _nsys_range_stop(cur)
    return elapsed, rows


def stream_queries(stream, args):
    """[(qnum, [statements]), ...] in this stream's execution order.

    With fixed predicates every stream runs the same built-in SQL, permuted per
    the spec. With --vary-predicates the stream's qgen file supplies both the
    order and that stream's own substitution parameters.
    """
    if args.vary_predicates:
        return load_stream(args.query_dir, stream, args.sf)
    return [(q, [args.query_texts[f"q{q}"]]) for q in stream_order(stream)]


# Ordered record of nsys capture ranges opened by this run (--nsys-per-query).
# nsys `--capture-range=cudaProfilerApi --capture-range-end=repeat` numbers
# its reports in this same order, but MERGES adjacent ranges when stop/start
# pairs arrive faster than it can finalize a range (and can drop the last one
# at exit), then renumbers the survivors compactly — so report index N does
# NOT reliably equal manifest range N. Each entry therefore records the
# wall-clock start/stop of its capture range; prep_analysis_bundles.py joins
# surviving reports to manifest entries by these timestamps, never by index.
# Appended only from sequential code (power passes + the main thread's
# throughput interval), so no lock is needed.
_NSYS_MANIFEST = []


def _nsys_range_start(cur, phase, qnum):
    """Open a per-query nsys capture range (cudaProfilerStart is process-global,
    so this is only safe where exactly one query runs at a time)."""
    cur.execute("CALL profiler_start()").fetchall()
    # Stamped after start / before stop, so the recorded window is contained
    # in the report's actual capture window — required by the timestamp join.
    _NSYS_MANIFEST.append(
        {
            "range": len(_NSYS_MANIFEST) + 1,
            "phase": phase,
            "query": qnum,
            "start_epoch_ns": time.time_ns(),
        }
    )


def _nsys_range_stop(cur):
    _NSYS_MANIFEST[-1]["stop_epoch_ns"] = time.time_ns()
    cur.execute("CALL profiler_stop()").fetchall()


def write_nsys_manifest(run_dir):
    if not _NSYS_MANIFEST:
        return
    with open(os.path.join(run_dir, "nsys_manifest.json"), "w") as f:
        json.dump(_NSYS_MANIFEST, f, indent=2)
    log(f"nsys manifest: {len(_NSYS_MANIFEST)} capture ranges recorded")


def set_session_label(cur, label):
    """Bucket this connection's subsequent queries into their own telemetry
    query group (`{engine}-{label}`), so each benchmark phase / throughput
    stream shows up as its own group in the Quent UI. Sticky per connection.
    Tolerates an engine without `sirius_set_session_label` (pre-2026-08-11)."""
    try:
        cur.execute(f"CALL sirius_set_session_label('{label}')").fetchall()
    except duckdb.CatalogException:
        pass


def compare_rows(cpu_rows, gpu_rows):
    """Return None on match, else a description of the first difference."""
    if len(cpu_rows) != len(gpu_rows):
        return f"row count mismatch: cpu={len(cpu_rows)} gpu={len(gpu_rows)}"
    cpu_sorted = sorted(cpu_rows, key=str)
    gpu_sorted = sorted(gpu_rows, key=str)
    for i, (c, g) in enumerate(zip(cpu_sorted, gpu_sorted)):
        if not _rows_match(c, g, VALIDATION_ABS_TOL):
            return f"row {i} mismatch:\n      cpu: {c!r}\n      gpu: {g!r}"
    return None


def cpu_pass(cpu, plan, timeout_s):
    """Run the refresh-sensitive queries on a plain-DuckDB cursor; {qnum: rows}."""
    rows_by_q = {}
    for q, statements in plan:
        if q in REFRESH_INVARIANT_QUERIES:
            continue
        _, rows_by_q[q] = timed_query(cpu, statements, timeout_s)
    return rows_by_q


def validate_pass(cpu_rows_by_q, gpu_rows_by_q, label):
    """Diff stored GPU rows against the CPU rows of the same refresh state."""
    failures = {}
    for q, cpu_rows in cpu_rows_by_q.items():
        msg = compare_rows(cpu_rows, gpu_rows_by_q[q])
        if msg is None:
            log(f"  [{label}] q{q}: OK")
        else:
            failures[f"q{q}"] = msg
            log(f"  [{label}] q{q}: MISMATCH — {msg}")
    return failures


def validate_throughput(stream_rows, snapshots):
    """Match each stream's stored GPU rows against the knowledge-base snapshots.

    A throughput query stream runs concurrently with the refresh stream, so a
    query result is only pinned down to *some* committed refresh state: the
    pre-throughput baseline or the state after any RF1/RF2 commit. A result is
    valid iff it matches at least one snapshot; on failure the mismatch against
    every snapshot is kept for the report.
    """
    failures = {}
    for i, rows_by_q in sorted(stream_rows.items()):
        for q, gpu_rows in sorted(rows_by_q.items()):
            tried = {}
            for label, cpu_rows_by_q in snapshots.items():
                msg = compare_rows(cpu_rows_by_q[q], gpu_rows)
                if msg is None:
                    log(f"  [throughput] stream {i} q{q}: OK ({label})")
                    break
                tried[label] = msg
            else:
                failures[f"stream{i}_q{q}"] = tried
                log(
                    f"  [throughput] stream {i} q{q}: MISMATCH — matches none "
                    f"of {len(snapshots)} snapshots"
                )
    return failures


def _gpu_rows_path(run_dir, label):
    return os.path.join(run_dir, f"_gpu_rows_{label}.pickle")


def stash_gpu_rows(run_dir, label, rows_by_q):
    """Persist a GPU pass's rows for the deferred CPU comparison."""
    with open(_gpu_rows_path(run_dir, label), "wb") as f:
        pickle.dump(rows_by_q, f, protocol=pickle.HIGHEST_PROTOCOL)


# ---------------------------------------------------------------------------
# Stored CPU references
# ---------------------------------------------------------------------------
#
# With fixed predicates, the CPU result of every validated refresh state is a
# function of the input database, the refresh sets and the query text alone, so
# it can be computed once (--save-reference) and reused (--reference). A
# reference directory holds one <label>.pickle per state plus manifest.json,
# written last, carrying the fingerprint of what the states were built from.

REFERENCE_FORMAT = 1
REFERENCE_MANIFEST = "manifest.json"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def reference_refresh_files(throughput_streams):
    """The refresh files a reference fingerprints: set 1 plus one per stream."""
    return [
        name
        for n in range(1, throughput_streams + 2)
        for name in (f"orders.tbl.u{n}", f"lineitem.tbl.u{n}", f"delete.{n}")
    ]


def reference_fingerprint(input_path, refresh_dir, sf, plan, throughput_streams):
    """Identify the inputs a reference was built from.

    The base database is identified by size and mtime: hashing hundreds of GB
    per run would cost more than the replay it replaces, and any write to the
    file (a checkpoint included) moves its mtime. The refresh sets are small
    enough to hash.
    """
    refresh = {
        name: _sha256(refresh_file(refresh_dir, name))
        for name in reference_refresh_files(throughput_streams)
    }
    st = os.stat(input_path)
    queries = json.dumps(
        [[q, s] for q, s in plan if q not in REFRESH_INVARIANT_QUERIES]
    )
    return {
        "format": REFERENCE_FORMAT,
        "sf": sf,
        "throughput_streams": throughput_streams,
        "queries_sha256": hashlib.sha256(queries.encode()).hexdigest(),
        "input": {"size": st.st_size, "mtime_ns": st.st_mtime_ns},
        "refresh_sha256": refresh,
    }


def _reference_path(ref_dir, label):
    return os.path.join(ref_dir, f"{label}.pickle")


def save_reference_state(ref_dir, label, rows_by_q):
    os.makedirs(ref_dir, exist_ok=True)
    with open(_reference_path(ref_dir, label), "wb") as f:
        pickle.dump(rows_by_q, f, protocol=pickle.HIGHEST_PROTOCOL)


def write_reference_manifest(ref_dir, fingerprint, labels):
    tmp = os.path.join(ref_dir, REFERENCE_MANIFEST + ".tmp")
    with open(tmp, "w") as f:
        json.dump({"fingerprint": fingerprint, "labels": labels}, f, indent=2)
    os.replace(tmp, os.path.join(ref_dir, REFERENCE_MANIFEST))
    log(f"Reference written to {ref_dir} ({len(labels)} states)")


def load_reference_manifest(ref_dir):
    """Read a reference's manifest and check that every state it needs is there.

    Runs before the benchmark, so an incomplete reference is rejected before
    any timing instead of after it.
    """
    path = os.path.join(ref_dir, REFERENCE_MANIFEST)
    try:
        with open(path) as f:
            manifest = json.load(f)
        streams = manifest["fingerprint"]["throughput_streams"]
        listed = set(manifest["labels"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"--reference: unreadable {path}: {e}") from None
    needed = {"after_rf1", "after_rf2"}
    if streams:
        needed |= set(throughput_snapshot_labels(streams))
    missing = sorted(
        label
        for label in needed | listed
        if label not in listed or not os.path.isfile(_reference_path(ref_dir, label))
    )
    if missing:
        raise SystemExit(f"--reference: {ref_dir} is missing states {missing}")
    return manifest


def load_reference_state(ref_dir, label):
    with open(_reference_path(ref_dir, label), "rb") as f:
        return pickle.load(f)


def throughput_snapshot_labels(throughput_streams):
    """Knowledge-base states after the power run: baseline, then each commit."""
    labels = ["baseline"]
    for pair in range(1, throughput_streams + 1):
        n = pair + 1  # set 1 belongs to the power run
        labels += [f"after_rf1_set{n}", f"after_rf2_set{n}"]
    return labels


def reference_rejection(reason, throughput_streams):
    """A verdict failing every state a rejected reference would have checked."""
    log(f"  {reason}")
    verdict = {label: {"reference": reason} for label in ("after_rf1", "after_rf2")}
    if throughput_streams:
        verdict["throughput"] = {"reference": reason}
    return verdict


def reference_validation(args, run_dir, throughput_streams):
    """Diff the stashed GPU rows against a stored reference; no CPU replay.

    Returns the same verdict shape as deferred_validation. A reference that
    was built from different inputs, or that fails to load, fails validation
    instead of passing it; the timings are measured by now, so the run still
    writes its scores.
    """
    log(f"=== Validation: stored CPU reference {args.reference} ===")
    try:
        return _compare_with_reference(args, run_dir, throughput_streams)
    # SystemExit too: helpers such as refresh_file exit on a missing file.
    except (Exception, SystemExit) as e:  # noqa: BLE001 - a validation failure
        return reference_rejection(f"reference unreadable: {e}", throughput_streams)


def _compare_with_reference(args, run_dir, throughput_streams):
    ref_dir = args.reference

    stored = args.reference_manifest["fingerprint"]
    plan = stream_queries(0, args)
    if throughput_streams and throughput_streams != stored["throughput_streams"]:
        return reference_rejection(
            f"reference covers {stored['throughput_streams']} throughput "
            f"streams, run has {throughput_streams}",
            throughput_streams,
        )
    current = reference_fingerprint(
        args.input, args.refresh_dir, args.sf, plan, stored["throughput_streams"]
    )
    if current != stored:
        diff = sorted(
            k for k in stored.keys() | current.keys() if stored.get(k) != current.get(k)
        )
        return reference_rejection(
            f"fingerprint mismatch in {diff}; rebuild with --save-reference",
            throughput_streams,
        )

    verdict = {}
    for label in ("after_rf1", "after_rf2"):
        rows_path = _gpu_rows_path(run_dir, label)
        if not os.path.exists(rows_path):
            continue
        with open(rows_path, "rb") as f:
            gpu_rows = pickle.load(f)
        verdict[label] = validate_pass(
            load_reference_state(ref_dir, label), gpu_rows, label.replace("_", " ")
        )
    tp_rows_path = _gpu_rows_path(run_dir, "throughput")
    if throughput_streams and os.path.exists(tp_rows_path):
        snapshots = {
            label: load_reference_state(ref_dir, label)
            for label in throughput_snapshot_labels(throughput_streams)
        }
        with open(tp_rows_path, "rb") as f:
            stream_rows = pickle.load(f)
        verdict["throughput"] = validate_throughput(stream_rows, snapshots)
    return verdict


def deferred_validation(args, run_dir, throughput_streams):
    """Diff the stored GPU rows against pure DuckDB, in a fresh process.

    With throughput_streams > 0 the worker also builds the throughput knowledge
    base: after the power replay it re-runs the N throughput RF1/RF2 pairs,
    snapshotting the CPU results after the baseline and each commit, and matches
    every stream's stashed GPU rows against those 2N+1 snapshots.

    Validation cannot share a process with the pinned run. Sirius's host pool
    is a growing pool allocator, so unpinning returns blocks to the pool rather
    than to the OS, and DuckDB sizes its own memory_limit from total system RAM
    with no knowledge of what Sirius holds. At SF1000 that means a CPU-side q9
    allocates into a machine that is already 320 GB spoken for and gets
    OOM-killed. A fresh interpreter that never loads the extension starts with
    the machine to itself.

    The cost of leaving the process is that the refreshed state goes with it:
    RF1/RF2 are committed but never checkpointed, so a new process reading the
    same file would see the pre-refresh image. The worker therefore replays the
    refresh functions on its own copy of the base database, reproducing the
    post-RF1 and post-RF2 states the GPU was measured against. It runs after
    the pinned phases have deleted their scratch copy, so peak disk is
    unchanged.
    """
    spec = {
        "input": args.input,
        "refresh_dir": args.refresh_dir,
        "run_dir": run_dir,
        "scratch": os.path.join(run_dir, "bench_validate.duckdb"),
        "sf": args.sf,
        "vary_predicates": args.vary_predicates,
        "query_dir": args.query_dir,
        "query_timeout": args.query_timeout,
        "keep_scratch_db": args.keep_scratch_db,
        "throughput_streams": throughput_streams,
        "save_reference": args.save_reference,
    }
    spec_path = os.path.join(run_dir, "_validate_spec.json")
    with open(spec_path, "w") as f:
        json.dump(spec, f)

    log("=== Validation: pure DuckDB, refresh functions replayed (untimed) ===")
    env = dict(os.environ)
    env.pop("SIRIUS_CONFIG_FILE", None)  # nothing here should load the extension
    proc = subprocess.run(
        [
            sys.executable,
            os.path.abspath(__file__),
            "--validate-worker",
            spec_path,
            "--sf",  # required by the parser; the worker reads the spec instead
            str(args.sf),
        ],
        env=env,
    )
    verdict_path = os.path.join(run_dir, "_validate_verdict.json")
    if not os.path.exists(verdict_path):
        return {
            "after_rf1": {"worker": f"no verdict (exit {proc.returncode})"},
            "after_rf2": {},
        }
    with open(verdict_path) as f:
        return json.load(f)


def validation_worker(spec_path):
    """Child-process entry point: replay the refreshes, diff GPU rows vs CPU."""
    with open(spec_path) as f:
        spec = json.load(f)
    run_dir = spec["run_dir"]
    plan = stream_queries(
        0,
        argparse.Namespace(
            vary_predicates=spec["vary_predicates"],
            query_dir=spec["query_dir"],
            sf=spec["sf"],
            query_texts=queries_for_scale_factor(spec["sf"]),
        ),
    )
    scratch = spec["scratch"]
    tp_streams = spec.get("throughput_streams", 0)
    ref_dir = spec.get("save_reference")
    if ref_dir:
        # Fingerprint the input before the copy, the state the replay starts from.
        fingerprint = reference_fingerprint(
            spec["input"], spec["refresh_dir"], spec["sf"], plan, tp_streams
        )
    copy_database(spec["input"], scratch)
    verdict = {}
    saved = []

    def snapshot(label):
        rows = cpu_pass(cur, plan, spec["query_timeout"])
        if ref_dir:
            save_reference_state(ref_dir, label, rows)
            saved.append(label)
        return rows

    con = duckdb.connect(scratch)
    try:
        cur = con.cursor()
        limit = cur.execute("SELECT current_setting('memory_limit')").fetchone()[0]
        log(f"  DuckDB memory_limit: {limit} (whole machine; no pinned pool held)")
        cpu_rows = None
        for label, refresh in (
            ("after_rf1", rf1_statements(spec["refresh_dir"], 1)),
            ("after_rf2", rf2_statements(spec["refresh_dir"], 1)),
        ):
            run_refresh(cur, refresh, label.upper().replace("AFTER_", ""))
            rows_path = _gpu_rows_path(run_dir, label)
            if not ref_dir and not os.path.exists(rows_path):
                cpu_rows = None
                continue
            cpu_rows = snapshot(label)
            if os.path.exists(rows_path):
                with open(rows_path, "rb") as f:
                    gpu_rows = pickle.load(f)
                verdict[label] = validate_pass(
                    cpu_rows, gpu_rows, label.replace("_", " ")
                )
        tp_rows_path = _gpu_rows_path(run_dir, "throughput")
        if tp_streams and (ref_dir or os.path.exists(tp_rows_path)):
            # Knowledge base: the CPU results at every state a concurrent
            # stream could have observed — the post-power baseline (the state
            # this connection is in right now, RF1/RF2 of set 1 applied, so
            # the post-RF2 rows when those were computed) plus each RF1/RF2
            # commit of the throughput refresh stream.
            log(
                f"=== Throughput knowledge base: baseline + {2 * tp_streams} "
                "refresh states ==="
            )
            if cpu_rows is None:
                snapshots = {"baseline": snapshot("baseline")}
            else:
                snapshots = {"baseline": cpu_rows}
                if ref_dir:
                    save_reference_state(ref_dir, "baseline", cpu_rows)
                    saved.append("baseline")
            for pair in range(1, tp_streams + 1):
                n = pair + 1  # set 1 belongs to the power run
                for rf_label, statements in (
                    (f"after_rf1_set{n}", rf1_statements(spec["refresh_dir"], n)),
                    (f"after_rf2_set{n}", rf2_statements(spec["refresh_dir"], n)),
                ):
                    run_refresh(cur, statements, rf_label)
                    snapshots[rf_label] = snapshot(rf_label)
            if os.path.exists(tp_rows_path):
                with open(tp_rows_path, "rb") as f:
                    stream_rows = pickle.load(f)
                verdict["throughput"] = validate_throughput(stream_rows, snapshots)
        if ref_dir:
            write_reference_manifest(ref_dir, fingerprint, saved)
    finally:
        con.close()
        if not spec["keep_scratch_db"]:
            for f in (scratch, scratch + ".wal"):
                if os.path.exists(f):
                    os.remove(f)
    with open(os.path.join(run_dir, "_validate_verdict.json"), "w") as f:
        json.dump(verdict, f)


def table_counts(cpu):
    return {
        t: sql(cpu, f"SELECT count(*) FROM {t}")[0][0] for t in ("orders", "lineitem")
    }


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def write_result(run_dir, phase, qnum, name, rows):
    qdir = os.path.join(run_dir, phase, f"q{qnum}")
    os.makedirs(qdir, exist_ok=True)
    with open(os.path.join(qdir, name), "w") as f:
        for row in rows:
            f.write(repr(row) + "\n")


# ---------------------------------------------------------------------------
# Connection / database handling
# ---------------------------------------------------------------------------


def copy_database(src, dst):
    log(f"Copying {src} -> {dst}")
    for stale in (dst, dst + ".wal"):
        if os.path.exists(stale):
            os.remove(stale)
    shutil.copy2(src, dst)
    _evict_page_cache(dst, dirty=True)
    _evict_page_cache(src, dirty=False)


def _evict_page_cache(path, dirty):
    """Drop a file's page cache before LOADing Sirius.

    On coherent-memory hosts (GB300) the copy's pages land partly on the GPU's
    NUMA node and block the RMM pool allocation at extension load. The data is
    re-read once for the pin and served from Sirius memory afterwards, so the
    cache buys nothing. Dirty pages can't be dropped, hence the fsync first.
    """
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            if dirty:
                os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError as e:
        log(f"  page-cache eviction skipped for {path}: {e}")


def load_pin_layout(path):
    """Parse and validate a --pin-layout JSON file.

    The file is a list of pin entries: {"name": <pin name>, "tier": "gpu"|"host",
    "cols": [...]} with optional "exclude": [...] subtracted from the table's
    union columns when "cols" is omitted. The pin name doubles as the duckdb
    table reference, so a second entry over the same table uses a qualified name
    ("main.orders") — scan matching is by table identity + column superset, not
    by name. This is how one table's columns are tiered differently (the SF1000
    layout keeps orders GPU-compressed but banishes o_comment to a host entry).

    Every column the 22 queries read must be pinned in some entry, otherwise
    that table's scans silently fall through to disk — validated here.
    """
    with open(path) as f:
        entries = json.load(f)
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"--pin-layout {path}: expected a non-empty JSON list")
    union = union_columns_by_table()
    covered = {t: set() for t in union}
    resolved = []
    for e in entries:
        name = e["name"]
        tier = e["tier"]
        if tier not in ("gpu", "host"):
            raise SystemExit(f"--pin-layout entry '{name}': tier must be gpu|host")
        table = name.split(".")[-1]
        if table not in union:
            raise SystemExit(f"--pin-layout entry '{name}': unknown TPC-H table")
        cols = e.get("cols")
        if cols is None:
            cols = [c for c in union[table] if c not in set(e.get("exclude", ()))]
        unknown = set(cols) - set(union[table])
        if unknown:
            raise SystemExit(
                f"--pin-layout entry '{name}': column(s) {sorted(unknown)} are "
                "not referenced by any TPC-H query (not in the pinnable union)"
            )
        covered[table].update(cols)
        resolved.append({"name": name, "tier": tier, "cols": cols})
    missing = {
        t: sorted(set(union[t]) - covered[t])
        for t in union
        if set(union[t]) - covered[t]
    }
    if missing:
        raise SystemExit(
            f"--pin-layout {path} does not cover every queried column; scans "
            f"would fall through to disk. Missing: {missing}"
        )
    return resolved


def open_benchmark_db(
    scratch_db,
    pin_tier,
    compression_plan_dir=None,
    pin_layout=None,
    duckdb_memory_limit="32GB",
):
    """Connect writable, LOAD Sirius, CHECKPOINT, pin the TPC-H tables.

    DuckDB sizes its default memory_limit from total system RAM with no
    knowledge of what Sirius holds; in this process the Sirius host pool
    (hundreds of GB at SF1000) and the GPU pool already own most of the
    machine. Pin materialization streams the whole working set through
    DuckDB's buffer manager, which caches up to that oversized limit — at
    SF1000 the kernel OOM-kills the process mid-run. The benchmark connection
    therefore gets an explicit small limit; refresh DML and count(*) checks
    stream fine within it. (The validation child is separate by design: it
    runs with no pinned pools and sizes itself for CPU-side queries.)
    """
    con = duckdb.connect(scratch_db, config={"allow_unsigned_extensions": "true"})
    if duckdb_memory_limit:
        sql(con, f"SET memory_limit = '{duckdb_memory_limit}'")
        log(f"DuckDB memory_limit set to {duckdb_memory_limit}")
    log(f"Loading Sirius extension from {EXTENSION_PATH}")
    sql(con, f"LOAD '{EXTENSION_PATH}'")
    sql(con, "CHECKPOINT")
    # Whether pins are compressed at all is the engine's setting
    # (pin_table_compression, on by default; the --config YAML or SIRIUS_PRE_SQL
    # can turn it off). The runner only points pin_table at plan files.
    if compression_plan_dir:
        log(f"Simpatico pin compression plans: {compression_plan_dir}")
        sql(
            con,
            f"SET pin_table_input_compression_plan_dir = '{compression_plan_dir}'",
        )
    pre_sql = os.environ.get("SIRIUS_PRE_SQL", "").strip()
    _SESSION_SQL[:] = [s.strip() for s in pre_sql.split(";") if s.strip()]
    if _SESSION_SQL:
        # Same contract as performance_test.py: engine settings applied after
        # LOAD, before any pin — e.g. expression_evaluator_strategy = 'ast_jit'.
        # session_cursor repeats them on every cursor the phases open.
        log(f"Executing SIRIUS_PRE_SQL: {pre_sql}")
        for stmt in _SESSION_SQL:
            sql(con, stmt)
    if pin_layout is not None:
        # Mixed-tier layout: each entry names its own tier and column set (see
        # load_pin_layout). Refreshed rows still land in the insert delta /
        # delete mask over these entries, so RF1/RF2 stay visible on the GPU.
        for e in pin_layout:
            col_literals = ",".join(f"'{c}'" for c in e["cols"])
            log(f"  Pinning {e['name']} ({len(e['cols'])} cols, tier={e['tier']})")
            sql(
                con,
                f"CALL pin_table(format='duckdb', name='{e['name']}', "
                f"tier='{e['tier']}', cols=[{col_literals}])",
            )
    elif pin_tier != "none":
        # Pin once up front, with only the columns the 22 queries actually read
        # (their union). Pinning whole tables also loads columns no TPC-H query
        # ever references — ps_comment, l_comment, o_clerk, p_comment — and at
        # SF1000 partsupp alone then needs >76 GB against a 471 GB host pool,
        # which does not fit. Refreshed rows land in the insert delta / delete
        # mask over these same columns, so RF1/RF2 stay visible on the GPU.
        for t, cols in union_columns_by_table().items():
            col_literals = ",".join(f"'{c}'" for c in cols)
            log(f"  Pinning {t} ({len(cols)} cols, tier={pin_tier})")
            sql(
                con,
                f"CALL pin_table(format='duckdb', name='{t}', "
                f"tier='{pin_tier}', cols=[{col_literals}])",
            )
    return con


def close_benchmark_db(con, pin_tier, pin_layout=None, close=True):
    try:
        if pin_layout is not None:
            for e in pin_layout:
                sql(con, f"CALL unpin_table('{e['name']}')")
        elif pin_tier != "none":
            for t in TPCH_TABLES:
                sql(con, f"CALL unpin_table('{t}')")
    finally:
        if close:
            con.close()


_PIN_COVERAGE = re.compile(r"\] pin '(.*)': (\d+)/(\d+) chunk\(s\) compressed")
_PIN_SIZE_SKIP = re.compile(
    r"\[pin_table\] '(.*)': about \d+ bytes uncompressed, below the \d+ bytes "
    r"automatic compression needs; pinning uncompressed"
)


def pin_compression_counts(log_dir, timeout_s=10.0):
    """Count compressed pins and completed pins skipped by the automatic table-size gate.

    Each record is written when its CALL pin_table finishes materializing, but the
    log sink may flush late; poll briefly before concluding zero.
    """

    def scan():
        found = 0
        size_skips = Counter()
        uncompressed = Counter()
        for name in os.listdir(log_dir):
            if not name.endswith(".log"):
                continue
            with open(os.path.join(log_dir, name), errors="replace") as f:
                for line in f:
                    match = _PIN_COVERAGE.search(line)
                    if match:
                        name, compressed, total = match.groups()
                        found += int(compressed) > 0
                        if int(compressed) == 0 and int(total) > 0:
                            uncompressed[name] += 1
                    skip = _PIN_SIZE_SKIP.search(line)
                    if skip:
                        size_skips[skip.group(1)] += 1
        return found, sum((size_skips & uncompressed).values())

    deadline = time.time() + timeout_s
    counts = scan()
    while counts[0] == 0 and time.time() < deadline:
        time.sleep(0.5)
        counts = scan()
    return counts


# Connections deliberately kept open by --rollback-scratch (see benchmark_db);
# _rollback_exit's os._exit prevents their destructors from checkpointing.
_ROLLBACK_KEEPALIVE = []
# Absolute scratch path once a --rollback-scratch connection is open (armed);
# None otherwise. Read by _rollback_exit on every exit path, including crashes.
_ROLLBACK_SCRATCH = None


def _rollback_exit(code):
    """End a --rollback-scratch run without a clean DuckDB shutdown.

    A clean close (or interpreter teardown of the kept-alive connection)
    force-checkpoints the WAL into the base file, consuming the scratch.
    os._exit skips both; the caller then deletes <scratch>.wal and the scratch
    is content-pristine for the next offset-0 run. No-op unless armed.
    """
    scratch = _ROLLBACK_SCRATCH
    if scratch is None:
        return
    log(
        f"rollback-scratch: exiting without close; delete {scratch}.wal "
        "to finish the restore (run-power.sh ROLLBACK=1 does this)"
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


@contextlib.contextmanager
def benchmark_db(args, run_dir, filename):
    """Copy the base DB into run_dir, open it with the TPC-H tables pinned, and
    unpin/close/delete the copy on exit."""
    global _ROLLBACK_SCRATCH
    if args.scratch_db:
        # Reuse a pristine copy from a previous attempt instead of re-copying
        # ~SF GB (the copy takes ~15 min at SF1000, a long window for another
        # workload to grab the GPU before our pool reservation). The file is
        # consumed exactly like the internal copy: mutated by RF1/RF2 and
        # deleted at the end unless --keep-scratch-db.
        scratch = os.path.abspath(args.scratch_db)
        if not os.path.isfile(scratch):
            raise SystemExit(f"--scratch-db {scratch} does not exist")
        if os.path.getsize(scratch) != os.path.getsize(args.input):
            if args.update_set_offset == 0 and not args.rollback_scratch:
                raise SystemExit(
                    f"--scratch-db {scratch} differs in size from --input; it is "
                    "not a pristine copy (was it mutated by an earlier run?). "
                    "An evolved database (clause 2.8) needs --update-set-offset, "
                    "or use --rollback-scratch runs which keep it content-pristine."
                )
            drift = os.path.getsize(scratch) - os.path.getsize(args.input)
            if args.rollback_scratch and args.update_set_offset == 0:
                # Rolled-back runs leave the file content-pristine but a little
                # larger each time: DuckDB's optimistic writer puts bulk row
                # groups straight into base blocks, and discarding the WAL
                # orphans them (never reclaimed, never read). Re-copy when the
                # drift gets large.
                log(f"Rollback scratch: {drift:+d} bytes of orphaned-block drift")
            else:
                log(
                    f"Evolved scratch (clause 2.8): size differs from pristine input "
                    f"by {drift:+d} bytes"
                )
        log(f"Reusing scratch copy {scratch} (skipping copy; it will be mutated)")
        _evict_page_cache(scratch, dirty=False)
    else:
        scratch = os.path.join(run_dir, filename)
        copy_database(args.input, scratch)
    con = open_benchmark_db(
        scratch,
        args.pin,
        args.compression_plan_dir,
        args.pin_layout_entries,
        args.duckdb_memory_limit,
    )
    if args.rollback_scratch:
        # Keep every refresh mutation out of the base file so deleting the .wal
        # restores the scratch: no auto-checkpoint mid-run, and no WAL-bypass
        # for large writes (below the skip threshold DuckDB checkpoints big
        # transactions straight into the base on commit). Database-scoped, so
        # the refresh stream's connections inherit them. The matching "no clean
        # close" half lives in _rollback_exit — DuckDB force-checkpoints the
        # WAL on shutdown and has no opt-out.
        for stmt in (
            "SET checkpoint_threshold='1TB'",
            "SET wal_autocheckpoint='1TB'",
            f"SET auto_checkpoint_skip_wal_threshold={1 << 40}",
        ):
            sql(con, stmt)
        _ROLLBACK_SCRATCH = scratch
        log("Rollback scratch armed: WAL-only mutations, restore = delete .wal")
    try:
        if args.pin != "none":
            # Reported, not enforced: compression is the engine's choice.
            compressed, skipped = pin_compression_counts(os.environ["SIRIUS_LOG_DIR"])
            args.pins_compressed = compressed
            if compressed:
                log(f"Simpatico engaged: {compressed} pinned table(s) compressed")
            elif skipped:
                log(
                    f"Simpatico: no pinned table compressed ({skipped} skipped by the "
                    "automatic table-size gate)"
                )
            else:
                log(
                    "Simpatico: no pinned table compressed (pin_table_compression "
                    "off, or see the sirius log for '[pin_table]' warnings)"
                )
        yield con
    finally:
        # Cleanup must not destroy results already earned: if the database died
        # mid-run (e.g. fatal IO error), unpin/close raises here — and an
        # exception escaping this finally would discard the power metrics and
        # skip validation. Log and continue instead.
        try:
            close_benchmark_db(
                con, args.pin, args.pin_layout_entries, close=not args.rollback_scratch
            )
        except Exception as e:  # noqa: BLE001 - reported, run results still written
            log(f"WARNING: unpin/close failed (continuing to metrics/validation): {e}")
        if args.rollback_scratch:
            # The connection must never be closed (close force-checkpoints the
            # WAL into the base); keep it alive until _rollback_exit's os._exit
            # skips interpreter teardown and destructors.
            _ROLLBACK_KEEPALIVE.append(con)
        if not args.keep_scratch_db:
            for f in (scratch, scratch + ".wal"):
                if os.path.exists(f):
                    os.remove(f)


# ---------------------------------------------------------------------------
# Power run
# ---------------------------------------------------------------------------


def geomean(values):
    return math.exp(sum(math.log(max(v, 1e-9)) for v in values) / len(values))


def clamp_query_times(query_times):
    """Raise query times below slowest/1000 up to that floor (clause 5.4.1.4).

    Power@Size is a geometric mean, so one very fast query would otherwise pull
    it up without bound. The spec caps the spread at 1000:1. Returns the
    adjusted times and how many changed; below a 1000:1 spread nothing does.
    """
    if not query_times:
        return query_times, 0
    floor = max(query_times.values()) / 1000.0
    adjusted = {q: max(t, floor) for q, t in query_times.items()}
    changed = sum(1 for q, t in query_times.items() if adjusted[q] != t)
    return adjusted, changed


def power_run(con, args, run_dir, writer):
    plan = stream_queries(0, args)
    gpu = session_cursor(con)
    cpu = session_cursor(con)
    rf = session_cursor(con)
    try:
        sql(gpu, "SET gpu_execution = true")
        sql(cpu, "SET gpu_execution = false")
        sql(rf, "SET gpu_execution = false")
        if args.refresh_write_config:
            apply_refresh_write_config(rf)

        def timed_pass(phase, result_name):
            times, rows_by_q = {}, {}
            set_session_label(gpu, phase)
            for q, statements in plan:
                elapsed, rows = timed_query(
                    gpu,
                    statements,
                    args.query_timeout,
                    label=f"q{q:02d}",
                    nsys_tag=(phase, q) if args.nsys_per_query else None,
                )
                times[q], rows_by_q[q] = elapsed, rows
                with _write_lock:
                    writer.writerow([phase, 0, f"q{q}", f"{elapsed:.6f}"])
                write_result(run_dir, "power", q, result_name, rows)
                log(f"  q{q}: {elapsed:.4f}s ({len(rows)} rows)")
            return times, rows_by_q

        power_set = args.update_set_offset + 1
        check_refresh_matches_base(cpu, args.refresh_dir, power_set)
        counts_base = table_counts(cpu)
        log(f"Base counts: {counts_base}")

        if args.warmup_pass:
            # The clean pass doubles as the first pass over freshly pinned,
            # freshly decompressed data, so it absorbs first-touch and JIT
            # costs -- which land on whichever queries happen to run early and
            # show up as bogus negative delta overhead. Burn one discarded pass
            # so `clean` is a warm baseline and postRF1 - clean is really RF1.
            log("=== Power: warm-up pass (discarded; not timed, not in any metric) ===")
            set_session_label(gpu, "warmup")
            for _q, statements in plan:
                timed_query(
                    gpu,
                    statements,
                    args.query_timeout,
                    label=f"q{_q:02d}",
                    nsys_tag=("warmup", _q) if args.nsys_per_query else None,
                )

        t_clean = {}
        if args.baseline_pass:
            log("=== Power: clean pass (pre-refresh baseline; not in Power@Size) ===")
            t_clean, _ = timed_pass("power_clean", "result_clean.txt")

        log("=== Power: RF1 (insert update set 1) ===")
        t_rf1 = run_refresh(
            rf,
            rf1_statements(args.refresh_dir, power_set, args.staged_refresh),
            "RF1",
        )
        with _write_lock:
            writer.writerow(["power", 0, "rf1", f"{t_rf1:.6f}"])

        counts_rf1 = table_counts(cpu)
        expected_orders = count_lines(
            refresh_file(args.refresh_dir, f"orders.tbl.u{power_set}")
        )
        expected_lineitem = count_lines(
            refresh_file(args.refresh_dir, f"lineitem.tbl.u{power_set}")
        )
        counts_ok = (
            counts_rf1["orders"] == counts_base["orders"] + expected_orders
            and counts_rf1["lineitem"] == counts_base["lineitem"] + expected_lineitem
        )
        log(f"Counts after RF1: {counts_rf1} (as expected: {counts_ok})")

        log("=== Power: query stream 0 (timed; feeds Power@Size) ===")
        t_p0, rows_p0 = timed_pass("power", "result_postrf1.txt")

        validation = {"counts_after_rf1_ok": counts_ok}
        if args.validation:
            stash_gpu_rows(run_dir, "after_rf1", rows_p0)

        log("=== Power: RF2 (delete update set 1) ===")
        t_rf2 = run_refresh(
            rf,
            rf2_statements(args.refresh_dir, power_set, args.staged_refresh),
            "RF2",
        )
        with _write_lock:
            writer.writerow(["power", 0, "rf2", f"{t_rf2:.6f}"])

        counts_rf2 = table_counts(cpu)
        expected_deletes = count_lines(
            refresh_file(args.refresh_dir, f"delete.{power_set}")
        )
        counts_ok = (
            counts_rf2["orders"] == counts_rf1["orders"] - expected_deletes
            and counts_rf2["lineitem"] < counts_rf1["lineitem"]
        )
        validation["counts_after_rf2_ok"] = counts_ok
        log(f"Counts after RF2: {counts_rf2} (as expected: {counts_ok})")

        log("=== Power: post-RF2 pass (delete mask active; not in Power@Size) ===")
        t_p2, rows_p2 = timed_pass("power_postrf2", "result_postrf2.txt")

        if args.validation:
            stash_gpu_rows(run_dir, "after_rf2", rows_p2)
            log(
                "Validation deferred to a pure-DuckDB pass after the pinned "
                "phases release the GPU and host pools"
            )

        metric_times, clamped = clamp_query_times(t_p0)
        if clamped:
            log(
                f"Clamped {clamped} query time(s) up to "
                f"{max(t_p0.values()) / 1000.0:.6f}s (1000:1 spread limit)"
            )
        power_at_size = (
            3600.0 * args.sf / geomean(list(metric_times.values()) + [t_rf1, t_rf2])
        )
        log(f"Power@Size = {power_at_size:.2f}")
        return {
            "power_at_size": power_at_size,
            "clamped_query_times": clamped,
            "t_rf1": t_rf1,
            "t_rf2": t_rf2,
            "query_times_stream0": {f"q{q}": t for q, t in t_p0.items()},
            "clean_times": {f"q{q}": t for q, t in t_clean.items()},
            "postrf2_times": {f"q{q}": t for q, t in t_p2.items()},
            "counts": {
                "base": counts_base,
                "after_rf1": counts_rf1,
                "after_rf2": counts_rf2,
            },
            "validation": validation,
        }
    finally:
        for c in (gpu, cpu, rf):
            c.close()


# ---------------------------------------------------------------------------
# Throughput run
# ---------------------------------------------------------------------------


def throughput_run(con, args, run_dir, writer, streams):
    check_cur = session_cursor(con)
    sql(check_cur, "SET gpu_execution = false")
    try:
        check_refresh_matches_base(
            check_cur, args.refresh_dir, args.update_set_offset + 2
        )
    finally:
        check_cur.close()

    barrier = threading.Barrier(streams + 2)  # N query + 1 refresh + main
    errors = []
    stream_times = {i: {} for i in range(1, streams + 1)}
    stream_rows = {i: {} for i in range(1, streams + 1)}
    stream_elapsed = {}
    refresh_times = []

    def fail(label, e):
        """Record a worker failure and release everyone waiting on the barrier.

        Setup runs inside the guard because a worker that dies before
        barrier.wait() never arrives, and a no-show does not break a barrier:
        the remaining parties would wait forever. Catch BaseException because
        stream_queries raises SystemExit, which is not an Exception.
        """
        errors.append(f"{label}: {e}")
        log(f"  [{label}] FAILED: {e}")
        barrier.abort()

    def query_stream(i):
        cur = None
        try:
            cur = session_cursor(con)
            sql(cur, "SET gpu_execution = true")
            set_session_label(cur, f"tput_s{i}")
            plan = stream_queries(i, args)
            barrier.wait()
            start = time.perf_counter()
            for q, statements in plan:
                elapsed, rows = timed_query(
                    cur, statements, args.query_timeout, label=f"q{q:02d}"
                )
                stream_times[i][f"q{q}"] = elapsed
                if args.throughput_validation and q not in REFRESH_INVARIANT_QUERIES:
                    stream_rows[i][q] = rows
                with _write_lock:
                    writer.writerow(["throughput", i, f"q{q}", f"{elapsed:.6f}"])
                log(f"  [stream {i}] q{q}: {elapsed:.4f}s")
            stream_elapsed[i] = time.perf_counter() - start
        except threading.BrokenBarrierError:
            pass  # another worker failed and reported the cause
        except BaseException as e:  # noqa: BLE001 - reported after join
            fail(f"query stream {i}", e)
        finally:
            if cur is not None:
                cur.close()

    def refresh_stream():
        cur = None
        try:
            cur = session_cursor(con)
            sql(cur, "SET gpu_execution = false")
            if args.refresh_write_config:
                apply_refresh_write_config(cur)
            barrier.wait()
            for pair in range(1, streams + 1):
                # set offset+1 belongs to the power run
                n = args.update_set_offset + pair + 1
                t1 = run_refresh(
                    cur,
                    rf1_statements(args.refresh_dir, n, args.staged_refresh),
                    f"RF1(set {n})",
                )
                t2 = run_refresh(
                    cur,
                    rf2_statements(args.refresh_dir, n, args.staged_refresh),
                    f"RF2(set {n})",
                )
                refresh_times.append({"set": n, "rf1": t1, "rf2": t2})
                with _write_lock:
                    writer.writerow(
                        ["throughput", "refresh", f"rf1_set{n}", f"{t1:.6f}"]
                    )
                    writer.writerow(
                        ["throughput", "refresh", f"rf2_set{n}", f"{t2:.6f}"]
                    )
        except threading.BrokenBarrierError:
            pass  # another worker failed and reported the cause
        except BaseException as e:  # noqa: BLE001 - reported after join
            fail("refresh stream", e)
        finally:
            if cur is not None:
                cur.close()

    threads = [
        threading.Thread(target=query_stream, args=(i,), name=f"stream-{i}")
        for i in range(1, streams + 1)
    ]
    threads.append(threading.Thread(target=refresh_stream, name="refresh"))
    log(f"=== Throughput: {streams} query streams + 1 refresh stream ===")
    # Per-query nsys ranges cannot interleave across concurrent streams
    # (cudaProfilerStart/Stop is process-global), so the throughput phase gets
    # ONE range spanning the whole measurement interval instead.
    nsys_cur = None
    if args.nsys_per_query:
        nsys_cur = session_cursor(con)
        _nsys_range_start(nsys_cur, "throughput_interval", 0)
    for t in threads:
        t.start()
    try:
        barrier.wait()
    except threading.BrokenBarrierError:
        pass  # a worker failed before starting; the error is raised after join
    start = time.perf_counter()
    for t in threads:
        t.join()
    interval = time.perf_counter() - start
    if nsys_cur is not None:
        _nsys_range_stop(nsys_cur)
        nsys_cur.close()

    if errors:
        raise RuntimeError("throughput run failed:\n  " + "\n  ".join(errors))

    if args.throughput_validation:
        # Written while the pinned benchmark process is still alive, so the
        # deferred extension-free worker can read it after this process has
        # released the Sirius pools.
        stash_gpu_rows(run_dir, "throughput", stream_rows)

    throughput_at_size = streams * 22 * 3600.0 / interval * args.sf
    log(
        f"Throughput@Size = {throughput_at_size:.2f} "
        f"(measurement interval {interval:.2f}s)"
    )
    return {
        "throughput_at_size": throughput_at_size,
        "streams": streams,
        "measurement_interval_s": interval,
        "per_stream_times": {str(i): stream_times[i] for i in stream_times},
        "per_stream_elapsed_s": {str(i): stream_elapsed.get(i) for i in stream_times},
        "refresh_times": refresh_times,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def write_summary(run_dir, args, streams, power, throughput, qphh):
    lines = []
    out = lines.append
    out("=" * 72)
    predicates = "qgen" if args.vary_predicates else "fixed"
    pin_label = ("layout" if args.pin_layout_entries else args.pin) + (
        "+simpatico" if args.pins_compressed else ""
    )
    refresh_label = "staged" if args.staged_refresh else "legacy"
    out(
        f"  TPC-H Power / Throughput — Sirius   "
        f"(SF{args.sf:g}, pin={pin_label}, predicates={predicates}, "
        f"refresh={refresh_label})"
    )
    out("=" * 72)
    if power:
        out("")
        out(
            f"{'Query':<7} | {'clean':>9} | {'post-RF1':>9} | {'post-RF2':>9}"
            f" | {'delta oh':>9} | {'mask oh':>9}"
        )
        out("-" * 66)

        def fmt(v):
            return f"{v:.3f}s" if v is not None else "-"

        clean = power["clean_times"]
        p0 = power["query_times_stream0"]
        p2 = power["postrf2_times"]
        for q in stream_order(0):
            key = f"q{q}"
            c = clean.get(key)
            delta_oh = p0[key] - c if c is not None else None
            mask_oh = p2[key] - p0[key]
            out(
                f"{key:<7} | {fmt(c):>9} | {fmt(p0[key]):>9} | {fmt(p2[key]):>9}"
                f" | {fmt(delta_oh):>9} | {fmt(mask_oh):>9}"
            )
        out("-" * 66)
        total_clean = sum(clean.values()) if clean else None
        out(
            f"{'TOTAL':<7} | {fmt(total_clean):>9} | {fmt(sum(p0.values())):>9}"
            f" | {fmt(sum(p2.values())):>9} |"
        )
        out("")
        out(
            f"RF1 (insert): {power['t_rf1']:.3f}s    "
            f"RF2 (delete): {power['t_rf2']:.3f}s"
        )
        val = power["validation"]
        skipped = ", ".join(f"q{q}" for q in sorted(REFRESH_INVARIANT_QUERIES))
        for label in ("after_rf1", "after_rf2"):
            if label in val:
                n_fail = len(val[label])
                status = "PASS" if n_fail == 0 else f"FAIL ({n_fail} queries)"
                out(
                    f"Validation {label}: {status} "
                    f"({skipped} skipped: refresh-invariant)"
                )
        out("")
        if power.get("clamped_query_times"):
            out(
                f"Note: {power['clamped_query_times']} query time(s) raised to the "
                "1000:1 spread floor before Power@Size"
            )
        out(f"Power@Size       = {power['power_at_size']:.2f}")
    if throughput:
        tp_val = throughput.get("validation")
        if tp_val is not None:
            status = (
                "PASS" if not tp_val else f"FAIL ({len(tp_val)} stream-query results)"
            )
            out(
                f"Validation throughput: {status} "
                f"(each stream vs {2 * streams + 1} snapshots)"
            )
        out(
            f"Throughput@Size  = {throughput['throughput_at_size']:.2f}   "
            f"({streams} streams, interval "
            f"{throughput['measurement_interval_s']:.2f}s)"
        )
    if qphh is not None:
        out(f"QphH@Size        = {qphh:.2f}")
    out("=" * 72)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(run_dir, "summary.txt"), "w") as f:
        f.write(text)
    print(text)


def write_run_info(run_dir, args, streams):
    commit, branch = get_git_info()
    info = [
        f"date: {datetime.now().isoformat(timespec='seconds')}",
        f"branch: {branch}",
        f"commit: {commit}",
        f"extension: {EXTENSION_PATH}",
        f"input: {args.input}",
        f"refresh_dir: {args.refresh_dir}",
        f"sf: {args.sf:g}",
        f"streams: {streams}",
        f"pin: {args.pin}",
        f"update_set_offset: {args.update_set_offset}",
        f"pin_layout: {args.pin_layout or '(uniform)'}",
        f"compression_plan_dir: {args.compression_plan_dir or '(automatic)'}",
        f"mode: {args.mode}",
        f"staged_refresh: {args.staged_refresh}",
        f"refresh_write_config: {args.refresh_write_config}",
        f"vary_predicates: {args.vary_predicates}",
        f"query_dir: {args.query_dir if args.vary_predicates else '(fixed)'}",
        f"validation: {args.validation}",
        f"throughput_validation: {args.throughput_validation}",
        f"reference: {args.reference or '(replay on CPU)'}",
        f"save_reference: {args.save_reference}",
        f"baseline_pass: {args.baseline_pass}",
        f"warmup_pass: {args.warmup_pass}",
        f"config: {os.environ.get('SIRIUS_CONFIG_FILE', '(default)')}",
    ]
    info += [f"env {k}: {v}" for k, v in perf_stack_env().items()]
    with open(os.path.join(run_dir, "run_info.txt"), "w") as f:
        f.write("\n".join(info) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="TPC-H power & throughput runs with RF1/RF2 refresh functions"
    )
    p.add_argument(
        "--sf", type=float, required=True, help="Scale factor (metric input)"
    )
    p.add_argument(
        "--input",
        type=str,
        default=None,
        help="Base .duckdb with native TPC-H tables (copied per phase; default "
        "test_datasets/tpch_sf<SF>.duckdb)",
    )
    p.add_argument(
        "--refresh-dir",
        type=str,
        default=None,
        help="Directory with dbgen -U refresh files (default "
        "test_datasets/tpch_refresh_sf<SF>)",
    )
    p.add_argument(
        "--streams",
        type=int,
        default=None,
        help="Throughput query streams (default: TPC-H spec minimum for SF)",
    )
    p.add_argument(
        "--mode",
        choices=("power", "throughput", "both"),
        default="both",
    )
    p.add_argument(
        "--pin",
        choices=("gpu", "host", "none"),
        default="gpu",
        help="Cache tier for the 8 TPC-H tables. 'none' disables pinning, which "
        "also disables GPU serving of refreshed tables (debug only).",
    )
    p.add_argument(
        "--pin-layout",
        type=str,
        default=None,
        help="JSON file of pin entries [{name, tier, cols?/exclude?}] for "
        "mixed-tier pinning (overrides --pin for pin placement; a qualified "
        "name like 'main.orders' makes a second entry over the same table). "
        "Must cover every column the 22 queries read.",
    )
    p.add_argument(
        "--compression-plan-dir",
        type=str,
        default=None,
        help="Directory of per-table Simpatico plan files (<table>.<ext>) for "
        "compressed pins; needs a pinned tier. Without it, pins compressed under "
        "the engine's pin_table_compression setting (on by default) select plans "
        "automatically",
    )
    p.add_argument(
        "--staged-refresh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-load every needed update set as native staging tables during "
        "untimed prep, so the timed RF1 is INSERT..SELECT and RF2 deletes "
        "against a pre-parsed key table instead of re-parsing CSV. Spec-legal: "
        "TPC-H v3.0.1 clause 2.5.3.1 permits providing the SUT with the RF "
        "data before the benchmark; only pre-executing the RFs is banned. "
        "Default on; --no-staged-refresh restores the legacy COPY/read_csv "
        "path.",
    )
    p.add_argument(
        "--refresh-write-config",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="SET enable_optimistic_write=true and preserve_insertion_order="
        "false on the refresh cursors (best-effort on older engines). Default: "
        "follows --staged-refresh; pass it alone for the config-only A/B.",
    )
    p.add_argument(
        "--vary-predicates",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run each stream's own qgen substitution parameters from "
        "--query-dir instead of the fixed built-in literals; not compatible "
        "with --validation",
    )
    p.add_argument(
        "--query-dir",
        type=str,
        default=None,
        help="Directory of qgen stream<N>.sql files for --vary-predicates "
        "(default test_datasets/tpch_queries_sf<SF>)",
    )
    p.add_argument(
        "--config",
        type=str,
        default=os.environ.get("SIRIUS_CONFIG_FILE", ""),
        help="Sirius config YAML (required; taken from $SIRIUS_CONFIG_FILE when "
        "set — there is no built-in default path)",
    )
    p.add_argument("--output", type=str, default=None, help="Output root directory")
    p.add_argument("--validate-worker", type=str, default=None, help=argparse.SUPPRESS)
    p.add_argument(
        "--query-timeout",
        type=float,
        default=1200.0,
        help="Per-query timeout in seconds; 0 disables (default: 1200)",
    )
    p.add_argument(
        "--validation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Diff GPU vs DuckDB CPU results after RF1 and RF2 (power run), and "
        "in --mode both also match every throughput stream's results against "
        "the 2N+1 possible refresh states (default: on unless "
        "--vary-predicates)",
    )
    reference = p.add_mutually_exclusive_group()
    reference.add_argument(
        "--save-reference",
        type=str,
        default=None,
        metavar="DIR",
        help="Also store the validation child's CPU results for every validated "
        "refresh state in DIR (must not exist yet), for reuse by --reference",
    )
    reference.add_argument(
        "--reference",
        type=str,
        default=None,
        metavar="DIR",
        help="Validate against CPU results stored by --save-reference instead "
        "of copying the input and replaying the refreshes on the CPU. A "
        "reference built from a different input, refresh sets, query text or "
        "stream count fails validation",
    )
    p.add_argument(
        "--baseline-pass",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run a clean pre-RF1 pass (timed, not in metric) to isolate delta/mask cost",
    )
    p.add_argument(
        "--warmup-pass",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Burn one discarded pass before the clean pass so first-touch and "
        "JIT cost do not land in the clean baseline and corrupt delta overhead",
    )
    p.add_argument(
        "--keep-scratch-db",
        action="store_true",
        help="Keep the per-phase database copies instead of deleting them",
    )
    p.add_argument(
        "--update-set-offset",
        type=int,
        default=0,
        help="Skip the first N dbgen update sets (spec clause 2.8 database "
        "evolution): the power run uses set N+1 and the throughput streams "
        "N+2..N+streams+1. Lets one evolving database be reused across runs "
        "(pass --scratch-db <shared> --keep-scratch-db) instead of copying a "
        "pristine image per run. Requires --no-validation when non-zero (the "
        "validation child replays set 1 on the pristine input).",
    )
    p.add_argument(
        "--nsys-per-query",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Bracket every sequential power-pass query in its own nsys "
        "capture range (run the process under `nsys profile "
        "--capture-range=cudaProfilerApi --capture-range-end=repeat`); the "
        "throughput phase gets one whole-interval range. Writes "
        "nsys_manifest.json (report index -> phase/query) into the run dir. "
        "Analysis runs only — do not quote nsys-wrapped metrics as scores.",
    )
    p.add_argument(
        "--duckdb-memory-limit",
        type=str,
        default="32GB",
        help="DuckDB memory_limit for the benchmark connection (default 32GB; "
        "'' disables). DuckDB's default is ~80%% of system RAM, which the "
        "Sirius pools already own — at SF1000 that gets the process "
        "OOM-killed during pin materialization.",
    )
    p.add_argument(
        "--scratch-db",
        type=str,
        default=None,
        help="Reuse an existing PRISTINE copy of --input as the benchmark "
        "scratch (skips the copy phase after a failed attempt). The file is "
        "mutated by the refresh functions and deleted at the end unless "
        "--keep-scratch-db.",
    )
    p.add_argument(
        "--rollback-scratch",
        action="store_true",
        help="Roll the scratch back instead of consuming it: refresh mutations "
        "are confined to the WAL (checkpoints suppressed), the process ends "
        "without a clean close (DuckDB force-checkpoints on shutdown, no "
        "opt-out), and deleting <scratch>.wal afterwards restores it — every "
        "run reuses offset 0 with no 15-minute re-copy. Requires --scratch-db; "
        "implies --keep-scratch-db. The base file keeps a little orphaned-"
        "block drift per run (optimistic bulk writes); re-copy when it grows "
        "large. Not for --nsys-per-query runs (os._exit can truncate the last "
        "capture).",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # Re-entry as the validation child: no Sirius, no config, no pinning.
    if args.validate_worker:
        validation_worker(args.validate_worker)
        return

    sf_label = f"{args.sf:g}"
    try:
        args.query_texts = queries_for_scale_factor(args.sf)
    except ValueError as exc:
        raise SystemExit(f"--sf: {exc}") from exc

    if args.input is None:
        args.input = os.path.join(REPO_ROOT, f"test_datasets/tpch_sf{sf_label}.duckdb")
    if not os.path.isfile(args.input):
        raise SystemExit(f"--input not found: {args.input}")
    if args.refresh_dir is None:
        args.refresh_dir = os.path.join(
            REPO_ROOT, f"test_datasets/tpch_refresh_sf{sf_label}"
        )
    if args.query_dir is None:
        args.query_dir = os.path.join(
            REPO_ROOT, f"test_datasets/tpch_queries_sf{sf_label}"
        )

    streams = args.streams if args.streams is not None else default_streams(args.sf)

    if args.rollback_scratch:
        if not args.scratch_db:
            raise SystemExit("--rollback-scratch requires --scratch-db")
        # The rollback IS the cleanup: never delete the scratch we restore.
        args.keep_scratch_db = True

    # Validation diffs GPU vs CPU rows, so it needs the fixed default predicates.
    if args.vary_predicates and args.validation:
        raise SystemExit("--vary-predicates does not support --validation")
    # The validation child replays update set 1 on a copy of the pristine
    # --input; an evolved database (non-zero offset) makes that comparison
    # meaningless.
    if args.update_set_offset and args.validation:
        raise SystemExit("--update-set-offset requires --no-validation")
    if args.validation is None:
        args.validation = not args.vary_predicates and not args.update_set_offset
    if (args.save_reference or args.reference) and not args.validation:
        raise SystemExit("--save-reference and --reference need validation")
    # A reference is built and checked by the power run's validation, which
    # throughput-only mode does not run.
    if (args.save_reference or args.reference) and args.mode == "throughput":
        raise SystemExit(
            "--save-reference and --reference need the power run (--mode power|both)"
        )
    if args.save_reference:
        args.save_reference = os.path.abspath(args.save_reference)
        os.makedirs(os.path.dirname(args.save_reference), exist_ok=True)
        # mkdir is the reservation: of two runs saving to the same path, only
        # one gets it, so their states cannot interleave under one manifest.
        try:
            os.mkdir(args.save_reference)
        except FileExistsError:
            raise SystemExit(
                f"--save-reference: {args.save_reference} already exists"
            ) from None
    args.reference_manifest = None
    if args.reference:
        args.reference = os.path.abspath(args.reference)
        args.reference_manifest = load_reference_manifest(args.reference)

    if args.refresh_write_config is None:
        args.refresh_write_config = args.staged_refresh

    # A mixed-tier layout replaces the uniform-tier pin placement; the layout
    # names its own tiers, so it only conflicts with an explicit --pin none.
    args.pin_layout_entries = None
    if args.pin_layout:
        if args.pin == "none":
            raise SystemExit("--pin-layout and --pin none are contradictory")
        args.pin_layout = os.path.abspath(args.pin_layout)
        args.pin_layout_entries = load_pin_layout(args.pin_layout)

    # Throughput validation needs the power run's validated post-RF2 state as
    # its baseline snapshot, so it only runs in --mode both.
    args.throughput_validation = args.validation and args.mode == "both"
    if args.validation and args.mode == "throughput":
        log(
            "Throughput validation skipped: it needs the power run as its "
            "baseline (--mode both)"
        )

    # Plan files apply at pin time, so they need a pinned tier, and a directory
    # naming no TPC-H table would change nothing.
    compression_tables = []
    args.pins_compressed = None
    if args.compression_plan_dir:
        if args.pin == "none":
            raise SystemExit(
                "--compression-plan-dir needs a pinned tier (--pin gpu|host)"
            )
        args.compression_plan_dir = os.path.abspath(args.compression_plan_dir)
        if not os.path.isdir(args.compression_plan_dir):
            raise SystemExit(
                f"--compression-plan-dir not found: {args.compression_plan_dir}"
            )
        plan_stems = {
            os.path.splitext(f)[0] for f in os.listdir(args.compression_plan_dir)
        }
        compression_tables = sorted(t for t in TPCH_TABLES if t in plan_stems)
        if not compression_tables:
            raise SystemExit(
                f"No plan file in {args.compression_plan_dir} names a TPC-H "
                "table; plan files are <table>.<ext>"
            )

    # Fail fast if any needed refresh set or query stream is missing. With
    # --staged-refresh these same sets are pre-loaded as staging tables.
    needed = []
    if args.mode in ("power", "both"):
        needed.append(args.update_set_offset + 1)
    if args.mode in ("throughput", "both"):
        needed.extend(
            range(args.update_set_offset + 2, args.update_set_offset + streams + 2)
        )
    for n in needed:
        rf1_statements(args.refresh_dir, n)
        rf2_statements(args.refresh_dir, n)
    if args.reference_manifest:
        # Checking the reference hashes every refresh file it was built from,
        # which for a --mode both reference is more than a power run reads.
        stored = args.reference_manifest["fingerprint"]
        for name in reference_refresh_files(stored["throughput_streams"]):
            refresh_file(args.refresh_dir, name)
    staged_sets = needed if args.staged_refresh else []
    if args.vary_predicates:
        wanted = [0] if args.mode in ("power", "both") else []
        if args.mode in ("throughput", "both"):
            wanted.extend(range(1, streams + 1))
        for n in wanted:
            load_stream(args.query_dir, n, args.sf)

    # Require an explicit config; it sets GPU/host memory sizing and a stale one
    # can fail extension init.
    config = (args.config or "").strip()
    if not config:
        raise SystemExit(
            "No Sirius config given: pass --config <yaml> or set SIRIUS_CONFIG_FILE "
            "(e.g. test/cpp/integration/integration.yaml)."
        )
    if not os.path.isfile(config):
        raise SystemExit(f"Sirius config not found: {config}")
    os.environ["SIRIUS_CONFIG_FILE"] = config

    output_root = args.output or DEFAULT_OUTPUT_ROOT
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_root, f"tpch_power_{ts}_sf{sf_label}_s{streams}")
    log_dir = os.path.join(run_dir, "log_dir")
    os.makedirs(log_dir, exist_ok=True)
    os.environ["SIRIUS_LOG_DIR"] = log_dir
    shutil.copy2(config, os.path.join(run_dir, "config.yml"))
    write_run_info(run_dir, args, streams)

    log(f"Run directory: {run_dir}")
    log(f"Input:         {args.input}")
    log(f"Refresh dir:   {args.refresh_dir}")
    log(f"Streams:       {streams}")
    log(f"Config:        {config}")
    log(f"Predicates:    {'qgen per stream' if args.vary_predicates else 'fixed'}")
    if args.vary_predicates:
        log(f"Query dir:     {args.query_dir}")
    if compression_tables:
        log(
            f"Compression plans: {len(compression_tables)} tables "
            f"({', '.join(compression_tables)})"
        )

    power = throughput = None
    # A failing throughput run must not discard a power run that already
    # succeeded: its rows are stashed and still worth validating, and its
    # metrics are still worth writing. The failure is carried to the exit
    # status at the end instead of aborting here.
    throughput_error = None
    with open(os.path.join(run_dir, "timings.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["phase", "stream", "element", "seconds"])
        if args.mode == "both":
            # One pinned database for both phases: throughput continues on the
            # post-power state (update set 1 applied), with no unpin/repin.
            with benchmark_db(
                args, run_dir, "bench.duckdb"
            ) as con, staged_refresh_tables(con, args, staged_sets):
                power = power_run(con, args, run_dir, writer)
                f.flush()
                try:
                    throughput = throughput_run(con, args, run_dir, writer, streams)
                except Exception as e:  # noqa: BLE001 - reported at exit
                    throughput_error = str(e)
                    log(f"Throughput run failed, continuing to validation: {e}")
        elif args.mode == "power":
            with benchmark_db(
                args, run_dir, "bench_power.duckdb"
            ) as con, staged_refresh_tables(con, args, staged_sets):
                power = power_run(con, args, run_dir, writer)
        elif args.mode == "throughput":
            with benchmark_db(
                args, run_dir, "bench_throughput.duckdb"
            ) as con, staged_refresh_tables(con, args, staged_sets):
                throughput = throughput_run(con, args, run_dir, writer, streams)

    write_nsys_manifest(run_dir)

    # Deliberately outside the benchmark_db blocks above: the tables are
    # unpinned, the connection is closed and the pinned scratch copy is gone,
    # so the child process gets the machine to itself.
    if power and args.validation:
        tp_streams = (
            streams if (throughput is not None and args.throughput_validation) else 0
        )
        if args.reference:
            verdict = reference_validation(args, run_dir, tp_streams)
        else:
            verdict = deferred_validation(args, run_dir, tp_streams)
        tp_verdict = verdict.pop("throughput", None)
        power["validation"].update(verdict)
        if throughput is not None and tp_verdict is not None:
            throughput["validation"] = tp_verdict

    qphh = None
    if power and throughput:
        qphh = math.sqrt(power["power_at_size"] * throughput["throughput_at_size"])

    commit, branch = get_git_info()
    metrics = {
        "benchmark": "tpch-power-throughput",
        "sf": args.sf,
        "streams": streams,
        "pin": args.pin,
        "update_set_offset": args.update_set_offset,
        "pin_layout": args.pin_layout,
        "pin_layout_entries": args.pin_layout_entries,
        "pins_compressed": args.pins_compressed,
        "compression_plan_dir": args.compression_plan_dir,
        "staged_refresh": args.staged_refresh,
        "refresh_write_config": args.refresh_write_config,
        "vary_predicates": args.vary_predicates,
        "validation_reference": args.reference,
        "query_dir": args.query_dir if args.vary_predicates else None,
        "input": args.input,
        "refresh_dir": args.refresh_dir,
        "commit": commit,
        "branch": branch,
        "date": datetime.now().isoformat(timespec="seconds"),
        "perf_stack_env": perf_stack_env(),
        "power": power,
        "throughput": throughput,
        "throughput_error": throughput_error,
        "qphh_at_size": qphh,
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    write_summary(run_dir, args, streams, power, throughput, qphh)
    log(f"Metrics written to {os.path.join(run_dir, 'metrics.json')}")

    failures = []
    if throughput_error:
        failures.append(f"throughput run: {throughput_error}")
    if power:
        val = power["validation"]
        if not val.get("counts_after_rf1_ok", True):
            failures.append("counts after RF1 unexpected")
        if not val.get("counts_after_rf2_ok", True):
            failures.append("counts after RF2 unexpected")
        for label in ("after_rf1", "after_rf2"):
            if val.get(label):
                failures.append(f"validation {label}: {sorted(val[label])}")
    if throughput and throughput.get("validation"):
        failures.append(f"validation throughput: {sorted(throughput['validation'])}")
    if failures:
        raise SystemExit("FAILED: " + "; ".join(failures))
    _rollback_exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # noqa: BLE001 - every exit path must honor rollback
        # A --rollback-scratch run must not reach interpreter teardown on ANY
        # path: the kept-alive connection's destructor would checkpoint the WAL
        # into the base and consume the scratch — on a crashed run, precisely
        # the one whose scratch has to be restored. Report, then hard-exit if
        # armed; a plain re-raise otherwise.
        if isinstance(e, SystemExit):
            code = e.code if isinstance(e.code, int) else 1
            if e.code and not isinstance(e.code, int):
                print(e.code, file=sys.stderr)
        else:
            code = 1
            traceback.print_exc()
        _rollback_exit(code)
        raise
