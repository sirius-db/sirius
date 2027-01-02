"""Manual StarRocks integration runner. Never attach to a pre-existing FE."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback

import duckdb

from .acceptance import (
    Blocked,
    CASES,
    CROSS,
    FAULTS,
    STREAM,
    KnownGap,
    exercise,
    missing_exchange,
)
from .cluster import Cluster, QueryError, Watchdog
from .local_evidence import (
    abort_complete,
    check_abort_request,
    decode_abort,
    primary_events,
    primary_rows,
    probe_rows,
    verify_abort,
    verify_primary,
    verify_run,
)
from .local_trace import (
    EVIDENCE_VERSION,
    LOCAL_CASES,
    Observation,
    input_dir,
    records,
    validate_manifest,
)
from .oracle import compare


SR = Path(__file__).resolve().parents[1]
CASES_DIR = SR / "integration/cases"
LOCAL_OBSERVER = SR / "integration/local_observer.py"
EXIT = {"PASS": 0, "FAIL": 1, "BLOCKED": 3, "XFAIL": 4, "WATCHDOG_TIMEOUT": 124}


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "acceptance"])
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--cn-count", type=int)
    parser.add_argument(
        "--limits", type=int, nargs="+", help="one positive limit per CN"
    )
    parser.add_argument("--base-port", type=int, default=24000)
    parser.add_argument("--deadline", type=int, default=15)
    parser.add_argument("--watchdog", type=int, default=90)
    parser.add_argument("--startup", type=int, default=120)
    parser.add_argument("--allow-faults", action="store_true")
    parser.add_argument("--observer", type=Path)
    parser.add_argument(
        "--local-gather", action="store_true", help="single-CN Gather profile"
    )
    parser.add_argument("--scan-bytes", type=int, help="local scan task batch size")
    parser.add_argument(
        "--hold-root-eos",
        action="store_true",
        help="gate root EOS on report settlement",
    )
    parser.add_argument(
        "--abort-gate", choices=["build", "scan"], help="disconnect a local gate"
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--fe", type=Path, default=SR / "starrocks/output/fe")
    parser.add_argument(
        "--cn", type=Path, default=SR / "target/release/sirius-starrocks-cn"
    )
    parser.add_argument(
        "--runs", type=Path, default=Path(os.getenv("D6A_RUNS", "/tmp/sirius-d6a"))
    )
    args = parser.parse_args(argv)
    if (args.mode == "acceptance") != bool(args.case):
        parser.error("--case is required only for acceptance")
    if args.case in FAULTS and not args.allow_faults:
        parser.error("fault injection requires --allow-faults")
    if args.observer and args.case in (None, "tpch"):
        parser.error("sequential result checks do not use --observer")
    two_nodes = (
        "concurrent",
        CROSS,
        "peer-failure",
        "tpch",
        "tpch-concurrent",
        "streaming-cross-cn",
    )
    count = 2 if args.case in two_nodes else 1
    if args.cn_count is None:
        args.cn_count = count
    if args.case and args.cn_count != count:
        parser.error(f"{args.case} needs {count} CNs")
    builtin = args.observer and args.observer.resolve() == LOCAL_OBSERVER
    if args.local_gather and (
        args.cn_count != 1 or args.case not in (None, *LOCAL_CASES)
    ):
        parser.error(
            "--local-gather requires single-CN smoke or a local streaming case"
        )
    if builtin and not args.local_gather:
        parser.error("the local observer requires --local-gather")
    if args.scan_bytes is not None and (not args.local_gather or args.scan_bytes <= 0):
        parser.error("--scan-bytes requires --local-gather and a positive size")
    if (args.hold_root_eos or args.abort_gate) and not builtin:
        parser.error("local gates require the local observer")
    if args.abort_gate and not args.allow_faults:
        parser.error("--abort-gate requires --allow-faults")
    if not 1 <= args.cn_count <= 9 or not 1024 <= args.base_port <= 64600:
        parser.error("expected 1-9 CNs and a base port in 1024..64600")
    single = args.case in ("downstream-first", CROSS)
    minimum = 1 if single or args.case in (None, "tpch") else 2
    args.limits = args.limits or [minimum] * args.cn_count
    if len(args.limits) != args.cn_count or min(args.limits) < minimum:
        parser.error(f"provide one limit per CN, at least {minimum} for this case")
    if single and max(args.limits) != 1:
        parser.error("this case requires exactly one slot on every CN")
    if not 0 < args.deadline < args.watchdog or args.startup <= 0:
        parser.error("require 0 < deadline < watchdog and positive startup timeout")
    return args


def sql_pair(template, files, con, run, label):
    for file in files.values():
        if not file.is_file() and not (
            file.name == "rows*.parquet" and list(file.parent.glob(file.name))
        ):
            raise Blocked(f"missing Parquet input: {file}")
        if not re.fullmatch(r"[/A-Za-z0-9_.*-]+", str(file)):
            raise ValueError(f"unsafe SQL file name: {file}")
    fe = template.format(
        **{
            key: f'FILES("path"="file://{file}", "format"="parquet")'
            for key, file in files.items()
        }
    )
    reference = template.format(
        **{key: f"read_parquet('{file}')" for key, file in files.items()}
    )
    rows = con.execute(reference).fetchall()
    (run / f"{label}.sql").write_text(reference)
    (run / f"{label}.json").write_text(json.dumps(rows, default=str))
    return fe, rows


def tpch(args, con, oracle):
    if not args.data:
        raise Blocked("--data must name a TPC-H Parquet directory")
    items = json.loads((CASES_DIR / "tpch.json").read_text())["queries"]
    labels = (
        {"q06": "A", "q12": "B"}
        if args.case == "tpch-concurrent"
        else {"q06": "q06", "q12": "q12", "q09": "q09"}
    )
    cases = {}
    for item in items:
        name = item["name"]
        if name in labels:
            files = {t: args.data.resolve() / f"{t}.parquet" for t in item["tables"]}
            pair = sql_pair(item["sql"], files, con, oracle, name)
            cases[labels[name]] = (*pair, item["order"])
    if set(cases) != set(labels.values()):
        raise ValueError("incomplete representative query manifest")
    return cases


def prepare(args, run):
    oracle = run / "oracle"
    oracle.mkdir()
    with duckdb.connect(":memory:") as con:
        if args.case in ("tpch", "tpch-concurrent"):
            return tpch(args, con, oracle)
        data = run / "data"
        data.mkdir()
        if args.case in STREAM:
            # Multiple input ranges make batching possible, not guaranteed.
            for i in range(4):
                con.execute(
                    """COPY (SELECT i AS id, i % 101 AS amount FROM range(?, ?) t(i))
                       TO ? (FORMAT PARQUET, ROW_GROUP_SIZE 4096)""",
                    [i * 16384, (i + 1) * 16384, str(data / f"rows{i}.parquet")],
                )
            scan = (CASES_DIR / "streaming.sql").read_text()
            return {
                "A": sql_pair(scan, {"input": data / "rows*.parquet"}, con, oracle, "A")
            }
        source = data / "rows.parquet"
        con.execute(
            """COPY (SELECT * FROM (VALUES
            (0, 'skip', 2), (1, 'a', 10), (1, 'a', 10), (2, NULL, 3),
            (3, 'NULL', 4), (4, '', 5)) AS t(id,label,amount))
            TO ? (FORMAT PARQUET)""",
            [str(source)],
        )
        scan = (CASES_DIR / "smoke.sql").read_text()
        if args.mode == "smoke":
            return {"smoke": sql_pair(scan, {"input": source}, con, oracle, "smoke")}
        # Give FE at least two independently schedulable file ranges. This does
        # not prove placement: the observer must still confirm both CNs ran.
        distributed = source
        if args.cn_count > 1:
            con.execute(
                "COPY (SELECT 5 AS id, 'other' AS label, 7 AS amount) TO ? (FORMAT PARQUET)",
                [str(data / "rows2.parquet")],
            )
            distributed = data / "rows*.parquet"
        group = "SELECT label, SUM(amount) FROM {input} WHERE id > %d GROUP BY label"
        queries = {}
        for i, label in enumerate("ABC"):
            local = args.case == "peer-failure" and label == "B"
            queries[label] = sql_pair(
                scan if local else group % i,
                {"input": source if local else distributed},
                con,
                oracle,
                label,
            )
        return queries


def sequential(cluster, args, queries, result):
    checks = result["queries"] = {name: {"status": "NOT_RUN"} for name in queries}
    for name, (sql, expected, *order) in queries.items():
        # Keep smoke independent of exchange. Never bypass a target exchange.
        settings = "SET single_node_exec_plan=true;\n" if args.mode == "smoke" else ""
        statement = f"{settings}SET query_timeout={args.deadline};\n/*d6a:{cluster.run.name}:{name}*/ {sql}"
        check = checks[name]
        try:
            rows = cluster.query(statement, args.watchdog)
            compare(expected, rows, *order)
        except QueryError as error:
            if args.case != "tpch" or not missing_exchange(error):
                check.update(status="FAIL", reason=str(error))
                raise
            cluster.check_alive()
            check.update(status="XFAIL", reason=str(error))
        except Watchdog:
            check["status"] = "WATCHDOG_TIMEOUT"
            raise
        except Exception:
            check["status"] = "FAIL"
            raise
        else:
            check.update(status="PASS", rows=len(rows))
            print(f"{name}: {len(rows)} rows matched")
    if any(check["status"] == "XFAIL" for check in checks.values()):
        raise KnownGap("D4: unbound exchange input; see individual query results")


def abort_boundary(cluster, manifest, gate, timeout, *, reason):
    """Wait for a complete, correctly attributed failed query before reuse."""
    run = cluster.run
    check_abort_request(run, manifest, gate, reason)
    raw = run / "observer.raw"
    deadline = time.monotonic() + timeout
    checked = 0
    while time.monotonic() < deadline:
        cluster.check_alive()
        if (run / "observer.failed").exists():
            raise AssertionError("lost native observation during abort")
        if (run / "observations.json").exists() and raw.stat().st_size != checked:
            data = raw.read_bytes()
            checked = len(data)
            if data.endswith(b"\n"):
                trace = decode_abort(run, manifest, gate, data, pending=True)
                if trace is not None and abort_complete(trace):
                    return trace, len(data)
        time.sleep(0.01)
    raise Watchdog("abort cleanup did not settle")


def probe_reuse(cluster, timeout, *, observed=True, abort_gate=None, reason=None):
    """Run a separate single-node query after the foreground observer has exited."""
    run = cluster.run
    report = {"status": "FAIL", "pid": cluster.nodes[1].pid}
    try:
        cluster.check_alive()
        raw = run / "observer.raw"
        manifest = json.loads((run / "manifest.json").read_text())
        if observed:
            validate_manifest(manifest)
            if abort_gate:
                primary, offset = abort_boundary(
                    cluster, manifest, abort_gate, timeout, reason=reason
                )
            else:
                expected_rows = primary_rows(run, manifest)
                prefix = raw.read_bytes()
                primary = verify_primary(
                    run, manifest, prefix, expected_rows, primary_events(run, manifest)
                )
                offset = len(prefix)
            report["reuse_offset"] = offset
        elif manifest.get("case") in LOCAL_CASES:
            primary_rows(run, manifest)
        data = run / "data/probe.parquet"
        with duckdb.connect(":memory:") as con:
            con.execute(
                "COPY (SELECT * FROM (VALUES (9),(9),(8)) t(id)) TO ? (FORMAT PARQUET)",
                [str(data)],
            )
            sql, expected = sql_pair(
                "SELECT id FROM {input}", {"input": data}, con, run / "oracle", "probe"
            )
        deadline = time.monotonic() + timeout
        if observed and (
            raw.stat().st_size != offset or (run / "observer.failed").exists()
        ):
            raise AssertionError("journal changed before reuse")
        actual = cluster.query(
            f"SET single_node_exec_plan=true; SET query_timeout=8; {sql}", timeout
        )
        report.update(expected=expected, actual=actual)
        probe_rows(run, input_dir(run, manifest), expected, actual)
        cluster.check_alive()
        if not observed:
            report.update(status="PASS", scope="SQL and CN process only")
            return
        # Fetch, retirement and report settlement may arrive in any order.
        # An unrelated or duplicate settlement cannot complete this attempt.
        reuse = Observation(run, manifest, None, previous=primary)
        with raw.open("rb") as src:
            src.seek(offset)
            while time.monotonic() < deadline:
                pos = src.tell()
                line = src.readline()
                if line.endswith(b"\n"):
                    [record] = records(line)
                    reuse.consume(record)
                    continue
                src.seek(pos)
                cluster.check_alive()
                if (run / "observer.failed").exists():
                    raise AssertionError("lost native observation during reuse")
                if not line and reuse.complete():
                    reuse.validate(len(actual))
                    # A read at EOF is a snapshot. A concurrent write must
                    # be checked before advancing to the shutdown phase.
                    if os.fstat(src.fileno()).st_size != pos:
                        continue
                    if (run / "observer.failed").exists():
                        raise AssertionError("lost native observation during reuse")
                    report["status"] = "PENDING"
                    return
                time.sleep(0.01)
            raise Watchdog("probe report did not settle")
    finally:
        save_probe(run, report)


def save_probe(run, report):
    path = run / "reuse.tmp"
    path.write_text(json.dumps(report, indent=2))
    path.replace(run / "reuse.json")


def verify_closed_run(run, *, gate=None, reason=None):
    """Check all writes through CN exit, including both sides of the boundary."""
    path = run / "reuse.json"
    report = json.loads(path.read_text())
    pending = report["status"] == "PENDING"
    try:
        journal = (run / "observer.raw").read_bytes()
        (run / "reuse.raw").write_bytes(journal[report["reuse_offset"] :])
        if gate:
            verify_abort(run, gate, reason, closing=True)
        else:
            verify_run(run, closing=True)
    except Exception:
        if pending:
            save_probe(run, dict(report, status="FAIL"))
        raise
    if pending:
        save_probe(run, dict(report, status="PASS"))


def execute(args, run, result):
    if args.local_gather:
        args.runs = run.parent
    (run / "manifest.json").write_text(json.dumps(vars(args), default=str, indent=2))
    queries = prepare(args, run)
    if args.case in (*FAULTS, CROSS, "deadline") and not args.observer:
        raise Blocked(
            "needs lifecycle instrumentation and scheduling gates (--observer)"
        )
    mysql = shutil.which("mysql")
    if not mysql:
        raise Blocked("missing executable: mysql")
    tools = [args.fe / "bin/start_fe.sh", args.cn]
    if args.observer:
        tools.append(args.observer)
    for tool in tools:
        if not tool.is_file() or not os.access(tool, os.X_OK):
            raise Blocked(f"missing executable: {tool}")
    cluster = Cluster(
        run,
        args.fe.resolve(),
        args.cn.resolve(),
        mysql,
        args.base_port,
        args.limits,
        args.startup,
        local_gather=args.local_gather,
        scan_bytes=args.scan_bytes,
        observe_local=args.observer is not None
        and args.observer.resolve() == LOCAL_OBSERVER,
        hold_root_eos=args.hold_root_eos,
    )
    manifest = dict(vars(args), fe_ports=cluster.fe_ports, cn_ports=cluster.cn_ports)
    if cluster.observe_local:
        manifest["local_observer_version"] = EVIDENCE_VERSION
    (run / "manifest.json").write_text(json.dumps(manifest, default=str, indent=2))
    original_error = None
    with cluster:
        if args.case in ("tpch", "tpch-concurrent", *STREAM):
            # EXPLAIN is a separate FE plan, never evidence of actual placement.
            for label, (sql, *_) in queries.items():
                plan = cluster.query(f"EXPLAIN VERBOSE {sql}", args.watchdog)
                (run / f"{label}.plan").write_text(
                    "\n".join(row[0] or "" for row in plan)
                )
        if args.case and args.case != "tpch":
            try:
                exercise(
                    cluster,
                    args.case,
                    queries,
                    args.deadline,
                    args.watchdog,
                    args.observer.resolve() if args.observer else None,
                )
            except QueryError as error:
                if not args.abort_gate:
                    raise
                original_error = error
            except Blocked as error:
                if not args.local_gather or args.observer:
                    raise
                original_error = error
        else:
            sequential(cluster, args, queries, result)
        if args.local_gather and (cluster.observe_local or not args.observer):
            probe_reuse(
                cluster,
                args.watchdog,
                observed=cluster.observe_local,
                abort_gate=args.abort_gate,
                reason=str(original_error) if original_error else None,
            )
    if cluster.observe_local:
        verify_closed_run(run, gate=args.abort_gate, reason=str(original_error))
    if original_error:
        raise original_error


def main(argv=None):
    args = options(argv)
    args.runs.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    run = Path(tempfile.mkdtemp(prefix=prefix, dir=args.runs)).resolve()
    print(f"run: {run}", flush=True)
    result = {"case": args.case or args.mode, "status": "FAIL"}

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        execute(args, run, result)
        result["status"] = "PASS"
    except (Exception, KeyboardInterrupt) as error:
        if isinstance(error, Blocked):
            result["status"] = "BLOCKED"
        elif isinstance(error, KnownGap):
            result["status"] = "XFAIL"
        elif isinstance(error, (Watchdog, subprocess.TimeoutExpired)):
            result["status"] = "WATCHDOG_TIMEOUT"
        result["reason"] = str(error)
        (run / "error.log").write_text(traceback.format_exc())
    (run / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return EXIT[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
