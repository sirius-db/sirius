"""Opt-in milestone cases. Events are observed engine facts, not client timestamps."""

from concurrent.futures import ThreadPoolExecutor
import re
from subprocess import TimeoutExpired
from threading import Barrier, Event
import time

from .cluster import QueryError, Watchdog
from .evidence import Blocked, CROSS, REASONS, Trace, check_trace
from .oracle import compare


class KnownGap(RuntimeError):
    """Only a specifically recognized, not-yet-implemented feature."""


FAULTS = ("cancel", "fragment-failure", "peer-failure")
STREAM = (
    "downstream-first",
    "planning-overlap",
    "streaming-local",
    "streaming-cross-cn",
)
CASES = (*STREAM, "concurrent", "tpch-concurrent", CROSS, "deadline", *FAULTS, "tpch")


def missing_exchange(error):
    return (
        re.search(
            r"ERROR 1064 \(HY000\) at line \d+: unsupported plan node TPlanNodeType\(9\) at node \d+: "
            r"exchange node has no bound input stream;",
            str(error),
        )
        and str(error).count("ERROR ") == 1
    )


def _inject(cluster, case, started):
    if case == "cancel":
        rows = cluster.query("SHOW FULL PROCESSLIST", 3, named=True)
        marker = f"/*d6a:{cluster.run.name}:A*/"
        ids = [int(r["Id"]) for r in rows if marker in (r.get("Info") or "")]
        if len(ids) != 1:
            raise Blocked("cannot uniquely identify A in FE process list")
        started.set()
        cluster.query(f"KILL QUERY {ids[0]}", 3, command=True)
    elif case == "peer-failure":
        peer = cluster.nodes[2]
        if peer.poll() is not None:
            raise AssertionError("peer already exited before injection")
        started.set()
        peer.terminate()
        if peer.wait(timeout=10):
            raise AssertionError("expected controlled CN shutdown, not a crash")
    else:
        started.set()
        (cluster.run / "fail-fragment-A").touch(exist_ok=False)


def exercise(cluster, case, queries, deadline, watchdog, observer):
    """A/B are independent sessions. C probes recovery after a fault."""
    monitor = None
    trace = Trace(case=case, limits=cluster.limits)
    events = cluster.run / "events.log" if observer else None
    if not observer and (case in REASONS or case == CROSS):
        raise Blocked("fault cases require an observer before submission")
    end = time.monotonic() + watchdog
    if observer:
        monitor = cluster._start([observer, cluster.run], cluster.run, None)
        while not (cluster.run / "observer-ready").exists():
            if monitor.poll() is not None:
                raise RuntimeError("observer exited before ready")
            if time.monotonic() >= end:
                raise Watchdog("observer startup")
            time.sleep(0.05)
    labels = ["A"] if case in STREAM else ["A", "B"]
    barrier = Barrier(len(labels))
    injection_started = Event()

    def remaining():
        seconds = end - time.monotonic()
        if seconds <= 0:
            raise Watchdog("acceptance watchdog")
        return seconds

    def wait_for(markers, jobs=()):
        while True:
            remaining()
            if monitor.poll() is not None:
                if monitor.returncode:
                    raise AssertionError("observer failed; see service.log")
                raise Blocked(f"observer exited before {markers}")
            trace.read(events)
            if any(job.done() for job in jobs):
                raise Blocked("client finished before fault injection")
            if trace.ready_for(markers):
                return
            time.sleep(0.05)

    def submit(label):
        sql, expected, *order = queries[label]
        seconds = watchdog if label == "B" and case in REASONS else deadline
        settings = (
            "SET single_node_exec_plan=true;\n"
            if case == "peer-failure" and label == "B"
            else ""
        )
        sql = f"{settings}SET query_timeout={seconds};\n/*d6a:{cluster.run.name}:{label}*/ {sql}"
        if label != "C":
            barrier.wait(timeout=watchdog)
        try:
            rows = cluster.query(sql, remaining())
        except QueryError as error:
            if not monitor and missing_exchange(error):
                return "missing-exchange"
            if case in FAULTS and not injection_started.is_set():
                raise
            if label == "C" or (
                case != CROSS and (label != "A" or case not in REASONS)
            ):
                raise
            # Strip CLI framing only. The adapter must independently link the
            # exact FE error to this attempt's original failure.
            match = re.fullmatch(
                r"mysql exited 1: (ERROR (?!2\d{3}\b)\d+ \([A-Z0-9]{5}\))(?: at line \d+)?: (.+)",
                str(error).strip(),
                re.S,
            )
            if not match:
                raise
            return f"{match[1]}: {match[2]}"
        if label != "C" and (case == CROSS or (label == "A" and case in REASONS)):
            raise AssertionError(f"{label} unexpectedly succeeded")
        compare(expected, rows, *order)

    errors = []
    with ThreadPoolExecutor(len(labels)) as pool:
        jobs = {label: pool.submit(submit, label) for label in labels}
        if case in FAULTS:
            gates = {"1 A start", "1 B start"}
            if case == "fragment-failure":
                gates.add("1 A waiting")
            if case == "peer-failure":
                gates.update(("1 A streaming_with_2", "1 B local_only"))
            try:
                wait_for(gates, jobs.values())
                _inject(cluster, case, injection_started)
            except Exception as error:
                errors.append(error)

    # Join both clients before classifying a missed gate or a known gap.
    for job in jobs.values():
        error = job.exception()
        if error is not None:
            errors.append(error)
    if errors:
        raise max(
            errors,
            key=lambda e: (
                isinstance(e, (Watchdog, TimeoutExpired)),
                not isinstance(e, Blocked),
            ),
        )
    outcomes = {q: job.result() for q, job in jobs.items()}
    if "missing-exchange" in outcomes.values():
        if set(outcomes.values()) != {"missing-exchange"}:
            raise AssertionError("only a subset of clients hit the known exchange gap")
        cluster.check_alive()
        raise KnownGap("D4: CN has not bound an input stream for the exchange node")
    if case in REASONS or case == CROSS:
        releases = (
            {"1 A released", "2 B released"} if case == CROSS else {"1 A released"}
        )
        wait_for(releases)
        if case == "peer-failure":
            cluster.start_cn(2)
            cluster.startup = min(cluster.startup, remaining())
            cluster.wait_ready()
        submit("C")
    if not monitor:
        raise Blocked(
            "results matched but dispatch, admission and streaming remain unproven"
        )
    (cluster.run / "clients-done").touch()
    if monitor.wait(timeout=remaining()):
        raise AssertionError("observer failed; see service.log")
    trace.read(events, final=True)
    check_trace(case, trace, cluster.limits, outcomes)
