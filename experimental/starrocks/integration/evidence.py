"""Checks over a test adapter's causally ordered trace, not wall-clock samples."""

from collections import defaultdict
from dataclasses import dataclass
import json


CROSS = "admission-cross-order"
REASONS = {
    "deadline": "deadline",
    "cancel": "cancelled",
    "fragment-failure": "fragment_failed",
    "peer-failure": "peer_lost",
}
INSTANCE_EVENTS = frozenset(
    "accepted rejected start end report retired stop build built reply waiting failed sender_done".split()
)


class Blocked(RuntimeError):
    pass


@dataclass
class Event:
    cn: int
    label: str
    data: dict
    step: int


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def ordered(record, *keys):
    if not all(key in record for key in keys):
        return False
    steps = [record[key].step for key in keys]
    return steps == sorted(steps)


class Trace:
    """One index for both live gates and the final verdict."""

    def __init__(self, lines=()):
        self.attempts = {}
        self.members = defaultdict(dict)
        self.batches = defaultdict(dict)
        self.gates = {}
        self.markers = set()
        self.offset = self.step = 0
        self.extend(lines)

    def read(self, path, *, final=False):
        # A live append may stop mid-record (even mid UTF-8 character).
        if not path.exists() and not self.offset:
            return
        with path.open("rb") as log:
            require(log.seek(0, 2) >= self.offset, "observer log truncated")
            log.seek(self.offset)
            complete, newline, tail = log.read().rpartition(b"\n")
            require(not final or not tail, "truncated observer record")
            if newline:
                self.extend(complete.decode().split("\n"))
                self.offset += len(complete) + 1

    def extend(self, lines):
        for line in lines:
            cn, label, attempt, phase, *payload = line.split(maxsplit=4)
            require(
                self.attempts.setdefault(label, attempt) == attempt
                and len(set(self.attempts.values())) == len(self.attempts),
                "ambiguous query/attempt correlation",
            )
            d = json.loads(payload[0]) if payload else {}
            require(isinstance(d, dict), "invalid event details")
            self.step += 1
            event = Event(int(cn), label, d, self.step)
            marker = f"{cn} {label} {phase}"
            self.markers.add(marker)
            if phase in ("produced", "consumed"):
                record = self.batches[attempt, d["edge"], d["sender"], d["receiver"]]
                key = phase, d["sequence"]
                require(type(key[1]) is int and key[1] >= 0, "invalid batch")
            elif phase in INSTANCE_EVENTS:
                require(d.get("instance"), f"missing instance: {marker}")
                record, key = self.members[attempt, d["instance"]], phase
            else:
                require("instance" not in d, f"unexpected instance event: {marker}")
                record, key = self.gates, marker
            require(key not in record, f"duplicate {key}")
            record[key] = event


def check_trace(case, lines, limits, errors=None):
    trace = lines if isinstance(lines, Trace) else Trace(lines)
    if not trace.members:
        raise Blocked("missing instance-level execution evidence")
    concurrent = case in ("concurrent", "tpch-concurrent")
    fault = case in REASONS or case == CROSS
    labels = "ABC" if fault else "AB" if concurrent else "A"
    require(set(trace.attempts) == set(labels), "missing or unrelated query")
    members = trace.members
    groups = check_members(members, limits, labels, case)
    if fault:
        require(not trace.batches, "unexpected stream batches")
        check_cleanup(case, groups, trace, errors or {})
        return
    require(not trace.gates, f"unexpected gates: {list(trace.gates)}")
    if concurrent:
        require(not trace.batches, "unexpected stream batches")
        for cn in range(1, len(limits) + 1):
            # A short non-target execution may finish before its RPC replies.
            # Witness a reply on the controlled overlapping pair instead.
            require(
                any(
                    a["start"].step < b["end"].step
                    and b["start"].step < a["end"].step
                    and all(m["reply"].step < m["end"].step for m in (a, b))
                    for a in groups[cn, "A"]
                    for b in groups[cn, "B"]
                ),
                f"serial execution on CN{cn}",
            )
    elif case == "planning-overlap":
        if trace.batches:
            check_stream(case, members, trace.batches, limits)
        check_planning(trace, limits[0])
    else:
        check_stream(case, members, trace.batches, limits)


def check_members(members, limits, labels, case):
    causes = (
        dict.fromkeys("AB", "deadline") if case == CROSS else {"A": REASONS.get(case)}
    )
    groups = defaultdict(list)
    windows = set()
    for identity, m in members.items():
        if "rejected" in m:
            event = m["rejected"]
            require(1 <= event.cn <= len(limits), "unexpected CN")
            require(
                not (case == "peer-failure" and event.cn == 2 and event.label != "C"),
                "only survivor observations expected before restart",
            )
            require(len(m) == 1 and causes.get(event.label), "invalid rejection")
            continue
        require(
            ordered(m, "accepted", "report") and ordered(m, "accepted", "retired"),
            f"missing or premature report/retirement: {identity}",
        )
        accepted = m["accepted"]
        cn, label = accepted.cn, accepted.label
        require(1 <= cn <= len(limits), "unexpected CN")
        window = accepted.data["window"]
        key = (cn, label, window)
        require(window is not None and key not in windows, f"reused window: {identity}")
        windows.add(key)
        require(
            all(e.cn == cn and e.data["window"] == window for e in m.values()),
            f"changed node or window: {identity}",
        )
        if "build" in m or "built" in m:
            require(ordered(m, "build", "built", "accepted"), "invalid build")
        cause = m["report"].data["cause"]
        if cause != "success":
            require(cause and cause == causes.get(label), f"wrong cause: {identity}")
        if "failed" in m:
            require(cause == "fragment_failed" and "start" in m, "unexpected failure")
        if cause == "success":
            require(ordered(m, "accepted", "reply"), "missing dispatch reply")
            require("stop" not in m and ordered(m, "end", "report"), "invalid success")
        if "start" in m or "end" in m:
            require(
                ordered(m, "accepted", "start", "end", "retired"),
                "invalid execution interval",
            )
            usage = m["start"].data
            limit_ok = case == "downstream-first" or usage["occupied"] <= limits[cn - 1]
            require(
                usage["occupied"] > 0 and limit_ok and usage["demand"] > 0,
                "invalid occupancy",
            )
        if "waiting" in m:
            require(ordered(m, "start", "waiting", "end"), "wait outside execution")
        groups[cn, label].append(m)

    for cn in range(1, len(limits) + 1):
        for label in labels:
            group = groups[cn, label]
            if case == "peer-failure" and cn == 2 and label != "C":
                require(not group, "only survivor observations expected before restart")
                continue
            require(group, f"missing placement on CN{cn}: {label}")
            totals = {m["accepted"].data["total"] for m in group}
            require(
                len(totals) == 1 and min(totals) >= len(group),
                "invalid local instance count",
            )
            if not causes.get(label):
                require(totals == {len(group)}, "incomplete local submission")
    return groups


def check_planning(trace, limit):
    # A build can name its downstream instance without requiring data delivery.
    pairs = {(attempt, tx, rx) for attempt, _, tx, rx in trace.batches}
    if not pairs:
        pairs = {
            (attempt, sender, m["build"].data["receiver"])
            for (attempt, sender), m in trace.members.items()
            if "build" in m and "receiver" in m["build"].data
        }
    if not pairs:
        raise Blocked("missing producer/receiver evidence")
    for attempt, sender, receiver in pairs:
        tx = trace.members[attempt, sender]
        rx = trace.members.get((attempt, receiver))
        require(rx and tx is not rx and "build" in tx, "unbound producer build")
        build = tx["build"]
        require(
            build.data.get("receiver", receiver) == receiver
            and 0 < build.data["occupied"] < limit
            and rx["start"].step < build.step < tx["built"].step < rx["end"].step,
            "producer must build during receiver execution with spare capacity",
        )


def check_stream(case, members, batches, limits):
    require(batches, "no observed data batches")
    for (attempt, edge, sender, receiver), data in batches.items():
        tx, rx = members.get((attempt, sender)), members.get((attempt, receiver))
        require(edge is not None and tx and rx and tx is not rx, "unbound stream")
        source, target = tx["start"].cn, rx["start"].cn
        require(
            (source != target) == (case == "streaming-cross-cn"),
            "wrong stream placement",
        )
        require(ordered(tx, "start", "sender_done", "end"), "sender not live")
        require(
            ordered(
                data, ("produced", 0), ("consumed", 0), ("produced", 1), ("consumed", 1)
            ),
            "need consumption before further production on the same stream",
        )
        done = tx["sender_done"].step
        for (phase, sequence), event in data.items():
            if phase == "consumed":
                require(
                    ordered(data, ("produced", sequence), ("consumed", sequence)),
                    "consumption without prior production",
                )
            elif sequence:
                require(
                    data["consumed", 0].step < event.step, "first batch gate bypassed"
                )
            worker, end = (tx, done) if phase == "produced" else (rx, rx["end"].step)
            start = worker["start"]
            require(
                event.cn == start.cn and start.step < event.step < end,
                "invalid batch placement or interval",
            )
        if case == "downstream-first":
            require(
                limits == [1]
                and "waiting" in rx
                and "build" in tx
                and max(rx["reply"].step, rx["waiting"].step) < tx["build"].step,
                "producer did not follow admitted wait",
            )


def check_cleanup(case, groups, trace, errors):
    gates = trace.gates.copy()

    def gate(marker):
        if marker not in gates:
            raise Blocked(f"missing observation: {marker}")
        return gates.pop(marker)

    reuse = min(
        m["accepted"].step
        for (_, q), group in groups.items()
        if q == "C"
        for m in group
    )
    owners = "AB" if case == CROSS else "A"
    cause = "deadline" if case == CROSS else REASONS[case]
    if case == CROSS:
        cycle = gate("1 A cycle")
        require(cycle.data["other"] == trace.attempts["B"], "wrong dependency cycle")
        admitted = max(gate("1 A admitted").step, gate("2 B admitted").step)
    for cn, label in enumerate(owners, 1):
        prefix = f"{cn} {label} "
        error = gate(prefix + cause).step
        fe = gate(prefix + "fe_error")
        require(error < fe.step and fe.data["cause"] == cause, "wrong FE cause")
        require(
            errors.get(label) and fe.data["error"] == errors[label],
            "wrong client error",
        )
        release = gate(prefix + "released").step
        require(release < reuse, "reuse before retirement")
        active = []
        for m in groups[cn, label]:
            require(m["retired"].step < release, "premature release")
            # An attempt failure cannot rewrite a sibling's completed execution.
            if "end" in m and m["end"].step < error and "failed" not in m:
                require(
                    m["report"].data["cause"] == "success", "rewritten terminal cause"
                )
                continue
            require(
                m["report"].data["cause"] == cause
                and m["accepted"].step < error < m["report"].step,
                "uncorrelated failure",
            )
            require(error < m["retired"].step, "premature retirement")
            if "start" in m:
                require(m["start"].step < error, "start after failure")
                if error < m["end"].step:
                    active.append(m)
        require(active, "target not running at failure")
        if case == CROSS:
            other = "B" if label == "A" else "A"
            queued = gate(f"{cn} {other} queued").step
            require(admitted < queued < cycle.step < error, "wrong admission order")
            require(
                any(m["start"].step < cycle.step for m in active), "owner not active"
            )
            for m in groups[3 - cn, label]:
                require("start" not in m, "queued execution ran")
                require(
                    m["accepted"].step < cycle.step and error < m["report"].step,
                    "invalid queue",
                )
                require(error < m["retired"].step < reuse, "reuse before retirement")
        else:
            check_isolation(case, groups, gate, active, error)
    require(not gates, f"unexpected gates: {list(gates)}")


def check_isolation(case, groups, gate, active, error):
    require(
        any(m["start"].step < error < m["end"].step for m in groups[1, "B"]),
        "control execution did not span failure",
    )
    for m in active:
        require(
            "failed" in m or "stop" in m and error < m["stop"].step < m["end"].step,
            "affected execution not stopped",
        )
    if case == "fragment-failure":
        failed = [m for m in groups[1, "A"] if "failed" in m]
        require(len(failed) == 1, "expected one failing instance")
        origin = failed[0]
        injected = origin["failed"].step
        require(
            origin["start"].step < injected < min(origin["end"].step, error),
            "invalid injection",
        )
        require(
            any(
                m is not origin and "waiting" in m and m["waiting"].step < injected
                for m in active
            ),
            "no waiting peer at failure",
        )
    if case == "peer-failure":
        old, new = gate("1 A streaming_with_2"), gate("2 C new_endpoint")
        first_c = min(m.get("start", m["accepted"]).step for m in groups[2, "C"])
        require(
            old.step < error < new.step < first_c
            and gate("1 B local_only").step < error
            and old.data["endpoint"]
            and new.data["endpoint"]
            and old.data["endpoint"] != new.data["endpoint"],
            "missing dependency or stale peer endpoint",
        )
