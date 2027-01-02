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
LINKED_FAILURES = ("fragment_failed", "peer_lost")
INSTANCE_EVENTS = frozenset(
    "accepted rejected start end report report_retry retired stop build built reply waiting failed sender_done".split()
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


def positive(value):
    return type(value) is int and value > 0


def window_id(value):
    # A runtime window ID and its decimal log representation share one namespace.
    if positive(value):
        return str(value)
    require(
        isinstance(value, str) and value and value == value.strip(), "invalid window"
    )
    if value.lstrip("+-").isdecimal():
        require(
            value.isascii() and value.isdecimal() and value[0] != "0",
            "invalid numeric window",
        )
    return value


def failure_cause(case, label):
    if case == CROSS and label in ("A", "B"):
        return "deadline"
    return REASONS.get(case) if label == "A" else None


def check_stop(member, cause, fault, retired):
    if cause in LINKED_FAILURES and "start" not in member:
        require("stop" in member, "missing linked cancellation")
    if "stop" in member:
        require(
            fault and fault.step < member["stop"].step < retired.step, "invalid stop"
        )


def check_context(phase, event, case, limits):
    if phase == "start":
        require(
            positive(event.data.get("demand")) and positive(event.data.get("occupied")),
            "invalid execution usage",
        )
    if limits is None:
        return
    require(1 <= event.cn <= len(limits), "unexpected CN")
    if "occupied" in event.data:
        require(
            positive(event.data["occupied"])
            and event.data["occupied"] <= limits[event.cn - 1],
            "invalid occupancy",
        )
    if phase == "report":
        cause = event.data.get("cause")
        require(
            cause and cause in ("success", failure_cause(case, event.label)),
            "wrong cause",
        )


def ordered(record, *keys):
    if not all(key in record for key in keys):
        return False
    steps = [record[key].step for key in keys]
    return steps == sorted(steps)


class Trace:
    """One index for both live gates and the final verdict."""

    def __init__(self, lines=(), *, case=None, limits=None):
        self.case, self.limits = case, limits
        self.missing_windows = set()
        self.attempts = {}
        self.members = defaultdict(dict)
        self.windows = set()
        self.batches = defaultdict(dict)
        self.gates = {}
        self.releases = {}
        self.markers = set()
        self.offset = self.step = 0
        self.extend(lines)

    def ready_for(self, markers):
        # Retirement and final reporting can arrive in different reads. Keep the
        # gate closed until a late report can be checked, within the runner watchdog.
        if any("report" not in self.members[key] for key in self.missing_windows):
            return False
        self.require_window_evidence()
        return markers <= self.markers

    def require_window_evidence(self):
        if self.missing_windows:
            raise Blocked(
                f"missing proof of retirement without a window: {self.missing_windows}"
            )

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
            require(
                "demand" not in d or phase == "start", "unexpected execution demand"
            )
            require(
                "occupied" not in d or phase in ("build", "start"),
                "unexpected occupancy",
            )
            if phase in ("produced", "consumed"):
                record = self.batches[attempt, d["edge"], d["sender"], d["receiver"]]
                key = phase, d["sequence"]
                require(type(key[1]) is int and key[1] >= 0, "invalid batch")
            elif phase in INSTANCE_EVENTS:
                require(d.get("instance"), f"missing instance: {marker}")
                record, key = self.members[attempt, d["instance"]], phase
                if phase == "report_retry":
                    # A resend is evidence about the first write. It cannot
                    # supply a missing milestone or move a live gate.
                    self.check_member_event(attempt, record, "report", event)
                    require(
                        "report" in record
                        and isinstance(d.get("report_id"), str)
                        and d["report_id"].strip()
                        and record["report"].data == d,
                        "unmatched final status retry",
                    )
                    continue
                self.check_member_event(attempt, record, phase, event)
            else:
                require(
                    "instance" not in d and "window" not in d,
                    f"unexpected instance event: {marker}",
                )
                record, key = self.gates, marker
            require(key not in record, f"duplicate {key}")
            record[key] = event
            if phase == "released":
                self.check_release(attempt, event.cn, marker)
                continue
            self.markers.add(marker)
            if (
                phase == "retired"
                and attempt in self.releases
                and not self.missing_windows
            ):
                release, pending = self.releases[attempt]
                pending.remove(d["instance"])
                if not pending:
                    self.markers.add(release)

    def check_release(self, attempt, cn, marker):
        if not self.members:
            raise Blocked(f"missing owner evidence: {marker}")
        ran = False
        pending = set()
        for (a, instance), m in self.members.items():
            if a != attempt or "accepted" not in m:
                continue
            if m["accepted"].cn == cn:
                require("retired" in m, "premature release")
                ran |= "start" in m
            elif "retired" not in m:
                pending.add(instance)
        require(ran, "release without a running owner")
        # Retain the actual gate step, but do not unblock C before remote cleanup.
        self.releases[attempt] = marker, pending
        if not pending and not self.missing_windows:
            self.markers.add(marker)

    def check_member_event(self, attempt, m, phase, event):
        # Check identity and binding before publishing a live injection marker.
        d = event.data
        check_context(phase, event, self.case, self.limits)
        require(all(e.cn == event.cn for e in m.values()), "changed member CN")
        if phase == "rejected":
            require(not m and set(d) == {"instance"}, "invalid rejection")
            return
        require("rejected" not in m, "event after rejection")
        if phase == "report":
            require(
                d.get("sent") is True and d.get("done") is True,
                "missing evidence of a sent final status",
            )
        if phase == "accepted":
            require(attempt not in self.releases, "submission after release")
            require(positive(d.get("total")), "invalid local instance count")
            require(
                "build" not in m or "built" in m, "submission before build completed"
            )
        elif phase in ("build", "built"):
            require("accepted" not in m, "build after submission")
            if phase == "built":
                require("build" in m, "missing build start")
            elif "occupied" in d:
                require(positive(d["occupied"]), "invalid build occupancy")
        else:
            require("accepted" in m, f"{phase} before submission")

        window = d.get("window")
        optional = phase in ("build", "built", "accepted", "reply")
        if optional and "window" not in d:
            return
        if phase in ("stop", "report", "retired") and "start" not in m:
            # Only an explicit null at retirement attests to no window ever opening.
            require(
                window is None
                and all(e.data.get("window") is None for e in m.values()),
                "window without execution",
            )
            if phase == "report":
                require(d.get("cause") in REASONS.values(), "invalid unstarted outcome")
            if phase == "retired":
                # A linked stop cannot arrive after retirement, unlike the report.
                cause = failure_cause(self.case, event.label)
                if cause in LINKED_FAILURES:
                    fault = self.gates.get(f"{event.cn} {event.label} {cause}")
                    check_stop(m, cause, fault, event)
                if "window" not in d:
                    self.missing_windows.add((attempt, d["instance"]))
            return

        d["window"] = window = window_id(window)
        require(
            all(e.data.get("window", window) == window for e in m.values()),
            "changed window",
        )
        if phase == "start":
            require(not m.keys() & {"stop", "report", "retired"}, "invalid start")
            key = event.cn, attempt, window
            require(key not in self.windows, "reused window")
            self.windows.add(key)
        elif phase == "retired":
            require("end" in m, "retirement before execution ended")
        elif not optional and phase != "report":
            require("start" in m and "end" not in m, "event outside execution")


def check_trace(case, lines, limits, errors=None):
    trace = (
        lines if isinstance(lines, Trace) else Trace(lines, case=case, limits=limits)
    )
    if not trace.members:
        raise Blocked("missing instance-level execution evidence")
    concurrent = case in ("concurrent", "tpch-concurrent")
    fault = case in REASONS or case == CROSS
    labels = "ABC" if fault else "AB" if concurrent else "A"
    require(set(trace.attempts) == set(labels), "missing or unrelated query")
    members = trace.members
    if (trace.case, trace.limits) != (case, limits):
        # An independently assembled trace may not have had the runner's limits.
        for member in members.values():
            for phase, event in member.items():
                check_context(phase, event, case, limits)
    groups = check_members(members, limits, labels, case)
    if fault:
        require(not trace.batches, "unexpected stream batches")
        check_cleanup(case, groups, trace, errors or {})
        trace.require_window_evidence()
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
    groups = defaultdict(list)
    for identity, m in members.items():
        if "rejected" in m:
            event = m["rejected"]
            require(
                not (case == "peer-failure" and event.cn == 2 and event.label != "C"),
                "only survivor observations expected before restart",
            )
            require(failure_cause(case, event.label), "invalid rejection")
            continue
        require(
            ordered(m, "accepted", "report") and ordered(m, "accepted", "retired"),
            f"missing or premature report/retirement: {identity}",
        )
        accepted = m["accepted"]
        cn, label = accepted.cn, accepted.label
        cause = m["report"].data["cause"]
        if "failed" in m:
            require(cause == "fragment_failed" and "start" in m, "unexpected failure")
        if cause == "success":
            require("reply" in m, "missing dispatch reply")
            require("stop" not in m and ordered(m, "end", "report"), "invalid success")
        if "start" in m or "end" in m:
            require(
                ordered(m, "accepted", "start", "end", "retired"),
                "invalid execution interval",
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
            if not failure_cause(case, label):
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
            and "occupied" in build.data
            and build.data["occupied"] < limit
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
        if "build" in tx and "receiver" in tx["build"].data:
            require(tx["build"].data["receiver"] == receiver, "wrong stream receiver")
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
    cause = failure_cause(case, "A")
    if case == CROSS:
        cycle = gate("1 A cycle")
        require(cycle.data["other"] == trace.attempts["B"], "wrong dependency cycle")
        admissions = {1: gate("1 A admitted").step, 2: gate("2 B admitted").step}
    for cn, label in enumerate(owners, 1):
        prefix = f"{cn} {label} "
        fault = gate(prefix + cause)
        error = fault.step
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
            check_stop(m, cause, fault, m["retired"])
            if "start" in m:
                require(m["start"].step < error, "start after failure")
                if error < m["end"].step:
                    active.append(m)
        require(active, "target not running at failure")
        for m in active:
            require(
                "failed" in m or ordered(m, "stop", "end"),
                "affected execution not stopped",
            )
        if case == CROSS:
            other = "B" if label == "A" else "A"
            queued = gate(f"{cn} {other} queued").step
            require(
                max(admissions.values()) < queued < cycle.step < error
                and any(m["accepted"].step < queued for m in groups[cn, other]),
                "wrong admission order",
            )
            require(
                any(
                    m["accepted"].step < admissions[cn] < m["start"].step < cycle.step
                    for m in active
                ),
                "owner not active",
            )
            for m in groups[3 - cn, label]:
                require("start" not in m, "queued execution ran")
                require(
                    m["accepted"].step < cycle.step and error < m["report"].step,
                    "invalid queue",
                )
                require(error < m["retired"].step < reuse, "reuse before retirement")
                check_stop(m, cause, fault, m["retired"])
        else:
            check_isolation(case, groups, gate, active, error)
    require(not gates, f"unexpected gates: {list(gates)}")


def check_isolation(case, groups, gate, active, error):
    require(
        any(m["start"].step < error < m["end"].step for m in groups[1, "B"]),
        "control execution did not span failure",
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
