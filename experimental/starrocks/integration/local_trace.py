"""Translate one local Gather journal to the harness's instance and batch events."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from uuid import UUID

from .local_wire import check_reply, native_uint, record_report, require, verify_plan

EVIDENCE_VERSION = 1
LOCAL_CASES = ("planning-overlap", "streaming-local", "downstream-first")
CPP_EVENTS = frozenset(
    "bind open waiting end drain split_request split_allowed scan_gate generated "
    "publish enqueued pulled projected collected sender_done".split()
)
DEPLOYMENT = frozenset(
    "rpc request registered build built route bind accepted open".split()
)
# These records carry the query ID first and can belong to the MySQL
# client's auxiliary query. Other records identify their owner separately.
QUERY_EVENTS = frozenset(
    "reply build_gate route build built accepted bind publish finished retire cancel drain".split()
)
REPORT_EVENTS = frozenset(
    "decision sending transport sent response exhausted invalid_response".split()
)


def window_id(value):
    # Admission reserves the high bit of query_id_t for priority ordering.
    return native_uint(value, bits=31)


def window_fields(args):
    return (window_id(args[0]), *map(native_uint, args[1:]))


def records(data, name="native"):
    """Decode complete LF-delimited records identically from a live or sealed file."""
    if not data:
        return []
    require(data.endswith(b"\n"), f"truncated {name} record")
    text = data.decode()
    # splitlines() would silently repair a missing LF at other separators.
    require(
        not re.search(r"[\r\v\f\x1c-\x1e\x85\u2028\u2029]", text),
        f"invalid {name} record separator",
    )
    return text[:-1].split("\n")


def validate_manifest(manifest, *, legacy=False):
    if legacy:
        require(
            not {"local_observer_version", "abort_gate", "hold_root_eos"}.intersection(
                manifest
            ),
            "legacy mode requires a pre-gate archive",
        )
    if "local_observer_version" in manifest:
        version = manifest["local_observer_version"]
        require(
            type(version) is int and version == EVIDENCE_VERSION,
            "unsupported local observer version",
        )
        require(
            "abort_gate" in manifest
            and manifest["abort_gate"] in (None, "scan", "build")
            and type(manifest.get("hold_root_eos")) is bool
            and type(manifest.get("allow_faults")) is bool,
            "missing gate configuration",
        )
    require(
        manifest.get("case") in LOCAL_CASES
        and manifest.get("cn_count") == 1
        and manifest.get("local_gather") is True,
        "unsupported local Gather run",
    )
    limits = manifest["limits"]
    require(
        len(limits) == 1
        and type(limits[0]) is int
        and (
            limits == [1] if manifest["case"] == "downstream-first" else limits[0] >= 2
        ),
        "wrong CN limit",
    )
    if manifest.get("abort_gate"):
        require(
            manifest.get("allow_faults") is True
            and manifest["abort_gate"] in ("build", "scan"),
            "unauthorized gate fault",
        )


def input_dir(run, manifest):
    # Copies retain the absolute paths seen by the CN in the original run.
    root = Path(manifest.get("runs", run.parent))
    return (root / run.name if root.is_absolute() else run) / "data"


# The MySQL CLI's version query uses a metadata-only plan unsupported by
# this CN. An unrelated planning, gate or storage error must fail the run.
VERSION_REJECTION = (
    '["unsupported plan node TPlanNodeType(19) at node 0: '
    'plan node is outside the v1 StarRocks slice"]'
)


@dataclass
class Auxiliary:
    """The CLI's scan-free request fails planning on this CN.

    Rejection starts two independent paths. RPC delivery may race cleanup.
    """

    member: str
    built: bool = False
    rejection: tuple = ()
    cancelled: bool = False
    finished: bool = False
    retired: bool = False
    replied: bool = False

    def consume(self, phase, args, rpc, outcomes, *, overlapping):
        if phase == "build":
            require(
                not self.built
                and args[1:4] == [self.member, "0", "0"]
                and args[4:] in (["0", "0"], ["1", "0"]),
                "wrong auxiliary build",
            )
            self.built = True
        elif phase == "cancel":
            require(self.rejection and not self.finished, "invalid auxiliary cancel")
            self.cancelled = True
        elif phase == "finished":
            # The idle flag covers the entire runtime. The next query may
            # already hold a permit after the CLI received its reply.
            # That query still has to finish globally idle before reuse.
            require(
                self.cancelled
                and not self.finished
                and (
                    args[1:] == ["false", "true"]
                    or (overlapping and args[1:] == ["false", "false"])
                ),
                "invalid auxiliary finish",
            )
            self.finished = True
        elif phase == "retire":
            require(self.finished and not self.retired, "invalid auxiliary retirement")
            self.retired = True
        elif phase == "reply":
            require(
                not self.replied
                and args[1] == self.member
                and tuple(args[2:5]) == rpc[:3]
                and outcomes.get(args[2]) == args[5] != "0",
                "wrong auxiliary reply",
            )
            self.replied = True
        else:
            raise ValueError("unexpected auxiliary execution")


@dataclass
class ScanProgress:
    """Single coalescer with at most one requested, unreleased split."""

    coalescer: str | None = None
    released: int = 0
    pending_rows: int = 0
    released_rows: int = 0
    generated_rows: int = 0
    confirmed: bool = False

    @property
    def second_pending(self):
        return self.released == 1 and self.pending_rows > 0

    def request(self, fields, data_dir, target):
        handle, n, cap, rows, slices, file = fields
        cap, rows = native_uint(cap), native_uint(rows)
        require(cap > 0, "invalid scan target")
        require(self.coalescer in (None, handle), "unbound coalescer")
        require(
            Path(file) in {data_dir / f"rows{i}.parquet" for i in range(4)},
            "unrelated split",
        )
        require(rows and native_uint(slices), "empty split")
        require(target is None or cap == target, "unexpected scan target")
        require(
            native_uint(n) == self.released and not self.pending_rows, "missing split"
        )
        self.pending_rows = rows
        self.coalescer = handle

    def allow(self, handle, n):
        require(
            handle == self.coalescer
            and native_uint(n) == self.released
            and self.pending_rows
            and (not self.released or self.confirmed),
            "ungated split",
        )
        self.released_rows += self.pending_rows
        self.pending_rows = 0
        self.released += 1

    def produce(self, rows):
        # Splits and batches need not be 1:1. The second batch still needs
        # the gate, and pending rows never fund a non-expanding scan.
        require(self.released, "production before first split release")
        require(
            not self.generated_rows or self.released >= 2, "premature second production"
        )
        require(
            self.generated_rows + rows <= self.released_rows,
            "production exceeds released scan rows",
        )
        self.generated_rows += rows


class Observation:
    def __init__(
        self, run, manifest, out, *, previous=None, legacy=False, expected_rows=None
    ):
        # The follow-up probe reuses the same deployment and terminal checks.
        self.previous = previous
        self.legacy = legacy
        self.count = 1 if previous else 2
        self.abort_gate = manifest.get("abort_gate")
        self.failure = None
        self.cancelled = False
        self.failed_replies = set()
        self.completed_queries = None
        self.run, self.out = run, out
        self.expected_rows = expected_rows
        self.hold_eos = False if previous else manifest.get("hold_root_eos")
        self.data_dir = input_dir(run, manifest)
        self.scan_bytes = manifest.get("scan_bytes")
        self.fe_port = manifest.get("fe_ports", {}).get("rpc_port")
        self.limit = manifest["limits"][0]
        self.port = manifest["cn_ports"]["1"]["brpc-port"]
        self.records = 0

        # Query identity and deployment. A binding remains provisional
        # until its registry handoff, even when the native object exists.
        self.query = self.generation = self.runtime = None
        self.sender = self.receiver = None
        self.edge = self.sender_slot = self.partition = None
        self.auxiliary = {}
        self.rpc, self.outcomes, self.wire = {}, {}, {}
        self.requests, self.registered, self.inputs = set(), set(), {}
        self.plans, self.workers, self.objects = {}, {}, {}
        self.pending, self.rejected = {}, {}
        self.accepted, self.replies = set(), set()

        # The two execution windows share one admission permit.
        self.windows, self.members = {}, {}
        self.ended, self.joined = set(), set()
        self.initial_permit = self.waiting = False
        # A socket ACK authorizes a gate. The CN confirms it separately.
        self.released_gates = set()
        self.build_gated = self.eos_ack = False

        # One local edge, from scan through the collector.
        self.scan = ScanProgress()
        self.generated, self.data, self.rows = {}, {}, {}
        self.sequences, self.enqueued = set(), set()
        # A pull starts a chain. Each projection transfers its source ID to
        # the child and reserves the spent ID so it cannot be reused.
        self.sources: dict[int, int | None] = {}
        self.eos = self.sender_done = False

        # Native tickets allocate a serial once per decision across this CN.
        self.serials = previous.serials.copy() if previous else set()
        self.generations = previous.generations.copy() if previous else {}
        self.reports = {}
        self.settled, self.fetches = set(), []
        self.idle = self.drained = self.retired = False

    def attempt(self, query):
        query = str(UUID(query))
        if self.previous:
            require(query != self.previous.query, "primary event in reuse journal")
        require(query not in self.auxiliary, "inconsistent RPC identity")
        require(self.query in (None, query), "ambiguous query or retry")
        self.query = query

    def _same_generation(self, generation):
        return self.generation in (None, generation) and all(
            g == generation for g, _ in self.pending.values()
        )

    def claim_generation(self, query, generation):
        # The registry allocates once per query, including rejected CLI
        # requests. Interleaved logs need not follow allocation order.
        number = native_uint(generation)
        require(
            number and self.generations.get(number, query) == query,
            "generation reused across queries",
        )
        if self.previous:
            require(number > max(self.previous.generations), "stale probe generation")
        self.generations[number] = query

    def event(self, name, instance=None, **details):
        if self.out is None:
            return
        if instance:
            details["instance"] = instance
            if instance in self.windows:
                details["window"] = self.windows[instance]
        print(
            f"1 A {self.query} {name} {json.dumps(details)}", file=self.out, flush=True
        )

    def terminal(self, phase, fields):
        query, member, generation, backend, coord, serial, n, done, code, *rest = fields
        self.attempt(query)
        if self.failure and phase == "decision":
            require(
                self.cancelled and not self.drained, "failure decision outside cleanup"
            )
        require(
            member in self.accepted
            and (self.failure or (member in self.joined and member in self.ended)),
            "terminal before execution completion",
        )
        require(
            generation == self.generation and (backend, coord) == self.wire[member],
            "wrong FE report identity",
        )
        require(member in self.windows, "missing terminal window")
        if phase == "decision":
            require(
                serial.isascii()
                and serial.isdecimal()
                and not serial.startswith("0")
                and int(serial) < 2**64
                and serial not in self.serials,
                "invalid or reused report serial",
            )
            if self.previous:
                require(
                    int(serial) > max(map(int, self.previous.serials)),
                    "stale report serial",
                )
            self.serials.add(serial)
        if record_report(
            self.reports,
            member,
            phase,
            serial,
            n,
            done,
            code,
            rest,
            failure=self.failure,
            legacy_peer=self.legacy and member == self.receiver,
        ):
            self.event(
                "report",
                member,
                cause="failure" if self.failure else "success",
                done=True,
                sent=True,
            )

    def auxiliary_complete(self):
        return all(aux.retired and aux.replied for aux in self.auxiliary.values())

    def deployment(self):
        return {m: v for (q, m), v in self.rpc.items() if q == self.query}

    def registered_all(self):
        return self.requests == self.registered == self.rpc.keys()

    def delivery_complete(self):
        """Both success and disconnect must close every accepted instance."""
        return (
            self.idle
            and self.retired
            and self.auxiliary_complete()
            and not self.pending
            and self.accepted == self.replies == self.settled == self.reports.keys()
            and all(r["sent"] and r["complete"] for r in self.reports.values())
        )

    def complete(self):
        return (
            self.delivery_complete()
            and len(self.accepted) == self.count
            and self.joined == self.ended == self.windows.keys() == self.accepted
            and self.fetches == ["false", "true"]
            and not self.scan.pending_rows
            and (
                self.previous is not None
                or (
                    self.build_gated
                    and self.scan.confirmed
                    and self.eos
                    and self.sender_done
                    and self.drained
                )
            )
            and not self.rejected
        )

    def consume(self, line):
        self.records += 1
        try:
            origin, _, phase, *args = line.split()
            require(
                origin == ("cpp" if phase in CPP_EVENTS else "rust"),
                "wrong journal source",
            )
            if phase in {"cancel", "retire"}:
                require(len(args) == 1, f"invalid {phase} record length")
            elif phase == "reply":
                check_reply(args)
            self._consume(phase, args)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"raw record {self.records}: {exc}") from exc

    def _consume(self, phase, a):
        # Failure has no successful joins. Drain still closes every execution
        # window, even when a report or the registry retirement is outstanding.
        if self.drained or self.idle:
            require(
                phase not in CPP_EVENTS | DEPLOYMENT and phase != "joined",
                "execution after drain or finish",
            )
        if self.failure:
            require(
                phase not in DEPLOYMENT
                and phase not in {"split_request", "split_allowed", "sender_done"},
                "deployment or new work after disconnect",
            )
        if phase in QUERY_EVENTS:
            q = a[0]
            if q in self.auxiliary:
                aux = self.auxiliary[q]
                key = q, aux.member
                require(key in self.registered, "unregistered auxiliary request")
                live = any(self._live(m) for m in self.windows)
                # A measured build can already hold the shared permit before
                # its first open. Registration alone cannot establish this.
                admitted = (
                    self.initial_permit and not self.windows and not self.rejected
                )
                aux.consume(
                    phase,
                    a,
                    self.rpc[key],
                    self.outcomes,
                    overlapping=live or admitted,
                )
                return
            self.attempt(q)
        if phase in {"rpc", "request", "registered"}:
            self._register(phase, a)
        elif phase == "rejected":
            self._rejected(a)
        elif phase == "outcome":
            self._outcome(a)
        elif phase == "reply":
            self._reply(a)
        elif phase in REPORT_EVENTS:
            self.terminal(phase, a)
        elif phase in {"settled", "fetch", "eos_gate"}:
            self._result(phase, a)
        elif phase in {"route", "build", "built"}:
            self._plan(phase, a)
        elif phase in {"accepted", "bind"}:
            self._handoff(phase, a)
        elif phase in {"open", "waiting", "end", "joined"}:
            self._window(phase, a)
        elif phase in {"drain", "finished", "retire"}:
            self._cleanup(phase, a)
        elif phase == "cancel" and self.failure:
            # The registry rejects every pending deployment before cancelling
            # its owner. A reply or status delivery may still be in flight.
            require(
                self.inputs.keys() - self.accepted == self.rejected.keys(),
                "cancellation before deployment rejection",
            )
            self.cancelled = True
        elif phase == "build_gate":
            require(
                "build" in self.released_gates
                and not self.build_gated
                and a[1:] == [self.receiver, "true"],
                "build gate aborted",
            )
            self.build_gated = True
        elif phase == "scan_gate":
            require(
                "scan" in self.released_gates
                and not self.scan.confirmed
                and not self.ended
                and not self.eos
                and self.scan.second_pending
                and a == ["true"],
                "scan gate aborted",
            )
            self.scan.confirmed = True
        else:
            self._batch(phase, a)

    def _register(self, phase, a):
        if phase == "rpc":
            query, member, rpc, i, count, kind, backend, coord = a
            query = str(UUID(query))
            require(all(m != member for _, m in self.rpc), "duplicate RPC member")
            require(
                (i, count) == ("0", "1") and kind in ("single", "batch"),
                "this profile requires one member per deployment RPC",
            )
            require(
                not any(v[:2] == (rpc, i) for v in self.rpc.values()),
                "reused batch position",
            )
            call = native_uint(rpc)
            require(call > 0, "invalid RPC ID")
            # An unregistered third deployment for this query is already
            # contradictory. Do not let it hide outside the gate's input set.
            require(
                sum(q == query for q, _ in self.rpc) < self.count,
                "extra deployment RPC",
            )
            if self.previous:
                require(
                    all(
                        query != q and member != m and call > int(deployment[0])
                        for (q, m), deployment in self.previous.rpc.items()
                    ),
                    "reused primary RPC identity",
                )
            self.rpc[query, member] = (rpc, i, count, kind, backend, coord)
        elif phase == "request":
            q, member, count, scans, inputs = a
            q = str(UUID(q))
            if self.previous:
                require(q != self.previous.query, "primary request in reuse journal")
            key = q, member
            require(key in self.rpc and key not in self.requests, "unmatched request")
            self.requests.add(key)
            # The MySQL CLI can issue a separate scan-free version query.
            # Its shape alone must never exempt an existing attempt.
            if (count, scans, inputs) == ("1", "0", "0"):
                require(
                    q != self.query and q not in self.auxiliary,
                    "attempt changed placement",
                )
                require(
                    self.rpc[key][4:] == ("0", f"127.0.0.1:{self.fe_port}"),
                    "wrong auxiliary deployment route",
                )
                self.auxiliary[q] = Auxiliary(member)
            else:
                self.attempt(q)
                require(native_uint(count) == self.count, "wrong request placement")
                require(
                    (scans, inputs) in {("1", "0"), ("0", "1")}
                    and (not self.previous or scans == "1")
                    and inputs not in self.inputs.values(),
                    "wrong request role",
                )
                self.inputs[member] = inputs
        elif phase == "registered":
            q, member, count = a
            key = q, member
            require(
                key in self.requests and key not in self.registered,
                "unmatched registration",
            )
            require(
                native_uint(count) == (1 if q in self.auxiliary else self.count),
                "wrong registration count",
            )
            self.registered.add(key)

    def _rejected(self, fields):
        member, generation, code, *details = fields
        for query, aux in self.auxiliary.items():
            if member == aux.member:
                require(
                    aux.built
                    and not aux.rejection
                    and native_uint(generation) > 0
                    and code == "6"
                    and " ".join(details) == VERSION_REJECTION,
                    "invalid auxiliary rejection",
                )
                self.claim_generation(query, generation)
                aux.rejection = (code, *details)
                return
        if self.failure:
            require(
                not self.cancelled
                and not self.drained
                and self.rpc[self.query, member][0] not in self.outcomes,
                "late submission rejection",
            )
            require(
                code == "6" and " ".join(details) == f'["{self.failure}"]',
                "wrong rejection cause",
            )
        require(
            (self.query, member) in self.registered
            and member not in self.accepted | self.rejected.keys()
            and int(code) != 0
            and self._same_generation(generation),
            "unmatched submission rejection",
        )
        self.claim_generation(self.query, generation)
        self.pending.pop(member, None)
        self.rejected[member] = code

    def _outcome(self, fields):
        # RPC IDs are unique in this one-member-per-call profile.
        rpc, code, *details = fields
        key = next((key for key, info in self.rpc.items() if info[0] == rpc), None)
        require(key, "unmatched RPC outcome")
        require(rpc not in self.outcomes, "duplicate RPC outcome")
        query, member = key
        if query in self.auxiliary:
            aux = self.auxiliary[query]
            require(
                member == aux.member and (code, *details) == aux.rejection,
                "wrong auxiliary outcome",
            )
        elif code == "0":
            require(
                query == self.query and member in self.accepted,
                "success outcome before handoff",
            )
            require(details == ["[]"], "success outcome carries an error")
        else:
            require(self.failure, "failure outcome before disconnect")
            require(
                query == self.query
                and self.rejected.get(member) == code
                and " ".join(details) == f'["{self.failure}"]',
                "wrong rejection outcome",
            )
        self.outcomes[rpc] = code

    def _reply(self, fields):
        q, member, rpc, i, count, code, _, _ = fields
        if self.failure and code != "0":
            require(
                member not in self.failed_replies
                and self.rpc[q, member][:3] == (rpc, i, count)
                and self.outcomes[rpc] == self.rejected[member] == code,
                "unmatched rejection reply",
            )
            self.failed_replies.add(member)
            return
        require(
            member in self.accepted and member not in self.replies,
            "reply before handoff or duplicate reply",
        )
        require(
            self.rpc[q, member][:3] == (rpc, i, count)
            and self.outcomes[rpc] == code == "0",
            "failed or misassociated deployment reply",
        )
        self.replies.add(member)
        self.event("reply", member)

    def _result(self, phase, a):
        if phase == "settled":
            q, m, generation, serial = a
            self.attempt(q)
            require(
                m not in self.settled
                and generation == self.generation
                and serial == self.reports[m]["serial"]
                and self.reports[m]["complete"],
                "unmatched report completion",
            )
            self.settled.add(m)
        elif phase == "fetch":
            q, m, generation, eos, retired = a
            self.attempt(q)
            # The registry publishes the result after finished. The retire
            # log is written after publication and may race a valid fetch.
            require(self.idle and not self.failure, "fetch before successful finish")
            require(
                m == self.receiver
                and generation == self.generation
                and retired == "true",
                "wrong result owner",
            )
            self.fetches.append(eos)
        elif phase == "eos_gate":
            require(
                "eos" in self.released_gates
                and not self.eos_ack
                and a == [self.receiver]
                and self.complete(),
                "premature EOS gate",
            )
            self.eos_ack = True

    def _plan(self, phase, a):
        if phase == "route":
            _, sender, receiver, edge, slot, worker = a
            require(
                self.build_gated
                and self.sender is None
                and native_uint(worker) == 1
                and receiver == self.receiver
                and native_uint(edge) == self.edge
                and slot == "0"
                and (self.query, sender) in self.registered
                and self.inputs.get(sender) == "0",
                "wrong route",
            )
            self.sender, self.sender_slot = sender, int(slot)
        elif phase == "build":
            _, instance, worker, live, occupied, dependencies = a
            require(
                (self.query, instance) in self.registered, "build without registration"
            )
            require(
                self.inputs[instance] == dependencies,
                "request role disagrees with build",
            )
            worker, live, occupied = map(native_uint, (worker, live, occupied))
            require(
                worker not in self.workers and instance not in self.workers.values(),
                "duplicate worker",
            )
            self.workers[worker] = instance
            details = {"occupied": occupied} if occupied else {}
            if self.previous or dependencies == "1":
                # Admission runs concurrently with initial planning. Only open
                # proves the permit is live. No other member can be running yet.
                require(
                    self.receiver is None
                    and occupied in (0, 1)
                    and live == 0
                    and worker == 0,
                    "invalid initial build",
                )
                self.receiver = instance
                self.initial_permit = occupied == 1
            else:
                require(
                    instance == self.sender and worker == 1,
                    "sender mismatch",
                )
                # The CN reports admission_matches(live, 1, 0, 0) here.
                require(occupied == 1, "producer admission mismatch")
                require(live == 1 and self.build_gated, "build gate bypassed")
                details["receiver"] = self.receiver
            self.event("build", instance, **details)
        elif phase == "built":
            _, member, dump = a
            require(
                member in self.workers.values() and member not in self.plans,
                "unexpected build",
            )
            verify_plan(self, member, dump)
            self.event("built", member)

    def _handoff(self, phase, a):
        if phase == "accepted":
            _, member, count, generation = a
            require(
                member in self.plans
                and member not in self.accepted | self.rejected.keys(),
                "handoff without a unique build",
            )
            require(
                native_uint(generation) > 0 and self._same_generation(generation),
                "foreign handoff attempt",
            )
            require(native_uint(count) == self.count, "wrong handoff count")
            self.claim_generation(self.query, generation)
            self.generation = generation
            self.accepted.add(member)
            if member in self.pending:
                _, handle = self.pending.pop(member)
                self.objects[handle] = member
            self.event("accepted", member, total=int(count))
        elif phase == "bind":
            _, generation, worker, handle = a
            instance = self.workers[native_uint(worker)]
            require(
                instance in self.plans
                and instance not in self.rejected
                and self._same_generation(generation)
                and instance not in self.pending
                and all(h != handle for _, h in self.pending.values())
                and handle not in self.objects
                and instance not in self.objects.values(),
                "ambiguous binding",
            )
            # Queued submission can fail after the native bind. Only registry
            # handoff authorizes a window or a successful deployment reply.
            if instance in self.accepted:
                self.objects[handle] = instance
            else:
                self.pending[instance] = generation, handle

    def _live(self, member):
        return (
            member in self.windows
            and member not in self.ended
            and member not in self.reports
        )

    def _window(self, phase, a):
        if phase == "open":
            handle, window, occupied, live, limit, runtime = a
            require(handle in self.objects, "open before confirmed binding")
            instance = self.objects[handle]
            window = window_id(window)
            occupied, live = map(native_uint, (occupied, live))
            # One logical query may have two concurrent execution windows.
            require(occupied == 1, "expected exactly one active logical query")
            if self.previous:
                require(
                    runtime == self.previous.runtime
                    and window > max(self.previous.members),
                    "probe requires a fresh window on the original runtime",
                )
            require(
                self.runtime in (None, runtime)
                and native_uint(limit) == self.limit
                and live == len(self.windows) + 1
                and not self.ended,
                "runtime/limit changed",
            )
            require(
                instance not in self.windows
                and window not in self.members
                and window > 0,
                "duplicate window",
            )
            self.runtime = runtime
            self.members[window] = instance
            self.windows[instance] = window
            # Live windows plus still-unopened inputs from the validated one-edge roster.
            self.event(
                "start",
                instance,
                occupied=occupied,
                demand=live + int(self.inputs[instance]),
            )
        elif phase == "waiting":
            (window,) = a
            instance = self.members[window_id(window)]
            require(
                not self.previous
                and instance == self.receiver
                and self._live(instance),
                "waiting outside receiver execution",
            )
            if not self.waiting:
                self.event("waiting", instance)
                self.waiting = True
        elif phase == "end":
            (handle,) = a
            member = self.objects[handle]
            require(self._live(member), "unexpected end")
            if member == self.receiver and not self.previous and not self.failure:
                # The inbox records EOS before on_end can finish the source.
                # The sender can still be returning from finish() at this point.
                require(self.eos, "receiver ended before EOS publication")
            self.event("end", member)
            self.ended.add(member)
        elif phase == "joined":
            (member,) = a
            require(
                not self.failure
                and member in self.ended
                and member not in self.joined
                and member not in self.reports,
                "unexpected join",
            )
            if member == self.sender:
                require(self.sender_done, "missing sender_done")
            self.joined.add(member)

    def _cleanup(self, phase, a):
        if phase == "drain":
            require(
                not self.previous and not self.drained
                # A decision is synchronous at ticket drop. Delivery can lag.
                and self.reports.keys() == self.accepted
                and (
                    self.cancelled
                    if self.failure
                    else len(self.joined) == self.count
                    and self.joined == self.ended == self.accepted
                )
                and len(a) == 15
                and native_uint(a[1]) == 0
                and native_uint(a[2]) > 0
                and not any(map(native_uint, a[3:])),
                "premature or incomplete drain",
            )
            # A cumulative admission counter, independent of the CN attempt ID.
            self.completed_queries = int(a[2])
            self.drained = True
        elif phase == "finished":
            require(
                not self.idle
                and (
                    self.drained
                    or (
                        self.previous
                        and len(self.joined) == 1
                        and self.reports.keys() == self.accepted
                    )
                )
                and a[1:] == ["false" if self.failure else "true", "true"],
                "query did not finish idle",
            )
            self.idle = True
        elif phase == "retire":
            require(
                self.idle
                and not self.retired
                and self.windows.keys() == self.accepted
                and (self.failure or self.joined == self.ended == self.accepted),
                "premature retirement",
            )
            self.retired = True
            for member in self.windows:
                self.event("retired", member)

    def _batch(self, phase, a):
        if self.previous:
            require(phase == "collected", "unexpected probe event")
        # On abort, a peer can still run until its own decision or end.
        if phase in {"generated", "publish", "sender_done"}:
            require(self.sender not in self.reports, "production after sender decision")
        if phase in {"split_request", "split_allowed", "generated"}:
            require(
                self.sender in self.windows
                and self.sender not in self.ended
                and not self.eos,
                "scan outside producer execution",
            )
            self._scan(phase, a)
        elif phase in {"publish", "sender_done"}:
            require(
                self._live(self.sender),
                "publication outside sender execution",
            )
            self._publish(phase, a)
        elif phase in {"enqueued", "pulled", "projected", "collected"}:
            require(
                self._live(self.receiver),
                "batch after receiver end or decision",
            )
            self._receive(phase, a)
        else:
            raise ValueError(f"unexpected batch event {phase}")

    def _scan(self, phase, a):
        if phase == "split_request":
            self.scan.request(a, self.data_dir, self.scan_bytes)
        elif phase == "split_allowed":
            self.scan.allow(*a)
        elif phase == "generated":
            window, batch, rows = window_fields(a)
            require(
                self.members[window] == self.sender and rows > 0, "invalid production"
            )
            require(
                batch not in self.generated and batch not in self.sources,
                "duplicate batch",
            )
            self.scan.produce(rows)
            self.generated[batch] = rows

    def _publish(self, phase, a):
        if phase == "sender_done":
            (window,) = a
            require(
                self.eos and self.members[window_id(window)] == self.sender,
                "missing EOS",
            )
            require(not self.sender_done, "duplicate sender_done")
            self.sender_done = True
            self.event("sender_done", self.sender)
            return
        _, edge, worker, target, sequence, eos, batch = a
        require(
            native_uint(edge) == self.edge
            and self.workers[native_uint(worker)] == self.sender
            and self.workers[native_uint(target)] == self.receiver
            and not self.eos,
            "different stream",
        )
        require(eos in ("true", "false"), "invalid EOS flag")
        if eos == "true":
            require(
                not self.failure and sequence == "0" and batch == "0",
                "unexpected EOS payload or aborted stream",
            )
            self.eos = True
            return
        batch, sequence = native_uint(batch), native_uint(sequence)
        require(
            batch in self.generated
            and batch not in self.data
            and sequence not in self.sequences,
            "unbound publication",
        )
        self.sequences.add(sequence)
        self.data[batch] = dict(
            edge=self.edge,
            sender=self.sender,
            receiver=self.receiver,
            sequence=sequence,
        )
        self.event("produced", **self.data[batch])

    def _receive(self, phase, a):
        if self.previous:
            window, batch, rows = window_fields(a)
            require(
                self.members[window] == self.receiver
                and not self.ended
                and rows > 0
                and batch not in self.rows,
                "unbound probe collection",
            )
            self.rows[batch] = rows
        elif phase == "enqueued":
            window, worker, sequence, batch = window_fields(a)
            require(
                self.members[window] == self.receiver
                and self.workers[worker] == self.sender
                and self.data[batch]["sequence"] == sequence
                and batch not in self.enqueued,
                "wrong enqueue",
            )
            self.enqueued.add(batch)
        elif phase == "pulled":
            window, batch = window_fields(a)
            require(
                self.members[window] == self.receiver
                and batch in self.enqueued
                and batch not in self.sources,
                "wrong pull",
            )
            self.sources[batch] = batch
        elif phase == "projected":
            parent, child = map(native_uint, a)
            require(
                child not in self.sources and child not in self.generated,
                "ambiguous projection",
            )
            require(parent in self.sources, "projection before pull")
            source = self.sources[parent]
            require(
                source is not None and source not in self.rows,
                "projection on a spent batch",
            )
            self.sources[parent] = None
            self.sources[child] = source
        elif phase == "collected":
            window, batch, rows = window_fields(a)
            require(batch in self.sources, "wrong collector batch")
            source = self.sources[batch]
            require(source is not None, "collection of a superseded batch")
            require(
                self.members[window] == self.receiver
                and self.generated[source] == rows
                and source not in self.rows,
                "wrong collector batch",
            )
            self.rows[source] = rows
            self.event("consumed", **self.data[source])

    def gate_action(self, message):
        """Use the same authorization for a socket request and a recorded ACK."""
        require(isinstance(message, list) and message, "empty gate request")
        gate = message[0]
        if gate == "eos":
            require(
                self.hold_eos is not False
                and message == ["eos", self.receiver]
                and "eos" not in self.released_gates,
                "unexpected EOS",
            )
            if not self.complete():
                return "wait"
            # Validate the sealed batch set before releasing the final fetch.
            self.validate_payload(self.expected_rows)
            return "ack"

        closed = self.ended or self.eos or self.retired
        if message == ["scan"]:
            require("scan" not in self.released_gates, "duplicate scan gate")
            require(not closed, "scan gate after stream closed")
        else:
            require(
                len(message) == 3
                and gate == "build"
                and "build" not in self.released_gates,
                "unknown gate",
            )
            require(self.query in (None, str(UUID(message[1]))), "foreign build gate")
        failed = self.failure or self.rejected or self.cancelled
        require(
            not (closed or failed or self.drained or self.idle),
            "gate after failure or closure",
        )
        # Both release and injection must wait for the same registered pair.
        # A build fault will leave no sender plan to verify the second route.
        if len(self.inputs) != 2 or any(
            (self.query, m) not in self.registered for m in self.inputs
        ):
            return "wait"
        coord = f"127.0.0.1:{self.fe_port}"
        routes = {self.rpc[self.query, m][4:] for m in self.inputs}
        require(routes == {("0", coord), ("1", coord)}, "invalid deployment routes")
        if gate == "build":
            require(
                self.inputs.get(message[2]) == "1" and self.sender is None,
                "wrong build gate",
            )
            roster = {self.receiver}
            ready = (
                message[2] == self.receiver
                and self.waiting
                and self.receiver in self.replies
            )
        else:
            roster = {self.receiver, self.sender}
            # The fault deliberately cuts split two without waiting for collection.
            ready = (
                self.build_gated
                and self.scan.second_pending
                and (
                    self.abort_gate == "scan"
                    or any(self.data[b]["sequence"] == 0 for b in self.rows)
                )
            )
        if not ready or self.accepted != roster or self.windows.keys() != roster:
            return "wait"
        return "disconnect" if self.abort_gate == gate else "ack"

    def acknowledge(self, message):
        require(
            self.gate_action(message) == "ack",
            "gate released before its prerequisites or during abort",
        )
        self.released_gates.add(message[0])

    def validate(self, expected_rows):
        require(
            self.complete() and ("eos" in self.released_gates) == self.eos_ack,
            "incomplete local observation",
        )
        if self.hold_eos is not None:
            require(self.hold_eos == self.eos_ack, "unexpected or missing EOS gate")
        self.validate_payload(expected_rows)

    def validate_payload(self, expected_rows):
        require(self.registered_all(), "incomplete deployment records")
        require(self.deployment().keys() == self.accepted, "incomplete RPC roster")
        require(
            all(q == self.query or q in self.auxiliary for q, _ in self.rpc),
            "unrelated RPC",
        )
        require(
            sum(self.rows.values()) == expected_rows, "collector row count mismatch"
        )
        if self.previous:
            require(len(self.windows) == 1 and self.rows, "incomplete reuse query")
            return
        require(
            {b for b, _ in self.wire.values()} == {"0", "1"},
            "invalid FE backend roster",
        )
        require(
            self.generated.keys() == self.data.keys() == self.rows.keys()
            and sum(self.generated.values())
            == self.scan.generated_rows
            == expected_rows
            <= self.scan.released_rows
            and self.sequences == set(range(len(self.data)))
            and len(self.data) >= 2,
            "missing or unconsumed batches",
        )

    def summary(self):
        return dict(
            query=self.query,
            reports=self.reports,
            settled=sorted(self.settled),
            fetch_eos=self.fetches,
            deployment=self.deployment(),
            eos_ack=self.eos_ack,
            auxiliary=sorted(self.auxiliary),
            generation=self.generation,
            runtime=self.runtime,
            plans=self.plans,
            sender=self.sender,
            receiver=self.receiver,
            edge=self.edge,
            sender_slot=self.sender_slot,
            workers=self.workers,
            windows=self.windows,
            records=self.records,
            rows=self.rows,
            drained=self.drained,
            completed_queries=self.completed_queries,
            idle=self.idle,
            retired=self.retired,
            build_ack="build" in self.released_gates,
            scan_ack="scan" in self.released_gates,
            splits=self.scan.released,
            scan_gate_confirmed=self.scan.confirmed,
        )
