import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from experimental.starrocks.integration import acceptance
from experimental.starrocks.integration.acceptance import (
    Blocked,
    KnownGap,
    exercise,
)
from experimental.starrocks.integration.cluster import QueryError, Watchdog


class AcceptanceTests(unittest.TestCase):
    def test_ordered_client_cannot_pass_with_permuted_ship_modes(self):
        cluster = Mock()
        queries = {
            "A": ("SELECT revenue", [(3,)], []),
            "B": ("SELECT shipmode", [("MAIL",), ("SHIP",)], [0]),
        }
        cluster.query.side_effect = lambda sql, _: (
            [("3",)] if "revenue" in sql else [("SHIP",), ("MAIL",)]
        )
        with self.assertRaisesRegex(AssertionError, "out-of-order"):
            exercise(cluster, "tpch-concurrent", queries, 1, 5, None)

    def test_exchange_gap_never_masks_a_second_client_failure(self):
        cluster = Mock()
        gap = QueryError(
            "ERROR 1064 (HY000) at line 2: unsupported plan node TPlanNodeType(9) "
            "at node 5: exchange node has no bound input stream;"
        )
        queries = {label: ("SELECT 1", [(1,)]) for label in "AB"}
        for second, expected in (
            (gap, KnownGap),
            (Watchdog("client timeout"), Watchdog),
            (QueryError("connection failed"), QueryError),
            ([("1",)], AssertionError),
        ):
            cluster.query.side_effect = [gap, second]
            with self.assertRaises(expected):
                exercise(cluster, "concurrent", queries, 1, 5, None)

    def test_client_concurrency_alone_cannot_prove_engine_concurrency(self):
        events = [
            f"{cn} {query} rpc-{query} {phase}"
            for phase in ("running", "success", "released")
            for query in ("A", "B")
            for cn in (1, 2)
        ]
        for trace in ([], events):
            with self.assertRaises(Blocked):
                acceptance.check_trace("concurrent", trace, [2, 2])

    def test_pre_injection_errors_take_precedence_over_missing_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "observer-ready").touch()
            cluster = Mock(run=run, limits=[2])
            cluster._start.return_value.poll.return_value = None
            queries = dict.fromkeys("ABC", ("SELECT 1", [(1,)]))

            def query(sql, timeout):
                if ":A*/" in sql:
                    raise QueryError("mysql exited 1: ERROR 1064 (HY000): bad plan")
                if second:
                    raise second
                return [("1",)]

            cluster.query.side_effect = query
            for second, expected in (
                (Watchdog("B timeout"), Watchdog),
                (QueryError("B failed"), QueryError),
                (None, QueryError),
            ):
                with self.subTest(second=second), self.assertRaises(expected):
                    exercise(cluster, "cancel", queries, 1, 3, "observer")

    def test_recovery_waits_for_release_not_client_error(self):
        self.run_deadline()

    def test_final_send_after_client_and_retirement_is_checked_before_exit(self):
        rx, (end, report, retired) = member(1, "A", "rx", 2)
        tx, done = member(1, "A", "tx", 2)
        tx[0] = change(tx[0], occupied=1, receiver="rx")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            cluster = Mock(run=run, limits=[2])
            cluster.query.return_value = [("1",)]
            (run / "observer-ready").touch()
            log = run / "events.log"
            log.write_text("\n".join(rx + tx + done + [end, retired]) + "\n")

            def finish(timeout):
                self.assertTrue((run / "clients-done").exists())
                with log.open("a") as out:
                    out.write(report + "\n")
                return 0

            cluster._start.return_value.wait.side_effect = finish
            queries = {"A": ("SELECT 1", [(1,)])}
            exercise(cluster, "planning-overlap", queries, 1, 5, "observer")

    def test_live_retirement_does_not_mask_a_later_contradiction(self):
        with self.assertRaisesRegex(AssertionError, "invalid unstarted outcome"):
            self.run_deadline(late_cause="success")
        with self.assertRaises(Blocked):
            self.run_deadline(late_cause="deadline")

    def run_deadline(self, *, late_cause=None):
        a, done_a = member(1, "A", "a", 2, "deadline")
        q, (report, retired) = member(1, "A", "q", 2, "deadline", queued=True)
        b, done_b = member(1, "B", "b")
        c, done_c = member(1, "C", "c")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            cluster = Mock(run=run, limits=[2])
            monitor = cluster._start.return_value
            monitor.poll.return_value = None
            monitor.wait.return_value = 0
            (run / "observer-ready").touch()
            log = run / "events.log"

            def emit(lines):
                with log.open("a") as out:
                    out.write("\n".join(lines) + "\n")

            emit(
                a
                + q
                + b
                + [
                    "1 A rpc-A deadline",
                    fe_error("A", "deadline", text="deadline\nbackend detail"),
                    stop("a"),
                ]
            )
            release = "1 A rpc-A released"
            if late_cause:
                emit(done_a + done_b + [change(retired, omit=("window",)), release])
                next_read = [change(report, cause=late_cause)]
            else:
                next_read = done_a + done_b + [report, retired, release]

            def query(sql, timeout):
                if ":A*/" in sql:
                    raise QueryError(
                        "mysql exited 1: ERROR 1105 (HY000) at line 2: "
                        "deadline\nbackend detail\n"
                    )
                if ":C*/" in sql:
                    self.assertIsNone(late_cause, "recovery must remain gated")
                    self.assertIn(release, log.read_text())
                    emit(c + done_c)
                return [("1",)]

            cluster.query.side_effect = query
            queries = dict.fromkeys("ABC", ("SELECT 1", [(1,)]))
            with patch.object(
                acceptance.time, "sleep", side_effect=lambda _: emit(next_read)
            ):
                exercise(cluster, "deadline", queries, 1, 3, "observer")

    def test_invalid_live_occupancy_cannot_trigger_injection(self):
        a, _ = member(1, "A", "a", occupied=3)
        b, _ = member(1, "B", "b")
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "observer-ready").touch()
            (run / "events.log").write_text("\n".join(a + b) + "\n")
            cluster = Mock(run=run, limits=[2])
            cluster._start.return_value.poll.return_value = None
            with patch.object(acceptance, "ThreadPoolExecutor") as pool, patch.object(
                acceptance, "_inject", side_effect=AssertionError("injected")
            ) as inject:
                job = pool.return_value.__enter__.return_value.submit.return_value
                job.done.return_value = False
                job.exception.return_value = None
                with self.assertRaisesRegex(AssertionError, "occupancy"):
                    exercise(cluster, "cancel", {}, 1, 3, "observer")
                inject.assert_not_called()


def fe_error(label, cause, cn=1, text=None):
    detail = dict(cause=cause, error=f"ERROR 1105 (HY000): {text or cause}")
    return f"{cn} {label} rpc-{label} fe_error {json.dumps(detail)}"


def stop(instance, cn=1, label="A", *, queued=False):
    data = dict(instance=instance)
    if not queued:
        data["window"] = f"w-{instance}"
    return f"{cn} {label} rpc-{label} stop {json.dumps(data)}"


def change(line, *, omit=(), **fields):
    *prefix, payload = line.split(maxsplit=4)
    data = json.loads(payload)
    for name in omit:
        del data[name]
    return " ".join([*prefix, json.dumps(data | fields)])


def member(
    cn, label, instance, total=1, cause="success", *, queued=False, demand=1, occupied=1
):
    def event(phase, **fields):
        data = dict(instance=instance, **fields)
        return f"{cn} {label} rpc-{label} {phase} {json.dumps(data)}"

    begin = [
        event("build"),
        event("built"),
        event("accepted", total=total),
        event("reply"),
    ]
    status = dict(cause=cause, done=True, sent=True)
    if queued:
        return begin, [event("report", **status), event("retired", window=None)]
    window = f"w-{instance}"
    begin.append(event("start", window=window, demand=demand, occupied=occupied))
    end = [
        event("end", window=window),
        event("report", window=window, **status),
        event("retired", window=window),
    ]
    return begin, end


class EvidenceTests(unittest.TestCase):
    def test_submission_must_precede_reply_even_if_execution_has_not_started(self):
        build, built, accepted, reply, start = member(1, "A", "rx")[0]
        trace = acceptance.Trace([build, built, accepted, reply])
        self.assertNotIn("1 A start", trace.markers)
        trace.extend([start])
        for invalid in (
            [build, reply],
            [build, accepted],
            [built, accepted],
            [accepted, build],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(AssertionError):
                acceptance.Trace(invalid)

    def test_only_a_sent_final_status_counts_as_a_report(self):
        begin, (end, report, retired) = member(1, "A", "tx")
        for field in ("done", "sent"):
            for value in (False, None, 1, "true"):
                with self.subTest(field=field, value=value):
                    trace = acceptance.Trace(begin + [end, retired])
                    with self.assertRaisesRegex(AssertionError, "final status"):
                        trace.extend([change(report, **{field: value})])
                    self.assertNotIn("1 A report", trace.markers)
            with self.subTest(missing=field), self.assertRaisesRegex(
                AssertionError, "final status"
            ):
                acceptance.Trace(begin + [end, change(report, omit=(field,))])

    def test_retransmission_cannot_replace_or_rewrite_a_logical_report(self):
        rx, finished = member(1, "A", "rx", 2)
        tx, (end, report, retired) = member(1, "A", "tx", 2)
        tx[0] = change(tx[0], occupied=1, receiver="rx")
        report = change(report, report_id="tx-final")
        retry = report.replace(" report ", " report_retry ")
        # The first send can follow retirement and precede the deployment reply.
        prefix = rx + tx[:3] + tx[4:] + [end, retired]
        suffix = [tx[3]] + finished
        trace = acceptance.Trace(prefix + [report] + suffix)
        first = trace.members["rpc-A", "tx"]["report"]
        trace.extend([retry, retry])
        acceptance.check_trace("planning-overlap", trace, [2])
        self.assertIs(first, trace.members["rpc-A", "tx"]["report"])
        self.assertNotIn("1 A report_retry", trace.markers)
        for invalid in (
            [retry],
            [report, report],
            [report, change(report, report_id="second")],
            [report, change(retry, cause="cancelled")],
            [report, change(retry, report_id="other")],
            [report, change(retry, sent=False)],
            [report, change(retry, done=False)],
            [report, change(retry, sent=1)],
            [report, change(retry, done=1)],
            [report, change(retry, instance="rx")],
            [report, change(retry, window="other")],
            [report, retry.replace("rpc-A", "rpc-B")],
            [report, retry.replace("1 A", "2 A")],
            [change(report, omit=("report_id",)), change(retry, omit=("report_id",))],
            [change(report, report_id=""), change(retry, report_id="")],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(AssertionError):
                acceptance.Trace(prefix + invalid)

    def test_only_start_binds_a_window_for_live_gates(self):
        a, done = member(1, "A", "a", demand=3)
        for invalid in (
            change(a[-1], omit=("window",)),
            change(a[-1], window=None),
            change(a[-1], window=""),
            change(a[-1], occupied=True),
            a[-1].replace("1 A", "2 A"),
        ):
            trace = acceptance.Trace(a[:-1])
            with self.subTest(invalid=invalid), self.assertRaises(AssertionError):
                trace.extend([invalid])
            self.assertNotIn("1 A start", trace.markers)
        trace = acceptance.Trace(a[:-1])
        self.assertNotIn("1 A start", trace.markers)
        trace.extend(a[-1:] + done)
        self.assertIn("1 A start", trace.markers)
        for partial in (a[:-1], a, a + done[:-1]):
            trace = acceptance.Trace(partial)
            with self.assertRaises(AssertionError):
                trace.extend(["1 A rpc-A released"])
            self.assertNotIn("1 A released", trace.markers)

    def test_build_occupancy_checked_before_publishing_the_marker(self):
        start, _ = member(1, "A", "rx")
        for occupied in (2, 999):
            trace = acceptance.Trace(case="downstream-first", limits=[1])
            with self.assertRaisesRegex(AssertionError, "invalid occupancy"):
                trace.extend([change(start[0], occupied=occupied)])
            self.assertNotIn("1 A build", trace.markers)

    def test_live_limits_apply_before_markers(self):
        a, _ = member(1, "A", "a", occupied=2)
        for cn in (0, 1, 2):
            trace = acceptance.Trace(case="cancel", limits=[1])
            with self.subTest(cn=cn), self.assertRaises(AssertionError):
                trace.extend([s.replace("1 A", f"{cn} A") for s in a])
            self.assertNotIn(f"{cn} A start", trace.markers)
        single = acceptance.Trace(case="downstream-first", limits=[1])
        with self.assertRaisesRegex(AssertionError, "invalid occupancy"):
            single.extend(a)
        self.assertNotIn("1 A start", single.markers)

    def test_window_ids_use_one_namespace_per_cn_and_attempt(self):
        rx, end = member(1, "A", "rx", 2)
        tx, _ = member(1, "A", "tx", 2)
        bound = rx[:-1] + [change(rx[-1], window=7)]
        for alias in ("7", " 7 ", "07", "0", 0, -1, "-1", True):
            with self.subTest(alias=alias), self.assertRaises(AssertionError):
                acceptance.Trace(bound + tx[:-1] + [change(tx[-1], window=alias)])
        trace = acceptance.Trace(bound)
        trace.extend([change(s, window="7") for s in end])
        for cn, label in ((2, "A"), (1, "B")):
            other, _ = member(cn, label, "other")
            trace.extend(other[:-1] + [change(other[-1], window="7")])

    def test_window_binding_and_legacy_correlation(self):
        rx, end = member(1, "A", "rx", 2)
        tx, done = member(1, "A", "tx", 2, demand=3, occupied=2)
        tx[0] = change(tx[0], receiver="rx", occupied=1)

        def check(lines):
            acceptance.check_trace("planning-overlap", lines, [2])

        good = rx + tx + done + end
        check(good)
        legacy = (
            [change(s, window="w-rx") for s in rx]
            + [change(s, window="w-tx") for s in tx]
            + done
            + end
        )
        check(legacy)
        check(rx + tx[:3] + tx[4:] + done + [change(tx[3], window="w-tx")] + end)
        for old, new in (
            (tx[0], change(tx[0], window="ticket")),
            (tx[2], change(tx[2], window="w-rx")),
            (tx[3], change(tx[3], window="other")),
            (tx[3], tx[3].replace("1 A", "2 A")),
            (tx[0], tx[0].replace("1 A", "2 A")),
            (tx[-1], change(tx[-1], window="")),
            (done[0], change(done[0], omit=("window",))),
            (done[1], change(done[1], window="other")),
            (done[2], change(done[2], window=None)),
        ):
            with self.subTest(new=new), self.assertRaises(AssertionError):
                check([new if s == old else s for s in good])
        with self.assertRaises(AssertionError):
            check([s.replace("w-tx", "w-rx") for s in good])
        for missing in ([tx[-1]], [done[0]], [tx[-1], done[0]]):
            with self.subTest(missing=missing), self.assertRaises(AssertionError):
                check([s for s in good if s not in missing])

    def test_measured_counts_are_independent_positive_integers(self):
        rx, end = member(1, "A", "rx", 2)
        tx, done = member(1, "A", "tx", 2, demand=3, occupied=2)
        tx[0] = change(tx[0], occupied=1, receiver="rx")
        for index, field in (
            (0, "occupied"),
            (2, "total"),
            (4, "demand"),
            (4, "occupied"),
        ):
            for value in (None, True, 0, -1, 1.5, "1"):
                bad = tx.copy()
                bad[index] = (
                    change(tx[index], omit=(field,))
                    if value is None
                    else change(tx[index], **{field: value})
                )
                with self.subTest(
                    index=index, field=field, value=value
                ), self.assertRaises(AssertionError):
                    acceptance.check_trace(
                        "planning-overlap", rx + bad + done + end, [2]
                    )
        for index, value in ((0, 2), (4, 3)):
            bad = tx.copy()
            bad[index] = change(tx[index], occupied=value)
            with self.assertRaises(AssertionError):
                acceptance.check_trace("planning-overlap", rx + bad + done + end, [2])

    def test_linked_stop_checked_before_recovery(self):
        for case, cause in (
            ("fragment-failure", "fragment_failed"),
            ("peer-failure", "peer_lost"),
        ):
            a, done = member(1, "A", "a", 2, cause)
            q, (report, retired) = member(1, "A", "q", 2, cause, queued=True)
            fault = f"1 A rpc-A {cause}"
            cancel = stop("q", queued=True)
            release = "1 A rpc-A released"
            gates = {"1 A released"}
            for end in (retired, change(retired, omit=("window",))):
                for events in (
                    [fault, end],
                    [cancel, fault, end],
                    [fault, end, cancel],
                ):
                    trace = acceptance.Trace(a + q, case=case, limits=[2])
                    with self.subTest(case=case, events=events):
                        with self.assertRaisesRegex(
                            AssertionError, "missing linked cancellation|invalid stop"
                        ):
                            trace.extend(
                                events + [report, stop("a")] + done + [release]
                            )
                            trace.ready_for(gates)
                        self.assertNotIn("1 A retired", trace.markers)
                        self.assertTrue(gates.isdisjoint(trace.markers))

            trace = acceptance.Trace(
                a + q + [fault, cancel, retired], case=case, limits=[2]
            )
            trace.extend([report, stop("a")] + done + [release])
            self.assertTrue(trace.ready_for(gates))

    def test_failure_origin_and_waiting_peer_are_distinct(self):
        rx, done_rx = member(1, "A", "rx", 3, "fragment_failed")
        tx, done_tx = member(1, "A", "tx", 3, "fragment_failed")
        q, (report, retired) = member(1, "A", "q", 3, "fragment_failed", queued=True)
        b, done_b = member(1, "B", "b")
        c, done_c = member(1, "C", "c")
        waiting = '1 A rpc-A waiting {"instance":"rx","window":"w-rx"}'
        failed = '1 A rpc-A failed {"instance":"tx","window":"w-tx"}'
        before = rx + tx + b
        fault = [
            "1 A rpc-A fragment_failed",
            stop("rx"),
            fe_error("A", "fragment_failed"),
        ]
        recovery = done_tx + done_rx + ["1 A rpc-A released"] + done_b + c + done_c

        def check(middle, error="ERROR 1105 (HY000): fragment_failed", queued=()):
            acceptance.check_trace(
                "fragment-failure",
                before + middle + fault + list(queued) + recovery,
                [3],
                {"A": error},
            )

        check([waiting, failed])
        queued_stop = stop("q", queued=True)
        check(q + [waiting, failed], queued=[queued_stop, report, retired])
        for bad in (
            [report, retired],
            [queued_stop, change(report, cause="cancelled"), retired],
            [queued_stop, change(report, cause="deadline"), retired],
            [queued_stop, change(retired, window="ticket"), report],
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                check(q + [waiting, failed], queued=bad)
        for error in (
            "ERROR 2013 (HY000): Lost connection",
            "ERROR 1064 (HY000): other",
        ):
            with self.assertRaises(AssertionError):
                check([waiting, failed], error)
        for bad in ([failed], [failed, waiting], [waiting.replace("rx", "tx"), failed]):
            with self.assertRaisesRegex(AssertionError, "waiting peer"):
                check(bad)

    def test_peer_shutdown_uses_survivor_and_fresh_endpoint(self):
        a, done_a = member(1, "A", "a", 2, "peer_lost")
        q, (report, retired) = member(1, "A", "q", 2, "peer_lost", queued=True)
        b, done_b = member(1, "B", "b")
        c, done_c = member(1, "C", "c")
        d, done_d = member(2, "C", "d")
        gates = [
            '1 A rpc-A streaming_with_2 {"endpoint":"old"}',
            "1 B rpc-B local_only",
            "1 A rpc-A peer_lost",
            stop("a"),
            fe_error("A", "peer_lost"),
        ]
        cleanup = done_a + done_b + ["1 A rpc-A released"]
        before = a + b + gates + cleanup

        def check(endpoint, lines=None):
            restart = f'2 C rpc-C new_endpoint {{"endpoint":"{endpoint}"}}'
            trace = (
                lines
                if lines is not None
                else before + [restart] + c + d + done_c + done_d
            )
            acceptance.check_trace(
                "peer-failure", trace, [2, 2], {"A": "ERROR 1105 (HY000): peer_lost"}
            )

        check("new")
        late = '2 C rpc-C new_endpoint {"endpoint":"new"}'
        queued_stop = stop("q", queued=True)
        prefix = a + q + b + gates
        suffix = cleanup + [late] + c + d + done_c + done_d
        check("new", prefix + [queued_stop, retired, report] + suffix)
        for bad in (
            [report, retired],
            [queued_stop, change(report, cause="cancelled"), retired],
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                check("new", prefix + bad + suffix)
        with self.assertRaises(AssertionError):
            check("old")
        for bad in (
            before + c + d + done_c + done_d + [late],
            before
            + ['2 A rpc-A rejected {"instance":"peer"}', late]
            + c
            + d
            + done_c
            + done_d,
        ):
            with self.assertRaises(AssertionError):
                check("new", bad)

    def test_cross_order_recovery_needs_both_retirements(self):
        holders, queued, cleanup, recovery = [], [], [], []
        for cn, owner, other in ((1, "A", "B"), (2, "B", "A")):
            a, end = member(cn, owner, f"owner{cn}", cause="deadline")
            b, cancelled = member(
                cn, other, f"queued{cn}", cause="deadline", queued=True
            )
            c, done = member(cn, "C", f"new{cn}")
            holders += a[:-1] + [f"{cn} {owner} rpc-{owner} admitted", a[-1]]
            queued += b + [f"{cn} {other} rpc-{other} queued"]
            cleanup += [stop(f"owner{cn}", cn, owner)] + end + cancelled
            cleanup += [fe_error(owner, "deadline", cn)]
            recovery += c + done
        cycle = '1 A rpc-A cycle {"other":"rpc-B"}'
        before = holders + queued + [cycle, "1 A rpc-A deadline", "2 B rpc-B deadline"]
        cleanup += ["1 A rpc-A released", "2 B rpc-B released"]

        def check(lines):
            acceptance.check_trace(
                "admission-cross-order",
                lines,
                [1, 1],
                dict.fromkeys("AB", "ERROR 1105 (HY000): deadline"),
            )

        good = before + cleanup + recovery
        check(good)
        releases = {"1 A released", "2 B released"}
        late = next(s for s in cleanup if "queued2" in s and " retired " in s)
        trace = acceptance.Trace([s for s in before + cleanup if s != late])
        self.assertFalse(releases <= trace.markers)
        trace.extend([late])
        self.assertTrue(releases <= trace.markers)
        check([s for s in before + cleanup if s != late] + [late] + recovery)
        with self.assertRaises(AssertionError):
            check([s for s in good if s != late] + [late])
        with self.assertRaises(AssertionError):
            check(
                holders
                + ["1 B rpc-B queued"]
                + [s for s in good[len(holders) :] if s != "1 B rpc-B queued"]
            )
        for line in good:
            if "queued" in line and " retired " in line:
                with self.subTest(line=line), self.assertRaises(Blocked):
                    check(
                        [change(s, omit=("window",)) if s == line else s for s in good]
                    )
        with self.assertRaises(AssertionError):
            check([s for s in good if s != stop("owner1")])
        with self.assertRaises(AssertionError):
            check(before + cleanup + ["2 A rpc-A released"] + recovery)
        with self.assertRaises(AssertionError):
            check([change(s, window="ticket") if '"queued1"' in s else s for s in good])
        for missing in (
            cycle,
            "2 A rpc-A queued",
            "1 A rpc-A deadline",
            "2 B rpc-B released",
        ):
            with self.assertRaises((Blocked, AssertionError)):
                check([line for line in before + cleanup + recovery if line != missing])
        with self.assertRaisesRegex(AssertionError, "reuse before retirement"):
            check(before + cleanup[:-1] + recovery + cleanup[-1:])

    def test_stop_is_not_retirement_and_rejection_is_not_acceptance(self):
        a, done_a = member(1, "A", "a", 2, "cancelled")
        b, done_b = member(1, "B", "b")
        c, done_c = member(1, "C", "c")
        rejected = '1 A rpc-A rejected {"instance":"other"}'
        release = "1 A rpc-A released"
        fault = ["1 A rpc-A cancelled", stop("a"), rejected, fe_error("A", "cancelled")]
        before = a + b + fault
        after = done_b + c + done_c
        good = before + done_a + [release] + after
        errors = {"A": "ERROR 1105 (HY000): cancelled"}
        acceptance.check_trace("cancel", good, [2], errors)
        for bad in (
            before + [release] + done_a + after,
            before + done_a[:-1] + [release] + after,
            good + [done_a[1].replace('"a"', '"other"')],
            [change(s, window="fake") if s == rejected else s for s in good],
            [line for line in good if line != stop("a")],
            good + ["1 B rpc-B failed"],
            good + ["1 B rpc-B deadline"],
            good + ['99 A rpc-A rejected {"instance":"bad-cn"}'],
            good
            + [
                '1 A rpc-A produced {"edge":1,"sender":"a","receiver":"a","sequence":0}'
            ],
            a + b + done_b + fault + done_a + [release] + c + done_c,
            [line.replace('"cancelled"', '"deadline"') for line in good],
        ):
            with self.assertRaises(AssertionError):
                acceptance.check_trace("cancel", bad, [2], errors)
        with self.assertRaises(Blocked):
            acceptance.check_trace(
                "cancel", [s for s in good if "fe_error" not in s], [2], errors
            )

    def test_cancel_keeps_completed_running_and_queued_members_distinct(self):
        early, finished = member(1, "A", "early", 3)
        a, done_a = member(1, "A", "a", 3, "cancelled", demand=2)
        q, done_q = member(1, "A", "q", 3, "cancelled", queued=True)
        b, done_b = member(1, "B", "b")
        c, done_c = member(1, "C", "c")
        waiting = '1 A rpc-A waiting {"instance":"a","window":"w-a"}'
        cancel = "1 A rpc-A cancelled"
        stop_q = stop("q", queued=True)
        fault = (
            a
            + [waiting]
            + b
            + q
            + [cancel, stop("a"), stop_q, fe_error("A", "cancelled")]
        )
        recovery = ["1 A rpc-A released"] + done_b + c + done_c
        tail = done_a + done_q + recovery

        def check(lines):
            acceptance.check_trace(
                "cancel", early + lines, [2], {"A": "ERROR 1105 (HY000): cancelled"}
            )

        check(finished + fault + tail)
        check(finished[:1] + fault + finished[1:] + tail)
        check(finished + fault + done_a + done_q[::-1] + recovery)
        check(finished + [s for s in fault if s != stop_q] + tail)
        good = finished + fault + tail
        report, retired = done_q
        unknown = change(retired, omit=("window",))
        prefix = finished + fault + done_a
        with self.assertRaises(Blocked):
            check(prefix + [report, unknown] + recovery)
        for cause in ("success", "deadline"):
            wrong = change(report, cause=cause)
            for pair in ([unknown, wrong], [wrong, unknown]):
                with self.subTest(pair=pair), self.assertRaises(AssertionError):
                    check(prefix + pair + recovery)
        trace = acceptance.Trace(early + prefix + [unknown])
        trace.extend([report, *recovery])
        self.assertNotIn("1 A released", trace.markers)
        with self.assertRaises(Blocked):
            acceptance.check_trace(
                "cancel", trace, [2], {"A": "ERROR 1105 (HY000): cancelled"}
            )
        for old, new in (
            (q[2], change(q[2], window="ticket")),
            (q[2], change(q[2], occupied=1)),
            (q[3], q[3].replace("1 A", "2 A")),
            (stop_q, stop("q")),
            (report, change(report, cause="success")),
            (report, change(report, cause="deadline")),
            (retired, change(retired, window="w-a")),
            (retired, change(retired, demand=1)),
            (done_a[0], change(done_a[0], window="w-early")),
            (stop("a"), change(stop("a"), omit=("window",))),
        ):
            with self.subTest(new=new), self.assertRaises(AssertionError):
                check([new if s == old else s for s in good])
        for bad in (
            [s for s in good if s != report],
            [s for s in good if s != retired],
            good + [report],
            good + [retired],
            good
            + [
                '1 A rpc-A produced {"edge":1,"sender":"q","receiver":"a","sequence":0}'
            ],
            good + ['1 A rpc-A sender_done {"instance":"q"}'],
            good + ['1 A rpc-A waiting {"instance":"q"}'],
            [change(s, window="w-q") if '"instance": "q"' in s else s for s in good],
            [s for s in good if s not in (a[-1], done_a[0], waiting)],
            [s for s in good if s != stop("a")],
            finished
            + a
            + b
            + q
            + [stop_q, cancel, stop("a"), fe_error("A", "cancelled")]
            + tail,
            [s for s in good if s != retired] + [retired],
            finished[:1]
            + fault
            + [finished[1].replace("success", "cancelled"), finished[2]]
            + tail,
            fault + finished + tail,
            finished[:2] + fault + tail + finished[2:],
            finished[::2] + fault + tail,
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                check(bad)

    def test_planning_needs_direction_but_not_streaming_or_an_early_reply(self):
        rx, end = member(1, "A", "rx", 2)
        tx, done = member(1, "A", "tx", 2)
        with self.assertRaises(Blocked):
            acceptance.check_trace("planning-overlap", rx + tx + done + end, [2])
        tx[0] = change(tx[0], occupied=1, receiver="rx")
        fast = tx[:3] + tx[4:] + done + tx[3:4]
        acceptance.check_trace("planning-overlap", rx + fast + end, [2])
        with self.assertRaises(AssertionError):
            acceptance.check_trace("planning-overlap", tx + rx + end + done, [2])
        with self.assertRaises(AssertionError):
            acceptance.check_trace("planning-overlap", rx + end + tx + done, [2])

    def test_per_runtime_overlap_not_late_reporting(self):
        a, done_a = member(1, "A", "a1")
        b, done_b = member(1, "B", "b1", occupied=2)
        c, done_c = member(2, "A", "a2")
        d, done_d = member(2, "B", "b2", occupied=2)
        other = c + d + done_d + done_c
        check = lambda lines: acceptance.check_trace(
            "tpch-concurrent", lines + other, [2, 2]
        )
        check(a + b + done_b + done_a)
        for bad in (
            a + done_a[:1] + b + done_b + done_a[1:],
            a + b + done_b + done_a[::2],
            a + b + done_b + done_a + done_a[1:2],
            a + b + done_b + done_a[::-1],
            a[:3] + a[4:] + b + done_b + done_a + a[3:4],
            a + b + done_b + [s.replace("rpc-A", "retry") for s in done_a],
            a + b + done_b + [s.replace("w-a1", "w-other") for s in done_a],
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                check(bad)

    def test_consume_then_produce_more_on_the_same_stream(self):
        for remote in (False, True):
            cn = 2 if remote else 1
            total = 1 if remote else 2
            r, r_end = member(1, "A", "rx", total)
            s, s_end = member(cn, "A", "tx", total)
            if not remote:
                s[0] = change(s[0], occupied=1)
            stream = []
            for seq in (0, 1, 2):
                for node, phase in ((cn, "produced"), (1, "consumed")):
                    data = dict(edge=4, sender="tx", receiver="rx", sequence=seq)
                    stream.append(f"{node} A rpc-A {phase} {json.dumps(data)}")
            done = f'{cn} A rpc-A sender_done {{"instance":"tx","window":"w-tx"}}'
            waiting = '1 A rpc-A waiting {"instance":"rx","window":"w-rx"}'
            start = r + [waiting] + s
            finish = s_end + r_end
            case = "streaming-cross-cn" if remote else "downstream-first"
            limits = [2, 2] if remote else [1]
            p0, c0, p1, c1, p2, c2 = stream
            good = start + stream + [done] + finish
            for profile in [case] if remote else [case, "streaming-local"]:
                caps = [2] if profile == "streaming-local" else limits
                for target in ("rx", "other"):
                    trace = (
                        r
                        + [waiting, change(s[0], receiver=target)]
                        + s[1:]
                        + stream
                        + [done]
                        + finish
                    )
                    if target == "rx":
                        acceptance.check_trace(profile, trace, caps)
                    else:
                        with self.assertRaisesRegex(
                            AssertionError, "wrong stream receiver"
                        ):
                            acceptance.check_trace(profile, trace, caps)
            acceptance.check_trace(case, good, limits)
            acceptance.check_trace(
                case, start + [p0, c0, p1, p2, c2, c1, done] + finish, limits
            )
            for bad in (
                [p0, p2, c0, p1, c1, c2, done],
                [p0, c0, p1, c1, c2, p2, done],
                [p0, c0, p1, c1, c2, done],
                stream[:1] + [done] + stream[1:],
                stream[:2] + [done],
                [stream[0], stream[2], stream[1], stream[3], done],
                [
                    stream[0],
                    stream[1].replace('"edge": 4', '"edge": 2'),
                    *stream[2:],
                    done,
                ],
                [stream[0], stream[1].replace("consumed", "eos"), *stream[2:], done],
            ):
                with self.subTest(bad=bad), self.assertRaises(AssertionError):
                    acceptance.check_trace(case, start + bad + finish, limits)
            if not remote:
                for occupied in (2, 999):
                    for index, line in enumerate(good):
                        if line.split()[3] in ("build", "start"):
                            bad = good.copy()
                            bad[index] = change(line, occupied=occupied)
                            with self.assertRaisesRegex(
                                AssertionError, "invalid occupancy"
                            ):
                                acceptance.check_trace(case, bad, limits)
                acceptance.check_trace("planning-overlap", good, [2])
                acceptance.check_trace("streaming-local", good, [2])
                with self.assertRaises(AssertionError):
                    acceptance.check_trace("streaming-cross-cn", good, [2, 2])
                with self.assertRaises(AssertionError):
                    acceptance.check_trace(
                        case, r + s + [waiting] + stream + [done] + finish, limits
                    )
                with self.assertRaises(AssertionError):
                    acceptance.check_trace(
                        "planning-overlap", s + r + stream + [done] + finish, [2]
                    )
