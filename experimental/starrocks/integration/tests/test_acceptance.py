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
            "B": ("SELECT shipmode", [("REG AIR",), ("TRUCK",)], [0]),
        }
        cluster.query.side_effect = lambda sql, _: (
            [("3",)] if "revenue" in sql else [("TRUCK",), ("REG AIR",)]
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
        a, done_a = member(1, "A", "a", cause="deadline")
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
                + b
                + [
                    "1 A rpc-A deadline",
                    fe_error("A", "deadline", text="deadline\nbackend detail"),
                    stop("a"),
                ]
            )

            def query(sql, timeout):
                if ":A*/" in sql:
                    raise QueryError(
                        "mysql exited 1: ERROR 1105 (HY000) at line 2: "
                        "deadline\nbackend detail\n"
                    )
                if ":C*/" in sql:
                    self.assertIn("1 A rpc-A released", log.read_text())
                    emit(c + done_c)
                return [("1",)]

            cluster.query.side_effect = query
            queries = dict.fromkeys("ABC", ("SELECT 1", [(1,)]))
            with patch.object(
                acceptance.time,
                "sleep",
                side_effect=lambda _: emit(done_a + done_b + ["1 A rpc-A released"]),
            ):
                exercise(cluster, "deadline", queries, 1, 3, "observer")


def fe_error(label, cause, cn=1, text=None):
    detail = dict(cause=cause, error=f"ERROR 1105 (HY000): {text or cause}")
    return f"{cn} {label} rpc-{label} fe_error {json.dumps(detail)}"


def stop(instance):
    data = dict(instance=instance, window=f"w-{instance}")
    return f"1 A rpc-A stop {json.dumps(data)}"


def member(cn, label, instance, total=1, cause="success"):
    def event(phase, **fields):
        data = dict(instance=instance, window=f"w-{instance}", **fields)
        return f"{cn} {label} rpc-{label} {phase} {json.dumps(data)}"

    begin = [
        event("build", occupied=1),
        event("built"),
        event("accepted", total=total),
        event("reply"),
        event("start", demand=total, occupied=1),
    ]
    end = [event("end"), event("report", cause=cause), event("retired")]
    return begin, end


class EvidenceTests(unittest.TestCase):
    def test_failure_origin_and_waiting_peer_are_distinct(self):
        rx, done_rx = member(1, "A", "rx", 2, "fragment_failed")
        tx, done_tx = member(1, "A", "tx", 2, "fragment_failed")
        b, done_b = member(1, "B", "b")
        c, done_c = member(1, "C", "c")
        waiting = '1 A rpc-A waiting {"instance":"rx","window":"w-rx"}'
        failed = '1 A rpc-A failed {"instance":"tx","window":"w-tx"}'
        before = rx + tx + b
        after = [
            "1 A rpc-A fragment_failed",
            stop("rx"),
            fe_error("A", "fragment_failed"),
        ]
        after += done_tx + done_rx
        after += ["1 A rpc-A released"] + done_b + c + done_c

        def check(middle, error="ERROR 1105 (HY000): fragment_failed"):
            acceptance.check_trace(
                "fragment-failure", before + middle + after, [3], {"A": error}
            )

        check([waiting, failed])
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
        a, done_a = member(1, "A", "a", cause="peer_lost")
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
        before = a + b + gates + done_a + done_b + ["1 A rpc-A released"]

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
        with self.assertRaises(AssertionError):
            check("old")
        late = '2 C rpc-C new_endpoint {"endpoint":"new"}'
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
            a, end = member(cn, owner, f"owner{cn}")
            b, cancelled = member(cn, other, f"queued{cn}")
            c, done = member(cn, "C", f"new{cn}")
            holders += a + [f"{cn} {owner} rpc-{owner} admitted"]
            queued += b[:-1] + [f"{cn} {other} rpc-{other} queued"]
            cleanup += [s.replace("success", "deadline") for s in end + cancelled[1:]]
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

        check(before + cleanup + recovery)
        for missing in (
            cycle,
            "2 A rpc-A queued",
            "1 A rpc-A deadline",
            "2 B rpc-B released",
        ):
            with self.assertRaises((Blocked, AssertionError)):
                check([line for line in before + cleanup + recovery if line != missing])
        with self.assertRaisesRegex(AssertionError, "reuse before retirement"):
            check(before + cleanup[:6] + recovery + cleanup[6:])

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

    def test_cancel_does_not_rewrite_completed_sibling(self):
        early, finished = member(1, "A", "early", 2)
        a, done_a = member(1, "A", "a", 2, "cancelled")
        b, done_b = member(1, "B", "b")
        c, done_c = member(1, "C", "c")
        fault = a + b + ["1 A rpc-A cancelled", stop("a"), fe_error("A", "cancelled")]
        tail = done_a + ["1 A rpc-A released"] + done_b + c + done_c

        def check(lines):
            acceptance.check_trace(
                "cancel", early + lines, [2], {"A": "ERROR 1105 (HY000): cancelled"}
            )

        check(finished + fault + tail)
        check(finished[:1] + fault + finished[1:] + tail)
        for bad in (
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
        tx[0] = tx[0].replace('"occupied": 1', '"occupied": 1, "receiver": "rx"')
        fast = tx[:3] + tx[4:] + done + tx[3:4]
        acceptance.check_trace("planning-overlap", rx + fast + end, [2])
        with self.assertRaises(AssertionError):
            acceptance.check_trace("planning-overlap", tx + rx + end + done, [2])
        with self.assertRaises(AssertionError):
            acceptance.check_trace("planning-overlap", rx + end + tx + done, [2])

    def test_per_runtime_overlap_not_late_reporting(self):
        a, done_a = member(1, "A", "a1")
        b, done_b = member(1, "B", "b1")
        c, done_c = member(2, "A", "a2")
        d, done_d = member(2, "B", "b2")
        for start in (b, d):
            start[-1] = start[-1].replace('"occupied": 1', '"occupied": 2')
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
                tx_two = s[:-1] + [s[-1].replace('"occupied": 1', '"occupied": 2')]
                acceptance.check_trace(
                    case, r + [waiting] + tx_two + stream + [done] + finish, limits
                )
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
