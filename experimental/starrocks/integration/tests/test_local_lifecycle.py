"""Negative controls for the raw journal, upstream of the unchanged trace checks."""

from io import StringIO
import json
from pathlib import Path
import unittest

from experimental.starrocks.integration.evidence import Trace
from experimental.starrocks.integration.local_trace import Observation


class TestLifecycle(unittest.TestCase):
    def setUp(self):
        self.q = "00000000-0000-0000-0000-000000000001"
        self.m = "00000000-0000-0000-0000-000000000002"
        self.out = StringIO()
        self.o = Observation(
            Path("."), dict(limits=[1], cn_ports={"1": {"brpc-port": 1}}), self.out
        )
        self.o.attempt(self.q)
        self.o.generation = "8"
        self.o.wire[self.m] = ("4", "127.0.0.1:1101")
        self.o.windows[self.m] = 12
        self.o.accepted.add(self.m)
        self.o.ended.add(self.m)
        self.o.joined.add(self.m)

    def record(
        self, phase, n=0, gen=8, backend=4, serial=2, done="true", code=0, detail='"-"'
    ):
        self.o.consume(
            f"rust worker {phase} {self.q} {self.m} {gen} {backend} 127.0.0.1:1101 {serial} {n} {done} {code} {detail} []"
        )

    def test_only_identical_physical_retry_can_merge(self):
        self.record("decision")
        self.record("sending", 1)
        self.record("sent", 1)
        self.record("transport", 1)
        self.record("sending", 2)
        self.record("sent", 2)
        self.record("response", 2, detail='"31 None"')
        self.assertEqual(self.out.getvalue().count(" report "), 1)
        self.assertEqual(self.o.reports[self.m]["sent"], [1, 2])
        self.assertEqual(self.o.reports[self.m]["responses"], [31])
        self.assertFalse(self.o.reports[self.m]["acknowledged"])

    def test_first_completed_send_is_a_typed_report_before_fe_ack(self):
        self.o.event("accepted", self.m, total=1)
        self.o.event("reply", self.m)
        self.o.event("start", self.m, demand=1, occupied=1)
        self.o.event("end", self.m)
        self.record("decision")
        self.record("sending", 1)
        self.record("transport", 1)
        self.record("sending", 2)
        trace = Trace(self.out.getvalue().splitlines())
        self.assertNotIn("1 A report", trace.markers)
        self.record("sent", 2)
        line = self.out.getvalue().splitlines()[-1]
        trace.extend([line])
        self.assertIn("1 A report", trace.markers)
        cn, label, query, phase, body = line.split(maxsplit=4)
        self.assertEqual((cn, label, query, phase), ("1", "A", self.q, "report"))
        data = json.loads(body)
        self.assertEqual(data["instance"], self.m)
        self.assertEqual(data["window"], 12)
        self.assertEqual(data["cause"], "success")
        self.assertIs(data["done"], True)
        self.assertIs(data["sent"], True)
        self.assertFalse(self.o.reports[self.m]["acknowledged"])
        self.record("response", 2, detail='"0 None"')
        self.assertTrue(self.o.reports[self.m]["acknowledged"])
        self.assertEqual(self.out.getvalue().count(" report "), 1)

    def test_successful_send_requires_the_actual_window(self):
        self.record("decision")
        self.record("sending", 1)
        self.o.windows.clear()
        with self.assertRaisesRegex(ValueError, "terminal window"):
            self.record("sent", 1)
        self.assertEqual(self.out.getvalue(), "")

    def test_no_decision_or_connect_attempt_is_a_send(self):
        self.record("decision")
        self.record("sending", 1)
        with self.assertRaises(ValueError):
            self.record("response", 1, detail='"0 None"')
        self.record("transport", 1)
        self.assertFalse(self.o.complete())
        self.assertEqual(self.out.getvalue(), "")
        with self.assertRaises(ValueError):
            self.record("exhausted")

    def test_wrong_route_generation_progress_conflict_and_double_decision(self):
        self.record("decision")
        self.record("sending", 1)
        for changes in [
            dict(gen=9),
            dict(backend=0),
            dict(done="false"),
            dict(code=1),
            dict(serial=3),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.record("sent", 1, **changes)
        for serial in [2, 3]:
            with self.assertRaises(ValueError):
                self.record("decision", serial=serial)

    def test_successful_response_requires_complete_typed_detail(self):
        self.record("decision")
        self.record("sending", 1)
        self.record("sent", 1)
        for detail in (
            '"0',
            '"0 None" extra',
            '"0 Some(42)"',
            '"00 None"',
            '"0 Some([1])"',
        ):
            with self.subTest(detail=detail), self.assertRaises(ValueError):
                self.record("response", 1, detail=detail)
            self.assertFalse(self.o.reports[self.m]["complete"])
        self.record("response", 1, detail=json.dumps('0 Some(["OK with spaces"])'))
        self.assertTrue(self.o.reports[self.m]["acknowledged"])

    def test_wrong_batch_reply(self):
        self.o.consume(f"rust t rpc {self.q} {self.m} 31 0 1 batch 4 127.0.0.1:1101")
        self.o.consume("rust t outcome 31 0 []")
        with self.assertRaises(ValueError):
            self.o.consume(
                f"rust t reply {self.q} {self.m} 31 1 1 0 127.0.0.1:4567 Some(7)"
            )
