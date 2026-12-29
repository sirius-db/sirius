"""Negative controls for the local adapter. These fixtures never enter live run logs."""

import io
from pathlib import Path
import unittest

from experimental.starrocks.integration.evidence import check_trace
from experimental.starrocks.integration.local_trace import Observation
from experimental.starrocks.integration.local_wire import wire_ids
from experimental.starrocks.integration.tests.test_acceptance import change, member


class LocalObserverTests(unittest.TestCase):
    def setUp(self):
        self.out = io.StringIO()
        self.obs = Observation(
            Path("."),
            dict(
                limits=[1],
                cn_ports={"1": {"brpc-port": 1234}},
                fe_ports={"rpc_port": 3210},
            ),
            self.out,
        )
        self.query = "b213fa4c-b816-4fa5-9d16-a009d77b43a0"
        for i, member in enumerate(("rx", "tx")):
            self.obs.consume(
                f"rust t rpc {self.query} {member} {12+i} 0 1 single {i} 127.0.0.1:3210"
            )
            self.obs.consume(f"rust t request {self.query} {member} 2 {i} {1-i}")
            self.obs.consume(f"rust t registered {self.query} {member} 2")
        self.obs.receiver = "rx"
        self.obs.members[2] = "rx"
        self.obs.windows["rx"] = 2

    def open_sender(self):
        self.obs.accepted.update(("rx", "tx"))
        self.obs.build_gated = True
        self.obs.sender, self.obs.edge = "tx", 7
        self.obs.workers = {0: "rx", 1: "tx"}
        self.obs.members[3] = "tx"
        self.obs.windows["tx"] = 3
        self.push(
            "split_request scanner 0 128 8 1 data/rows0.parquet",
            "split_allowed scanner 0",
        )

    def push(self, *events):
        for line in events:
            self.obs.consume("cpp 123 " + line)

    def publish_first(self):
        self.open_sender()
        self.push("generated 3 50 8", f"publish {self.query} 7 1 0 0 false 50")

    def test_only_released_split_rows_can_fund_production(self):
        self.open_sender()
        self.push("split_request scanner 1 128 10 1 data/rows0.parquet")
        with self.assertRaisesRegex(ValueError, "released scan rows"):
            self.push("generated 3 50 9")
        self.push("generated 3 50 5")
        self.obs.released_gates.add("scan")
        self.push(
            "scan_gate true",
            "split_allowed scanner 1",
            "generated 3 51 6",
            "generated 3 52 7",
        )
        with self.assertRaisesRegex(ValueError, "released scan rows"):
            self.push("generated 3 53 1")

    def test_canonical_window_and_eos_sequence(self):
        self.open_sender()
        for number in ("02", "+2", "２", "2147483648", "4294967298"):
            with self.subTest(number=number), self.assertRaisesRegex(
                ValueError, "unsigned native"
            ):
                self.push(f"waiting {number}")
        for sequence in ("bad", "-1", "1", "00"):
            with self.subTest(sequence=sequence), self.assertRaises(ValueError):
                self.push(f"publish {self.query} 7 1 0 {sequence} true 0")
        self.push(f"publish {self.query} 7 1 0 0 true 0")

    def test_signed_wire_halves(self):
        self.assertEqual(
            wire_ids("query_id: TUniqueId { hi: 1, lo: -1, }", "query_id"),
            ["00000000-0000-0001-ffff-ffffffffffff"],
        )

    def test_same_stream_requires_actual_collection(self):
        self.publish_first()
        self.push("split_request scanner 1 128 8 1 data/rows0.parquet")
        self.push("enqueued 2 1 0 50", "pulled 2 50", "projected 50 51")
        self.assertEqual(self.obs.gate_action(["scan"]), "wait")
        for bad in (
            "collected 2 50 8",
            "projected 50 52",
            "collected 3 51 8",
            "collected 2 52 8",
            "collected 2 51 7",
            "generated 3 53 7",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.push(bad)
        self.push("collected 2 51 8")
        self.assertEqual(self.obs.gate_action(["scan"]), "ack")
        self.assertEqual(self.out.getvalue().count(" consumed "), 1)

    def test_scan_release_requires_consumption(self):
        self.publish_first()
        self.push(
            "split_request scanner 1 128 8 1 data/rows0.parquet",
            "enqueued 2 1 0 50",
            "pulled 2 50",
        )
        self.assertEqual(self.obs.gate_action(["scan"]), "wait")
        self.push("collected 2 50 8")
        self.assertEqual(self.obs.gate_action(["scan"]), "ack")
        for closed in ("rx", "tx"):
            self.obs.ended = {closed}
            with self.assertRaisesRegex(ValueError, "after stream closed"):
                self.obs.acknowledge(["scan"])
            # Closure can race the last socket write even after a valid ACK.
            self.obs.released_gates.add("scan")
            with self.assertRaisesRegex(ValueError, "scan gate aborted"):
                self.obs.consume("cpp t scan_gate true")
            self.obs.released_gates.remove("scan")
        self.obs.ended.clear()
        self.obs.eos = True
        with self.assertRaisesRegex(ValueError, "after stream closed"):
            self.obs.acknowledge(["scan"])

    def test_projection_chain_consumes_only_the_last_output_once(self):
        self.publish_first()
        self.push(
            "enqueued 2 1 0 50", "pulled 2 50", "projected 50 51", "projected 51 52"
        )
        for stale in ("projected 51 53", "projected 52 50", "collected 2 51 8"):
            with self.assertRaises(ValueError):
                self.push(stale)
        for duplicate, reason in (
            ("pulled 2 50", "wrong pull"),
            ("generated 3 51 8", "duplicate batch"),
            ("projected 52 51", "ambiguous projection"),
        ):
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(
                ValueError, reason
            ):
                self.push(duplicate)
        self.push("collected 2 52 8")
        with self.assertRaisesRegex(ValueError, "wrong collector batch"):
            self.push("collected 2 52 8")
        with self.assertRaisesRegex(ValueError, "spent batch"):
            self.push("projected 52 53")
        self.assertEqual(self.obs.rows, {50: 8})

    def test_zero_is_a_valid_projection_source(self):
        self.open_sender()
        self.push(
            "generated 3 0 8",
            f"publish {self.query} 7 1 0 0 false 0",
            "enqueued 2 1 0 0",
            "pulled 2 0",
            "projected 0 1",
            "collected 2 1 8",
        )
        self.assertEqual(self.obs.rows, {0: 8})

    def test_wrong_edge_or_retried_attempt(self):
        self.open_sender()
        self.push("generated 3 50 8")
        with self.assertRaisesRegex(ValueError, "different stream"):
            self.push(f"publish {self.query} 8 1 0 0 false 50")
        with self.assertRaisesRegex(ValueError, "ambiguous query"):
            self.push(f"publish {self.query[:-1]}1 7 1 0 0 false 50")

    def test_sending_ack_is_not_completion_of_the_real_gate(self):
        self.publish_first()
        self.obs.released_gates.add("scan")
        with self.assertRaisesRegex(ValueError, "premature"):
            self.push("generated 3 53 7")
        with self.assertRaisesRegex(ValueError, "aborted"):
            self.push("scan_gate false")

    def test_build_gate_needs_write_and_wait(self):
        gate = ["build", self.query, "rx"]
        self.push("waiting 2")
        self.assertEqual(self.obs.gate_action(gate), "wait")
        self.obs.accepted.add("rx")
        self.obs.consume("rust t outcome 12 0 []")
        self.assertEqual(self.obs.gate_action(gate), "wait")
        self.obs.consume(
            f"rust t reply {self.query} rx 12 0 1 0 127.0.0.1:1234 Some(7)"
        )
        self.assertEqual(self.obs.gate_action(gate), "ack")
        self.obs.ended.add("rx")
        with self.assertRaisesRegex(ValueError, "closure"):
            self.obs.gate_action(gate)

    def test_missing_report_and_early_reply_remain_failures(self):
        rx, end = member(1, "A", "rx", 2)
        tx, done = member(1, "A", "tx", 2)
        tx[0] = change(tx[0], occupied=1, receiver="rx")
        with self.assertRaisesRegex(AssertionError, "report"):
            check_trace("planning-overlap", rx + tx + done + [end[0], end[2]], [2])
        with self.assertRaisesRegex(AssertionError, "reply before submission"):
            check_trace(
                "planning-overlap", [rx[3]] + rx[:3] + rx[4:] + tx + done + end, [2]
            )
