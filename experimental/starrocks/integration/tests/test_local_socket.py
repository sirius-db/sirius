"""Exercise actual Linux sockets and the same verifier used after CN exit."""

from io import StringIO
import json
import os
import select
import socket
import subprocess
import time
import unittest
from unittest.mock import Mock

from experimental.starrocks.integration.harness import (
    LOCAL_OBSERVER,
    probe_reuse,
    verify_closed_run,
)
from experimental.starrocks.integration.tests.local_fixture import (
    LocalFixture,
    Q,
    RX,
    TX,
)
from experimental.starrocks.integration.local_observer import answer_gate


class SocketTests(LocalFixture, unittest.TestCase):
    def start(self, **options):
        super().start(**options)
        self.proc = subprocess.Popen(
            [LOCAL_OBSERVER, self.run], cwd=self.run, stderr=subprocess.PIPE
        )
        self.addCleanup(self.stop)
        end = time.monotonic() + 5
        while not (self.run / "observer-ready").exists():
            if self.proc.poll() is not None:
                self.fail(self.proc.stderr.read().decode())
            self.assertLess(time.monotonic(), end)
            time.sleep(0.01)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.communicate(timeout=5)

    def finish(self, error=None):
        (self.run / "clients-done").touch()
        _, stderr = self.proc.communicate(timeout=5)
        if error:
            self.assertNotEqual(self.proc.returncode, 0)
            self.assertIn(error, stderr.decode())
        else:
            self.assertEqual(self.proc.returncode, 0, stderr.decode())
        self.assertFalse((self.run / "gate.sock").exists())

    def gate(self, message, reply=b"+"):
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            peer.sendall((message + "\n").encode())
            self.assertEqual(peer.recv(1), reply)

    def test_unrelated_peer_cannot_release_a_gate(self):
        (self.dumps.parent / "service.pid").write_text(str(os.getppid()))
        self.start()
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            self.assertEqual(peer.recv(1), b"")
            self.finish("unexpected gate peer")
        self.assertEqual(self.gates.read_text(), "")

    def test_no_evidence_stays_blocked_and_sql_mismatch_fails(self):
        self.start()
        self.finish()
        self.verdict.write_text(self.verdict.read_text().replace("PASS", "BLOCKED"))
        self.replay(rc=3)
        (self.run / "oracle/A.json").write_text("[[1],[1]]")
        self.replay(rc=1)

    def test_disconnected_gate_has_no_ack(self):
        self.start(abort_gate="build", allow_faults=True)
        self.deploy(0)
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            peer.sendall(f"build {Q} {RX}\n".encode())
            self.assertFalse(select.select([peer], [], [], 0.1)[0])
            self.register(1)
            self.assertEqual(peer.recv(1), b"")
        self.finish("injected disconnect")
        self.assertTrue(self.gates.read_text().startswith("injected disconnect"))
        self.assertNotIn("ack ", self.gates.read_text())

    def test_wrong_exchange_node_cannot_release_build(self):
        self.reject_plan(0, "node_id: 7", "node_id: 8", "wrong Exchange sender map")

    def test_receiver_limit_blocks_build(self):
        self.reject_plan(0, "limit: -1", "limit: 1", "plan node limit")

    def test_sender_limit_blocks_scan(self):
        self.reject_plan(1, "limit: -1", "limit: 1", "plan node limit")

    def test_merge_plan_cannot_release_scan(self):
        self.reject_plan(1, "is_merge: Some(false", "is_merge: Some(true", "is_merge")

    def reject_plan(self, backend, old, new, reason):
        self.start()
        if backend:
            self.deploy(0)
        else:
            self.register(0)
        self.register(1)
        with unittest.mock.patch.object(self, "append") as pending:
            self.deploy(backend, registered=True)
        plan = self.dumps / f"fragment-{backend+1:04}.txt"
        self.assertIn(old, plan.read_text())
        plan.write_text(plan.read_text().replace(old, new))
        request = "scan" if backend else f"build {Q} {RX}"
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            peer.sendall((request + "\n").encode())
            self.assertFalse(select.select([peer], [], [], 0.1)[0])
            self.append("".join(call.args[0] for call in pending.call_args_list))
            self.assertEqual(peer.recv(1), b"")
        self.finish(reason)
        self.assertEqual(len(self.gates.read_text().splitlines()), backend)

    def test_missing_sender_completion_blocks_eos(self):
        self.reject_completion(0, "missing sender_done")

    def test_duplicate_sender_completion_blocks_eos(self):
        self.reject_completion(2, "duplicate sender_done")

    def reject_completion(self, count, reason):
        done = "cpp t sender_done 6\n"
        self.reject_eos(lambda chunk: chunk.replace(done, done * count), reason)

    def test_extra_rpc_blocks_build_before_request(self):
        self.start()
        self.deploy(0)
        self.register(1)
        self.append(f"rust t rpc {Q} extra 4 0 1 single 2 127.0.0.1:1234\n")
        self.finish("extra deployment RPC")
        self.assertEqual(self.gates.read_text(), "")

    def test_torn_reply_blocks_build(self):
        self.start()
        append = self.append
        with unittest.mock.patch.object(
            self,
            "append",
            side_effect=lambda s: append(
                s.replace(
                    "Some(1)\ncpp t open", f"Some(1)rust t cancel {Q}\ncpp t open"
                )
            ),
        ):
            self.deploy(0)
        self.finish("RPC reply")
        self.assertEqual(self.gates.read_text(), "")

    def test_generated_rows_cannot_borrow_the_pending_split(self):
        self.start()
        self.deploy(0)
        self.deploy(1)
        self.append(
            f"cpp t split_request scanner 0 128 1 1 {self.run}/data/rows0.parquet\n"
            "cpp t split_allowed scanner 0\n"
            f"cpp t split_request scanner 1 128 2 1 {self.run}/data/rows0.parquet\n"
            "cpp t generated 6 11 2\n"
        )
        self.finish("production exceeds released scan rows")
        self.assertNotIn("ack ['scan']", self.gates.read_text())

    def test_missing_last_collection_blocks_eos(self):
        self.reject_eos(
            lambda chunk: chunk.replace("cpp t collected 5 12 1\n", ""),
            "collector row count mismatch",
        )

    def test_incorrect_total_blocks_eos(self):
        self.reject_eos(
            lambda chunk: chunk.replace(
                "scanner 1 128 1 1", "scanner 1 128 2 1"
            ).replace(" 12 1\n", " 12 2\n"),
            "collector row count mismatch",
        )

    def test_production_exceeding_all_released_rows_blocks_eos(self):
        self.reject_eos(
            lambda chunk: chunk.replace(" 12 1\n", " 12 2\n"),
            "production exceeds released scan rows",
        )

    def test_gapped_sequence_blocks_eos(self):
        def gap(chunk):
            return chunk.replace("1 0 1 false 12", "1 0 2 false 12").replace(
                "enqueued 5 1 1 12", "enqueued 5 1 2 12"
            )

        self.reject_eos(gap, "missing or unconsumed batches")

    def test_premature_receiver_end_blocks_eos(self):
        def early_end(chunk):
            if "sender_done" in chunk:
                return "cpp t end root\n" + chunk
            return chunk.replace("cpp t end root\n", "")

        self.reject_eos(early_end, "receiver ended before EOS publication")

    def reject_eos(self, edit, reason):
        append = self.append

        def change(records):
            append(edit(records))

        with unittest.mock.patch.object(self, "append", side_effect=change):
            with self.assertRaises((OSError, AssertionError)):
                self.capture(hold=True)
        self.finish(reason)
        self.assertEqual(len(self.gates.read_text().splitlines()), 2)
        self.assertNotIn("ack ['eos']", self.gates.read_text())

    def test_disconnect_waits_for_open_and_wait(self):
        self.start(abort_gate="build", allow_faults=True)
        with unittest.mock.patch.object(self, "append") as pending:
            self.deploy(0)
        records = "".join(call.args[0] for call in pending.call_args_list)
        before, opening = records.split("cpp t open")
        self.append(before)
        self.register(1)
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            peer.sendall(f"build {Q} {RX}\n".encode())
            self.assertFalse(select.select([peer], [], [], 0.1)[0])
            self.append("cpp t open" + opening)
            self.assertEqual(peer.recv(1), b"")
        self.finish("injected disconnect")
        snapshot = json.loads((self.run / "observations.json").read_text())
        self.assertEqual(snapshot["journal_bytes"], self.raw.stat().st_size)
        self.assertIn(" waiting ", self.events.read_text())

    def test_registered_receiver_can_be_built_after_gate_request(self):
        self.start(abort_gate="build", allow_faults=True)
        self.register(0)
        self.register(1)
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            peer.sendall(f"build {Q} {RX}\n".encode())
            self.assertFalse(select.select([peer], [], [], 0.1)[0])
            self.deploy(0, registered=True)
            self.assertEqual(peer.recv(1), b"")
        self.finish("injected disconnect")
        self.assertIn(" waiting ", self.events.read_text())
        self.assertNotIn("ack ", self.gates.read_text())

    def test_wrong_receiver_is_rejected_even_before_build(self):
        self.start(abort_gate="build", allow_faults=True)
        self.register(0)
        self.register(1)
        self.gate(f"build {Q} {TX}", b"")
        self.finish("wrong build gate")
        self.assertEqual(self.gates.read_text(), "")

    def test_wrong_sender_coordinator_cannot_trigger_disconnect(self):
        self.start(abort_gate="build", allow_faults=True)
        self.deploy(0)
        self.register(1, coord="127.0.0.1:1235")
        self.gate(f"build {Q} {RX}", b"")
        self.finish("invalid deployment routes")
        self.assertEqual(self.gates.read_text(), "")

    def test_duplicate_backend_cannot_release_build(self):
        self.start()
        self.deploy(0)
        self.register(1, backend_num=0)
        self.gate(f"build {Q} {RX}", b"")
        self.finish("invalid deployment routes")
        self.assertEqual(self.gates.read_text(), "")

    def test_build_fault_cannot_claim_a_prior_rejection(self):
        self.start(abort_gate="build", allow_faults=True)
        self.deploy(0)
        self.register(1)
        self.append(f'rust t rejected {TX} 4 6 ["unrelated"]\n')
        self.gate(f"build {Q} {RX}", b"")
        self.finish("gate after failure")
        self.assertEqual(self.gates.read_text(), "")

    def test_scan_fault_cannot_disconnect_a_closed_window(self):
        self.request_second_split(abort_gate="scan", allow_faults=True)
        self.append("cpp t end source\n")
        self.gate("scan", b"")
        self.finish("after stream closed")
        self.assertNotIn("injected disconnect", self.gates.read_text())

    def test_lost_native_records_fail_closed(self):
        self.start()
        (self.run / "observer.failed").touch()
        self.finish("lost native observation")
        self.replay(rc=1, reason="lost native observation")

    def test_socket_and_closed_journal_agree_even_with_late_client_reports(self):
        self.capture()
        verify_closed_run(self.run)
        self.replay("--require-fe-ack")
        raw = self.raw.read_text()
        sent = next(line for line in raw.splitlines() if " sent " in line)
        self.append(sent + "\n")
        with self.assertRaisesRegex(ValueError, "primary event"):
            verify_closed_run(self.run)
        self.replay(rc=1, reason="primary event")

    def test_queued_bind_allows_open_then_reply_only_after_handoff(self):
        self.queued = True
        self.capture()
        verify_closed_run(self.run)
        self.replay("--require-fe-ack")

    def test_pending_bind_cannot_open_a_window(self):
        self.queued = True
        self.start()
        append = self.append
        self.append = lambda text: append(
            text.replace(f"rust t accepted {Q} {RX} 2 4\n", "")
        )
        self.deploy(0)
        self.finish("before confirmed binding")
        self.assertNotIn(" accepted ", self.events.read_text())
        self.assertEqual(self.gates.read_text(), "")

    def request_second_split(self, **options):
        self.start(**options)
        self.deploy(0)
        self.deploy(1)
        self.append(
            f"""cpp t split_request scanner 0 128 1 1 {self.run}/data/rows0.parquet
cpp t split_allowed scanner 0
cpp t split_request scanner 1 128 1 1 {self.run}/data/rows0.parquet
cpp t generated 6 11 1
cpp t publish {Q} 7 1 0 0 false 11
cpp t enqueued 5 1 0 11
cpp t pulled 5 11
"""
        )

    def test_pending_scan_gate_waits_for_complete_collection(self):
        self.request_second_split()
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            peer.sendall(b"scan\n")
            self.append("cpp t collected 5 11 1")
            self.assertFalse(select.select([peer], [], [], 0.1)[0])
            self.append("\n")
            self.assertEqual(peer.recv(1), b"+")
        self.append("cpp t scan_gate false\n")
        self.finish("scan gate aborted")

    def test_scan_gate_rejects_collection_of_projected_input(self):
        self.request_second_split()
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            peer.sendall(b"scan\n")
            self.assertFalse(select.select([peer], [], [], 0.1)[0])
            self.append("cpp t projected 11 19\ncpp t collected 5 11 1\n")
            self.assertEqual(peer.recv(1), b"")
        self.finish("superseded batch")
        self.assertNotIn("ack ['scan']", self.gates.read_text())

    def test_pending_scan_gate_refuses_a_closed_receiver(self):
        self.request_second_split()
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            peer.sendall(b"scan\n")
            self.assertFalse(select.select([peer], [], [], 0.1)[0])
            self.append("cpp t collected 5 11 1\ncpp t end root\n")
            self.assertEqual(peer.recv(1), b"")
        self.finish("receiver ended before EOS publication")
        self.assertNotIn("ack ['scan']", self.gates.read_text())

    def test_partial_end_after_complete_collection_blocks_scan_ack(self):
        self.request_second_split()
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(3)
            peer.connect(str(self.run / "gate.sock"))
            peer.sendall(b"scan\n")
            self.append("cpp t collected 5 11 1\ncpp t end source")
            self.assertFalse(select.select([peer], [], [], 0.1)[0])
            self.append("\n")
            self.assertEqual(peer.recv(1), b"")
        self.finish("after stream closed")
        self.assertNotIn("ack ['scan']", self.gates.read_text())

    def test_recheck_journal_after_deciding_to_release(self):
        # Deterministically append between the last read and the socket write.
        status, gates = Mock(), StringIO()
        sender, peer = socket.socketpair()
        with sender, peer, self.raw.open("w+b") as src:
            for target in ("root", "source"):

                def close_window(message):
                    self.append(f"cpp t end {target}\n")
                    return "ack"

                status.gate_action.side_effect = close_window
                self.assertFalse(
                    answer_gate(self.run, src, status, sender, ["scan"], gates)
                )
                self.assertEqual(src.readline(), f"cpp t end {target}\n".encode())

            def lose_observation(message):
                (self.run / "observer.failed").touch()
                return "ack"

            status.gate_action.side_effect = lose_observation
            with self.assertRaisesRegex(ValueError, "lost native observation"):
                answer_gate(self.run, src, status, sender, ["scan"], gates)
            self.assertFalse(select.select([peer], [], [], 0)[0])
            status.acknowledge.assert_not_called()
            self.assertEqual(gates.getvalue(), "")

    def test_abort_scan_never_sends_a_release(self):
        self.start(abort_gate="scan", allow_faults=True)
        self.deploy(0)
        self.deploy(1)
        self.append(
            f"""cpp t split_request scanner 0 128 1 1 {self.run}/data/rows0.parquet
cpp t split_allowed scanner 0
cpp t split_request scanner 1 128 1 1 {self.run}/data/rows0.parquet
"""
        )
        self.gate("scan", b"")
        self.finish("injected disconnect")
        self.assertNotIn("ack ['scan']", self.gates.read_text())

    def test_client_cannot_pass_with_incomplete_collector_coverage(self):
        (self.run / "oracle/A.json").write_text("[[1],[2],[3]]")
        with self.assertRaisesRegex(AssertionError, "collector row count mismatch"):
            self.capture()

    def test_probe_sql_then_closed_journal(self):
        self.capture(hold=True)
        # Probe planning can win the race with the admission thread.
        journal = self.raw.read_bytes().replace(b" 0 0 1 0\n", b" 0 0 0 0\n")
        self.assertIn(b" 0 0 0 0\n", journal[self.offset :])
        self.raw.write_bytes(journal[: self.offset])
        (self.run / "data").mkdir()
        cluster = Mock(run=self.run, nodes={1: Mock(pid=os.getpid())})

        def probe(sql, timeout):
            self.assertIn("single_node_exec_plan=true", sql)
            self.assertIn("probe.parquet", sql)
            self.append(journal[self.offset :].decode())
            return [("9",), ("9",), ("8",)]

        cluster.query.side_effect = probe
        probe_reuse(cluster, 5)
        self.assertEqual(
            json.loads((self.run / "reuse.json").read_text())["status"], "PENDING"
        )
        self.replay(rc=1, reason="reuse probe failed")
        verify_closed_run(self.run)
        self.assertEqual((self.run / "reuse.raw").read_bytes(), journal[self.offset :])
        self.replay()
