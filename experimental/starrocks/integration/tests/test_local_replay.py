"""Replay and negative controls for archived runs. No server is required."""

from contextlib import contextmanager
import json
import unittest
from uuid import UUID

from experimental.starrocks.integration.tests.local_fixture import (
    LocalFixture,
    Q,
    RX,
    TX,
)
from experimental.starrocks.integration.local_evidence import (
    decode_journal,
    verify_abort,
    verify_run,
)


class ReplayTests(LocalFixture, unittest.TestCase):
    def test_queued_submit_and_probe_bind_before_handoff(self):
        self.queued = True
        self.capture()
        self.move_record(" 5 0 probe", " 1 5\n")
        self.replay("--require-fe-ack")
        raw = self.raw.read_text()
        for record, before, reason in (
            (" 4 0 root", f"built {Q} {RX}", "ambiguous binding"),
            ("open root", f"accepted {Q} {RX}", "before confirmed binding"),
            (f"accepted {Q} {RX}", "waiting 5", "before confirmed binding"),
        ):
            self.raw.write_text(raw)
            self.move_record(record, before)
            self.replay(rc=1, reason=reason)
        self.raw.write_text(raw)
        self.reject_edits(
            [
                (" 4 0 root", " 3 0 root", "foreign handoff"),
                (" 5 0 probe", " 4 0 probe", "foreign handoff"),
                (f"bind {Q}", f"bind {TX}", "ambiguous query"),
            ]
        )

    def test_pending_object_never_grants_handoff(self):
        self.start()
        self.queued = True
        self.deploy(0)
        prefix = self.raw.read_text().splitlines()[:6]

        def pending():
            trace, events = decode_journal(self.run, self.manifest, prefix, [])
            self.assertFalse(trace.accepted or trace.objects or trace.generation)
            self.assertFalse(any(" accepted " in line for line in events))
            return trace

        for extra in (
            prefix[-1],
            prefix[-1].replace("root", "alias"),
            f"rust t rejected {TX} 4 6",
            f"rust t rejected {RX} 3 6",
            f"rust t rejected {RX} 4 0",
            f"rust t accepted {Q} {TX} 2 4",
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                pending().consume(extra)
        trace = pending()
        with self.assertRaisesRegex(ValueError, "success outcome before handoff"):
            trace.consume("rust t outcome 1 0 []")
        with self.assertRaisesRegex(ValueError, "reply before handoff"):
            trace.consume(f"rust t reply {Q} {RX} 1 0 1 0 127.0.0.1:4567 Some(1)")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            trace.validate(0)
        trace.consume(f"rust t rejected {RX} 4 6")
        self.assertFalse(
            trace.pending or trace.objects or trace.accepted or trace.reports
        )
        for extra in (
            prefix[-1],
            f"rust t accepted {Q} {RX} 2 4",
            "cpp t open root 5 1 1 1 runtime",
        ):
            with self.assertRaises(ValueError):
                trace.consume(extra)

    def test_legacy_failed_query_must_retire_before_the_first_probe_rpc(self):
        self.start()
        failure, offset = self.fail_scan()
        snapshot = self.run / "observations.json"
        modern = snapshot.read_bytes()
        snapshot.unlink()
        self.client_error(f"ERROR 1064 (HY000) at line 2: {failure}\n")
        self.set_reuse_offset(offset)
        self.replay("--expect-abort", "scan", rc=1, reason="configured abort gate")
        self.replay("--legacy", "--expect-abort", "scan")
        self.start(abort_gate="scan", allow_faults=True)
        snapshot.write_bytes(modern)
        self.replay("--expect-abort", "scan", rc=1, reason="incomplete abort cleanup")
        self.manifest.pop("abort_gate")
        snapshot.unlink()
        self.start()
        self.move_record(" 3 0 1 single", f"retire {Q}")
        self.replay(
            "--legacy",
            "--expect-abort",
            "scan",
            rc=1,
            reason="incomplete abort cleanup",
        )

    @contextmanager
    def insert_before(self, marker, event):
        """Insert late primary records without moving the observer's decision."""
        raw = self.raw.read_bytes()
        pos = raw.index(marker.encode())
        self.assertLessEqual(pos, self.offset)
        extra = (event + "\n").encode()
        self.raw.write_bytes(raw[:pos] + extra + raw[pos:])
        self.set_reuse_offset(self.offset + len(extra))
        try:
            yield
        finally:
            self.raw.write_bytes(raw)
            self.set_reuse_offset(self.offset)

    def reject_edits(self, edits):
        raw = self.raw.read_text()
        for old, new, reason in edits:
            with self.subTest(old=old, new=new):
                self.assertIn(old, raw)
                self.raw.write_text(raw.replace(old, new, 1))
                self.replay(rc=1, reason=reason)
        self.raw.write_text(raw)

    def move_record(self, record, before):
        # Keep the byte boundary and all normalized events intact. These
        # moves stay on one side of each gate unless the trace must fail earlier.
        lines = self.raw.read_text().splitlines(keepends=True)
        line = next(r for r in lines if record in r)
        lines.remove(line)
        lines.insert(next(i for i, r in enumerate(lines) if before in r), line)
        self.raw.write_text("".join(lines))

    def test_outcome_requires_its_own_handoff(self):
        self.capture()
        raw = self.raw.read_text()
        for record, before in (
            ("outcome 1", f"request {Q} {RX}"),
            ("outcome 2", f"accepted {Q} {TX}"),
            ("outcome 3", f"request {UUID(int=4)}"),
        ):
            with self.subTest(record=record):
                self.raw.write_text(raw)
                self.move_record(record, before)
                self.replay(rc=1, reason="success outcome before handoff")
        self.raw.write_text(raw)
        self.move_record("outcome 1", " 4 0 root")
        self.replay("--require-fe-ack")
        self.raw.write_text(raw.replace("outcome 3 0 []", 'outcome 3 0 ["error"]'))
        self.replay(rc=1, reason="success outcome carries an error")

    def test_probe_auxiliary_must_reply_and_retire(self):
        self.capture()
        primary, tail = self.journal_parts()
        prefix, rejection, delivery, cleanup = self.auxiliary_records()
        for body in (delivery + cleanup, cleanup + delivery):
            self.raw.write_bytes(primary + (prefix + rejection + body).encode() + tail)
            self.replay("--require-fe-ack")
        for body in (
            "",
            rejection + cleanup,
            rejection + delivery,
            rejection + delivery + cleanup.split("rust t retire")[0],
            rejection + delivery + cleanup.replace("false true", "false false"),
            rejection + delivery.replace("9 6", "9 1") + cleanup,
            rejection + delivery.replace("unsupported", "other") + cleanup,
            rejection + delivery + cleanup + cleanup,
            rejection + cleanup + delivery + delivery,
            delivery + rejection + cleanup,
        ):
            with self.subTest(body=body):
                self.raw.write_bytes(primary + (prefix + body).encode() + tail)
                self.replay(rc=1)

    def test_busy_auxiliary_finish_requires_live_overlap_and_eventual_idle(self):
        self.capture()
        primary, tail = self.journal_parts()
        tail = tail.decode()
        prefix, rejection, delivery, cleanup = self.auxiliary_records()
        cancel, finish = cleanup.split("\n", 1)
        finish = finish.replace("false true", "false false")
        for position, valid in (
            ("rust t build ", False),
            ("rust t built ", True),
            ("cpp t open", True),
            ("cpp t collected", True),
            ("rust t joined", False),
        ):
            with self.subTest(position=position):
                probe = tail.replace(position, finish + position)
                self.raw.write_bytes(
                    primary
                    + (prefix + rejection + delivery + cancel + "\n" + probe).encode()
                )
                self.replay(rc=0 if valid else 1)
                if valid:
                    probe_bytes = self.raw.read_bytes()[self.offset :]
                    if position == "cpp t open":
                        unadmitted = probe_bytes.replace(b" 0 0 1 0\n", b" 0 0 0 0\n")
                        self.assertNotEqual(probe_bytes, unadmitted)
                        self.raw.write_bytes(primary + unadmitted)
                        self.replay(rc=1, reason="invalid auxiliary finish")
                    self.raw.write_bytes(
                        primary
                        + probe_bytes.replace(
                            b"true true\nrust t retire", b"true false\nrust t retire"
                        )
                    )
                    self.replay(rc=1, reason="finish idle")

    def test_receiver_needs_published_eos_but_can_finish_before_sender_done(self):
        self.capture()
        self.move_record("sender_done", "cpp t end source")
        # Move the normalized sender completion to the same place.
        events = self.events.read_text().splitlines(keepends=True)
        done = next(row for row in events if " sender_done " in row)
        events.remove(done)
        events.insert(
            next(i for i, row in enumerate(events) if " end " in row and TX in row),
            done,
        )
        self.events.write_text("".join(events))
        self.replay("--require-fe-ack")
        # A later EOS cannot retroactively justify the successful receiver join.
        self.move_record(" 0 true 0\n", "sender_done")
        self.replay(rc=1, reason="receiver ended before EOS publication")

    def test_auxiliary_generation_cannot_alias_either_measured_query(self):
        self.capture()
        raw = self.raw.read_bytes()
        aux = "".join(self.auxiliary_records()).encode()
        for gen in (4, 5, 7):
            with self.subTest(generation=gen):
                extra = aux.replace(b" 7 6 [", f" {gen} 6 [".encode())
                self.raw.write_bytes(raw[: self.offset] + extra + raw[self.offset :])
                if gen == 7:
                    self.replay()
                else:
                    self.replay(rc=1, reason="generation reused")

    def test_every_primary_record_rejects_a_glued_cancel(self):
        # Keep record counts and gate positions intact. Exercise the actual
        # decoder, without depending on a snapshot length mismatch to fail.
        self.capture(hold=True)
        lines = self.raw.read_bytes()[: self.offset].decode().splitlines()
        gates = self.gates.read_text().splitlines()
        for i, line in enumerate(lines):
            with self.subTest(phase=line.split()[2], index=i):
                corrupt = lines.copy()
                corrupt[i] += f"rust t cancel {Q}"
                with self.assertRaisesRegex(ValueError, f"raw record {i+1}:"):
                    decode_journal(
                        self.run, self.manifest, corrupt, gates, expected_rows=2
                    )

    def test_probe_identities_must_follow_the_completed_primary(self):
        self.capture()
        prefix, tail = self.journal_parts()
        # The window is unused in the observed prefix, but older than both
        # main windows. Numbering is monotonic across this idle boundary.
        earlier = tail.replace(b"open probe 7 ", b"open probe 1 ").replace(
            b"collected 7 ", b"collected 1 "
        )
        latest = tail.replace(b"open probe 7 ", b"open probe 2147483647 ").replace(
            b"collected 7 ", b"collected 2147483647 "
        )
        self.raw.write_bytes(prefix + latest)
        self.replay(rc=0)
        self.raw.write_bytes(prefix + latest.replace(b"2147483647", b"2147483648"))
        self.replay(rc=1, reason="unsigned native")
        self.raw.write_bytes(prefix + earlier)
        self.replay(rc=1, reason="fresh window")
        extra = "".join(self.auxiliary_records()).replace(" 7 6 [", " 1 6 [")
        self.raw.write_bytes(prefix + extra.encode() + tail)
        self.replay(rc=1, reason="stale probe generation")
        # Move the primary RPC into a higher, disjoint range.
        changed = (
            prefix.replace(b" 2 0 1 single", b" 8 0 1 single")
            .replace(b"outcome 2 ", b"outcome 8 ")
            .replace(b" 2 0 1 0 ", b" 8 0 1 0 ")
        )
        self.raw.write_bytes(changed + tail)
        self.replay(rc=1, reason="reused primary RPC identity")

    def test_probe_and_failed_reply_cannot_hide_another_record(self):
        self.start(abort_gate="build", allow_faults=True)
        self.fail_build()
        raw = self.raw.read_bytes()
        for token, extra in (
            (b":4567 Some(2)", f"rust t joined {TX}"),
            (b":4567 Some(3)", f"rust t cancel {Q}"),
        ):
            with self.subTest(token=token):
                head = raw[: self.offset]
                forged = raw.replace(token + b"\n", token + extra.encode() + b"\n")
                self.assertNotEqual(raw, forged)
                self.raw.write_bytes(forged)
                delta = len(forged) - len(raw) if token in head else 0
                self.set_reuse_offset(self.offset + delta)
                with self.assertRaisesRegex(ValueError, "RPC reply"):
                    verify_abort(self.run, "build", self.reason)

    def test_consistent_nonzero_probe_backend_is_invalid(self):
        self.capture()
        dump = self.dumps / "fragment-0003.txt"
        dump.write_text(
            dump.read_text().replace("backend_num: Some(0,", "backend_num: Some(42,")
        )
        head, tail = self.journal_parts()
        tail = tail.replace(b" 0 127.0.0.1:1234", b" 42 127.0.0.1:1234")
        self.assertEqual(tail.count(b" 42 127.0.0.1:"), 5)
        self.raw.write_bytes(head + tail)
        self.replay(rc=1, reason="wrong probe backend number")

    def test_strict_record_boundaries_cover_probe_events_and_gates(self):
        self.capture()
        for path in (self.raw, self.events, self.gates):
            data = path.read_bytes()
            head, last = data[:-1].rsplit(b"\n", 1)
            for separator in (b"\r", b"\r\n", b"\v", "\u2028".encode()):
                with self.subTest(path=path, separator=separator):
                    path.write_bytes(head + separator + last + b"\n")
                    self.replay(rc=1, reason="record separator")
            path.write_bytes(data[:-1])
            self.replay(rc=1, reason="truncated")
            path.write_bytes(data)
        self.replay()

    def test_abort_cleanup_cannot_use_non_lf_records(self):
        self.start(abort_gate="build", allow_faults=True)
        self.fail_build()
        data = self.raw.read_bytes()
        self.raw.write_bytes(data.replace(b"\nrust t sending", b"\rrust t sending", 1))
        with self.assertRaisesRegex(ValueError, "native record separator"):
            verify_abort(self.run, "build", self.reason)

    def test_root_eos_ack_requires_complete_sequences(self):
        self.capture(hold=True)
        raw = self.raw.read_bytes()
        prefix = (
            raw[: self.offset]
            .replace(b"1 0 1 false 12", b"1 0 2 false 12")
            .replace(b"enqueued 5 1 1 12", b"enqueued 5 1 2 12")
        )
        with self.assertRaisesRegex(ValueError, "missing or unconsumed batches"):
            decode_journal(
                self.run,
                self.manifest,
                prefix.decode().splitlines(),
                self.gates.read_text().splitlines(),
                expected_rows=2,
            )

    def test_all_three_plans_require_unlimited_leaves(self):
        self.capture()
        for index in (1, 2, 3):
            path = self.dumps / f"fragment-{index:04}.txt"
            original = path.read_text()
            for old, new, reason in (
                ("limit: -1", "limit: 1", "plan node limit"),
                ("limit: -1", "limit: 0", "plan node limit"),
                ("num_children: 0", "num_children: 1", "leaf plan"),
                ("num_children: 0", "num_children: -1", "leaf plan"),
                ("limit: -1,", "", "plan node limit"),
                ("num_children: 0,", "", "leaf plan"),
            ):
                with self.subTest(index=index, field=new):
                    self.assertIn(old, original)
                    path.write_text(original.replace(old, new))
                    self.replay(rc=1, reason=reason)
            path.write_text(original)
        self.replay("--require-fe-ack")

    def test_decision_serial_is_unique_across_members_and_probe(self):
        self.capture()
        raw = self.raw.read_text()
        # Change the complete chain, not just one of its delivery attempts.
        for serials, valid in (
            ("213", True),
            ("819", True),
            ("918", False),
            ("113", False),
            ("121", False),
            ("023", False),
            ("12x", False),
        ):
            with self.subTest(serials=serials):
                lines = []
                for line in raw.splitlines():
                    fields = line.split()
                    if fields[2] in (
                        "decision",
                        "sending",
                        "sent",
                        "response",
                        "settled",
                    ):
                        pos = 6 if fields[2] == "settled" else 8
                        fields[pos] = serials[int(fields[pos]) - 1]
                        line = " ".join(fields)
                    lines.append(line)
                self.raw.write_text("\n".join(lines) + "\n")
                self.replay(
                    rc=0 if valid else 1, reason="" if valid else "report serial"
                )

    def test_sender_completion_is_required_exactly_once_before_join(self):
        self.capture()
        raw = self.raw.read_text()
        done = "cpp t sender_done 6\n"
        for replacement, reason in (
            ("", "missing sender_done"),
            (done * 2, "duplicate sender_done"),
        ):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    decode_journal(
                        self.run,
                        self.manifest,
                        raw[: self.offset].replace(done, replacement).splitlines(),
                        self.gates.read_text().splitlines(),
                    )

    def test_abort_rejects_result_output(self):
        result = self.statement / "result.xml"
        success = result.read_bytes()
        self.start(abort_gate="build", allow_faults=True)
        self.fail_build()
        for data in (success, b"<resultset>", b"<resultset/>"):
            result.write_bytes(data)
            self.replay("--expect-abort", "build", rc=1, reason="unexpected result")
        result.write_bytes(b" \n")
        self.replay("--expect-abort", "build", reason="original status remains FAIL")
        result.unlink()
        self.replay("--expect-abort", "build", rc=1, reason="result.xml")

    def test_only_expected_version_query_failure_can_be_auxiliary(self):
        self.capture()
        raw = self.raw.read_bytes()
        extra = "".join(self.auxiliary_records())
        for old, new in (
            ("127.0.0.1:1234", "127.0.0.1:2222"),
            ("single 0", "single 1"),
            (" 0 0 1 0\n", " 0 0 1 1\n"),
            (" 0 0 1 0\n", " 9 0 1 0\n"),
            ("unsupported plan node", "fatal storage failure"),
            ("unsupported plan node", "observer aborted build gate"),
            (" 6 [", " 1 ["),
        ):
            with self.subTest(new=new):
                self.assertIn(old, extra)
                self.raw.write_bytes(
                    raw[: self.offset]
                    + extra.replace(old, new).encode()
                    + raw[self.offset :]
                )
                self.replay(rc=1, reason="auxiliary")

    def test_single_target_hash_must_match_the_receiver(self):
        self.capture()
        tx = self.dumps / "fragment-0002.txt"
        rx = self.dumps / "fragment-0001.txt"
        tx.write_text(tx.read_text().replace("TPartitionType(0", "TPartitionType(2"))
        self.replay(rc=1, reason="inconsistent Exchange partition")
        rx.write_text(rx.read_text().replace("TPartitionType(0", "TPartitionType(2"))
        self.replay("--require-fe-ack")
        rx.write_text(rx.read_text().replace("Some(TPartitionType(2,),)", "None"))
        self.replay("--require-fe-ack")

    def test_worker_is_in_the_two_member_roster_and_follows_native_confirmation(self):
        self.capture()
        raw = self.raw.read_text()
        route = f"rust t route {Q} {TX} {RX} 7 0 1"
        bad = raw.replace(route, route[:-1] + "9").replace(
            f"build {Q} {TX} 1", f"build {Q} {TX} 9"
        )
        self.raw.write_text(bad.replace("4 1 source", "4 9 source"))
        self.replay(rc=1, reason="wrong route")
        self.raw.write_text(raw)
        self.move_record(route, "rust t build_gate")
        self.replay(rc=1, reason="wrong route")

    def test_exchange_and_scan_fields_match_the_executed_edge(self):
        self.capture()
        for index, old, new in (
            (1, "offset: Some(0", "offset: Some(9"),
            (1, "sort_info: None", "sort_info: Some(TSortInfo {},)"),
            (1, "TPartitionType(0", "TPartitionType(1"),
            (1, "is_binary_row: Some(false", "is_binary_row: Some(true"),
            (2, "is_merge: Some(false", "is_merge: Some(true"),
            (2, "output_columns: None", "output_columns: Some([1],)"),
            (2, "limit: None", "limit: Some(1,)"),
            (2, "TDataSinkType(0", "TDataSinkType(1"),
            (2, "TPartitionType(0", "TPartitionType(1"),
            (
                2,
                "compression_type: None",
                "compression_type: Some(TCompressionType(3,),)",
            ),
            (3, "TResultSinkType(0", "TResultSinkType(1"),
            (3, "is_binary_row: Some(false", "is_binary_row: Some(true"),
            (3, "columns_from_path: Some([],)", 'columns_from_path: Some(["foo"],)'),
            (1, "node_id: 7", "node_id: 8"),
            (1, "TPlanNodeType(9", "TPlanNodeType(17"),
            (1, "TExchangeNode", "TScanNode"),
            (1, "{7: 1,", "{7: 2,"),
            (2, "dest_node_id: 7", "dest_node_id: 8"),
            (2, "stream_sink: Some(", "unrelated: Some("),
            (2, "per_exch_num_senders: {}", "per_exch_num_senders: {7: 1,}"),
            (3, "per_exch_num_senders: {}", "per_exch_num_senders: {7: 1,}"),
            (2, "sender_id: Some(0", "sender_id: Some(4"),
            (2, "num_senders: Some(1", "num_senders: Some(3"),
            (2, "TFileType(1", "TFileType(2"),
            (2, "TFileFormatType(6", "TFileFormatType(1"),
            (3, "TFileType(1", "TFileType(0"),
            (3, "TFileFormatType(6", "TFileFormatType(0"),
        ):
            with self.subTest(index=index, new=new):
                path = self.dumps / f"fragment-{index:04}.txt"
                text = path.read_text()
                self.assertIn(old, text)
                path.write_text(text.replace(old, new, 1))
                self.replay(rc=1)
                path.write_text(text)
        path = self.dumps / "fragment-0002.txt"
        text = path.read_text().replace("num_senders: Some(1,)", "num_senders: None")
        path.write_text(text)
        self.replay("--require-fe-ack")
        path.write_text(text.replace("sender_id: Some(0", "sender_id: Some(4"))
        self.raw.write_text(self.raw.read_text().replace(f"{RX} 7 0 1", f"{RX} 7 4 1"))
        self.replay(rc=1, reason="wrong route")

    def test_fetch_requires_finish_but_can_race_retirement_record(self):
        self.capture()
        raw = self.raw.read_bytes()
        fetch = f"fetch {Q} {RX} 4 false"
        for before in ("cpp t end root", f"finished {Q}"):
            self.raw.write_bytes(raw)
            self.move_record(fetch, before)
            self.replay(rc=1, reason="fetch before successful finish")
        self.raw.write_bytes(raw)
        self.move_record(fetch, f"retire {Q}")
        self.replay("--require-fe-ack")
        self.move_record(" 5 false true", "cpp t open probe")
        self.replay(rc=1, reason="fetch before successful finish")

    def test_a_member_cannot_bind_twice_and_end_another_object(self):
        self.capture()
        raw = self.raw.read_text()
        binding = next(line for line in raw.splitlines() if line.endswith(" 0 probe"))
        self.raw.write_text(
            raw.replace(
                binding, binding + "\n" + binding.replace("probe", "other")
            ).replace("end probe", "end other")
        )
        self.replay(rc=1, reason="ambiguous binding")
        # The same address can legitimately be reallocated to a new attempt.
        self.raw.write_text(
            raw.replace(" 0 probe\n", " 0 root\n")
            .replace("open probe", "open root")
            .replace("end probe", "end root")
        )
        self.replay("--require-fe-ack")

    def test_scan_free_request_cannot_hide_late_primary_events(self):
        self.capture()
        raw = self.raw.read_bytes()
        for q in (Q, Q.replace("-", "")):
            extra = f"rust t request {q} {RX} 1 0 0\nrust t retire {q}\n".encode()
            self.raw.write_bytes(raw[: self.offset] + extra + raw[self.offset :])
            self.replay(rc=1, reason="primary request in reuse journal")

    def test_request_and_registration_belong_to_the_deployed_member(self):
        self.capture()
        raw = self.raw.read_text()
        self.raw.write_text(raw.replace(f"registered {Q} {TX}", f"registered {Q} {RX}"))
        self.replay(rc=1, reason="unmatched registration")
        head, tail = raw.encode()[: self.offset], raw.encode()[self.offset :]
        for phase, reason in [
            ("request", "unmatched registration"),
            ("registered", "build without registration"),
        ]:
            self.raw.write_bytes(
                head
                + b"".join(
                    line
                    for line in tail.splitlines(keepends=True)
                    if f" {phase} ".encode() not in line
                )
            )
            self.replay(rc=1, reason=reason)

    def test_production_requires_scan_release_in_a_live_window(self):
        self.capture()
        raw = self.raw.read_bytes()
        for record, before, reason in [
            ("generated 6 11", "split_request scanner 0", "before first split release"),
            (
                "generated 6 12",
                "split_allowed scanner 1",
                "premature second production",
            ),
        ]:
            self.raw.write_bytes(raw)
            self.move_record(record, before)
            self.replay(rc=1, reason=reason)
        self.raw.write_bytes(raw)
        after_retirement = (
            f"cpp t split_request scanner 2 128 1 1 {self.run}/data/rows0.parquet\n"
            "cpp t split_allowed scanner 2\n"
        )
        # Exercise the decoder directly so the extra records do not merely
        # trip the archived byte-count check.
        trace = verify_run(self.run)
        for event in after_retirement.splitlines():
            with self.assertRaisesRegex(ValueError, "execution after drain"):
                trace.consume(event)

    def test_replay_is_read_only(self):
        self.capture()
        files = {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        self.replay()
        self.replay("--require-fe-ack", reason="2 batches")
        self.assertEqual(
            files, {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        )

    def test_reject_early_gate_wrong_plan_and_divergent_journal(self):
        self.capture()
        gates = self.gates.read_text()
        self.gates.write_text(gates.split("after")[0] + "after raw record 0\n")
        self.replay("--raw", rc=1, reason="prerequisites")
        self.gates.write_text(gates)
        self.events.write_text(
            self.events.read_text().replace('"window": 6', '"window": 9')
        )
        self.replay("--raw", rc=1, reason="disagree")
        (self.dumps / "fragment-0001.txt").write_text("wrong plan")
        self.replay("--raw", rc=1, reason="wrong RPC query")

    def test_delivery_is_distinct_from_ack_and_original_verdict(self):
        self.capture(code=31)
        self.replay("--raw")
        self.replay("--require-fe-ack", rc=1, reason="acknowledgement")
        self.set_verdict("FAIL")
        self.replay(rc=1, reason="original run did not pass")

    def test_eos_gate_requires_native_confirmation(self):
        self.capture(hold=True)
        self.replay("--require-fe-ack")
        self.raw.write_text(
            self.raw.read_text().replace("rust t eos_gate", "rust t eos_gatX")
        )
        self.replay("--raw", rc=1, reason="unexpected batch event")

    def test_single_query_may_open_two_windows_but_never_take_two_slots(self):
        self.capture()
        self.reject_edits(
            [
                ("open source 6 1", "open source 6 2", "one active logical query"),
                ("open root 5 1", "open root 5 2", "one active logical query"),
                (
                    "1 1 1 0\nrust t built",
                    "1 1 0 0\nrust t built",
                    "producer admission",
                ),
                (" 2 0 1 single", " 2 0 2 batch ", "one member per deployment"),
            ]
        )

    def test_drain_counter_is_independent_but_drain_must_follow_both_joins(self):
        self.capture()
        trace = verify_run(self.run)
        self.assertEqual((trace.completed_queries, trace.generation), (9, "4"))
        lines = self.raw.read_text().splitlines()
        self.raw.write_text(self.raw.read_text().replace(" 0 9 0 ", " 0 0 0 "))
        self.replay(rc=1, reason="premature or incomplete drain")
        idx = next(i for i, r in enumerate(lines) if " drain " in r)
        for event, reason in [
            (idx, "premature or incomplete drain"),
            (idx + 1, "did not finish idle"),
        ]:
            reordered = lines.copy()
            reordered.insert(
                next(i for i, r in enumerate(lines) if " generated 6 12" in r),
                reordered.pop(event),
            )
            self.raw.write_text("\n".join(reordered) + "\n")
            self.replay(rc=1, reason=reason)

    def test_collector_coverage_matches_the_client(self):
        self.capture()
        self.raw.write_text(
            self.raw.read_text()
            .replace("scanner 1 128 1 1", "scanner 1 128 2 1")
            .replace("generated 6 12 1", "generated 6 12 2")
            .replace("collected 5 12 1", "collected 5 12 2")
        )
        with self.assertRaisesRegex(ValueError, "collector row count"):
            verify_run(self.run)
        self.replay(rc=1, reason="collector row count")

    def test_late_primary_status_cannot_hide_in_probe(self):
        self.capture()
        raw = self.raw.read_bytes()
        sent = next(r for r in raw.splitlines(keepends=True) if b" sent " in r)
        self.raw.write_bytes(raw[: self.offset] + sent + raw[self.offset :])
        self.replay(rc=1, reason="primary event")
        self.set_reuse_offset(self.offset + len(sent))
        self.replay(rc=1, reason="journal changed")

    def test_probe_must_bind_a_new_attempt_and_close_a_fresh_window(self):
        self.capture()
        head, tail = self.journal_parts()
        for bad in (
            b"cpp t open root 5 1 1 1 runtime\n",
            tail.replace(b"probe 7", b"probe 5"),
            tail.replace(b"runtime", b"another"),
            tail.replace(b"cpp t end probe\n", b""),
            tail.replace(b"1 5\ncpp t bind", b"1 4\ncpp t bind"),
            tail.replace(b"cpp t collected 7 14 3", b"cpp t collected 7 14 2"),
            tail[:-1],
        ):
            self.assertNotEqual(tail, bad)
            self.raw.write_bytes(head + bad)
            self.replay(rc=1)

    def test_aborted_gate_must_never_have_an_ack(self):
        self.capture()
        for gate in ["build", "scan"]:
            self.start(abort_gate=gate, allow_faults=True)
            self.replay(rc=1, reason="during abort")

    def test_scan_abort_requires_the_server_error_not_a_warning(self):
        self.start(abort_gate="scan", allow_faults=True)
        failure, _ = self.fail_scan()
        for error, rc in [
            (f"ERROR 1064 (HY000) at line 2: {failure}\n", 0),
            (f"ERROR 1064 (HY000) at line 1: {failure}\n", 1),
            (f"warning: {failure}\nERROR 2013 (HY000): Lost connection\n", 1),
        ]:
            self.client_error(error)
            self.replay(
                "--expect-abort",
                "scan",
                rc=rc,
                reason="wrong SQL failure" if rc else "original status remains FAIL",
            )

    def test_diagnostic_line_tracks_the_tagged_statement(self):
        self.start(abort_gate="build", allow_faults=True)
        cause = self.fail_build()
        path = self.statement / "query.sql"
        path.write_text("SET query_timeout=8;\n" + path.read_text())
        for line in (2, 3):
            error = f"ERROR 1064 (HY000) at line {line}: {cause}\n"
            (self.statement / "stderr.log").write_text(error)
            reason = f"mysql exited 1: {error}"
            if line == 3:
                verify_abort(self.run, "build", reason)
            else:
                with self.assertRaisesRegex(ValueError, "wrong SQL failure"):
                    verify_abort(self.run, "build", reason)

    def test_abort_requires_matching_native_disconnect_and_sql_failure(self):
        self.start(abort_gate="build", allow_faults=True)
        marker = self.fail_build()
        failure = f"ERROR 1064 (HY000) at line 2: {marker} backend [id=10001] [\n"
        stderr = self.statement / "stderr.log"
        for bad in (
            marker,
            f"warning: {marker}\nERROR 2013 (HY000): Lost connection\n",
            f"ERROR 2006 (HY000): {marker}",
            "ERROR 1064 (HY000): observer aborted Parquet gate",
            failure + "ERROR 2013 (HY000): Lost connection\n",
        ):
            with self.subTest(stderr=bad):
                self.client_error(bad)
                self.replay("--expect-abort", "build", rc=1, reason="wrong SQL failure")
        self.client_error(failure)
        self.replay("--expect-abort", "build", reason="original status remains FAIL")
        raw = self.raw.read_text()
        for original, bad in (
            ("0 9 0 0", "1 9 0 0"),
            ("false true", "false nope"),
            (" 1 true 6", " 1 true 0"),
            (" 4 6 [", " 9 6 ["),
            (" sent ", " send "),
            (" settled ", " missing "),
            ("1 runtime", "1 foreign"),
            (" retire ", " absent "),
            (f"rejected {TX}", f"rejected {RX}"),
        ):
            with self.subTest(original=original):
                self.assertIn(original, raw)
                self.raw.write_text(raw.replace(original, bad, 1))
                self.replay("--expect-abort", "build", rc=1)
        self.raw.write_text(raw)
        stderr.write_text(failure.replace("line 2", "line 3"))
        self.replay("--expect-abort", "build", rc=1, reason="wrong SQL failure")
        stderr.write_text(failure)
        self.raw.write_text(raw.replace("false", "bogus", 1))
        self.replay("--expect-abort", "build", rc=1, reason="native gate failure")

    def test_normalized_success_with_missing_native_journal_cannot_pass(self):
        self.capture()
        self.raw.unlink()
        self.replay(rc=1)

    def test_unrequested_eos_gate_is_rejected(self):
        self.capture(hold=True)
        path = self.run / "manifest.json"
        path.write_text(json.dumps(dict(self.manifest, hold_root_eos=False)))
        self.replay(rc=1, reason="unexpected EOS")

    def test_whole_batch_missing_even_when_every_observed_batch_matches(self):
        self.capture()
        result = self.statement / "result.xml"
        result.write_text(
            result.read_text().replace(
                "</resultset>", "<row><field>3</field></row></resultset>"
            )
        )
        (self.run / "oracle/A.json").write_text("[[1],[2],[3]]")
        self.replay(rc=1, reason="collector row count")

    def test_identical_rows_cannot_substitute_another_runs_xml(self):
        self.capture()
        for directory in (self.statement, self.run / "queries/probe"):
            path = directory / "result.xml"
            original = path.read_text()
            for forged in (
                original.replace(self.run.name, "foreign-run"),
                original.replace("statement=", "missing="),
            ):
                with self.subTest(path=path, xml=forged):
                    self.assertNotEqual(forged, original)
                    path.write_text(forged)
                    self.replay(rc=1, reason="different statement")
            path.write_text(original)

    def test_observer_free_baseline_still_checks_sql_and_xml(self):
        self.capture()
        self.start(observer=None)
        self.set_verdict("BLOCKED")
        self.replay(rc=3)
        path = self.run / "queries/probe/result.xml"
        path.write_text(path.read_text().replace(self.run.name, "foreign-run"))
        self.replay(rc=1, reason="different statement")

    def test_sql_must_read_the_bound_file_even_if_the_path_occurs_in_a_comment(self):
        self.capture()
        for directory in (self.statement, self.run / "queries/probe"):
            path = directory / "query.sql"
            sql = path.read_text()
            for bad in (
                sql.replace("SELECT id", "SELECT 5"),
                "SELECT 5 /* " + sql + " */",
            ):
                with self.subTest(directory=directory, bad=bad):
                    path.write_text(bad)
                    self.replay(rc=1, reason="SQL input")
            path.write_text(sql)

    def test_probe_plan_and_saved_result_must_match(self):
        self.capture()
        path = self.dumps / "fragment-0003.txt"
        content = path.read_text()
        path.write_text(content.replace("probe.parquet", "rows0.parquet"))
        self.replay(rc=1, reason="unrelated probe plan")
        path.write_text(content)
        result = self.run / "queries/probe/result.xml"
        result.write_text(result.read_text().replace(">9<", ">8<"))
        self.replay(rc=1)

    def test_modern_boundary_requires_exact_bytes_and_records(self):
        self.capture()
        snapshot = self.run / "observations.json"
        original = json.loads(snapshot.read_text())
        for key in ("journal_bytes", "records"):
            for change in ("remove", "shift", "float"):
                with self.subTest(key=key, change=change):
                    data = original.copy()
                    value = data.pop(key)
                    if change != "remove":
                        data[key] = value - 1 if change == "shift" else float(value)
                    snapshot.write_text(json.dumps(data))
                    self.replay(rc=1)
        # Only old manifests with neither gate option can omit the byte count.
        del original["journal_bytes"]
        snapshot.write_text(json.dumps(original))
        self.manifest.pop("hold_root_eos")
        self.start()
        self.replay(rc=1)
        self.replay("--legacy")
        self.start(abort_gate=None)
        self.replay(rc=1)
        self.replay("--legacy", rc=1, reason="pre-gate archive")

    def test_versioned_disconnect_cannot_fall_back_to_legacy(self):
        self.start(
            local_observer_version=1,
            abort_gate="scan",
            allow_faults=True,
            hold_root_eos=False,
        )
        self.fail_scan()
        verify_abort(self.run, "scan", self.reason)
        for value in (True, 2, "1"):
            self.start(local_observer_version=value)
            with self.assertRaisesRegex(
                ValueError, "unsupported local observer version"
            ):
                verify_abort(self.run, "scan", self.reason)
        self.start(local_observer_version=1)
        (self.run / "observations.json").unlink()
        self.events.write_text("")
        for key in ("abort_gate", "hold_root_eos"):
            del self.manifest[key]
        self.start(allow_faults=False)
        with self.assertRaisesRegex(ValueError, "missing gate configuration"):
            verify_abort(self.run, "scan", self.reason)
        with self.assertRaisesRegex(ValueError, "pre-gate archive"):
            verify_abort(self.run, "scan", "", legacy=True)
        del self.manifest["local_observer_version"]
        self.start()
        with self.assertRaisesRegex(ValueError, "configured abort gate"):
            verify_abort(self.run, "scan", self.reason)

    def test_baseline_requires_clean_verdict_and_real_probe(self):
        self.capture()
        self.start(observer=None)
        self.replay(rc=1, reason="baseline")
        self.set_verdict("BLOCKED")
        self.replay(rc=3)
        path = self.run / "reuse.json"
        data = json.loads(path.read_text())
        for key, value in [
            ("pid", -1),
            ("status", "FAIL"),
            ("actual", []),
            ("expected", []),
        ]:
            path.write_text(json.dumps(dict(data, **{key: value})))
            self.replay(rc=1)
        path.unlink()
        self.replay(rc=1)
        path.write_text(json.dumps(data))
        self.set_verdict("FAIL")
        self.replay(rc=1, reason="baseline")

    def test_probe_identity_includes_rejected_members_and_rpc_ids(self):
        self.start(abort_gate="build", allow_faults=True)
        self.fail_build()
        head, tail = self.journal_parts()
        plan = self.dumps / "fragment-0003.txt"
        text = plan.read_text()
        member = tail.splitlines()[0].split()[4]
        for forged in (
            tail.replace(member, TX.encode()),
            tail.replace(b" 3 0 1 ", b" 2 0 1 ").replace(b"outcome 3 ", b"outcome 2 "),
        ):
            plan.write_text(
                text.replace("lo: 5,", "lo: 3,") if member not in forged else text
            )
            self.raw.write_bytes(head + forged)
            with self.assertRaisesRegex(ValueError, "reused primary RPC identity"):
                verify_abort(self.run, "build", self.reason)

    def test_build_disconnect_cannot_explain_an_earlier_failure(self):
        self.start(abort_gate="build", allow_faults=True)
        self.fail_build()
        verify_abort(self.run, "build", self.reason)
        for before in (
            f'rust t rejected {TX} 4 6 ["another cause"]',
            f"rust t cancel {Q}",
            'rust t outcome 2 6 ["other"]',
        ):
            with self.subTest(before=before), self.insert_before(
                "rust t build_gate", before
            ):
                with self.assertRaisesRegex(
                    ValueError, "failure|unexpected batch event"
                ):
                    verify_abort(self.run, "build", self.reason)
        self.move_record(f"registered {Q} {TX}", f"rejected {TX}")
        with self.assertRaisesRegex(ValueError, "disconnect|journal changed"):
            verify_abort(self.run, "build", self.reason)

    def test_scan_disconnect_freezes_roster_and_drain_closes_execution(self):
        self.start(abort_gate="scan", allow_faults=True)
        self.fail_scan()
        primary, probe = self.journal_parts()
        verify_abort(self.run, "scan", self.reason)
        for before, extra, reason in [
            ("cpp t scan_gate", "cpp t end source", "after stream closed"),
            ("rust t decision", f"rust t accepted {Q} {RX} 2 4", "after disconnect"),
            (
                "rust t decision",
                "cpp t open source 8 1 2 1 runtime",
                "after disconnect",
            ),
            ("rust t finished", "cpp t generated 6 20 1", "after drain"),
            ("rust t retire", "cpp t waiting 5", "after drain"),
            (
                "rust t rpc " + probe.decode().split()[3],
                "cpp t generated 6 20 1",
                "after drain",
            ),
        ]:
            with self.subTest(before=before, extra=extra), self.insert_before(
                before, extra
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    verify_abort(self.run, "scan", self.reason)
        snapshot = self.run / "observations.json"
        original = json.loads(snapshot.read_text())
        prefix = primary.split(b"cpp t split_request scanner 1")[0]
        snapshot.write_text(
            json.dumps(
                dict(
                    original,
                    records=len(prefix.splitlines()),
                    journal_bytes=len(prefix),
                )
            )
        )
        with self.assertRaisesRegex(ValueError, "wrong disconnected gate"):
            verify_abort(self.run, "scan", self.reason)
        snapshot.write_text(json.dumps(original))
        self.events.write_text("")
        with self.assertRaisesRegex(ValueError, "normalized trace"):
            verify_abort(self.run, "scan", self.reason)

    def test_request_role_and_execution_evidence_must_match(self):
        self.capture()
        self.reject_edits(
            [
                (" 2 0 1\n", " 2 1 0\n", "request role"),
                (" 1 1 0\n", " 1 0 1\n", "request role"),
                (" 0 0 1 0\n", " 0 0 2 0\n", "invalid initial build"),
                ("0 true 0\n", "0 true 1\n", "EOS payload"),
                ("end probe", "waiting 7\ncpp t end probe", "waiting outside"),
            ]
        )
        trace = verify_run(self.run)
        with self.assertRaisesRegex(ValueError, "after drain"):
            trace.consume("cpp t waiting 5")
        plan = self.dumps / "fragment-0003.txt"
        plan.write_text(plan.read_text().replace("probe.parquet", "probe.parquet.copy"))
        self.replay(rc=1, reason="unrelated probe plan")

    def test_abort_decision_closes_only_the_decided_fragment(self):
        self.start(abort_gate="scan", allow_faults=True)
        self.fail_scan()
        raw = self.raw.read_text()
        # The fixture decides RX first. A TX batch may still be in flight.
        batch = "cpp t generated 6 72 1"
        with self.insert_before(f"rust t decision {Q} {TX}", batch):
            verify_abort(self.run, "scan", self.reason)
        for marker, extra, reason in [
            (f"rust t sending {Q} {TX}", batch, "sender decision"),
            ("cpp t drain", batch, "sender decision"),
            (f"rust t sending {Q} {RX}", "cpp t waiting 5", "waiting outside"),
            ("cpp t drain", "cpp t end root", "unexpected end"),
            ("cpp t drain", "cpp t pulled 5 72", "receiver end or decision"),
        ]:
            with self.subTest(marker=marker, extra=extra), self.insert_before(
                marker, extra
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    verify_abort(self.run, "scan", self.reason)
        self.move_record(f"cancel {Q}", "cpp t drain")
        with self.assertRaisesRegex(ValueError, "outside cleanup"):
            verify_abort(self.run, "scan", self.reason)
        self.raw.write_text(raw)
        self.move_record("cpp t drain", f"rust t decision {Q} {TX}")
        with self.assertRaisesRegex(ValueError, "incomplete drain"):
            verify_abort(self.run, "scan", self.reason)

    def test_reject_pending_before_cancellation_but_allow_a_delayed_reply(self):
        self.start(abort_gate="build", allow_faults=True)
        self.fail_build()
        raw = self.raw.read_text()
        for phase in ("outcome 2", f"reply {Q} {TX}"):
            self.move_record(phase, " 3 0 1 single")
        verify_abort(self.run, "build", self.reason)
        self.move_record(f"rejected {TX}", "outcome 2")
        with self.assertRaisesRegex(ValueError, "before deployment rejection"):
            verify_abort(self.run, "build", self.reason)
        self.raw.write_text(raw)
        self.move_record("outcome 2", f"rejected {TX}")
        with self.assertRaisesRegex(ValueError, "wrong rejection outcome"):
            verify_abort(self.run, "build", self.reason)

    def test_failed_scan_cannot_record_a_successful_join(self):
        self.start(abort_gate="scan", allow_faults=True)
        self.fail_scan()
        extra = f"cpp t end root\nrust t joined {RX}"
        with self.insert_before("rust t decision", extra):
            with self.assertRaisesRegex(ValueError, "unexpected join"):
                verify_abort(self.run, "scan", self.reason)

    def test_peer_cancellation_only_for_legacy_receiver(self):
        self.start(abort_gate="scan", allow_faults=True)
        self.fail_scan()
        raw = self.raw.read_text()
        for members in ({RX}, {TX}, {RX, TX}):
            with self.subTest(members=members):
                self.raw.write_text(raw)
                self.peer_cancellation(members)
                with self.assertRaisesRegex(ValueError, "wrong final status"):
                    verify_abort(self.run, "scan", self.reason)
                manifest = self.run / "manifest.json"
                snapshot = self.run / "observations.json"
                saved = snapshot.read_bytes()
                snapshot.unlink()
                manifest.write_text(
                    json.dumps(
                        {k: v for k, v in self.manifest.items() if k != "abort_gate"}
                    )
                )
                if TX in members:
                    with self.assertRaisesRegex(ValueError, "wrong final status"):
                        verify_abort(self.run, "scan", self.reason, legacy=True)
                else:
                    verify_abort(self.run, "scan", self.reason, legacy=True)
                snapshot.write_bytes(saved)
                self.start()

    def test_build_receiver_must_keep_original_failure(self):
        self.start(abort_gate="build", allow_faults=True)
        self.fail_build()
        self.peer_cancellation({RX})
        with self.assertRaisesRegex(ValueError, "wrong final status"):
            verify_abort(self.run, "build", self.reason)

    def test_decide_before_drain_or_probe_finish_even_if_delivery_is_late(self):
        self.capture()
        raw = self.raw.read_text()
        events = self.events.read_bytes()
        for member, reason in (
            (TX, "incomplete drain"),
            (str(UUID(int=5)), "finish idle"),
        ):
            lines = raw.splitlines(keepends=True)
            phases = [
                r
                for r in lines
                if member in r
                and r.split()[2]
                in ("decision", "sending", "sent", "response", "settled")
            ]
            for delayed in (phases[1:], phases):
                rest = [r for r in lines if r not in delayed]
                before = next(
                    i
                    for i, r in enumerate(rest)
                    if " fetch " in r and (Q in r) == (member == TX)
                )
                journal = "".join(rest[:before] + delayed + rest[before:]).encode()
                if member == TX and delayed != phases:
                    # A late physical send also moves the normalized report.
                    self.raw.write_bytes(journal[: self.offset])
                    self.finish()
                self.raw.write_bytes(journal)
                if delayed == phases:
                    self.replay(rc=1, reason=reason)
                else:
                    self.replay("--require-fe-ack")
            self.events.write_bytes(events)

    def test_only_scan_ranges_identify_the_actual_files(self):
        self.capture()
        for num, name, reason in [
            (2, "rows1.parquet", "wrong fixture"),
            (3, "probe.parquet", "unrelated probe plan"),
        ]:
            path = self.dumps / f"fragment-{num:04}.txt"
            text = path.read_text()
            self.assertEqual(text.count(name), 2)
            # Keep the correct FILES property alongside the changed scan range.
            for forged in (
                text.replace(name, name + ".copy", 1),
                text + self.scan_range("other.parquet"),
                text.replace("path: ", "unknown: ", 1),
            ):
                with self.subTest(name=name, forged=forged):
                    path.write_text(forged)
                    self.replay(rc=1)
            path.write_text(text.replace(name, name + ".copy", 1))
            self.replay(rc=1, reason=reason)
            path.write_text(text.replace('path: "file:/', 'path: "file:///'))
            self.replay()
            path.write_text(text)

    def test_scan_coverage_belongs_to_the_file_node(self):
        self.capture()
        for num, name in ((2, "rows0.parquet"), (3, "probe.parquet")):
            path = self.dumps / f"fragment-{num:04}.txt"
            text = path.read_text()
            whole = self.scan_range(name)
            split = self.scan_range(name, 40, -1) + self.scan_range(name, 0, 40)
            # Empty placeholders and zero-byte slices cannot contribute coverage.
            placeholder = "    TScanRangeParams {\n      empty: Some(true,),\n      has_more: None,\n    },\n"
            valid = text.replace(whole, split + self.scan_range(name, 0, 0))
            path.write_text(valid.replace("  0: [\n", "  0: [\n" + placeholder))
            self.replay()
            for old, new in [
                ("empty: None", "empty: Some(true,)"),
                ("has_more: None", "has_more: Some(true,)"),
                ("node_id: 0", "node_id: 9"),
                ("  0: [", "  7: ["),
                ("TPlanNodeType(17", "TPlanNodeType(5"),
                ("scan_range: TScanRange", "ignored: TScanRange"),
                ("broker_scan_range: Some", "ignored: Some"),
                ("ranges: [", "ignored: ["),
                ("Some({},)", "Some({0: []},)"),
                (whole, self.scan_range(name, 0, 0)),
                (whole, self.scan_range(name, 0, 95)),
                (whole, self.scan_range(name, 10, -1)),
                (whole, split.replace("size: 40,", "size: 41,")),
                (whole, split.replace("size: 40,", "size: 39,")),
                (whole, split.replace("Some(100,)", "Some(120,)", 1)),
            ]:
                with self.subTest(name=name, change=new):
                    self.assertIn(old, text)
                    path.write_text(text.replace(old, new, 1))
                    self.replay(rc=1)
            path.write_text(text)

    def test_planning_can_precede_admission_but_open_must_have_a_permit(self):
        self.capture()
        raw = self.raw.read_text()
        probe = " 0 0 1 0\n"
        self.assertIn(probe, raw)
        self.raw.write_text(raw.replace(probe, " 0 0 0 0\n"))
        self.replay("--require-fe-ack")
        self.raw.write_text(raw)
        self.reject_edits(
            [
                ("open probe 7 1", "open probe 7 0", "one active logical query"),
                (" 0 0 1 1\n", " 0 8 1 1\n", "invalid initial build"),
                (" 0 0 1 1\n", " 2 0 1 1\n", "invalid initial build"),
                (probe, " 0 1 1 0\n", "invalid initial build"),
            ]
        )

    def test_build_gate_checks_even_the_rejected_deployment(self):
        self.start(abort_gate="build", allow_faults=True)
        self.fail_build()
        raw = self.raw.read_text()
        for route in ("0 127.0.0.1:1234", "1 127.0.0.1:5678"):
            bad = raw.replace("single 1 127.0.0.1:1234", "single " + route, 1)
            self.assertNotEqual(bad, raw)
            self.raw.write_text(bad)
            with self.assertRaisesRegex(ValueError, "deployment routes"):
                verify_abort(self.run, "build", self.reason)

    def test_modern_disconnect_cannot_infer_fault_permission(self):
        self.start(abort_gate="scan", allow_faults=True, hold_root_eos=False)
        self.fail_scan()
        del self.manifest["abort_gate"]
        for authorized in (True, False):
            self.start(allow_faults=authorized)
            with self.assertRaisesRegex(ValueError, "configured abort gate"):
                verify_abort(self.run, "scan", self.reason)
        self.manifest.pop("hold_root_eos")
        self.start()
        with self.assertRaisesRegex(ValueError, "configured abort gate"):
            verify_abort(self.run, "scan", self.reason)

    def test_empty_events_cannot_downgrade_a_failure_to_blocked(self):
        self.capture()
        self.events.write_text("")
        for status, rc in (
            ("FAIL", 1),
            ("WATCHDOG_TIMEOUT", 1),
            ("PASS", 1),
            ("BLOCKED", 3),
        ):
            self.set_verdict(status)
            self.replay(rc=rc)
