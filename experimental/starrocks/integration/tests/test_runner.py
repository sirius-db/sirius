from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from experimental.starrocks.integration.acceptance import Blocked, KnownGap
from experimental.starrocks.integration.cluster import Cluster, QueryError
from experimental.starrocks.integration.evidence import Trace
from experimental.starrocks.integration.tests.local_fixture import LocalFixture, RX, TX
from experimental.starrocks.integration.harness import (
    CASES_DIR,
    LOCAL_OBSERVER,
    abort_boundary,
    options,
    prepare,
    probe_reuse,
    verify_closed_run,
    sequential,
)


class BoundaryTests(LocalFixture, unittest.TestCase):
    def cluster(self):
        return Mock(run=self.run, nodes={1: Mock(pid=os.getpid())})

    def failed_scan(self):
        self.start(abort_gate="scan", allow_faults=True)
        self.fail_scan()

    def assert_scan_abort_blocks_probe(self, reason):
        cluster = self.cluster()
        with self.assertRaisesRegex(ValueError, reason):
            probe_reuse(cluster, 1, abort_gate="scan", reason=self.reason)
        cluster.query.assert_not_called()

    def test_scan_abort_with_result_cannot_start_reuse(self):
        result = self.statement / "result.xml"
        success = result.read_bytes()
        self.failed_scan()
        result.write_bytes(success)
        self.assert_scan_abort_blocks_probe("unexpected result")

    def test_missing_sender_completion_prevents_reuse(self):
        self.capture()
        data = self.raw.read_bytes()[: self.offset].replace(
            b"cpp t sender_done 6\n", b""
        )
        self.raw.write_bytes(data)
        self.events.write_text(
            "".join(
                line
                for line in self.events.read_text().splitlines(keepends=True)
                if " sender_done " not in line
            )
        )
        cluster = self.cluster()
        with self.assertRaisesRegex(AssertionError, "sender not live"):
            probe_reuse(cluster, 1)
        cluster.query.assert_not_called()

    def test_foreign_primary_result_prevents_reuse(self):
        self.capture()
        self.raw.write_bytes(self.raw.read_bytes()[: self.offset])
        path = self.statement / "result.xml"
        path.write_text(path.read_text().replace(self.run.name, "foreign-run"))
        for observed in (True, False):
            cluster = self.cluster()
            with self.assertRaisesRegex(ValueError, "different statement"):
                probe_reuse(cluster, 2, observed=observed)
            cluster.query.assert_not_called()

    def test_non_lf_abort_cleanup_blocks_probe(self):
        self.failed_scan()
        primary = self.raw.read_bytes()[: self.offset]
        self.raw.write_bytes(
            primary.replace(b"\nrust t sending", b"\rrust t sending", 1)
        )
        self.assert_scan_abort_blocks_probe("native record separator")

    def prepare_probe(self):
        self.capture()
        primary, probe = self.journal_parts()
        self.raw.write_bytes(primary)
        (self.run / "data").mkdir()
        return probe

    def assert_probe_rejected(self, records, reason):
        def probe(sql, timeout):
            with self.raw.open("ab") as log:
                log.write(records)
            return [("9",), ("9",), ("8",)]

        cluster = self.cluster()
        cluster.query.side_effect = probe
        with self.assertRaisesRegex(ValueError, reason):
            probe_reuse(cluster, 2)
        cluster.query.assert_called_once()
        self.assertEqual(
            json.loads((self.run / "reuse.json").read_text())["status"], "FAIL"
        )

    def test_non_lf_probe_cannot_publish_pass(self):
        tail = self.prepare_probe()
        self.assert_probe_rejected(
            tail.replace(b"\ncpp t end probe", b"\rcpp t end probe"),
            "native record separator",
        )

    def test_foreign_probe_result_cannot_publish_pass(self):
        tail = self.prepare_probe()
        path = self.run / "queries/probe/result.xml"
        path.write_text(path.read_text().replace(self.run.name, "foreign-run"))
        self.assert_probe_rejected(tail, "different statement")

    def test_wrong_client_error_prevents_reuse_even_with_valid_native_cleanup(self):
        self.failed_scan()
        self.raw.write_bytes(self.raw.read_bytes()[: self.offset])
        for reason in (
            None,
            "mysql exited 1: lost connection",
            self.reason.replace("Parquet", "build"),
        ):
            cluster = self.cluster()
            with self.assertRaisesRegex(ValueError, "wrong SQL failure"):
                probe_reuse(cluster, 1, abort_gate="scan", reason=reason)
            cluster.query.assert_not_called()
        (self.statement / "stderr.log").write_text("lost connection")
        with self.assertRaisesRegex(ValueError, "wrong SQL failure"):
            probe_reuse(cluster, 1, abort_gate="scan", reason=self.reason)
        cluster.query.assert_not_called()

    def test_matching_client_error_on_setup_line_prevents_reuse(self):
        self.failed_scan()
        self.raw.write_bytes(self.raw.read_bytes()[: self.offset])
        reason = self.reason.replace("(HY000):", "(HY000) at line 1:")
        (self.statement / "stderr.log").write_text(
            reason.removeprefix("mysql exited 1: ")
        )
        cluster = self.cluster()
        with self.assertRaisesRegex(ValueError, "wrong SQL failure"):
            probe_reuse(cluster, 1, abort_gate="scan", reason=reason)
        cluster.query.assert_not_called()

    def test_receiver_peer_cancellation_prevents_reuse(self):
        self.failed_scan()
        offset = self.peer_cancellation({RX})
        self.raw.write_bytes(self.raw.read_bytes()[:offset])
        self.assert_scan_abort_blocks_probe("wrong final status")

    def test_missing_metadata_cannot_enable_a_legacy_disconnect(self):
        self.failed_scan()
        del self.manifest["abort_gate"]
        self.start(allow_faults=False)
        (self.run / "observations.json").unlink()
        self.assert_scan_abort_blocks_probe("configured abort gate")

    def test_disconnect_waits_for_retirement_and_every_report(self):
        self.failed_scan()
        records = self.raw.read_bytes()[: self.offset].splitlines(keepends=True)
        settled = next(r for r in records if b" settled " in r and TX.encode() in r)
        records.remove(settled)
        retire = records.pop()
        self.raw.write_bytes(b"".join(records))
        remaining = iter([retire, settled[:-1], b"\n"])

        def advance(_):
            with self.raw.open("ab") as out:
                out.write(next(remaining))

        with patch("time.sleep", side_effect=advance) as wait:
            trace, boundary = abort_boundary(
                self.cluster(), self.manifest, "scan", 1, reason=self.reason
            )
        self.assertEqual(trace.settled, {RX, TX})
        self.assertEqual(wait.call_count, 3)
        self.assertEqual(boundary, self.offset)
        (self.run / "observer.failed").touch()
        with self.assertRaisesRegex(AssertionError, "lost native observation"):
            abort_boundary(self.cluster(), self.manifest, "scan", 1, reason=self.reason)

    def test_disconnect_waits_for_auxiliary_reply_after_retirement(self):
        prefix, rejection, delivery, cleanup = self.auxiliary_records()
        self.append(prefix + rejection + cleanup)
        self.failed_scan()
        self.raw.write_bytes(self.raw.read_bytes()[: self.offset])
        with patch("time.sleep", side_effect=lambda _: self.append(delivery)) as wait:
            trace, offset = abort_boundary(
                self.cluster(), self.manifest, "scan", 1, reason=self.reason
            )
        wait.assert_called_once()
        self.assertTrue(trace.auxiliary_complete())
        self.assertEqual(offset, self.offset + len(delivery))

    def test_duplicate_settlement_cannot_start_probe(self):
        self.failed_scan()
        raw = self.raw.read_bytes()[: self.offset]
        rx, tx = [r for r in raw.splitlines() if b" settled " in r]
        self.raw.write_bytes(raw.replace(tx, rx))
        self.assert_scan_abort_blocks_probe("unmatched report completion")

    def test_production_after_terminal_decision_blocks_reuse(self):
        self.failed_scan()
        raw = self.raw.read_bytes()[: self.offset]
        self.raw.write_bytes(
            raw.replace(b"cpp t drain", b"cpp t generated 6 15 1\ncpp t drain")
        )
        self.assert_scan_abort_blocks_probe("sender decision")

    def test_reuse_does_not_skip_a_late_primary_write(self):
        self.capture()
        self.raw.write_bytes(
            self.raw.read_bytes()[: self.offset] + b"rust t sent late\n"
        )
        cluster = self.cluster()
        with self.assertRaisesRegex(ValueError, "after observer exit"):
            probe_reuse(cluster, 1)
        cluster.query.assert_not_called()

    def test_late_write_at_probe_eof_or_shutdown_cannot_publish_pass(self):
        self.capture()
        head, tail = self.journal_parts()
        late = next(r for r in head.splitlines(keepends=True) if b" settled " in r)
        for when in ("eof", "shutdown"):
            with self.subTest(when=when):
                self.raw.write_bytes(head)
                data = self.run / "data"
                data.mkdir(exist_ok=True)
                (data / "probe.parquet").unlink(missing_ok=True)
                cluster = self.cluster()

                def probe(sql, timeout):
                    self.append(tail.decode())
                    # First check follows the SQL response, second follows EOF.
                    cluster.check_alive.side_effect = (
                        [None, None] if when == "shutdown" else late_at_eof
                    )
                    return [("9",), ("9",), ("8",)]

                def late_at_eof():
                    if cluster.check_alive.call_count == 3:
                        self.append(late.decode())

                cluster.query.side_effect = probe
                with self.assertRaisesRegex(ValueError, "primary event"):
                    probe_reuse(cluster, 2)
                    self.assertEqual(when, "shutdown")
                    self.append(late.decode())
                    verify_closed_run(self.run)
                self.assertEqual(
                    json.loads((self.run / "reuse.json").read_text())["status"], "FAIL"
                )

    def test_unrelated_probe_settlement_cannot_mark_reuse_passed(self):
        tail = self.prepare_probe()
        late = next(
            r
            for r in self.raw.read_bytes().splitlines(keepends=True)
            if b" settled " in r
        )
        self.assert_probe_rejected(late + tail, "primary event")


class RunnerTests(unittest.TestCase):
    def test_unsafe_options_refused_before_start(self):
        for args in (
            "peer-failure",
            "cancel",
            "fragment-failure",
            "concurrent --limits 2 1",
            "admission-cross-order --limits 1 2",
            "downstream-first --limits 2",
            "planning-overlap --limits 1",
            "tpch-concurrent --limits 2 1",
            "streaming-cross-cn --cn-count 1",
            "deadline --deadline 2 --watchdog 2",
            "streaming-cross-cn --local-gather",
            "planning-overlap --scan-bytes 32",
            "streaming-local --local-gather --scan-bytes 0",
            "downstream-first --local-gather --hold-root-eos",
            f"downstream-first --observer {LOCAL_OBSERVER}",
            f"streaming-local --local-gather --observer {LOCAL_OBSERVER} --abort-gate build",
        ):
            with self.subTest(args=args), redirect_stderr(
                io.StringIO()
            ), self.assertRaises(SystemExit):
                options(["acceptance", "--case", *args.split()])

    def test_local_observer_does_not_arm_other_runs(self):
        args = options(
            [
                "acceptance",
                "--case",
                "downstream-first",
                "--local-gather",
                "--scan-bytes",
                "131072",
                "--observer",
                str(LOCAL_OBSERVER),
                "--hold-root-eos",
            ]
        )
        self.assertEqual(args.limits, [1])
        inherited = {
            "SIRIUS_LOCAL_OBSERVER": "other",
            "SIRIUS_HOLD_ROOT_EOS": "1",
            "SIRIUS_TEST_FETCH_DELAY_MS": "9999",
        }
        for local, observed in [(False, False), (True, False), (True, True)]:
            with self.subTest(
                local=local, observed=observed
            ), tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, inherited):
                run = Path(tmp)
                cluster = Cluster(
                    run,
                    "fe",
                    "cn",
                    "mysql",
                    24000,
                    args.limits,
                    30,
                    local_gather=local,
                    scan_bytes=args.scan_bytes if local else None,
                    observe_local=observed,
                    hold_root_eos=observed,
                )
                with patch.object(cluster, "_start") as start:
                    cluster.start_cn(1)
                _, home, env = start.call_args.args
                self.assertNotIn("SIRIUS_TEST_FETCH_DELAY_MS", env)
                self.assertEqual(
                    env.get("SIRIUS_LOCAL_OBSERVER"), tmp if observed else None
                )
                self.assertEqual(
                    env.get("SIRIUS_HOLD_ROOT_EOS"), "1" if observed else None
                )
                config = (home / "sirius.yaml").read_text()
                self.assertIn("max_concurrent_queries: 1", config)
                self.assertEqual("scan_task_batch_size: 131072" in config, local)
                self.assertEqual("memory_capacity: 2Gi" in config, local)
                self.assertEqual("memory_capacity: 4Gi" in config, local)
                self.assertEqual("num_threads: 4" in config, local)

    def test_representative_queries_match_repository_sql(self):
        items = json.loads((CASES_DIR / "tpch.json").read_text())["queries"]
        self.assertEqual(
            [(q["name"], q["order"]) for q in items],
            [("q06", []), ("q12", [0]), ("q09", [0, 1])],
        )
        source_dir = CASES_DIR.parents[3] / "test/performance/tpch_queries"
        for q in items:
            sql = q["sql"]
            for table in q["tables"]:
                ref = "(SELECT * FROM {" + table + "}) AS " + table
                self.assertIn(ref, sql)
                sql = sql.replace(ref, table)
            source = source_dir / f"q{int(q['name'][1:])}.sql"
            self.assertEqual(sql.split(), source.read_text().split())

    def test_missing_input_blocks_before_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = options(["acceptance", "--case", "tpch", "--data", tmp])
            with self.assertRaisesRegex(Blocked, "lineitem.parquet"):
                prepare(args, Path(tmp))

    def test_sequential_gap_does_not_hide_an_unexpected_failure(self):
        args = options(["acceptance", "--case", "tpch"])
        queries = {name: ("SELECT 1", [(1,)], []) for name in ("q06", "q12", "q09")}
        gap = QueryError(
            "ERROR 1064 (HY000) at line 2: unsupported plan node TPlanNodeType(9) "
            "at node 1: exchange node has no bound input stream;"
        )
        for second, error, statuses in (
            ([("1",)], KnownGap, ["XFAIL", "PASS", "PASS"]),
            ([("2",)], AssertionError, ["XFAIL", "FAIL", "NOT_RUN"]),
            (
                QueryError("descriptor table cache miss"),
                QueryError,
                ["XFAIL", "FAIL", "NOT_RUN"],
            ),
        ):
            cluster = Mock()
            cluster.query.side_effect = [gap, second, [("1",)]]
            result = {}
            with self.assertRaises(error):
                sequential(cluster, args, queries, result)
            self.assertEqual(
                [q["status"] for q in result["queries"].values()], statuses
            )

    def test_concurrent_pair_uses_only_q6_and_q12(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "experimental.starrocks.integration.harness.sql_pair",
            return_value=("SELECT 1", [(1,)]),
        ) as pair:
            args = options(["acceptance", "--case", "tpch-concurrent", "--data", tmp])
            queries = prepare(args, Path(tmp))
            self.assertEqual(list(queries), ["A", "B"])
            self.assertEqual(pair.call_count, 2)
            a, b = (call.args[1] for call in pair.call_args_list)
            self.assertEqual(a["lineitem"], b["lineitem"])
            self.assertEqual(set(b), {"orders", "lineitem"})
            self.assertEqual(list(queries["B"][2]), [0])

    def test_streaming_scan_is_not_an_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = options(["acceptance", "--case", "streaming-cross-cn"])
            sql, rows, *_ = prepare(args, Path(tmp))["A"]
            self.assertEqual(args.cn_count, 2)
            self.assertGreater(len(rows), 8192)
            self.assertGreater(len(list((Path(tmp) / "data").glob("*.parquet"))), 1)
            self.assertNotRegex(
                sql.lower(), r"sum\(|group by|order by|limit|single_node"
            )

    def test_real_duckdb_fixture_and_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            sql, rows = prepare(options(["smoke"]), run)["smoke"]
            self.assertIn((run / "data/rows.parquet").as_uri(), sql)
            self.assertEqual(rows.count((1, "a", 10)), 2)
            self.assertIn((2, None, 3), rows)
            self.assertIn((3, "NULL", 4), rows)
            self.assertIn((4, "", 5), rows)
            self.assertEqual(len(rows), 5)

    def test_cross_order_sql_uses_distinct_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = options(["acceptance", "--case", "admission-cross-order"])
            self.assertEqual(args.limits, [1, 1])
            queries = prepare(args, Path(tmp))
            self.assertNotEqual(queries["A"][1], queries["B"][1])
            self.assertIn(("other", 7), queries["A"][1])
            self.assertTrue(queries["C"][1])

    def test_retries_cannot_be_combined_as_one_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.log"
            for second in ("2 A id2 running", "2 B id1 running"):
                trace = Trace()
                path.write_text("1 A id1 running\n2 ")
                trace.read(path)
                with path.open("a") as log:
                    log.write(second[2:] + "\n")
                with self.assertRaises(AssertionError):
                    trace.read(path)
            path.write_text("1 A id1 running\n1 A id1 failed")
            with self.assertRaises(AssertionError):
                Trace().read(path, final=True)

    def test_missing_cluster_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experimental.starrocks.integration.harness",
                    "smoke",
                    "--fe",
                    tmp,
                    "--runs",
                    tmp,
                ],
                capture_output=True,
                timeout=15,
            )
            self.assertEqual(result.returncode, 3, result.stderr)
            report = next(Path(tmp).glob("*/results.json"))
            self.assertEqual(json.loads(report.read_text())["status"], "BLOCKED")

    def test_signal_during_startup_reaps_service(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signum=signum), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for name in ("bin", "conf"):
                    (root / name).mkdir()
                (root / "conf/fe.conf").touch()
                for name in ("bin/start_fe.sh", "cn", "mysql"):
                    cmd = root / name
                    cmd.write_bytes(
                        Path(__file__).with_name("fake_service.py").read_bytes()
                    )
                    cmd.chmod(0o700)
                env = dict(os.environ, PATH=tmp + ":" + os.environ["PATH"], HANG_FE="1")
                with subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "experimental.starrocks.integration.harness",
                        "smoke",
                        "--fe",
                        tmp,
                        "--cn",
                        str(root / "cn"),
                        "--runs",
                        tmp,
                        "--base-port",
                        "25000",
                        "--startup",
                        "4",
                    ],
                    env=env,
                    stdout=subprocess.PIPE,
                ) as runner:
                    end = time.monotonic() + 10
                    while time.monotonic() < end:
                        pid = next(root.glob("*/fe/service.pid"), None)
                        if pid and pid.read_text():
                            break
                        self.assertIsNone(runner.poll())
                        time.sleep(0.02)
                    else:
                        self.fail("runner did not start FE")
                    runner.send_signal(signum)
                    self.assertEqual(runner.wait(timeout=10), 1)
                    self.assertFalse(Path(f"/proc/{int(pid.read_text())}").exists())
