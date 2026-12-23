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
from experimental.starrocks.integration.cluster import QueryError
from experimental.starrocks.integration.evidence import Trace
from experimental.starrocks.integration.harness import (
    CASES_DIR,
    options,
    prepare,
    sequential,
)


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
        ):
            with self.subTest(args=args), redirect_stderr(
                io.StringIO()
            ), self.assertRaises(SystemExit):
                options(["acceptance", "--case", *args.split()])

    def test_representative_queries_match_repository_sql(self):
        items = json.loads((CASES_DIR / "tpch.json").read_text())["queries"]
        self.assertEqual(
            [(q["name"], q["order"]) for q in items],
            [("q06", []), ("q12", [0]), ("q09", [0, 1])],
        )
        orig = CASES_DIR.parents[3] / "test/performance/tpch_queries/orig"
        for q in items:
            sql = q["sql"]
            for table in q["tables"]:
                ref = "(SELECT * FROM {" + table + "})"
                self.assertIn(ref, sql)
                sql = sql.replace(ref, table)
            if q["name"] == "q06":
                sql = sql.replace("lineitem AS l", "lineitem")
            source = orig / f"q{int(q['name'][1:])}.sql"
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
