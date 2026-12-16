#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Exercise both release runners on a GPU, keeping the full suite's logs intact."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CTE = "test/sql/gpu/cte.test"
MISSING = "[no_such_tag]"
INVALID = "[gpu,missing]"  # Catch rejects a comma inside a tag.


class RunnerSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.logs = Path(tmp.name)
        self.shards = ["--steps", "shards", "--shards", "2", "--log-dir", self.logs]
        self.random_order = [*self.shards, "--", "[path_utils]", "--order", "rand"]

    def run_runner(self, runner, *args, status):
        env = os.environ.copy()
        if runner == "unit":
            # Only path_utils or no cases. As in other child processes, defer database
            # startup until a test needs a shared environment.
            env["SIRIUS_TEST_CHILD_PROCESS"] = "1"
        done = subprocess.run(
            [sys.executable, ROOT / f"scripts/run_{runner}_tests.py", *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        output = done.stdout + done.stderr
        self.assertEqual(done.returncode, status, output)
        if "junit" in args:
            self.assertEqual(ET.fromstring(done.stdout).tag, "testsuites")
        if "xml" in args:
            self.assertEqual(ET.fromstring(done.stdout).tag, "Catch")
        return output

    def test_successful_machine_reports_exclude_progress(self):
        for reporter in ("junit", "xml"):
            with self.subTest(reporter=reporter):
                self.run_runner("sql", "--", "-r", reporter, CTE, status=0)

    def test_empty_shards_with_only_the_automake_reporter(self):
        keep = self.logs / "shard-0/keep"
        keep.parent.mkdir()
        keep.write_text("keep")
        output = self.run_runner(
            "unit",
            *self.shards,
            "--failure-summary",
            self.logs / "summary.md",
            "--",
            MISSING,
            status=1,
        )
        self.assertIn("No shard ran a test", output)
        self.assertEqual(keep.read_text(), "keep")

    def test_invalid_shard_options_never_run_tests(self):
        for options, reason in [
            (["--durations", "yes", "--name"], "Expected argument following --name"),
            (
                ["--name", "--rng-seed", "time", MISSING],
                "Expected argument following --name",
            ),
            (["--rng-seed", MISSING], "Could not parse"),
            (["--rng-seed", "12", "--rng-seed", "time"], "Unrecognised token"),
        ]:
            with self.subTest(options=options):
                output = self.run_runner("unit", *self.random_order, *options, status=1)
                self.assertIn(reason, output)
                self.assertNotIn("Running:", output)

    def test_missing_option_value_cannot_consume_a_step_filter(self):
        output = self.run_runner(
            "unit",
            "--steps",
            "context",
            "--log-dir",
            self.logs,
            "--",
            "--list-tests",
            "--order",
            "decl",
            "-d",
            "no",
            "--name",
            status=1,
        )
        self.assertIn("Expected argument following --name", output)

    def test_shards_share_one_seed_and_run_each_case_once(self):
        reference = None
        order = ["--order", "rand"]
        for options, expected in [
            ([*order, "--rng-seed", "010"], "8"),
            ([*order, "-d", "", "no", "--rng-seed:5"], "5"),
            ([*order, "--rng-seed=0x10"], "16"),
            ([*order, "--rng-seed=time"], None),
            ([*order, "--rng-seed", "random-device"], None),
            (order, None),
            (["--order", "", "rand"], None),
            ([*order, "--rng-seed", "", "random-device"], None),
        ]:
            with self.subTest(options=options):
                output = self.run_runner(
                    "unit", *self.shards, "--", "[path_utils]", *options, status=0
                )
                seeds = re.findall(r"Randomness seeded to: (\d+)", output)
                self.assertEqual(len(seeds), 2, output)
                if expected is None:
                    self.assertIn(f"Random order: --rng-seed {seeds[0]}", output)
                self.assertEqual(seeds, [expected or seeds[0]] * 2, output)
                cases = re.findall(r"Running: (.+)", output)
                self.assertTrue(cases, output)
                self.assertEqual(len(set(cases)), len(cases), output)
                if reference is None:
                    reference = cases
                self.assertCountEqual(reference, cases)

    def test_unmatched_selectors(self):
        for args in [
            [CTE + ",test/sql/gpu/no_such_file.test"],
            ["--warn", "NoAssertions", MISSING],
            ["-w", "NoAssertions", CTE + "," + MISSING],
            ["--warn", "NoAssertions", "-r", "junit", MISSING],
        ]:
            with self.subTest(args=args):
                output = self.run_runner("sql", "--", *args, status=2)
                self.assertIn("Sirius SQL selection error: no tests matched", output)

    def test_invalid_filters(self):
        for args in [
            [INVALID],
            ["-r", "compact", INVALID],
            ["--out", self.logs / "report.txt", INVALID],
            ["-r", "compact", CTE + "," + INVALID],
        ]:
            with self.subTest(args=args):
                output = self.run_runner("sql", "--", *args, status=2)
                self.assertIn("Sirius SQL selection error: invalid filter", output)

    def test_overlapping_sql_runs_keep_separate_databases(self):
        # Give the real wrapper just two files to discover in its own tree.
        runner = self.logs / "scripts/run_sql_tests.py"
        runner.parent.mkdir()
        shutil.copy(ROOT / "scripts/run_sql_tests.py", runner)
        tests = self.logs / "test/sql/gpu"
        tests.mkdir(parents=True)
        for name in ("first", "second"):
            (tests / f"{name}.test").write_text(
                "statement ok\nATTACH '{TEST_DIR}/probe.duckdb' AS probe;\n\n"
                "statement ok\nCREATE TABLE probe.t AS SELECT 42 v;\n\n"
                "query I\nSELECT v FROM probe.t;\n----\n42\n"
            )
        build = ROOT / "sirius-duckdb/build/release"
        cmd = [sys.executable, runner, "--build-dir", build, "--jobs", "2"]
        config = self.logs / "config.json"
        config.write_text('{"run_id":"shared"}')

        def run(env):
            return subprocess.run(cmd, env=env, capture_output=True, timeout=30)

        for run_id, configured in [
            (None, False),
            (None, True),
            ("", True),
            ("auto", True),
            ("shared", True),
        ]:
            with self.subTest(run_id=run_id, configured=configured):
                # Preserve the four databases so reuse fails even if one run
                # finishes before the other opens its files.
                root = self.logs / f"runs-{run_id}-{configured}"
                root.mkdir()
                env = dict(
                    os.environ,
                    PYTHONPATH=str(ROOT / "scripts"),
                    CUDA_VISIBLE_DEVICES="",
                    DUCKDB_TEST_TEMP_DIR_ROOT=str(root),
                    DUCKDB_TEST_TEMP_DIR_DESTROY="never",
                    DUCKDB_TEST_DATABASE_DESTROY="off",
                )
                if configured:
                    env["DUCKDB_TEST_CONFIG"] = str(config)
                else:
                    env.pop("DUCKDB_TEST_CONFIG", None)
                if run_id is None:
                    env.pop("DUCKDB_TEST_RUN_ID", None)
                else:
                    env["DUCKDB_TEST_RUN_ID"] = run_id
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for done in pool.map(run, [env, env]):
                        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                ids = {p.parent.parent.name for p in root.glob("*/*/probe.duckdb")}
                self.assertEqual(len(ids), 4, ids)
                if run_id == "shared":
                    self.assertTrue(all(i.startswith("shared-") for i in ids), ids)

    def test_skipped_file_fails_with_a_compact_reporter(self):
        case = "test/sql/gpu/skip.test"
        path = self.logs / case
        path.parent.mkdir(parents=True)
        path.write_text("require-env SIRIUS_TEST_GPU 0\n")
        output = self.run_runner(
            "sql", "--", "--test-dir", self.logs, "-r", "compact", case, status=1
        )
        self.assertIn("Skipped tests for the following reasons", output)

    def test_file_without_an_assertion_fails(self):
        case = "test/sql/gpu/no_assertion.test"
        path = self.logs / case
        path.parent.mkdir(parents=True)
        path.write_text("skipif duckdb\nquery I\nSELECT 1\n----\n1\n")
        output = self.run_runner("sql", "--", "--test-dir", self.logs, case, status=1)
        self.assertIn(f"Sirius SQL test error: no assertions in {case}", output)

    def test_partly_skipped_file_fails(self):
        case = "test/sql/gpu/partial_skip.test"
        path = self.logs / case
        path.parent.mkdir(parents=True)
        # The error stops the file, so the wrong expected result below is never checked.
        path.write_text(
            "set ignore_error_messages HTTP\n\nstatement ok\nSELECT 1\n\n"
            "statement ok\nSELECT error('HTTP')\n\nquery I\nSELECT 2\n----\n3\n"
        )
        (self.logs / CTE).write_text((ROOT / CTE).read_text())
        for selection in (case, f"{CTE},{case}"):
            with self.subTest(selection=selection):
                output = self.run_runner(
                    "sql", "--", "--test-dir", self.logs, selection, status=1
                )
                self.assertIn(f"Sirius SQL test error: skipped part of {case}", output)

    def test_informational_options_exit_0(self):
        for args in (["-sh", CTE], ["--help", CTE], ["--output-sql", "true", CTE]):
            with self.subTest(args=args):
                self.run_runner("sql", "--", *args, status=0)

    def test_valid_options_and_input_file(self):
        cases = self.logs / "cases.txt"
        cases.write_text(CTE + "\n")
        report = self.logs / "report.txt"
        self.run_runner(
            "sql",
            "--",
            "--warn",
            "NoAssertions",
            "-sr",
            "compact",
            "--out",
            report,
            "--input-file",
            cases,
            status=0,
        )
        self.assertIn("Passed 1 test case", report.read_text())


if __name__ == "__main__":
    unittest.main()
