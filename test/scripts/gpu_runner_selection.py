#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Exercise both release runners on a GPU, keeping the full suite's logs intact."""

import os
import re
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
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

    def test_invalid_or_duplicate_seed_never_runs_tests(self):
        for options, reason in [
            (["--rng-seed", MISSING], "Could not parse"),
            (["--rng-seed", "12", "--rng-seed", "time"], "Unrecognised token"),
        ]:
            with self.subTest(options=options):
                output = self.run_runner("unit", *self.random_order, *options, status=1)
                self.assertIn(reason, output)
                self.assertNotIn("Running:", output)

    def test_shards_share_one_seed_and_run_each_case_once(self):
        reference = None
        for options, expected in [
            (["--rng-seed", "010"], "8"),
            (["--rng-seed:5"], "5"),
            (["--rng-seed=0x10"], "16"),
            (["--rng-seed=time"], None),
            (["--rng-seed", "random-device"], None),
            ([], None),
        ]:
            with self.subTest(options=options):
                output = self.run_runner("unit", *self.random_order, *options, status=0)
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

    def test_second_sigint_before_interrupt_flag_is_set(self):
        # Event.set() holds a lock before publishing the flag. Detect re-entry
        # at that boundary without depending on the event's private lock.
        code = """
import os, signal, sys
sys.path.insert(0, "scripts")
from run_unit_tests import Launcher
launcher = Launcher()
interrupted = launcher.cancel_on_sigint()
set_flag = interrupted.set
def interrupt_before_set():
    interrupted.set = set_flag
    os.kill(os.getpid(), signal.SIGINT)
    if interrupted.is_set():
        raise AssertionError("second SIGINT re-entered Event.set()")
    set_flag()
interrupted.set = interrupt_before_set
os.kill(os.getpid(), signal.SIGINT)
if not interrupted.is_set():
    raise AssertionError("lost first SIGINT")
"""
        done = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, timeout=10
        )
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_second_sigint_during_cancel_returns(self):
        # Deliver the second Ctrl-C while terminating the group.
        code = """
import os, signal, subprocess, sys
sys.path.insert(0, "scripts")
from run_unit_tests import Launcher
launcher = Launcher()
launcher.cancel_on_sigint()
proc = launcher.popen(["sleep", "15"], stdout=subprocess.PIPE)
send = os.killpg
def interrupt_during_termination(group, sig):
    if sig == signal.SIGTERM:
        os.kill(os.getpid(), signal.SIGINT)
    send(group, sig)
os.killpg = interrupt_during_termination
os.kill(os.getpid(), signal.SIGINT)
launcher.capture(proc)
assert proc.returncode < 0 and launcher.popen(["false"]) is None
"""
        done = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, timeout=10
        )
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_ignored_sigchld_does_not_hide_child_failure(self):
        binary = self.logs / "test/cpp/sirius_unittest"
        binary.parent.mkdir(parents=True)
        binary.write_text("#!/bin/sh\nexit 37\n")
        binary.chmod(0o755)
        done = subprocess.run(
            [
                "sh",
                "-c",
                "trap '' CHLD; exec \"$@\"",
                "sh",
                sys.executable,
                ROOT / "scripts/run_unit_tests.py",
                "--build-dir",
                self.logs,
                "--steps",
                "context",
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn(b"exit 37", done.stdout)

    def test_sigint_with_blocked_sigterm(self):
        # Signal the wrapper only, after the helper has blocked SIGTERM and
        # written an incomplete line. Waiting for a newline would hang.
        helper = f"""#!{sys.executable}
import os, signal, time
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGTERM])
os.write(1, b"partial")
os.kill(os.getsid(0), signal.SIGINT)
time.sleep(5)
with open(os.environ["FINISHED"], "w"):
    pass
os.write(1, b"finished")
"""
        for binary, runner, args in [
            ("test/cpp/sirius_unittest", "unit", ["--steps", "context"]),
            ("test/unittest", "sql", ["--", CTE]),
            ("nvidia-smi", "unit", ["--steps", "context"]),
            ("nvidia-smi", "sql", []),
        ]:
            with self.subTest(binary=binary, runner=runner):
                path = self.logs / binary
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(helper)
                path.chmod(0o755)
                finished = self.logs / "finished"
                finished.unlink(missing_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", FINISHED=str(finished))
                if binary == "nvidia-smi":
                    del env["CUDA_VISIBLE_DEVICES"]
                    env["PATH"] = str(self.logs)
                done = subprocess.run(
                    [
                        sys.executable,
                        ROOT / f"scripts/run_{runner}_tests.py",
                        "--build-dir",
                        self.logs,
                        *args,
                    ],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    start_new_session=True,
                    timeout=10,
                )
                self.assertEqual(done.returncode, 130, done.stderr)
                self.assertFalse(finished.exists())
                if binary != "nvidia-smi":
                    self.assertIn(b"partial", done.stdout)
                    self.assertNotIn(b"finished", done.stdout)

    def test_informational_options_exit_0(self):
        for args in (["-sh", CTE], ["--help", CTE], ["--output-sql", "true", CTE]):
            with self.subTest(args=args):
                self.run_runner("sql", "--", *args, status=0)

    def test_a_cancelled_run_keeps_the_logs_of_jobs_it_never_starts(self):
        code = """
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
import run_unit_tests as runner
logs = Path(sys.argv[1])
for name in ("started", "queued"):
    (logs / name).mkdir()
    (logs / name / "unittest.log").write_text("previous run")
job = runner.Job(label="started", cmd=["true"], env={}, log_dir=logs / "started")
assert runner.run_job(job).status == 0
runner._launcher.cancel()
job = runner.Job(label="queued", cmd=["true"], env={}, log_dir=logs / "queued")
assert runner.run_job(job).status == 130
"""
        done = subprocess.run(
            [sys.executable, "-c", code, self.logs], cwd=ROOT, capture_output=True
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.logs / "started/unittest.log").read_text(), "")
        self.assertEqual(
            (self.logs / "queued/unittest.log").read_text(), "previous run"
        )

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
