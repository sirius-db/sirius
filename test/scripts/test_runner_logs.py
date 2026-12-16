#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Exercise the C++ runner's log ownership with a stand-in for Catch2."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[2] / "scripts/run_unit_tests.py"


class RunnerLogs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.build = Path(tmp.name)
        binary = self.build / "test/cpp/sirius_unittest"
        binary.parent.mkdir(parents=True)
        self.parent = binary.parent / "log"
        binary.write_text(
            f"""#!{sys.executable}
import os, signal, sys, time
from pathlib import Path

state = Path(os.environ["STATE"])
name = os.environ["CASE"]
folder = Path(os.environ["SIRIUS_TEST_LOG_DIR"])
report = Path(sys.argv[-1].removeprefix("automake::out="))
assert report == folder / "unittest.trs"
outcome = "FAIL" if name == "failed" else "PASS"
report.write_text(":test-result: " + outcome + " " + name + "\\n")
(folder / "sirius.log").write_text(name)
print(name, flush=True)
(state / name).write_text(str(folder))
if name == "first":
    # Keep the first run active while the other uses the same build.
    for _ in range(500):
        if (state / "release").exists():
            break
        time.sleep(0.01)
    else:
        sys.exit(99)
elif name == "cancelled":
    os.kill(os.getsid(0), signal.SIGINT)
    time.sleep(5)
sys.exit(int(name == "failed"))
"""
        )
        binary.chmod(0o755)

    def start(self, name, steps="context", **env):
        return subprocess.Popen(
            [
                sys.executable,
                RUNNER,
                "--build-dir",
                self.build,
                "--steps",
                steps,
                "--failure-summary",
                self.build / f"{name}.md",
            ],
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="0",
                STATE=str(self.build),
                CASE=name,
                **env,
            ),
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def finish(self, proc, status):
        try:
            output, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        self.assertEqual(proc.returncode, status, output)
        return output

    def check_files(self, name):
        folder = Path((self.build / name).read_text())
        self.assertEqual((folder / "unittest.log").read_text(), name + "\n")
        self.assertEqual((folder / "sirius.log").read_text(), name)
        outcome = "FAIL" if name == "failed" else "PASS"
        self.assertEqual(
            (folder / "unittest.trs").read_text(), f":test-result: {outcome} {name}\n"
        )
        return folder

    def overlap(self, second, status):
        first = self.start("first")
        try:
            # Wait for the first worker to write its files before starting the second.
            for _ in range(500):
                if (self.build / "first").exists() or first.poll() is not None:
                    break
                time.sleep(0.01)
            self.assertTrue((self.build / "first").exists())
            output = self.finish(self.start(second), status)
            self.assertIsNone(first.poll())
        finally:
            (self.build / "release").touch()
            self.finish(first, 0)
        first_dir = self.check_files("first")
        second_dir = self.check_files(second)
        self.assertNotEqual(first_dir.parent, second_dir.parent)
        self.assertIn(str(second_dir.parent), output)

    def test_concurrent_runs_keep_both_reports(self):
        self.overlap("second", 0)

    def test_cancel_one_run_while_the_other_finishes(self):
        self.overlap("cancelled", 130)

    def test_failed_launch_preserves_previous_logs(self):
        self.finish(self.start("failed"), 1)
        # Make Popen fail before GNU timeout can start the binary.
        output = self.finish(self.start("missing", PATH=str(self.build)), 1)
        self.check_files("failed")
        self.assertIn("Launch failed", output)
        self.assertIn("timeout", output)
        self.assertIn("timeout", (self.build / "missing.md").read_text())
        self.assertFalse((self.build / "missing").exists())

    def test_cancelled_retry_preserves_failure_diagnostics(self):
        self.finish(self.start("failed"), 1)
        self.finish(self.start("cancelled"), 130)
        folder = self.check_files("failed")
        summary = (self.build / "failed.md").read_text()
        for file in ("unittest.log", "unittest.trs"):
            self.assertIn(f"`{(folder / file).relative_to(self.parent)}`", summary)

    def test_repeated_steps_have_separate_reports(self):
        self.finish(self.start("repeat", steps="context,context"), 0)
        (run,) = self.parent.glob("unit-tests-*")
        self.assertEqual(len(list(run.glob("*/unittest.trs"))), 2)


if __name__ == "__main__":
    unittest.main()
