#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Exercise cancellation while the downstream console reader is paused."""

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class RunnerConsole(unittest.TestCase):
    def test_setup_errors_reach_the_error_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            # A regular file cannot be the log directory. The empty PATH also
            # makes the SQL runner fail to launch GNU timeout.
            file = Path(tmp) / "test/unittest"
            file.parent.mkdir()
            file.touch()
            for wrapper, args, reason in [
                ("unit", ["--log-dir", file], str(file)),
                ("sql", ["--", "test/sql/gpu/cte.test"], "timeout"),
            ]:
                with self.subTest(wrapper=wrapper):
                    done = subprocess.run(
                        [
                            sys.executable,
                            ROOT / f"scripts/run_{wrapper}_tests.py",
                            "--build-dir",
                            tmp,
                            *args,
                        ],
                        env=dict(os.environ, PATH=tmp, CUDA_VISIBLE_DEVICES="0"),
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    self.assertEqual(done.returncode, 1)
                    self.assertIn("error:", done.stderr)
                    self.assertIn(reason, done.stderr)
                    self.assertNotIn("Traceback", done.stderr)

    def test_empty_sql_report_fails_even_after_a_clean_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            helper = Path(tmp) / "test/unittest"
            helper.parent.mkdir()
            helper.write_text('#!/bin/sh\n: > "$SIRIUS_SQL_TEST_REPORT"\n')
            helper.chmod(0o755)
            done = subprocess.run(
                [
                    sys.executable,
                    ROOT / "scripts/run_sql_tests.py",
                    "--build-dir",
                    tmp,
                    "--",
                    "test/sql/gpu/cte.test",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertEqual(done.returncode, 1)
            self.assertIn("not every selected test file ran", done.stderr)
            self.assertNotIn("Traceback", done.stderr)

    def test_sql_reports_preserve_bytes_and_fail_on_a_closed_pipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            helper = Path(tmp) / "test/unittest"
            helper.parent.mkdir()
            helper.write_text(
                f"""#!{sys.executable}
import os, sys
from pathlib import Path
Path(os.environ["SIRIUS_SQL_TEST_REPORT"]).write_text("1\\n")
sys.stdout.buffer.write("café".encode() * 20000)
"""
            )
            helper.chmod(0o755)
            cmd = [
                sys.executable,
                ROOT / "scripts/run_sql_tests.py",
                "--build-dir",
                tmp,
                "--",
                "test/sql/gpu/cte.test",
            ]
            env = dict(os.environ, PYTHONIOENCODING="ascii")
            done = subprocess.run(cmd, env=env, capture_output=True, timeout=5)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout, "café".encode() * 20000)
            read, write = os.pipe()
            os.close(read)
            with os.fdopen(write, "wb") as pipe:
                done = subprocess.run(cmd, env=env, stdout=pipe, timeout=5)
            self.assertEqual(done.returncode, 1)

    def test_cancel_with_unread_output(self):
        for wrapper, binary, args in [
            (
                "unit",
                "test/cpp/sirius_unittest",
                ["--steps", "shards", "--shards", "6"],
            ),
            ("sql", "test/unittest", ["--jobs", "2"]),
        ]:
            with self.subTest(wrapper=wrapper), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                helper = root / binary
                helper.parent.mkdir(parents=True)
                # One line exceeds the pipe capacity. Keep both workers alive
                # until the wrapper signals them, even after writing the line.
                helper.write_text(
                    f"""#!{sys.executable}
import os, time
from pathlib import Path
print("x" * 65536, flush=True)
Path(os.environ["STATE"], str(os.getpid()) + ".ready").touch()
time.sleep(15)
"""
                )
                helper.chmod(0o755)
                with subprocess.Popen(
                    [
                        sys.executable,
                        ROOT / f"scripts/run_{wrapper}_tests.py",
                        "--build-dir",
                        tmp,
                        *args,
                    ],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", STATE=tmp),
                    start_new_session=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    pipesize=4096,
                ) as proc:
                    try:
                        deadline = time.monotonic() + 5
                        while len(list(root.glob("*.ready"))) < 2:
                            self.assertIsNone(proc.poll())
                            self.assertLess(time.monotonic(), deadline)
                            time.sleep(0.01)
                        proc.send_signal(signal.SIGINT)
                        # No communicate() here. Reading would unblock a stalled writer.
                        self.assertEqual(proc.wait(timeout=3), 130)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                        survivors = []
                        for marker in root.glob("*.ready"):
                            pid = int(marker.stem)
                            with suppress(ProcessLookupError):
                                if os.getsid(pid) == proc.pid:
                                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                                    survivors.append(pid)
                        self.assertEqual(survivors, [])
                self.assertEqual(len(list(root.glob("*.ready"))), 2)
                if wrapper == "unit":
                    logs = list(helper.parent.glob("log/*/*/unittest.log"))
                    self.assertEqual(len(logs), 2)
                    for log in logs:
                        self.assertEqual(log.read_bytes(), b"x" * 65536 + b"\n")


if __name__ == "__main__":
    unittest.main()
