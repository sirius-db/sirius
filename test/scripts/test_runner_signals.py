#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Regression tests for both test runners. No GPU or build required."""

import inspect
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import suppress
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_unit_tests as runner  # noqa: E402


def double_sigint(event_line=None):
    """Run in a disposable interpreter so a regression cannot hang the suite."""
    launcher = runner.Launcher()
    interrupted = launcher.cancel_on_signals()
    proc = launcher.popen(["sleep", "3"], stdout=subprocess.PIPE)
    send = os.killpg
    terminations = []
    injected = False

    def interrupt_again():
        nonlocal injected
        injected = True
        os.kill(os.getpid(), signal.SIGINT)

    def trace(frame, event, arg):
        if (
            event == "line"
            and frame.f_code is threading.Event.set.__code__
            and frame.f_lineno == event_line
            and frame.f_locals["self"] is interrupted
        ):
            assert interrupted._cond._lock.locked() and not interrupted.is_set()
            interrupt_again()
        return trace

    def signal_group(group, sig):
        if sig == signal.SIGTERM:
            terminations.append(group)
            if event_line is None:
                interrupt_again()
        send(group, sig)

    with mock.patch.object(os, "killpg", signal_group):
        if event_line is not None:
            sys.settrace(trace)
        try:
            os.kill(os.getpid(), signal.SIGINT)
        finally:
            sys.settrace(None)
        launcher.capture(proc)
    assert injected and interrupted.is_set()
    assert terminations == [proc.pid]
    assert proc.returncode == -signal.SIGTERM
    assert launcher.popen(["false"]) is None


class RunnerSignals(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.logs = Path(tmp.name)

    def check_double_sigint(self, event_line=None):
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                f"from test_runner_signals import double_sigint\ndouble_sigint({event_line})",
            ],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            timeout=5,
        )
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_second_sigint_inside_terminate(self):
        self.check_double_sigint()

    def test_second_sigint_inside_event_set(self):
        # Deliver the signal while the real condition lock is held, before
        # is_set() can tell a nested signal handler to return.
        try:
            lines, first = inspect.getsourcelines(threading.Event.set)
        except (OSError, TypeError):
            self.skipTest("threading.Event.set source unavailable")
        for line, source in enumerate(lines, first):
            if source.strip() == "self._flag = True":
                self.check_double_sigint(line)
                return
        self.skipTest("threading.Event.set has no self._flag = True line")

    def test_a_cancelled_run_keeps_the_logs_of_jobs_it_never_starts(self):
        # A single visible GPU has two slots. Interrupt the wrapper only
        # once both helpers have started, leaving four shards in the queue.
        binary = self.logs / "test/cpp/sirius_unittest"
        root = binary.parent / "log"
        previous = {
            "unittest.log": b"previous run",
            "unittest.trs": b":test-result: FAIL old\n",
        }
        for i in range(6):
            folder = root / f"shard-{i}"
            folder.mkdir(parents=True)
            for name, data in previous.items():
                (folder / name).write_bytes(data)
        binary.write_text(
            f"""#!{sys.executable}
import os, signal, time
from pathlib import Path
folder = Path(os.environ["SIRIUS_TEST_LOG_DIR"])
(folder.parent / (folder.name + ".started")).touch()
if len(list(folder.parent.glob("*.started"))) == 2:
    os.kill(os.getsid(0), signal.SIGINT)
time.sleep(5)
"""
        )
        binary.chmod(0o755)
        done = subprocess.run(
            [
                sys.executable,
                ROOT / "scripts/run_unit_tests.py",
                "--build-dir",
                self.logs,
                "--steps",
                "shards",
                "--shards",
                "6",
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
            capture_output=True,
            start_new_session=True,
            timeout=10,
        )
        self.assertEqual(done.returncode, 130, done.stderr)
        (run,) = root.glob("unit-tests-*")
        self.assertCountEqual(
            [p.stem for p in run.glob("*.started")], ["shard-0", "shard-1"]
        )
        self.assertCountEqual(
            [p.name for p in run.iterdir() if p.is_dir()], ["shard-0", "shard-1"]
        )
        for i in range(6):
            for name, data in previous.items():
                path = root / f"shard-{i}" / name
                self.assertEqual(path.read_bytes(), data, path)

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

    def test_sigterm_stops_discovery_and_active_workers(self):
        pid_file = self.logs / "helper.pid"
        for wrapper, worker, args in [
            ("unit", "test/cpp/sirius_unittest", ["--steps", "context"]),
            ("sql", "test/unittest", ["--", "test/sql/gpu/cte.test"]),
        ]:
            binary = self.logs / worker
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.touch()  # The SQL wrapper checks for its binary before discovery.
            for discovery in (True, False):
                with self.subTest(wrapper=wrapper, discovery=discovery):
                    cmd = [
                        sys.executable,
                        ROOT / f"scripts/run_{wrapper}_tests.py",
                        "--build-dir",
                        self.logs,
                    ]
                    env = dict(os.environ, PID_FILE=str(pid_file))
                    if discovery:
                        env.pop("CUDA_VISIBLE_DEVICES", None)
                        env["PATH"] = f"{self.logs}:{env['PATH']}"
                        cmd = ["timeout", "10", *cmd]
                    else:
                        env["CUDA_VISIBLE_DEVICES"] = "0"
                        cmd.extend(args)
                    # Trigger GNU timeout's alarm only once discovery is running.
                    # For an active test, send TERM directly to the wrapper.
                    helper = self.logs / "nvidia-smi" if discovery else binary
                    helper.write_text(
                        f"""#!{sys.executable}
import os, signal, time
from pathlib import Path
Path(os.environ["PID_FILE"]).write_text(str(os.getpid()))
os.kill(os.getsid(0), signal.{"SIGALRM" if discovery else "SIGTERM"})
time.sleep(10)
"""
                    )
                    helper.chmod(0o755)
                    pid_file.unlink(missing_ok=True)
                    with subprocess.Popen(
                        cmd,
                        env=env,
                        start_new_session=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                    ) as proc:
                        try:
                            output, _ = proc.communicate(timeout=5)
                        finally:
                            if proc.poll() is None:
                                os.killpg(proc.pid, signal.SIGKILL)
                            # Clean up a leaked group only in this test's session.
                            if pid_file.exists():
                                pid = int(pid_file.read_text())
                                with suppress(ProcessLookupError):
                                    if os.getsid(pid) == proc.pid:
                                        os.killpg(os.getpgid(pid), signal.SIGKILL)
                                        self.fail(f"helper {pid} survived cancellation")
                    self.assertTrue(pid_file.exists(), output)
                    self.assertEqual(proc.returncode, 124 if discovery else 143, output)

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
            ("test/unittest", "sql", ["--", "test/sql/gpu/cte.test"]),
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


if __name__ == "__main__":
    unittest.main()
