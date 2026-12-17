#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Run the Sirius C++ unit tests.

The run has five steps:

  shards     Six Catch2 shards per visible GPU, two of them at a time on each
             GPU. A shard is one block of the test list, and the blocks differ
             a lot in run time, so a free slot takes the next shard instead of
             waiting for the longest one. Each shard sees one GPU and uses
             integration-shard.yaml. [multi_gpu], [public_context],
             [whole_gpu], and hidden tests are excluded.
  context    The [public_context] lifecycle tests run alone because default
             contexts reserve most of each GPU's memory, and so do the
             [whole_gpu] tests, which take or measure a GPU's free memory.
  cuda_fault Isolated CUDA status-injection tests (Linux only). One GPU is
             visible; the [multi_gpu] ones run in a second process with all
             GPUs visible, skipped when fewer than two are.
  multi_gpu  The [multi_gpu] tests with all GPUs visible. Skipped when fewer
             than two GPUs are visible.
  late_mat   The late-materialization tests, followed by the hidden
             [.late_mat_fused] tests in a separate process. Both optimizations
             are enabled by default; their master controls are SQL settings.

The run stops after a step that fails. Arguments after -- are Catch2 options
passed to every process. Each run prints its new log directory before starting
tests. Each process writes its console output (unittest.log) and the Sirius
logs under <build-dir>/test/cpp/log/unit-tests-<id>/<process>/ by default.
With --failure-summary, each process also writes its Catch2 outcomes to unittest.trs.
"""

from __future__ import annotations

import argparse
import os
import queue
import random
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from textwrap import indent
from typing import BinaryIO, NamedTuple

REPO_ROOT = Path(__file__).resolve().parent.parent
UNITTEST_DIR = Path("test/cpp")
SHARD_CONFIG = REPO_ROOT / "test/cpp/integration/integration-shard.yaml"
STEPS = ("shards", "context", "cuda_fault", "multi_gpu", "late_mat")
STEP_SPECS = {
    "shards": "~[.]~[multi_gpu]~[public_context]~[whole_gpu]",
    "context": "[public_context]~[.],[whole_gpu]~[.]",
    "cuda_fault": "[cuda_status_fault]~[multi_gpu]",
    "multi_gpu": "[multi_gpu]~[.]",
    "late_mat": "[late_mat]~[late_mat_fused],[deferred_query]~[late_mat_fused],"
    "[native_filter]~[late_mat_fused]",
}
LATE_MAT_FUSED_SPEC = "[late_mat_fused]"
CUDA_FAULT_MULTI_GPU_SPEC = "[cuda_status_fault][multi_gpu]~[.]"
TIMEOUT_MIN = {
    "shards": 45,
    "context": 20,
    "cuda_fault": 10,
    "multi_gpu": 20,
    "late_mat": 20,
}
SUMMARY_PREFIXES = ("All tests passed", "test cases:", "No tests ran")
# Catch2's exit status of a process that ran no test, and of one that skipped every test it
# ran, under every reporter.
NO_TESTS_RAN = 2
ALL_TESTS_SKIPPED = 4
REPORT_NAME = "unittest.trs"
FAILED_TEST_PREFIX = ":test-result: FAIL "
SHARDS_PER_GPU = 6
SHARD_PROCESSES_PER_GPU = 2


class Console:
    """Keep a stalled output consumer from holding a process group alive."""

    def __init__(self, interrupted: threading.Event) -> None:
        self.interrupted = interrupted
        self.pending: queue.Queue[tuple[int, bytes] | None] = queue.Queue(maxsize=64)
        self.writer = threading.Thread(target=self._drain, daemon=True)
        self.failed = False
        self._message = threading.Lock()

    def _drain(self) -> None:
        # Raw writes avoid holding a buffered stream lock at interpreter shutdown.
        try:
            while (item := self.pending.get()) is not None:
                fd, data = item
                remaining = memoryview(data)
                while remaining:
                    remaining = remaining[os.write(fd, remaining) :]
        except OSError:
            # A closed pipe must fail the run and stop any outstanding children.
            self.failed = True
            self.interrupted.set()

    def _put(self, item: tuple[int, bytes] | None) -> bool:
        # Apply backpressure during ordinary runs. On cancellation, retain
        # whatever fits without delaying the worker's next signal check.
        while not self.failed:
            try:
                self.pending.put(item, timeout=0 if self.interrupted.is_set() else 0.05)
                return True
            except queue.Full:
                if self.interrupted.is_set():
                    break
        return False

    def write(self, text: str | bytes, *, error: bool = False) -> None:
        stream = sys.stderr if error else sys.stdout
        data = (
            text
            if isinstance(text, bytes)
            else (text + "\n").encode(stream.encoding, errors="replace")
        )
        # Bound the queue in bytes, even for long lines and whole SQL reports.
        # Keep chunks from different workers from interleaving.
        with self._message:
            for start in range(0, len(data), 65536):
                if not self._put((stream.fileno(), data[start : start + 65536])):
                    return

    def finish(self) -> None:
        self._put(None)
        # Successful runs must deliver the entire report, including XML/JUnit.
        # Only cancellation can abandon the console copy. File logs are separate.
        while self.writer.is_alive() and not self.interrupted.is_set():
            self.writer.join(0.05)
        self.writer.join(0.05)


class Job(NamedTuple):
    """One test process."""

    label: str
    cmd: list[str]
    env: dict[str, str]
    log_dir: Path
    prefix: str = ""


class Result(NamedTuple):
    """Outcome of one test process."""

    label: str
    status: int
    seconds: float
    summary: str


class Launcher:
    """Each worker supervises its own process group until its pipes close."""

    def __init__(self) -> None:
        self.interrupted = threading.Event()
        self.exit_code = 0
        self.console = Console(self.interrupted)

    def run(self, tests: Callable[[], int]) -> int:
        self.cancel_on_signals()
        self.console.writer.start()
        try:
            result = tests()
        except OSError as error:
            # A traceback to a stalled stderr can itself prevent cancellation.
            self.console.write(f"error: {error}", error=True)
            result = 1
        finally:
            self.console.finish()
        return self.exit_code or int(self.console.failed) or result

    def cancel(self, signum: int = signal.SIGINT) -> None:
        # Only the main thread cancels. Event.set() takes a lock before the
        # flag becomes visible, so guard against re-entry before calling it.
        if self.exit_code:
            return
        self.exit_code = 128 + signum
        self.interrupted.set()

    def cancel_on_signals(self) -> threading.Event:
        # Raising KeyboardInterrupt could abandon a child during launch or
        # interrupt the thread pool with its locks held. Only set a flag here.

        def handler(signum, frame) -> None:
            self.cancel(signum)

        signal.signal(signal.SIGINT, handler)
        # An outer timeout signals the wrapper, not our separate process groups.
        signal.signal(signal.SIGTERM, handler)
        # An inherited SIG_IGN would release child PIDs and discard their
        # exit status before the owning worker can signal or reap them.
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        return self.interrupted

    def popen(
        self, *args, prepare: Callable[[], None] | None = None, **kwargs
    ) -> subprocess.Popen | None:
        # This is the launch decision. If cancellation wins, leave the job
        # directory absent. Otherwise start and supervise the child even
        # if Ctrl-C arrives in prepare() or Popen().
        if self.interrupted.is_set():
            return None
        if prepare:
            prepare()
        # Set the group before exec, including during GNU timeout's own startup.
        return subprocess.Popen(*args, process_group=0, **kwargs)

    @staticmethod
    def _signal_group(proc: subprocess.Popen, sig: signal.Signals) -> None:
        # Only the worker sends signals, and only before it reaps the leader.
        # Until then the group ID cannot be reused for an unrelated process.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)

    @contextmanager
    def supervise(self, proc: subprocess.Popen) -> Iterator[None]:
        with proc:
            try:
                yield
            finally:
                # A log or console error can cut short the drain. Don't let
                # Popen.__exit__ wait forever with no one watching for Ctrl-C.
                if proc.returncode is None:
                    self._signal_group(proc, signal.SIGKILL)

    def output(self, proc: subprocess.Popen) -> Iterator[tuple[BinaryIO, bytes]]:
        """Drain pipes and reap the leader, even on Ctrl-C during Popen."""
        deadline = None
        stopped = False
        with selectors.DefaultSelector() as pipes:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    pipes.register(stream, selectors.EVENT_READ)
            while True:
                if not stopped and self.interrupted.is_set():
                    if deadline is None:
                        self._signal_group(proc, signal.SIGTERM)
                        deadline = time.monotonic() + 1
                    # Give blocked tests one second. Keep draining while a test
                    # flushes on SIGTERM, then stop any surviving descendants.
                    # Retain ownership of the group ID through our last signal.
                    flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
                    if time.monotonic() >= deadline or os.waitid(
                        os.P_PID, proc.pid, flags
                    ):
                        self._signal_group(proc, signal.SIGKILL)
                        stopped = True
                if not pipes.get_map():
                    if deadline is not None and not stopped:
                        time.sleep(0.02)
                        continue
                    try:
                        proc.wait(timeout=0.1)
                        return
                    except subprocess.TimeoutExpired:
                        continue
                for key, _ in pipes.select(timeout=0.1):
                    if data := key.fileobj.read1(65536):
                        yield key.fileobj, data
                    else:
                        pipes.unregister(key.fileobj)

    def capture(self, proc: subprocess.Popen) -> tuple[bytes, bytes]:
        stdout, stderr = bytearray(), bytearray()
        with self.supervise(proc):
            for stream, chunk in self.output(proc):
                (stdout if stream is proc.stdout else stderr).extend(chunk)
        return bytes(stdout), bytes(stderr)

    def lines(self, proc: subprocess.Popen) -> Iterator[bytes]:
        # Don't block on readline() when a test prints a partial line and stalls.
        pending = bytearray()
        for _, chunk in self.output(proc):
            *lines, tail = chunk.split(b"\n")
            for line in lines:
                pending.extend(line)
                pending.extend(b"\n")
                yield bytes(pending)
                pending.clear()
            pending.extend(tail)
        if pending:
            yield bytes(pending)


_launcher = Launcher()


def find_option(options: list[str], *names: str) -> tuple[list[str], slice]:
    """Return the values and the span of the last occurrence (insert at 0 if absent).

    Catch2 ends an option at its first space, colon or equals sign (catch_clara.cpp), and
    otherwise takes the next argument as its value. Count even a missing value so Catch2
    can reject it instead of the wrapper supplying a default.
    """
    values, span = [], slice(0, 0)
    args = enumerate(options)
    for i, option in args:
        for name in names:
            if option == name:
                _, value = next(args, (i, ""))
                values.append(value)
                span = slice(i, i + 2)
                break
            if option.startswith((name + " ", name + ":", name + "=")):
                values.append(option[len(name) + 1 :])
                span = slice(i, i + 1)
                break
    return values, span


def visible_gpus(launcher: Launcher) -> list[str]:
    """GPU ids from CUDA_VISIBLE_DEVICES when set, otherwise from nvidia-smi."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    else:
        try:
            proc = launcher.popen(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            if proc is None:
                return []
            output, _ = launcher.capture(proc)
            # Driver failures can write diagnostics to stdout. Never interpret those
            # words as device IDs and launch a pair of shards for each one.
            if proc.returncode != 0:
                return []
            ids = output.decode().split()
        except OSError:
            ids = []
    return [i.strip() for i in ids if i.strip()]


def run_job(job: Job) -> Result:
    """Run one test process and tee its output to its log directory."""

    summary = "no Catch2 summary"
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="sirius-unittest-") as tmp:
        env = {
            **os.environ,
            **job.env,
            "SIRIUS_TEST_LOG_DIR": str(job.log_dir),
            "TMPDIR": tmp,
        }
        try:
            proc = _launcher.popen(
                job.cmd,
                cwd=REPO_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                prepare=job.log_dir.mkdir,
            )
        except OSError as error:
            return Result(
                job.label, 1, time.monotonic() - started, f"Launch failed: {error}"
            )
        if proc is None:
            return Result(
                label=job.label, status=_launcher.exit_code, seconds=0.0, summary=""
            )
        with _launcher.supervise(proc), open(job.log_dir / "unittest.log", "wb") as log:
            for raw in _launcher.lines(proc):
                log.write(raw)
                line = raw.decode(errors="replace").rstrip("\n")
                if line.startswith(SUMMARY_PREFIXES):
                    summary = line
                if line or not job.prefix:
                    _launcher.console.write(job.prefix + line)
    return Result(
        label=job.label,
        status=proc.returncode,
        seconds=time.monotonic() - started,
        summary=summary,
    )


def failed_test_cases(report: Path) -> list[str]:
    try:
        return [
            line.removeprefix(FAILED_TEST_PREFIX)
            for line in report.read_text(errors="replace").splitlines()
            if line.startswith(FAILED_TEST_PREFIX)
        ]
    except OSError:
        return []


def write_failure_summary(path: Path, log_root: Path, results: list[Result]) -> None:
    with path.open("a", encoding="utf-8") as summary:
        summary.write("## C++ unit test failures\n")
        for result in results:
            log_dir = log_root / result.label
            summary.write(f"\n### {result.label} (exit {result.status})\n\n")
            # Paths are relative to the log parent, as in the CI artifact.
            relative = log_dir.relative_to(log_root.parent)
            if not (log_dir / "unittest.log").is_file():
                summary.write(f"{result.summary}\n\n")
                continue
            summary.write(f"Full console log at `{relative}/unittest.log`.\n\n")
            if (log_dir / REPORT_NAME).is_file():
                summary.write(f"Test results at `{relative}/{REPORT_NAME}`.\n\n")
            failures = failed_test_cases(log_dir / REPORT_NAME)
            if failures:
                detail = "\n".join(failures)
                summary.write(indent(detail[:8000].rstrip(), "    ") + "\n\n")
                summary.write("<details><summary>Recent console output</summary>\n\n")
            else:
                summary.write("Last lines of console output\n\n")
            try:
                with (log_dir / "unittest.log").open(errors="replace") as log:
                    detail = "".join(deque(log, maxlen=60))
            except OSError:
                detail = "No console log was written."
            summary.write(indent(detail[-8000:].rstrip(), "    ") + "\n")
            if failures:
                summary.write("\n</details>\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path("build/release"),
        help="build directory (default: build/release)",
    )
    parser.add_argument(
        "--steps",
        default=",".join(STEPS),
        help=f"comma list of {', '.join(STEPS)} (default: all)",
    )
    parser.add_argument(
        "--shards",
        type=int,
        help=f"number of shards (default: {SHARDS_PER_GPU} per visible GPU)",
    )
    parser.add_argument(
        "--require-gpus",
        type=int,
        default=0,
        metavar="N",
        help="fail when fewer than N GPUs are visible",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        help="parent for a new unit-tests-<id> directory on each run "
        "(default: <build-dir>/test/cpp/log)",
    )
    parser.add_argument(
        "--failure-summary",
        type=Path,
        help="append Markdown diagnostics for failed processes to this file "
        "(pass --reporter console to retain Catch2 console output)",
    )
    parser.add_argument("catch2_args", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args()

    args.steps = args.steps.split(",")
    if unknown := [s for s in args.steps if s not in STEPS]:
        parser.error(f"unknown steps: {', '.join(unknown)}")
    return _launcher.run(lambda: run_tests(args))


def run_tests(args: argparse.Namespace) -> int:
    interrupted = _launcher.interrupted
    build_dir = args.build_dir.resolve()
    binary = build_dir / UNITTEST_DIR / "sirius_unittest"
    gpus = visible_gpus(_launcher)
    if interrupted.is_set():
        _launcher.console.write("Interrupted", error=True)
        return _launcher.exit_code
    _launcher.console.write(f"Visible GPUs: {', '.join(gpus) or 'none'}")
    needed = max(args.require_gpus, 1)
    if len(gpus) < needed:
        error = f"Needs {needed} GPUs, {len(gpus)} visible."
        _launcher.console.write(error, error=True)
        if args.failure_summary:
            with args.failure_summary.open("a", encoding="utf-8") as summary:
                summary.write(f"## C++ unit test setup failed\n\n{error}\n")
        return 1

    # Keep completed and interrupted runs available even if the next launch fails.
    log_parent = (args.log_dir or binary.parent / "log").resolve()
    log_parent.mkdir(parents=True, exist_ok=True)
    log_root = Path(tempfile.mkdtemp(prefix="unit-tests-", dir=log_parent))
    _launcher.console.write(f"Unit test logs: {log_root}")

    # Catch2 skips standalone empty arguments before it pairs options with values.
    catch2_args = [arg for arg in args.catch2_args if arg != ""]
    orders, _ = find_option(catch2_args, "--order")
    durations, _ = find_option(catch2_args, "--durations", "-d")
    defaults = []
    if not orders:
        defaults += ["--order", "decl"]
    if not durations:
        defaults += ["--durations", "yes"]

    # Shards must slice the same permutation, even if they start in different seconds.
    # Only replace a single dynamic seed. Leave numeric seeds (including octal), invalid
    # arguments and duplicate options to Catch2. Every prefix of "random" is accepted.
    seeds, seed_span = find_option(catch2_args, "--rng-seed")
    order = orders[0] if len(orders) == 1 else ""
    if (
        order
        and "random".startswith(order.lower())
        and seeds in ([], ["time"], ["random-device"])
    ):
        seed = str(random.SystemRandom().randrange(1, 2**32))
        _launcher.console.write(f"Random order: --rng-seed {seed} for every process")
        # Moving an existing option could give its preceding flag a new value.
        catch2_args[seed_span] = ["--rng-seed", seed]
    results: list[Result] = []
    repetitions: Counter[str] = Counter()
    for step in args.steps:
        if interrupted.is_set():
            break
        if step == "multi_gpu" and len(gpus) < 2:
            _launcher.console.write("Skipping multi_gpu: needs at least 2 GPUs")
            continue
        if step == "cuda_fault" and sys.platform != "linux":
            _launcher.console.write(
                "Skipping cuda_fault: requires Linux linker wrapping"
            )
            continue
        step_binary = (
            binary.with_name("sirius_cuda_fault_test")
            if step == "cuda_fault"
            else binary
        )
        cmd = ["timeout", f"{TIMEOUT_MIN[step]}m", str(step_binary)]
        # Keep the spec last for comma-separated filters. Separate it from
        # forwarded options so a trailing --name cannot consume the spec.
        cmd += [*catch2_args, *defaults]
        if step != "shards":
            if not defaults and not find_option(catch2_args, "--shard-count")[0]:
                cmd += ["--shard-count", "1"]
            cmd.append(STEP_SPECS[step])
        match step:
            case "shards":
                count = args.shards or SHARDS_PER_GPU * len(gpus)
                jobs = [
                    Job(
                        label=f"shard-{i}",
                        cmd=cmd
                        + [
                            "--shard-count",
                            str(count),
                            "--shard-index",
                            str(i),
                            STEP_SPECS[step],
                        ],
                        env={
                            "SIRIUS_TEST_SINGLE_GPU": "1",
                            "SIRIUS_TEST_INTEGRATION_CONFIG": str(SHARD_CONFIG),
                        },
                        log_dir=log_root / f"shard-{i}",
                        prefix=f"[shard {i}] ",
                    )
                    for i in range(count)
                ]
            case "cuda_fault":
                jobs = [
                    Job(
                        label=step,
                        cmd=cmd,
                        env={"CUDA_VISIBLE_DEVICES": gpus[0]},
                        log_dir=log_root / step,
                        prefix="[cuda_fault] ",
                    )
                ]
                if len(gpus) >= 2:
                    jobs.append(
                        Job(
                            label="fault_mgpu",
                            cmd=cmd[:-1] + [CUDA_FAULT_MULTI_GPU_SPEC],
                            env={},
                            log_dir=log_root / "fault_mgpu",
                            prefix="[fault_mgpu] ",
                        )
                    )
            case "context" | "multi_gpu":
                jobs = [Job(label=step, cmd=cmd, env={}, log_dir=log_root / step)]
            case "late_mat":
                fused_cmd = cmd[:-1] + [LATE_MAT_FUSED_SPEC]
                jobs = [
                    Job(
                        label=step,
                        cmd=cmd,
                        env={},
                        log_dir=log_root / step,
                        prefix="[late_mat] ",
                    ),
                    Job(
                        label="late_mat_fused",
                        cmd=fused_cmd,
                        env={},
                        log_dir=log_root / "late_mat_fused",
                        prefix="[late_mat_fused] ",
                    ),
                ]
        # --steps accepts the same step more than once.
        repetitions[step] += 1
        if repetitions[step] > 1:
            suffix = f"-{repetitions[step]}"
            jobs = [
                job._replace(
                    label=job.label + suffix, log_dir=log_root / (job.label + suffix)
                )
                for job in jobs
            ]
        if args.failure_summary:
            jobs = [
                job._replace(
                    cmd=job.cmd
                    + ["--reporter", f"automake::out={job.log_dir / REPORT_NAME}"]
                )
                for job in jobs
            ]
        run, workers = run_job, len(jobs)
        if step == "shards":
            # A shard takes the GPU of the slot that is free when it starts.
            slots: queue.SimpleQueue[str] = queue.SimpleQueue()
            for gpu in gpus * SHARD_PROCESSES_PER_GPU:
                slots.put(gpu)
            workers = min(len(jobs), len(gpus) * SHARD_PROCESSES_PER_GPU)

            def run(job: Job) -> Result:
                gpu = slots.get()
                try:
                    env = {**job.env, "CUDA_VISIBLE_DEVICES": gpu}
                    return run_job(job._replace(env=env))
                finally:
                    slots.put(gpu)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            step_results = list(pool.map(run, jobs))
        if interrupted.is_set():
            _launcher.console.write("Interrupted", error=True)
            return _launcher.exit_code
        if step == "shards":
            # Catch2 judges one process: 2 when it ran no test, 4 when it skipped every test.
            # A shard is a part of the selection, so the two are judged over all shards.
            quiet = {
                NO_TESTS_RAN: "No tests ran",
                ALL_TESTS_SKIPPED: "All tests skipped",
            }
            outcomes = [r.status for r in step_results]
            step_results = [
                (
                    r._replace(status=0, summary=quiet[r.status])
                    if r.status in quiet
                    else r
                )
                for r in step_results
            ]
            if all(outcome == NO_TESTS_RAN for outcome in outcomes):
                _launcher.console.write(
                    "No shard ran a test: the filter matches no test case"
                )
                step_results.append(Result("shards", 1, 0.0, "No tests ran"))
            elif all(outcome in quiet for outcome in outcomes):
                _launcher.console.write("Every selected test case was skipped")
                step_results.append(
                    Result("shards", ALL_TESTS_SKIPPED, 0.0, "All tests skipped")
                )
        results += step_results
        if any(r.status != 0 for r in step_results):
            _launcher.console.write(f"Stopping after the failed {step} step")
            break

    if interrupted.is_set():
        _launcher.console.write("Interrupted", error=True)
        return _launcher.exit_code
    _launcher.console.write(f"\nUnit test summary (logs in {log_root}/<process>/):")
    for r in results:
        _launcher.console.write(
            f"{r.label:<14} exit {r.status:<4} {r.seconds:5.0f}s  {r.summary}"
        )
    failed = [result for result in results if result.status != 0]
    if failed and args.failure_summary:
        write_failure_summary(args.failure_summary, log_root, failed)
    return _launcher.exit_code or int(bool(failed))


if __name__ == "__main__":
    # Before any child exists, Ctrl-C can stop even argparse writing to a full pipe.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    sys.exit(main())
