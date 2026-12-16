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
passed to every process. Every process writes its console output (unittest.log)
and the Sirius logs to its own subdirectory of
<build-dir>/test/cpp/log.
With --failure-summary, each process also writes its Catch2 outcomes to unittest.trs.
"""

from __future__ import annotations

import argparse
import os
import queue
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import indent
from typing import NamedTuple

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

_print_lock = threading.Lock()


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
    """Starts test processes and terminates all of them on cancel()."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: list[subprocess.Popen] = []
        self._cancelled = False

    def popen(
        self, *args, prepare: Callable[[], None] | None = None, **kwargs
    ) -> subprocess.Popen | None:
        """Start a process, or return None after cancel().

        `prepare` runs under the same lock, only for a process that starts, so a cancel
        either comes before it or stops the process it prepared.
        """
        with self._lock:
            if self._cancelled:
                return None
            if prepare:
                prepare()
            proc = subprocess.Popen(*args, **kwargs)
            self._procs.append(proc)
            return proc

    def cancel(self) -> None:
        """Terminate every started process and keep new ones from starting."""
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            running = tuple(self._procs)
        for proc in running:
            proc.terminate()

    def cancel_on_sigint(self) -> threading.Event:
        """From now on Ctrl-C calls cancel(); the event tells whether it came.

        A handler, not KeyboardInterrupt: the exception can land inside the thread
        pool's own code and leave a process unrecorded or the pool stuck. Ctrl-C does
        not reach the tests in timeout's process group, but timeout passes SIGTERM on.
        """
        interrupted = threading.Event()
        cancelling = False

        def handler(signum, frame) -> None:
            # Event.set() takes a lock before the flag becomes visible. Guard
            # the handler on the main thread before taking either lock.
            nonlocal cancelling
            if cancelling:
                return
            cancelling = True
            interrupted.set()
            self.cancel()

        signal.signal(signal.SIGINT, handler)
        return interrupted


_launcher = Launcher()


def split_option(options: list[str], name: str) -> tuple[list[str], list[str]]:
    """All values of option `name`, and the options without it.

    Catch2 ends an option at its first space, colon or equals sign (catch_clara.cpp), and
    otherwise takes the next argument as its value. Count even a missing value so Catch2
    can reject it instead of the wrapper supplying a default.
    """
    values, rest = [], []
    args = iter(options)
    for option in args:
        if option == name:
            values.append(next(args, ""))
        elif option.startswith((name + " ", name + ":", name + "=")):
            values.append(option[len(name) + 1 :])
        else:
            rest.append(option)
    return values, rest


def visible_gpus() -> list[str]:
    """GPU ids from CUDA_VISIBLE_DEVICES when set, otherwise from nvidia-smi."""
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    else:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                capture_output=True,
                text=True,
            )
            # Driver failures can write diagnostics to stdout. Never interpret those
            # words as device IDs and launch a pair of shards for each one.
            if result.returncode != 0:
                return []
            ids = result.stdout.split()
        except OSError:
            ids = []
    return [i.strip() for i in ids if i.strip()]


def run_job(job: Job) -> Result:
    """Run one test process and tee its output to its log directory."""

    def reset_log_dir() -> None:
        # Only for a process that starts: a cancelled run keeps the logs of the rest.
        shutil.rmtree(job.log_dir, ignore_errors=True)
        job.log_dir.mkdir(parents=True)

    summary = "no Catch2 summary"
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="sirius-unittest-") as tmp:
        env = {
            **os.environ,
            **job.env,
            "SIRIUS_TEST_LOG_DIR": str(job.log_dir),
            "TMPDIR": tmp,
        }
        proc = _launcher.popen(
            job.cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            prepare=reset_log_dir,
        )
        if proc is None:
            return Result(label=job.label, status=130, seconds=0.0, summary="")
        with proc, open(job.log_dir / "unittest.log", "wb") as log:
            for raw in proc.stdout:
                log.write(raw)
                line = raw.decode(errors="replace").rstrip("\n")
                if line.startswith(SUMMARY_PREFIXES):
                    summary = line
                if line or not job.prefix:
                    with _print_lock:
                        print(job.prefix + line, flush=True)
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
            summary.write(f"Full console log at `{result.label}/unittest.log`.\n\n")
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
    interrupted = _launcher.cancel_on_sigint()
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
        help="directory in which each run makes a new folder for the logs of its "
        "processes (default: the logs replace those in <build-dir>/test/cpp/log)",
    )
    parser.add_argument(
        "--failure-summary",
        type=Path,
        help="append Markdown diagnostics for failed processes to this file "
        "(pass --reporter console to retain Catch2 console output)",
    )
    parser.add_argument("catch2_args", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args()

    steps = args.steps.split(",")
    if unknown := [s for s in steps if s not in STEPS]:
        parser.error(f"unknown steps: {', '.join(unknown)}")

    build_dir = args.build_dir.resolve()
    binary = build_dir / UNITTEST_DIR / "sirius_unittest"
    if args.log_dir:
        # Each step empties its own folder first, so a given folder only gets a new one.
        args.log_dir.mkdir(parents=True, exist_ok=True)
        log_root = Path(
            tempfile.mkdtemp(prefix="unit-tests-", dir=args.log_dir)
        ).resolve()
    else:
        log_root = (build_dir / UNITTEST_DIR / "log").resolve()
    gpus = visible_gpus()
    # Before any step empties its log folder.
    if interrupted.is_set():
        print("Interrupted", file=sys.stderr)
        return 130
    print(f"Visible GPUs: {', '.join(gpus) or 'none'}", flush=True)
    needed = max(args.require_gpus, 1)
    if len(gpus) < needed:
        error = f"Needs {needed} GPUs, {len(gpus)} visible."
        print(error, file=sys.stderr)
        if args.failure_summary:
            with args.failure_summary.open("a", encoding="utf-8") as summary:
                summary.write(f"## C++ unit test setup failed\n\n{error}\n")
        return 1

    catch2_args = list(args.catch2_args)
    orders, _ = split_option(catch2_args, "--order")
    durations, _ = split_option(catch2_args, "--durations")
    defaults = []
    if not orders:
        defaults += ["--order", "decl"]
    if not durations:
        defaults += ["--durations", "yes"]

    # Shards must slice the same permutation, even if they start in different seconds.
    # Only replace a single dynamic seed. Leave numeric seeds (including octal), invalid
    # arguments and duplicate options to Catch2. Every prefix of "random" is accepted.
    seeds, without_seed = split_option(catch2_args, "--rng-seed")
    order = orders[0] if len(orders) == 1 else ""
    if (
        order
        and "random".startswith(order.lower())
        and seeds in ([], ["time"], ["random-device"])
    ):
        catch2_args = without_seed
        seed = str(random.SystemRandom().randrange(1, 2**32))
        print(f"Random order: --rng-seed {seed} for every process", flush=True)
        defaults += ["--rng-seed", seed]
    results: list[Result] = []
    for step in steps:
        if interrupted.is_set():
            break
        if step == "multi_gpu" and len(gpus) < 2:
            print("Skipping multi_gpu: needs at least 2 GPUs", flush=True)
            continue
        if step == "cuda_fault" and sys.platform != "linux":
            print("Skipping cuda_fault: requires Linux linker wrapping", flush=True)
            continue
        step_binary = (
            binary.with_name("sirius_cuda_fault_test")
            if step == "cuda_fault"
            else binary
        )
        cmd = ["timeout", f"{TIMEOUT_MIN[step]}m", str(step_binary)]
        cmd += [*defaults, *catch2_args, STEP_SPECS[step]]
        match step:
            case "shards":
                count = args.shards or SHARDS_PER_GPU * len(gpus)
                jobs = [
                    Job(
                        label=f"shard-{i}",
                        cmd=cmd
                        + ["--shard-count", str(count), "--shard-index", str(i)],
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
            print("Interrupted", file=sys.stderr)
            return 130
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
                print(
                    "No shard ran a test: the filter matches no test case", flush=True
                )
                step_results.append(Result("shards", 1, 0.0, "No tests ran"))
            elif all(outcome in quiet for outcome in outcomes):
                print("Every selected test case was skipped", flush=True)
                step_results.append(
                    Result("shards", ALL_TESTS_SKIPPED, 0.0, "All tests skipped")
                )
        results += step_results
        if any(r.status != 0 for r in step_results):
            print(f"Stopping after the failed {step} step", flush=True)
            break

    if interrupted.is_set():
        print("Interrupted", file=sys.stderr)
        return 130
    print(f"\nUnit test summary (logs in {log_root}/<process>/):")
    for r in results:
        print(f"{r.label:<14} exit {r.status:<4} {r.seconds:5.0f}s  {r.summary}")
    failed = [result for result in results if result.status != 0]
    if failed and args.failure_summary:
        write_failure_summary(args.failure_summary, log_root, failed)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
