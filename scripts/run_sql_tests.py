#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Run the GPU SQL tests in test/sql/gpu with DuckDB's test runner.

Each .test file loads the Sirius extension, runs its queries with DuckDB on the
CPU and then on the GPU, and fails when the two results differ. The runner is
the unittest binary of the sirius-duckdb build, so a changed or new .test file
needs no compile step.

Without arguments the files run in several runner processes at a time, two on
each visible GPU, and the output of a process is printed when it ends.

Arguments after -- go unchanged to one runner process. Invalid filters and patterns
that match no file fail with any warning option or reporter. One file:

    scripts/run_sql_tests.py -- test/sql/gpu/cte.test
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_unit_tests import Launcher, visible_gpus

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSES_PER_GPU = 2
TIMEOUT_MIN = 20

_launcher = Launcher()


def run_files(cmd: list[str], env: dict[str, str], expected: int | None) -> int:
    """Require every selector to match and every selected file to run."""
    # The listener in sirius-duckdb/test writes the case count and any selector errors
    # to a private file. It runs with every reporter and never needs a discovery run.
    with tempfile.TemporaryDirectory(prefix="sirius-sql-") as tmp:
        report = Path(tmp) / "selection"
        proc = _launcher.popen(
            cmd,
            cwd=REPO_ROOT,
            env={**env, "SIRIUS_SQL_TEST_REPORT": str(report)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if proc is None:
            return _launcher.exit_code
        stdout, stderr = _launcher.capture(proc)
        _launcher.console.write(stdout)
        _launcher.console.write(stderr, error=True)
        if proc.returncode:
            return proc.returncode
        if not report.is_file():
            # Catch handles informational options before starting a test run, also
            # among combined short options such as -sh.
            if any(
                arg in ("--help", "--libidentify")
                or re.fullmatch(r"-[^-:= ]*[h?][^:= ]*", arg)
                for arg in cmd
            ):
                return 0
            _launcher.console.write(
                "error: missing SQL test report, rebuild with make", error=True
            )
            return 1
        count, *lines = report.read_text(errors="replace").splitlines() or [""]
    selection = [
        line
        for line in lines
        if line.startswith(("no tests matched ", "invalid filter "))
    ]
    incomplete = [line for line in lines if line not in selection]
    for line in selection:
        _launcher.console.write(f"Sirius SQL selection error: {line}", error=True)
    if selection:
        return 2
    for line in incomplete:
        _launcher.console.write(f"Sirius SQL test error: {line}", error=True)
    # DuckDB prints the skip list itself, including skips inside a file.
    ran = int(count) if count.isdecimal() else 0
    if (
        incomplete
        or b"Skipped tests for the following reasons" in stderr
        or ran == 0
        or (expected is not None and ran != expected)
    ):
        _launcher.console.write("error: not every selected test file ran", error=True)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path("sirius-duckdb/build/release"),
        help="sirius-duckdb build directory (default: sirius-duckdb/build/release)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        help=f"runner processes (default: {PROCESSES_PER_GPU} per visible GPU)",
    )
    parser.add_argument("runner_args", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args()
    return _launcher.run(lambda: run_tests(args))


def run_tests(args: argparse.Namespace) -> int:
    interrupted = _launcher.interrupted
    build_dir = (REPO_ROOT / args.build_dir).resolve()
    runner = build_dir / "test/unittest"
    if not runner.is_file():
        _launcher.console.write(
            f"error: no test runner at {runner}; build first", error=True
        )
        return 1

    env = dict(os.environ)
    cache = Path(env.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    # The files skip themselves without the first two, and every process sees one GPU, so
    # an inherited value must not win: a configuration file for two GPUs fails at start.
    env.update(
        SIRIUS_TEST_GPU="1",
        SIRIUS_ENABLE_TEST_OPTIONS="1",
        # One GPU and a tenth of its memory, so several runs fit on one device.
        SIRIUS_CONFIG_FILE=str(REPO_ROOT / "sirius-duckdb/test/config.yaml"),
    )
    defaults = {
        "SIRIUS_EXTENSION_PATH": build_dir / "extension/sirius/sirius.duckdb_extension",
        "SIRIUS_TPCDS_TEST_DB_PATH": REPO_ROOT
        / "test/cpp/integration/data/duckdb/tpcds.duckdb",
        # The runner gives every run a new HOME, where the JIT kernel caches would
        # start empty and each kernel would compile again (seconds for each). These
        # are the caches of the caller's HOME, which the C++ tests also use.
        "LIBCUDF_KERNEL_CACHE_PATH": cache / "libcudf",
        "SIMPATICO_JIT_CACHE_DIR": cache / "simpatico/jit",
    }
    for name, value in defaults.items():
        env.setdefault(name, str(value))

    cmd = ["timeout", f"{TIMEOUT_MIN}m", str(runner), "--test-dir", str(REPO_ROOT)]
    # By default the runner skips the rest of a file after an error with "HTTP" or
    # "Unable to connect" in its text.
    cmd += ["--skip-error-messages", ""]
    if args.runner_args:
        selections = [(cmd + args.runner_args, env, None)]
    else:
        files = sorted(
            str(path.relative_to(REPO_ROOT))
            for path in (REPO_ROOT / "test/sql/gpu").glob("*.test")
        )
        gpus = visible_gpus(_launcher) or [""]
        if interrupted.is_set():
            _launcher.console.write("Interrupted", error=True)
            return _launcher.exit_code
        jobs = min(args.jobs or PROCESSES_PER_GPU * len(gpus), len(files))
        # DuckDB removes $ROOT/<RUN_ID> on exit. Explicitly pass "auto" even
        # when a config sets run_id. A named prefix must distinguish concurrent
        # invocations as well as the workers of each invocation.
        run_id = env.get("DUCKDB_TEST_RUN_ID") or "auto"
        prefix = f"{run_id}-{uuid.uuid4().hex}" if run_id != "auto" else None
        selections = []
        for index in range(jobs):
            # A comma joins test names with "or" in the runner's test specification.
            selected = files[index::jobs]
            gpu = gpus[index % len(gpus)]
            worker_env = {**env, "CUDA_VISIBLE_DEVICES": gpu} if gpu else dict(env)
            worker_env["DUCKDB_TEST_RUN_ID"] = f"{prefix}-{index}" if prefix else "auto"
            selections.append((cmd + [",".join(selected)], worker_env, len(selected)))

    with ThreadPoolExecutor(max_workers=len(selections)) as pool:
        codes = list(pool.map(lambda selection: run_files(*selection), selections))
    if interrupted.is_set():
        _launcher.console.write("Interrupted", error=True)
        return _launcher.exit_code
    if args.runner_args:
        return codes[0]
    _launcher.console.write(
        f"{len(files)} files in {jobs} processes: exit codes {codes}"
    )
    return _launcher.exit_code or int(any(codes))


if __name__ == "__main__":
    # Before any child exists, Ctrl-C can stop even argparse writing to a full pipe.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    sys.exit(main())
