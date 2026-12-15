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

Arguments after -- go to one runner process, for example one file:

    scripts/run_sql_tests.py -- test/sql/gpu/cte.test
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_unit_tests import Launcher, visible_gpus

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSES_PER_GPU = 2
TIMEOUT_MIN = 20

# Starts a process and records it under one lock, so cancel() reaches every one.
_launcher = Launcher()


def selected_names(cmd: list[str], env: dict[str, str]) -> list[str] | str:
    """The names of the tests that the runner's arguments select, or its error text."""
    result = subprocess.run(
        cmd + ["--list-test-names-only"],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if "Error(s) in input" in result.stdout:
        return result.stdout.strip()
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def selector_error(runner_args: list[str], names: list[str]) -> str | None:
    """Why the arguments do not select what they name, or None.

    The runner runs what it can parse of a test specification and returns 0: a name that
    matches no file is dropped, and so is the rest of a malformed specification. So every
    part of an argument that looks like a selector must be a name the runner listed, a
    pattern that matches one, or a [tag].
    """
    if not names:
        return "the arguments select no test"
    for arg in runner_args:
        if arg.startswith("-"):
            continue
        for part in arg.split(","):
            looks_like_selector = (
                part.startswith("test/")
                or ".test" in part
                or any(c in part for c in "[]*")
            )
            if not looks_like_selector:
                continue  # the value of an option
            if re.fullmatch(r"~?(\[[^\[\]]+\])+", part):
                continue
            if "[" in part or "]" in part:
                return f"'{part}' is not a test name or a [tag]"
            if not fnmatch.filter(names, part):
                return f"'{part}' matches no test"
    return None


def run_files(cmd: list[str], env: dict[str, str], expected: int | None) -> int:
    """Run one runner process and fail unless every selected file ran.

    The runner exits with 0 when a file skips itself.
    """
    proc = _launcher.popen(
        cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if proc is None:
        return 130
    try:
        text = proc.communicate()[0].decode(errors="replace")
    except KeyboardInterrupt:
        # Only the main thread gets here: the run of one process. Ctrl-C does not reach
        # the test in timeout's process group, but timeout passes SIGTERM on to it.
        _launcher.cancel()
        proc.wait()
        raise
    sys.stdout.write(text)
    sys.stdout.flush()
    if proc.returncode:
        return proc.returncode
    ran = re.search(r"All tests passed \(\d+ assertions? in (\d+) test cases?\)", text)
    skipped = "Skipped tests for the following reasons" in text
    if skipped or not ran or (expected is not None and int(ran.group(1)) != expected):
        print("error: not every selected test file ran", file=sys.stderr)
        return 1
    return 0


def run_tests() -> int:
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

    build_dir = (REPO_ROOT / args.build_dir).resolve()
    runner = build_dir / "test/unittest"
    if not runner.is_file():
        print(f"error: no test runner at {runner}; build first", file=sys.stderr)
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
        for arg in args.runner_args:
            option = re.split("[=:]", arg)[0]
            if option in ("-o", "--out", "-r", "--reporter"):
                print(
                    f"error: {option} is not supported: the script reads the summary"
                    " of the runner from its output",
                    file=sys.stderr,
                )
                return 2
        names = selected_names(cmd[2:] + args.runner_args, env)
        error = (
            names if isinstance(names, str) else selector_error(args.runner_args, names)
        )
        if error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        return run_files(cmd + args.runner_args, env, len(names))

    files = sorted(
        str(path.relative_to(REPO_ROOT))
        for path in (REPO_ROOT / "test/sql/gpu").glob("*.test")
    )
    gpus = visible_gpus() or [""]
    jobs = min(args.jobs or PROCESSES_PER_GPU * len(gpus), len(files))

    def run(index: int) -> int:
        # A comma joins test names with "or" in the runner's test specification.
        selected = files[index::jobs]
        gpu = gpus[index % len(gpus)]
        return run_files(
            cmd + [",".join(selected)],
            {**env, "CUDA_VISIBLE_DEVICES": gpu} if gpu else env,
            len(selected),
        )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        try:
            codes = list(pool.map(run, range(jobs)))
        except KeyboardInterrupt:
            # Before the pool waits for its threads: they read from the processes.
            _launcher.cancel()
            raise
    print(f"{len(files)} files in {jobs} processes: exit codes {codes}")
    return 1 if any(codes) else 0


def main() -> int:
    try:
        return run_tests()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
