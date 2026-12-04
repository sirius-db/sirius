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
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_unit_tests import visible_gpus

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSES_PER_GPU = 2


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

    build_dir = (REPO_ROOT / args.build_dir).resolve()
    runner = build_dir / "test/unittest"
    if not runner.is_file():
        print(f"error: no test runner at {runner}; build first", file=sys.stderr)
        return 1

    env = dict(os.environ)
    cache = Path(env.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    defaults = {
        # The files skip themselves without these two.
        "SIRIUS_TEST_GPU": "1",
        "SIRIUS_ENABLE_TEST_OPTIONS": "1",
        "SIRIUS_EXTENSION_PATH": build_dir / "extension/sirius/sirius.duckdb_extension",
        # One GPU and a tenth of its memory, so several runs fit on one device.
        "SIRIUS_CONFIG_FILE": REPO_ROOT / "sirius-duckdb/test/config.yaml",
        "SIRIUS_TEST_DATA": REPO_ROOT / "test/cpp/integration/data",
        # The runner gives every run a new HOME, where the JIT kernel caches would
        # start empty and each kernel would compile again (seconds for each). These
        # are the caches of the caller's HOME, which the C++ tests also use.
        "LIBCUDF_KERNEL_CACHE_PATH": cache / "libcudf",
        "SIMPATICO_JIT_CACHE_DIR": cache / "simpatico/jit",
    }
    for name, value in defaults.items():
        env.setdefault(name, str(value))

    cmd = [str(runner), "--test-dir", str(REPO_ROOT)]
    if args.runner_args:
        return subprocess.run(cmd + args.runner_args, cwd=REPO_ROOT, env=env).returncode

    files = sorted(
        str(path.relative_to(REPO_ROOT))
        for path in (REPO_ROOT / "test/sql/gpu").glob("*.test")
    )
    gpus = visible_gpus() or [""]
    jobs = min(args.jobs or PROCESSES_PER_GPU * len(gpus), len(files))

    def run(index: int) -> int:
        # A comma joins test names with "or" in the runner's test specification.
        spec = ",".join(files[index::jobs])
        gpu = gpus[index % len(gpus)]
        result = subprocess.run(
            cmd + [spec],
            cwd=REPO_ROOT,
            env={**env, "CUDA_VISIBLE_DEVICES": gpu} if gpu else env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        sys.stdout.buffer.write(result.stdout)
        sys.stdout.flush()
        return result.returncode

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(run, range(jobs)))
    print(f"{len(files)} files in {jobs} processes: exit codes {codes}")
    return 1 if any(codes) else 0


if __name__ == "__main__":
    sys.exit(main())
