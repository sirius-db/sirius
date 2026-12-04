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

Arguments after -- go to the runner, for example one file:

    scripts/run_sql_tests.py -- test/sql/gpu/cte.test
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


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
    parser.add_argument("runner_args", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args()

    build_dir = (REPO_ROOT / args.build_dir).resolve()
    runner = build_dir / "test/unittest"
    if not runner.is_file():
        print(f"error: no test runner at {runner}; build first", file=sys.stderr)
        return 1

    env = dict(os.environ)
    defaults = {
        # The files skip themselves without these two.
        "SIRIUS_TEST_GPU": "1",
        "SIRIUS_ENABLE_TEST_OPTIONS": "1",
        "SIRIUS_EXTENSION_PATH": build_dir / "extension/sirius/sirius.duckdb_extension",
        # One GPU and a tenth of its memory, so several runs fit on one device.
        "SIRIUS_CONFIG_FILE": REPO_ROOT / "sirius-duckdb/test/config.yaml",
        "SIRIUS_TEST_DATA": REPO_ROOT / "test/cpp/integration/data",
        # The runner gives every run a new HOME, where the JIT kernel caches would
        # start empty and each kernel would compile again (seconds for each).
        "LIBCUDF_KERNEL_CACHE_PATH": build_dir / "jit-cache/libcudf",
        "SIMPATICO_JIT_CACHE_DIR": build_dir / "jit-cache/simpatico",
    }
    for name, value in defaults.items():
        env.setdefault(name, str(value))

    cmd = [str(runner), "--test-dir", str(REPO_ROOT)]
    cmd += args.runner_args or ["test/sql/gpu/*"]
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
