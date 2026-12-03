#!/usr/bin/env python3
"""Smoke-test native, Parquet and nvrtc_jit GPU queries through a packaged Sirius extension."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duckdb", type=Path, required=True)
    parser.add_argument("--extension", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sirius-v2-smoke-") as directory:
        scratch = Path(directory)
        parquet = scratch / "numbers.parquet"
        sql = f"""
.bail on
.mode list
.headers off
LOAD {literal(args.extension.resolve())};
SET sirius_log_backend = 'duckdb';
CALL enable_logging(storage='stdout');
SET gpu_execution = false;
CREATE TABLE numbers AS SELECT i::BIGINT AS id FROM range(100000) t(i);
CHECKPOINT;
COPY numbers TO {literal(parquet)} (FORMAT PARQUET, COMPRESSION ZSTD);
SET enable_duckdb_fallback = false;
SET gpu_execution = true;
SELECT SUM(id) FROM numbers WHERE id > 10;
SELECT SUM(id) FROM read_parquet({literal(parquet)}) WHERE id > 10;
SET expression_evaluator_strategy = 'nvrtc_jit';
SELECT SUM(id) FROM numbers WHERE id + 1 > 11;
"""
        print(sql, file=sys.stderr, flush=True)
        results = completed = 0
        compiles = None
        # Check known sums and GPU completions; forward diagnostics as they arrive.
        expected = str(sum(range(11, 100000)))
        with subprocess.Popen(
            [
                str(args.duckdb.resolve()),
                "-unsigned",
                "-no-agent",
                str(scratch / "smoke.db"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            # An empty kernel cache, so the nvrtc_jit query has to compile its kernel with NVRTC.
            env=os.environ
            | {
                "SIMPATICO_JIT_CACHE_DIR": str(scratch / "jit-cache"),
                "SIMPATICO_JIT_STATS": "1",
            },
        ) as process:
            try:
                process.stdin.write(sql)
                process.stdin.close()
            except BrokenPipeError:
                pass
            for line in process.stdout:
                print(line, end="", file=sys.stderr, flush=True)
                results += line.strip() == expected
                completed += "Transparent GPU execution: query completed" in line
                if match := re.search(r"\[jit-stats .*\bcompiles=(\d+)", line):
                    compiles = int(match.group(1))
            if process.wait():
                raise RuntimeError(f"DuckDB exited {process.returncode}")
        if results != 3 or completed != 3:
            raise AssertionError(
                f"Expected 3 correct results and 3 GPU executions; got {results} and {completed}"
            )
        if not compiles:
            raise AssertionError(
                f"Expected an NVRTC kernel compilation; got {compiles}"
            )
        print("Passed native, Parquet and nvrtc_jit GPU smoke checks", file=sys.stderr)


if __name__ == "__main__":
    main()
