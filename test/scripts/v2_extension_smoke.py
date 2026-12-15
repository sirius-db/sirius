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
    parser.add_argument(
        "--released",
        action="store_true",
        help="the extension is a release build: it must register no distributed setting or function",
    )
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
SELECT 'profiler_start', typeof(ok), * FROM profiler_start();
SELECT 'profiler_stop', typeof(ok), * FROM profiler_stop();
SELECT 'distributed settings: ' || count(*) FROM duckdb_settings()
WHERE name LIKE 'sirius_exchange%' OR name = 'sirius_distributed_query_id';
SELECT 'distributed functions: ' || count(DISTINCT function_name) FROM duckdb_functions()
WHERE function_name LIKE 'sirius_worker_%';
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
        profiler_rows = []
        compiles = None
        distributed_settings = None
        distributed_functions = None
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
                if line.startswith(("profiler_start|", "profiler_stop|")):
                    profiler_rows.append(line.strip())
                results += line.strip() == expected
                completed += "Transparent GPU execution: query completed" in line
                if match := re.search(r"\[jit-stats .*\bcompiles=(\d+)", line):
                    compiles = int(match.group(1))
                if line.startswith("distributed settings: "):
                    distributed_settings = int(line.split(": ")[1])
                if line.startswith("distributed functions: "):
                    distributed_functions = int(line.split(": ")[1])
            if process.wait():
                raise RuntimeError(f"DuckDB exited {process.returncode}")
        if profiler_rows != [
            "profiler_start|BOOLEAN|true",
            "profiler_stop|BOOLEAN|true",
        ]:
            raise AssertionError(f"Unexpected profiler results: {profiler_rows}")
        if results != 3 or completed != 3:
            raise AssertionError(
                f"Expected 3 correct results and 3 GPU executions; got {results} and {completed}"
            )
        if not compiles:
            raise AssertionError(
                f"Expected an NVRTC kernel compilation; got {compiles}"
            )
        if args.released and (distributed_settings != 0 or distributed_functions != 0):
            raise AssertionError(
                f"A release build registers {distributed_settings} distributed settings and "
                f"{distributed_functions} distributed functions; expected 0 of each"
            )
        print("Passed native, Parquet and nvrtc_jit GPU smoke checks", file=sys.stderr)


if __name__ == "__main__":
    main()
