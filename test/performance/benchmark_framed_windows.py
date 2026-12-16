#!/usr/bin/env python3
"""Benchmark framed windows over local TPC-H orders Parquet.

Run from the repository root with the built DuckDB CLI and Sirius extension.

    pixi run python test/performance/benchmark_framed_windows.py
    pixi run python test/performance/benchmark_framed_windows.py --engine cpu
    pixi run python test/performance/benchmark_framed_windows.py --sql-only

For Quent, set SIRIUS_CONFIG_FILE to a config with telemetry enabled, such as
test/performance/tpch_telemetry_sirius.yaml. GPU queries are labeled by case
and iteration, with distinct labels for warmups. One DuckDB session runs all
selected GPU cases, so they appear under one Sirius engine in Quent.

Each query reduces its window results to one checksum. Timings include the
Parquet scan, sort, window, and final reduction. Warmups run in the same session
as the timed queries and are excluded from the CSV.

The partitioned cases use order status for large groups that can span sort
ranges and customer key for many small groups.
"""

import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "sirius-duckdb/build/release"


class WindowCase(NamedTuple):
    order_key: str
    frame: str
    partition_key: str | None = None


ROWS_DISPLACED_PREFIX = "ROWS BETWEEN UNBOUNDED PRECEDING AND 262144 PRECEDING"
RANGE_DISPLACED_SUFFIX = "RANGE BETWEEN 1048576 FOLLOWING AND UNBOUNDED FOLLOWING"
ROWS_BOUNDED = "ROWS BETWEEN 8 PRECEDING AND 8 FOLLOWING"

# Use the unique order key for ROWS and the narrow RANGE case.
# The order-date case instead exercises RANGE CURRENT ROW with many peers.
# Larger displacements exercise remote endpoints.
CASES = {
    "rows_prefix": WindowCase(
        "o_orderkey", "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW"
    ),
    "rows_suffix": WindowCase(
        "o_orderkey", "ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING"
    ),
    "rows_whole": WindowCase(
        "o_orderkey",
        "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
    ),
    "range_peer_prefix": WindowCase(
        "o_orderdate",
        "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
    ),
    "rows_displaced_prefix": WindowCase("o_orderkey", ROWS_DISPLACED_PREFIX),
    "range_displaced_suffix": WindowCase("o_orderkey", RANGE_DISPLACED_SUFFIX),
    "rows_bounded": WindowCase("o_orderkey", ROWS_BOUNDED),
    "range_bounded": WindowCase(
        "o_orderkey", "RANGE BETWEEN 16 PRECEDING AND 16 FOLLOWING"
    ),
    "partitioned_status_rows_displaced_prefix": WindowCase(
        "o_orderkey", ROWS_DISPLACED_PREFIX, "o_orderstatus"
    ),
    "partitioned_status_range_displaced_suffix": WindowCase(
        "o_orderkey", RANGE_DISPLACED_SUFFIX, "o_orderstatus"
    ),
    "partitioned_customer_range_displaced_suffix": WindowCase(
        "o_orderkey", RANGE_DISPLACED_SUFFIX, "o_custkey"
    ),
    "partitioned_customer_rows_bounded": WindowCase(
        "o_orderkey", ROWS_BOUNDED, "o_custkey"
    ),
}
TIMER = re.compile(r"Run Time \(s\): real (\d+\.\d+) user .*")


def sql_literal(path):
    return "'" + str(path).replace("'", "''") + "'"


def window_query(case, parquet):
    order_key, frame, partition_key = CASES[case]
    partition = f"PARTITION BY {partition_key} " if partition_key else ""
    return f"""SELECT sum(window_total) AS checksum
FROM (
    SELECT sum(o_totalprice) OVER (
        {partition}ORDER BY {order_key} ASC NULLS LAST {frame}
    ) AS window_total
    FROM read_parquet({sql_literal(parquet)})
);"""


def measure(args, engine, queries, *, label_prefix="framed_windows"):
    command = [str(args.duckdb.resolve()), "-no-init", "-batch", "-bail"]
    setup = []
    if engine == "gpu":
        command.append("-unsigned")
        setup = [
            f"LOAD {sql_literal(args.extension.resolve())};",
            "SET gpu_execution = true;",
            "SET enable_duckdb_fallback = false;",
            f"SET max_sort_partition_bytes = {args.sort_partition_mib * 1024**2};",
        ]

    # The label applies to the next Sirius query. Suppress the CALL's result
    # and keep it outside the timer so only the benchmark SELECT is measured.
    statements = setup
    for case, query in queries.items():
        for phase, count in (("warmup", args.warmups), ("iter", args.iterations)):
            for iteration in range(1, count + 1):
                if engine == "gpu":
                    label = sql_literal(f"{label_prefix}_{case}_{phase}{iteration}")
                    statements.extend(
                        [".once /dev/null", f"CALL sirius_set_query_label({label});"]
                    )
                if phase == "iter":
                    statements.append(".timer on")
                statements.append(query)
                if phase == "iter":
                    statements.append(".timer off")
    result = subprocess.run(
        [*command, "-csv", "-noheader", ":memory:"],
        input="\n".join(statements) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())

    lines = result.stdout.splitlines()
    case_lines = args.warmups + 2 * args.iterations
    if len(lines) != case_lines * len(queries):
        raise RuntimeError(f"Unexpected DuckDB output:\n{result.stdout}")
    for index, case in enumerate(queries):
        timed = lines[index * case_lines + args.warmups : (index + 1) * case_lines]
        for iteration, (checksum, timing) in enumerate(zip(timed[::2], timed[1::2]), 1):
            match = TIMER.fullmatch(timing)
            if not match:
                raise RuntimeError(
                    f"{case} iteration {iteration}: expected a DuckDB timer line, got {timing!r}"
                )
            yield case, iteration, match[1], checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        help="TPC-H scale directory",
        required=True,
    )
    parser.add_argument("--duckdb", type=Path, default=BUILD / "duckdb")
    parser.add_argument(
        "--extension",
        type=Path,
        default=BUILD / "extension/sirius/sirius.duckdb_extension",
    )
    parser.add_argument(
        "--case", choices=CASES, action="append", help="repeat to select multiple"
    )
    parser.add_argument("--engine", choices=("cpu", "gpu", "both"), default="gpu")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument(
        "--sort-partition-mib",
        type=int,
        default=0,
        help="GPU sort range target in MiB (use 0 for Sirius auto-sizing)",
    )
    parser.add_argument(
        "--sql-only", action="store_true", help="print the selected queries"
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.warmups < 0 or args.sort_partition_mib < 0:
        parser.error(
            "require iterations >= 1, warmups >= 0, and sort partition MiB >= 0"
        )

    orders = args.input.expanduser().resolve() / "orders"
    if not any(orders.glob("*.parquet")):
        parser.error(f"no orders Parquet files in {orders}")
    queries = {
        case: window_query(case, orders / "*.parquet") for case in args.case or CASES
    }
    if args.sql_only:
        for case, query in queries.items():
            print(f"-- {case}\n{query}\n")
        return

    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "input",
            "engine",
            "case",
            "iteration",
            "sort_partition_mib",
            "seconds",
            "checksum",
        ]
    )
    engines = ("cpu", "gpu") if args.engine == "both" else (args.engine,)
    for engine in engines:
        try:
            sort_mib = args.sort_partition_mib if engine == "gpu" else ""
            for case, iteration, seconds, checksum in measure(args, engine, queries):
                writer.writerow(
                    [
                        orders.parent,
                        engine,
                        case,
                        iteration,
                        sort_mib,
                        seconds,
                        checksum,
                    ]
                )
                sys.stdout.flush()
        except (OSError, RuntimeError) as error:
            parser.exit(1, f"{engine} benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
