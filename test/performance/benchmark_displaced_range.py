#!/usr/bin/env python3
"""Measure synthetic displaced RANGE queries over deterministic local Parquet.

Each case pairs the same logical order keys and values with different group
representations. Sort targets specify bytes. Use the range_control C++ tests
to check the same physical cuts and inspect published endpoint traffic.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_framed_windows import BUILD, ROOT, measure, sql_literal


PARTITIONS = {
    "absent": "",
    "integer": "g",
    "string": "gs",
    "null": "gn",
    "composite": "g, gn",
}


def main(argv=None, *, shared_input=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-rows", default=2**20, type=int)
    parser.add_argument("--batches", default=16, type=int)
    parser.add_argument("--group-rows", type=int)
    parser.add_argument(
        "--large-group",
        choices=("first", "middle"),
        help="put half the rows in one group and use --group-rows for the other groups",
    )
    parser.add_argument("--shift", default=1, type=int)
    parser.add_argument("--peer-rows", default=1, type=int)
    parser.add_argument("--key-step", default=1, type=int)
    parser.add_argument("--seed", default=17, type=int)
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--partition", action="append", choices=PARTITIONS)
    parser.add_argument("--engine", default="gpu", choices=("cpu", "gpu", "both"))
    parser.add_argument("--warmups", default=1, type=int)
    parser.add_argument("--iterations", default=3, type=int)
    parser.add_argument("--sort-partition-mib", default=0, type=int)
    parser.add_argument("--duckdb", type=Path, default=BUILD / "duckdb")
    parser.add_argument(
        "--extension",
        type=Path,
        default=BUILD / "extension/sirius/sirius.duckdb_extension",
    )
    parser.add_argument(
        "--hot-rows",
        type=int,
        help="isolate this many rows across a gap at the destination end (shift must equal N)",
    )
    args = parser.parse_args(argv)
    rows = args.batch_rows * args.batches
    default_group_rows = 32 if args.large_group else rows
    group_rows = default_group_rows if args.group_rows is None else args.group_rows
    one_group = group_rows >= rows and args.large_group is None
    partitions = args.partition or (
        list(PARTITIONS) if one_group else ["integer", "string", "composite"]
    )
    if min(args.warmups, args.sort_partition_mib, args.seed) < 0:
        parser.error("warmups, sort target and seed must be nonnegative")
    if not one_group and {"absent", "null"}.intersection(partitions):
        parser.error("absent and null partition controls require one logical group")

    if (
        min(
            args.batch_rows,
            args.batches,
            group_rows,
            args.peer_rows,
            args.key_step,
            args.iterations,
        )
        < 1
        or args.shift < 0
    ):
        parser.error("sizes and iterations must be positive and shift nonnegative")
    if args.hot_rows is not None and not (
        one_group
        and 0 < args.hot_rows < rows
        and args.shift == rows
        and args.peer_rows == args.key_step == 1
    ):
        parser.error(
            "--hot-rows requires one group, unit spacing, 0 < hot rows < N and shift N"
        )

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    # The campaign shares a deterministic input across displacements.
    path = shared_input or output / "input.parquet"
    parquet = sql_literal(path)
    group = f"id // {group_rows}"
    rank = f"id % {group_rows}"
    if args.large_group:
        large_rows = rows // 2
        start = (rows - large_rows) // 2 if args.large_group == "middle" else 0
        end = start + large_rows
        preceding = (start + group_rows - 1) // group_rows
        group = (
            f"CASE WHEN id < {start} THEN {group} WHEN id < {end} THEN {preceding} "
            f"ELSE {preceding + 1} + (id - {end}) // {group_rows} END"
        )
        rank = (
            f"CASE WHEN id < {start} THEN {rank} WHEN id < {end} THEN id - {start} "
            f"ELSE (id - {end}) % {group_rows} END"
        )
    order_key = f"({rank}) // {args.peer_rows} * {args.key_step}"
    if args.hot_rows is not None:
        # Every hit selects the first row after the gap (last before it for prefix).
        boundary = args.hot_rows if args.prefix else rows - args.hot_rows
        order_key = f"id + CASE WHEN id >= {boundary} THEN {rows}::BIGINT ELSE 0 END"
    setup = f"""COPY (
        SELECT id, ({group})::INTEGER g,
               lpad(g::VARCHAR, 12, '0') gs, NULL::INTEGER gn,
               ({order_key})::BIGINT x,
               (1 + (17 * id + 3) % 97)::INTEGER v
        FROM range({rows}) r(id) ORDER BY hash(id, {args.seed}), id
    ) TO {parquet} (FORMAT PARQUET);"""
    cli = [str(args.duckdb.resolve()), "-no-init", "-batch", "-bail"]
    if not path.exists():
        subprocess.run(cli, input=setup, text=True, check=True)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    version = subprocess.check_output(
        [*cli, "-csv", "-noheader", "-c", "SELECT version()"], text=True
    ).strip()
    frame = (
        f"UNBOUNDED PRECEDING AND {args.shift} PRECEDING"
        if args.prefix
        else f"{args.shift} FOLLOWING AND UNBOUNDED FOLLOWING"
    )
    queries = {}
    for case in partitions:
        partition = f"PARTITION BY {PARTITIONS[case]} " if PARTITIONS[case] else ""
        queries[
            case
        ] = f"""SELECT sum(window_total) AS checksum FROM (
            SELECT sum(v) OVER ({partition}ORDER BY x ASC NULLS LAST
                RANGE BETWEEN {frame}) window_total FROM read_parquet({parquet})
        );"""
    manifest = {
        **vars(args),
        "runner": "sql",
        "revision": revision,
        "duckdb_version": version,
        "rows": rows,
        "group_rows": group_rows,
        "queries": queries,
        "setup": setup,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n"
    )
    engines = ("cpu", "gpu") if args.engine == "both" else (args.engine,)
    expected_checksum = None
    with (output / "samples.csv").open("w", newline="") as samples:
        writer = csv.writer(samples)
        writer.writerow(("engine", "case", "iteration", "seconds", "checksum"))
        for engine in engines:
            for case, iteration, seconds, checksum in measure(
                args, engine, queries, label_prefix="range_synth"
            ):
                writer.writerow((engine, case, iteration, seconds, checksum))
                samples.flush()
                if expected_checksum is None:
                    expected_checksum = checksum
                if expected_checksum != checksum:
                    raise RuntimeError(
                        f"checksum mismatch for {engine} {case} iteration {iteration}"
                    )


if __name__ == "__main__":
    main()
