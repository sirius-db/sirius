#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Run the displaced RANGE skew campaign from the repository root.

    pixi run python test/performance/run_window_skew.py screen OUTPUT
    pixi run python test/performance/run_window_skew.py pressure OUTPUT --case hot

Use fresh output directories. L is a logical scale in SQL, not a promised cut.
The screen also runs the exact-cut C++ controls on 16 x 131072 rows.
Pressure always includes the uniform shift-L control. Use --list to preview.
"""

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_displaced_range as bench


@dataclass(frozen=True)
class Case:
    name: str
    shift: int
    partitions: tuple = ("absent", "integer")
    group: int = 0
    large: str = ""
    peers: int = 1
    hot: int = 0
    prefix: bool = False

    def layout(self):
        return self.group, self.large, self.peers, self.hot, self.hot and self.prefix


def matrix(width, rows):
    keys = ("integer", "string")
    for name, shift in [
        ("one", 1),
        ("quarter", width // 4),
        ("below", width - 1),
        ("uniform", width),
        ("above", width + 1),
        ("far", 4 * width),
        ("last", rows - 1),
        ("miss", rows),
        ("beyond", rows + 1),
    ]:
        yield Case(
            name, shift, ("absent", *keys) if shift == 1 else ("absent", "integer")
        )
    yield Case("uniform-prefix", width, prefix=True)
    yield Case("hot", rows, hot=width)
    yield Case("hot-prefix", rows, hot=width, prefix=True)
    for name, size in [
        ("singleton", 1),
        ("tiny", 32),
        ("small", 1024),
        ("sixteenth", width // 16),
        ("below", width - 1),
        ("aligned", width),
        ("above", width + 1),
        ("double", 2 * width),
        ("eight", 8 * width),
    ]:
        yield Case(
            "groups-" + name, 1, keys if size == 32 else ("integer",), group=size
        )
    for position in ("first", "middle"):
        yield Case("large-" + position, 1, keys, group=32, large=position)
    for name, peers in [("32", 32), ("1024", 1024), ("wide", 2 * width)]:
        yield Case("peers-" + name, 1, peers=peers)


def fixed_cuts(root, executable):
    log = root / "fixed.log"
    with log.open("w") as out:
        subprocess.run(
            [
                executable,
                "[range_skew_bench]",
            ],
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )
    lines = [
        line
        for line in log.read_text().splitlines()
        if line.startswith(("variant,", "uniform,", "hot,", "cuts,"))
    ]
    if len(lines) != 1 + 13 * 4 or not lines[0].startswith("variant,"):
        raise RuntimeError(
            f"Incomplete fixed-cut benchmark, check {log} and rebuild tests"
        )
    (root / "fixed.csv").write_text("\n".join(lines) + "\n")


def events(root, entity):
    for path in root.glob(f"*/{entity}/*.ndjson"):
        with path.open() as stream:
            for line in stream:
                event = json.loads(line)
                kind, data = next(iter(event["data"].items()))
                yield event["id"], event["timestamp"], kind, data


def telemetry(root):
    # Pipeline spans include queueing. MERGE_SORT and INDEX share a pipeline.
    queries = {
        i: d["instance_name"] for i, _, k, d in events(root, "Query") if k == "Init"
    }
    plans = {
        i: queries[d["query_id"]["target"]]
        for i, _, k, d in events(root, "Plan")
        if k == "Declaration"
    }
    pipelines = {
        i: (plans[d["plan_id"]["target"]], d["label"])
        for i, _, k, d in events(root, "Operator")
        if k == "Declaration"
    }
    tasks = {}
    stats = {}
    for i, t, kind, d in events(root, "Task"):
        if kind == "Created":
            key = pipelines[d["pipeline_uuid"]["target"]]
            tasks[i] = key
            row = stats.setdefault(
                key,
                dict(
                    start=t,
                    end=t,
                    tasks=0,
                    reservations=0,
                    max_requested_bytes=0,
                    failed=0,
                    output_bytes=0,
                    spill_bytes=0,
                    reload_bytes=0,
                ),
            )
            row["tasks"] += 1
            row["start"] = min(row["start"], t)
        elif kind == "Reserving":
            row = stats[tasks[i]]
            row["reservations"] += 1
            row["max_requested_bytes"] = max(
                row["max_requested_bytes"], d["requested_bytes"]
            )
        elif kind == "Finalizing":
            row = stats[tasks[i]]
            row["end"] = max(row["end"], t)
            row["failed"] += not d["success"]
    gpu = {
        i
        for i, _, k, d in events(root, "MemorySpace")
        if k == "Declaration" and d["gpu_id"]
    }
    producer = {}
    for i, _, kind, d in events(root, "DataBatch"):
        if kind == "Constructed":
            producer[i] = pipelines[d["producer_pipeline_id"]["target"]]
        elif kind == "Stationary" and d["seq"] == 1:
            stats[producer[i]]["output_bytes"] += d["memory"]["data"]["bytes"]
        elif kind == "InTransit":
            src, dst = d["source_memory"], d["dest_memory"]
            if (src["target"] in gpu) != (dst["target"] in gpu):
                field = "spill_bytes" if src["target"] in gpu else "reload_bytes"
                stats[producer[i]][field] += src["data"]["bytes"]
    for (label, pipeline), row in stats.items():
        span = (row.pop("end") - row.pop("start")) / 1e6
        yield dict(label=label, pipeline=pipeline, span_ms=span, **row)


# Summarize each measured query before taking medians. A missing endpoint
# pipeline is different from a pipeline that emitted zero bytes.
METRICS = {
    "index_tasks": ("WINDOW_INDEX(", "tasks"),
    "merge_index_ms": ("WINDOW_INDEX(", "span_ms"),
    "route_ms": ("WINDOW_ENDPOINT_ROUTE(", "span_ms"),
    "reply_ms": ("WINDOW_ENDPOINT_REPLY(", "span_ms"),
    "final_ms": ("WINDOW(", "span_ms"),
    "route_bytes": ("WINDOW_ENDPOINT_ROUTE(", "output_bytes"),
    "reply_bytes": ("WINDOW_ENDPOINT_REPLY(", "output_bytes"),
    "spill_bytes": ("", "spill_bytes"),
    "reload_bytes": ("", "reload_bytes"),
}


def pipeline_medians(rows, key, iterations):
    measured = []
    for i in range(1, iterations + 1):
        label = f"range_synth_{key}_iter{i}"
        query = [r for r in rows if r["label"] == label]
        if not any("WINDOW(" in r["pipeline"] for r in query):
            raise RuntimeError(f"Missing WINDOW telemetry for {label}")
        measured.append(query)
    for pattern, field in METRICS.values():
        samples = []
        for query in measured:
            values = [r[field] for r in query if pattern in r["pipeline"]]
            if values:
                samples.append(sum(values))
        yield median(samples) if len(samples) == iterations else ""


def run_case(args, case, root, path):
    folder = root / case.name
    if args.engine != "cpu":
        log_dir = root / "logs" / case.name
        log_dir.mkdir()
        os.environ["SIRIUS_LOG_DIR"] = str(log_dir)
        config = root / f"{case.name}.yaml"
        config.write_text(
            f"""sirius:
  topology: {{ num_gpus: 1 }}
  executor:
    pipeline: {{ num_threads: 8 }}
  memory:
    gpu: {{ usage_limit_fraction: {args.gpu_fraction} }}
  telemetry:
    enable_quent: true
    output_directory: {json.dumps(str(folder / 'telemetry'))}
    engine_name: siriusDB
"""
        )
        os.environ["SIRIUS_CONFIG_FILE"] = str(config)
    argv = [
        "--output",
        str(folder),
        "--engine",
        args.engine,
        "--batch-rows",
        str(args.width),
        "--batches",
        str(args.batches),
        "--sort-partition-mib",
        str(args.sort_mib),
        "--shift",
        str(case.shift),
        "--peer-rows",
        str(case.peers),
        "--iterations",
        str(args.iterations),
        "--warmups",
        str(args.warmups),
        "--seed",
        str(args.seed),
    ]
    for key in case.partitions:
        argv.extend(["--partition", key])
    if case.prefix:
        argv.append("--prefix")
    if case.group:
        argv.extend(["--group-rows", str(case.group)])
    if case.large:
        argv.extend(["--large-group", case.large])
    if case.hot:
        argv.extend(["--hot-rows", str(case.hot)])
    bench.main(argv, shared_input=path)
    if args.engine != "cpu":
        rows = list(telemetry(folder / "telemetry"))
        if not rows:
            raise RuntimeError(f"No Quent pipeline data in {folder}")
        with (folder / "pipelines.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    with (folder / "samples.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    for engine in sorted({s["engine"] for s in samples}):
        for key in case.partitions:
            times = [
                float(s["seconds"]) * 1000
                for s in samples
                if s["case"] == key and s["engine"] == engine
            ]
            counters = (
                pipeline_medians(rows, key, args.iterations)
                if engine == "gpu"
                else [""] * len(METRICS)
            )
            yield (
                case.name,
                engine,
                key,
                median(times),
                min(times),
                max(times),
                samples[0]["checksum"],
                *counters,
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=["screen", "pressure"])
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--case", action="append")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--engine", choices=["cpu", "gpu", "both"], default="gpu")
    parser.add_argument("--skip-fixed", action="store_true")
    parser.add_argument(
        "--unittest",
        type=Path,
        default=bench.ROOT / "build/release/test/cpp/sirius_unittest",
    )
    parser.add_argument("--width", type=int, help="logical L in rows")
    parser.add_argument("--batches", type=int, default=32, help="N/L")
    parser.add_argument("--sort-mib", type=int)
    parser.add_argument("--gpu-fraction", type=float)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()
    pressure = args.mode == "pressure"
    if args.width is None:
        args.width = 2**24 if pressure else 2**21
    if args.sort_mib is None:
        args.sort_mib = 512 if pressure else 64
    if args.gpu_fraction is None:
        args.gpu_fraction = 0.1 if pressure else 0.95
    if (
        args.width < 16
        or args.batches <= 8
        or args.sort_mib < 1
        or not 0 < args.gpu_fraction <= 1
    ):
        parser.error(
            "require L >= 16, N/L > 8, positive sort target and GPU fraction in (0,1]"
        )
    if args.iterations < 1 or args.warmups < 0 or args.seed < 0:
        parser.error("iterations must be positive and warmups and seed nonnegative")
    cases = list(matrix(args.width, args.width * args.batches))
    selected = set(args.case or [])
    if pressure:
        selected = (selected or {"hot", "large-middle", "peers-wide"}) | {"uniform"}
    if selected:
        unknown = selected - {c.name for c in cases}
        if unknown:
            parser.error(f"unknown cases {sorted(unknown)}")
        cases = [c for c in cases if c.name in selected]
    if args.list:
        for case in cases:
            print(case)
        return
    if not args.output:
        parser.error("supply a fresh output directory")
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True)
    (root / "campaign.json").write_text(
        json.dumps(
            dict(
                options=vars(args),
                cases=[vars(c) for c in cases],
                revision=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=bench.ROOT, text=True
                ).strip(),
                preload=os.environ.get("LD_PRELOAD"),
            ),
            indent=2,
            default=str,
        )
        + "\n"
    )
    if args.engine != "cpu":
        (root / "gpu.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        (root / "logs").mkdir()
        os.environ["SIRIUS_LOG_DIR"] = str(root / "logs")
        if not pressure and not args.skip_fixed:
            fixed_cuts(root, args.unittest)
    with (root / "summary.csv").open(
        "w", newline=""
    ) as stream, tempfile.TemporaryDirectory(dir=root) as tmp:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "scenario",
                "engine",
                "partition",
                "median_ms",
                "min_ms",
                "max_ms",
                "checksum",
                *METRICS,
            )
        )
        path = Path(tmp) / "input.parquet"
        previous = None
        for case in cases:
            if case.layout() != previous:
                path.unlink(missing_ok=True)
                previous = case.layout()
            print(case.name, flush=True)
            for row in run_case(args, case, root, path):
                writer.writerow(row)
                print("  ", *row[1:4], "ms", flush=True)
            stream.flush()


if __name__ == "__main__":
    main()
