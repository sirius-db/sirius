# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Write comparison.txt for a performance_test.py benchmark directory.

The table shows each engine's first and last iteration per query, the DuckDB to
Sirius speedup on the last iteration, and the validation status when the run
validated. The TOTAL row sums the queries that completed on every engine that
ran, and says how many those are when some failed. performance_test.py writes it at the end of every serial run; run
this module directly to regenerate it:

    python test/performance/comparison_report.py <benchmark_dir>
"""

import csv
import json
import math
import os
import sys

ENGINES = (("duckdb", "DuckDB"), ("sirius", "Sirius"))
BENCHMARK_NAMES = {"tpch": "TPC-H", "tpcds": "TPC-DS"}


def _query_key(name):
    digits = name.lstrip("q")
    return (0, int(digits), "") if digits.isdigit() else (1, 0, name)


def _read_runtimes(path):
    """{engine: {query: {iteration: seconds}}}, NaN for a failed run."""
    runtimes = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                seconds = float(row["runtime_s"])
            except ValueError:
                seconds = math.nan
            runtimes.setdefault(row["engine"], {}).setdefault(row["query"], {})[
                int(row["iteration"])
            ] = seconds
    return runtimes


def _read_validation(path):
    if not os.path.isfile(path):
        return {}
    with open(path, newline="") as f:
        return {row["query"].lower(): row["status"] for row in csv.DictReader(f)}


def _seconds(value):
    return "N/A" if value is None or math.isnan(value) else f"{value:.2f}s"


def _speedup(duckdb, sirius):
    if duckdb is None or sirius is None or not sirius > 0 or math.isnan(duckdb):
        return "N/A"
    return f"{duckdb / sirius:.2f}x"


def comparison_table(benchmark_dir):
    """Render the comparison table for one benchmark directory."""
    with open(os.path.join(benchmark_dir, "metadata.json")) as f:
        metadata = json.load(f)
    runtimes = _read_runtimes(
        os.path.join(benchmark_dir, metadata.get("runtime_file", "csv/runtimes.csv"))
    )
    validation = _read_validation(os.path.join(benchmark_dir, "validation.csv"))
    queries = sorted(
        {q for per_query in runtimes.values() for q in per_query if q != "TOTAL"}
        | {q for q in metadata.get("queries", [])},
        key=_query_key,
    )

    def first_last(engine, query):
        iterations = runtimes.get(engine, {}).get(query, {})
        if not iterations:
            return None, None
        return iterations[min(iterations)], iterations[max(iterations)]

    columns = [f"{label} {when}" for _, label in ENGINES for when in ("first", "last")]
    header = ["Query", *columns, "Speedup (last)"]
    if validation:
        header.append("Validation")
    ran = [engine for engine, _ in ENGINES if engine in runtimes]
    times = {q: {e: first_last(e, q) for e, _ in ENGINES} for q in queries}
    # A query failed on one engine would drop out of only that engine's sum and
    # skew the speedup, so the totals cover the queries every engine completed.
    complete = [
        q
        for q in queries
        if all(t is not None and math.isfinite(t) for e in ran for t in times[q][e])
    ]
    times["TOTAL"] = {
        e: tuple(
            sum(times[q][e][i] for q in complete) if e in ran and complete else None
            for i in (0, 1)
        )
        for e, _ in ENGINES
    }
    rows = []
    for query in [*queries, "TOTAL"]:
        if query != "TOTAL":
            label = query.upper()
        elif len(complete) < len(queries):
            label = f"TOTAL ({len(complete)}/{len(queries)} queries)"
        else:
            label = "TOTAL"
        cells = [label]
        for engine, _ in ENGINES:
            cells += [_seconds(t) for t in times[query][engine]]
        cells.append(_speedup(times[query]["duckdb"][1], times[query]["sirius"][1]))
        if validation:
            cells.append(validation.get(query, "") if query != "TOTAL" else "")
        rows.append(cells)

    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]

    def line(cells):
        return " | ".join(
            c.ljust(w) if i == 0 else c.rjust(w)
            for i, (c, w) in enumerate(zip(cells, widths))
        ).rstrip()

    separator = "-+-".join("-" * w for w in widths)
    scale = metadata.get("scale_factor")
    benchmark = metadata.get("benchmark", "tpch")
    title = (
        f"{BENCHMARK_NAMES.get(benchmark, benchmark)} results"
        + (f" (SF{scale})" if scale is not None else "")
        + f": profile {metadata.get('profile')}, engine {metadata.get('engine')}, "
        f"{metadata.get('iterations')} iteration(s)"
    )
    out = [title, "", line(header), separator]
    out += [line(r) for r in rows[:-1]]
    out += [separator, line(rows[-1])]
    if validation:
        counts = {}
        for status in validation.values():
            counts[status] = counts.get(status, 0) + 1
        out += [
            "",
            "Validation: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())),
        ]
    return "\n".join(out) + "\n"


def write_comparison(benchmark_dir):
    """Write <benchmark_dir>/comparison.txt and return its path."""
    path = os.path.join(benchmark_dir, "comparison.txt")
    with open(path, "w") as f:
        f.write(comparison_table(benchmark_dir))
    return path


def main(argv):
    if len(argv) != 2:
        raise SystemExit(f"Usage: {argv[0]} <benchmark_dir>")
    path = write_comparison(argv[1])
    with open(path) as f:
        sys.stdout.write(f.read())


if __name__ == "__main__":
    main(sys.argv)
