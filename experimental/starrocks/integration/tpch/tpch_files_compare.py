#!/usr/bin/env python3
"""Compare a StarRocks FILES() TPC-H result TSV to DuckDB on the same parquet.

usage: tpch_files_compare.py QUERY.sql DATA_ROOT RESULT.tsv [ORACLE_CACHE.json]
"""

import json
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

import duckdb

FILES_RE = re.compile(
    r'FILES\(\s*"path"\s*=\s*"file://[^"]+/([A-Za-z0-9_]+)/\*\.parquet"\s*,\s*"format"\s*=\s*"parquet"\s*\)'
)

ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b(.*?)(?=\bLIMIT\b|;|\Z)", re.IGNORECASE | re.DOTALL)


def to_duckdb(sql: str, data_root: Path) -> str:
    def repl(match: re.Match[str]) -> str:
        return f"read_parquet('{data_root / match.group(1) / '*.parquet'}')"

    return FILES_RE.sub(repl, sql)


def parse_tsv(text: str) -> tuple[list[str], list[list[str]]]:
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("SET ")]
    if not lines:
        raise SystemExit(f"empty mysql result:\n{text}")
    header = lines[0].split("\t")
    rows = [line.split("\t") for line in lines[1:] if not line.lower().startswith(header[0].lower())]
    return header, rows


def cell_equal(got: str, want) -> bool:
    if want is None:
        return got in {"NULL", "\\N", "None"}
    if hasattr(want, "isoformat") and not isinstance(want, (int, float)):
        text = want.isoformat()
        return got == text or got == text[:10]
    try:
        have = Decimal(got)
        expected = Decimal(str(want))
    except (InvalidOperation, ValueError):
        return str(got) == str(want)
    # The FE's value has to be DuckDB's at the FE's scale: one unit of its last digit covers
    # the rounding of a quotient or an average to that scale. Where DuckDB computed a double
    # (AVG, a division), its own value is only good to about 1e-9.
    exponent = have.as_tuple().exponent
    tolerance = Decimal(1).scaleb(exponent) if isinstance(exponent, int) and exponent < 0 else Decimal(0)
    if isinstance(want, float):
        tolerance = max(tolerance, abs(expected) * Decimal("1e-9"))
    elif expected == expected.quantize(tolerance or Decimal(1)):
        # DuckDB's exact value has no digit beyond the FE's scale, so there is nothing to round.
        tolerance = Decimal(0)
    return abs(have - expected) <= tolerance


def order_columns(sql: str, names: list[str]) -> list[int]:
    """The result columns the query's own ORDER BY names. None when its last ORDER BY is a
    subquery's, or names no result column."""
    clauses = list(ORDER_BY_RE.finditer(sql))
    if not clauses:
        return []
    rest = sql[clauses[-1].start() :]
    if rest.count("(") != rest.count(")"):
        return []
    lowered = [name.lower() for name in names]
    keys = (item.split()[0].lower() for item in clauses[-1].group(1).split(",") if item.split())
    return [lowered.index(key) for key in keys if key in lowered]


def duckdb_answer(sql: str, data_root: Path) -> tuple[list[str], list[tuple]]:
    config = {}
    if os.environ.get("DUCKDB_MEMORY_LIMIT"):
        config["memory_limit"] = os.environ["DUCKDB_MEMORY_LIMIT"]
    con = duckdb.connect(config=config)
    cur = con.execute(to_duckdb(sql, data_root))
    return [desc[0] for desc in cur.description], cur.fetchall()


def cached_answer(sql: str, data_root: Path, cache: Path) -> tuple[list[str], list[tuple]]:
    """DuckDB's answer, computed once per (query, data) and reused.

    At SF1000 recomputing the oracle costs minutes per query. Dates are cached as
    ISO strings; cell_equal and the row key treat them the same as date objects.
    """
    if cache.exists():
        cached = json.loads(cache.read_text())
        return cached["names"], [tuple(row) for row in cached["rows"]]
    names, rows = duckdb_answer(sql, data_root)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps({"names": names, "rows": rows}, default=str))
    tmp.replace(cache)
    return names, rows


def main() -> None:
    query_path, data_root, tsv_path, *cache = sys.argv[1:]
    sql = Path(query_path).read_text()
    sql = sql.replace("__TPCH_DATA__", str(Path(data_root)))
    header, got_rows = parse_tsv(Path(tsv_path).read_text())
    if cache:
        names, want_rows = cached_answer(sql, Path(data_root), Path(cache[0]))
    else:
        names, want_rows = duckdb_answer(sql, Path(data_root))
    if [name.lower() for name in header] != [name.lower() for name in names]:
        raise SystemExit(f"column mismatch fe={header} duckdb={names}")
    def key(row):
        # Pair on identifiers and dates. A fractional measure may differ in its last digit
        # and must not decide which rows are the same.
        parts = []
        for cell in row:
            text = "" if cell is None else str(cell)
            if "." in text:
                try:
                    float(text)
                    continue
                except ValueError:
                    pass
            parts.append(text)
        return tuple(parts)

    got_cmp = sorted(got_rows, key=key)
    typed = sorted(want_rows, key=key)
    if len(got_cmp) != len(typed):
        raise SystemExit(f"row count fe={len(got_cmp)} duckdb={len(typed)}")
    for index, (got, want) in enumerate(zip(got_cmp, typed)):
        if len(got) != len(want):
            raise SystemExit(f"row {index} width fe={got} duckdb={want}")
        for col, (have, expected) in enumerate(zip(got, want)):
            if not cell_equal(have, expected):
                raise SystemExit(
                    f"row {index} col {names[col]}: fe={have!r} duckdb={expected!r}"
                )
    # The pairing above shows the same rows; this shows the query's order. Rows that tie on
    # every ORDER BY column may come in either order, and hold equal values in those columns.
    ordered = order_columns(sql, names)
    for index, (got, want) in enumerate(zip(got_rows, want_rows)):
        for col in ordered:
            if not cell_equal(got[col], want[col]):
                raise SystemExit(
                    f"row {index} is out of order on {names[col]}: fe={got[col]!r} duckdb={want[col]!r}"
                )
    print(f"matches DuckDB: {len(typed)} rows {names}")


if __name__ == "__main__":
    main()
