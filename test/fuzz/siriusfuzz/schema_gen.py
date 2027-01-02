# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Random schemas and data.

Every table gets an integer key column ``k`` drawn from a small shared pool so
joins and equality predicates produce matches; the remaining columns cover the
configured types. Values come from a shared per-kind pool with probability
``data.common_value_ratio`` and are otherwise uniform in a bounded range.
"""

from __future__ import annotations

import datetime as dt
import decimal
import random
import string
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from . import query_shapes, sqltypes as st
from .config import FuzzConfig


def string_flags(values: Iterable[str]) -> tuple[bool, bool]:
    """Whether the column contains non-ASCII text or strings over 40 bytes."""
    utf8 = long_string = False
    for value in values:
        utf8 |= not value.isascii()
        long_string |= len(value.encode("utf8")) > 40
        if utf8 and long_string:
            break
    return utf8, long_string


@dataclass
class Column:
    name: str
    type: st.SqlType
    null_ratio: float = 0.0
    all_null: bool = False
    no_null: bool = False
    # SQL-generated fact payloads have no Python rows to scan for coverage.
    generated_string_flags: tuple[bool, bool] | None = None

    def ddl(self) -> str:
        return f'"{self.name}" {self.type.name}'


@dataclass
class Table:
    name: str
    columns: list[Column]
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    insert_select: str | None = None
    generated_rows: int | None = None

    @property
    def row_count(self) -> int:
        return (
            self.generated_rows if self.generated_rows is not None else len(self.rows)
        )

    def create_sql(self) -> str:
        cols = ", ".join(c.ddl() for c in self.columns)
        return f'CREATE TABLE "{self.name}" ({cols});'

    def insert_sql(self, order: list[int] | None = None, batch: int = 500) -> list[str]:
        if self.insert_select is not None:
            return [self.insert_select]
        idx = order if order is not None else list(range(len(self.rows)))
        stmts: list[str] = []
        for start in range(0, len(idx), batch):
            chunk = idx[start : start + batch]
            values = ",\n".join(
                "("
                + ", ".join(
                    st.render_insert_value(v, c.type)
                    for v, c in zip(self.rows[i], self.columns)
                )
                + ")"
                for i in chunk
            )
            stmts.append(f'INSERT INTO "{self.name}" VALUES\n{values};')
        return stmts


@dataclass
class Dataset:
    tables: list[Table]
    seed: int
    shape_tables: list[Table] = field(default_factory=list)

    @property
    def all_tables(self) -> list[Table]:
        return self.tables + self.shape_tables

    @property
    def has_facts(self) -> bool:
        return any(t.name.startswith("f") for t in self.tables)

    def schema_sql(self) -> str:
        return "\n".join(t.create_sql() for t in self.all_tables)

    def data_sql(self, permutation_seed: int | None = None) -> str:
        """INSERT statements; with a seed, rows are inserted in a shuffled order."""
        out: list[str] = []
        rng = random.Random(permutation_seed) if permutation_seed is not None else None
        for t in self.all_tables:
            if t.insert_select is not None:
                if rng is None or t.row_count < 2:
                    out.append(t.insert_select)
                else:
                    # Put a nonzero row first even for tiny facts, then shuffle the rest.
                    first = rng.randrange(1, t.row_count)
                    order = f" ORDER BY (i = {first}) DESC, hash(i + {first}), i"
                    out.append(t.insert_select.replace(" r(i);", " r(i)" + order + ";"))
                continue
            order = list(range(len(t.rows)))
            if rng is not None:
                rng.shuffle(order)
            out.extend(t.insert_sql(order))
        return "\n".join(out)

    def table(self, name: str) -> Table:
        for t in self.all_tables:
            if t.name == name:
                return t
        raise KeyError(name)


def _shape_tables(seed: int) -> list[Table]:
    """Keep the edge groups stable while varying ties, payloads and partition sizes."""
    rng = random.Random(seed)
    rows = [
        (0, 0, 1, 2),
        (1, 0, 1, 3),
        (2, 0, None, None),
        (3, 1, 1, None),
        (4, 1, 1, None),  # all-NULL list
        (5, 2, 1, 4),
        (6, 2, 1, None),  # empty correlated RHS
        (7, 3, 1, 4),  # NULL-only RHS
        (8, 4, 1, 7),
        (9, 4, 1, 4),  # equal and unequal probes
    ]
    for i in range(10, rng.randint(16, 32)):
        rows.append((i, 0, rng.choice((None, 0, 1, 2)), rng.randrange(-3, 30)))
    lookup = [
        (0, 0, 2),
        (1, 0, None),
        (2, 1, 3),
        (3, 3, None),
        (4, 4, 7),
        (5, 4, 7),
        (6, 0, 3),
        (7, 0, 2),
    ]
    return [
        Table(
            "sample_rows",
            [Column(n, st.INTEGER) for n in ("id", "grp", "score", "v")]
            + [Column("word", st.VARCHAR)],
            [(*row, None if row[3] is None else f"word{row[3]}") for row in rows],
        ),
        Table(
            "sample_lookup", [Column(n, st.INTEGER) for n in ("id", "grp", "v")], lookup
        ),
    ]


# --------------------------------------------------------------------------


_COMMON_WORDS = [
    "",
    "a",
    "apple",
    "banana",
    "cherry",
    "Apple",
    "APPLE",
    "ab_c",
    "a%b",
    "100%",
    "x_y_z",
    "it's",
    "  padded  ",
    "tab\there",
    "New York",
    "zebra",
    "0",
    "42",
    "-1",
    "3.14",
    "2020-01-01",
    "null",
    "NULL",
]
_UNICODE_WORDS = ["café", "naïve", "日本語", "Ünïcödé", "😀", "ß", "Ω", "ελληνικά"]


class DataGenerator:
    def __init__(self, config: FuzzConfig, rng: random.Random):
        self.cfg = config
        self.rng = rng
        self.types = st.types_from_names(
            config.features.types, config.types.decimal_widths
        )
        if config.types.hugeint:
            self.types.append(st.HUGEINT)
        if config.types.uhugeint:
            self.types.append(st.UHUGEINT)
        if config.types.array:
            self.types.append(st.INTEGER_ARRAY_3)
        self._pools: dict[str, list[Any]] = {}

    # -- pools -------------------------------------------------------------

    def _build_pools(self) -> None:
        rng = self.rng
        ints = [-3, -2, -1, 0, 1, 2, 3, 5, 7, 10, 42, 99, 100, 127, 255, 1000]
        self._pools["int"] = ints + [rng.randint(-50, 50) for _ in range(8)]
        self._pools["float"] = [
            0.0,
            1.0,
            -1.0,
            0.5,
            2.5,
            -3.25,
            10.0,
            100.0,
            0.1,
            0.2,
            0.3,
            1e-3,
            123.456,
        ] + [round(rng.uniform(-100, 100), 3) for _ in range(6)]
        self._pools["decimal"] = [
            decimal.Decimal(v)
            for v in ("0", "1", "-1", "0.5", "2.25", "10", "99.99", "-42.42", "100")
        ]
        base = dt.date(2020, 1, 1)
        self._pools["date"] = [
            base + dt.timedelta(days=d) for d in (0, 1, 30, 31, 59, 365, -1, -365)
        ]
        self._pools["timestamp"] = [
            dt.datetime(2020, 1, 1, 0, 0, 0),
            dt.datetime(2020, 1, 1, 12, 30, 45),
            dt.datetime(2021, 6, 15, 23, 59, 59),
            dt.datetime(1999, 12, 31, 23, 59, 59),
            dt.datetime(2000, 2, 29, 1, 2, 3),
        ]
        words = list(_COMMON_WORDS)
        if self.cfg.data.strings.charset == "unicode":
            words += _UNICODE_WORDS
        elif self.cfg.data.strings.charset == "utf8":
            words += ["café", "東京", "😀"]
        self._pools["varchar"] = self._bounded_strings(words)
        self._pools["bool"] = [True, False]
        if self.cfg.types.array:
            self._pools["array"] = [[0, 0, 0], [1, 2, 3], [-1, 0, 1]]

    def pool(self, kind: str) -> list[Any]:
        if not self._pools:
            self._build_pools()
        return self._pools[kind]

    def _bounded_strings(self, words: list[str]) -> list[str]:
        limit = self.cfg.data.strings.max_len
        return [word for word in words if len(word.encode("utf8")) <= limit]

    # -- schema ------------------------------------------------------------

    def generate(self, seed: int) -> Dataset:
        """The dataset is a function of ``seed`` alone, so replay can rebuild it;
        the value pools it builds stay for the queries generated over it."""
        self.rng = rng = random.Random(seed)
        self._build_pools()
        large = (
            self.cfg.data.large.fraction > 0
            and rng.random() < self.cfg.data.large.fraction
        )
        self._large = large
        self._long_string_used = False
        lo, hi = self.cfg.data.large.dims if large else self.cfg.data.tables
        n_tables = rng.randint(lo, hi)
        tables: list[Table] = []
        for ti in range(n_tables):
            n_cols = rng.randint(2, 7)
            cols = [Column("k", rng.choice([st.INTEGER, st.BIGINT]), null_ratio=0.0)]
            # Guarantee at least one varchar and one non-key numeric column per table so
            # every operator family (string functions, arithmetic aggregates) has targets.
            forced = [
                st.VARCHAR,
                rng.choice([t for t in self.types if t.is_numeric] or [st.INTEGER]),
            ]
            for ci in range(n_cols):
                typ = forced[ci] if ci < len(forced) else rng.choice(self.types)
                cols.append(Column(f"c{ci}_{_abbrev(typ)}", typ))
            for c in cols[1:]:
                self._assign_nulls(c)
            rows_lo, rows_hi = self.cfg.data.rows
            n_rows = rng.randint(rows_lo, rows_hi)
            table = Table(f"t{ti}", cols)
            table.rows = [tuple(self.value(c) for c in cols) for _ in range(n_rows)]
            if large:
                table.rows = [(i, *row[1:]) for i, row in enumerate(table.rows)]
            tables.append(table)
        if large:
            fact_lo, fact_hi = self.cfg.data.large.fact_tables
            dims = list(tables)
            for fi in range(rng.randint(fact_lo, fact_hi)):
                tables.append(self._fact_table(fi, dims))
        fixtures = (
            _shape_tables(seed) if query_shapes.enabled(self.cfg.features) else []
        )
        return Dataset(tables, seed, fixtures)

    def _fact_table(self, index: int, dims: list[Table]) -> Table:
        rng = self.rng
        columns = [Column("k", st.BIGINT)]
        columns += [Column(f"fk_{dim.name}", st.INTEGER) for dim in dims]
        payload_count = rng.randint(3, 6)
        forced = [
            st.VARCHAR,
            rng.choice([t for t in self.types if t.is_numeric] or [st.INTEGER]),
        ]
        for ci in range(payload_count):
            typ = forced[ci] if ci < len(forced) else rng.choice(self.types)
            columns.append(Column(f"c{ci}_{_abbrev(typ)}", typ))
        count = rng.randint(*self.cfg.data.large.fact_rows)
        select = ["i"]
        large = self.cfg.data.large
        null_cut = round(1000 * large.null_fk_ratio)
        dangling_cut = null_cut + round(1000 * large.dangling_fk_ratio)
        skew_cut = round(1000 * large.skew)
        for dim in dims:
            salt = rng.randrange(1, 100000)
            odd = rng.randrange(1, 1000) * 2 + 1
            n = len(dim.rows)
            valid = f"CASE WHEN ((i * {odd} + {salt}) % 1000) < {skew_cut} THEN ((i * 13 + {salt}) % {min(n, 10)}) ELSE ((i * {odd} + {salt}) % {n}) END"
            selector = f"((i * 31 + {salt}) % 1000)"
            select.append(
                f"CASE WHEN {selector} < {null_cut} THEN NULL "
                f"WHEN {selector} < {dangling_cut} THEN {n} + ((i + {salt}) % 97) "
                f"ELSE {valid} END"
            )
        for col in columns[1 + len(dims) :]:
            pool = [self._fit(value, col.type) for value in self.pool(col.type.kind)]
            odd = rng.randrange(1, 1000) * 2 + 1
            salt = rng.randrange(1, 100000)
            if col.type.kind == "varchar":
                # The SQL selector repeats after at most len(pool) rows. Tiny
                # facts or a non-coprime stride may visit only part of the pool.
                col.generated_string_flags = string_flags(
                    pool[(i * odd + salt) % len(pool)]
                    for i in range(min(count, len(pool)))
                )
            arms = " ".join(
                f"WHEN {j} THEN "
                + (
                    f"CAST({st.render_insert_value(value, col.type)} AS {col.type.name})"
                    if col.type.kind == "decimal"
                    else st.render_insert_value(value, col.type)
                )
                for j, value in enumerate(pool)
            )
            select.append(
                f"CAST(CASE ((i * {odd} + {salt}) % {len(pool)}) {arms} END AS {col.type.name})"
            )
        statement = (
            f'INSERT INTO "f{index}" SELECT '
            + ", ".join(select)
            + f" FROM range({count}) r(i);"
        )
        return Table(
            f"f{index}", columns, insert_select=statement, generated_rows=count
        )

    def _assign_nulls(self, col: Column) -> None:
        nulls = self.cfg.nulls
        if self.cfg.data.null_density_extremes:
            extreme = self.rng.random()
            if extreme < 0.02:
                col.all_null = True
                col.null_ratio = 1.0
                return
            if extreme < 0.04:
                col.no_null = True
                col.null_ratio = 0.0
                return
        if self.rng.random() < nulls.all_null_column_probability:
            col.all_null = True
            col.null_ratio = 1.0
        elif nulls.column_null_ratio > 0:
            col.null_ratio = min(1.0, self.rng.uniform(0, 2 * nulls.column_null_ratio))

    # -- values ------------------------------------------------------------

    def value(self, col: Column) -> Any:
        if col.all_null or (col.null_ratio > 0 and self.rng.random() < col.null_ratio):
            return None
        return self.typed_value(col.type)

    def typed_value(self, typ: st.SqlType) -> Any:
        rng = self.rng
        kind = typ.kind
        if rng.random() < self.cfg.data.edge_values.probability:
            edge = self._edge_value(typ)
            if edge is not None:
                return edge
        if rng.random() < self.cfg.data.common_value_ratio:
            v = rng.choice(self.pool(kind))
            return self._fit(v, typ)
        if kind == "bool":
            return rng.random() < 0.5
        if kind == "int":
            if typ.bits == 128 and rng.random() < 0.2:
                magnitude = (1 << 64) + rng.randint(0, 1000)
                return magnitude if not typ.signed or rng.random() < 0.5 else -magnitude
            lo, hi = self._int_bounds(typ)
            return rng.randint(lo, hi)
        if kind == "float":
            return round(rng.uniform(-1000, 1000), rng.choice([0, 1, 2, 3, 6]))
        if kind == "decimal":
            digits = min(typ.precision - typ.scale, 6)
            whole = rng.randint(-(10**digits) + 1, 10**digits - 1)
            frac = rng.randint(0, 10**typ.scale - 1)
            return decimal.Decimal(
                f"{whole}.{frac:0{typ.scale}d}" if typ.scale else str(whole)
            )
        if kind == "date":
            return dt.date(1990, 1, 1) + dt.timedelta(days=rng.randint(0, 365 * 45))
        if kind == "timestamp":
            base = dt.datetime(1990, 1, 1) + dt.timedelta(
                seconds=rng.randint(0, 365 * 45 * 86400)
            )
            return self._fit(
                base + dt.timedelta(microseconds=rng.randint(0, 999999)), typ
            )
        if kind == "varchar":
            return self._random_string()
        if kind == "array":
            return [rng.randint(-10, 10) for _ in range(3)]
        raise ValueError(kind)

    def _fit(self, v: Any, typ: st.SqlType) -> Any:
        """Clamp a pool value into the type's domain."""
        if typ.kind == "int":
            lo, hi = typ.int_range()
            return max(lo, min(hi, int(v)))
        if typ.kind == "decimal":
            with decimal.localcontext() as context:
                context.prec = max(50, typ.precision + 5)
                q = decimal.Decimal(1).scaleb(-typ.scale)
                fitted = decimal.Decimal(v).quantize(q)
                maximum = decimal.Decimal(10) ** (typ.precision - typ.scale) - q
                return max(-maximum, min(maximum, fitted))
        if typ.kind == "float" and typ.bits == 32:
            return float(f"{float(v):.7g}")
        if typ.kind == "timestamp":
            if typ.name == "TIMESTAMP_S":
                return v.replace(microsecond=0)
            if typ.name == "TIMESTAMP_MS":
                return v.replace(microsecond=(v.microsecond // 1000) * 1000)
        return v

    def _int_bounds(self, typ: st.SqlType) -> tuple[int, int]:
        type_lo, type_hi = typ.int_range()
        span = {"small": 1000, "medium": 1_000_000, "full": None}[
            self.cfg.data.numeric_range
        ]
        if span is None:
            return type_lo, type_hi
        lo = max(type_lo, -span if typ.signed else 0)
        hi = min(type_hi, span)
        return lo, hi

    def _edge_value(self, typ: st.SqlType) -> Any:
        ev = self.cfg.data.edge_values
        rng = self.rng
        if typ.kind == "int" and ev.int_extremes:
            lo, hi = typ.int_range()
            return rng.choice([lo, hi, 0, -1 if typ.signed else 0])
        if typ.kind == "float":
            choices: list[float] = []
            if ev.negative_zero:
                choices.append(-0.0)
            if ev.nan_inf:
                choices += [float("nan"), float("inf"), float("-inf")]
            if ev.rounding_ties:
                choices += [2.5, 0.125, -1.5]
            return rng.choice(choices) if choices else None
        if typ.kind == "date" and ev.date_extremes:
            # Without date_beyond_ns the extremes stay inside what a
            # nanosecond timestamp can hold.
            return rng.choice(
                [dt.date(1970, 1, 1), dt.date(1, 1, 1), dt.date(9999, 12, 31)]
                if ev.date_beyond_ns
                else [dt.date(1970, 1, 1), dt.date(1677, 9, 22), dt.date(2262, 4, 11)]
            )
        if typ.kind == "timestamp" and ev.date_extremes:
            return rng.choice(
                [dt.datetime(1970, 1, 1), dt.datetime(2262, 4, 11, 23, 47, 16)]
            )
        if typ.kind == "varchar":
            choices = ["", " ", "   ", "%", "_", "''", "\\", "a%b", "a_b"]
            if ev.unicode_case:
                choices += ["straße", "İstanbul", "ǅ", "😀"]
            choices = self._bounded_strings(choices)
            if (
                ev.long_string
                and not getattr(self, "_large", False)
                and not getattr(self, "_long_string_used", False)
            ):
                choices.append("a" * 65537)
            value = rng.choice(choices)
            if len(value) > 65536:
                self._long_string_used = True
            return value
        if typ.kind == "array":
            return rng.choice([[0, 0, 0], [1, 2, 3], [-1, 0, 2147483647]])
        return None

    def _random_string(self) -> str:
        rng = self.rng
        s = self.cfg.data.strings
        if rng.random() < s.empty_string_ratio:
            return ""
        alphabet = string.ascii_letters + string.digits + " _%-."
        if s.charset == "utf8":
            alphabet += "é日本😀"
        elif s.charset == "unicode":
            alphabet += "éßΩ日本😀"
        if s.max_len > 40 and rng.random() < 0.01:
            n = rng.choice(
                [min(s.max_len, 1024), min(s.max_len, 2048), s.max_len - 1, s.max_len]
            )
        else:
            n = rng.randint(1, max(1, min(40, s.max_len)))
        chars: list[str] = []
        used_bytes = 0
        for _ in range(n):
            char = rng.choice(alphabet)
            size = len(char.encode("utf8"))
            if used_bytes + size > s.max_len:
                break
            chars.append(char)
            used_bytes += size
        return "".join(chars)


def _abbrev(typ: st.SqlType) -> str:
    return {
        "bool": "b",
        "int": "i" if typ.signed else "u",
        "float": "f",
        "decimal": "d",
        "date": "dt",
        "timestamp": "ts",
        "varchar": "s",
        "array": "a",
    }[typ.kind]
