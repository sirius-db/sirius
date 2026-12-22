"""Generator quality gates that run without Sirius: SQL validity on DuckDB CPU and
feature coverage (every enabled feature must be emitted)."""

import collections
import dataclasses
import datetime as dt
import pathlib
import random
import re
import tempfile
import unittest
from unittest.mock import patch

from . import conftest_path
from siriusfuzz.compare import Tolerances, compare_mode, compare_results
from siriusfuzz.config import load_config
from siriusfuzz.query_gen import GenerationFailed, QueryGenerator, Scope, ScopeTable
from siriusfuzz.query_gen import exact_type
from siriusfuzz.report import _CLAIMED_FEATURES
from siriusfuzz.schema_gen import DataGenerator
from siriusfuzz.session import Session
from siriusfuzz.sqlast import (
    Agg,
    Arith,
    Case,
    Cast,
    Literal,
    ColumnRef,
    Compare,
    Derived,
    Exists,
    Func,
    SimpleCase,
    Unary,
    InSubquery,
    Join,
    Logical,
    Select,
    SelectItem,
    SetOp,
    TableRef,
    Window,
    has_computed_float,
)


def walk(node):
    """Every dataclass node reachable from ``node`` through fields and lists."""
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        yield node
        for f in dataclasses.fields(node):
            yield from walk(getattr(node, f.name))
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from walk(item)


SHELL = conftest_path.available_shell()

# Everything the generator can emit: the gaps-mode presets plus VARCHAR casts, which
# the default configuration keeps off for formatting mismatches rather than support.
ALL_FEATURES = [
    "features.casts.to_varchar=true",
    "features.casts.targets=[BIGINT,UBIGINT,DOUBLE,DECIMAL(18,4),VARCHAR]",
]


def cpu_session(tmp):
    session = Session(SHELL, None, None, pathlib.Path(tmp) / "db", 0, cpu_only=True)
    session.open()
    return session


def run_batch(cfg, n, seed):
    rng = random.Random(seed)
    dg = DataGenerator(cfg, rng)
    ds = dg.generate(seed)
    qg = QueryGenerator(cfg, ds, random.Random(seed * 7919), dg)
    errors = collections.Counter()
    ok = 0
    with tempfile.TemporaryDirectory() as tmp:
        session = cpu_session(tmp)
        try:
            session.load_dataset(ds, "fz")
            for _ in range(n):
                res = session.run(qg.generate().sql(), gpu=False, timeout=120)
                if res.status == "ok":
                    ok += 1
                else:
                    errors[res.error.split(":", 1)[0]] += 1  # e.g. "Binder Error"
        finally:
            session.close()
    return ok, errors, qg.stats


class TypeCoverage(unittest.TestCase):
    def test_mixed_decimal_scale_ignores_precision_only_changes(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.schema_gen import Dataset

        for scale in (2, 4):
            gen = QueryGenerator(load_config(None), Dataset([], 1), random.Random(1))
            left = ColumnRef("t", "a", st.decimal_type(9, 2))
            right = ColumnRef("t", "b", st.decimal_type(12, scale))
            expr = Arith("+", left, right, "decimal")
            gen._record_features(Select([SelectItem(expr, "v")], TableRef("t", "t")))
            self.assertEqual(gen.stats["type:decimal_mixed_scale"], int(scale != 2))

    def test_pool_and_edge_values_respect_utf8_byte_limit(self):
        from siriusfuzz import sqltypes as st

        for limit in (1, 3, 4):
            for edge in (0, 1):
                cfg = load_config(
                    None,
                    [
                        f"data.strings.max_len={limit}",
                        "data.common_value_ratio=1",
                        f"data.edge_values.probability={edge}",
                        "data.edge_values.unicode_case=true",
                    ],
                )
                dg = DataGenerator(cfg, random.Random(11))
                samples = [dg.typed_value(st.VARCHAR) for _ in range(100)]
                for value in samples + dg.pool("varchar"):
                    self.assertLessEqual(len(value.encode("utf8")), limit)
                if limit == 1:
                    self.assertNotIn("type:varchar_utf8", _CLAIMED_FEATURES(cfg))

    def test_default_integer_divisors_are_nonzero_literals(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.query_gen import Scope, ScopeTable

        for enabled in (False, True):
            cfg = load_config(
                None,
                [
                    f"features.scalar_functions.variable_divisors={str(enabled).lower()}",
                    "features.scalar_functions.enabled=[int_div,mod]",
                ],
            )
            dg = DataGenerator(cfg, random.Random(53))
            qg = QueryGenerator(cfg, dg.generate(53), random.Random(53), dg)
            ref = ColumnRef("a", "i", st.INTEGER)
            scope = Scope([ScopeTable("a", [ref])])
            qg._gen_expr = lambda kind, scope, depth: ref
            rights = [qg._gen_arith("int", scope, 0).right for _ in range(200)]
            if enabled:
                self.assertTrue(any(not isinstance(right, Literal) for right in rights))
            else:
                self.assertTrue(
                    all(
                        isinstance(right, Literal) and right.value != 0
                        for right in rights
                    )
                )

    def test_decimal_case_has_no_implicit_scale_reduction(self):
        from siriusfuzz.sqlast import Case

        cfg = load_config(None, ["data.rows=[20,30]"])
        dg = DataGenerator(cfg, random.Random(54))
        qg = QueryGenerator(cfg, dg.generate(54), random.Random(54), dg)
        checked = 0
        for _ in range(1200):
            query = qg.generate()
            for node in walk(query):
                if isinstance(node, (Case, SimpleCase)) and node.kind == "decimal":
                    types = [exact_type(result) for _, result in node.whens]
                    if node.else_ is not None:
                        types.append(exact_type(node.else_))
                    self.assertTrue(
                        types and all(t == types[0] for t in types), query.sql()
                    )
                    checked += 1
        self.assertGreater(checked, 0)

    def test_regex_backreference_guard(self):
        for enabled in (False, True):
            cfg = load_config(
                None,
                [
                    f"features.scalar_functions.regexp_backreferences={str(enabled).lower()}",
                    "features.scalar_functions.enabled=[regexp_replace]",
                    "data.rows=[20,30]",
                ],
            )
            dg = DataGenerator(cfg, random.Random(51))
            qg = QueryGenerator(cfg, dg.generate(51), random.Random(51), dg)
            replacements = []
            for _ in range(600):
                for node in walk(qg.generate()):
                    if isinstance(node, Func) and node.name == "regexp_replace":
                        replacements.append(node.args[2].value)
            self.assertTrue(replacements)
            self.assertEqual("\\0\\0" in replacements, enabled)

    def test_decimal_coalesce_has_no_implicit_scale_reduction(self):
        from siriusfuzz import sqltypes as st

        cfg = load_config(
            None,
            [
                "types.decimal_widths=[DECIMAL(12,2),DECIMAL(18,4),DECIMAL(9,9),DECIMAL(18,18)]",
            ],
        )
        dg = DataGenerator(cfg, random.Random(44))
        qg = QueryGenerator(cfg, dg.generate(44), random.Random(44), dg)
        checked = 0
        for _ in range(1200):
            query = qg.generate()
            for node in walk(query):
                if (
                    isinstance(node, Func)
                    and node.name == "coalesce"
                    and node.kind == "decimal"
                ):
                    types = [exact_type(arg) for arg in node.args]
                    self.assertTrue(
                        types and all(t == types[0] for t in types), query.sql()
                    )
                    checked += 1
        self.assertGreater(checked, 0)
        decimal_type = st.decimal_type(12, 2)
        self.assertEqual(
            exact_type(
                Func(
                    "coalesce",
                    [Literal(1, decimal_type), Literal(2, decimal_type)],
                    kind="decimal",
                )
            ),
            decimal_type,
        )

    def test_decimal_scale_reduction_stays_in_gaps_mode(self):
        cfg = load_config(
            None,
            [
                "types.decimal_widths=[DECIMAL(12,2),DECIMAL(18,4),DECIMAL(9,9),DECIMAL(18,18)]",
                "data.rows=[20,30]",
            ],
        )
        dg = DataGenerator(cfg, random.Random(30))
        qg = QueryGenerator(cfg, dg.generate(30), random.Random(30), dg)
        for _ in range(1000):
            query = qg.generate()
            for node in walk(query):
                if isinstance(node, Cast) and node.type.kind == "decimal":
                    source = exact_type(node.child)
                    if source is not None and source.kind == "decimal":
                        self.assertLessEqual(source.scale, node.type.scale, query.sql())

    @unittest.skipUnless(SHELL, "no DuckDB shell available")
    def test_decimal_widths_and_exact_mixed_result_types(self):
        from siriusfuzz import sqltypes as st

        cfg = load_config(
            None,
            [
                "types.decimal_widths=[DECIMAL(9,2),DECIMAL(9,9),DECIMAL(18,0),DECIMAL(18,18)]",
                "data.rows=[20,30]",
            ],
        )
        dg = DataGenerator(cfg, random.Random(31))
        ds = dg.generate(31)
        widths = {
            c.type.name
            for table in ds.tables
            for c in table.columns
            if c.type.kind == "decimal"
        }
        self.assertTrue(widths <= set(cfg.types.decimal_widths))
        self.assertTrue(widths)
        a, b = st.decimal_type(9, 2), st.decimal_type(18, 4)
        self.assertEqual(
            exact_type(Arith("+", Literal(1, a), Literal(2, b), "decimal")),
            st.decimal_type(19, 4),
        )
        self.assertEqual(
            exact_type(Arith("*", Literal(1, a), Literal(2, b), "decimal")),
            st.decimal_type(18, 6),
        )
        with tempfile.TemporaryDirectory() as tmp:
            session = cpu_session(tmp)
            try:
                session.load_dataset(ds, "types")
                for table in ds.tables:
                    for column in table.columns:
                        if column.type.kind == "decimal":
                            self.assertEqual(
                                session.run(
                                    f'SELECT "{column.name}" FROM "{table.name}"',
                                    gpu=False,
                                    timeout=120,
                                ).status,
                                "ok",
                            )
            finally:
                session.close()

    @unittest.skipUnless(SHELL, "no DuckDB shell available")
    def test_array_projection_only(self):
        cfg = load_config(None, ["types.array=true", "data.rows=[20,30]"])
        dg = DataGenerator(cfg, random.Random(33))
        ds = None
        for seed in range(30):
            candidate = dg.generate(seed)
            if any(c.type.kind == "array" for t in candidate.tables for c in t.columns):
                ds = candidate
                break
        self.assertIsNotNone(ds)
        self.assertTrue(
            any(c.type.kind == "array" for t in ds.tables for c in t.columns)
        )
        qg = QueryGenerator(cfg, ds, random.Random(33), dg)
        projected = []
        for _ in range(1000):
            query = qg.generate()
            if any(isinstance(n, ColumnRef) and n.kind == "array" for n in walk(query)):
                projected.append(query)
                self.assertIsInstance(query, Select)
                self.assertIsInstance(query.from_, TableRef)
                self.assertIsNone(query.where)
                self.assertFalse(query.group_by)
                self.assertEqual(len(query.items), 2)
        self.assertTrue(projected)
        self.assertGreater(qg.stats["type:array_projection"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            session = cpu_session(tmp)
            try:
                session.load_dataset(ds, "array_probe")
                for table in ds.tables:
                    for column in table.columns:
                        if column.type.kind == "array":
                            self.assertEqual(
                                session.run(
                                    f'SELECT "{column.name}" FROM "{table.name}"',
                                    gpu=False,
                                    timeout=120,
                                ).status,
                                "ok",
                            )
            finally:
                session.close()

    def test_mixed_integer_keys_and_hugeint_sum_are_gated(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.query_gen import Scope, ScopeTable

        self.assertFalse(load_config(None).features.aggregates.hugeint_sum)
        self.assertTrue(load_config(None, mode="gaps").features.aggregates.hugeint_sum)
        cfg = load_config(
            None,
            [
                "features.joins.mixed_integer_keys=true",
                "features.aggregates.hugeint_sum=true",
            ],
        )
        dg = DataGenerator(cfg, random.Random(37))
        qg = QueryGenerator(cfg, dg.generate(37), random.Random(37), dg)
        left = Scope(
            [
                ScopeTable(
                    "a",
                    [
                        ColumnRef("a", "i", st.INTEGER),
                        ColumnRef("a", "s", st.SMALLINT),
                        ColumnRef("a", "b", st.BIGINT),
                    ],
                )
            ]
        )
        right = ScopeTable(
            "b",
            [
                ColumnRef("b", "b", st.BIGINT),
                ColumnRef("b", "u", st.UINTEGER),
                ColumnRef("b", "ub", st.UBIGINT),
            ],
        )
        conditions = [qg._gen_join_cond(left, right, "inner") for _ in range(200)]
        self.assertTrue(
            any(
                "join:mixed_integer_keys" in cond.feature_tags
                for cond in conditions
                if cond
            )
        )
        self.assertEqual(
            exact_type(Agg("sum", ColumnRef("a", "b", st.BIGINT), kind="int")),
            st.HUGEINT,
        )

    def test_wide_integer_values_cross_64_bit_range(self):
        from siriusfuzz import sqltypes as st

        cfg = load_config(None, ["types.hugeint=true", "types.uhugeint=true"])
        dg = DataGenerator(cfg, random.Random(39))
        signed = [dg.typed_value(st.HUGEINT) for _ in range(200)]
        unsigned = [dg.typed_value(st.UHUGEINT) for _ in range(200)]
        self.assertTrue(any(abs(v) > (1 << 63) - 1 for v in signed))
        self.assertTrue(any(v > (1 << 64) - 1 for v in unsigned))

    def test_string_limit_and_null_density_extremes(self):
        cfg = load_config(
            None,
            [
                "data.strings.charset=utf8",
                "data.strings.max_len=4095",
                "data.null_density_extremes=true",
                "data.rows=[20,30]",
            ],
        )
        dg = DataGenerator(cfg, random.Random(41))
        lengths = [len(dg._random_string().encode("utf8")) for _ in range(2000)]
        self.assertTrue(any(n >= 4094 for n in lengths))
        self.assertTrue(any(n > 40 for n in lengths))
        columns = [
            c
            for seed in range(20)
            for t in dg.generate(seed).tables
            for c in t.columns[1:]
        ]
        self.assertTrue(any(c.all_null for c in columns))
        self.assertTrue(any(c.no_null for c in columns))
        from siriusfuzz import sqltypes as st
        from siriusfuzz.schema_gen import Column, Dataset, Table

        table = Table(
            "t",
            [Column("k", st.INTEGER), Column("s", st.VARCHAR)],
            [(0, "é" + "x" * 100)],
        )
        qg = QueryGenerator(cfg, Dataset([table], 41), random.Random(41))
        qg._tag_types(
            Select(
                items=[SelectItem(ColumnRef("a", "s", st.VARCHAR), "c0")],
                from_=TableRef("t", "a"),
            )
        )
        self.assertGreater(qg.stats["type:varchar_utf8"], 0)
        self.assertGreater(qg.stats["type:varchar_long_below_limit"], 0)


class CastQuarantine(unittest.TestCase):
    def test_integer_cast_families_are_independent_even_with_overflow(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.schema_gen import Dataset

        col = ColumnRef("t", "i", st.INTEGER)
        scope = Scope([ScopeTable("t", [col])])
        for family in ("integer_narrowing", "integer_sign_change"):
            cfg = load_config(
                None,
                [
                    f"features.casts.{family}=true",
                    "features.casts.integer_out_of_range=true",
                ],
            )
            gen = QueryGenerator(cfg, Dataset([], 7), random.Random(7))
            for _ in range(200):
                cast = gen._gen_cast_boundary("int", scope, 0)
                self.assertEqual(cast.family, family)
                self.assertEqual(cast.type.signed, family == "integer_narrowing")
                self.assertIs(cast.child, col)
                if cast.type.signed:
                    self.assertLess(cast.type.bits, col.type.bits)

    def test_ordinary_integer_cast_uses_boundary_restrictions(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.schema_gen import Dataset

        cfg = load_config(None)
        gen = QueryGenerator(cfg, Dataset([], 1), random.Random(1))
        source = Literal(-941, st.INTEGER)
        with patch.object(gen, "_gen_expr", return_value=source), patch.object(
            gen.rng, "choice", side_effect=lambda options: options[0]
        ):
            for target, family in (
                (st.UBIGINT, "integer_sign_change"),
                (st.TINYINT, "integer_narrowing"),
            ):
                gen.cast_targets = [target]
                with self.assertRaises(GenerationFailed):
                    gen._gen_cast("int", Scope([]), 0)
                setattr(cfg.features.casts, family, True)
                guarded = gen._gen_cast("int", Scope([]), 0)
                self.assertIsInstance(guarded.child, Case)
                cfg.features.casts.integer_out_of_range = True
                self.assertIs(gen._gen_cast("int", Scope([]), 0).child, source)
                cfg.features.casts.integer_out_of_range = False
                setattr(cfg.features.casts, family, False)
            gen.cast_targets = [st.BIGINT]
            self.assertIs(gen._gen_cast("int", Scope([]), 0).child, source)

    def test_set_operation_arm_does_not_force_an_unsafe_integer_cast(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.schema_gen import Dataset

        cfg = load_config(None)
        gen = QueryGenerator(cfg, Dataset([], 1), random.Random(1))
        source = ColumnRef("t", "u", st.UBIGINT)
        sel = Select([], TableRef("t", "t"))
        with patch.object(gen, "_gen_expr", return_value=source):
            gen._gen_body(sel, Scope([]), 0, [st.BIGINT], False)
            self.assertEqual(exact_type(sel.items[0].expr), st.BIGINT)
            self.assertNotIn(source, list(walk(sel)))
            cfg.features.casts.integer_sign_change = True
            gen._gen_body(sel, Scope([]), 0, [st.BIGINT], False)
            self.assertIsInstance(sel.items[0].expr.child, Case)

    def test_float_to_integer_cast_is_gap_only(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.query_gen import Scope, ScopeTable

        for enabled in (False, True):
            cfg = load_config(
                None,
                [
                    f"features.casts.float_to_int={str(enabled).lower()}",
                    "features.complexity.scalar=0",
                ],
            )
            dg = DataGenerator(cfg, random.Random(7))
            ds = dg.generate(7)
            qg = QueryGenerator(cfg, ds, random.Random(7), dg)
            qg.cast_targets = [st.BIGINT]
            scope = Scope([ScopeTable("t", [ColumnRef("t", "f", st.FLOAT)])])
            casts = [qg._gen_cast("int", scope, 0) for _ in range(200)]
            seen_float = any(c.child.kind == "float" for c in casts)
            self.assertEqual(seen_float, enabled)


class FeatureSettings(unittest.TestCase):
    def test_claims_follow_query_and_scalar_generation_paths(self):
        cfg = load_config(None, ["features.complexity.scalar=0"])
        tags = set(_CLAIMED_FEATURES(cfg))
        self.assertTrue({"func:upper", "subquery:exists", "subquery:in"} <= tags)
        self.assertFalse({"subquery:scalar", "func:date_arith", "func:round"} & tags)
        self.assertFalse(any(t.startswith("cast_boundary:") for t in tags))
        cfg.features.scalar_functions.window_args = True
        self.assertIn("func:round", _CLAIMED_FEATURES(cfg))

        cfg = load_config(None, ["features.complexity.query=0"])
        tags = set(_CLAIMED_FEATURES(cfg))
        self.assertNotIn("cte", tags)
        self.assertEqual(
            {t for t in tags if t.startswith("setop:")}, {"setop:UNION ALL"}
        )
        cfg.features.targeted_query_share = 0
        self.assertNotIn("setop:UNION ALL", _CLAIMED_FEATURES(cfg))

        cfg = load_config(None, ["features.subqueries.max_depth=0"])
        self.assertFalse(any(t.startswith("subquery:") for t in _CLAIMED_FEATURES(cfg)))
        cfg.features.order_by.enabled = False
        self.assertNotIn("limit", _CLAIMED_FEATURES(cfg))
        cfg.features.limit.require_total_order = False
        self.assertIn("limit", _CLAIMED_FEATURES(cfg))

    def test_decimal_claims_use_expanded_schema_types(self):
        cfg = load_config(None, ["features.types=[INTEGER]"])

        def widths():
            return [t for t in _CLAIMED_FEATURES(cfg) if t.startswith("type:decimal_")]

        self.assertEqual(widths(), [])
        cfg.features.types = ["integer", "decimal(9, 9)"]
        self.assertEqual(widths(), ["type:decimal_9_9"])
        cfg.features.types.append("decimal")
        cfg.types.decimal_widths = ["decimal(12,2)", "DECIMAL(9,9)", "DECIMAL(38,0)"]
        self.assertCountEqual(widths(), ["type:decimal_9_9", "type:decimal_12_2"])

    def test_union_only_keeps_exact_keys(self):
        cfg = load_config(
            None,
            [
                "features.set_ops.union_all=false",
                "features.set_ops.union=true",
                "features.set_ops.except=false",
                "features.set_ops.intersect=false",
                "features.float_exact_keys=false",
            ],
        )
        dg = DataGenerator(cfg, random.Random(11))
        qg = QueryGenerator(cfg, dg.generate(11), random.Random(11), dg)
        for _ in range(200):
            query = qg._gen_setop(0)
            self.assertEqual(query.op, "UNION")
            self.assertFalse(any(has_computed_float(arm.items) for arm in query.arms))

    def test_aggregate_claims_require_compatible_functions(self):
        cfg = load_config(None, ["features.aggregates.functions=[list]"])
        claimed = _CLAIMED_FEATURES(cfg)
        self.assertIn("agg:list_global", claimed)
        self.assertNotIn("grouping_sets", claimed)
        self.assertNotIn("subquery:scalar", claimed)

        cfg.features.aggregates.functions.append("first")
        self.assertIn("grouping_sets", _CLAIMED_FEATURES(cfg))
        self.assertNotIn("subquery:scalar", _CLAIMED_FEATURES(cfg))
        cfg.features.aggregates.functions.append("sum")
        self.assertIn("subquery:scalar", _CLAIMED_FEATURES(cfg))

    def test_sum_only_and_master_cast_switch(self):
        cfg = load_config(
            None,
            [
                "features.aggregates.functions=[sum]",
                "features.aggregates.expression_args=true",
                "features.casts.enabled=false",
            ],
        )
        dg = DataGenerator(cfg, random.Random(31))
        qg = QueryGenerator(cfg, dg.generate(31), random.Random(31), dg)
        for _ in range(200):
            query = qg.generate()
            for node in walk(query):
                if isinstance(node, Agg):
                    self.assertEqual(node.name, "sum", query.sql())
                if isinstance(node, Cast):
                    self.assertFalse(node.family, query.sql())
        self.assertGreater(qg.stats["agg:filter"], 0)
        self.assertGreater(qg.stats["agg:expression:sum_case"], 0)
        self.assertFalse(
            any(t.startswith("cast_boundary:") for t in _CLAIMED_FEATURES(cfg))
        )

    def test_count_distinct_uses_exact_keys(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.query_gen import Scope, ScopeTable

        for allow in (True, False):
            cfg = load_config(
                None,
                [
                    "features.aggregates.functions=[count]",
                    "features.aggregates.filter=false",
                ],
            )
            cfg.features.float_exact_keys = allow
            dg = DataGenerator(cfg, random.Random(4))
            qg = QueryGenerator(cfg, dg.generate(4), random.Random(4), dg)
            raw = ColumnRef("a", "raw", st.DOUBLE)
            computed = ColumnRef("a", "computed", st.DOUBLE, computed_float=True)
            scope = Scope([ScopeTable("a", [raw, computed])])
            qg._gen_expr = lambda *args: computed
            args = [
                agg.arg
                for _ in range(60)
                if (agg := qg._gen_agg(scope, 0, grouped=True)).distinct
            ]
            self.assertTrue(args)
            self.assertTrue(all(arg is (computed if allow else raw) for arg in args))


class JoinBudget(unittest.TestCase):
    def test_coverage_only_counts_joins_in_the_emitted_query(self):
        cfg = load_config(None)
        dg = DataGenerator(cfg, random.Random(42))
        qg = QueryGenerator(cfg, dg.generate(42), random.Random(42), dg)
        join_tags = {
            f"join:{name}"
            for name in ("inner", "left", "right", "full", "semi", "anti", "cross")
        }
        for _ in range(200):
            before = qg.stats.copy()
            query = qg.generate()
            tags = set(qg.stats - before)
            joins = [n for n in walk(query) if isinstance(n, Join)]
            self.assertEqual(tags & join_tags, {f"join:{j.join_type}" for j in joins})
            if "join:grouped_inputs" in tags:
                self.assertTrue(
                    any(
                        isinstance(j.left, Derived)
                        and isinstance(j.right, Derived)
                        and j.left.select.group_by
                        and j.right.select.group_by
                        for j in joins
                    )
                )

    def test_correlated_in_share_does_not_change_exists(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.query_gen import Scope, ScopeTable

        outer = Scope([ScopeTable("a", [ColumnRef("a", "k", st.INTEGER)])])

        def refers_to_outer(query):
            return any(isinstance(n, ColumnRef) and n.alias == "a" for n in walk(query))

        for share in (0.0, 1.0):
            cfg = load_config(
                None,
                [
                    f"features.subqueries.correlated_in_share={share}",
                    "features.complexity.query=0",
                ],
            )
            dg = DataGenerator(cfg, random.Random(5))
            qg = QueryGenerator(cfg, dg.generate(5), random.Random(5), dg)
            for _ in range(100):
                sub = qg._gen_select(1, outer, mode="in", required_kind="int")
                self.assertEqual(refers_to_outer(sub), share == 1.0, sub.sql())
            self.assertTrue(
                any(
                    refers_to_outer(qg._gen_select(1, outer, mode="exists"))
                    for _ in range(30)
                )
            )

    def test_join_limits_apply_to_generation_and_coverage(self):
        for max_tables, types in ((1, ["inner"]), (2, ["left"]), (2, ["inner"])):
            cfg = load_config(None)
            joins = cfg.features.joins
            joins.max_tables = max_tables
            joins.types = types
            joins.self_join_share = joins.any_join_share = 0.0
            cfg.features.cross_join = False
            dg = DataGenerator(cfg, random.Random(21))
            qg = QueryGenerator(cfg, dg.generate(21), random.Random(21), dg)
            for _ in range(100):
                qg.generate()
            claimed = {t for t in _CLAIMED_FEATURES(cfg) if t.startswith("join:")}
            if max_tables == 1:
                self.assertFalse(claimed)
                self.assertFalse(any(t.startswith("join:") for t in qg.stats))
            else:
                self.assertNotIn("join:star", claimed)
                self.assertNotIn("join:any", claimed)
                self.assertNotIn("join:self", claimed)
                self.assertEqual("join:grouped_inputs" in claimed, "inner" in types)
                self.assertEqual(qg.stats["join:grouped_inputs"] > 0, "inner" in types)

    def test_cartesian_claims_require_a_bounded_pair(self):
        cfg = load_config(None, ["data.rows=[250,250]", "features.limit.enabled=false"])
        tags = {"join:cross", "join:any"}
        self.assertTrue(tags.isdisjoint(_CLAIMED_FEATURES(cfg)))
        self.assertIn("join:inner", _CLAIMED_FEATURES(cfg))
        cfg.features.joins.cartesian_max_rows = 62_500
        self.assertTrue(tags.issubset(_CLAIMED_FEATURES(cfg)))

        cfg.features.joins.cartesian_max_rows = 50_000
        cfg.features.limit.enabled = True
        self.assertTrue(tags.issubset(_CLAIMED_FEATURES(cfg)))
        cfg.features.complexity.query = 0
        self.assertTrue(tags.isdisjoint(_CLAIMED_FEATURES(cfg)))
        cfg.data.large.fraction = 1.0
        cfg.data.large.fact_rows = [100, 100]
        self.assertIn("join:cross", _CLAIMED_FEATURES(cfg))
        self.assertNotIn("join:any", _CLAIMED_FEATURES(cfg))

    def test_forced_self_join_needs_another_bounded_slot_for_cross_or_any(self):
        cfg = load_config(
            None,
            [
                "features.joins.self_join_share=1",
                "features.joins.max_tables=2",
                "features.subqueries.max_depth=0",
            ],
        )
        tags = {"join:cross", "join:any"}
        self.assertTrue(tags.isdisjoint(_CLAIMED_FEATURES(cfg)))
        self.assertIn("join:self", _CLAIMED_FEATURES(cfg))
        cfg.features.subqueries.max_depth = 1
        self.assertTrue(tags.issubset(_CLAIMED_FEATURES(cfg)))
        cfg.features.subqueries.max_depth = 0
        cfg.features.joins.max_tables = 3
        self.assertTrue(tags.isdisjoint(_CLAIMED_FEATURES(cfg)))
        cfg.data.rows = [20, 20]
        self.assertTrue(tags.issubset(_CLAIMED_FEATURES(cfg)))

    def test_long_chain_claim_requires_four_affordable_joins_or_a_fallback(self):
        cfg = load_config(
            None, ["features.joins.types=[inner]", "features.joins.chain_max_rows=1"]
        )
        joins = cfg.features.joins
        self.assertNotIn("join:long_chain", _CLAIMED_FEATURES(cfg))
        for fallback in ("semi", "anti"):
            joins.types = ["inner", fallback]
            self.assertIn("join:long_chain", _CLAIMED_FEATURES(cfg))
        joins.types = ["inner"]
        joins.chain_max_rows = 5 * cfg.data.rows[0] - 1
        self.assertNotIn("join:long_chain", _CLAIMED_FEATURES(cfg))
        joins.chain_max_rows += 1
        self.assertIn("join:long_chain", _CLAIMED_FEATURES(cfg))

    def test_cross_join_respects_row_product(self):
        for limit, expected in ((1, False), (100_000, True)):
            cfg = load_config(
                None,
                [
                    "features.cross_join=true",
                    "features.joins.max_tables=4",
                    f"features.joins.cartesian_max_rows={limit}",
                    "features.complexity.query=0",
                    "data.tables=[3,3]",
                    "data.rows=[30,30]",
                ],
            )
            dg = DataGenerator(cfg, random.Random(11))
            qg = QueryGenerator(cfg, dg.generate(11), random.Random(11), dg)
            qg.join_types = ["cross"]
            queries = [qg.generate() for _ in range(150)]
            cross = [
                n
                for q in queries
                for n in walk(q)
                if isinstance(n, Join) and n.join_type == "cross"
            ]
            self.assertEqual(bool(cross), expected)

    def test_generated_fact_rows_count_toward_cartesian_budget(self):
        cfg = load_config(
            None,
            [
                "features.cross_join=true",
                "features.joins.max_tables=2",
                "features.joins.grouped_inputs=false",
                "features.joins.cartesian_max_rows=50000",
                "features.complexity.query=0",
                "data.large.fraction=1.0",
                "data.large.fact_tables=[1,1]",
                "data.large.fact_rows=[200000,200000]",
                "data.large.fact_bias=1.0",
            ],
        )
        dg = DataGenerator(cfg, random.Random(13))
        ds = dg.generate(13)
        fact = next(t for t in ds.tables if t.name.startswith("f"))
        self.assertEqual(len(fact.rows), 0)
        self.assertEqual(fact.row_count, 200000)
        qg = QueryGenerator(cfg, ds, random.Random(13), dg)
        _, first = qg._gen_from_item(0, {}, None, prefer_fact=True)
        self.assertEqual(first.row_upper_bound, 200000)
        qg.join_types = ["cross"]
        for _ in range(100):
            tree, _ = qg._gen_from(0, None, {}, None, "full")
            self.assertFalse(
                any(isinstance(n, Join) and n.join_type == "cross" for n in walk(tree))
            )

    def test_negated_subqueries_have_separate_tags(self):
        cfg = load_config(None)
        dg = DataGenerator(cfg, random.Random(12))
        qg = QueryGenerator(cfg, dg.generate(12), random.Random(12), dg)
        for _ in range(1500):
            qg.generate()
        self.assertGreater(qg.stats["subquery:not_in"], 0)
        self.assertGreater(qg.stats["subquery:not_exists"], 0)

    def test_new_join_shapes_and_admission_rules(self):
        cfg = load_config(
            None,
            [
                "features.joins.any_join=true",
                "features.joins.any_mixed=true",
                "features.joins.self_join=true",
                "features.joins.grouped_inputs=true",
                "features.joins.expression_keys=true",
                "features.joins.on_filters=true",
                "features.joins.max_tables=6",
                "features.joins.star_share=0.5",
                "features.complexity.query=0",
                "data.rows=[20,40]",
            ],
        )
        dg = DataGenerator(cfg, random.Random(19))
        qg = QueryGenerator(cfg, dg.generate(19), random.Random(19), dg)
        queries = [qg.generate() for _ in range(2500)]
        for tag in (
            "join:any",
            "join:any_or",
            "join:any_mixed",
            "join:self",
            "join:self_key",
            "join:self_nonkey",
            "join:grouped_inputs",
            "join:grouped_g",
            "join:grouped_agg",
            "join:long_chain",
            "join:star",
            "join:expression_keys",
            "join:on_filters",
        ):
            self.assertGreater(qg.stats[tag], 0, tag)
        joins = [n for q in queries for n in walk(q) if isinstance(n, Join)]
        self.assertTrue(
            any(
                isinstance(j.left, Derived)
                and isinstance(j.right, Derived)
                and j.left.select.group_by
                and j.right.select.group_by
                for j in joins
            )
        )
        for j in joins:
            if isinstance(j.cond, Logical) and j.cond.op == "OR":
                self.assertEqual(j.join_type, "inner")
            if (
                isinstance(j.left, TableRef)
                and isinstance(j.right, TableRef)
                and j.left.table == j.right.table
                and isinstance(j.cond, Compare)
                and isinstance(j.cond.left, ColumnRef)
                and j.cond.left.name != "k"
            ):
                self.assertFalse(j.left.table.startswith("f"))

    def test_arithmetic_join_keys_widen_before_adding_one(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.schema_gen import Dataset

        gen = QueryGenerator(load_config(None), Dataset([], 19), random.Random(19))
        left = Scope([ScopeTable("l", [ColumnRef("l", "k", st.INTEGER)])])
        right = ScopeTable("r", [ColumnRef("r", "k", st.INTEGER)])
        # Isolate the arithmetic-key path from other random query choices.
        with patch.object(gen.rng, "random", return_value=0.0):
            cond = gen._gen_join_cond(left, right, "inner", allow_ineq_only=False)
        self.assertIn("join:expression_arith", cond.feature_tags)
        self.assertIsInstance(cond.left, Arith)
        self.assertEqual(cond.left.op, "+")
        self.assertEqual(cond.left.left.type, st.BIGINT)
        self.assertEqual(cond.right.type, st.BIGINT)


class LongChainFanout(unittest.TestCase):
    def chains(self, cap):
        cfg = load_config(
            None, [f"features.joins.chain_max_rows={cap}", "data.rows=[50,400]"]
        )
        found = []
        for seed in range(6):
            dg = DataGenerator(cfg, random.Random(seed))
            ds = dg.generate(seed)
            qg = QueryGenerator(cfg, ds, random.Random(seed), dg)
            for _ in range(400):
                for node in walk(qg.generate()):
                    if not isinstance(node, Select):
                        continue
                    joins = []
                    tree = node.from_
                    while isinstance(tree, Join):
                        joins.append(tree)
                        tree = tree.left
                    if len(joins) >= 3 and isinstance(tree, TableRef):
                        found.append((ds, tree, joins[::-1]))
        return found

    def test_cap_of_one_row_leaves_only_semi_and_anti(self):
        chains = self.chains(1)
        self.assertTrue(chains)
        for _, _, joins in chains:
            self.assertTrue(all(j.join_type in ("semi", "anti") for j in joins))

    def test_plain_joins_stay_within_the_cap(self):
        cap = 200_000
        chains = self.chains(cap)
        plain = 0
        for ds, first, joins in chains:
            rows = len(ds.table(first.table).rows)
            for j in joins:
                if j.join_type in ("semi", "anti"):
                    continue
                plain += 1
                table = ds.table(j.right.table)
                k = [c.name for c in table.columns].index("k")
                fanout = max(collections.Counter(r[k] for r in table.rows).values())
                rows = rows * fanout + len(table.rows)
            self.assertLessEqual(rows, cap)
        self.assertGreater(plain, len(chains) // 2)


class WindowTies(unittest.TestCase):
    def windows(self, enabled):
        cfg = load_config(
            None,
            [
                f"features.window_cast_tiebreaks={str(enabled).lower()}",
                "data.rows=[20,30]",
            ],
        )
        found = []
        for seed in range(6):
            dg = DataGenerator(cfg, random.Random(seed))
            qg = QueryGenerator(cfg, dg.generate(seed), random.Random(seed), dg)
            for _ in range(300):
                found += [n for n in walk(qg.generate()) if isinstance(n, Window)]
        return found

    @staticmethod
    def cast_keys(window):
        return [o for o in window.order_by if isinstance(o.expr, Cast)]

    def test_no_cast_keys_by_default(self):
        self.assertFalse(any(self.cast_keys(w) for w in self.windows(False)))

    def test_cast_keys_restore_running_frames(self):
        off = self.windows(False)
        on = self.windows(True)
        self.assertTrue(any(self.cast_keys(w) for w in on))
        self.assertGreater(
            sum(bool(w.frame) for w in on), sum(bool(w.frame) for w in off)
        )


class EdgeValues(unittest.TestCase):
    def test_far_dates_need_gap_switch(self):
        far = {dt.date(1, 1, 1), dt.date(9999, 12, 31)}
        for enabled in (False, True):
            cfg = load_config(
                None,
                [
                    f"data.edge_values.date_beyond_ns={str(enabled).lower()}",
                    "data.edge_values.probability=0.5",
                    "data.rows=[200,200]",
                ],
            )
            seen = set()
            for seed in range(4):
                ds = DataGenerator(cfg, random.Random(seed)).generate(seed)
                seen |= {
                    v
                    for t in ds.tables
                    for row in t.rows
                    for v in row
                    if type(v) is dt.date
                }
            self.assertTrue(seen)
            self.assertEqual(bool(seen & far), enabled)

    def test_single_long_string_on_small_tier(self):
        cfg = load_config(
            None,
            [
                "data.tables=[1,1]",
                "data.rows=[200,200]",
                "data.edge_values.probability=1.0",
                "data.edge_values.long_string=true",
            ],
        )
        ds = DataGenerator(cfg, random.Random(9)).generate(9)
        values = [
            v
            for t in ds.tables
            for row in t.rows
            for v in row
            if isinstance(v, str) and len(v) > 65536
        ]
        self.assertEqual(len(values), 1)


class OracleTolerance(unittest.TestCase):
    def test_nonfinite_values_never_match_finite_values(self):
        from siriusfuzz import sqltypes as st
        from siriusfuzz.compare import ColumnInfo, ResultSet, cells_equal

        self.assertTrue(cells_equal(float("nan"), float("nan"), 1e-4, 1e-12))
        self.assertFalse(cells_equal(float("nan"), 0.0, 1e-4, 1e-12))
        self.assertFalse(cells_equal(float("inf"), 1e308, 1e-4, 1e-12))
        col = [ColumnInfo("v", st.DOUBLE)]
        left = ResultSet(col, [(float("nan"),), (float("inf"),)])
        right = ResultSet(col, [(float("nan"),), (1e308,)])
        self.assertFalse(compare_results(left, right, False, Tolerances()).equal)


class ExpressionShapes(unittest.TestCase):
    def test_float_division_stays_out_of_default_minmax(self):
        for enabled in (False, True):
            cfg = load_config(
                None,
                [
                    f"features.aggregates.float_division_minmax={str(enabled).lower()}",
                    "features.complexity.scalar=0.6",
                ],
            )
            dg = DataGenerator(cfg, random.Random(20261114))
            qg = QueryGenerator(cfg, dg.generate(20261114), random.Random(20261114), dg)
            queries = [qg.generate() for _ in range(4000)]
            exposed = [
                agg
                for query in queries
                for agg in walk(query)
                if isinstance(agg, Agg)
                and agg.name in ("min", "max")
                and agg.arg is not None
                and any(
                    isinstance(node, Arith) and node.op == "/" and node.kind == "float"
                    for node in walk(agg.arg)
                )
            ]
            if enabled:
                self.assertGreater(len(exposed), 0)
            else:
                self.assertEqual(exposed, [])

    def test_cast_boundaries_use_enabled_families(self):
        cfg = load_config(
            None,
            [
                "features.casts.integer_narrowing=true",
                "features.casts.integer_sign_change=true",
                "features.casts.integer_to_varchar=true",
                "features.casts.decimal_to_integer=true",
                "features.casts.integer_to_decimal=true",
                "features.casts.decimal_to_double=true",
                "features.casts.date_timestamp=true",
                "features.casts.try_cast=true",
                "features.complexity.scalar=0.6",
            ],
        )
        dg = DataGenerator(cfg, random.Random(20261113))
        ds = dg.generate(20261113)
        qg = QueryGenerator(cfg, ds, random.Random(20261113), dg)
        for _ in range(4000):
            qg.generate()
        for family in (
            "integer_narrowing",
            "integer_to_varchar",
            "decimal_to_integer",
            "integer_to_decimal",
            "decimal_to_double",
            "date_timestamp",
        ):
            self.assertGreater(qg.stats[f"cast_boundary:{family}"], 0, family)
        from siriusfuzz import sqltypes as st
        from siriusfuzz.query_gen import Scope, ScopeTable

        scope = Scope(
            [
                ScopeTable(
                    "t",
                    [ColumnRef("t", "u", st.UTINYINT), ColumnRef("t", "i", st.INTEGER)],
                )
            ]
        )
        casts = [qg._gen_cast_boundary("int", scope, 0) for _ in range(200)]
        self.assertTrue(any(cast.family == "integer_sign_change" for cast in casts))

    def test_scalar_and_case_shapes(self):
        cfg = load_config(
            None,
            [
                "features.expressions.simple_case=true",
                "features.aggregates.expression_args=true",
                "features.scalar_functions.gap_enabled=[lower,abs,negate]",
                "features.complexity.scalar=0.5",
            ],
        )
        dg = DataGenerator(cfg, random.Random(20261113))
        ds = dg.generate(20261113)
        qg = QueryGenerator(cfg, ds, random.Random(20261113), dg)
        nodes = [node for _ in range(2500) for node in walk(qg.generate())]
        funcs = {node.name for node in nodes if isinstance(node, Func)}
        self.assertTrue({"upper", "lower", "round", "abs"}.issubset(funcs))
        self.assertTrue(any(isinstance(node, Unary) for node in nodes))
        self.assertTrue(any(isinstance(node, SimpleCase) for node in nodes))
        self.assertGreater(qg.stats["func:date_arith"], 0)
        self.assertGreater(qg.stats["agg:expression:sum_case"], 0)
        self.assertGreater(qg.stats["agg:expression:count_case"], 0)
        self.assertGreater(qg.stats["agg:expression:cast_minmax"], 0)
        for node in nodes:
            if isinstance(node, Func) and node.name == "round":
                self.assertEqual(node.args[0].kind, "float")
                if len(node.args) == 2:
                    self.assertEqual(node.args[1].type.name, "INTEGER")
                    self.assertGreaterEqual(node.args[1].value, -2)
                    self.assertLessEqual(node.args[1].value, 6)


class WindowAndSetOpShapes(unittest.TestCase):
    def generated(self, overrides, count=1200):
        cfg = load_config(None, overrides)
        dg = DataGenerator(cfg, random.Random(20261112))
        ds = dg.generate(20261112)
        qg = QueryGenerator(cfg, ds, random.Random(20261112), dg)
        return [qg.generate() for _ in range(count)]

    def test_window_admission_and_consumers(self):
        queries = self.generated(
            ["features.window_functions=true", "features.targeted_query_share=0"]
        )
        windows = [n for q in queries for n in walk(q) if isinstance(n, Window)]
        self.assertGreater(len(windows), 30)
        self.assertTrue(any(w.name == "row_number" for w in windows))
        self.assertTrue(any(w.name == "rank" for w in windows))
        self.assertTrue(any(w.name == "dense_rank" for w in windows))
        self.assertTrue(any(w.frame for w in windows))
        self.assertTrue(any("WHERE" in q.sql() and '"rn"' in q.sql() for q in queries))
        self.assertTrue(
            any(sum(isinstance(n, Window) for n in walk(q)) >= 2 for q in queries)
        )
        for w in windows:
            self.assertFalse(
                any(
                    isinstance(k, ColumnRef) and k.computed_float
                    for k in w.partition_by
                )
            )
            self.assertFalse(
                any(
                    isinstance(o.expr, ColumnRef) and o.expr.computed_float
                    for o in w.order_by
                )
            )
            self.assertFalse(any(k.kind == "float" for k in w.partition_by), w.sql())
            self.assertFalse(
                any(
                    isinstance(o.expr, ColumnRef)
                    and o.expr.kind == "int"
                    and not o.expr.type.signed
                    for o in w.order_by
                ),
                w.sql(),
            )
            self.assertFalse(
                any(k.kind == "int" and not k.type.signed for k in w.partition_by),
                w.sql(),
            )
            if w.name in ("rank", "dense_rank", "row_number"):
                self.assertTrue(w.order_by, w.sql())
            elif w.order_by:
                self.assertEqual(
                    w.frame, "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW", w.sql()
                )
                self.assertNotEqual(w.name, "avg", w.sql())

    def test_aggregate_filters(self):
        queries = self.generated(["features.aggregates.filter=true"])
        filtered = [
            n
            for q in queries
            for n in walk(q)
            if isinstance(n, Agg) and n.filter is not None
        ]
        self.assertGreater(len(filtered), 30)
        self.assertTrue(any("FILTER (WHERE" in q.sql() for q in queries))
        for agg in filtered:
            self.assertIn(agg.name, ("count_star", "count", "sum", "min", "max", "avg"))
            self.assertFalse(
                any(isinstance(n, (Exists, InSubquery)) for n in walk(agg.filter))
            )

    def test_union_all_limit_checks_every_arm(self):
        from itertools import chain, repeat
        from unittest.mock import patch
        from siriusfuzz import sqltypes as st

        cfg = load_config(
            None,
            [
                "features.set_ops.union=false",
                "features.set_ops.except=false",
                "features.set_ops.intersect=false",
            ],
        )
        dg = DataGenerator(cfg, random.Random(1))
        qg = QueryGenerator(cfg, dg.generate(1), random.Random(1), dg)
        col = ColumnRef("a", "f", st.DOUBLE)
        stored = Select([SelectItem(col, "c0")], None)
        computed = Select([SelectItem(Arith("+", col, col, "float"), "c0")], None)
        ordered = 0
        for _ in range(20):
            with patch.object(
                qg, "_gen_select", side_effect=chain([stored], repeat(computed))
            ):
                query = qg._gen_setop(0)
            ordered += bool(query.order_by)
            self.assertIsNone(query.limit)
        self.assertGreater(ordered, 0)

    def test_set_operations_and_exact_float_keys(self):
        queries = self.generated(
            [
                "features.set_ops.except=true",
                "features.set_ops.intersect=true",
                "features.cross_join=false",
                "features.joins.any_join=false",
                "features.joins.self_join=false",
                "features.joins.grouped_inputs=false",
                "features.joins.max_tables=4",
                "features.joins.star_share=0",
                "features.joins.expression_keys=false",
            ]
        )
        ops = [n for q in queries for n in walk(q) if isinstance(n, SetOp)]
        for op in ("EXCEPT", "EXCEPT ALL", "INTERSECT", "INTERSECT ALL"):
            self.assertTrue(any(n.op == op for n in ops), op)
        membership = [n for n in ops if n.op.startswith(("EXCEPT", "INTERSECT"))]
        shared = [
            n
            for n in membership
            if n.arms[0].from_.sql() == n.arms[1].from_.sql()
            and n.arms[0].where != n.arms[1].where
        ]
        self.assertGreaterEqual(len(shared) / len(membership), 0.5)
        for q in queries:
            for n in walk(q):
                if isinstance(n, SetOp) and n.limit is not None:
                    self.assertFalse(
                        any(has_computed_float(arm.items) for arm in n.arms)
                    )
                if isinstance(n, SetOp) and "ALL" not in n.op:
                    self.assertFalse(
                        any(has_computed_float(arm.items) for arm in n.arms), n.sql()
                    )
                if isinstance(n, Select):
                    if n.distinct:
                        self.assertFalse(has_computed_float(n.items), n.sql())
                    self.assertFalse(
                        any(
                            isinstance(k, ColumnRef) and k.computed_float
                            for k in n.group_by
                        ),
                        n.sql(),
                    )


@unittest.skipUnless(SHELL, "no DuckDB shell available")
class GeneratorValidity(unittest.TestCase):
    def test_default_configuration_validity(self):
        cfg = load_config(None, ["data.rows=[20,200]"])
        ok, errors, _ = run_batch(cfg, 300, seed=1)
        # Only DuckDB-side range errors (overflow, out-of-range casts) may fail; a binder
        # error means the generator emitted invalid SQL.
        self.assertNotIn("Binder Error", errors, errors)
        self.assertNotIn("Parser Error", errors, errors)
        self.assertNotIn("Catalog Error", errors, errors)
        self.assertGreaterEqual(ok / 300, 0.95, errors)

    def test_all_features_validity(self):
        cfg = load_config(None, [*ALL_FEATURES, "data.rows=[20,200]"], mode="gaps")
        ok, errors, _ = run_batch(cfg, 300, seed=2)
        self.assertNotIn("Binder Error", errors, errors)
        self.assertNotIn("Parser Error", errors, errors)
        self.assertGreaterEqual(ok / 300, 0.90, errors)

    def test_limit_implies_total_order(self):
        cfg = load_config(None, ["data.rows=[20,50]"])
        rng = random.Random(5)
        dg = DataGenerator(cfg, rng)
        ds = dg.generate(5)
        qg = QueryGenerator(cfg, ds, random.Random(5), dg)
        seen = 0
        for _ in range(400):
            q = qg.generate()
            if getattr(q, "limit", None) is not None:
                seen += 1
                self.assertEqual(compare_mode(q), "ordered", q.sql())
        self.assertGreater(seen, 0)

    def test_row_number_is_independent_of_input_order(self):
        # The ambiguity filter permutes input rows the same way; a row_number()
        # whose ORDER BY has ties would fail this and be discarded as ambiguous.
        cfg = load_config(
            None,
            [
                "data.rows=[20,200]",
                "features.window_functions=true",
                "features.complexity.query=0.0",
                "features.limit.enabled=false",
            ],
        )
        dg = DataGenerator(cfg, random.Random(4))
        ds = dg.generate(4)
        # k breaks ties in the other columns and identifies rows across permutations.
        for table in ds.tables:
            table.rows = [(i, *row[1:]) for i, row in enumerate(table.rows)]
        qg = QueryGenerator(cfg, ds, random.Random(4), dg)
        checked = 0
        with tempfile.TemporaryDirectory() as tmp:
            session = cpu_session(tmp)
            try:
                session.load_dataset(ds, "base")
                session.load_dataset(ds, "perm", permutation_seed=5)
                for _ in range(4500):
                    query = qg.generate()
                    if not isinstance(query, Select) or not any(
                        isinstance(node, Window) and node.name == "row_number"
                        for item in query.items
                        for node in walk(item)
                    ):
                        continue
                    sql = query.sql()
                    results = []
                    for alias in ("base", "perm"):
                        session.use(alias)
                        results.append(session.run(sql, gpu=False, timeout=120))
                    if any(r.status != "ok" for r in results):
                        continue  # DuckDB range errors, as above
                    outcome = compare_results(
                        results[0].result, results[1].result, False, Tolerances()
                    )
                    self.assertTrue(outcome.equal, f"{outcome.detail}\n{sql}")
                    checked += 1
            finally:
                session.close()
        self.assertGreater(checked, 5)

    def test_generated_shapes_stay_on_the_gpu(self):
        """Shapes the planner is known to decline are not generated under the default
        configuration: date_trunc units coarser than day, regex shorthand classes, and a
        join key column reused in the same join's inequality or second key (cuDF mixed
        join needs the equality and inequality columns to be disjoint)."""
        cfg = load_config(None, ["data.rows=[20,50]"])
        rng = random.Random(11)
        dg = DataGenerator(cfg, rng)
        ds = dg.generate(11)
        qg = QueryGenerator(cfg, ds, random.Random(11), dg)
        units = set(cfg.features.scalar_functions.date_trunc_units)
        seen_trunc = seen_ineq = seen_keys = 0
        for _ in range(800):
            q = qg.generate()
            sql = q.sql()
            for unit in re.findall(r"date_trunc\('(\w+)'", sql):
                seen_trunc += 1
                self.assertIn(unit, units, sql)
            self.assertNotRegex(sql, r"regexp_replace\([^)]*\\[dsw]", sql)
            for node in walk(q):
                if not isinstance(node, Join) or not isinstance(node.cond, Logical):
                    continue
                eq = [
                    c
                    for c in node.cond.args
                    if isinstance(c, Compare) and c.op in ("=", "IS NOT DISTINCT FROM")
                ]
                ineq = [
                    c
                    for c in node.cond.args
                    if isinstance(c, Compare) and c.op in ("<", ">", "<>", "<=", ">=")
                ]
                for e in eq:
                    for i in ineq:
                        seen_ineq += 1
                        self.assertFalse(
                            e.left.sql() == i.left.sql()
                            and e.right.sql() == i.right.sql(),
                            sql,
                        )
                for a in eq:
                    for b in eq:
                        if a is b:
                            continue
                        seen_keys += 1
                        self.assertNotEqual(a.left.sql(), b.left.sql(), sql)
                        self.assertNotEqual(a.right.sql(), b.right.sql(), sql)
        self.assertGreater(seen_trunc, 0)
        self.assertGreater(seen_ineq, 0)
        self.assertGreater(seen_keys, 0)

    def test_deterministic_for_seed(self):
        cfg = load_config(None, ["data.rows=[20,50]"])

        def batch():
            rng = random.Random(9)
            dg = DataGenerator(cfg, rng)
            ds = dg.generate(9)
            qg = QueryGenerator(cfg, ds, random.Random(9), dg)
            return [qg.generate().sql() for _ in range(30)]

        self.assertEqual(batch(), batch())


if __name__ == "__main__":
    unittest.main()
