import random
import unittest

try:
    import duckdb
except ImportError:
    duckdb = None

from siriusfuzz.compare import canonical
from siriusfuzz.config import FuzzConfig, load_config
from siriusfuzz.query_gen import QueryGenerator, Scope, ScopeTable
from siriusfuzz.schema_gen import DataGenerator
from siriusfuzz.sqlast import Agg, Cast, ColumnRef, Join, Select, SelectItem, TableRef


class LargeDataTests(unittest.TestCase):
    def _dataset(self):
        cfg = FuzzConfig()
        cfg.data.large.fraction = 1.0
        cfg.data.large.dims = [2, 2]
        cfg.data.large.fact_tables = [2, 2]
        cfg.data.large.fact_rows = [1000, 1000]
        return cfg, DataGenerator(cfg, random.Random(0)).generate(20261112)

    @unittest.skipIf(duckdb is None, "needs the duckdb Python package")
    def test_fact_sql_replays_and_permutation_preserves_multiset(self):
        _, ds = self._dataset()
        fact = ds.table("f0")
        self.assertEqual(
            [c.name for c in ds.table("f1").columns if c.name.startswith("fk_")],
            ["fk_t0", "fk_t1"],
        )
        self.assertEqual(fact.rows, [])
        self.assertLess(len(fact.insert_select), 30000)
        base = duckdb.connect(":memory:")
        perm = duckdb.connect(":memory:")
        for connection, seed in ((base, None), (perm, 4321)):
            connection.execute(ds.schema_sql())
            connection.execute(ds.data_sql(seed))
            self.assertEqual(
                connection.execute(
                    'SELECT count(*), count(DISTINCT k) FROM "f0"'
                ).fetchone(),
                (1000, 1000),
            )
        for name in ("f0", "f1"):
            scan = f'SELECT k FROM "{name}" ORDER BY rowid'
            self.assertNotEqual(
                base.execute(scan).fetchall(), perm.execute(scan).fetchall()
            )
        for table in ds.tables:
            name = table.name
            rows_a = base.execute(f'SELECT * FROM "{name}" ORDER BY ALL').fetchall()
            rows_b = perm.execute(f'SELECT * FROM "{name}" ORDER BY ALL').fetchall()
            self.assertEqual(
                [canonical(row) for row in rows_a], [canonical(row) for row in rows_b]
            )
        nulls, dangling, valid = base.execute(
            "SELECT count(*) FILTER (WHERE fk_t0 IS NULL), "
            "count(*) FILTER (WHERE fk_t0 >= (SELECT count(*) FROM t0)), "
            "count(*) FILTER (WHERE fk_t0 < (SELECT count(*) FROM t0)) FROM f0"
        ).fetchone()
        self.assertGreater(nulls, 0)
        self.assertGreater(dangling, 0)
        self.assertGreater(valid, 0)

    @unittest.skipIf(duckdb is None, "needs the duckdb Python package")
    def test_fact_varchar_coverage_matches_values_selected_by_sql(self):
        for rows, limit, expected in (
            (1000, 4095, True),
            (1, 4095, False),
            (1000, 1, False),
        ):
            cfg = load_config(
                None,
                [
                    "data.large.fraction=1",
                    "data.rows=[50,50]",
                    f"data.large.fact_rows=[{rows},{rows}]",
                    f"data.strings.max_len={limit}",
                ],
            )
            dg = DataGenerator(cfg, random.Random(1))
            ds = dg.generate(1)
            fact = ds.table("f0")
            self.assertFalse(fact.rows)
            with duckdb.connect(":memory:") as db:
                db.execute(fact.create_sql())
                db.execute(fact.insert_select)
                utf8, longest = db.execute(
                    "SELECT bool_or(strlen(c0_s) > length(c0_s)), max(strlen(c0_s)) FROM f0"
                ).fetchone()
            self.assertEqual(utf8, expected)
            self.assertLessEqual(longest, limit)
            gen = QueryGenerator(cfg, ds, random.Random(1), dg)
            col = next(c for c in fact.columns if c.name == "c0_s")
            gen._record_features(
                Select(
                    [SelectItem(ColumnRef("f", col.name, col.type), "v")],
                    TableRef("f0", "f"),
                )
            )
            self.assertEqual(bool(gen.stats["type:varchar_utf8"]), utf8)

    def test_fact_dimension_join_uses_foreign_key(self):
        cfg, ds = self._dataset()
        gen = QueryGenerator(cfg, ds, random.Random(7))
        fact = ds.table("f0")
        dim = ds.table("t0")
        left = ScopeTable(
            "a0", [ColumnRef("a0", c.name, c.type) for c in fact.columns], "f0"
        )
        right = ScopeTable(
            "a1", [ColumnRef("a1", c.name, c.type) for c in dim.columns], "t0"
        )
        other_fact = ScopeTable(
            "b", [ColumnRef("b", c.name, c.type) for c in fact.columns], "f0"
        )
        cfg.features.joins.mixed_integer_keys = True
        for a, b, left_key, right_key in (
            (left, right, "fk_t0", "k"),
            (right, left, "k", "fk_t0"),
            (left, other_fact, "k", "k"),
        ):
            for allow_cartesian in (True, False):
                for _ in range(40):
                    cond = gen._gen_join_cond(
                        Scope([a]), b, "inner", allow_ineq_only=allow_cartesian
                    )
                    self.assertEqual(
                        (cond.op, cond.left.name, cond.right.name),
                        ("=", left_key, right_key),
                    )

    def test_large_projection_is_bounded_and_nested_queries_use_dimensions(self):
        cfg, ds = self._dataset()
        gen = QueryGenerator(cfg, ds, random.Random(91))
        saw_projection = saw_wrapped_sum = False
        for _ in range(200):
            nested = gen._gen_select(depth=1, outer=None)
            self.assertNotIn('FROM "f', nested.sql())
            select = gen._gen_select(depth=0, outer=None)
            if 'FROM "f' not in select.sql():
                continue
            cap = '"k" < CAST(1000 AS BIGINT)'
            if "ungrouped_aggregate" in select.feature_tags:
                self.assertNotIn(cap, select.sql())
                saw_wrapped_sum |= any(
                    isinstance(item.expr, Cast)
                    and isinstance(item.expr.child, Agg)
                    and item.expr.child.name == "sum"
                    for item in select.items
                )
            elif not select.group_by:
                saw_projection = True
                self.assertIn(cap, select.sql())
        self.assertTrue(saw_projection)
        self.assertTrue(saw_wrapped_sum)

    def test_facts_do_not_join_through_multiplied_dimension_keys(self):
        cfg = load_config(
            None,
            [
                "data.large.fraction=1",
                "data.rows=[200,200]",
                "data.large.fact_bias=0",
                "features.joins.types=[inner]",
                "features.joins.max_tables=3",
            ],
        )
        dg = DataGenerator(cfg, random.Random(7))
        gen = QueryGenerator(cfg, dg.generate(7), random.Random(7), dg)

        def tables(node):
            if isinstance(node, TableRef):
                return [node.table]
            if isinstance(node, Join):
                if node.join_type in ("semi", "anti"):
                    return tables(node.left)
                return tables(node.left) + tables(node.right)
            return []

        saw_cross = saw_fact_dimension = False
        for _ in range(1000):
            tree, _ = gen._gen_from(0, None, {}, None, "full")
            while isinstance(tree, Join):
                left = tables(tree.left)
                right = tables(tree.right)
                saw_cross |= tree.join_type == "cross"
                if any(name.startswith("f") for name in right):
                    self.assertLessEqual(len(left), 1, tree.sql())
                    saw_fact_dimension |= any(name.startswith("t") for name in left)
                tree = tree.left
        self.assertTrue(saw_cross)
        self.assertTrue(saw_fact_dimension)


if __name__ == "__main__":
    unittest.main()
