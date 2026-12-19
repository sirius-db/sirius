"""Targeted SQL must actually exercise its edge cases and survive input permutation."""

import pathlib
import random
import tempfile
import unittest

from . import conftest_path
from siriusfuzz import query_shapes
from siriusfuzz.config import ConfigError, load_config
from siriusfuzz.query_gen import QueryGenerator
from siriusfuzz.reduce import select_edits
from siriusfuzz.report import _CLAIMED_FEATURES
from siriusfuzz.schema_gen import DataGenerator
from siriusfuzz.session import Session
from siriusfuzz.sqlast import InList, walk


class TargetedQueries(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(
            None, ["features.targeted_query_share=1", "data.rows=[4,6]"]
        )
        self.gen = DataGenerator(self.cfg, random.Random(23))
        self.ds = self.gen.generate(23)
        self.tags = query_shapes.enabled(self.cfg.features)

    def query(self, tag, seed=1):
        return query_shapes.generate(tag, self.cfg.features, random.Random(seed))

    def test_generated_and_claimed_tags_follow_switches(self):
        self.assertEqual(len(self.tags), 16)
        self.assertCountEqual(_CLAIMED_FEATURES(self.cfg), self.tags)
        qg = QueryGenerator(self.cfg, self.ds, random.Random(51), self.gen)
        seen = {qg.generate().feature_tags[0] for _ in range(180)}
        self.assertEqual(seen, set(self.tags))
        self.assertTrue(all(qg.stats[tag] > 0 for tag in seen))
        f = self.cfg.features
        f.expressions.in_list = False
        f.window_functions = False
        f.distinct = False
        f.aggregates.functions = ["sum"]
        f.subqueries.correlated_in_share = 0
        f.joins.max_tables = 1
        self.assertEqual(query_shapes.enabled(f), [])
        self.assertEqual(self.gen.generate(23).shape_tables, [])
        with self.assertRaises(ConfigError):
            load_config(None, ["features.targeted_query_share=1.01"])

    def test_fixture_replay_and_opt_out(self):
        old_data = self.ds.data_sql()
        self.assertEqual(self.gen.generate(23).data_sql(), old_data)
        self.assertNotEqual(self.gen.generate(24).shape_tables, self.ds.shape_tables)
        self.cfg.features.targeted_query_share = 0
        regular = self.gen.generate(23)
        self.assertEqual(regular.tables, self.ds.tables)
        self.assertEqual(regular.shape_tables, [])
        self.assertNotIn("sample_rows", regular.schema_sql())

    def test_constant_list_lengths_and_winner_order(self):
        for size in (16, 17, 400):
            nulls = set()
            for seed in range(10):
                lists = [
                    n
                    for n in walk(self.query(f"in_list:{size}", seed))
                    if isinstance(n, InList)
                ]
                self.assertEqual([n.negated for n in lists], [False, True])
                for expr in lists:
                    self.assertEqual(len({item.value for item in expr.items}), size)
                    self.assertEqual(len(expr.items), size)
                    nulls.add(any(item.value is None for item in expr.items))
            self.assertEqual(nulls, {True, False})
        self.assertNotIn(
            ("drop_order",), select_edits(self.query("distinct:ordered_on"))
        )

    @unittest.skipUnless(conftest_path.available_shell(), "DuckDB shell required")
    def test_sql_results_and_null_semantics_on_both_insertion_orders(self):
        with tempfile.TemporaryDirectory() as temp:
            session = Session(
                conftest_path.available_shell(),
                None,
                None,
                pathlib.Path(temp) / "db",
                0,
                cpu_only=True,
            )
            session.open()
            try:
                results = {}
                for alias, permutation in (("original", None), ("shuffled", 29)):
                    session.load_dataset(self.ds, alias, permutation_seed=permutation)
                    for tag in self.tags:
                        with self.subTest(tag=tag, permutation=permutation):
                            sql = self.query(tag).sql()
                            result = session.run(sql, gpu=False, timeout=20)
                            self.assertEqual(
                                result.status, "ok", f"{result.error}\n{sql}"
                            )
                            rows = result.result.rows
                            self.assertTrue(rows)
                            if permutation is None:
                                results[tag] = rows
                            else:
                                self.assertCountEqual(rows, results[tag])
            finally:
                session.close()
        self.assertIn((1, 2, None, None), results["agg:list_grouped"])
        self.assertEqual(results["agg:list_empty"], [(None, None, None)])
        self.assertIn((7, None, 0), results["window:empty_frame"])
        # DuckDB shells can serialize HUGEINT SUMs as JSON strings.
        peers = {
            i: (int(total), count)
            for i, total, count in results["window:range_peers"]
            if total is not None
        }
        self.assertEqual(peers[5], (4, 1))
        self.assertEqual(peers[6], peers[5])
        for tag, expected in (
            ("any", [False, False, None, False, True]),
            ("all", [True, True, None, True, False]),
        ):
            marks = dict(results["subquery:correlated_" + tag])
            self.assertEqual([marks[i] for i in range(5, 10)], expected)
        self.assertEqual(
            len(results["join:repeated_equal"]),
            len(results["join:repeated_different_filter"]) + 1,
        )
