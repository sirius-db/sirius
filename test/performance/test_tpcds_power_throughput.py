# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
import math
import os
import shutil
import tempfile
import unittest

import duckdb
import tpcds_power_throughput as runner
from tpcds_workload import _load_tpcds

QUERIES = "3,7,19,42,52"


def _write_dataset(directory):
    with duckdb.connect() as con:
        _load_tpcds(con)
        con.execute("CALL dsdgen(sf=0.01)")
        tables = [
            t
            for (t,) in con.execute(
                "SELECT table_name FROM duckdb_tables() WHERE NOT internal"
            ).fetchall()
        ]
        for table in tables:
            path = os.path.join(directory, f"{table}.parquet").replace("'", "''")
            con.execute(f"COPY {table} TO '{path}' (FORMAT parquet)")


class StreamOrderTest(unittest.TestCase):
    def test_stream_zero_keeps_query_order(self):
        self.assertEqual(runner.stream_order(0, [1, 2, 3, 4]), [1, 2, 3, 4])

    def test_streams_are_distinct_repeatable_permutations(self):
        queries = list(range(1, 100))
        orders = [runner.stream_order(s, queries) for s in range(1, 5)]
        for order in orders:
            self.assertEqual(sorted(order), queries)
        self.assertEqual(len({tuple(o) for o in orders}), 4)
        self.assertEqual(orders[0], runner.stream_order(1, queries))


class ScoreTest(unittest.TestCase):
    def test_score_is_sf_times_q_over_geomean_of_pt_and_tt(self):
        # T_PT = 1 h * 4 streams, T_TT = 2 h + 2 h; sqrt(4 * 4) = 4.
        score = runner.qphds_power_throughput(10, 4, 99, 3600.0, 7200.0, 7200.0)
        self.assertEqual(score, math.floor(10 * 4 * 99 / 4))


class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = tempfile.mkdtemp(prefix="tpcds-power-data-")
        _write_dataset(cls.data)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.data)

    def setUp(self):
        self.output = tempfile.mkdtemp(prefix="tpcds-power-out-")

    def tearDown(self):
        shutil.rmtree(self.output)

    def run_main(self, *extra):
        argv = [
            "--sf",
            "0.01",
            "--input",
            self.data,
            "--engine",
            "cpu",
            "--streams",
            "2",
            "--queries",
            QUERIES,
            "--output-root",
            self.output,
            *extra,
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            code = runner.main(argv)
        (run_dir,) = os.listdir(self.output)
        with open(os.path.join(self.output, run_dir, "metrics.json")) as f:
            return code, os.path.join(self.output, run_dir), json.load(f)

    def test_runs_power_and_two_throughput_tests_and_validates_every_stream(self):
        code, run_dir, metrics = self.run_main()
        self.assertEqual(code, 0)
        self.assertEqual(metrics["validation_status"], "passed")
        self.assertFalse(metrics["official"])
        self.assertGreater(metrics["qphds_power_throughput"], 0)
        self.assertEqual(
            sorted(metrics["validation"]),
            sorted(["power"] + [f"throughput{t}_s{s}" for t in (1, 2) for s in (1, 2)]),
        )
        for test in (1, 2):
            self.assertEqual(
                sorted(metrics[f"throughput{test}"]["query_times"]), ["1", "2"]
            )
        with open(os.path.join(run_dir, "timings.csv")) as f:
            # header + power + 2 tests x 2 streams, 5 queries each
            self.assertEqual(len(f.readlines()), 1 + 5 * 5)

    def test_saved_reference_mismatch_fails_the_run(self):
        reference = os.path.join(tempfile.mkdtemp(prefix="tpcds-power-ref-"), "duckdb")
        self.addCleanup(shutil.rmtree, os.path.dirname(reference))
        code, run_dir, _ = self.run_main()
        self.assertEqual(code, 0)
        shutil.copytree(os.path.join(run_dir, "results", "duckdb"), reference)
        with open(os.path.join(reference, "q42", "result.txt"), "a") as f:
            f.write("(1, 2, 3)\n")
        shutil.rmtree(run_dir)

        code, _, metrics = self.run_main("--duckdb-results", reference)
        self.assertEqual(code, 1)
        self.assertEqual(metrics["validation_status"], "failed")
        self.assertTrue(metrics["validation"]["power"]["q42"].startswith("validation"))
        self.assertEqual(metrics["validation"]["power"]["q3"], "success")

    def test_failing_query_stops_the_run_without_a_score(self):
        original = runner.run_stream

        def failing(cur, texts, order, *rest):
            texts = dict(texts)
            texts[19] = "SELECT * FROM no_such_table"
            return original(cur, texts, order, *rest)

        runner.run_stream = failing
        try:
            code, run_dir, metrics = self.run_main()
        finally:
            runner.run_stream = original
        self.assertEqual(code, 1)
        self.assertIsNone(metrics["qphds_power_throughput"])
        self.assertIn("q19", metrics["error"])
        self.assertTrue(
            os.path.exists(
                os.path.join(run_dir, "results", "power", "q19", "error.txt")
            )
        )


if __name__ == "__main__":
    unittest.main()
