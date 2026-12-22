# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""performance_test.py --expected: Sirius's Parquet answers against stored TPC-H answers, the
folder the distributed runs use."""

import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb

import expected_answers
import performance_test as benchmark

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "distributed"))
import bench  # noqa: E402


def write(con, path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con.execute(f"COPY (FROM (VALUES {rows}) t(k, v)) TO '{path}' (FORMAT parquet)")


class ValidateExpectedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sirius, self.expected = self.root / "sirius", self.root / "expected"
        self.con = duckdb.connect()
        self.addCleanup(self.con.close)

    def test_every_iteration_is_compared(self):
        write(self.con, self.expected / "q01.parquet", "(1, 2.5), (2, 4.0)")
        # Parts of one export, as PER_THREAD_OUTPUT writes them, and the row order does not count.
        write(
            self.con,
            self.sirius / "q1" / "parquet_iter0" / "data_0.parquet",
            "(2, 4.0)",
        )
        write(
            self.con,
            self.sirius / "q1" / "parquet_iter0" / "data_1.parquet",
            "(1, 2.5)",
        )
        write(
            self.con,
            self.sirius / "q1" / "parquet_iter1" / "data_0.parquet",
            "(1, 2.5), (2, 4.5)",
        )
        write(self.con, self.expected / "q06.parquet", "(1, 1.0)")
        write(
            self.con,
            self.sirius / "q6" / "parquet_iter0" / "data_0.parquet",
            "(1, 1.0)",
        )
        results = benchmark.validate_expected(self.sirius, self.expected, [1, 6, 14])
        self.assertEqual(results[1]["status"], "validation")
        self.assertIn("parquet_iter1:", results[1]["detail"])
        self.assertNotIn("parquet_iter0", results[1]["detail"])
        self.assertEqual(results[6], {"status": "success", "detail": None})
        self.assertEqual(results[14]["status"], "error")
        self.assertEqual(
            (self.sirius / "q1" / "validation.txt").read_text(),
            results[1]["detail"] + "\n",
        )
        self.assertFalse((self.sirius / "q6" / "validation.txt").exists())
        self.assertTrue((self.sirius / "q14" / "validation.txt").is_file())

    def test_q3_compares_rows_tied_at_the_limit_on_the_sort_keys(self):
        def answer(path, orderkey):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.con.execute(
                f"COPY (FROM (VALUES (7, 900.0, DATE '1995-01-01', 0), ({orderkey}, 500.0, DATE '1995-02-01', 0)) "
                f"t(l_orderkey, revenue, o_orderdate, o_shippriority)) TO '{path}' (FORMAT parquet)"
            )

        answer(self.expected / "q03.parquet", 11)
        answer(self.sirius / "q3" / "parquet_iter0" / "data_0.parquet", 12)
        results = benchmark.validate_expected(self.sirius, self.expected, [3])
        self.assertEqual(results[3]["status"], "success")


class ExpectedProblemsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name)
        con = duckdb.connect()
        for n in range(1, 23):
            write(con, self.ref / f"q{n:02d}.parquet", "(1, 1.0)")
        con.close()

    def args(self, **changes):
        values = dict(
            expected=str(self.ref),
            engine="gpu",
            duckdb_results=None,
            result_format="parquet",
            concurrency=1,
            concurrency_mode="identical",
            scale_factor="10000",
        )
        values.update(changes)
        return argparse.Namespace(**values)

    def reference(self, sf):
        """The manifest as distributed/bench.py reference writes it."""
        with tempfile.TemporaryDirectory() as folder:
            bench.write_queries(folder)
            fingerprint = bench.reference_fingerprint(sf, folder)
        expected_answers.write_manifest(
            self.ref, fingerprint, [f"q{n:02d}" for n in range(1, 23)]
        )

    def test_a_reference_written_by_bench_py_fits_its_scale_factor(self):
        self.reference(10000)
        self.assertEqual(
            benchmark.expected_problems(self.args(), None, list(range(1, 23))), []
        )

    def test_a_reference_of_another_scale_factor_is_refused(self):
        self.reference(30000)
        [problem] = benchmark.expected_problems(self.args(), None, [1])
        self.assertIn("it says SF 30000, this run is SF 10000", problem)

    def test_a_reference_without_a_manifest_names_the_command_that_writes_it(self):
        [problem] = benchmark.expected_problems(self.args(), None, [1])
        self.assertIn("bench.py reference", problem)

    def test_settings_it_cannot_work_with_are_refused(self):
        self.reference(10000)
        for changes, text in [
            ({"engine": "both"}, "--engine gpu"),
            ({"duckdb_results": "/x"}, "--duckdb-results"),
            ({"result_format": "rows"}, "--result-format parquet"),
            ({"concurrency": 2}, "concurrent runner"),
        ]:
            [problem] = benchmark.expected_problems(self.args(**changes), None, [1])
            self.assertIn(text, problem)
        (self.ref / "q05.parquet").unlink()
        [problem] = benchmark.expected_problems(self.args(), None, [1, 5])
        self.assertIn("lacks q05.parquet", problem)


if __name__ == "__main__":
    unittest.main()
