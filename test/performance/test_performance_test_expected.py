# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""performance_test.py --expected: Sirius's Parquet answers against stored TPC-H answers, the
folder the distributed runs use."""

import argparse
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import duckdb

import expected_answers
import performance_test as benchmark
from queries import queries_for_scale_factor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "distributed"))
import bench  # noqa: E402

# Runs performance_test.py --engine gpu on CPU DuckDB: the GPU settings are dropped and the
# exports are not required to come from cuDF. FAIL_EXPORT names an export path to fail, as a
# failed GPU run would.
FAKE_GPU = """
import os, sys
import duckdb
sys.path.insert(0, sys.argv.pop(1))
import performance_test as b

open_cpu, export = b.open_connection, b.export_metadata
GPU_ONLY = ("SET gpu_execution", "SET enable_duckdb_fallback", "CALL profiler_")

class Connection:
    def __init__(self, inner):
        self.inner = inner
    def __getattr__(self, name):
        return getattr(self.inner, name)
    def execute(self, sql, *args):
        if sql.lstrip().startswith(GPU_ONLY):
            return self
        fail = os.environ.get("FAIL_EXPORT")
        if fail and sql.startswith("COPY") and fail in sql:
            raise duckdb.Error("injected failure")
        self.inner.execute(sql, *args)
        return self

b.open_connection = lambda source, gpu_execution=False, **kw: Connection(
    open_cpu(source, gpu_execution=False, **kw)
)
b.export_metadata = lambda *a, require_gpu=False, **kw: export(*a, require_gpu=False, **kw)
sys.argv[0] = "performance_test.py"
b.main()
"""


def write(con, path, rows, columns="k, v"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY (FROM (VALUES {rows}) t({columns})) TO '{path}' (FORMAT parquet)"
    )


def write_manifest(ref, sf):
    """The manifest as distributed/bench.py reference writes it."""
    with tempfile.TemporaryDirectory() as folder:
        bench.write_queries(folder)
        fingerprint = bench.reference_fingerprint(sf, folder)
    expected_answers.write_manifest(
        ref, fingerprint, [f"q{n:02d}" for n in range(1, 23)]
    )


class ValidateExpectedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sirius, self.expected = self.root / "sirius", self.root / "expected"
        self.con = duckdb.connect()
        self.addCleanup(self.con.close)

    def answer(self, qnum, iteration, rows, part=0, columns="k, v"):
        path = (
            self.sirius
            / f"q{qnum}"
            / f"parquet_iter{iteration}"
            / f"data_{part}.parquet"
        )
        write(self.con, path, rows, columns)

    def test_every_iteration_is_compared(self):
        write(self.con, self.expected / "q01.parquet", "(1, 2.5), (2, 4.0)")
        # Parts of one export, as PER_THREAD_OUTPUT writes them, and the row order does not count.
        self.answer(1, 0, "(2, 4.0)")
        self.answer(1, 0, "(1, 2.5)", part=1)
        self.answer(1, 1, "(1, 2.5), (2, 4.5)")
        write(self.con, self.expected / "q06.parquet", "(1, 1.0)")
        self.answer(6, 0, "(1, 1.0)")
        self.answer(6, 1, "(1, 1.0)")
        results = benchmark.validate_expected(self.sirius, self.expected, [1, 6, 14], 2)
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

    def test_a_failed_or_missing_iteration_is_an_error_after_a_good_one(self):
        write(self.con, self.expected / "q01.parquet", "(1, 2.5)")
        self.answer(1, 0, "(1, 2.5)")
        (self.sirius / "q1" / "error.txt").write_text("iteration 1 failed\n")
        [result] = benchmark.validate_expected(
            self.sirius, self.expected, [1], 2
        ).values()
        self.assertEqual(result["status"], "error")
        self.assertIn("error.txt", result["detail"])
        self.assertIn("parquet_iter1: no Parquet answer", result["detail"])

    def test_an_unreadable_answer_is_an_error_and_the_next_query_is_still_checked(self):
        (self.expected / "q01.parquet").parent.mkdir(parents=True)
        (self.expected / "q01.parquet").write_bytes(b"PAR1 truncated")
        self.answer(1, 0, "(1, 2.5)")
        write(self.con, self.expected / "q06.parquet", "(1, 1.0)")
        self.answer(6, 0, "(1, 1.0)")
        results = benchmark.validate_expected(self.sirius, self.expected, [1, 6], 1)
        self.assertEqual(results[1]["status"], "error")
        self.assertIn("could not compare", results[1]["detail"])
        self.assertEqual(results[6]["status"], "success")

    Q3 = "l_orderkey, revenue, o_orderdate, o_shippriority"

    def test_q3_compares_rows_tied_at_the_limit_on_the_sort_keys(self):
        def rows(last_orderkey):
            # Ten rows, as LIMIT 10 leaves them; the last two are tied on the sort keys.
            head = [f"({k}, {1000.0 - k}, DATE '1995-01-01', 0)" for k in range(1, 9)]
            tie = f"(%d, 500.0, DATE '1995-02-01', 0)"
            return ", ".join(head + [tie % 20, tie % last_orderkey])

        write(self.con, self.expected / "q03.parquet", rows(21), self.Q3)
        self.answer(3, 0, rows(22), columns=self.Q3)
        [result] = benchmark.validate_expected(
            self.sirius, self.expected, [3], 1
        ).values()
        self.assertEqual(result["status"], "success")

    def test_q18_below_its_limit_is_compared_in_full(self):
        # 57 rows: LIMIT 100 cut nothing, so a different last o_orderkey is wrong.
        columns = "c_name, c_custkey, o_orderkey, o_orderdate, o_totalprice, total"

        def rows(last_orderkey):
            return ", ".join(
                f"('c{n}', {n}, {last_orderkey if n == 57 else n}, DATE '1995-01-01', "
                f"{600000.0 - n}, 300.0)"
                for n in range(1, 58)
            )

        write(self.con, self.expected / "q18.parquet", rows(2995076), columns)
        self.answer(18, 0, rows(-1), columns=columns)
        [result] = benchmark.validate_expected(
            self.sirius, self.expected, [18], 1
        ).values()
        self.assertEqual(result["status"], "validation")


class ExpectedProblemsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name)
        with duckdb.connect() as con:
            for n in range(1, 23):
                write(con, self.ref / f"q{n:02d}.parquet", "(1, 1.0)")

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

    def test_a_reference_written_by_bench_py_fits_its_scale_factor(self):
        write_manifest(self.ref, 10000)
        self.assertEqual(
            benchmark.expected_problems(self.args(), None, list(range(1, 23))), []
        )

    def test_a_reference_of_another_scale_factor_is_refused(self):
        write_manifest(self.ref, 30000)
        [problem] = benchmark.expected_problems(self.args(), None, [1])
        self.assertIn("it says SF 30000, this run is SF 10000", problem)

    def test_a_fractional_scale_factor_is_refused(self):
        # Q11's fraction differs between SF1 and SF1.5.
        write_manifest(self.ref, 1)
        self.assertEqual(
            benchmark.expected_problems(self.args(scale_factor="1"), None, [1]), []
        )
        [problem] = benchmark.expected_problems(
            self.args(scale_factor="1.5"), None, [1]
        )
        self.assertIn("whole scale factors", problem)

    def test_a_reference_without_a_manifest_names_the_command_that_writes_it(self):
        [problem] = benchmark.expected_problems(self.args(), None, [1])
        self.assertIn("bench.py reference", problem)

    def test_settings_it_cannot_work_with_are_refused(self):
        write_manifest(self.ref, 10000)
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


class ExpectedCliTest(unittest.TestCase):
    """performance_test.py --expected from the command line, on a tiny dataset."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.data = cls.root / "data"
        cls.data.mkdir()
        cls.fake_gpu = cls.root / "fake_gpu.py"
        cls.fake_gpu.write_text(FAKE_GPU)
        cls.answers = {}
        with duckdb.connect() as con:
            con.execute("INSTALL tpch; LOAD tpch; CALL dbgen(sf=0.01)")
            for (table,) in con.execute("SHOW TABLES").fetchall():
                con.execute(f"COPY {table} TO '{cls.data / table}.parquet'")
            # The run is labelled SF1; the data only has to be the data the answers were made of.
            texts = queries_for_scale_factor(1)
            for n in (1, 6):
                path = cls.root / f"q{n:02d}.parquet"
                con.execute(f"COPY ({texts[f'q{n}']}) TO '{path}'")
                cls.answers[n] = path

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name) / "ref"
        self.ref.mkdir()
        self.output = Path(tmp.name) / "output"
        for n, path in self.answers.items():
            (self.ref / path.name).write_bytes(path.read_bytes())
        write_manifest(self.ref, 1)

    def run_cli(self, *extra, expected=None, fail_export=None):
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("SIRIUS_CONFIG_FILE", "TPCH_RESULT_FORMAT", "SIRIUS_PRE_SQL")
        }
        if fail_export:
            env["FAIL_EXPORT"] = fail_export
        return subprocess.run(
            [
                sys.executable,
                str(self.fake_gpu),
                str(HERE),
                "--input",
                str(self.data),
                "--engine",
                "gpu",
                "--scale-factor",
                "1",
                "--queries",
                "1,6",
                "--output",
                str(self.output),
                "--expected",
                str(self.ref) if expected is None else expected,
                *extra,
            ],
            text=True,
            capture_output=True,
            env=env,
            timeout=300,
        )

    def validation(self):
        [run] = self.output.iterdir()
        return (run / "validation.csv").read_text().splitlines()[1:], run

    def test_matching_answers_exit_zero(self):
        result = self.run_cli("--iterations", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.validation()[0], ["Q1,success", "Q6,success"])

    def test_a_wrong_answer_exits_nonzero(self):
        with duckdb.connect() as con:
            con.execute(
                f"COPY (SELECT revenue + 1 AS revenue FROM '{self.answers[6]}') "
                f"TO '{self.ref / 'q06.parquet'}'"
            )
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        rows, run = self.validation()
        self.assertEqual(rows, ["Q1,success", "Q6,validation"])
        self.assertIn(
            "rows differ", (run / "sirius" / "q6" / "validation.txt").read_text()
        )

    def test_a_failed_second_iteration_is_an_error(self):
        result = self.run_cli(
            "--iterations", "2", "--keep-going", fail_export="q1/parquet_iter1"
        )
        self.assertNotEqual(result.returncode, 0)
        rows, run = self.validation()
        self.assertEqual(rows, ["Q1,error", "Q6,success"])
        self.assertIn(
            "error.txt", (run / "sirius" / "q1" / "validation.txt").read_text()
        )

    def test_an_unreadable_expected_answer_still_writes_both_reports(self):
        (self.ref / "q01.parquet").write_bytes(b"PAR1 truncated")
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        rows, run = self.validation()
        self.assertEqual(rows, ["Q1,error", "Q6,success"])
        self.assertTrue((run / "sirius" / "q1" / "validation.txt").is_file())

    def test_an_empty_folder_name_is_refused(self):
        result = self.run_cli(expected="")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--expected: the path is empty", result.stderr)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
