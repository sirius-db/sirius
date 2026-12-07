# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import json
import math
import os
import shutil
import tempfile
import unittest
from datetime import datetime

import duckdb
import tpcds_kit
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

    def test_qphds_is_sf_times_q_over_geomean_of_all_four_terms(self):
        # T_PT = 4 h, T_TT = 4 h, T_DM = 1 h, T_LD = 0.01 * 4 * 25 h = 1 h;
        # (4 * 4 * 1 * 1) ** (1/4) = 2.
        score = runner.qphds(
            10, 4, 99, 3600.0, 7200.0, 7200.0, 1800.0, 1800.0, 25 * 3600.0
        )
        self.assertEqual(score, math.floor(10 * 4 * 99 / 2))


class StreamAssignmentTest(unittest.TestCase):
    def test_throughput_tests_use_disjoint_streams(self):
        self.assertEqual(runner.throughput_streams(1, 4), [1, 2, 3, 4])
        self.assertEqual(runner.throughput_streams(2, 4), [5, 6, 7, 8])

    def test_each_data_maintenance_test_runs_half_the_refresh_sets(self):
        self.assertEqual(runner.refresh_sets(1, 4), [1, 2])
        self.assertEqual(runner.refresh_sets(2, 4), [3, 4])

    def test_flat_data_needs_an_even_stream_count(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(["--sf", "1", "--flat-data", "x", "--streams", "3"])

    def test_flat_data_pins_on_the_gpu_only(self):
        flat = ["--sf", "1", "--flat-data", "x"]
        self.assertEqual(runner.parse_args(flat).pin, "host")
        self.assertEqual(runner.parse_args(flat + ["--pin", "gpu"]).pin, "gpu")
        self.assertEqual(runner.parse_args(flat + ["--engine", "cpu"]).pin, "none")
        self.assertEqual(runner.parse_args(["--sf", "1", "--input", "x"]).pin, "none")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(flat + ["--pin", "none"])


class KitTest(unittest.TestCase):
    def test_rewrite_spells_day_arithmetic_with_interval_and_quotes_at(self):
        text = (
            "select (cast('2000-01-03' as date) +  30 days), "
            'd_date - 14 days, 1 as "30 days" from (select 1) at, t'
        )
        self.assertEqual(
            tpcds_kit.rewrite(text),
            "select (cast('2000-01-03' as date) + INTERVAL (30) DAY), "
            'd_date - INTERVAL (14) DAY, 1 as "30 days" from (select 1) "at", t',
        )

    def test_rng_seed_is_mmddhhmmsss(self):
        when = datetime(2026, 12, 2, 7, 41, 17, 612345)
        self.assertEqual(tpcds_kit.rng_seed(when), "12020741176")

    def test_parse_stream_keeps_order_and_splits_statements(self):
        path = os.path.join(tempfile.mkdtemp(prefix="tpcds-stream-"), "query_1.sql")
        self.addCleanup(shutil.rmtree, os.path.dirname(path))
        with open(path, "w") as f:
            for n, (template, body) in enumerate(
                ((14, "select 1;\nselect 2;\n"), (3, "select 3 + 7 days;\n")), 1
            ):
                f.write(
                    f"-- start query {n} in stream 1 using template query{template}.tpl\n"
                )
                f.write(body)
                f.write(
                    f"-- end query {n} in stream 1 using template query{template}.tpl\n"
                )
        self.assertEqual(
            tpcds_kit.parse_stream(path),
            [(14, ["select 1", "select 2"]), (3, ["select 3 + INTERVAL (7) DAY"])],
        )

    def test_flat_files_finds_single_or_parallel_files(self):
        directory = tempfile.mkdtemp(prefix="tpcds-flat-")
        self.addCleanup(shutil.rmtree, directory)
        for name in ("store.dat", "store_sales_2_2.dat", "store_sales_1_2.dat"):
            open(os.path.join(directory, name), "w").close()
        self.assertEqual(
            tpcds_kit.flat_files(directory, "store"),
            [os.path.join(directory, "store.dat")],
        )
        self.assertEqual(
            [
                os.path.basename(p)
                for p in tpcds_kit.flat_files(directory, "store_sales")
            ],
            ["store_sales_1_2.dat", "store_sales_2_2.dat"],
        )


@unittest.skipUnless(
    os.environ.get("TPCDS_FLAT_DATA")
    and os.path.isfile(os.path.join(runner.DEFAULT_KIT, "dsqgen")),
    "set TPCDS_FLAT_DATA to generate_tpcds_flat.sh <SF> 2 output and build the kit",
)
class KitEndToEndTest(unittest.TestCase):
    def test_load_streams_and_refresh_runs_validate_on_cpu(self):
        output = tempfile.mkdtemp(prefix="tpcds-kit-out-")
        self.addCleanup(shutil.rmtree, output)
        argv = [
            "--sf", os.environ.get("TPCDS_FLAT_SF", "1"),
            "--flat-data", os.environ["TPCDS_FLAT_DATA"],
            "--engine", "cpu",
            "--streams", "2",
            "--queries", QUERIES,
            "--output-root", output,
        ]  # fmt: skip
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(argv), 0)
        (run_dir,) = os.listdir(output)
        with open(os.path.join(output, run_dir, "metrics.json")) as f:
            metrics = json.load(f)
        self.assertEqual(metrics["validation_status"], "passed")
        self.assertGreater(metrics["qphds"], 0)
        self.assertEqual(sorted(metrics["data_maintenance1"]["rows"]), ["1"])
        self.assertEqual(sorted(metrics["data_maintenance2"]["rows"]), ["2"])
        self.assertFalse(os.path.exists(os.path.join(output, run_dir, "tpcds.duckdb")))

    def test_stored_reference_replaces_the_replay_and_fixes_the_seed(self):
        output = tempfile.mkdtemp(prefix="tpcds-kit-out-")
        self.addCleanup(shutil.rmtree, output)
        reference = os.path.join(output, "reference")
        os.makedirs(os.path.join(output, "runs"))
        argv = [
            "--sf", os.environ.get("TPCDS_FLAT_SF", "1"),
            "--flat-data", os.environ["TPCDS_FLAT_DATA"],
            "--engine", "cpu",
            "--streams", "2",
            "--queries", QUERIES,
            "--output-root", os.path.join(output, "runs"),
        ]  # fmt: skip

        def run(*extra):
            with contextlib.redirect_stdout(io.StringIO()):
                code = runner.main(argv + list(extra))
            runs = os.path.join(output, "runs")
            (run_dir,) = os.listdir(runs)
            with open(os.path.join(runs, run_dir, "metrics.json")) as f:
                metrics = json.load(f)
            shutil.rmtree(os.path.join(runs, run_dir))
            return code, metrics

        code, saved = run("--save-reference", reference)
        self.assertEqual(code, 0)
        with open(os.path.join(reference, "manifest.json")) as f:
            manifest = json.load(f)
        self.assertEqual(manifest["fingerprint"]["rngseed"], saved["rngseed"])
        self.assertEqual(
            manifest["labels"],
            ["power", "throughput1_s1", "throughput1_s2"]
            + ["throughput2_s3", "throughput2_s4"],
        )

        code, reused = run("--reference", reference)
        self.assertEqual(code, 0)
        self.assertEqual(reused["validation_status"], "passed")
        self.assertEqual(reused["rngseed"], saved["rngseed"])

        code, reseeded = run("--reference", reference, "--rngseed", "1")
        self.assertEqual(code, 1)
        self.assertIn("rngseed", reseeded["validation_error"])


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
            sorted(
                ["power", "throughput1_s1", "throughput1_s2"]
                + ["throughput2_s3", "throughput2_s4"]
            ),
        )
        self.assertEqual(sorted(metrics["throughput1"]["query_times"]), ["1", "2"])
        self.assertEqual(sorted(metrics["throughput2"]["query_times"]), ["3", "4"])
        self.assertIsNone(metrics["qphds"])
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

    def _saved_reference(self):
        reference = os.path.join(tempfile.mkdtemp(prefix="tpcds-power-ref-"), "ref")
        self.addCleanup(shutil.rmtree, os.path.dirname(reference))
        code, run_dir, metrics = self.run_main("--save-reference", reference)
        self.assertEqual(code, 0)
        self.assertEqual(metrics["validation_status"], "passed")
        shutil.rmtree(run_dir)
        return reference

    def test_stored_reference_replaces_the_cpu_pass(self):
        reference = self._saved_reference()
        with open(os.path.join(reference, "manifest.json")) as f:
            manifest = json.load(f)
        self.assertEqual(manifest["labels"], ["queries"])
        self.assertEqual(manifest["fingerprint"]["mode"], "fixed")
        self.assertTrue(
            os.path.isfile(os.path.join(reference, "queries", "q42", "result.txt"))
        )

        code, run_dir, metrics = self.run_main("--reference", reference)
        self.assertEqual(code, 0)
        self.assertEqual(metrics["validation_status"], "passed")
        self.assertEqual(len(metrics["validation"]), 5)
        self.assertFalse(os.path.exists(os.path.join(run_dir, "results", "duckdb")))

    def test_stored_reference_mismatch_fails_the_run(self):
        reference = self._saved_reference()
        with open(os.path.join(reference, "queries", "q42", "result.txt"), "a") as f:
            f.write("(1, 2, 3)\n")
        code, run_dir, metrics = self.run_main("--reference", reference)
        self.assertEqual(code, 1)
        self.assertTrue(
            metrics["validation"]["throughput2_s4"]["q42"].startswith("validation")
        )
        shutil.rmtree(run_dir)

        # A reference for other queries fails validation but still reports the score.
        code, _, metrics = self.run_main("--reference", reference, "--queries", "3,7")
        self.assertEqual(code, 1)
        self.assertEqual(metrics["validation_status"], "failed")
        self.assertIn("queries_sha256", metrics["validation_error"])
        self.assertGreater(metrics["qphds_power_throughput"], 0)

    def test_incomplete_reference_is_rejected_before_the_run(self):
        reference = self._saved_reference()
        shutil.rmtree(os.path.join(reference, "queries"))
        with self.assertRaises(SystemExit) as raised:
            self.run_main("--reference", reference)
        self.assertIn("missing states ['queries']", str(raised.exception))

    def test_fixed_reference_is_saved_when_the_timed_run_fails(self):
        reference = os.path.join(tempfile.mkdtemp(prefix="tpcds-power-ref-"), "ref")
        self.addCleanup(shutil.rmtree, os.path.dirname(reference))
        original = runner.run_stream

        def failing(cur, plan, *rest):
            return original(cur, [(3, ["SELECT * FROM no_such_table"])], *rest)

        runner.run_stream = failing
        try:
            code, run_dir, metrics = self.run_main("--save-reference", reference)
        finally:
            runner.run_stream = original
        self.assertEqual(code, 1)
        self.assertEqual(metrics["validation_status"], "not run")
        shutil.rmtree(run_dir)

        code, _, metrics = self.run_main("--reference", reference)
        self.assertEqual(code, 0)
        self.assertEqual(metrics["validation_status"], "passed")

    def test_save_reference_needs_a_new_directory(self):
        argv = ["--sf", "1", "--input", "x", "--save-reference", self.output]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(argv)

    def test_failing_query_stops_the_run_without_a_score(self):
        original = runner.run_stream

        def failing(cur, plan, *rest):
            plan = [
                (q, ["SELECT * FROM no_such_table"] if q == 19 else statements)
                for q, statements in plan
            ]
            return original(cur, plan, *rest)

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
