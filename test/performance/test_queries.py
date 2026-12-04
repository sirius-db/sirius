# =============================================================================
# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.
# =============================================================================

import json
import os
from decimal import Decimal
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import performance_test
import tpch_power_throughput
import duckdb

from queries import (
    QUERIES,
    q11_fraction,
    queries_for_scale_factor,
    render_query_files,
    scale_factor_from_label,
)


def _tpch_loadable():
    try:
        duckdb.connect().execute("LOAD tpch")
    except duckdb.Error:
        return False
    return True


class TestScaleAwareQueries(unittest.TestCase):
    def test_q11_fraction_has_four_significant_digits(self):
        expected = {
            1: "0.0001",
            10: "0.00001",
            30: "0.000003333",
            50: "0.000002",
            100: "0.000001",
            500: "0.0000002",
            1000: "0.0000001",
            10000: "0.00000001",
            30000: "0.000000003333",
            100000: "0.000000001",
            300000: "0.0000000003333",
        }
        for scale_factor, fraction in expected.items():
            with self.subTest(scale_factor=scale_factor):
                self.assertEqual(q11_fraction(scale_factor), fraction)
                self.assertIn(
                    f"* {fraction}", queries_for_scale_factor(scale_factor)["q11"]
                )

    def test_only_q11_changes_with_scale_factor(self):
        sf1 = queries_for_scale_factor(1)
        sf100 = queries_for_scale_factor(100)
        self.assertEqual(set(sf1), set(sf100))
        for query_name in sf1.keys() - {"q11"}:
            with self.subTest(query=query_name):
                self.assertEqual(sf1[query_name], sf100[query_name])
        self.assertNotEqual(sf1["q11"], sf100["q11"])

    def test_sf1_changes_only_how_q11_writes_its_fraction(self):
        sf1 = queries_for_scale_factor(1)
        self.assertEqual(QUERIES.keys(), sf1.keys())
        for query_name in QUERIES.keys() - {"q11"}:
            self.assertEqual(QUERIES[query_name], sf1[query_name])
        self.assertEqual(QUERIES["q11"].replace("0.0001000000", "0.0001"), sf1["q11"])

    @unittest.skipUnless(_tpch_loadable(), "the tpch extension is not installed")
    def test_texts_are_duckdb_tpch_queries(self):
        con = duckdb.connect()
        con.execute("LOAD tpch")
        rows = con.execute("SELECT query_nr, query FROM tpch_queries()").fetchall()
        self.assertEqual(len(rows), 22)
        for number, text in rows:
            with self.subTest(query=number):
                self.assertEqual(
                    QUERIES[f"q{number}"], text.strip().rstrip(";").rstrip()
                )

    def test_scale_factor_labels_give_their_leading_number(self):
        self.assertEqual(scale_factor_from_label("100_rg2m"), 100)
        self.assertEqual(scale_factor_from_label("30000"), 30000)
        self.assertEqual(scale_factor_from_label("0.1"), Decimal("0.1"))
        with self.assertRaises(ValueError):
            scale_factor_from_label("rg2m")

    def test_rendered_files_hold_the_run_scale_fraction(self):
        with tempfile.TemporaryDirectory() as root:
            out = render_query_files(30000, output_root=root)
            self.assertEqual(len(list(out.glob("q*.sql"))), 22)
            q11 = (out / "q11.sql").read_text()
            self.assertIn("* 0.000000003333", q11)
            self.assertNotIn("0.0001000000", q11)
            self.assertEqual(out, render_query_files(30000, output_root=root))
            self.assertNotEqual(out, render_query_files(10000, output_root=root))

    def test_invalid_scale_factors_are_rejected(self):
        for scale_factor in (0, -1, "nan", "inf", "not-a-number"):
            with self.subTest(scale_factor=scale_factor):
                with self.assertRaises(ValueError):
                    queries_for_scale_factor(scale_factor)

    def test_benchmark_artifacts_record_scale_and_effective_sql(self):
        query_texts = queries_for_scale_factor(100)
        with tempfile.TemporaryDirectory() as output_root:
            with patch.object(
                performance_test, "get_git_info", return_value=("abc", "branch")
            ):
                benchmark_dir, _, _ = performance_test.setup_benchmark_dir(
                    output_root,
                    "grouped",
                    1,
                    "cpu",
                    [11],
                    "",
                    "none",
                    100,
                    query_texts,
                )
            with open(os.path.join(benchmark_dir, "metadata.json")) as f:
                metadata = json.load(f)
            with open(os.path.join(benchmark_dir, "queries", "q11.sql")) as f:
                q11_sql = f.read()

        self.assertEqual(metadata["scale_factor"], 100)
        self.assertEqual(metadata["query_set"], "tpch-validation")
        self.assertRegex(metadata["queries_sha256"], "^[0-9a-f]{64}$")
        self.assertIn("* 0.000001\n", q11_sql)

    def test_external_runner_scripts_use_rendered_query(self):
        q11_sql = queries_for_scale_factor(500)["q11"]
        with tempfile.TemporaryDirectory() as qdir:
            for precmd in ("nsys", "gdb"):
                with self.subTest(precmd=precmd):
                    script_path = performance_test._build_precmd_temp_sql(
                        11, q11_sql, "unused.duckdb", 1, "none", qdir, precmd, "duckdb"
                    )
                    with open(script_path) as f:
                        script = f.read()
                    self.assertIn("* 0.0000002\n", script)
                    self.assertNotIn("* 0.0001000000", script)

    def test_power_throughput_fixed_queries_use_run_scale(self):
        args = SimpleNamespace(
            vary_predicates=False,
            query_texts=queries_for_scale_factor(1000),
        )
        stream = dict(tpch_power_throughput.stream_queries(0, args))

        self.assertIn("* 0.0000001\n", stream[11][0])

    def test_validation_worker_builds_fixed_queries_for_run_scale(self):
        spec = {
            "run_dir": "unused",
            "vary_predicates": False,
            "query_dir": "unused",
            "sf": 1000,
            "scratch": "unused.duckdb",
            "input": "unused.duckdb",
        }
        with tempfile.TemporaryDirectory() as run_dir:
            spec_path = os.path.join(run_dir, "spec.json")
            with open(spec_path, "w") as f:
                json.dump(spec, f)
            with (
                patch.object(
                    tpch_power_throughput,
                    "stream_queries",
                    wraps=tpch_power_throughput.stream_queries,
                ) as stream_queries,
                patch.object(
                    tpch_power_throughput,
                    "copy_database",
                    side_effect=RuntimeError("stop before opening database"),
                ),
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "stop before opening database"
                ):
                    tpch_power_throughput.validation_worker(spec_path)

        worker_args = stream_queries.call_args.args[1]
        self.assertIn("* 0.0000001\n", worker_args.query_texts["q11"])


class _RecordingConnection:
    def __init__(self):
        self.statements = []

    def execute(self, sql):
        self.statements.append(sql.strip())
        return self

    def fetchall(self):
        return []


class TestOpenConnection(unittest.TestCase):
    def test_gpu_connection_applies_compression_plans_and_pre_sql_after_load(self):
        con = _RecordingConnection()
        pre_sql = "SET expression_evaluator_strategy = 'ast_jit'; SET threads = 4"
        with (
            patch.object(performance_test.duckdb, "connect", return_value=con),
            patch.object(performance_test, "PIN_COMPRESSION_PLAN_DIR", "/plans"),
            patch.dict(os.environ, {"SIRIUS_PRE_SQL": pre_sql}),
        ):
            performance_test.open_connection(
                "unused.duckdb", gpu_execution=True, data_source="duckdb"
            )

        load = next(i for i, s in enumerate(con.statements) if s.startswith("LOAD "))
        self.assertEqual(
            con.statements[load + 1 :],
            [
                "SET pin_table_input_compression_plan_dir = '/plans';",
                "SET expression_evaluator_strategy = 'ast_jit'",
                "SET threads = 4",
            ],
        )

    def test_cpu_connection_runs_no_sirius_setup(self):
        con = _RecordingConnection()
        with (
            patch.object(performance_test.duckdb, "connect", return_value=con),
            patch.object(performance_test, "PIN_COMPRESSION_PLAN_DIR", "/plans"),
            patch.dict(os.environ, {"SIRIUS_PRE_SQL": "SET threads = 4"}),
        ):
            performance_test.open_connection(
                "unused.duckdb", gpu_execution=False, data_source="duckdb"
            )

        # Only DuckDB's own thread unpinning; no Sirius setup.
        self.assertEqual(
            con.statements, list(performance_test.UNPIN_DUCKDB_THREADS_SQL)
        )


if __name__ == "__main__":
    unittest.main()
