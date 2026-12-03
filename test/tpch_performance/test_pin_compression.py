# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Benchmark runners' compression options and their interaction with the engine default."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import performance_test as benchmark
import tpch_power_throughput as power


class PinCompressionTests(unittest.TestCase):
    def test_python_connection_leaves_compression_to_the_engine(self):
        for plan_dir in (None, "/plans"):
            with self.subTest(plan_dir=plan_dir):
                con = Mock()
                with (
                    patch.object(benchmark.duckdb, "connect", return_value=con),
                    patch.object(benchmark, "PIN_COMPRESSION_PLAN_DIR", plan_dir),
                    patch.dict(os.environ, {"SIRIUS_PRE_SQL": ""}),
                ):
                    benchmark.open_connection(
                        "/tpch.duckdb", gpu_execution=True, data_source="duckdb"
                    )
                statements = [call.args[0] for call in con.execute.call_args_list]
                self.assertFalse(
                    any(s.startswith("SET pin_table_compression ") for s in statements)
                )
                plan_sets = [
                    s for s in statements if "pin_table_input_compression_plan_dir" in s
                ]
                self.assertEqual(
                    plan_sets,
                    (
                        [f"SET pin_table_input_compression_plan_dir = '{plan_dir}';"]
                        if plan_dir
                        else []
                    ),
                )

    def test_power_runner_leaves_compression_to_the_engine(self):
        for plan_dir in (None, "/plans"):
            with self.subTest(plan_dir=plan_dir):
                con = Mock()
                with (
                    patch.object(power.duckdb, "connect", return_value=con),
                    patch.dict(os.environ, {"SIRIUS_PRE_SQL": ""}),
                ):
                    power.open_benchmark_db(
                        "/tpch.duckdb", "gpu", compression_plan_dir=plan_dir
                    )
                statements = [call.args[0] for call in con.execute.call_args_list]
                self.assertFalse(
                    any(s.startswith("SET pin_table_compression ") for s in statements)
                )
                plan_sets = [
                    i
                    for i, s in enumerate(statements)
                    if "pin_table_input_compression_plan_dir" in s
                ]
                if plan_dir:
                    first_pin = next(
                        i
                        for i, statement in enumerate(statements)
                        if statement.startswith("CALL pin_table(")
                    )
                    self.assertEqual(len(plan_sets), 1)
                    self.assertLess(plan_sets[0], first_pin)
                else:
                    self.assertEqual(plan_sets, [])

    def test_power_runner_pre_sql_can_still_turn_compression_off(self):
        con = Mock()
        pre_sql = "SET pin_table_compression = false"
        with (
            patch.object(power.duckdb, "connect", return_value=con),
            patch.dict(os.environ, {"SIRIUS_PRE_SQL": pre_sql}),
        ):
            power.open_benchmark_db("/tpch.duckdb", "gpu")
        statements = [call.args[0].strip() for call in con.execute.call_args_list]
        first_pin = next(
            i for i, s in enumerate(statements) if s.startswith("CALL pin_table(")
        )
        self.assertLess(statements.index(pre_sql), first_pin)

    def test_power_runner_pre_sql_reaches_every_cursor(self):
        # Sirius settings are connection-local and a cursor is a new connection,
        # so the measured queries' cursors need the statements too.
        con = Mock()
        pre_sql = "SET expression_evaluator_strategy = 'ast_jit'; SET enable_dictionary_carrier = true"
        with (
            patch.object(power.duckdb, "connect", return_value=con),
            patch.dict(os.environ, {"SIRIUS_PRE_SQL": pre_sql}),
            patch.object(power, "_SESSION_SQL", []),
        ):
            power.open_benchmark_db("/tpch.duckdb", "none")
            cur = power.session_cursor(con)
        self.assertEqual(
            [call.args[0] for call in cur.execute.call_args_list],
            [
                "SET expression_evaluator_strategy = 'ast_jit'",
                "SET enable_dictionary_carrier = true",
            ],
        )

    def test_compressed_pin_count_counts_only_pins_with_compressed_chunks(self):
        with tempfile.TemporaryDirectory() as log_dir:
            Path(log_dir, "sirius.log").write_text(
                "[info] [pin_table] 'part' tier=gpu: automatically selecting "
                "compression plans for 4 column(s)\n"
                "[info] [materialize_all_batches_compressed] pin '/d/part.parquet': "
                "0/1 chunk(s) compressed\n"
            )
            self.assertEqual(power.pin_compression_counts(log_dir, timeout_s=0), (0, 0))
            with Path(log_dir, "sirius.log").open("a") as log:
                log.write(
                    "[info] [materialize_pin_to_host] pin '/d/lineitem.parquet': "
                    "3/13 chunk(s) compressed — remainder pinned UNCOMPRESSED\n"
                )
            self.assertEqual(power.pin_compression_counts(log_dir, timeout_s=0), (1, 0))

    def test_external_runner_script_sets_only_the_plan_dir_before_pinning(self):
        for plan_dir in (None, "/plans"):
            with (
                self.subTest(plan_dir=plan_dir),
                tempfile.TemporaryDirectory() as directory,
            ):
                with (
                    patch.object(benchmark, "PIN_COMPRESSION_PLAN_DIR", plan_dir),
                    patch.dict(os.environ, {"SIRIUS_PRE_SQL": ""}),
                ):
                    path = benchmark._build_precmd_temp_sql(
                        1,
                        "SELECT 42",
                        "/tpch.duckdb",
                        1,
                        "gpu",
                        directory,
                        "nsys",
                        "duckdb",
                    )
                statements = Path(path).read_text()
                self.assertNotIn("SET pin_table_compression ", statements)
                plan_set = "SET pin_table_input_compression_plan_dir = '/plans';"
                if plan_dir:
                    self.assertLess(
                        statements.index(plan_set), statements.index("CALL pin_table(")
                    )
                else:
                    self.assertNotIn("pin_table_input_compression_plan_dir", statements)


if __name__ == "__main__":
    unittest.main()
