# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Quent labels for the queries the Python harness runs directly.

`sirius_set_query_label` sets a pending label that the next Sirius-intercepted
query consumes, so the CALL has to come after GPU setup and before the timer.
Otherwise Quent records the query as `unnamed`, and a CALL inside the timed
window would also land in `runtime_s`.
"""

import unittest
from unittest.mock import patch

import performance_test as benchmark


class FakeConnection:
    """Records the statements it is given and answers them with no rows."""

    def __init__(self):
        self.statements = []

    def execute(self, sql):
        self.statements.append(sql)
        return self

    def fetchall(self):
        return []


class QueryLabelTests(unittest.TestCase):
    def test_label_is_one_based_and_names_the_benchmark(self):
        self.assertEqual(benchmark.query_telemetry_label(1, 0), "tpch_q1_iter1")
        self.assertEqual(benchmark.query_telemetry_label(3, 4), "tpch_q3_iter5")
        self.assertEqual(
            benchmark.query_telemetry_label(1, 0, "scale_bench"),
            "scale_bench_q1_iter1",
        )

    def test_quotes_in_the_label_are_escaped(self):
        con = FakeConnection()
        benchmark.set_query_label(con, "tpch_q1_o'brien_iter1")
        self.assertEqual(
            con.statements,
            ["CALL sirius_set_query_label('tpch_q1_o''brien_iter1')"],
        )

    def test_gpu_run_labels_before_the_timed_query(self):
        con = FakeConnection()
        with patch.object(benchmark, "log"):
            elapsed, rows = benchmark.time_query(con, 1, "SELECT 1;", True, iteration=2)

        self.assertEqual(rows, [])
        self.assertEqual(
            con.statements,
            [
                "SET gpu_execution = true;",
                "CALL sirius_set_query_label('tpch_q1_iter3')",
                "SELECT 1;",
            ],
        )
        self.assertGreaterEqual(elapsed, 0.0)

    def test_scale_bench_run_labels_with_its_own_prefix(self):
        con = FakeConnection()
        with patch.object(benchmark, "log"):
            benchmark.time_query(
                con, 2, "SELECT 1;", True, iteration=0, benchmark="scale_bench"
            )

        self.assertIn(
            "CALL sirius_set_query_label('scale_bench_q2_iter1')",
            con.statements,
        )

    def test_cpu_run_sets_no_label(self):
        con = FakeConnection()
        with patch.object(benchmark, "log"):
            benchmark.time_query(con, 1, "SELECT 1;", False)

        self.assertEqual(con.statements, ["SELECT 1;"])

    def test_the_label_call_is_outside_the_timed_window(self):
        con = FakeConnection()
        # The timer starts after the label CALL, so only the two readings
        # around the query are used. A CALL inside the window would ask for a
        # third reading and this fake would run out of values.
        with patch.object(benchmark, "log"), patch.object(
            benchmark.time, "perf_counter", side_effect=[10.0, 10.5]
        ):
            elapsed, _ = benchmark.time_query(con, 1, "SELECT 1;", True)
        self.assertAlmostEqual(elapsed, 0.5)


if __name__ == "__main__":
    unittest.main()
