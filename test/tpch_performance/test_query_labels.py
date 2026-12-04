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

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import duckdb
import performance_test


class RecordingConnection:
    def __init__(self):
        self.statements = []

    def execute(self, sql):
        self.statements.append(sql)
        result = Mock()
        result.fetchall.return_value = [(1,)]
        return result

    def close(self):
        pass


class TestQueryTelemetryLabels(unittest.TestCase):
    def test_label_format_matches_telemetry_helper(self):
        self.assertEqual(performance_test.query_telemetry_label(1, 0), "tpch_q1_iter1")
        self.assertEqual(
            performance_test.query_telemetry_label(11, 1, "tpch"), "tpch_q11_iter2"
        )
        self.assertEqual(
            performance_test.query_telemetry_label("join1", 0, "scale_bench"),
            "scale_bench_join1_iter1",
        )

    def test_label_is_sql_escaped(self):
        performance_test.set_query_label(RecordingConnection(), "o'reilly")
        # The call is exercised through time_query below; assert the literal helper.
        self.assertEqual(performance_test._sql_literal("o'reilly"), "'o''reilly'")

    def test_time_query_sets_gpu_label_before_the_timer(self):
        con = RecordingConnection()
        events = []

        def fake_counter():
            events.append(list(con.statements))
            return float(len(events))

        with patch("performance_test.time.perf_counter", side_effect=fake_counter):
            elapsed, rows = performance_test.time_query(
                con, 6, "SELECT 42", True, iteration=2, benchmark="tpch"
            )

        self.assertEqual(elapsed, 1.0)
        self.assertEqual(rows, [(1,)])
        self.assertEqual(
            con.statements,
            [
                "SET gpu_execution = true;",
                "CALL sirius_set_query_label('tpch_q6_iter3')",
                "SELECT 42",
            ],
        )
        # The first clock sample (timer start) must already include the label CALL.
        self.assertIn("CALL sirius_set_query_label('tpch_q6_iter3')", events[0])
        # The query itself must not have run before the timer starts.
        self.assertNotIn("SELECT 42", events[0])
        self.assertIn("SELECT 42", events[1])

    def test_time_query_does_not_label_cpu_runs(self):
        con = RecordingConnection()
        performance_test.time_query(con, 1, "SELECT 1", False)
        self.assertEqual(con.statements, ["SELECT 1"])

    def test_time_query_passes_a_label_into_each_graph_step(self):
        class Workload:
            query_metadata = {}

            def __init__(self):
                self.received = None

            def run_graph(self, con, name, use_gpu, query_label=None, label_timer=None):
                self.received = (name, use_gpu, query_label)
                label_timer.set(con, query_label + "_pr_sample")
                con.execute("SELECT 1")
                label_timer.set(con, query_label + "_pr_rank")
                con.execute("SELECT 2")
                return "SELECT * FROM pr_rank"

            def result_sql(self, name, result_format, source_sql):
                return source_sql

        con = RecordingConnection()
        workload = Workload()
        performance_test.time_query(
            con,
            "pagerank",
            "unused",
            True,
            workload=workload,
            iteration=0,
            benchmark="scale_bench",
        )
        self.assertEqual(
            workload.received, ("pagerank", True, "scale_bench_pagerank_iter1")
        )
        self.assertEqual(
            con.statements,
            [
                "SET gpu_execution = true;",
                "SET enable_duckdb_fallback = false",
                "CALL sirius_set_query_label('scale_bench_pagerank_iter1_pr_sample')",
                "SELECT 1",
                "CALL sirius_set_query_label('scale_bench_pagerank_iter1_pr_rank')",
                "SELECT 2",
                "CALL sirius_set_query_label('scale_bench_pagerank_iter1_result')",
                "SELECT * FROM pr_rank",
            ],
        )
        # A one-shot label must not be set before run_graph; that would be
        # consumed by the first step and leave later steps unnamed.
        self.assertNotIn(
            "CALL sirius_set_query_label('scale_bench_pagerank_iter1')",
            con.statements,
        )

    def test_graph_runtime_leaves_out_the_label_calls(self):
        class Workload:
            query_metadata = {}

            def run_graph(self, con, name, use_gpu, query_label=None, label_timer=None):
                label_timer.set(con, query_label + "_step")
                return "SELECT * FROM t"

            def result_sql(self, name, result_format, source_sql):
                return source_sql

        con = RecordingConnection()
        # Clock samples, in order: timer start, label CALL start and end,
        # result label CALL start and end, timer stop. Each CALL takes 2s of
        # the 10s the whole window lasts.
        clock = iter([0.0, 1.0, 3.0, 4.0, 6.0, 10.0])
        with patch(
            "performance_test.time.perf_counter", side_effect=lambda: next(clock)
        ):
            elapsed, _ = performance_test.time_query(
                con, "bfs", "unused", True, workload=Workload(), benchmark="scale_bench"
            )
        self.assertEqual(elapsed, 6.0)

    def test_precmd_regular_script_labels_outside_timed_interval(self):
        with tempfile.TemporaryDirectory() as qdir:
            path = performance_test._build_precmd_temp_sql(
                1, "SELECT 42", "unused.duckdb", 2, "none", qdir, "gdb", "duckdb"
            )
            script = Path(path).read_text()
        self.assertIn("CALL sirius_set_query_label('tpch_q1_iter1');", script)
        self.assertIn("CALL sirius_set_query_label('tpch_q1_iter2');", script)
        for i in (1, 2):
            start = script.index(f"'label_start_{i}'")
            call = script.index(f"CALL sirius_set_query_label('tpch_q1_iter{i}');")
            end = script.index(f"'label_end_{i}'")
            query = script.index("SELECT 42;", start)
            iter_mark = script.index(f"'iter_{i}'", end)
            self.assertLess(start, call)
            self.assertLess(call, end)
            self.assertLess(end, query)
            self.assertLess(query, iter_mark)

    def test_timings_export_subtracts_label_call_duration(self):
        with tempfile.TemporaryDirectory() as qdir, duckdb.connect() as con:
            timing_path = str(Path(qdir) / "timings.csv")
            con.execute(
                "CREATE TEMP TABLE _timings (seq INTEGER, step VARCHAR, ts TIMESTAMP)"
            )
            # views: 1s from start; label CALL: 0.25s; query 1: 2s (plus setup 3s
            # between views and the label); query 2: 4s after a 0.5s label CALL.
            con.execute("""
                INSERT INTO _timings VALUES
                    (0, 'start',        TIMESTAMP '2026-01-01 00:00:00.000'),
                    (1, 'views',        TIMESTAMP '2026-01-01 00:00:01.000'),
                    (2, 'label_start_1',TIMESTAMP '2026-01-01 00:00:04.000'),
                    (3, 'label_end_1',  TIMESTAMP '2026-01-01 00:00:04.250'),
                    (4, 'iter_1',       TIMESTAMP '2026-01-01 00:00:06.250'),
                    (5, 'label_start_2',TIMESTAMP '2026-01-01 00:00:06.250'),
                    (6, 'label_end_2',  TIMESTAMP '2026-01-01 00:00:06.750'),
                    (7, 'iter_2',       TIMESTAMP '2026-01-01 00:00:10.750')
                """)
            con.execute(performance_test._timings_copy_sql(timing_path))
            rows = con.execute(
                "SELECT step, runtime_s FROM read_csv_auto(?)", [timing_path]
            ).fetchall()
        self.assertEqual([row[0] for row in rows], ["views", "iter_1", "iter_2"])
        # views stays 1s; iter_1 keeps the 3s setup but drops the 0.25s CALL;
        # iter_2 is just the 4s query.
        self.assertAlmostEqual(rows[0][1], 1.0)
        self.assertAlmostEqual(rows[1][1], 5.0)
        self.assertAlmostEqual(rows[2][1], 4.0)

    def test_timings_export_keeps_parquet_iter_start_windows(self):
        with tempfile.TemporaryDirectory() as qdir, duckdb.connect() as con:
            timing_path = str(Path(qdir) / "timings.csv")
            con.execute(
                "CREATE TEMP TABLE _timings (seq INTEGER, step VARCHAR, ts TIMESTAMP)"
            )
            # Setup between views and iter_start must not land in iter_1.
            con.execute("""
                INSERT INTO _timings VALUES
                    (0, 'start',        TIMESTAMP '2026-01-01 00:00:00.000'),
                    (1, 'views',        TIMESTAMP '2026-01-01 00:00:01.000'),
                    (2, 'iter_start_1', TIMESTAMP '2026-01-01 00:00:04.000'),
                    (3, 'iter_1',       TIMESTAMP '2026-01-01 00:00:06.000'),
                    (4, 'iter_start_2', TIMESTAMP '2026-01-01 00:00:06.000'),
                    (5, 'iter_2',       TIMESTAMP '2026-01-01 00:00:10.000')
                """)
            con.execute(performance_test._timings_copy_sql(timing_path))
            rows = con.execute(
                "SELECT step, runtime_s FROM read_csv_auto(?)", [timing_path]
            ).fetchall()
        self.assertEqual([row[0] for row in rows], ["views", "iter_1", "iter_2"])
        self.assertAlmostEqual(rows[0][1], 1.0)
        self.assertAlmostEqual(rows[1][1], 2.0)
        self.assertAlmostEqual(rows[2][1], 4.0)

    def test_s3_profiler_child_labels_before_the_timer(self):
        con = RecordingConnection()
        events = []

        def fake_counter():
            events.append(list(con.statements))
            return float(len(events))

        with tempfile.TemporaryDirectory() as qdir, patch.object(
            performance_test, "S3Input", return_value=Mock()
        ), patch.object(performance_test, "open_connection", return_value=con), patch(
            "performance_test.time.perf_counter", side_effect=fake_counter
        ):
            performance_test._run_nsys_s3_child(
                "s3://bucket/tpch", 1, 1, "none", qdir, "SELECT 42"
            )

        self.assertIn("CALL sirius_set_query_label('tpch_q1_iter1')", events[0])
        self.assertNotIn("SELECT 42", events[0])
        self.assertIn("SELECT 42", con.statements)


if __name__ == "__main__":
    unittest.main()
