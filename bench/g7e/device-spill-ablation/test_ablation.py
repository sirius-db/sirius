# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for configuration isolation and the expensive-run gate."""
import importlib.util
import contextlib
import io
import json
from pathlib import Path
import unittest
import tempfile

import yaml

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("g7e_spill_ablation", HERE / "run.py")
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


class AblationTests(unittest.TestCase):
    def test_owned_scratch_preserves_existing_and_unexpected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "old.cucascade").write_text("preserve")
            with self.assertRaises(ValueError):
                study.claim_scratch(path, "run")
            (path / "old.cucascade").unlink()
            claim = study.claim_scratch(path, "run")
            (path / "batch_abcdef.cucascade").write_text("temporary")
            self.assertEqual(study.clear_scratch(claim)["files"], 1)
            (path / "unexpected.txt").write_text("preserve")
            with self.assertRaises(ValueError):
                study.clear_scratch(claim)
            self.assertTrue((path / "unexpected.txt").exists())

    def test_cache_off_trio_and_1800_second_bounds(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            study.main(
                [
                    "--source-dir",
                    "/none",
                    "--input",
                    "s3://unused/prefix",
                    "--references",
                    "/none",
                    "--output",
                    "/none",
                    "--cache-off-32gib-from",
                    "/old",
                    "--dry-run",
                ]
            )
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["cases"], study.cases()[:3])
        self.assertEqual(plan["query_timeout_s"], 1800)
        self.assertIs(plan["enable_external_file_cache"], False)
        rows = [dict(query=q, status="success", runtime_s=1.0) for q in range(1, 22)]
        rows.append(
            dict(
                query=22,
                status="failed",
                runtime_s=None,
                worker_record=dict(
                    timed_out=True,
                    last_event=dict(event="query_begin", phase="measurement"),
                ),
            )
        )
        result = study.totals(rows, "failed", query_timeout_s=1800)
        self.assertEqual(result["reported_sum_s"], ">1821.000000")
        self.assertIsNone(result["sum_s"])

    def test_cache_off_64gib_selects_only_three_requested_cases(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            study.main(
                [
                    "--source-dir",
                    "/none",
                    "--input",
                    "s3://unused/prefix",
                    "--references",
                    "/none",
                    "--output",
                    "/none",
                    "--cache-off-64gib-from",
                    "/old",
                    "--dry-run",
                ]
            )
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["cases"], study.cases()[3:6])
        self.assertEqual(plan["queries"], list(range(1, 23)))
        self.assertEqual(plan["execution_mode"], "64gib_cache_off_trio")
        self.assertEqual(plan["query_timeout_s"], 1800)
        self.assertIs(plan["enable_external_file_cache"], False)
        for text in plan["configs"].values():
            gpu = yaml.safe_load(text)["sirius"]["memory"]["gpu"]
            self.assertEqual(gpu["usage_limit_bytes"], 68719476736)
            self.assertNotIn("usage_limit_fraction", gpu)

    def test_cache_off_all_selects_only_baseline_fraction_cases(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            study.main(
                [
                    "--source-dir",
                    "/none",
                    "--input",
                    "s3://unused/prefix",
                    "--references",
                    "/none",
                    "--output",
                    "/none",
                    "--cache-off-all-from",
                    "/old",
                    "--dry-run",
                ]
            )
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["cases"], study.cases()[6:9])
        self.assertEqual(plan["queries"], list(range(1, 23)))
        self.assertEqual(plan["iterations"], 1)
        self.assertEqual(plan["execution_mode"], "all_cache_off_trio")
        self.assertEqual(plan["query_timeout_s"], 1800)
        self.assertIs(plan["enable_external_file_cache"], False)
        for text in plan["configs"].values():
            gpu = yaml.safe_load(text)["sirius"]["memory"]["gpu"]
            self.assertEqual(gpu["usage_limit_fraction"], 0.85)
            self.assertNotIn("usage_limit_bytes", gpu)

    def test_all_q9_continuation_skips_exactly_the_nine_prior_attempts(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            study.main(
                [
                    "--source-dir",
                    "/none",
                    "--input",
                    "s3://unused/prefix",
                    "--references",
                    "/none",
                    "--output",
                    "/none",
                    "--cache-off-all-from",
                    "/original",
                    "--continue-after-all-q9-from",
                    "/stopped-all",
                    "--dry-run",
                ]
            )
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["execution_mode"], "all_cache_off_after_q9")
        self.assertEqual(plan["requested_measurements"], 57)
        selected = plan["queries_by_case"]
        self.assertEqual(
            selected["gpu-all/no-proactive-no-compression"], list(range(10, 23))
        )
        for case in study.cases()[7:9]:
            self.assertEqual(selected[case["name"]], list(range(1, 23)))
        with self.assertRaises(ValueError):
            study.query_selection(study.cases()[:3], True)

    def test_terminal_query_oom_requires_engine_error_and_protocol_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            (w / "source-config.yaml").write_text("sirius: {}")
            telemetry = dict(enable_quent=True, output_directory=str(w / "quent"))
            effective = dict(sirius=dict(telemetry=telemetry))
            (w / "effective-config.yaml").write_text(yaml.safe_dump(effective))
            (w / "benchmark/test").mkdir(parents=True)
            (w / "benchmark/test/config.yml").write_text(yaml.safe_dump(effective))
            events = [
                dict(event="duckdb_cache_policy", enable_external_file_cache=False),
                dict(event="query_begin", query=9, gpu=True),
            ]

            def save_events():
                (w / "events.jsonl").write_text("\n".join(map(json.dumps, events)))

            save_events()
            record = dict(
                directory=str(w),
                exit_code=1,
                timed_out=False,
                query_timeout_s=1800,
                selected=[9],
                last_event=dict(event="query_error", phase="measurement", query=9),
                kernel_tls=dict(correct=True),
                source_config_sha256=study.sha(w / "source-config.yaml"),
                environment=dict(SIRIUS_PRE_SQL="SET enable_duckdb_fallback = false;"),
            )
            fatal = "Underlying GPU error: GPU pipeline task exceeded maximum retry limit (100): OOM at operator GPU_SCAN"
            (w / "stdout.log").write_text(fatal)
            self.assertTrue(study.query_oom_evidence(record, w))
            record["timed_out"] = True
            self.assertFalse(study.query_oom_evidence(record, w))
            record["timed_out"] = False
            events[0]["enable_external_file_cache"] = True
            save_events()
            self.assertFalse(study.query_oom_evidence(record, w))
            events[0]["enable_external_file_cache"] = False
            save_events()
            (w / "stdout.log").write_text("transient OOM retry 1/100")
            self.assertFalse(study.query_oom_evidence(record, w))
            (w / "stdout.log").write_text(fatal)
            record["last_event"]["phase"] = "setup"
            self.assertFalse(study.query_oom_evidence(record, w))

    def test_engine_oom_has_no_completed_or_timeout_bound_total(self):
        rows = [
            dict(query=q, status="success", runtime_s=1.0)
            for q in range(1, 23)
            if q != 9
        ]
        rows.append(dict(query=9, status="failed", runtime_s=None, query_oom=True))
        total = study.totals(rows, "failed", query_timeout_s=1800)
        self.assertEqual(total["reported_sum_s"], "OOM")
        self.assertEqual(total["oom_queries"], [9])
        self.assertEqual(total["timeout_queries"], [])
        self.assertEqual(total["available_sum_s"], 21.0)
        self.assertIsNone(total["sum_s"])
        self.assertIsNone(total["requested_lower_bound_s"])
        rows[-1]["query_oom"] = False
        self.assertIsNone(study.totals(rows, "failed")["reported_sum_s"])

    def test_proactive_pair_selects_only_the_two_32gib_cases(self):
        planned, selected = study.scope(False, proactive_pair=True)
        self.assertEqual(planned, study.cases()[1:3])
        self.assertEqual(selected, list(range(1, 23)))
        self.assertEqual([c["spill_compression"] for c in planned], [False, True])
        started = []
        self.assertFalse(
            study.run_matrix(
                planned,
                lambda c: started.append(c["name"]) or False,
                lambda *_: None,
                continue_after_failure=True,
            )
        )
        self.assertEqual(started, [c["name"] for c in planned])

    def test_query_timeout_total_is_a_bound_and_never_a_completed_time(self):
        timeout = dict(
            query=9,
            status="failed",
            runtime_s=None,
            worker_record=dict(
                timed_out=True,
                last_event=dict(event="query_begin", phase="measurement"),
            ),
        )
        rows = [
            dict(query=q, status="success", runtime_s=1.0)
            for q in range(1, 23)
            if q != 9
        ] + [timeout]
        result = study.totals(rows, "failed")
        self.assertEqual(result["timeout_queries"], [9])
        self.assertEqual(result["requested_lower_bound_s"], 621.0)
        self.assertEqual(result["reported_sum_s"], ">621.000000")
        self.assertIsNone(result["sum_s"])
        self.assertFalse(result["cpu_validated"])
        for event in ["worker_start", "query_end", "worker_complete"]:
            timeout["worker_record"]["last_event"]["event"] = event
            self.assertFalse(study.query_timed_out(timeout))
            self.assertIsNone(study.totals(rows, "failed")["requested_lower_bound_s"])

    def test_continuation_cannot_run_other_queries_or_cases(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(
                study.main(
                    [
                        "--source-dir",
                        "/missing-engine",
                        "--input",
                        "s3://unused/input",
                        "--references",
                        "/missing-refs",
                        "--output",
                        "/missing-output",
                        "--continue-q10-q22-from",
                        "/missing-old-output",
                        "--dry-run",
                    ]
                ),
                0,
            )
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["queries"], list(range(10, 23)))
        self.assertEqual(plan["cases"], study.cases()[:1])
        self.assertEqual(plan["execution_mode"], "q10_q22_continuation")

    def test_continuation_sum_is_never_a_full_suite_total(self):
        selected = list(range(10, 23))
        rows = [dict(status="success", runtime_s=1.0)] * 13
        result = study.totals(rows, "running", selected)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["requested_sum_s"], 13.0)
        self.assertIsNone(result["sum_s"])
        result = study.totals(
            rows[:12] + [dict(status="failed", runtime_s=None)], "failed", selected
        )
        self.assertEqual(result["available_sum_s"], 12.0)
        self.assertIsNone(result["requested_sum_s"])

    def test_only_the_three_requested_controls_change(self):
        baseline = yaml.safe_load(study.BASE.read_text())
        for case in study.cases():
            with self.subTest(case=case["name"]):
                config = yaml.safe_load(study.config_text(case))
                gpu = config["sirius"]["memory"]["gpu"]
                if case["budget_gib"] == "all":
                    self.assertEqual(gpu["usage_limit_fraction"], 0.85)
                    self.assertNotIn("usage_limit_bytes", gpu)
                else:
                    self.assertEqual(
                        gpu.pop("usage_limit_bytes"), case["budget_gib"] * 1024**3
                    )
                    self.assertNotIn("usage_limit_fraction", gpu)
                    gpu["usage_limit_fraction"] = 0.85
                monitor = config["sirius"]["executor"]["downgrade"].pop(
                    "monitor_period"
                )
                self.assertEqual(monitor, "10ms" if case["proactive"] else "0ms")
                self.assertEqual(
                    config["sirius"]["compression"]["enable_spill_compression"],
                    case["spill_compression"],
                )
                config["sirius"]["compression"]["enable_spill_compression"] = True
                self.assertEqual(config, baseline)

    def test_failed_gate_starts_no_other_case(self):
        started = []
        finished = []

        def execute(case):
            started.append(case)
            return False

        self.assertFalse(
            study.run_matrix(
                study.cases(), execute, lambda i, s: finished.append((i, s))
            )
        )
        self.assertEqual(len(started), 1)
        self.assertEqual(started[0]["budget_gib"], 32)
        self.assertFalse(started[0]["proactive"])
        self.assertFalse(started[0]["spill_compression"])
        self.assertEqual(finished, [(0, "failed")])

    def test_later_failure_also_stops_the_matrix(self):
        started = []

        def execute(case):
            started.append(case)
            return len(started) < 4

        self.assertFalse(study.run_matrix(study.cases(), execute, lambda *_: None))
        self.assertEqual(len(started), 4)

    def test_all_nine_cases_run_once_in_order_when_successful(self):
        started = []
        self.assertTrue(
            study.run_matrix(
                study.cases(),
                lambda c: started.append(c["name"]) or True,
                lambda *_: None,
            )
        )
        self.assertEqual(len(started), len(set(started)))
        self.assertEqual(len(started), 9)
        self.assertEqual(
            [c["budget_gib"] for c in study.cases()],
            [32, 32, 32, 64, 64, 64, "all", "all", "all"],
        )

    def test_incomplete_case_has_no_full_suite_sum(self):
        rows = [dict(status="success", runtime_s=1.0)] * 21
        rows.append(dict(status="failed", runtime_s=2.0))
        result = study.totals(rows, "failed")
        self.assertEqual(result["successful_queries"], 21)
        self.assertEqual(result["available_sum_s"], 21.0)
        self.assertIsNone(result["sum_s"])
        self.assertFalse(result["cpu_validated"])
        result = study.totals([dict(status="success", runtime_s=1.0)] * 22, "running")
        self.assertEqual(result["sum_s"], 22.0)
        self.assertTrue(result["cpu_validated"])


if __name__ == "__main__":
    unittest.main()
