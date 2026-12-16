# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the saved SF10k matrix and the retry protocol."""

import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import yaml

import run_13470d33 as study


class MatrixTests(unittest.TestCase):
    def test_plans_and_exact_settings(self):
        root = study.ab.HERE
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "new"
            command = [
                "bash",
                str(root / "run_sf10k.sh"),
                "--study-13470d33",
                "--source-dir",
                "/unused",
                "--input",
                "s3://unused/data",
                "--references",
                "/unused",
                "--output",
                str(output),
                "--dry-run",
            ]
            plan = json.loads(subprocess.check_output(command))
            self.assertFalse(output.exists())
            self.assertEqual(plan["cases"], list(study.CASES))
            self.assertEqual(plan["query_timeout_s"], 1800)
            self.assertIn("enable_external_file_cache = false", plan["session_sql"])
            self.assertEqual(len(plan["steps_per_case"]), 44)
            retry = json.loads(
                subprocess.check_output(command + ["--retry-q9-from", "/unused"])
            )
            self.assertEqual(retry["cases"], ["96-off-off"])
            self.assertEqual(retry["steps_per_case"], plan["steps_per_case"][8:])
        baseline = None
        for case, path in plan["configs"].items():
            budget, proactive, compression = case.split("-")
            cfg = yaml.safe_load(Path(path).read_text())["sirius"]
            gpu = cfg["memory"]["gpu"]
            if budget == "96":
                self.assertEqual(gpu.pop("usage_limit_fraction"), 0.95)
            else:
                self.assertEqual(gpu.pop("usage_limit_bytes"), int(budget) * 2**30)
            self.assertEqual(
                cfg["executor"]["downgrade"].pop("monitor_period"),
                "10ms" if proactive == "on" else "0ms",
            )
            self.assertEqual(
                cfg["compression"].pop("enable_spill_compression"), compression == "on"
            )
            baseline = baseline or cfg
            self.assertEqual(baseline, cfg)

    def test_replay_saved_measurements(self):
        # Drive the case scheduler with recorded outcomes. A skipped slot must
        # never reach the worker, and all reported sums are regenerated.
        with (study.STUDY / "ablation.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 18)
        self.assertEqual(sum(int(r["Validated"]) for r in rows), 311)
        results = {}
        for case in study.CASES:
            selected = [
                r
                for r in rows
                if "-".join(
                    [
                        r["GPU budget"][:2],
                        r["Proactive"].lower(),
                        r["Compression"].lower(),
                    ]
                )
                == case
            ]

            def execute(i, q):
                value = selected[i - 1][f"Q{q}"]
                self.assertNotEqual(value, "Skipped")
                return value

            study.run_case(results.setdefault(case, {}), study.STEPS, execute)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            study.write_report(folder, results, True)
            self.assertEqual(
                (folder / "ablation.csv").read_bytes(),
                (study.STUDY / "ablation.csv").read_bytes(),
            )

    def test_retry_preserves_original_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            identity = {"instance": "same"}
            study.ab.save(out / "identity.json", identity)
            first = {f"1/{q}": "1.000000" for q in range(1, 9)}
            first["1/9"] = "OOM"
            study.ab.save(out / "results.json", {study.RETRY: first})
            study.ab.save(
                out / "finished.json",
                dict(verified=True, results_sha256=study.ab.sha(out / "results.json")),
            )
            with self.assertRaises(ValueError):
                study.resume(out, {"instance": "changed"})
            values = study.resume(out, identity)[study.RETRY]
            self.assertEqual(len(values), 8)
            self.assertEqual(
                json.loads((out / "results.json").read_text())[study.RETRY], first
            )
            study.run_case(
                values,
                study.STEPS[8:],
                lambda i, q: "OOM" if i == 2 else ">1800" if q == 9 else "1.000000",
            )
            self.assertEqual(values["1/22"], "1.000000")
            self.assertNotIn("2/2", values)
            self.assertEqual(
                study.report_row(
                    study.RETRY, 1, [values[f"1/{q}"] for q in range(1, 23)]
                )[8],
                ">1821.000000",
            )
