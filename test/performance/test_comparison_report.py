# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from comparison_report import comparison_table, write_comparison


def _benchmark_dir(root, runtimes, validation=None, benchmark="tpcds"):
    directory = Path(root)
    (directory / "csv").mkdir()
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "benchmark": benchmark,
                "scale_factor": None,
                "profile": "default",
                "engine": "both",
                "iterations": 2,
                "queries": ["q1", "q2", "q10"],
                "runtime_file": "csv/runtimes.csv",
            }
        )
    )
    (directory / "csv" / "runtimes.csv").write_text(
        "engine,query,iteration,runtime_s\n" + "".join(f"{r}\n" for r in runtimes)
    )
    if validation is not None:
        (directory / "validation.csv").write_text(
            "query,status\n" + "".join(f"{v}\n" for v in validation)
        )
    return directory


class ComparisonReportTests(unittest.TestCase):
    def test_first_last_speedup_and_validation(self):
        with tempfile.TemporaryDirectory() as root:
            directory = _benchmark_dir(
                root,
                [
                    "duckdb,q1,0,2.0",
                    "duckdb,q1,1,1.0",
                    "sirius,q1,0,4.0",
                    "sirius,q1,1,0.5",
                    "duckdb,q10,0,1.0",
                    "duckdb,q10,1,1.0",
                    "sirius,q10,0,nan",
                    "sirius,q10,1,nan",
                    "duckdb,TOTAL,1,2.0",
                    "sirius,TOTAL,1,0.5",
                ],
                ["Q1,success", "Q2,error", "Q10,validation"],
            )
            table = comparison_table(directory).splitlines()
            self.assertTrue(table[0].startswith("TPC-DS results"))
            rows = {line.split("|")[0].strip(): line for line in table if "|" in line}
            self.assertEqual(list(rows)[1:4], ["Q1", "Q2", "Q10"])
            self.assertIn("2.00x", rows["Q1"])
            self.assertIn("success", rows["Q1"])
            self.assertEqual(rows["Q2"].count("N/A"), 5)
            self.assertIn("validation", rows["Q10"])
            # Q10 failed on Sirius, so the totals cover Q1 alone.
            total = rows["TOTAL (1/3 queries)"]
            self.assertEqual(
                [c.strip() for c in total.split("|")[1:6]],
                ["2.00s", "1.00s", "4.00s", "0.50s", "2.00x"],
            )
            self.assertEqual(table[-1], "Validation: 1 error, 1 success, 1 validation")

    def test_gpu_only_run_without_validation(self):
        with tempfile.TemporaryDirectory() as root:
            directory = _benchmark_dir(
                root, ["sirius,q1,0,1.0", "sirius,TOTAL,0,1.0"], benchmark="tpch"
            )
            path = write_comparison(directory)
            text = Path(path).read_text()
            self.assertTrue(text.startswith("TPC-H results"))
            self.assertNotIn("Validation", text)
            q1 = next(line for line in text.splitlines() if line.startswith("Q1 "))
            self.assertEqual(q1.count("N/A"), 3)


if __name__ == "__main__":
    unittest.main()
