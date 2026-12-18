# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Exercise the campaign driver with a small real DuckDB workload."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import run_window_skew as skew


class WindowSkewTest(unittest.TestCase):
    @unittest.skipUnless((skew.bench.BUILD / "duckdb").exists(), "requires DuckDB CLI")
    def test_hot_destination(self):
        width, rows = 64, 64 * 32
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "screen"
            subprocess.run(
                [
                    sys.executable,
                    skew.__file__,
                    "screen",
                    str(output),
                    "--engine",
                    "cpu",
                    "--case",
                    "uniform",
                    "--case",
                    "hot",
                    "--case",
                    "hot-prefix",
                    "--width",
                    str(width),
                    "--iterations",
                    "1",
                    "--warmups",
                    "0",
                ],
                check=True,
            )
            with (output / "summary.csv").open() as stream:
                samples = list(csv.DictReader(stream))
            # Each of the N-L hits includes the same L values across the gap.
            values = [1 + (17 * i + 3) % 97 for i in range(rows)]
            expected = {
                "uniform": sum((i - width + 1) * values[i] for i in range(width, rows)),
                "hot": (rows - width) * sum(values[-width:]),
                "hot-prefix": (rows - width) * sum(values[:width]),
            }
            self.assertEqual(
                {(s["scenario"], s["partition"]): int(s["checksum"]) for s in samples},
                {
                    (case, key): value
                    for case, value in expected.items()
                    for key in ("absent", "integer")
                },
            )
            self.assertFalse(list(output.rglob("*.parquet")))

    def test_measured_pipeline_medians(self):
        rows = []
        for iteration, span in [("warmup1", 100), ("iter1", 5), ("iter2", 3)]:
            for pipeline in ("WINDOW(9)", "WINDOW_ENDPOINT_REPLY(8)"):
                rows.append(
                    dict(
                        label="range_synth_absent_" + iteration,
                        pipeline=pipeline,
                        span_ms=span,
                        output_bytes=12,
                        spill_bytes=3,
                        reload_bytes=2,
                    )
                )
        result = dict(zip(skew.METRICS, skew.pipeline_medians(rows, "absent", 2)))
        self.assertEqual(result["reply_ms"], 4)
        self.assertEqual(result["spill_bytes"], 6)
        self.assertEqual(result["route_bytes"], "")
        with self.assertRaises(RuntimeError):
            list(skew.pipeline_medians(rows, "absent", 3))
