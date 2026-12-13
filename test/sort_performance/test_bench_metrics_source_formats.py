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

"""Drift guard for the harness: reads from the C++ sources the format strings of the log lines
the harness parses and fails when a tag, a counter or the wording a parser relies on no longer
matches what the harness expects.

Run: pixi run python -B test/sort_performance/test_bench_metrics_source_formats.py
"""

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_metrics  # noqa: E402
import sort_merge_bench  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _concatenated_literal(source: str, start: int) -> str:
    """Joins the adjacent C++ string literals that begin at or after `start`."""
    literals = re.compile(r'\s*"((?:[^"\\]|\\.)*)"')
    pos = source.index('"', start)
    parts = []
    while True:
        match = literals.match(source, pos)
        if match is None:
            break
        parts.append(match.group(1))
        pos = match.end()
    return "".join(parts)


def _read(relative: str) -> str:
    return (REPO / relative).read_text()


def _format_string(relative: str, prefix: str) -> str:
    """The C++ format string in `relative` that starts with `prefix`, adjacent literals joined."""
    source = _read(relative)
    return _concatenated_literal(source, source.index('"' + prefix))


def _fill(fmt: str, values) -> str:
    """Puts `values`, in order, in the replacement fields of a std::format string."""
    remaining = iter(values)
    return re.sub(r"\{[^}]*\}", lambda _: str(next(remaining)), fmt)


class MergeSortStatsFormatTest(unittest.TestCase):
    def setUp(self):
        source = _read("src/op/merge/merge_sort_stats_log.cpp")
        self.fmt = _concatenated_literal(source, source.index("std::format("))
        header = _read("src/op/merge/merge_sort_stats_log.hpp")
        self.tag = re.search(r'kMergeSortStatsTag\s*=\s*"([^"]*)"', header).group(1)

    def test_tag_matches_cpp(self):
        self.assertEqual(self.tag, bench_metrics.MERGE_SORT_STATS_TAG)

    def test_harness_columns_are_the_cpp_counters(self):
        # MERGE_STATS_KEYS fixes the CSV column order and the markdown columns: a counter renamed
        # in C++ would otherwise leave an empty column.
        keys = re.findall(r"([A-Za-z_]+)=\{\}", self.fmt)
        self.assertEqual(keys[1:], sort_merge_bench.MERGE_STATS_KEYS)


class DowngradeMonitorFormatTest(unittest.TestCase):
    def test_parser_reads_the_cpp_line(self):
        fmt = _format_string(
            "src/downgrade/downgrade_executor.cpp",
            "[downgrade][monitor] [{}] request done:",
        )
        self.assertTrue(fmt.startswith(bench_metrics.DOWNGRADE_MONITOR_TAG))
        # Source space, batches, bytes, milliseconds, MB/s, satisfied, then batches and bytes
        # moved to the host tier and to disk.
        line = _fill(
            fmt, ["GPU:0", 3, 3000000, "12.50", "228.9", "true", 2, 2000000, 1, 1000000]
        )
        self.assertEqual(
            bench_metrics.parse_downgrade_totals(line + "\n"),
            bench_metrics.DowngradeTotals(
                requests=1,
                batches=3,
                bytes=3000000,
                to_host_batches=2,
                to_host_bytes=2000000,
                to_disk_batches=1,
                to_disk_bytes=1000000,
            ),
        )


class OomRetryFormatTest(unittest.TestCase):
    # The reasons gpu_pipeline_task.cpp gives a reschedule after running out of GPU memory.
    OOM_REASONS = (
        "OOM at operator ",
        "OOM while preparing batches for processing: ",
        "OOM restoring a deferral at the sink",
    )

    def setUp(self):
        self.fmt = _format_string(
            "src/pipeline/gpu_pipeline_executor.cpp",
            "GPU Pipeline Executor: reschedule (retry {}/{})",
        )

    def _line(self, reason: str) -> str:
        # Retry, retry limit, task, original task, operator index, reason.
        return _fill(self.fmt, [1, 100, 42, 42, 2, reason]) + "\n"

    def test_tag_matches_cpp(self):
        self.assertTrue(self.fmt.startswith(bench_metrics.OOM_RETRY_TAG))

    def test_oom_reasons_are_counted(self):
        source = _read("src/pipeline/gpu_pipeline_task.cpp")
        for reason in self.OOM_REASONS:
            with self.subTest(reason=reason):
                self.assertIn('"' + reason, source)
                self.assertEqual(bench_metrics.count_oom_retries(self._line(reason)), 1)

    def test_launch_error_is_not_counted(self):
        fmt = _format_string(
            "src/pipeline/gpu_pipeline_task.cpp", "CUDA launch error [{}] {} at"
        )
        reason = _fill(
            fmt, [701, "too many resources requested for launch", "ORDER_BY", 1]
        )
        self.assertEqual(bench_metrics.count_oom_retries(self._line(reason)), 0)


class DiscardSinkFormatTest(unittest.TestCase):
    def test_parser_reads_the_cpp_line(self):
        fmt = _format_string(
            "src/op/sirius_physical_discard_sink.cpp", "[discard_sink] "
        )
        self.assertTrue(fmt.startswith(bench_metrics.DISCARD_SINK_TAG))
        # The keys scan_run_log reads from the line.
        expected = {
            "rows": 10,
            "bytes": 80,
            "order_violations": 0,
            "order_checked": 1,
            "ranges_checked": 2,
        }
        self.assertEqual(re.findall(r"([A-Za-z_]+)=\{\}", fmt), list(expected))
        self.assertEqual(
            bench_metrics.parse_discard_sink(_fill(fmt, expected.values()) + "\n"),
            expected,
        )


if __name__ == "__main__":
    unittest.main()
