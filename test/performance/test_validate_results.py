# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import performance_test as benchmark


def _write(root, engine, query, name, text):
    path = Path(root) / engine / query / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class ValidateTests(unittest.TestCase):
    def _validate(self, root, queries):
        with redirect_stdout(StringIO()):
            return benchmark.validate(
                str(Path(root) / "sirius"), str(Path(root) / "duckdb"), queries
            )

    def test_matching_results_pass(self):
        with tempfile.TemporaryDirectory() as root:
            for engine in ("duckdb", "sirius"):
                _write(root, engine, "q1", "result.txt", "(1,)\n")
            self.assertEqual(self._validate(root, [1])[1]["status"], "success")

    def test_a_failed_iteration_is_an_error_despite_an_earlier_result(self):
        with tempfile.TemporaryDirectory() as root:
            for engine in ("duckdb", "sirius"):
                _write(root, engine, "q1", "result.txt", "(1,)\n")
                _write(root, engine, "q2", "result.txt", "(2,)\n")
            _write(
                root, "sirius", "q1", "error.txt", "iter1 query: RuntimeError: boom\n"
            )
            _write(
                root, "duckdb", "q2", "error.txt", "iter0 query: RuntimeError: boom\n"
            )
            results = self._validate(root, [1, 2])
            self.assertEqual(results[1]["status"], "error")
            self.assertIn("sirius", results[1]["detail"])
            self.assertEqual(results[2]["status"], "error")
            self.assertIn("duckdb", results[2]["detail"])


if __name__ == "__main__":
    unittest.main()
