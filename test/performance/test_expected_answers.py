# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

import expected_answers


class ManifestTest(unittest.TestCase):
    def test_a_written_manifest_reads_back(self):
        with tempfile.TemporaryDirectory() as ref:
            expected_answers.write_manifest(ref, {"sf": 1}, ["power"])
            self.assertEqual(
                expected_answers.read_manifest(ref),
                {"fingerprint": {"sf": 1}, "labels": ["power"]},
            )
            self.assertFalse(os.path.exists(os.path.join(ref, "manifest.json.tmp")))

    def test_an_unreadable_manifest_stops_the_run(self):
        with tempfile.TemporaryDirectory() as ref:
            Path(ref, "manifest.json").write_text(json.dumps({"labels": []}))
            with self.assertRaises(SystemExit) as stop:
                expected_answers.read_manifest(ref)
            self.assertIn("--reference: unreadable", str(stop.exception))

    def test_mismatch_names_the_keys_that_differ(self):
        self.assertEqual(
            expected_answers.mismatch(
                {"sf": 1, "input": 2}, {"sf": 1, "input": 3, "x": 0}
            ),
            ["input", "x"],
        )
        self.assertEqual(expected_answers.mismatch({"sf": 1}, {"sf": 1}), [])

    def test_a_file_keeps_its_size_and_mtime_identity(self):
        # References saved before this module carry this form for a database file.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "db")
            path.write_bytes(b"abc")
            st = path.stat()
            self.assertEqual(
                expected_answers.path_identity(path),
                {"size": 3, "mtime_ns": st.st_mtime_ns},
            )

    def test_a_folder_identity_changes_when_a_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a").write_bytes(b"abc")
            before = expected_answers.path_identity(tmp)
            self.assertEqual((before["files"], before["size"]), (1, 3))
            Path(tmp, "a").write_bytes(b"abcd")
            self.assertNotEqual(expected_answers.path_identity(tmp), before)


@unittest.skipUnless(importlib.util.find_spec("duckdb"), "needs duckdb")
class CompareParquetTest(unittest.TestCase):
    def setUp(self):
        import duckdb

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.con = duckdb.connect()

    def parquet(self, name, rows, columns="k, v, s"):
        path = self.dir / name
        self.con.execute(
            f"COPY (SELECT * FROM (VALUES {rows}) t({columns})) TO '{path}'"
        )
        return path

    def compare(self, got, expected, **kw):
        return expected_answers.compare_parquet(self.con, got, expected, **kw)

    def test_rows_in_another_order_and_other_names_match(self):
        want = self.parquet("e.parquet", "(1, 2.5, 'a'), (2, 4.0, 'b')")
        got = self.parquet("g.parquet", "(2, 4.0, 'b'), (1, 2.5, 'a')", "x, y, z")
        self.assertIsNone(self.compare(got, want))

    def test_floats_match_within_the_relative_tolerance_only(self):
        # A literal such as 1000000.0 is a DECIMAL in DuckDB.
        want = self.parquet("e.parquet", "(1, 1000000.0::DOUBLE, 'a')")
        close = self.parquet("c.parquet", "(1, 1000000.0001::DOUBLE, 'a')")
        far = self.parquet("f.parquet", "(1, 1000002.0::DOUBLE, 'a')")
        self.assertIsNone(self.compare(close, want))
        self.assertEqual(
            self.compare(far, want), "1 of 1 rows differ, the first at sorted row 1"
        )

    def test_decimals_match_exactly_at_any_scale(self):
        want = self.parquet("e.parquet", "(1, 1000000.00::DECIMAL(18,2), 'a')")
        wider = self.parquet("w.parquet", "(1, 1000000.0000::DECIMAL(38,4), 'a')")
        cent = self.parquet("c.parquet", "(1, 1000000.01::DECIMAL(18,2), 'a')")
        self.assertIsNone(self.compare(wider, want))
        self.assertEqual(
            self.compare(cent, want), "1 of 1 rows differ, the first at sorted row 1"
        )

    def test_a_decimal_against_a_float_keeps_the_tolerance(self):
        want = self.parquet("e.parquet", "(1, 1000000.00::DECIMAL(18,2), 'a')")
        close = self.parquet("c.parquet", "(1, 1000000.0001::DOUBLE, 'a')")
        self.assertIsNone(self.compare(close, want))

    def test_infinity_and_nan_match_only_themselves(self):
        values = ("'inf'::DOUBLE", "'-inf'::DOUBLE", "'nan'::DOUBLE", "1.0::DOUBLE")
        files = {
            v: self.parquet(f"{n}.parquet", f"(1, {v}, 'a')")
            for n, v in enumerate(values)
        }
        for got in values:
            for want in values:
                result = self.compare(files[got], files[want])
                if got == want:
                    self.assertIsNone(result, f"{got} against {want}")
                else:
                    self.assertIsNotNone(result, f"{got} against {want}")

    def test_a_different_exact_value_or_row_count_differs(self):
        want = self.parquet("e.parquet", "(1, 2.5, 'a'), (2, 4.0, 'b')")
        other = self.parquet("o.parquet", "(1, 2.5, 'a'), (3, 4.0, 'b')")
        short = self.parquet("s.parquet", "(1, 2.5, 'a')")
        self.assertEqual(
            self.compare(other, want), "1 of 2 rows differ, the first at sorted row 2"
        )
        self.assertEqual(self.compare(short, want), "1 rows, expected 2")

    def test_rows_tied_with_the_last_one_are_compared_on_the_sort_keys_only(self):
        ties = [("v", "DESC"), ("s", "ASC")]
        want = self.parquet(
            "e.parquet", "(7, 600000.0, 'a'), (15723769511, 503732.3318, 'x')"
        )
        tie = self.parquet(
            "t.parquet", "(7, 600000.0, 'a'), (32903638691, 503732.3318, 'x')"
        )
        self.assertIsNotNone(self.compare(tie, want))
        self.assertIsNone(self.compare(tie, want, ties=ties, limit=2))
        before = self.parquet(
            "b.parquet", "(8, 600000.0, 'a'), (15723769511, 503732.3318, 'x')"
        )
        self.assertEqual(
            self.compare(before, want, ties=ties, limit=2),
            "rows before the tie at the LIMIT: 1 of 1 rows differ, the first at sorted row 1",
        )
        lower = self.parquet(
            "l.parquet", "(7, 600000.0, 'a'), (15723769511, 503000.0, 'x')"
        )
        self.assertIsNotNone(self.compare(lower, want, ties=ties, limit=2))
        with self.assertRaises(ValueError):
            self.compare(tie, want, ties=ties)

    def test_an_answer_shorter_than_the_limit_is_compared_in_full(self):
        # Nothing was cut, so a different last row is wrong, not a tie.
        ties = [("v", "DESC"), ("s", "ASC")]
        want = self.parquet(
            "e.parquet", "(7, 600000.0, 'a'), (2995076, 503732.3318, 'x')"
        )
        last = self.parquet("t.parquet", "(7, 600000.0, 'a'), (-1, 503732.3318, 'x')")
        self.assertEqual(
            self.compare(last, want, ties=ties, limit=100),
            "1 of 2 rows differ, the first at sorted row 1",
        )
        self.assertIsNone(self.compare(want, want, ties=ties, limit=100))

    def test_nulls_match_nulls(self):
        want = self.parquet("e.parquet", "(1, NULL, NULL)")
        got = self.parquet("g.parquet", "(1, NULL, NULL)")
        self.assertIsNone(self.compare(got, want))


if __name__ == "__main__":
    unittest.main()
