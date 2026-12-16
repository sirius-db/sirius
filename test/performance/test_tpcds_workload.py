# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest
from pathlib import Path

import duckdb

import performance_test as benchmark
from tpcds_workload import parse_queries, referenced_columns, table_files


class ParseQueriesTests(unittest.TestCase):
    def test_lists_and_ranges(self):
        self.assertEqual(parse_queries("1,3,10-12"), [1, 3, 10, 11, 12])
        self.assertEqual(parse_queries("all"), list(range(1, 100)))

    def test_rejects_descending_and_empty(self):
        for spec in ("3-1", "", ","):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parse_queries(spec)

    def test_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            parse_queries("0,100")


class ReferencedColumnsTests(unittest.TestCase):
    SCHEMA = {
        "store": ["s_store_sk", "s_store_name"],
        "store_sales": ["ss_store_sk", "ss_item_sk"],
        "item": ["i_item_sk"],
    }

    def test_string_literals_name_no_tables(self):
        sql = "SELECT 'store' AS channel, 'it''s' AS x, ss_item_sk FROM store_sales"
        self.assertEqual(
            referenced_columns(sql, self.SCHEMA), {"store_sales": ["ss_item_sk"]}
        )

    def test_table_without_columns_pins_all(self):
        self.assertEqual(
            referenced_columns("SELECT count(*) FROM item", self.SCHEMA),
            {"item": ["i_item_sk"]},
        )


class TableFilesTests(unittest.TestCase):
    def _touch(self, root, *names):
        for name in names:
            path = Path(root) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def test_layouts(self):
        with tempfile.TemporaryDirectory() as root:
            self._touch(
                root,
                "store.parquet",
                "store_sales_0.parquet",
                "store_sales_1.parquet",
                "customer/a.parquet",
                "customer_address.parquet",
            )
            self.assertEqual(
                table_files(root, "store"),
                (
                    [os.path.join(root, "store.parquet")],
                    os.path.join(root, "store.parquet"),
                ),
            )
            files, pattern = table_files(root, "store_sales")
            self.assertEqual(
                [os.path.basename(f) for f in files],
                ["store_sales_0.parquet", "store_sales_1.parquet"],
            )
            self.assertEqual(pattern, os.path.join(root, "store_sales_[0-9]*.parquet"))
            files, pattern = table_files(root, "customer")
            self.assertEqual(files, [os.path.join(root, "customer", "a.parquet")])

    def test_missing_and_mixed(self):
        with tempfile.TemporaryDirectory() as root:
            self._touch(root, "item.parquet", "item_0.parquet")
            with self.assertRaises(RuntimeError):
                table_files(root, "item")
            with self.assertRaises(FileNotFoundError):
                table_files(root, "promotion")


class KeepGoingTests(unittest.TestCase):
    class _Writer:
        def record(self, *args):
            pass

    def test_failure_is_recorded_and_counted(self):
        writer = self._Writer()
        with tempfile.TemporaryDirectory() as root:
            benchmark._record_failure(
                writer, root, "sirius", 3, 0, RuntimeError("boom")
            )
            self.assertEqual(writer.failures, 1)
            self.assertIn(
                "boom", (Path(root) / "sirius" / "q3" / "error.txt").read_text()
            )

    def test_interrupts_are_not_recorded(self):
        writer = self._Writer()
        with tempfile.TemporaryDirectory() as root:
            for exc in (
                RuntimeError("Query interrupted"),
                duckdb.InterruptException("INTERRUPT Error: Interrupted!"),
            ):
                with self.subTest(exc=exc), self.assertRaises(type(exc)):
                    benchmark._record_failure(writer, root, "sirius", 3, 0, exc)
            self.assertFalse(hasattr(writer, "failures"))


if __name__ == "__main__":
    unittest.main()
