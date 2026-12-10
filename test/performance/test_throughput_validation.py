# Copyright 2026, Sirius Contributors. Licensed under the Apache License, Version 2.0.
"""CPU-only coverage of throughput refresh-state validation."""

import argparse
import json
import os
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import duckdb
from queries import queries_for_scale_factor

import tpch_power_throughput as throughput


class ThroughputValidationTests(unittest.TestCase):
    @patch.object(throughput, "log")
    def test_q15_measured_cte_rows_are_compared_with_cpu_reference(self, _log):
        con = duckdb.connect()
        self.addCleanup(con.close)
        con.execute(
            "CREATE TABLE supplier AS SELECT 1 s_suppkey, 'name' s_name, 'address' s_address, 'phone' s_phone"
        )
        con.execute(
            "CREATE TABLE lineitem AS SELECT 1 l_suppkey, 100::DECIMAL(12,2) l_extendedprice, 0.1::DECIMAL(12,2) l_discount, DATE '1993-06-01' l_shipdate"
        )
        statements = [queries_for_scale_factor(1)["q15"]]
        _, measured = throughput.timed_query(con, statements, 0)
        reference = throughput.cpu_pass(con, [(15, statements)], 0)
        self.assertEqual(len(measured), 1)
        self.assertEqual(measured[0][0], 1)
        self.assertEqual(measured[0][-1], 90)
        self.assertIsNone(throughput.compare_rows(reference[15], measured))
        self.assertEqual(
            throughput.validate_throughput(
                {1: {15: measured}}, {"baseline": reference}
            ),
            {},
        )
        changed = [(*measured[0][:-1], 999)]
        self.assertIn(
            "stream1_q15",
            throughput.validate_throughput({1: {15: changed}}, {"baseline": reference}),
        )

    def test_legacy_q15_view_sequence_retains_select_rows(self):
        con = duckdb.connect()
        self.addCleanup(con.close)
        _, rows = throughput.timed_query(
            con,
            [
                "CREATE VIEW revenue AS SELECT 90 AS value",
                "SELECT * FROM revenue",
                "DROP VIEW revenue",
            ],
            0,
        )
        self.assertEqual(rows, [(90,)])
        self.assertFalse(
            throughput._is_select(
                "WITH values_cte AS (SELECT 1) INSERT INTO sample SELECT * FROM values_cte"
            )
        )

    def setUp(self):
        self.snapshots = {
            "baseline": {1: [(10,)], 6: [(20,)]},
            "after_rf1_set2": {1: [(11,)], 6: [(21,)]},
            "after_rf2_set2": {1: [(12,)], 6: [(22,)]},
        }

    @patch.object(throughput, "log")
    def test_queries_can_observe_different_committed_states(self, _log):
        rows = {
            1: {1: [(10,)], 6: [(21,)]},
            2: {1: [(12,)], 6: [(20,)]},
        }
        self.assertEqual(throughput.validate_throughput(rows, self.snapshots), {})

    @patch.object(throughput, "log")
    def test_mismatch_reports_every_candidate_snapshot(self, _log):
        failures = throughput.validate_throughput(
            {1: {1: [(999,)], 6: [(22,)]}}, self.snapshots
        )
        self.assertEqual(set(failures), {"stream1_q1"})
        self.assertEqual(set(failures["stream1_q1"]), set(self.snapshots))
        self.assertTrue(all(failures["stream1_q1"].values()))

    def test_cpu_snapshots_follow_commits_and_skip_invariant_queries(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE sample AS SELECT 10 AS value")
            plan = [(1, ["SELECT value FROM sample"])] + [
                (q, ["SELECT * FROM must_not_run"])
                for q in throughput.REFRESH_INVARIANT_QUERIES
            ]
            before = throughput.cpu_pass(con, plan, 0)
            con.execute("UPDATE sample SET value = 11")
            after = throughput.cpu_pass(con, plan, 0)
            self.assertEqual(before, {1: [(10,)]})
            self.assertEqual(after, {1: [(11,)]})
        finally:
            con.close()


TINY_PLAN = [
    (1, ["SELECT count(*), sum(l_val) FROM lineitem"]),
    (6, ["SELECT o_orderkey, o_val FROM orders"]),
]


@patch.object(throughput, "log")
@patch.object(throughput, "stream_queries", lambda stream, args: TINY_PLAN)
class StoredReferenceTests(unittest.TestCase):
    """Two update sets over a two-table database: power set 1, one stream."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.input = os.path.join(self.root, "base.duckdb")
        con = duckdb.connect(self.input)
        con.execute("CREATE TABLE orders (o_orderkey BIGINT, o_val INTEGER)")
        con.execute("CREATE TABLE lineitem (l_orderkey BIGINT, l_val INTEGER)")
        con.execute("INSERT INTO orders VALUES (1, 10), (2, 20), (3, 30)")
        con.execute("INSERT INTO lineitem VALUES (1, 1), (2, 2), (3, 3)")
        con.close()
        self.refresh_dir = os.path.join(self.root, "refresh")
        os.makedirs(self.refresh_dir)
        for n, (new_key, deleted_key) in {1: (4, 1), 2: (5, 2)}.items():
            self._write(f"orders.tbl.u{n}", f"{new_key}|{new_key * 10}\n")
            self._write(f"lineitem.tbl.u{n}", f"{new_key}|{new_key}\n")
            self._write(f"delete.{n}", f"{deleted_key}|\n")
        self.run_dir = os.path.join(self.root, "run")
        os.makedirs(self.run_dir)
        self.ref_dir = os.path.join(self.root, "reference")

    def _write(self, name, text):
        with open(os.path.join(self.refresh_dir, name), "w") as f:
            f.write(text)

    def _run_worker(self, save_reference=None):
        spec = {
            "input": self.input,
            "refresh_dir": self.refresh_dir,
            "run_dir": self.run_dir,
            "scratch": os.path.join(self.root, "validate.duckdb"),
            "sf": 1,
            "vary_predicates": False,
            "query_dir": "unused",
            "query_timeout": 0,
            "keep_scratch_db": False,
            "throughput_streams": 1,
            "save_reference": save_reference,
        }
        spec_path = os.path.join(self.run_dir, "_validate_spec.json")
        with open(spec_path, "w") as f:
            json.dump(spec, f)
        throughput.validation_worker(spec_path)
        with open(os.path.join(self.run_dir, "_validate_verdict.json")) as f:
            return json.load(f)

    def _stash_reference_as_gpu_rows(self):
        ref = lambda label: throughput.load_reference_state(self.ref_dir, label)
        throughput.stash_gpu_rows(self.run_dir, "after_rf1", ref("after_rf1"))
        throughput.stash_gpu_rows(self.run_dir, "after_rf2", ref("after_rf2"))
        throughput.stash_gpu_rows(
            self.run_dir,
            "throughput",
            {1: {1: ref("after_rf1_set2")[1], 6: ref("baseline")[6]}},
        )

    def _reference_args(self):
        return argparse.Namespace(
            reference=self.ref_dir,
            reference_manifest=throughput.load_reference_manifest(self.ref_dir),
            input=self.input,
            refresh_dir=self.refresh_dir,
            sf=1,
        )

    def _main(self, *flags):
        argv = [
            "tpch_power_throughput.py",
            *("--sf", "1", "--streams", "1", "--input", self.input),
            *("--refresh-dir", self.refresh_dir),
        ]
        with patch.object(sys, "argv", argv + list(flags)):
            throughput.main()

    def _build_reference(self):
        self.assertEqual(self._run_worker(save_reference=self.ref_dir), {})
        self._stash_reference_as_gpu_rows()

    def test_worker_saves_every_validated_state(self, _log):
        self._build_reference()
        with open(os.path.join(self.ref_dir, throughput.REFERENCE_MANIFEST)) as f:
            manifest = json.load(f)
        self.assertEqual(
            manifest["labels"],
            ["after_rf1", "after_rf2", *throughput.throughput_snapshot_labels(1)],
        )
        ref = lambda label: throughput.load_reference_state(self.ref_dir, label)
        self.assertEqual(ref("after_rf1")[1], [(4, 10)])
        self.assertEqual(ref("after_rf2")[1], [(3, 9)])
        self.assertEqual(ref("baseline"), ref("after_rf2"))
        self.assertEqual(ref("after_rf2_set2")[1], [(3, 12)])
        # The CPU replay on the same stashes agrees with the stored reference.
        self.assertEqual(
            self._run_worker(), {"after_rf1": {}, "after_rf2": {}, "throughput": {}}
        )

    def test_stored_reference_validates_without_replay(self, _log):
        self._build_reference()
        with patch.object(throughput, "copy_database") as copy:
            verdict = throughput.reference_validation(
                self._reference_args(), self.run_dir, 1
            )
        copy.assert_not_called()
        self.assertEqual(verdict, {"after_rf1": {}, "after_rf2": {}, "throughput": {}})

    def test_wrong_gpu_rows_fail_against_stored_reference(self, _log):
        self._build_reference()
        throughput.stash_gpu_rows(self.run_dir, "after_rf2", {1: [(3, 999)], 6: []})
        throughput.stash_gpu_rows(self.run_dir, "throughput", {1: {1: [(0, 0)]}})
        verdict = throughput.reference_validation(
            self._reference_args(), self.run_dir, 1
        )
        self.assertEqual(verdict["after_rf1"], {})
        self.assertEqual(set(verdict["after_rf2"]), {"q1", "q6"})
        self.assertEqual(set(verdict["throughput"]), {"stream1_q1"})

    def test_changed_inputs_fail_instead_of_passing(self, _log):
        self._build_reference()
        self._write("delete.2", "3|\n")
        verdict = throughput.reference_validation(
            self._reference_args(), self.run_dir, 1
        )
        # Neither state was compared, so neither may read as a pass.
        for label in ("after_rf1", "after_rf2", "throughput"):
            self.assertIn("refresh_sha256", verdict[label]["reference"])

        self._write("delete.2", "2|\n")
        os.utime(self.input, ns=(0, 0))
        verdict = throughput.reference_validation(
            self._reference_args(), self.run_dir, 1
        )
        self.assertIn("input", verdict["after_rf1"]["reference"])
        self.assertIn("input", verdict["after_rf2"]["reference"])

    def test_incomplete_reference_is_rejected_before_the_run(self, _log):
        self._build_reference()
        os.remove(throughput._reference_path(self.ref_dir, "after_rf2"))
        with self.assertRaisesRegex(SystemExit, r"missing states \['after_rf2'\]"):
            throughput.load_reference_manifest(self.ref_dir)
        with self.assertRaisesRegex(SystemExit, "missing states"):
            self._main("--mode", "power", "--reference", self.ref_dir)

    def test_power_run_needs_the_refresh_files_its_reference_hashes(self, _log):
        # A --mode both reference fingerprints set 2 as well, which a power
        # run does not otherwise read.
        self._build_reference()
        os.remove(os.path.join(self.refresh_dir, "delete.2"))
        with self.assertRaisesRegex(SystemExit, r"Refresh file missing.*delete\.2"):
            self._main("--mode", "power", "--reference", self.ref_dir)

    def test_reference_failing_after_the_run_fails_validation(self, _log):
        self._build_reference()
        args = self._reference_args()
        os.remove(os.path.join(self.refresh_dir, "delete.2"))
        verdict = throughput.reference_validation(args, self.run_dir, 0)
        self.assertEqual(set(verdict), {"after_rf1", "after_rf2"})
        self.assertIn("delete.2", verdict["after_rf2"]["reference"])

    def test_throughput_only_mode_rejects_reference_flags(self, _log):
        self._build_reference()
        for flag, path in (
            ("--reference", self.ref_dir),
            ("--save-reference", os.path.join(self.root, "new")),
        ):
            with self.assertRaisesRegex(SystemExit, "need the power run"):
                self._main("--mode", "throughput", flag, path)
        self.assertFalse(os.path.exists(os.path.join(self.root, "new")))

    def test_save_reference_reserves_its_directory(self, _log):
        dest = os.path.join(self.root, "refs", "new")
        flags = [
            "--mode",
            "power",
            "--save-reference",
            dest,
            "--config",
            "/missing.yaml",
        ]
        # The first run stops on the missing config, after reserving dest; a
        # second, overlapping run must then be refused.
        with self.assertRaisesRegex(SystemExit, "config not found"):
            self._main(*flags)
        self.assertTrue(os.path.isdir(dest))
        with self.assertRaisesRegex(SystemExit, "already exists"):
            self._main(*flags)

    def test_stream_count_must_match_reference(self, _log):
        self._build_reference()
        verdict = throughput.reference_validation(
            self._reference_args(), self.run_dir, 2
        )
        self.assertIn("1 throughput streams", verdict["throughput"]["reference"])
        # A power-only run (no streams) still uses the power states.
        os.remove(throughput._gpu_rows_path(self.run_dir, "throughput"))
        verdict = throughput.reference_validation(
            self._reference_args(), self.run_dir, 0
        )
        self.assertEqual(verdict, {"after_rf1": {}, "after_rf2": {}})


if __name__ == "__main__":
    unittest.main()
