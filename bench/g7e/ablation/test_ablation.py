# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import yaml

HERE = Path(__file__).resolve().parent


def read(name):
    spec = importlib.util.spec_from_file_location(
        "ablation_" + name, HERE / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PinControls(unittest.TestCase):
    def test_every_stage_adds_nvme_to_the_active_pinned_preset(self):
        run = read("run")
        base = run.pinned_preset()
        regular = yaml.safe_load(
            (run.GUIDE / "configs/cpu-budget-pinned.yaml").read_text()
        )
        disk = {
            "disk_id": 0,
            "capacity_bytes": "900Gi",
            "downgrade_root_dirs": "/mnt/datasets/spill/sf1k-pinned-ablation",
        }
        self.assertNotIn("disk", regular["sirius"]["memory"])
        regular["sirius"]["memory"]["disk"] = disk
        self.assertEqual(base, regular)
        for order in run.ORDERS:
            for stage in run.selected_stages(order):
                cfg = run.stage_config(base, stage)
                self.assertEqual(cfg["sirius"]["memory"]["disk"], disk)
        for flag in ("all_on_uncompressed", "compressed_pin_only"):
            stage = run.selected_stages("build-first", **{flag: True})[0]
            cfg = run.stage_config(base, stage)
            self.assertEqual(cfg["sirius"]["memory"]["disk"], disk)

    def test_refuse_disk_disabled_preset(self):
        run = read("run")
        with patch.object(run, "PRESET", run.GUIDE / "configs/cpu-budget-pinned.yaml"):
            with self.assertRaisesRegex(ValueError, "NVMe"):
                run.pinned_preset()

    def test_standalone_dry_run_matches_nvme_protocol(self):
        plan = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    str(HERE / "run.py"),
                    "--source-dir",
                    "/engine",
                    "--harness-dir",
                    "/harness",
                    "--input",
                    "s3://example/tpch/",
                    "--host-input",
                    "/input",
                    "--references",
                    "/answers",
                    "--output",
                    "/output",
                    "--compressed-pin-only",
                    "--dry-run",
                ],
                text=True,
            )
        )
        self.assertTrue(plan["engine_commit"].startswith("13470d33"))
        self.assertTrue(plan["harness_commit"].startswith("26b5caba"))
        self.assertEqual(plan["disk"]["capacity_bytes"], "900Gi")
        self.assertEqual(plan["queries"], list(range(1, 23)))
        self.assertEqual(plan["iterations"], 1)
        self.assertEqual([s["label"] for s in plan["stages"]], ["compressed_pin_only"])

    def test_compressed_first_enables_only_the_requested_next_feature(self):
        run = read("run")
        stages = run.selected_stages("compressed-first")
        self.assertEqual(
            [s["label"] for s in stages],
            [
                "compressed_pin",
                "type_narrow",
                "build_probe",
                "dynamic_filter",
                "fused_decode",
            ],
        )
        keys = (
            "compressed_pin",
            "type_narrow",
            "build_probe",
            "dynamic_filter",
            "fused_decode",
        )
        for index, stage in enumerate(stages):
            self.assertEqual([stage[k] for k in keys], [i <= index for i in range(5)])
        base = {"sirius": {"memory": {"host": {"initial_number_pools": 1600}}}}
        self.assertEqual(
            run.stage_config(base, stages[0]),
            run.stage_config(
                base, run.selected_stages("build-first", compressed_pin_only=True)[0]
            ),
        )
        self.assertEqual(
            run.stage_config(base, stages[-1]),
            run.stage_config(base, run.stage_spec(5)),
        )
        self.assertFalse(
            run.selected_stages("compressed-first", True)[0]["compressed_pin"]
        )

    def test_compressed_pin_only_disables_all_four_other_features(self):
        run = read("run")
        stages = run.selected_stages("build-first", compressed_pin_only=True)
        self.assertEqual(len(stages), 1)
        stage = stages[0]
        self.assertEqual(stage["gb300_stage"], 6)
        self.assertTrue(stage["compressed_pin"])
        for key in ("type_narrow", "build_probe", "dynamic_filter", "fused_decode"):
            self.assertFalse(stage[key])
        base = {"sirius": {"memory": {"host": {"initial_number_pools": 1600}}}}
        self.assertEqual(
            run.stage_config(base, stage), run.stage_config(base, run.stage_spec(0))
        )
        with self.assertRaises(ValueError):
            run.selected_stages("build-first", True, True)

    def test_all_on_uncompressed_changes_only_pin_policy(self):
        run = read("run")
        stages = run.selected_stages("build-first", True)
        self.assertEqual(len(stages), 1)
        raw = stages[0]
        compressed = run.stage_spec(5)
        self.assertEqual(raw["gb300_stage"], 7)
        self.assertFalse(raw["compressed_pin"])
        for key in ("type_narrow", "build_probe", "dynamic_filter", "fused_decode"):
            self.assertTrue(raw[key])
        base = {"sirius": {"memory": {"host": {"initial_number_pools": 1600}}}}
        self.assertEqual(
            run.stage_config(base, raw), run.stage_config(base, compressed)
        )

    def test_corrected_type_first_order_matches_gb300(self):
        run = read("run")
        stages = [run.stage_spec(i, "type-first") for i in range(6)]
        self.assertEqual(
            [s["label"] for s in stages],
            [
                "all_off",
                "type_narrow",
                "build_probe",
                "dynamic_filter",
                "compressed_pin",
                "fused_decode",
            ],
        )
        self.assertEqual([s["gb300_stage"] for s in stages], list(range(15, 21)))
        self.assertTrue(stages[1]["type_narrow"])
        self.assertFalse(stages[1]["build_probe"])
        self.assertFalse(stages[2]["dynamic_filter"])
        self.assertTrue(stages[3]["dynamic_filter"])
        self.assertFalse(stages[3]["compressed_pin"])
        self.assertTrue(stages[4]["compressed_pin"])
        self.assertFalse(stages[4]["fused_decode"])

    def test_native_coverage_paths_identify_the_logical_table(self):
        run = read("run")
        self.assertEqual(
            run.coverage_table("/data/sf1000/lineitem/part.0.parquet"), "lineitem"
        )
        self.assertEqual(run.coverage_table("orders"), "orders")

    def test_raw_stages_explicitly_disable_every_pin(self):
        worker = read("worker")
        sql = "CALL pin_table('/x', tier='host', name='lineitem', cols=['l_orderkey']);"
        self.assertIn("compression=false", worker.pin_policy(sql, False))
        self.assertNotIn("compression=true", worker.pin_policy(sql, False))

    def test_compressed_stages_do_not_enable_other_tables(self):
        worker = read("worker")
        sql = "\n".join(
            f"CALL pin_table('/x', tier='host', name='{t}', cols=['x']);"
            for t in ["lineitem", "orders", "customer"]
        )
        calls = worker.pin_policy(sql, True).splitlines()
        self.assertIn("compression=true", calls[0])
        self.assertIn("compression=true", calls[1])
        self.assertIn("compression=false", calls[2])
        with self.assertRaises(ValueError):
            worker.pin_policy(
                "CALL pin_table('/x', name='lineitem', compression=true);", False
            )

    def test_only_study_parameters_change_the_saved_preset(self):
        run = read("run")
        base = {"sirius": {"memory": {"host": {"initial_number_pools": 1600}}}}
        off = run.stage_config(base, run.stage_spec(0))
        on = run.stage_config(base, run.stage_spec(5))
        self.assertEqual(
            base, {"sirius": {"memory": {"host": {"initial_number_pools": 1600}}}}
        )
        self.assertEqual(off["sirius"]["memory"], on["sirius"]["memory"])
        self.assertEqual(
            off["sirius"]["operator_params"]["max_build_hash_table_bytes"], 0
        )
        self.assertNotIn("max_build_hash_table_bytes", on["sirius"]["operator_params"])
        self.assertTrue(on["sirius"]["operator_params"]["enable_fused_scan_filter"])


if __name__ == "__main__":
    unittest.main()
