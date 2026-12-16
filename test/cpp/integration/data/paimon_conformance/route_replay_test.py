# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

"""CPU replay of the same C++ checker used by the live Catch2 tests."""

import copy
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
DRIVER_DETACH = "Native Arrow driver ledger detach"


class RouteReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.binary = tmp / "route-replay"
        yyjson = ROOT / "duckdb" / "third_party" / "yyjson"
        if not (yyjson / "yyjson.cpp").is_file():
            raise RuntimeError(
                "Initialize the pinned DuckDB submodule before route replay"
            )
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX", "c++")),
                "-std=c++20",
                "-I",
                str(HERE.parent.parent),
                "-I",
                str(yyjson / "include"),
                str(HERE / "route_replay.cpp"),
                str(yyjson / "yyjson.cpp"),
                "-o",
                str(cls.binary),
            ],
            check=True,
            timeout=120,
        )
        cls.fixtures = json.loads((HERE / "route_replay.json").read_text())

    def replay(self, fixture, exit_code, diagnostic="", *, snapshot=2, rows=4):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, records in {
                "sql.log": fixture["log"],
                **fixture["streams"],
            }.items():
                (root / name).write_text("".join(line + "\n" for line in records))
            result = subprocess.run(
                [
                    str(self.binary),
                    str(root),
                    fixture["sql"],
                    *map(str, fixture["observation"]),
                    str(snapshot),
                    str(rows),
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, exit_code, result.stderr)
        self.assertIn(diagnostic, result.stderr)

    def test_same_scan_driver_detach_completes_gpu_evidence(self):
        self.replay(self.fixtures["gpu"], 0)

    def test_eof_without_joined_imports_and_detach_is_rejected(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["log"] = [
            line
            for line in gpu["log"]
            if not line.startswith(("Native Arrow import joined", DRIVER_DETACH))
        ]
        self.replay(gpu, 1, "wrong-owner native evidence")

    def test_obsolete_retirement_label_cannot_substitute_for_driver_detach(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["log"] = [
            line.replace(DRIVER_DETACH, "Native Arrow ledger retirement")
            for line in gpu["log"]
        ]
        self.replay(gpu, 1, "Incomplete measured GPU window")

    def test_imports_and_eof_share_one_nonzero_attempt(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["log"] = [line.replace("attempt=1", "attempt=29") for line in gpu["log"]]
        self.replay(gpu, 0)

    def test_real_cpu_rejected_from_observed_route(self):
        self.replay(self.fixtures["forced-cpu"], 3, "authenticated CPU delegation")

    def test_missing_delegation_is_incomplete_evidence(self):
        cpu = copy.deepcopy(self.fixtures["forced-cpu"])
        cpu["observation"][-1] = 0
        self.replay(cpu, 1, "Incomplete measured GPU window")

    def test_cpu_delegation_with_gpu_evidence_is_inconsistent(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["observation"][-1] = 1
        self.replay(gpu, 1, "CPU delegation conflicts with GPU evidence")

    def test_cpu_nonempty_task_is_inconsistent(self):
        cpu = copy.deepcopy(self.fixtures["forced-cpu"])
        cpu["streams"]["Task"] = self.fixtures["gpu"]["streams"]["Task"]
        self.replay(cpu, 1, "CPU delegation conflicts with GPU evidence")

    def test_cpu_log_must_identify_measured_query(self):
        cpu = copy.deepcopy(self.fixtures["forced-cpu"])
        cpu["log"].clear()
        self.replay(cpu, 1, "Missing measured SQL for CPU delegation")

    def test_latest_route_cannot_witness_snapshot_one(self):
        self.replay(self.fixtures["gpu"], 1, "wrong-owner native evidence", snapshot=1)

    def test_gpu_corrupt_records_rejected(self):
        for prefix, before, after, diagnostic in [
            (
                "Paimon reader EOF",
                "snapshot=2",
                "snapshot=1",
                "wrong-owner native evidence",
            ),
            ("Native Arrow import joined", "device=0", "device=7", "pool device"),
            (
                "Native Arrow import joined",
                "device=0",
                "device=00",
                "Noncanonical native GPU device",
            ),
            (
                "Native Arrow import joined contract=1 generation=6 unit=1",
                "unit=1",
                "unit=99",
                "Arrow import owner or unit",
            ),
            (
                "Native Arrow import joined contract=1 generation=6 unit=1",
                "unit=1",
                "unit=01",
                "Arrow import owner or unit",
            ),
            ("Native Arrow import joined", " attempt=1", "", "native evidence"),
            (
                "Native Arrow import joined",
                "attempt=1",
                "attempt=0",
                "Native Arrow import attempt",
            ),
            (
                "Native Arrow import joined",
                "attempt=1",
                "attempt=01",
                "Native Arrow import attempt",
            ),
            (
                "Native Arrow import joined",
                "attempt=1",
                "attempt=2",
                "Native Arrow import attempt",
            ),
            (
                "Native Arrow import joined",
                "contract=1",
                "contract=2",
                "Arrow import owner",
            ),
            (
                "Native Arrow import joined",
                "generation=6",
                "generation=7",
                "Arrow import owner",
            ),
            (
                "Native Arrow import joined contract=1 generation=6 unit=1",
                None,
                "",
                "native evidence",
            ),
            (
                "Paimon reader EOF",
                "attempt=1",
                "attempt=2",
                "wrong-owner native evidence",
            ),
            (
                DRIVER_DETACH,
                "contract=1",
                "contract=2",
                "native evidence",
            ),
            (
                DRIVER_DETACH,
                "generation=6",
                "generation=7",
                "native evidence",
            ),
            (
                DRIVER_DETACH,
                "permits=0",
                "permits=1",
                "native evidence",
            ),
            (DRIVER_DETACH, "units=0", "units=1", "native evidence"),
            (
                "[window] end",
                "outcome=ok",
                "outcome=cancelled",
                "window did not end successfully",
            ),
            (
                "Pipeline #",
                "GPU_SCAN (id=0)",
                "GPU_SCAN (id=7)",
                "production GPU pipeline",
            ),
            ("[window] begin", "query=6", "query=7", "window owner mismatch"),
            ("Paimon reader EOF", None, "", "native evidence"),
            (
                DRIVER_DETACH,
                None,
                "",
                "Incomplete measured GPU window",
            ),
        ]:
            with self.subTest(record=prefix, substitution=before):
                gpu = copy.deepcopy(self.fixtures["gpu"])
                index = next(
                    i for i, line in enumerate(gpu["log"]) if line.startswith(prefix)
                )
                if before is None:
                    del gpu["log"][index]
                else:
                    self.assertIn(before, gpu["log"][index])
                    gpu["log"][index] = gpu["log"][index].replace(before, after)
                self.replay(gpu, 1, diagnostic)

    def test_native_units_must_follow_claim_order(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        imports = [
            i
            for i, line in enumerate(gpu["log"])
            if line.startswith("Native Arrow import joined")
        ]
        first, second = imports
        gpu["log"][first], gpu["log"][second] = gpu["log"][second], gpu["log"][first]
        self.replay(gpu, 1, "Arrow import owner or unit")

    def test_native_backing_requires_canonical_contract(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["log"] = [
            line.replace("contract=1 ", "contract=01 ") for line in gpu["log"]
        ]
        self.replay(gpu, 1, "Paimon backing")

    def test_native_eof_cannot_precede_import_or_follow_detach(self):
        for prefix in ("Native Arrow import joined", DRIVER_DETACH):
            with self.subTest(record=prefix):
                gpu = copy.deepcopy(self.fixtures["gpu"])
                log = gpu["log"]
                eof = next(
                    i
                    for i, line in enumerate(log)
                    if line.startswith("Paimon reader EOF")
                )
                other = next(i for i, line in enumerate(log) if line.startswith(prefix))
                log[eof], log[other] = log[other], log[eof]
                self.replay(gpu, 1, "out-of-order")

    def test_duplicate_native_records_are_rejected(self):
        for prefix, diagnostic in (
            ("Native Arrow import joined", "Arrow import owner or unit"),
            ("Paimon reader EOF", "out-of-order"),
            (DRIVER_DETACH, "out-of-order"),
        ):
            with self.subTest(record=prefix):
                gpu = copy.deepcopy(self.fixtures["gpu"])
                log = gpu["log"]
                index = next(i for i, line in enumerate(log) if line.startswith(prefix))
                log.insert(index, log[index])
                self.replay(gpu, 1, diagnostic)

    def test_foreign_or_duplicate_query_records_rejected(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["log"].insert(1, gpu["log"][0])
        self.replay(gpu, 1, "Ambiguous measured SQL")

        gpu = copy.deepcopy(self.fixtures["gpu"])
        index = next(
            i for i, line in enumerate(gpu["log"]) if " telemetry_query=" in line
        )
        gpu["log"].append(gpu["log"].pop(index))
        self.replay(gpu, 1, "Native evidence outside measured GPU execution")

    def test_exec_start_count_must_match_completed_tasks(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["observation"][3] += 1
        self.replay(
            gpu, 1, "Quent Task count does not match independent executor starts"
        )

    def test_native_row_count_is_checked(self):
        self.replay(self.fixtures["gpu"], 1, "Unexpected native row count", rows=3)

    def test_task_must_run_on_gpu_and_consume_owned_batches(self):
        for original, changed, diagnostic in [
            ('"target_tier":"GPU"', '"target_tier":"HOST"', "GPU"),
            ('"input_batch_ids":[0]', '"input_batch_ids":[99]', "batch"),
        ]:
            with self.subTest(changed=changed):
                gpu = copy.deepcopy(self.fixtures["gpu"])
                tasks = gpu["streams"]["Task"]
                index = next(i for i, line in enumerate(tasks) if original in line)
                tasks[index] = tasks[index].replace(original, changed)
                self.replay(gpu, 1, diagnostic)


if __name__ == "__main__":
    unittest.main()
