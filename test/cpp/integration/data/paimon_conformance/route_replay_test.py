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

    def replay(self, fixture, exit_code, diagnostic=""):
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
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, exit_code, result.stderr)
        self.assertIn(diagnostic, result.stderr)

    def test_gpu_window_and_tasks(self):
        self.replay(self.fixtures["gpu"], 0)

    def test_old_reader_never_qualifies(self):
        for line in self.fixtures["legacy"]:
            gpu = copy.deepcopy(self.fixtures["gpu"])
            gpu["log"].insert(-2, line)
            self.replay(gpu, 1, "Host reader")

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

    def test_gpu_corrupt_records_rejected(self):
        for prefix, before, after, diagnostic in [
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

    def test_batch_lifetimes(self):
        finished = max(
            json.loads(row)["timestamp"]
            for row in self.fixtures["gpu"]["streams"]["Query"]
        )
        for mode in ("missing", "duplicate", "early", "late"):
            gpu = copy.deepcopy(self.fixtures["gpu"])
            stream = gpu["streams"]["DataBatch"]
            death = next(row for row in stream if "Destructed" in row)
            if mode == "missing":
                stream.remove(death)
            elif mode == "duplicate":
                stream.append(death)
            elif mode == "early":
                stream[stream.index(death)] = json.dumps(
                    dict(json.loads(death), timestamp=0)
                )
            else:
                stream[stream.index(death)] = json.dumps(
                    dict(json.loads(death), timestamp=finished + 1)
                )
            self.replay(gpu, 1, "batch")

    def test_batch_destroyed_before_collector(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        stream = gpu["streams"]["DataBatch"]
        # Batch 0 exists at 545128469 and is consumed at 545176981.
        index = next(i for i, line in enumerate(stream) if "545304644" in line)
        stream[index] = stream[index].replace("545304644", "545128470")
        self.replay(gpu, 1, "batch")

    def test_cpu_with_batch_evidence(self):
        cpu = copy.deepcopy(self.fixtures["forced-cpu"])
        cpu["streams"]["DataBatch"] = self.fixtures["gpu"]["streams"]["DataBatch"]
        self.replay(cpu, 1, "CPU delegation conflicts")

    def test_pool_residue(self):
        for key in ("allocated", "reserved"):
            gpu = copy.deepcopy(self.fixtures["gpu"])
            gpu["log"] = [
                line.replace(f"{key}=0 ", f"{key}=1 ") if "QueryEnd " in line else line
                for line in gpu["log"]
            ]
            self.replay(gpu, 1, "Unreleased GPU pool")

    def test_pool_overflow_rejected(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["log"] = [
            (
                line.replace("peak=1600 ", f"peak={2**64} ")
                if "QueryEnd " in line
                else line
            )
            for line in gpu["log"]
        ]
        self.replay(gpu, 1, "GPU pool peak exceeds uint64")

    def test_pool_zero_peak_rejected(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["log"] = [
            line.replace("peak=1600 ", "peak=0 ") if "QueryEnd " in line else line
            for line in gpu["log"]
        ]
        self.replay(gpu, 1, "Zero GPU pool peak")

    def test_foreign_or_duplicate_query_records_rejected(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["log"].insert(1, gpu["log"][0])
        self.replay(gpu, 1, "Ambiguous measured SQL")

        gpu = copy.deepcopy(self.fixtures["gpu"])
        index = next(
            i for i, line in enumerate(gpu["log"]) if " telemetry_query=" in line
        )
        gpu["log"].append(gpu["log"].pop(index))
        self.replay(gpu, 1, "GPU pool end")

    def test_single_scan_task_cannot_collect_two_inputs(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        tasks = gpu["streams"]["Task"]
        for i, raw in enumerate(tasks):
            task = json.loads(raw)
            inputs = task["data"].get("Computing", {}).get("input_batch_ids")
            if inputs:
                inputs.append(inputs[0])
                tasks[i] = json.dumps(task)
                break
        self.replay(gpu, 1, "Result Collector lacks completed scan input")

    def test_exec_start_count_must_match_completed_tasks(self):
        gpu = copy.deepcopy(self.fixtures["gpu"])
        gpu["observation"][3] += 1
        self.replay(
            gpu, 1, "Quent Task count does not match independent executor starts"
        )

    def test_task_must_run_on_gpu_and_consume_owned_batches(self):
        for original, changed, diagnostic in [
            ('"origin_tier":"SOURCE"', '"origin_tier":"HOST"', "SOURCE"),
            ('"input_batch_ids":[]', '"input_batch_ids":[999]', "batch"),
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
