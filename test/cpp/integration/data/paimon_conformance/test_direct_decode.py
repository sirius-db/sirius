# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

"""Component checks. The execution events here model device work on the committed corpus."""

import json
import unittest
from dataclasses import replace
from pathlib import Path

from direct_decode import (
    Binding,
    Consumption,
    Decode,
    Execution,
    ForcedCPU,
    Operator,
    RowGroup,
    Scan,
    Unit,
    check_execution,
    check_pair,
)
from run_conformance import scan_sql

HERE = Path(__file__).resolve().parent


def sample(snapshot):
    cases = json.loads((HERE / "expectations.json").read_text())["cases"]
    (case,) = [c for c in cases if c["id"] == {1: "append_a", 2: "append_b"}[snapshot]]
    table = json.loads((HERE / "manifest.json").read_text())["tables"][case["table"]]
    root = table["path"]
    sql = case["sql"].format(scan=scan_sql(root, snapshot))
    binding = Binding(root, "main", snapshot, 0, (0, 1))
    # The first file has three records in one row group. Snapshot 2 adds one.
    files = (
        "data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet",
        "data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet",
    )
    groups = tuple(
        RowGroup(f"{root}/bucket-0/{f}", 0, n) for f, n in zip(files[:snapshot], (3, 1))
    )
    rows = [
        dict(id=1, amount="10.00"),
        dict(id=1, amount="10.00"),
        dict(id=2, amount=None),
    ]
    if snapshot == 2:
        rows.append(dict(id=3, amount="5.00"))
    key = Unit(1, 20, 0)
    gpu = Execution(
        sql,
        20,
        (Scan(1, 20, binding, "direct_decode"),),
        [["id", "BIGINT"], ["amount", "DECIMAL(12,2)"]],
        rows,
        success=True,
        gpu_enabled=True,
        fallback_enabled=False,
        fallbacks=0,
        sdk_batches=0,
        arrow_imports=0,
        gpu_tasks=1,
        window=4,
        start_ns=10,
        end_ns=30,
        decoded=(Decode(key, 4, "cudf", (0, 1), groups, 20),),
        inputs=(Consumption(key, (4, 0, 1), len(rows)),),
        operators=(Operator((4, 0, 1), "GPU_SCAN", 25),),
    )
    cpu = replace(
        gpu,
        generation=21,
        scans=(Scan(2, 21, binding, "forced_cpu"),),
        gpu_enabled=False,
        window=0,
        gpu_tasks=0,
        decoded=(),
        inputs=(),
        operators=(),
    )
    return (case, sql, (binding,), ((groups,),)), gpu, cpu


class DirectDecode(unittest.TestCase):
    def test_append_pair(self):
        for snapshot in (1, 2):
            args, gpu, cpu = sample(snapshot)
            check_pair(*args, 20, gpu, 21, cpu)
            with self.assertRaises(ForcedCPU):
                check_execution(*args, 21, cpu)

    def test_reused_generation_and_non_decode_routes(self):
        args, gpu, cpu = sample(2)
        reused = replace(
            cpu, generation=20, scans=(replace(cpu.scans[0], generation=20),)
        )
        with self.assertRaisesRegex(AssertionError, "generation"):
            check_pair(*args, 20, gpu, 20, reused)
        for change in [
            dict(gpu_tasks=0, decoded=(), inputs=(), operators=()),
            dict(operators=(), gpu_tasks=0),
            dict(sdk_batches=1, arrow_imports=1),
            dict(scans=(replace(gpu.scans[0], decision="forced_cpu"),)),
            dict(decoded=(replace(gpu.decoded[0], backend="arrow"),)),
        ]:
            with self.subTest(change=change), self.assertRaises(AssertionError):
                check_pair(*args, 20, replace(gpu, **change), 21, cpu)

    def test_empty_plan_cannot_hide_missing_scan(self):
        args, gpu, cpu = sample(2)
        missing = replace(gpu, gpu_tasks=0, inputs=(), decoded=(), operators=())
        for units in [(), iter(()), (iter(()),)]:
            with self.subTest(units=units), self.assertRaisesRegex(
                AssertionError, "planned"
            ):
                check_pair(*args[:3], (units,), 20, missing, 21, cpu)

    def test_decimal_shape_on_either_execution(self):
        args, gpu, cpu = sample(2)
        for value in ([0, [1, 0], 0], "1__0.00", " 10.00", "1e1"):
            rows = [dict(id=1, amount=value), *gpu.rows[1:]]
            for a, b in [
                (replace(gpu, rows=rows), cpu),
                (gpu, replace(cpu, rows=rows)),
            ]:
                with self.subTest(amount=value), self.assertRaises(ValueError):
                    check_pair(*args, 20, a, 21, b)

    def test_control_must_fail_for_cpu_only(self):
        args, gpu, cpu = sample(2)
        for change in [
            dict(success=False),
            dict(sql=cpu.sql + " LIMIT 1"),
            dict(generation=20),
            dict(columns=[["id", "BIGINT"], ["amount", "DOUBLE"]]),
            dict(rows=cpu.rows[1:]),
            dict(rows=cpu.rows + [cpu.rows[0]]),
            dict(rows=[dict(id=1, amount="10.01"), *cpu.rows[1:]]),
            dict(fallbacks=1),
            dict(gpu_tasks=1),
            dict(operators=gpu.operators),
            dict(arrow_imports=1),
            dict(scans=(replace(cpu.scans[0], decision="unsupported"),)),
            dict(inputs=None),
            dict(decoded=gpu.decoded),
            dict(
                scans=(replace(cpu.scans[0], binding=replace(args[2][0], snapshot=1)),)
            ),
        ]:
            with self.subTest(change=change), self.assertRaises(AssertionError):
                check_pair(*args, 20, gpu, 21, replace(cpu, **change))
        with self.assertRaisesRegex(AssertionError, "CPU control passed"):
            check_pair(
                *args,
                20,
                gpu,
                21,
                replace(
                    gpu,
                    generation=21,
                    scans=(replace(gpu.scans[0], generation=21),),
                    decoded=(replace(gpu.decoded[0], key=Unit(1, 21, 0)),),
                    inputs=(replace(gpu.inputs[0], key=Unit(1, 21, 0)),),
                ),
            )

    def test_no_implicit_zero_or_reference_import(self):
        args, gpu, _ = sample(1)
        for field in ("fallbacks", "gpu_tasks", "sdk_batches", "arrow_imports"):
            for missing in (None, False, 0.0, -1):
                with self.subTest(field=field, value=missing), self.assertRaises(
                    AssertionError
                ):
                    check_execution(*args, 20, replace(gpu, **{field: missing}))
        for change in [
            dict(sdk_batches=1),
            dict(arrow_imports=1),
            dict(sdk_batches=2, arrow_imports=2),
            dict(fallback_enabled=True),
            dict(fallbacks=1),
            dict(decoded=()),
            dict(scans=(replace(gpu.scans[0], decision=None),)),
        ]:
            with self.subTest(change=change), self.assertRaises(AssertionError):
                check_execution(*args, 20, replace(gpu, **change))

    def test_exact_decode_and_consumption(self):
        args, gpu, _ = sample(2)
        (d,) = gpu.decoded
        (item,) = gpu.inputs
        (op,) = gpu.operators
        for change in [
            dict(backend="sdk_import"),
            dict(window=3),
            dict(required_ids=(1, 0)),
            dict(groups=d.groups[:-1]),
            dict(groups=d.groups[::-1]),
            dict(completed_ns=26),
            dict(completed_ns=0),
            dict(key=Unit(1, 19, 0)),
            dict(key=Unit(True, 20, 0)),
        ]:
            with self.subTest(change=change), self.assertRaises(AssertionError):
                check_execution(
                    *args, 20, replace(gpu, decoded=(replace(d, **change),))
                )
        for change in [
            dict(inputs=(item, item)),
            dict(decoded=(d, d)),
            dict(operators=(op, op)),
            dict(operators=(replace(op, name="HASH_JOIN"),)),
            dict(operators=(replace(op, task=(4, 1, 1)),)),
            dict(inputs=(replace(item, rows=3),)),
            dict(inputs=(replace(item, task=(5, 0, 1)),)),
            dict(
                scans=(replace(gpu.scans[0], binding=replace(args[2][0], snapshot=1)),)
            ),
        ]:
            with self.subTest(change=change), self.assertRaises(AssertionError):
                check_execution(*args, 20, replace(gpu, **change))

    def test_additional_tasks_must_identify_the_operator(self):
        args, gpu, cpu = sample(2)

        def with_extra(op):
            return replace(gpu, operators=(*gpu.operators, op))

        task = gpu.inputs[0].task
        op = Operator(task, "FILTER", 26)
        check_pair(*args, 20, with_extra(op), 21, cpu)
        foreign = replace(op, task=(4, 1, 2))
        with self.assertRaisesRegex(AssertionError, "unattributed"):
            check_pair(*args, 20, replace(with_extra(foreign), gpu_tasks=2), 21, cpu)
        with self.assertRaisesRegex(AssertionError, "before decode"):
            check_pair(*args, 20, with_extra(replace(op, completed_ns=12)), 21, cpu)
        for name in (None, "", "  ", "GPU_SCAN", " GPU_SCAN ", "gpu_scan", 42):
            with self.subTest(name=name), self.assertRaises(AssertionError):
                check_pair(*args, 20, with_extra(replace(op, name=name)), 21, cpu)

    def test_two_inputs_cannot_share_evidence(self):
        args, gpu, _ = sample(2)
        case, _, bindings, plans = args
        # Both sides bind the same table at different snapshots.
        left = scan_sql(bindings[0].table, 2)
        right = scan_sql(bindings[0].table, 1)
        sql = f"SELECT l.* FROM {left} l JOIN {right} r ON l.id=r.id"
        other = replace(bindings[0], snapshot=1)
        rows = gpu.rows[:2] * 2 + [gpu.rows[2]]
        history = sample(1)[0][0]
        case = dict(
            case,
            rows=[l for l in case["rows"] for r in history["rows"] if l[0] == r[0]],
        )
        groups = plans[0][0][:1]
        args = case, sql, (*bindings, other), (*plans, (groups,))
        key = Unit(2, 20, 0)
        both = replace(
            gpu,
            sql=sql,
            rows=rows,
            gpu_tasks=2,
            scans=(*gpu.scans, Scan(2, 20, other, "direct_decode")),
            decoded=(*gpu.decoded, Decode(key, 4, "cudf", (0, 1), groups, 19)),
            inputs=(*gpu.inputs, Consumption(key, (4, 1, 2), 3)),
            operators=(*gpu.operators, Operator((4, 1, 2), "GPU_SCAN", 24)),
        )
        check_execution(*args, 20, both)
        with self.assertRaises(AssertionError):
            check_execution(*args, 20, replace(both, rows=rows[:-1]))
        with self.assertRaisesRegex(AssertionError, "planned"):
            check_execution(
                *args[:3],
                (*plans, iter(())),
                20,
                replace(gpu, sql=sql, scans=both.scans, rows=rows),
            )
        for field in ("scans", "decoded", "inputs", "operators"):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                check_execution(
                    *args, 20, replace(both, **{field: getattr(gpu, field)})
                )
