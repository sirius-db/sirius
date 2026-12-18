# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

"""Q01/Q02 assertions for nonempty append scans, independent of the trace backend."""

from collections import Counter
from dataclasses import dataclass
import re

from run_conformance import compare_rows


@dataclass(frozen=True)
class Binding:
    table: str
    branch: str
    snapshot: int
    schema: int
    required_ids: tuple[int, ...]


@dataclass(frozen=True)
class Scan:
    contract_id: int
    generation: int
    binding: Binding
    decision: str  # authenticated choice for this binding


@dataclass(frozen=True)
class RowGroup:
    path: str
    index: int
    rows: int


@dataclass(frozen=True)
class Unit:
    contract_id: int
    generation: int
    unit: int


@dataclass(frozen=True)
class Decode:
    key: Unit
    window: int
    backend: str
    required_ids: tuple[int, ...]
    groups: tuple[RowGroup, ...]
    completed_ns: int


@dataclass(frozen=True)
class Consumption:
    key: Unit
    task: tuple[int, int, int]  # execution window, pipeline, task
    rows: int


@dataclass(frozen=True)
class Operator:
    task: tuple[int, int, int]
    name: str
    completed_ns: int


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def number(value, minimum=0):
    return type(value) is int and value >= minimum


def check_bindings(expected, scans, generation):
    require(
        number(generation, 1) and expected and len(expected) == len(scans), "scan count"
    )
    for binding, scan in zip(expected, scans, strict=True):
        actual = scan.binding
        require(
            number(scan.contract_id, 1)
            and number(scan.generation, 1)
            and scan.generation == generation
            and number(actual.snapshot, 1)
            and number(actual.schema)
            and actual.table
            and actual.branch
            and actual.required_ids
            and all(number(i) for i in actual.required_ids)
            and len(set(actual.required_ids)) == len(actual.required_ids)
            and actual == binding,
            "wrong binding or generation",
        )
    require(len({s.contract_id for s in scans}) == len(scans), "duplicate scan")


def check_work(scans, plans, decoded, inputs, operators, *, window, start_ns, end_ns):
    """Compare independent planned groups in binding order with actual device work."""
    require(
        number(window, 1) and number(start_ns, 1) and number(end_ns, start_ns + 1),
        "window",
    )
    require(scans and len(plans) == len(scans), "missing plan")
    expected = {}
    for scan, units in zip(scans, plans, strict=True):
        units = tuple(units)
        require(units, "missing planned units")
        seen = set()
        for index, groups in enumerate(units):
            groups = tuple(groups)
            require(groups, "empty planned unit")
            for group in groups:
                identity = (group.path, group.index)
                require(
                    group.path
                    and number(group.index)
                    and number(group.rows, 1)
                    and identity not in seen,
                    "invalid planned row group",
                )
                seen.add(identity)
            key = Unit(scan.contract_id, scan.generation, index)
            expected[key] = (scan.binding.required_ids, groups)

    for events in (decoded, inputs):
        for event in events:
            k = event.key
            require(
                number(k.contract_id, 1) and number(k.generation, 1) and number(k.unit),
                "invalid unit identity",
            )
        require(
            Counter(e.key for e in events) == Counter(expected.keys()), "unit coverage"
        )

    completions = {}
    for event in decoded:
        require(
            number(event.window, 1)
            and event.window == window
            and event.backend == "cudf",
            "wrong decode route",
        )
        fields, groups = expected[event.key]
        require(
            all(number(i) for i in event.required_ids)
            and event.required_ids == fields
            and all(number(g.index) and number(g.rows, 1) for g in event.groups)
            and event.groups == groups,
            "decode does not match plan",
        )
        require(
            number(event.completed_ns) and start_ns < event.completed_ns <= end_ns,
            "missing device completion",
        )
        completions[event.key] = event.completed_ns

    for event in (*inputs, *operators):
        require(
            len(event.task) == 3
            and all(number(i) for i in event.task)
            and event.task[0] == window,
            "foreign task",
        )
    tasks = {e.task: e for e in inputs}
    require(len(tasks) == len(inputs), "duplicate task")
    scans_done = set()
    for op in operators:
        require(
            number(op.completed_ns) and start_ns < op.completed_ns <= end_ns,
            "operator outside execution",
        )
        require(
            isinstance(op.name, str) and re.fullmatch(r"[A-Z][A-Z0-9_]*", op.name),
            "invalid operator name",
        )
        # A matching window and an increased task counter do not tie an
        # independent task to any of the SQL inputs.
        require(op.task in tasks, "unattributed operator task")
        if op.name == "GPU_SCAN":
            require(op.task not in scans_done, "unrelated GPU scan")
            item = tasks[op.task]
            require(
                number(item.rows, 1)
                and item.rows == sum(g.rows for g in expected[item.key][1]),
                "wrong consumed row count",
            )
            require(completions[item.key] <= op.completed_ns, "scan before decode")
            scans_done.add(op.task)
    require(scans_done == tasks.keys(), "missing GPU scan")


class ForcedCPU(AssertionError):
    """Only a successful, authenticated CPU execution with no GPU work."""


@dataclass(frozen=True)
class Execution:
    sql: str
    generation: int
    scans: tuple[Scan, ...]
    columns: list
    rows: list
    success: bool
    gpu_enabled: bool
    fallback_enabled: bool
    fallbacks: int
    sdk_batches: int
    arrow_imports: int
    gpu_tasks: int
    window: int
    start_ns: int
    end_ns: int
    decoded: tuple[Decode, ...]
    inputs: tuple[Consumption, ...]
    operators: tuple[Operator, ...]


def check_execution(case, sql, bindings, plans, generation, result):
    require(
        number(result.start_ns, 1) and number(result.end_ns, result.start_ns + 1),
        "execution interval",
    )
    require(
        result.success is True and result.sql == sql and sql,
        "wrong or failed statement",
    )
    require(
        number(result.generation, 1) and result.generation == generation,
        "stale execution",
    )
    check_bindings(bindings, result.scans, generation)
    require(type(result.rows) is list, "missing result rows")
    require(result.columns == case["columns"], "wrong SQL types")
    compare_rows(case, result.rows)
    require(
        result.fallback_enabled is False
        and number(result.fallbacks)
        and result.fallbacks == 0,
        "fallback",
    )
    require(
        all(
            number(n)
            for n in (result.sdk_batches, result.arrow_imports, result.gpu_tasks)
        ),
        "missing execution counters",
    )
    if result.gpu_enabled is False:
        require(
            all(s.decision == "forced_cpu" for s in result.scans)
            and result.gpu_tasks == result.arrow_imports == 0
            and result.decoded == result.inputs == result.operators == ()
            and number(result.window)
            and result.window == 0,
            "CPU control has GPU work",
        )
        raise ForcedCPU("forced CPU")
    require(
        result.gpu_enabled is True
        and all(s.decision == "direct_decode" for s in result.scans),
        "missing scan authorization",
    )
    require(result.sdk_batches == result.arrow_imports == 0, "SDK or Arrow route")
    require(
        result.gpu_tasks == len({op.task for op in result.operators}),
        "missing GPU tasks",
    )
    check_work(
        result.scans,
        plans,
        result.decoded,
        result.inputs,
        result.operators,
        window=result.window,
        start_ns=result.start_ns,
        end_ns=result.end_ns,
    )


def check_pair(case, sql, bindings, plans, gpu_generation, gpu, cpu_generation, cpu):
    require(
        number(gpu_generation, 1)
        and number(cpu_generation, 1)
        and gpu_generation != cpu_generation,
        "expected distinct execution generations",
    )
    check_execution(case, sql, bindings, plans, gpu_generation, gpu)
    try:
        check_execution(case, sql, bindings, plans, cpu_generation, cpu)
    except ForcedCPU:
        return
    raise AssertionError("CPU control passed direct decode")
