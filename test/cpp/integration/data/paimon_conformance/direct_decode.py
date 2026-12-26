# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Join the measured SQL windows to the append_basic trace and, when instrumented, SDK counts."""

import json
import re
from pathlib import Path


# Physical inventory of the two committed writes, independent of the reader.
FILES = (
    ("data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet", 3),
    ("data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet", 1),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate trace field")
    return obj


def records(raw):
    require(raw.endswith(b"\n"), "missing or truncated trace")
    return [
        json.loads(line, object_pairs_hook=unique_object)
        for line in raw[:-1].decode().split("\n")
    ]


def number(event, key, minimum=0):
    n = event[key]
    require(type(n) is int and minimum <= n < 2**64, f"invalid {key}")
    return n


def check(record, **expected):
    for key, value in expected.items():
        # Python compares booleans and floats equal to integers, including inside arrays.
        require(json.dumps(record[key]) == json.dumps(value), f"unexpected {key}")


def check_positions(positions):
    """Check a scan in physical order, allowing a new split at a file boundary."""
    split, index = 0, 0
    for position in positions:
        if index and position == (split + 1, 0):
            split, index = position
        require(position == (split, index), "missing or reordered file position")
        index += 1


def check_execution(
    events,
    table,
    snapshot,
    latest,
    pid,
    device,
    execution,
    count,
    collected,
    plan=None,
    *,
    descriptor=False,
):
    """One raw scan. Match each scheduled file group exactly once, before consumption."""
    require(len(events) >= 4, "incomplete execution")
    bind, *work, end = events
    query = number(bind, "query_id", 1)
    scan = number(bind, "scan_id", 1)
    check(
        bind,
        event="bind",
        pid=pid,
        table=str(table),
        branch="main",
        schema_id=0,
        snapshot_id=snapshot,
        field_ids=[0, 1],
    )
    require("optimized_field_ids" not in bind, "keyed projection on append scan")
    # The fixture has two ordered writes. SDK descriptors and scheduled
    # groups can have different boundaries, even for a single descriptor.
    inventory = [
        (str(table / "bucket-0" / name), rows) for name, rows in FILES[:snapshot]
    ]
    handles = number(bind, "handle_share") if descriptor else 0
    origins = {}
    explicit = None
    pending = {}
    batches = set()
    used = set()
    contract = number(work[0], "contract", 1)
    for event in work:
        check(event, pid=pid, scan_id=scan, snapshot_id=snapshot, contract=contract)
        split = number(event, "split_index")
        first = number(event, "first_file")
        size = number(event, "files", 1)
        unit = number(event, "unit")
        key = split, first, size, unit
        require(unit not in used, "reused decode unit")
        if event["event"] == "decode":
            index = number(event, "file_index")
            require(
                first <= index < first + size and (split, index) not in origins,
                "missing or duplicate file index",
            )
            require(
                not {
                    "has_dv",
                    "deleted_positions",
                    "deleted_rows",
                    "excluded_positions",
                    "excluded_rows",
                }.intersection(event),
                "unexpected row selection on append scan",
            )
            source = "source_split_index" in event
            require(source == ("source_file_index" in event), "partial source position")
            if explicit is None:
                explicit = source
            require(source == explicit, "inconsistent source positions")
            origin = (
                (
                    number(event, "source_split_index"),
                    number(event, "source_file_index"),
                )
                if source
                else (split, index)
            )
            rows = number(event, "rows", 1)
            origins[split, index] = origin, (event["path"], rows)
            check(
                event,
                backend="cudf",
                device=device,
                stream_joined=True,
                field_ids=[0, 1],
                row_groups=[0],
            )
            if descriptor:
                # No pruning or deletes. Each inventory file has exactly one row group.
                check(event, file_rows=rows)
                require("partition" not in event, "unexpected partition on append scan")
                if handles and index == first:
                    require(
                        "handle_share" in event and "group_row_groups" in event,
                        "missing handle_share or group_row_groups",
                    )
                    check(event, handle_share=handles, group_row_groups=size)
                else:
                    require(
                        "handle_share" not in event and "group_row_groups" not in event,
                        "unexpected handle_share or group_row_groups",
                    )
            pending.setdefault(key, []).append(rows)
        else:
            require(
                key in pending and len(pending[key]) == size, "incomplete decode group"
            )
            check(
                event,
                event="consume",
                query_id=query,
                operator="GPU_SCAN",
                input="scheduled_group",
                rows=sum(pending.pop(key)),
            )
            batch = number(event, "batch_id")
            require(batch not in batches, "duplicate GPU batch")
            batches.add(batch)
            used.add(unit)
    require(used == set(range(len(used))), "missing decode unit")
    # Compare in physical order, independent of decode and consume order.
    physical = sorted(origins)
    check_positions(physical)
    check_positions(origins[pos][0] for pos in physical)
    require([origins[pos][1] for pos in physical] == inventory, "wrong source files")
    (budget,) = end["budgets"]
    check(budget, scan_id=scan, sdk_current_bytes=0)
    if descriptor:
        require(explicit, "missing descriptor source coordinates")
        check(
            bind,
            scan_count=1,
            dv_scans=0,
            partition_equals={},
            partition_pruned_empty=False,
            planned_files=len(inventory),
            planned_splits=origins[physical[-1]][0][0] + 1,
        )
        peak = number(bind, "sdk_plan_peak_bytes", 1)
        require(
            number(bind, "sdk_plan_bytes", 1)
            <= peak
            <= number(bind, "sdk_pool_bytes", 1),
            "invalid SDK planning pool",
        )
        require(
            peak <= number(budget, "sdk_peak_bytes") <= bind["sdk_pool_bytes"],
            "invalid SDK peak",
        )
    if plan is not None:
        require(explicit, "missing explicit source coordinates")
        for row, pos in zip(plan, physical, strict=True):
            (split, index), (path, rows) = origins[pos]
            check(
                row,
                pid=pid,
                scan=scan,
                snapshot=snapshot,
                route="raw",
                dv=None,
                split=split,
                file=index,
                path=path,
                rows=rows,
            )
        require(bool(plan), "missing original plan")
        for row in plan:
            check(
                row,
                splits=plan[-1]["split"] + 1,
                files=sum(other["split"] == row["split"] for other in plan),
            )
    require(
        not pending and batches,
        "incomplete snapshot or unconsumed decode",
    )
    require(sorted(batches) == collected, "GPU scan and collector batch IDs differ")
    selector = "" if latest else f", snapshot_from_id={snapshot}"
    quoted = str(table).replace("'", "''")
    sql = f"SELECT id, amount FROM paimon_scan('{quoted}'{selector})"
    check(
        end,
        event="complete",
        execution_id=execution,
        pid=pid,
        query_id=query,
        sql=sql,
        gpu=True,
        rows=count,
        raw_batches=len(batches),
        fallbacks=0,
        cpu_scans=0,
        non_raw_batches=0,
        arrow_imports=0,
    )


def check_run(trace, sdk, receipts, warehouse, pid, *, plans=None):
    """Without pre-packing plans, validate file coverage only, not SDK boundaries."""
    ready, end = records(sdk)
    check(ready, event="ready", pid=pid)
    check(end, event="end", pid=pid, attempts=0, batches=0, rows=0)
    check_route(trace, receipts, warehouse, pid, plans=plans, descriptor=False)


def check_route(trace, receipts, warehouse, pid, *, descriptor, plans=None):
    """Check all statement windows independently of process-wide instrumentation."""
    if plans is not None:
        require(plans.keys() == receipts.keys() - {"forced-cpu"}, "plan coverage")
    require(
        set(receipts) in ({"gpu", "forced-cpu"}, {"history", "history-latest-control"}),
        "missing or unexpected statement receipt",
    )
    cases = json.loads(Path(__file__).with_name("expectations.json").read_bytes())[
        "cases"
    ]
    windows = []
    queries = set()
    for name, receipt in receipts.items():
        snapshot = 1 if name == "history" else 2
        key = "append_a" if snapshot == 1 else "append_b"
        (case,) = [c for c in cases if c["id"] == key]
        expected = [
            f"{i},{amount if amount is not None else 'NULL'}"
            for i, amount in case["rows"]
        ]
        require(
            re.findall(r"^observed_row=(.*)$", receipt, re.M) == expected,
            "wrong SQL rows",
        )
        require(
            re.findall(r"^process_id=(.*)$", receipt, re.M) == [str(pid)],
            "wrong SQL PID",
        )
        require("recovery=42 type=BIGINT" in receipt.splitlines(), "missing recovery")
        ((start, stop),) = re.findall(r"^trace_range=(\d+),(\d+)$", receipt, re.M)
        start, stop = int(start), int(stop)
        windows.append((start, stop))
        cpu = name == "forced-cpu"
        ((gpu, tasks),) = re.findall(
            r" gpu_execution=([01]) fallback=false .* gpu_task_starts=(\d+)$",
            receipt,
            re.M,
        )
        require(
            int(gpu) == (not cpu) and (int(tasks) > 0) == (not cpu),
            "wrong GPU activity",
        )
        collected = [
            int(x) for x in re.findall(r"^collector_input=(.*)$", receipt, re.M)
        ]
        require(
            len(collected) == int(tasks), "expected one collected batch per scan task"
        )
        if cpu:
            require(
                not collected and "gpu_device=" not in receipt,
                "CPU received GPU batches",
            )
            require(
                start == stop
                and "cpu_binding=authenticated-and-delegated gpu_qualification=cpu_route_rejection"
                in receipt.splitlines(),
                "missing forced CPU rejection",
            )
        else:
            if plans is not None:
                require(isinstance(plans[name], list) and plans[name], "missing plan")
            ((device, execution),) = re.findall(
                r"^gpu_device=(\d+) execution_id=([1-9]\d*)$", receipt, re.M
            )
            events = records(trace[start:stop])
            query = number(events[0], "query_id", 1)
            require(query not in queries, "replayed query")
            queries.add(query)
            check_execution(
                events,
                warehouse / "reference.db/append_basic",
                snapshot,
                name == "history-latest-control",
                pid,
                int(device),
                int(execution),
                len(expected),
                collected,
                plans[name] if plans is not None else None,
                descriptor=descriptor,
            )
    cursor = 0
    for start, stop in sorted(windows):
        require(cursor == start <= stop, "unattributed or overlapping trace")
        cursor = stop
    require(cursor == len(trace) > 0, "missing or extra trace")
