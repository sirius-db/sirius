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


def check_scan(
    bind, work, budget, table, snapshot, pid, device, *, scans, descriptor, plan=None
):
    """Match each scheduled file group exactly once, before consumption."""
    require(len(work) >= 2, "incomplete execution")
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
    require(type(device) is int and 0 <= device < 2**64, "invalid GPU device")
    handles = number(bind, "handle_share") if descriptor else 0
    origins = {}
    explicit = None
    pending = {}
    batches = set()
    used = set()
    contract = number(work[0], "contract", 1)
    for event in work:
        check(event, pid=pid, scan_id=scan, snapshot_id=snapshot, contract=contract)
        if "query_id" in event:
            check(event, query_id=query)
        split = number(event, "split_index")
        first = number(event, "first_file")
        size = number(event, "files", 1)
        unit = number(event, "unit")
        key = split, first, size, unit
        require(unit not in used, "reused decode unit")
        if event["event"] != "decode" or event["file_index"] != first:
            require(
                "selected_rows" not in event and "decoded_rows" not in event,
                "selected_rows or decoded_rows outside group leader",
            )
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
            # No pruning or deletes. Each inventory file has exactly one row group.
            require("partition" not in event, "unexpected partition on append scan")
            if descriptor or "file_rows" in event:
                check(event, file_rows=rows)
            # An explicit zero denotes a fully pruned group. The general
            # decoder can omit this group-level measurement altogether.
            if "device_read_bytes" in event:
                require(index == first, "device_read_bytes outside group leader")
                number(event, "device_read_bytes", 1)
            if "prepare_task" in event:
                check(event, prepare_task=unit)
            if "accepted_files" in event:
                require(index == first, "accepted_files outside group leader")
                check(event, accepted_files=size)
            if descriptor:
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
            pending.setdefault(key, {})[index] = event
        else:
            require(
                key in pending and len(pending[key]) == size, "incomplete decode group"
            )
            # These append queries have no reader filter. The first file carries
            # both group totals, even when its decode record arrives out of order.
            group = pending.pop(key)
            rows = sum(file["rows"] for file in group.values())
            leader = group[first]
            if descriptor or "selected_rows" in leader or "decoded_rows" in leader:
                require(
                    "selected_rows" in leader and "decoded_rows" in leader,
                    "missing decode group totals",
                )
                check(leader, selected_rows=rows, decoded_rows=rows)
            check(
                event,
                event="consume",
                query_id=query,
                operator="GPU_SCAN",
                input="scheduled_group",
                rows=rows,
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
    check(budget, scan_id=scan, sdk_current_bytes=0)
    # Older instrumented producers omit descriptor fields. A supplied
    # declaration must still agree with the same physical inventory.
    declarations = dict(
        scan_count=scans,
        dv_scans=0,
        partition_equals={},
        partition_pruned_empty=False,
        planned_files=len(inventory),
        planned_splits=origins[physical[-1]][0][0] + 1,
    )
    if descriptor:
        require(explicit, "missing descriptor source coordinates")
        check(bind, **declarations)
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
    else:
        check(bind, **{k: v for k, v in declarations.items() if k in bind})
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
    return contract, batches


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
    bind, *work, end = events
    (budget,) = end["budgets"]
    _, batches = check_scan(
        bind,
        work,
        budget,
        table,
        snapshot,
        pid,
        device,
        scans=1,
        descriptor=descriptor,
        plan=plan,
    )
    require(sorted(batches) == collected, "GPU scan and collector batch IDs differ")
    selector = "" if latest else f", snapshot_from_id={snapshot}"
    quoted = str(table).replace("'", "''")
    sql = f"SELECT id, amount FROM paimon_scan('{quoted}'{selector})"
    check_complete(end, pid, bind["query_id"], execution, sql, count, batches)


def check_complete(end, pid, query, execution, sql, count, batches):
    require(type(execution) is int and 0 < execution < 2**64, "invalid execution ID")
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


def check_append_join(trace, table, pid, device, execution, scan_batches):
    """Check the two-snapshot LEFT JOIN trace against independent batch IDs by snapshot.

    This only checks the native trace. The caller must verify the measured GPU
    window, typed rows and settings separately. No SDK reader count is inferred.
    """
    first, second, *work, end = records(trace)
    binds = (first, second)
    require(all(b["event"] == "bind" for b in binds), "missing join input")
    snapshots = {number(b, "snapshot_id") for b in binds}
    require(
        snapshots == {1, 2} == scan_batches.keys()
        and all(type(s) is int for s in scan_batches),
        "wrong join snapshots",
    )
    scans = {number(b, "scan_id", 1) for b in binds}
    require(
        len(scans) == 2 and all(number(e, "scan_id") in scans for e in work),
        "foreign or duplicate scan",
    )
    budgets = {number(b, "scan_id"): b for b in end["budgets"]}
    require(len(end["budgets"]) == 2 and budgets.keys() == scans, "wrong join budgets")
    query = number(first, "query_id", 1)
    batches = set()
    contracts = set()
    for bind in binds:
        check(bind, query_id=query)
        scan = bind["scan_id"]
        snapshot = bind["snapshot_id"]
        contract, owned = check_scan(
            bind,
            [e for e in work if e["scan_id"] == scan],
            budgets[scan],
            table,
            snapshot,
            pid,
            device,
            scans=len(binds),
            descriptor=True,
        )
        require(
            contract not in contracts and batches.isdisjoint(owned),
            "shared scan contract or batch",
        )
        contracts.add(contract)
        expected = scan_batches[snapshot]
        require(
            all(type(batch) is int for batch in expected)
            and sorted(expected) == sorted(owned),
            "GPU scan batches belong to a different input",
        )
        batches.update(owned)

    quoted = str(table).replace("'", "''")
    sql = (
        "SELECT b.id, a.id AS old_id, a.amount AS old_amount, b.amount AS new_amount "
        f"FROM paimon_scan('{quoted}', snapshot_from_id=2) b LEFT JOIN "
        f"paimon_scan('{quoted}', snapshot_from_id=1) a ON a.id = b.id;"
    )
    # Four matches for key 1, one for key 2 and one unmatched key 3.
    check_complete(end, pid, query, execution, sql, 6, batches)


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
    order = (
        ("forced-cpu", "gpu")
        if "gpu" in receipts
        else ("history", "history-latest-control")
    )
    require(set(receipts) == set(order), "missing or unexpected statement receipt")
    cases = json.loads(Path(__file__).with_name("expectations.json").read_bytes())[
        "cases"
    ]
    cursor = 0
    queries = set()
    for name in order:
        receipt = receipts[name]
        require(receipt.endswith("\n"), "truncated receipt")
        snapshot = 1 if name == "history" else 2
        key = "append_a" if snapshot == 1 else "append_b"
        (case,) = [c for c in cases if c["id"] == key]
        expected = [
            f"observed_row={i},{amount if amount is not None else 'NULL'}"
            for i, amount in case["rows"]
        ]
        bounds, activity, *facts, outcome = receipt[:-1].split("\n")
        # Only the numeric ToString() rendering between activity and the
        # first observed row can contain display lines without '='.
        first = next((i for i, line in enumerate(facts) if "=" in line), len(facts))
        facts = facts[first:]
        window = re.fullmatch(r"trace_range=(\d+),(\d+)", bounds, re.ASCII)
        require(window, "invalid trace range")
        start, stop = map(int, window.groups())
        require(start == cursor <= stop, "trace range violates statement order")
        cursor = stop
        cpu = name == "forced-cpu"
        stats = re.fullmatch(
            r"query_ordinal=([1-9]\d*) planning_generation=(\d+) gpu_execution=([01]) fallback=false "
            r"window_tasks_started_before=(\d+) window_tasks_started_after=(\d+) gpu_task_starts=(\d+)",
            activity,
            re.ASCII,
        )
        require(stats, "invalid SQL activity")
        values = tuple(map(int, stats.groups()))
        require(max(values) < 2**64, "SQL activity counter overflow")
        _, _, gpu, before, after, tasks = values
        require(
            gpu == (not cpu) and (tasks > 0) == (not cpu) and after - before == tasks,
            "wrong GPU activity",
        )
        rows = expected.copy()
        if name == "history-latest-control":
            rows.append("snapshot_1_oracle=typed_result_mismatch")
        rows.extend(["recovery=42 type=BIGINT", f"process_id={pid}"])
        require(facts[: len(rows)] == rows, "wrong SQL rows, control, recovery or PID")
        inputs = facts[len(rows) :]
        require(
            len(inputs) == tasks,
            "expected one collected batch per scan task in receipt",
        )
        if cpu:
            require(
                start == stop
                and outcome
                == "cpu_binding=authenticated-and-delegated gpu_qualification=cpu_route_rejection",
                "missing forced CPU rejection",
            )
        else:
            if plans is not None:
                require(isinstance(plans[name], list) and plans[name], "missing plan")
            require(
                all(
                    re.fullmatch(r"collector_input=\d+", line, re.ASCII)
                    for line in inputs
                ),
                "invalid collector input",
            )
            collected = [int(line.split("=")[1]) for line in inputs]
            destination = re.fullmatch(
                r"gpu_device=(\d+) execution_id=([1-9]\d*)", outcome, re.ASCII
            )
            require(destination, "invalid GPU receipt outcome")
            device, execution = destination.groups()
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
    require(cursor == len(trace) > 0, "missing or extra trace")
