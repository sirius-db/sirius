# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Protocol fixtures only. The CLI tests also exercise the post-exit SDK gate."""

import json
import os
from pathlib import Path
import unittest

import direct_decode
from direct_decode import FILES, check_route, check_run


def encode(events):
    return b"".join(json.dumps(e).encode() + b"\n" for e in events)


def sample(table, pid, snapshot=2, latest=False):
    scan = dict(pid=pid, scan_id=1, snapshot_id=snapshot)
    group = dict(
        **scan, split_index=0, first_file=0, files=snapshot, contract=1, unit=0
    )
    selector = "" if latest else f", snapshot_from_id={snapshot}"
    return [
        dict(
            **scan,
            event="bind",
            query_id=1,
            table=str(table),
            branch="main",
            schema_id=0,
            field_ids=[0, 1],
        ),
        *(
            dict(
                **group,
                event="decode",
                file_index=i,
                rows=rows,
                path=str(table / "bucket-0" / file),
                field_ids=[0, 1],
                row_groups=[0],
                device=0,
                stream_joined=True,
                backend="cudf",
            )
            for i, (file, rows) in enumerate(FILES[:snapshot])
        ),
        dict(
            **group,
            event="consume",
            query_id=1,
            operator="GPU_SCAN",
            input="scheduled_group",
            rows=2 + snapshot,
            batch_id=0,
        ),
        dict(
            pid=pid,
            event="complete",
            query_id=1,
            execution_id=2,
            gpu=True,
            rows=2 + snapshot,
            sql=f"SELECT id, amount FROM paimon_scan('{table}'{selector})",
            budgets=[dict(scan_id=1, sdk_current_bytes=0)],
            raw_batches=1,
            fallbacks=0,
            cpu_scans=0,
            arrow_imports=0,
            non_raw_batches=0,
        ),
    ]


def fixture(root, pid, history=False, mutate=None):
    trace = b""
    sdk = [
        dict(event="ready", pid=pid),
        dict(event="end", pid=pid, attempts=0, batches=0, rows=0),
    ]
    receipts = {}
    names = ("history", "history-latest-control") if history else ("forced-cpu", "gpu")
    for name in names:
        gpu = name != "forced-cpu"
        start = len(trace)
        if gpu:
            events = sample(
                root / "reference.db/append_basic",
                pid,
                1 if name == "history" else 2,
                name == "history-latest-control",
            )
            if name == "history-latest-control":
                for record in events:
                    if "query_id" in record:
                        record["query_id"] = 2
            if mutate is not None:
                mutate(events)
            trace += encode(events)
        receipts[name] = (
            f"trace_range={start},{len(trace)}\n"
            f"query_ordinal=6 planning_generation=6 gpu_execution={int(gpu)} fallback=false window_tasks_started_before=0 window_tasks_started_after={int(gpu)} gpu_task_starts={int(gpu)}\n"
            "observed_row=1,10.00\nobserved_row=1,10.00\nobserved_row=2,NULL\n"
            + ("observed_row=3,5.00\n" if name != "history" else "")
            + (
                "snapshot_1_oracle=typed_result_mismatch\n"
                if name == "history-latest-control"
                else ""
            )
            + f"recovery=42 type=BIGINT\nprocess_id={pid}\n"
            + (
                "collector_input=0\ngpu_device=0 execution_id=2\n"
                if gpu
                else "cpu_binding=authenticated-and-delegated gpu_qualification=cpu_route_rejection\n"
            )
        )
    return trace, encode(sdk), receipts


def descriptor_events(events):
    totals = {e["unit"]: e["rows"] for e in events if e["event"] == "consume"}
    events[0].update(
        handle_share=events[0]["snapshot_id"],
        scan_count=1,
        dv_scans=0,
        partition_equals={},
        partition_pruned_empty=False,
        planned_files=events[0]["snapshot_id"],
        planned_splits=1,
        sdk_plan_bytes=1,
        sdk_plan_peak_bytes=2,
        sdk_pool_bytes=3,
    )
    for event in events:
        if event["event"] == "decode":
            event.update(
                source_split_index=0,
                source_file_index=event["file_index"],
                file_rows=event["rows"],
            )
            if event["file_index"] == event["first_file"]:
                event.update(
                    selected_rows=totals[event["unit"]],
                    decoded_rows=totals[event["unit"]],
                    handle_share=events[0]["handle_share"],
                    group_row_groups=event["files"],
                )
    events[-1].update(budgets=[dict(scan_id=1, sdk_current_bytes=0, sdk_peak_bytes=2)])


def write_fixture(history, *, descriptor=False):
    trace, sdk, receipts = fixture(
        Path(os.environ["SIRIUS_METADATA_TEST_WAREHOUSE"]),
        os.getpid(),
        history,
        mutate=descriptor_events if descriptor else None,
    )
    path = Path(os.environ["SIRIUS_PAIMON_TRACE"])
    path.write_bytes(trace)
    if not descriptor:
        path.with_suffix(".sdk").write_bytes(sdk)
    for name, receipt in receipts.items():
        directory = Path(os.environ["SIRIUS_PAIMON_E2E_ARTIFACTS"]) / name
        directory.mkdir(exist_ok=True)
        (directory / "result.txt").write_text(receipt)


class DecodeTests(unittest.TestCase):
    def test_append_join_requires_both_scan_routes(self):
        table = Path("/warehouse/reference.db/append_basic")
        left = sample(table, 1)
        right = sample(table, 1, snapshot=1)
        for events in (left, right):
            descriptor_events(events)
        for event in right:
            if "scan_id" in event:
                event["scan_id"] = 2
            if "contract" in event:
                event["contract"] = 2
        left[1]["device_read_bytes"] = 1
        right[-2]["batch_id"] = 1
        right[-1]["budgets"][0]["scan_id"] = 2
        for events in (left, right):
            events[0]["scan_count"] = 2
        end = left[-1]
        end["budgets"].extend(right[-1]["budgets"])
        end.update(
            rows=6,
            raw_batches=2,
            sql=(
                "SELECT b.id, a.id AS old_id, a.amount AS old_amount, b.amount AS new_amount "
                f"FROM paimon_scan('{table}', snapshot_from_id=2) b LEFT JOIN "
                f"paimon_scan('{table}', snapshot_from_id=1) a ON a.id = b.id;"
            ),
        )
        events = [right[0], left[0], left[1], *right[1:-1], *left[2:]]

        def verify(records):
            direct_decode.check_append_join(
                encode(records), table, 1, 0, 2, {1: [1], 2: [0]}
            )

        verify(events)
        for index, changes in (
            (0, dict(partition_pruned_empty=True)),
            (0, dict(query_id=2)),
            (1, dict(snapshot_id=1)),
            (2, dict(scan_id=2)),
            (2, dict(accepted_files=1)),
            (2, dict(selected_rows=3)),
            (3, dict(decoded_rows=0)),
            (2, dict(prepare_task=99)),
            (2, dict(device_read_bytes=0)),
            (2, dict(query_id=9)),
            (3, dict(backend="cpu")),
            (4, dict(scan_id=1)),
            (4, dict(batch_id=0)),
            (-1, dict(budgets=end["budgets"][:1])),
            (-1, dict(arrow_imports=1)),
            (-1, dict(cpu_scans=1)),
            (-1, dict(fallbacks=1)),
            (-1, dict(sql=right[-1]["sql"])),
        ):
            with self.subTest(index=index, changes=changes), self.assertRaises(
                ValueError
            ):
                bad = events.copy()
                bad[index] = {**bad[index], **changes}
                verify(bad)
        with self.assertRaises(ValueError):
            verify([left[0], *left[1:]])
        with self.assertRaises(ValueError):
            direct_decode.check_append_join(
                encode(events), table, 1, 0, 2, {1: [0], 2: [1]}
            )

    def test_descriptor_routes(self):
        root = Path("/warehouse")
        for history in (False, True):
            trace, _, receipts = fixture(root, 1, history, descriptor_events)
            check_route(trace, receipts, root, 1, descriptor=True)
            for before, after in (
                (b'"planned_files": 2', b'"planned_files": 1'),
                (b'"decoded_rows": 4', b'"decoded_rows": 0'),
                (b'"planned_splits": 1', b'"planned_splits": 2'),
                (b'"sdk_plan_bytes": 1', b'"sdk_plan_bytes": 0'),
                (b'"sdk_current_bytes": 0', b'"sdk_current_bytes": false'),
                (b'"sdk_peak_bytes": 2', b'"sdk_peak_bytes": 4'),
                (b'"source_file_index": 1', b'"source_file_index": 0'),
                (b'"cudf"', b'"cpu"'),
                (b'"GPU_SCAN"', b'"CPU_SCAN"'),
                (b'"fallbacks": 0', b'"fallbacks": 1'),
                (b'"arrow_imports": 0', b'"arrow_imports": 1'),
                (b'"cpu_scans": 0', b'"cpu_scans": 1'),
            ):
                with self.subTest(history=history, before=before):
                    bad = trace.replace(before, after, 1)
                    self.assertNotEqual(trace, bad)
                    with self.assertRaises(ValueError):
                        check_route(bad, receipts, root, 1, descriptor=True)
            with self.assertRaisesRegex(ValueError, "wrong SQL rows"):
                check_route(
                    trace,
                    {k: v.replace("2,NULL", "2,0") for k, v in receipts.items()},
                    root,
                    1,
                    descriptor=True,
                )
            with self.assertRaisesRegex(ValueError, "extra trace"):
                check_route(trace + trace, receipts, root, 1, descriptor=True)

    def test_windows_follow_statement_order(self):
        root = Path("/warehouse")
        for history in (False, True):
            trace, sdk, receipts = fixture(root, 1, history)
            check_run(trace, sdk, dict(reversed(receipts.items())), root, 1)
            first, second = receipts
            cut = int(receipts[first].splitlines()[0].split(",")[1])
            other = len(trace) - cut
            reversed_windows = {
                first: receipts[first].replace(
                    f"trace_range=0,{cut}", f"trace_range={other},{len(trace)}"
                ),
                second: receipts[second].replace(
                    f"trace_range={cut},{len(trace)}", f"trace_range=0,{other}"
                ),
            }
            with self.subTest(history=history), self.assertRaisesRegex(
                ValueError, "statement order"
            ):
                check_run(trace[cut:] + trace[:cut], sdk, reversed_windows, root, 1)

    def test_unfiltered_descriptor_inputs(self):
        root = Path("/warehouse")
        for index, field, value in (
            (0, "scan_count", 2),
            (0, "scan_count", True),
            (0, "dv_scans", 1),
            (0, "partition_equals", {"0": 1}),
            (0, "partition_pruned_empty", True),
            (2, "partition", [{"field_id": 0, "value": 1}]),
            (2, "file_rows", 9),
            (1, "selected_rows", 3),
            (1, "decoded_rows", 4.0),
            (2, "selected_rows", 4),
            (2, "decoded_rows", 4),
            (3, "selected_rows", 4),
            (1, "device_read_bytes", 0),
            (1, "device_read_bytes", False),
            (2, "device_read_bytes", 1),
            (1, "handle_share", 1),
            (1, "group_row_groups", 1),
            (2, "group_row_groups", 2),
        ):
            with self.subTest(field=field, value=value):

                def corrupt(events):
                    descriptor_events(events)
                    events[index][field] = value

                trace, _, receipts = fixture(root, 1, mutate=corrupt)
                with self.assertRaisesRegex(ValueError, field):
                    check_route(trace, receipts, root, 1, descriptor=True)

    def test_descriptor_requires_both_group_totals(self):
        root = Path("/warehouse")
        for fields in (
            ("selected_rows",),
            ("decoded_rows",),
            ("selected_rows", "decoded_rows"),
        ):

            def omit(events):
                descriptor_events(events)
                for field in fields:
                    del events[1][field]

            trace, _, receipts = fixture(root, 1, mutate=omit)
            with self.subTest(fields=fields), self.assertRaisesRegex(
                ValueError, "group totals"
            ):
                check_route(trace, receipts, root, 1, descriptor=True)

    def test_instrumented_trace_cannot_contradict_scan(self):
        root = Path("/warehouse")
        check_run(
            *fixture(
                root, 1, mutate=lambda es: es[1].update(selected_rows=4, decoded_rows=4)
            ),
            root,
            1,
        )
        for index, changes in (
            (0, dict(scan_count=2)),
            (0, dict(partition_pruned_empty=True)),
            (0, dict(planned_files=0)),
            (1, dict(file_rows=999)),
            (1, dict(selected_rows=4)),
            (1, dict(decoded_rows=4)),
            (1, dict(selected_rows=4, decoded_rows=0)),
            (1, dict(selected_rows=3, decoded_rows=4)),
            (1, dict(device_read_bytes=0)),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_run(
                    *fixture(
                        root, 1, mutate=lambda events: events[index].update(changes)
                    ),
                    root,
                    1,
                )

    def test_group_metrics_follow_bind_even_when_decodes_reordered(self):
        root = Path("/warehouse")

        def omit_metrics(events):
            descriptor_events(events)
            del events[1]["handle_share"], events[1]["group_row_groups"]
            events[1], events[2] = events[2], events[1]

        def disabled(events):
            omit_metrics(events)
            events[0]["handle_share"] = 0

        trace, _, receipts = fixture(root, 1, mutate=disabled)
        check_route(trace, receipts, root, 1, descriptor=True)
        trace, _, receipts = fixture(root, 1, mutate=omit_metrics)
        with self.assertRaisesRegex(ValueError, "handle_share"):
            check_route(trace, receipts, root, 1, descriptor=True)

    def test_wrong_or_incomplete_route(self):
        root = Path("/warehouse")
        for index, key, value in [
            (0, "schema_id", False),
            (0, "snapshot_id", 1),
            (0, "table", "elsewhere"),
            (0, "field_ids", [1]),
            (0, "optimized_field_ids", [1, 0]),
            (1, "has_dv", True),
            (1, "deleted_rows", 3),
            (1, "excluded_rows", 1),
            (1, "excluded_positions", [0]),
            (1, "backend", "arrow"),
            (1, "row_groups", []),
            (1, "file_index", 1),
            (1, "stream_joined", 1),
            (1, "device", 3),
            (1, "rows", 3.0),
            (1, "path", "other"),
            (1, "pid", 2),
            (2, "contract", 9),
            (2, "field_ids", [False, 1]),
            (2, "rows", 0),
            (2, "scan_id", 2),
            (3, "query_id", 9),
            (3, "batch_id", 2**64 - 1),
            (3, "rows", 3),
            (3, "operator", "CPU_SCAN"),
            (3, "unit", 1),
            (4, "execution_id", 3),
            (4, "gpu", False),
            (4, "sql", "SELECT 1"),
            (4, "rows", 3),
            (4, "budgets", [dict(scan_id=1, sdk_current_bytes=1)]),
            (4, "raw_batches", 0),
            (4, "cpu_scans", 1),
            (4, "fallbacks", 1),
            (4, "arrow_imports", 1),
            (4, "non_raw_batches", 1),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_run(
                    *fixture(
                        root,
                        1,
                        mutate=lambda es, i=index, k=key, v=value: es[i].update({k: v}),
                    ),
                    root,
                    1,
                )
        for mutate in (
            lambda es: es.pop(1),
            lambda es: es.insert(2, es[1]),
            lambda es: es.clear(),
        ):
            with self.assertRaises(ValueError):
                check_run(*fixture(root, 1, mutate=mutate), root, 1)

    def test_source_identity_and_unit_continuity(self):
        root = Path("/warehouse")

        def pack(events):
            for index, event in enumerate(events[1:3]):
                event.update(source_split_index=index, source_file_index=0)

        def cross(events):
            pack(events)
            events[1].update(source_split_index=42, source_file_index=19)

        def skip(events):
            for event in events[1:4]:
                event["unit"] = 1

        check_run(*fixture(root, 1, mutate=pack), root, 1)
        for mutate in (cross, skip):
            with self.assertRaises(ValueError):
                check_run(*fixture(root, 1, mutate=mutate), root, 1)

    def test_source_coordinates_are_bound_to_files(self):
        root = Path("/warehouse")

        def single_descriptor(events):
            for index, event in enumerate(events[1:3]):
                event.update(source_split_index=0, source_file_index=index)
            events[1], events[2] = events[2], events[1]

        def swapped_files(events):
            for key in ("rows", "path"):
                events[1][key], events[2][key] = events[2][key], events[1][key]

        def duplicate_origin(events):
            single_descriptor(events)
            events[1]["source_file_index"] = 0

        def half_origin(events):
            single_descriptor(events)
            del events[2]["source_file_index"]

        for mutate in (swapped_files, duplicate_origin, half_origin):
            with self.subTest(case=mutate.__name__), self.assertRaises(ValueError):
                check_run(*fixture(root, 1, mutate=mutate), root, 1)
        check_run(*fixture(root, 1, mutate=single_descriptor), root, 1)

    def test_same_plan_boundaries_cannot_be_inferred_from_paths(self):
        root = Path("/warehouse")
        table = root / "reference.db/append_basic/bucket-0"

        def run(width, emitted):
            plan = [
                dict(
                    pid=1,
                    scan=1,
                    snapshot=2,
                    split=i // width,
                    file=i % width,
                    files=width,
                    splits=2 // width,
                    route="raw",
                    dv=None,
                    path=str(table / name),
                    rows=rows,
                )
                for i, (name, rows) in enumerate(FILES)
            ]

            def mutate(events):
                if emitted:
                    for i, event in enumerate(events[1:3]):
                        event.update(
                            source_split_index=i // emitted,
                            source_file_index=i % emitted,
                        )

            check_run(*fixture(root, 1, mutate=mutate), root, 1, plans={"gpu": plan})

        for width in (1, 2):
            run(width, width)
            for emitted in (None, 3 - width):
                with self.subTest(width=width, emitted=emitted), self.assertRaises(
                    ValueError
                ):
                    run(width, emitted)

    def test_one_output_per_scan_task(self):
        root = Path("/warehouse")

        def two_groups(events):
            bind, first, second, consume, end = events
            first.update(files=1)
            second.update(files=1, first_file=1, unit=1)
            consume.update(files=1, rows=3)
            events.insert(
                3, {**consume, "unit": 1, "first_file": 1, "rows": 1, "batch_id": 1}
            )
            end["raw_batches"] = 2

        trace, sdk, receipts = fixture(root, 1, mutate=two_groups)
        receipts["gpu"] = receipts["gpu"].replace(
            "gpu_device=", "collector_input=1\ngpu_device="
        )
        with self.assertRaisesRegex(ValueError, "one collected batch"):
            check_run(trace, sdk, receipts, root, 1)
        receipts["gpu"] = receipts["gpu"].replace(
            "after=1 gpu_task_starts=1", "after=2 gpu_task_starts=2"
        )
        check_run(trace, sdk, receipts, root, 1)

        # Two leaders, consumed in reverse order. True compares equal to 1.
        events = direct_decode.records(trace)
        descriptor_events(events)

        def verify():
            raw = encode(events)
            gpu = receipts["gpu"].replace(
                f"trace_range=0,{len(trace)}", f"trace_range=0,{len(raw)}"
            )
            check_route(raw, {**receipts, "gpu": gpu}, root, 1, descriptor=True)

        verify()
        for field in ("selected_rows", "decoded_rows"):
            events[2][field] = True
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                verify()
            events[2][field] = 1

    def test_torn_records_cannot_qualify(self):
        root = Path("/warehouse")
        trace, sdk, receipts = fixture(root, 1)
        first = trace.index(b"\n")
        # Preserve the receipt length. A size mismatch alone must not catch this.
        for corrupted in (
            trace[:first] + b" " + trace[first + 1 :],
            trace[:-1] + b" ",
            trace[:16] + b"\n" + trace[17:],
        ):
            with self.assertRaises(ValueError):
                check_run(corrupted, sdk, receipts, root, 1)

    def test_matching_but_overflowing_gpu_identity(self):
        root = Path("/warehouse")
        for device, execution in ((2**64, 2), (0, 2**64)):

            def corrupt(events):
                for event in events:
                    if event["event"] == "decode":
                        event["device"] = device
                events[-1]["execution_id"] = execution

            trace, sdk, receipts = fixture(root, 1, mutate=corrupt)
            receipts["gpu"] = receipts["gpu"].replace(
                "gpu_device=0 execution_id=2",
                f"gpu_device={device} execution_id={execution}",
            )
            with self.subTest(device=device, execution=execution), self.assertRaises(
                ValueError
            ):
                check_run(trace, sdk, receipts, root, 1)

    def test_conflicting_route_receipts(self):
        root = Path("/warehouse")
        trace, _, receipts = fixture(root, 1, mutate=descriptor_events)
        for ending in ("", "\vgarbage\n", "\nfallback\n"):
            with self.subTest(ending=ending), self.assertRaisesRegex(
                ValueError, "receipt"
            ):
                check_route(
                    trace,
                    {**receipts, "gpu": receipts["gpu"][:-1] + ending},
                    root,
                    1,
                    descriptor=True,
                )
        for name, extra in (
            ("gpu", receipts["forced-cpu"].splitlines()[-1]),
            ("forced-cpu", "cpu_binding=failed"),
            ("forced-cpu", "execution_id=2"),
            ("gpu", "trace_range=bad"),
            ("forced-cpu", "gpu_execution=1 fallback=true"),
            ("gpu", "recovery=0 type=BIGINT"),
            ("forced-cpu", "gpu_task_starts=1"),
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                check_route(
                    trace,
                    {**receipts, name: receipts[name] + extra + "\n"},
                    root,
                    1,
                    descriptor=True,
                )
        for before, after in (
            ("ordinal=6", "ordinal=0"),
            ("generation=6", f"generation={2**64}"),
            ("starts=0", "starts=０"),
        ):
            with self.subTest(after=after), self.assertRaises(ValueError):
                cpu = receipts["forced-cpu"].replace(before, after)
                check_route(
                    trace, {**receipts, "forced-cpu": cpu}, root, 1, descriptor=True
                )
        cpu = receipts["forced-cpu"].replace("after=0", "after=1")
        with self.assertRaises(ValueError):
            check_route(
                trace, {**receipts, "forced-cpu": cpu}, root, 1, descriptor=True
            )

    def test_process_and_receipt_integrity(self):
        root = Path("/warehouse")
        trace, sdk, receipts = fixture(root, 1)
        for replacement in (
            "",
            "collector_input=1",
            "collector_input=0\ncollector_input=0",
        ):
            with self.assertRaises(ValueError):
                check_run(
                    trace,
                    sdk,
                    {
                        **receipts,
                        "gpu": receipts["gpu"].replace(
                            "collector_input=0", replacement
                        ),
                    },
                    root,
                    1,
                )
        with self.assertRaises(ValueError):
            check_run(trace, sdk, {"gpu": receipts["gpu"]}, root, 1)
        for bad in [
            sdk.splitlines(keepends=True)[0],  # quick_exit skips the SDK destructor
            sdk.replace(b'"pid": 1', b'"pid": 2', 1),
            sdk.replace(b'"event": "end", "pid": 1', b'"event": "end", "pid": 2'),
            sdk[:-1],
            sdk + sdk,
            sdk.replace(b'"pid": 1', b'"pid": true'),
            sdk.replace(b'"rows": 0', b'"rows": 1, "rows": 0'),
            *(
                sdk.replace(key + b'": 0', key + b'": 1')
                for key in (b"rows", b"attempts", b"batches")
            ),
        ]:
            with self.assertRaises(ValueError):
                check_run(trace, bad, receipts, root, 1)
        for before, after in [
            ("10.00", "10.0"),
            ("10.00", "10.01"),
            ("recovery=42", "recovery=0"),
            ("cpu_route_rejection", "error"),
            ("starts=0", "starts=1"),
        ]:
            with self.assertRaises(ValueError):
                check_run(
                    trace,
                    sdk,
                    {
                        **receipts,
                        "forced-cpu": receipts["forced-cpu"].replace(before, after),
                    },
                    root,
                    1,
                )
