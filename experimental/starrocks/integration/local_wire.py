"""Thrift identity, physical plan and report evidence for local runs."""

import json
import re
import struct
from textwrap import dedent
from uuid import UUID


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def native_uint(value, *, bits=64):
    """Native hooks emit canonical decimal fields. Never repair a malformed ID."""
    require(
        re.fullmatch(r"0|[1-9][0-9]*", value) and int(value) < 1 << bits,
        "invalid unsigned native field",
    )
    return int(value)


def check_reply(fields):
    # Receipt::written includes both fields even on rejected deployments.
    # Dropping the tail could hide a second event glued to a torn reply.
    require(len(fields) == 8, "incomplete or concatenated RPC reply")
    peer, correlation = fields[-2:]
    addr = re.fullmatch(r"127\.0\.0\.1:([1-9][0-9]*)", peer)
    require(addr and int(addr[1]) < 65536, "invalid RPC peer")
    match = re.fullmatch(r"None|Some\((0|-?[1-9][0-9]*)\)", correlation)
    require(
        match and (match[1] is None or -(2**63) <= int(match[1]) < 2**63),
        "invalid RPC correlation",
    )


def wire_ids(text, field):
    pairs = re.findall(rf"\b{field}: TUniqueId {{\s*hi: (-?\d+),\s*lo: (-?\d+),", text)
    try:
        return [
            str(UUID(bytes=struct.pack(">qq", int(hi), int(lo)))) for hi, lo in pairs
        ]
    except struct.error as exc:
        raise ValueError("invalid Thrift ID") from exc


def _blocks(text, name):
    # Rust's pretty Debug output closes a struct/map at its opening indent.
    pattern = rf"(?ms)^([ \t]*){name} \{{\n(.*?)^\1\}},"
    return [body for _, body in re.findall(pattern, text)]


def _one(text, field):
    matches = re.findall(rf"(?m)^\s*{field},", text)
    require(len(matches) == 1, f"missing or ambiguous plan field: {field}")
    return matches[0]


def _struct(text, name):
    blocks = _blocks(text, name)
    require(len(blocks) == 1, f"expected one {name}")
    return blocks[0]


def _optional(text, field, value):
    # A missing field is different from an explicit Thrift None. Only
    # recognize the value shapes supported by this local CN profile.
    return _one(text, rf"{field}: (?:None|Some\(\s*({value}),\s*\))") or None


def _result_sink(sink):
    require(
        _one(sink, r"type_: TDataSinkType\(\s*(\d+),\s*\)") == "1", "not a result sink"
    )
    # Missing nested detail defaults to MySQL text mode on this CN.
    if re.search(r"(?m)^\s*result_sink: None,", sink):
        require("TResultSink {" not in sink, "ambiguous result sink")
        return
    require(
        re.search(r"result_sink: Some\(\s*TResultSink \{", sink), "missing result sink"
    )
    result = _struct(sink, "TResultSink")
    _optional(result, "type_", r"TResultSinkType\(\s*0,\s*\)")
    _optional(result, "is_binary_row", "false")


def _exchange_input(node):
    exchange = _struct(node, "TExchangeNode")
    _one(exchange, "sort_info: (None)")
    _optional(exchange, "offset", "0")
    partition = _optional(exchange, "partition_type", r"TPartitionType\(\s*[02],\s*\)")
    return re.search(r"\d", partition)[0] if partition else None


def _stream_sink(sink, edge, partition):
    # Single-target hash and unpartitioned transfers are the two local
    # Gather layouts accepted by the CN. Merge and pushed limits change it.
    require(
        _one(sink, r"type_: TDataSinkType\(\s*(\d+),\s*\)") == "0"
        and re.search(r"(?m)^\s*stream_sink: Some\(\s*TDataStreamSink \{", sink),
        "not a stream sink",
    )
    stream = _struct(sink, "TDataStreamSink")
    require(int(_one(stream, r"dest_node_id: (\d+)")) == edge, "wrong edge")
    output = _struct(stream, "output_partition: TDataPartition")
    kind = _one(output, r"type_: TPartitionType\(\s*([02]),\s*\)")
    require(partition in (None, kind), "inconsistent Exchange partition")
    _optional(stream, "is_merge", "false")
    _optional(stream, "output_columns", r"\[\]")
    _optional(stream, "limit", r"-[1-9]\d*")


def _assigned_ranges(group):
    flag = r"(None|Some\(\s*(?:true|false),?\s*\))"
    require("true" not in _one(group, "has_more: " + flag), "incremental scan")
    if "true" in _one(group, "empty: " + flag):
        return []
    scans = _blocks(group, "scan_range: TScanRange")
    require(len(scans) == 1, "missing or ambiguous scan range")
    brokers = _blocks(scans[0], "TBrokerScanRange")
    require(
        len(brokers) == 1
        and re.search(
            r"(?m)^\s*broker_scan_range: Some\(\s*TBrokerScanRange \{", scans[0]
        ),
        "missing broker scan",
    )
    assigned = re.findall(r"(?ms)^([ \t]*)ranges: \[\n(.*?)^\1\],", brokers[0])
    require(len(assigned) == 1, "missing or ambiguous range list")
    descs = _blocks(assigned[0][1], "TBrokerRangeDesc")
    require(
        descs and len(descs) == group.count("TBrokerRangeDesc {"),
        "misplaced broker descriptor",
    )
    return descs


def scan_paths(text):
    """Validate the effective ranges of the single local FILES scan."""
    if not re.search(r"\bTBrokerRangeDesc\b|file_scan_node: Some\(", text):
        return set()
    nodes = [
        node for node in _blocks(text, "TPlanNode") if "file_scan_node: Some(" in node
    ]
    maps = _blocks(text, "per_node_scan_ranges:")
    require(len(nodes) == len(maps) == 1, "expected one file scan and range map")
    node = _one(nodes[0], r"node_id: (\d+)")
    require(
        _one(nodes[0], r"node_type: TPlanNodeType\(\s*(\d+),\s*\)") == "17",
        "wrong file scan node type",
    )
    require(
        re.fullmatch(rf"\s*{node}: \[\n.*\],\s*", maps[0], re.S)
        and re.findall(r"(?m)^\s*(\d+): \[", maps[0]) == [node],
        "wrong scan range owner",
    )
    require(
        re.search(
            r"node_to_per_driver_seq_scan_ranges: (?:None|Some\(\s*\{\},\s*\)),", text
        ),
        "unsupported per-driver scan assignment",
    )
    # Empty placeholders are skipped by the translator. A single CN must
    # own every byte of each fixture, even when FE splits a file into ranges.
    ranges = {}
    groups = _blocks(maps[0], "TScanRangeParams")
    require(len(groups) == text.count("TScanRangeParams {"), "misplaced scan group")
    require(
        sum(group.count("TBrokerRangeDesc {") for group in groups)
        == text.count("TBrokerRangeDesc {"),
        "misplaced scan descriptor",
    )
    for group in groups:
        for desc in _assigned_ranges(group):
            # The local translator only accepts FILE_BROKER / FORMAT_PARQUET.
            require(
                _one(desc, r"file_type: TFileType\(\s*(\d+),\s*\)") == "1"
                and _one(desc, r"format_type: TFileFormatType\(\s*(\d+),\s*\)") == "6",
                "unsupported broker file type or format",
            )
            _optional(desc, "columns_from_path", r"\[\]")
            _optional(desc, "compression_type", r"TCompressionType\(\s*2,\s*\)")
            path = _one(desc, r'path: "(?:file:(?://)?)?(/[^"]+)"')
            start = int(_one(desc, r"start_offset: (\d+)"))
            size = int(_one(desc, r"size: (-?\d+)"))
            total = int(_one(desc, r"file_size: Some\(\s*(\d+),\s*\)"))
            end = total if size == -1 else start + size
            require(
                0 <= start <= end <= total and 0 < total < 2**63,
                "invalid scan interval",
            )
            ranges.setdefault(path, []).append((start, end, total))
    for spans in ranges.values():
        length = spans[0][2]
        cursor = 0
        for start, end, total in sorted(spans):
            require(total == length, "inconsistent file size")
            if start != end:
                require(start == cursor, "gap or overlap in scan ranges")
                cursor = end
        require(cursor == length, "incomplete file coverage")
    return set(ranges)


def verify_plan(trace, instance, dump):
    # The file number locates the diagnostic only. Verify both inner wire IDs.
    match = re.fullmatch(r"Some\((\d+)\)", dump)
    require(match, "missing plan dump")
    index = int(match[1])
    folder = trace.run / "cn-01/fragments-1"
    path = folder / f"fragment-{index:04}.txt"
    text = path.read_text()
    require(
        (folder / f"plan-{index:04}.substrait").stat().st_size, "no translated plan"
    )
    require(wire_ids(text, "query_id") == [trace.query], "wrong RPC query")
    ids = wire_ids(text, "fragment_instance_id")
    require(ids and ids[0] == instance, "wrong RPC instance")
    require(
        re.search(rf"instances_number: Some\(\s*{trace.count},", text),
        "wrong local member count",
    )
    # The fixed FILES statements have one leaf per fragment. The translator
    # applies TPlanNode.limit even when the stream sink has no limit.
    node = _struct(text, "TPlanNode")
    # Nested expressions also have num_children. Match only direct fields.
    fields = dedent(node)
    require(
        re.findall(r"(?m)^num_children: (-?\d+),$", fields) == ["0"],
        "expected a leaf plan",
    )
    limits = re.findall(r"(?m)^limit: (-?\d+),$", fields)
    require(len(limits) == 1 and int(limits[0]) < 0, "unexpected plan node limit")
    receiver = not trace.previous and instance == trace.receiver
    require(
        text.count("exchange_node: Some(") == int(receiver), "unexpected Exchange count"
    )
    require(
        text.count("per_exch_num_senders:") == 1, "missing or duplicate Exchange map"
    )
    if not receiver:
        require(
            re.search(r"(?m)^\s*per_exch_num_senders: \{\},", text),
            "sender count for absent Exchange",
        )
    require(
        re.search(r"output_sink: Some\(\s*TDataSink \{", text), "missing output sink"
    )
    sink = _struct(text, "TDataSink")
    if receiver or trace.previous:
        _result_sink(sink)
    if trace.previous:
        require(
            ids == [instance]
            and scan_paths(text) == {str(trace.data_dir / "probe.parquet")},
            "unrelated probe plan",
        )
    elif receiver:
        require(
            len(ids) == 1
            and re.search(r"(?m)^\s*exchange_node: Some\(\s*TExchangeNode \{", node)
            and _one(node, r"node_type: TPlanNodeType\(\s*(\d+),\s*\)") == "9"
            and not scan_paths(text),
            "not a single Exchange",
        )
        edge = _one(node, r"node_id: (\d+)")
        require(
            _one(text, r"per_exch_num_senders: \{\s*(\d+): 1,\s*\}") == edge,
            "wrong Exchange sender map",
        )
        trace.edge = int(edge)
        trace.partition = _exchange_input(node)
    else:
        require(
            instance == trace.sender and ids[1:] == [trace.receiver],
            "wrong destination",
        )
        _stream_sink(sink, trace.edge, trace.partition)
        require(_one(text, r"sender_id: Some\(\s*(\d+),\s*\)") == "0", "wrong sender")
        count = _one(text, r"num_senders: (None|Some\(\s*\d+,\s*\))")
        require(
            count == "None" or re.fullmatch(r"Some\(\s*1,\s*\)", count),
            "wrong sender count",
        )
        require(
            re.search(
                rf'brpc_server: Some\(\s*TNetworkAddress \{{\s*hostname: "127.0.0.1",\s*port: {trace.port},',
                text,
            ),
            "non-local endpoint",
        )
        require(
            scan_paths(text)
            == {str(trace.data_dir / f"rows{i}.parquet") for i in range(4)},
            "wrong fixture",
        )
    coord = re.search(
        r'\bcoord: Some\(\s*TNetworkAddress \{\s*hostname: "([^"]+)",\s*port: (\d+),',
        text,
    )
    backend = re.search(r"\bbackend_num: Some\(\s*(\d+),", text)
    require(coord and backend, "no FE report route")
    # FE numbers instances from zero. The probe has exactly one instance.
    if trace.previous:
        require(backend[1] == "0", "wrong probe backend number")
    require(
        coord[1] == "127.0.0.1" and int(coord[2]) == trace.fe_port,
        "wrong coordinator",
    )
    trace.wire[instance] = (backend[1], f"{coord[1]}:{coord[2]}")
    require(
        trace.wire[instance] == trace.rpc[trace.query, instance][4:],
        "foreign deployment route",
    )
    trace.plans[instance] = path.name


def report_detail(phase, rest, errors):
    """Consume both Rust Debug fields, including the nested FE message list."""
    text = " ".join(rest)
    detail, end = json.JSONDecoder().raw_decode(text)
    require(
        isinstance(detail, str) and text[end:] == " " + errors,
        "malformed final status detail",
    )
    if phase == "response":
        match = re.fullmatch(r"(0|-?[1-9][0-9]*) (None|Some\((.*)\))", detail)
        require(match and -(2**31) <= int(match[1]) < 2**31, "invalid FE response")
        if match[3] is not None:
            messages = json.loads(match[3])
            require(
                isinstance(messages, list)
                and all(isinstance(m, str) for m in messages),
                "invalid FE messages",
            )
        return int(match[1])
    if phase in ("decision", "sending", "sent"):
        require(detail == "-", "unexpected final status detail")


def record_report(
    reports,
    member,
    phase,
    serial,
    n,
    done,
    code,
    rest,
    *,
    failure=None,
    legacy_peer=False,
):
    """Return true only on the first completed Thrift flush of this decision."""
    if failure:
        # Older CNs cancelled peers. Newer ones propagate the query failure.
        cause = failure if code == "6" else None
        if legacy_peer and code == "1":
            cause = "peer failed: " + failure
        require(
            done == "true" and cause and " ".join(rest).endswith(f' ["{cause}"]'),
            "wrong final status for gate abort",
        )
    else:
        require(
            done == "true" and code == "0" and rest[-1:] == ["[]"],
            "not a successful final status",
        )
    status = report_detail(phase, rest, json.dumps([cause]) if failure else "[]")
    n = native_uint(n, bits=32)
    if phase == "decision":
        require(member not in reports and n == 0, "duplicate terminal decision")
        reports[member] = dict(
            serial=serial,
            code=code,
            sent=[],
            attempts=[],
            responses=[],
            acknowledged=False,
            errors=[],
            complete=False,
        )
        return
    report = reports[member]
    require(
        serial == report["serial"]
        and code == report["code"]
        and not report["complete"],
        "conflicting or stale final status",
    )
    attempts, sent = report["attempts"], report["sent"]
    if phase == "sending":
        require(
            n == len(attempts) + 1 and n <= 3 and len(report["errors"]) == n - 1,
            "invalid retry",
        )
        attempts.append(n)
        return
    if phase in ("invalid_response", "exhausted"):
        raise ValueError(f"delivery failed for {member}: {phase}")
    require(
        attempts and n == attempts[-1] and n not in report["errors"],
        "unmatched FE call",
    )
    if phase == "transport":
        report["errors"].append(n)
    elif phase == "sent":
        require(n not in sent, "duplicate physical send")
        # A retry does not create another logical milestone.
        sent.append(n)
        return len(sent) == 1
    elif phase == "response":
        require(n in sent, "response without a send")
        report["responses"].append(status)
        report["acknowledged"] = status == 0
        report["complete"] = True
