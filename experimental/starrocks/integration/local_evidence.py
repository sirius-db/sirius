"""The same final checks run after CN shutdown and against an archived run."""

import ast
from io import StringIO
import json
import re

from .evidence import Blocked, check_trace
from .local_trace import Observation, input_dir, records, validate_manifest
from .local_wire import require
from .oracle import compare, mysql_rows


def _statement(run, marker):
    matches = [
        path for path in run.glob("queries/*/query.sql") if marker in path.read_text()
    ]
    require(len(matches) == 1, f"expected one SQL statement containing {marker}")
    return matches[0]


def _select(run, data_dir, *, probe=False):
    """Bind the generated FILES query to this run, independently of its result."""
    file = data_dir / ("probe.parquet" if probe else "rows*.parquet")
    marker = f"/*d6a:{run.name}:A*/"
    path = _statement(run, str(file) if probe else marker)
    sql = path.read_text()
    # Only the harness's fixed templates are supported. Ignore SET commands
    # and the trailing delimiter which mysql omits from the XML statement.
    settings = r"SET single_node_exec_plan=true;\s*" if probe else ""
    select = "SELECT id" if probe else marker + " SELECT id, amount"
    suffix = "" if probe else " WHERE id > 0"
    pattern = (
        settings
        + r"(?:SET query_timeout=\d+;\s*)+"
        + "("
        + re.escape(select + ' FROM FILES("path"="file://' + str(file) + '",')
        + r" ?"
        + re.escape('"format"="parquet")' + suffix)
        + r");?\s*"
    )
    match = re.fullmatch(pattern, sql)
    require(match, "wrong probe SQL input" if probe else "wrong tagged SQL input")
    return path, match[1], sql.count("\n", 0, match.start(1)) + 1


def _result(run, data_dir, *, probe=False):
    path, statement, _ = _select(run, data_dir, probe=probe)
    return mysql_rows(path.with_name("result.xml").read_text(), statement=statement)


def primary_rows(run, manifest):
    actual = _result(run, input_dir(run, manifest))
    compare(json.loads((run / "oracle/A.json").read_text()), actual)
    return len(actual)


def decode_journal(run, manifest, lines, gates, *, legacy=False, expected_rows=None):
    """Advance the decoder to each recorded ACK without reordering the journal."""
    out = StringIO()
    trace = Observation(run, manifest, out, legacy=legacy, expected_rows=expected_rows)
    for ack in gates:
        match = re.fullmatch(r"ack (\[.+\]) after raw record (\d+)", ack)
        require(match, "malformed or unexpected gate log")
        message, after = ast.literal_eval(match[1]), int(match[2])
        require(trace.records <= after <= len(lines), "gate outside journal order")
        for record in lines[trace.records : after]:
            trace.consume(record)
        trace.acknowledge(message)
    for record in lines[trace.records :]:
        trace.consume(record)
    return trace, out.getvalue().splitlines()


def _probe_rows(run, data_dir, probe, *, closing=False):
    require(
        (probe["status"] == "PASS" or (closing and probe["status"] == "PENDING"))
        and probe["pid"] == int((run / "cn-01/service.pid").read_text()),
        "reuse probe failed or ran on another CN",
    )
    return probe_rows(run, data_dir, probe["expected"], probe["actual"])


def probe_rows(run, data_dir, expected, saved):
    actual = _result(run, data_dir, probe=True)
    compare([[9], [9], [8]], actual)
    compare(expected, actual)
    require(actual == [tuple(row) for row in saved], "wrong saved probe rows")
    return len(actual)


def _verify_probe(run, manifest, primary, tail, probe, *, closing):
    rows = _probe_rows(run, primary.data_dir, probe, closing=closing)
    # Decode every line, including any late primary report after the boundary.
    reuse = Observation(run, manifest, None, previous=primary)
    for line in records(tail):
        reuse.consume(line)
    reuse.validate(rows)


def _journal(run):
    raw = (run / "observer.raw").read_bytes()
    probe = json.loads((run / "reuse.json").read_text())
    offset = probe["reuse_offset"]
    require(
        type(offset) is int
        and 0 < offset < len(raw)
        and raw[:offset].endswith(b"\n")
        and raw.endswith(b"\n"),
        "invalid reuse boundary or truncated journal",
    )
    return raw[:offset], raw[offset:], probe


def _prefix(run, raw, *, disconnect=False, legacy=False):
    """Pin the last complete record actually consumed by the observer."""
    summary = json.loads((run / "observations.json").read_text())
    size = summary.get("journal_bytes", len(raw) if legacy else None)
    count = summary["records"]
    require(
        type(size) is int
        and type(count) is int
        and 0 < size <= len(raw)
        and (disconnect or size == len(raw))
        and raw[:size].endswith(b"\n")
        and raw[:size].count(b"\n") == count,
        "journal changed after observer exit",
    )
    return records(raw[:size])


def _events(run):
    return records((run / "events.log").read_bytes(), "observer")


def primary_events(run, manifest):
    """An empty capture is BLOCKED even if no probe was launched."""
    events = _events(run)
    check_trace(manifest["case"], events, manifest["limits"])
    return events


def verify_primary(run, manifest, raw, rows, events, *, legacy=False):
    """Validate exactly the same primary prefix before reuse and after shutdown."""
    lines = _prefix(run, raw, legacy=legacy)
    gates = records((run / "gates.log").read_bytes(), "gate")
    trace, normalized = decode_journal(run, manifest, lines, gates, expected_rows=rows)
    trace.validate(rows)
    require(normalized == events, "journal and normalized trace disagree")
    return trace


def _manifest(run, legacy):
    manifest = json.loads((run / "manifest.json").read_text())
    validate_manifest(manifest, legacy=legacy)
    require(not (run / "observer.failed").exists(), "lost native observation")
    return manifest


def verify_run(run, *, require_fe_ack=False, legacy=False, closing=False):
    """Reconcile the entire closed journal with client results and the live trace."""
    manifest = _manifest(run, legacy)
    rows = primary_rows(run, manifest)
    if not manifest.get("observer"):
        probe = json.loads((run / "reuse.json").read_text())
        _probe_rows(run, input_dir(run, manifest), probe)
        raise Blocked("no observer evidence")
    events = primary_events(run, manifest)
    raw, tail, probe = _journal(run)
    trace = verify_primary(run, manifest, raw, rows, events, legacy=legacy)
    if require_fe_ack:
        require(
            all(report["acknowledged"] for report in trace.reports.values()),
            "missing successful FE acknowledgement",
        )
    _verify_probe(run, manifest, trace, tail, probe, closing=closing)
    return trace


def check_abort_request(run, manifest, gate, reason, *, legacy=False):
    """Check authorization and the FE diagnostic before waiting for cleanup."""
    require(
        manifest.get("observer")
        and (
            legacy
            or (
                manifest.get("abort_gate") == gate
                and manifest.get("allow_faults") is True
            )
        ),
        "wrong configured abort gate",
    )
    statement, _, line = _select(run, input_dir(run, manifest))
    # Both injected faults precede result publication. The CLI opens stdout
    # even on failure. Only an empty capture (allowing whitespace) is valid.
    require(
        not statement.with_name("result.xml").read_bytes().strip(),
        "unexpected result for gate abort",
    )
    stderr = statement.with_name("stderr.log").read_text()
    failure = "observer aborted " + ("Parquet" if gate == "scan" else "build") + " gate"
    # Match the FE diagnostic itself. A warning followed by a client/network
    # error can contain the same words without establishing the failure cause.
    diagnostic = re.fullmatch(
        r"ERROR 1064 \(HY000\)(?: at line (\d+))?: (?:sirius engine error: )?"
        + re.escape(failure)
        + r"(?: backend \[id=\d+\][^\r\n]*)?\n?",
        stderr,
    )
    require(
        reason == f"mysql exited 1: {stderr}"
        and diagnostic
        and diagnostic[1] in (None, str(line)),
        "wrong SQL failure for gate abort",
    )


def verify_abort(run, gate, reason, *, legacy=False, closing=False):
    """Verify a failed control explicitly. A missing result alone proves nothing."""
    manifest = _manifest(run, legacy)
    check_abort_request(run, manifest, gate, reason, legacy=legacy)
    raw, tail, probe = _journal(run)
    trace = decode_abort(run, manifest, gate, raw, legacy=legacy)
    # Legacy clients saved the offset before launching MySQL, sometimes
    # while the failed request was still retiring. Attribute only its
    # cleanup records, in order, up to (never past) the first new RPC.
    if legacy:
        while tail and tail.split(b"\n", 1)[0].split()[2] != b"rpc":
            line, tail = tail.split(b"\n", 1)
            require(
                line.split()[2]
                in {
                    b"cancel",
                    b"decision",
                    b"sending",
                    b"sent",
                    b"transport",
                    b"response",
                    b"settled",
                    b"drain",
                    b"finished",
                    b"retire",
                },
                "unexpected event before probe RPC",
            )
            [record] = records(line + b"\n")
            trace.consume(record)
    require(abort_complete(trace), "incomplete abort cleanup")
    _verify_probe(run, manifest, trace, tail, probe, closing=closing)
    return trace


def decode_abort(run, manifest, gate, raw, *, pending=False, legacy=False):
    """Check the decision prefix, the native failure and all available cleanup."""
    if legacy:
        require(
            not pending and not (run / "observations.json").exists(),
            "legacy disconnect cannot use a modern snapshot",
        )
    gates = records((run / "gates.log").read_bytes(), "gate")
    require(
        gates and gates[-1].startswith("injected disconnect "),
        "missing gate disconnect",
    )
    message = ast.literal_eval(gates[-1].removeprefix("injected disconnect "))
    lines = records(raw)
    matches = [i for i, line in enumerate(lines) if line.split()[2] == gate + "_gate"]
    if not matches and pending:
        return None
    require(len(matches) == 1, "missing or duplicate native gate failure")
    [index] = matches
    prefix = lines[:index] if legacy else _prefix(run, raw, disconnect=True)
    require(len(prefix) <= index, "disconnect after native gate failure")
    trace, normalized = decode_journal(
        run, dict(manifest, abort_gate=gate), prefix, gates[:-1], legacy=legacy
    )
    require(trace.gate_action(message) == "disconnect", "wrong disconnected gate")
    if not legacy:
        require(normalized == _events(run), "disconnect and normalized trace disagree")
    # Work already in flight can be logged between the decision and the native
    # return. It must not change authorization or introduce a prior failure.
    for line in lines[len(prefix) : index]:
        trace.consume(line)
    require(trace.gate_action(message) == "disconnect", "invalid native disconnect")
    fields = lines[index].split()
    expected = ["false"] if gate == "scan" else [trace.query, trace.receiver, "false"]
    require(
        fields[0] == ("cpp" if gate == "scan" else "rust") and fields[3:] == expected,
        "missing native gate failure",
    )
    trace.failure = (
        "sirius engine error: observer aborted Parquet gate"
        if gate == "scan"
        else "observer aborted build gate"
    )
    trace.records += 1
    for line in lines[index + 1 :]:
        trace.consume(line)
    return trace


def abort_complete(trace):
    roster = trace.deployment().keys()
    return (
        trace.registered_all()
        and trace.delivery_complete()
        and len(roster) == 2
        and len(trace.accepted) == (1 if trace.abort_gate == "build" else 2)
        and roster - trace.accepted == trace.rejected.keys() == trace.failed_replies
        and trace.cancelled
        and trace.drained
    )
