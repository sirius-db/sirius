#!/usr/bin/env python3
"""Run signed CPU or SDK-to-Arrow reference cases; retain every attempt.

This verifies execution/report integrity, not independent build provenance. The
selected C++ tests must implement the SQL, route and independent-result checks.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

from process_anchor import CHILD_STATUS, LAUNCH_FAILED
from corpus_checks import validate_inventory


CASES = {
    "Paimon E2E append snapshot GPU",
    "Paimon E2E forced CPU rejects GPU qualification",
}
SIGNED_CPU_SELECTOR = "[paimon_signed_cpu]"
SIGNED_CPU_CASES = {"Signed Paimon CPU scan delegates the bound snapshot"}
HISTORY_CASES = {"Paimon E2E binds a retained historical snapshot"}


class TerminationRequested(BaseException):
    """Route SIGTERM through the owned-child cleanup and retained report."""


class Interrupts:
    """Handlers record requests; only explicit checkpoints unwind execution."""

    def __init__(self):
        self.signum = None

    def request(self, signum, frame):
        if self.signum is None:
            self.signum = signum

    def check(self):
        if self.signum == signal.SIGTERM:
            raise TerminationRequested()
        if self.signum == signal.SIGINT:
            raise KeyboardInterrupt()


@contextmanager
def regular_reader(path):
    def opener(name, flags):
        return os.open(name, flags | os.O_NONBLOCK | os.O_NOFOLLOW)

    with open(path, "rb", opener=opener) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Expected a regular file: {path}")
        yield stream


def digest(path):
    with regular_reader(path) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signed_inputs(expected_sha):
    if os.environ.get("SIRIUS_DISABLE") != "1":
        raise ValueError("Set SIRIUS_DISABLE=1 for the standalone signed CPU control")
    provider = Path(os.environ["SIRIUS_PAIMON_TEST_EXTENSION"])
    warehouse = Path(os.environ["SIRIUS_METADATA_TEST_WAREHOUSE"])
    for path in (provider, warehouse):
        if not path.is_absolute() or path.resolve(strict=True) != path:
            raise ValueError("Expected canonical signed CPU inputs")
    observed = digest(provider)
    if not expected_sha or observed != expected_sha:
        raise ValueError("Signed CPU provider SHA256 mismatch")
    root = warehouse.parent
    if warehouse.name != "warehouse":
        raise ValueError("Expected the conformance warehouse")
    # The warehouse can be adjacent to this script. Comparing two paths could
    # compare the same mutable manifest, so pin the reviewed writer inventory.
    with regular_reader(root / "manifest.json") as stream:
        raw = stream.read()
    manifest_sha = hashlib.sha256(raw).hexdigest()
    if (
        manifest_sha
        != "ac14e6dc1c644895647dcaeb05f272f95dc1486bd8f21dfe6f9affe2d147c01a"
    ):
        raise ValueError("Unexpected signed CPU fixture manifest")
    validate_inventory(root, json.loads(raw))
    return {
        "extension": str(provider),
        "extension_sha256": observed,
        "info_sha256": digest(Path(str(provider) + ".info")),
        "manifest_sha256": manifest_sha,
    }


def verify_inputs(path):
    with regular_reader(path) as stream:
        raw = stream.read()
    receipt = json.loads(raw)
    if not isinstance(receipt, dict) or set(receipt) not in (
        {"revisions", "artifacts"},
        {"revisions", "artifacts", "runtime_images"},
    ):
        raise ValueError("Expected one input receipt with revisions and artifacts")
    revisions = receipt["revisions"]
    for role in ("base", "head", "duckdb", "sirius", "paimon_provider", "paimon_sdk"):
        if not re.fullmatch("[a-f0-9]{40}", revisions.get(role, "")):
            raise ValueError(f"Missing or invalid source revision for {role}")

    artifacts = receipt["artifacts"]
    required = {
        "duckdb_host",
        "sirius",
        "paimon_provider",
        "paimon_sdk",
        "config",
        "fixture_manifest",
    }
    if missing := required - artifacts.keys():
        raise ValueError(f"Missing input artifacts: {sorted(missing)}")
    for role, artifact in artifacts.items():
        file = Path(artifact["path"])
        if not file.is_absolute() or file.resolve(strict=True) != file:
            raise ValueError(f"Expected canonical artifact path for {role}")
        if digest(file) != artifact["sha256"]:
            raise ValueError(f"Input artifact SHA-256 mismatch for {role}")

    for role, variable in (
        ("paimon_provider", "SIRIUS_PAIMON_TEST_EXTENSION"),
        ("config", "SIRIUS_TEST_INTEGRATION_CONFIG"),
    ):
        if artifacts[role]["path"] != os.environ.get(variable):
            raise ValueError(f"Input {role} does not match {variable}")
    fixture = Path(artifacts["fixture_manifest"]["path"])
    if str(fixture.parent / "warehouse") != os.environ.get(
        "SIRIUS_METADATA_TEST_WAREHOUSE"
    ):
        raise ValueError("Fixture manifest does not describe the selected warehouse")
    with regular_reader(fixture) as stream:
        validate_inventory(fixture.parent, json.load(stream))
    return {"receipt_sha256": hashlib.sha256(raw).hexdigest(), **receipt}


def verify_build_revisions(raw, revisions, context):
    workspace = Path(context["GITHUB_WORKSPACE"]).resolve(strict=True)

    def rev_parse(directory, argument):
        return subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", argument], text=True, timeout=10
        ).strip()

    checkout = rev_parse(workspace, "HEAD")
    duckdb = workspace / "duckdb"
    if Path(rev_parse(duckdb, "--show-toplevel")) != duckdb:
        raise ValueError("Missing actual DuckDB checkout")
    duckdb_sha = rev_parse(duckdb, "HEAD")
    if duckdb_sha != rev_parse(workspace, "HEAD:duckdb"):
        raise ValueError("DuckDB checkout does not match the tested gitlink")

    def read_revision(label):
        matches = re.findall(rf"^{label} ([a-f0-9]{{40}})$", raw, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"Expected one built {label} revision")
        return matches[0]

    if checkout != context["GITHUB_SHA"] or checkout != read_revision("Sirius"):
        raise ValueError("Actual checkout does not match the CI event and build record")
    with regular_reader(Path(context["GITHUB_EVENT_PATH"])) as stream:
        event = json.load(stream)
    event_name = context["GITHUB_EVENT_NAME"]
    if event_name == "pull_request":
        base = event["pull_request"]["base"]["sha"]
        head = event["pull_request"]["head"]["sha"]
    elif event_name == "push":
        base, head = event["before"], checkout
    elif event_name == "workflow_dispatch":
        base = head = checkout
    else:
        raise ValueError(f"Unsupported CI qualification event: {event_name}")
    expected = {
        "base": base,
        "head": head,
        "checkout": checkout,
        "sirius": checkout,
        "duckdb": duckdb_sha,
        "paimon_sdk": read_revision("Paimon"),
    }
    for role, sha in expected.items():
        if not re.fullmatch("[a-f0-9]{40}", sha) or revisions.get(role) != sha:
            raise ValueError(f"Input revision mismatch for {role}: expected {sha}")
    return {"event": event_name, "revisions": expected}


def runtime_expectations(inputs, binary):
    roles = inputs.get("runtime_images", {})
    required = {"host", "backend", "provider", "sdk"}
    if not isinstance(roles, dict) or required - roles.keys():
        raise ValueError(
            "Missing expected runtime host, backend, provider or SDK image"
        )
    backend = roles["backend"]
    sdk = roles["sdk"]
    allowed = {
        "host": {"duckdb_host"},
        "backend": {"sirius", "sirius_backend", "duckdb_host"},
        "provider": {"paimon_provider"},
        "sdk": {"paimon_sdk", backend},
    }
    expected = {}
    owners = {}
    for role, artifact in roles.items():
        alternatives = allowed.get(role)
        if alternatives is None and role.startswith("sdk_"):
            alternatives = {role, backend} if sdk == backend else {role}
        if alternatives is None or artifact not in alternatives:
            raise ValueError(f"Invalid artifact alias for runtime role {role}")
        pin = inputs["artifacts"][artifact]
        file = Path(pin["path"]).stat()
        if owners.setdefault((file.st_dev, file.st_ino), artifact) != artifact:
            raise ValueError(f"Distinct runtime artifacts share one image for {role}")
        expected[role] = pin
    if backend == "duckdb_host" and Path(expected["host"]["path"]) != binary:
        raise ValueError("Host-embedded backend must be in the launched test ELF")
    return expected


def verify_runtime_identity(raw, maps, result, expected, binary_sha, child_pid):
    identity = json.loads(raw)
    pid = identity["pid"]
    measured = re.findall(r"^process_id=([1-9][0-9]*)$", result, re.MULTILINE)
    if type(pid) is not int or pid != child_pid or measured != [str(child_pid)]:
        raise ValueError("Runtime identity PID differs from the launched test child")
    if identity["binary_sha256"] != binary_sha:
        raise ValueError("Runtime identity does not belong to this test ELF")
    if identity["maps_sha256"] != hashlib.sha256(maps).hexdigest():
        raise ValueError("Runtime identity does not match its raw mappings")
    images = identity["images"]
    if not isinstance(images, dict) or images.keys() != expected.keys():
        raise ValueError("Missing or unexpected runtime image roles")
    mapped = set()
    for line in os.fsdecode(maps).splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and "x" in fields[1] and fields[5].startswith("/"):
            _, _, _, device, inode, path = fields
            major, minor = (int(part, 16) for part in device.split(":"))
            mapped.add((path, major, minor, int(inode)))
    for role, pin in expected.items():
        image = images[role]
        path = Path(pin["path"])
        current = path.stat()
        if (
            image["path"] != str(path)
            or image["sha256"] != pin["sha256"]
            or type(image["device"]) is not int
            or type(image["inode"]) is not int
            or (image["device"], image["inode"]) != (current.st_dev, current.st_ino)
        ):
            raise ValueError(f"Runtime image identity mismatch for {role}")
        if (
            str(path),
            os.major(current.st_dev),
            os.minor(current.st_dev),
            current.st_ino,
        ) not in mapped:
            raise ValueError(f"Runtime image absent from measured mappings for {role}")
    return identity


def case_evidence(root, names=("gpu", "forced-cpu")):
    evidence = {}
    seen_contexts = set()
    for name in names:
        case = root / name
        files = {
            filename: digest(case / filename)
            for filename in (
                "sql.log",
                "result.txt",
                "sirius-original.yaml",
                "telemetry-directory.txt",
            )
        }
        with regular_reader(case / "telemetry-directory.txt") as stream:
            telemetry = root / os.fsdecode(stream.read())
        prefix = telemetry.relative_to(root)
        if prefix == Path(".") or telemetry.resolve(strict=True) != telemetry:
            raise ValueError(
                "Expected canonical per-case telemetry within the evidence directory"
            )
        if telemetry in seen_contexts:
            raise ValueError("Cases share a telemetry context")
        seen_contexts.add(telemetry)
        entities = ["Query", "Task"]
        if name != "forced-cpu":
            entities += [
                "Plan",
                "Operator",
                "ExecutorThread",
                "ThreadGroup",
                "GpuDevice",
                "QueryGroup",
                "Worker",
                "Engine",
                "DataBatch",
            ]
        for entity in entities:
            streams = list((telemetry / entity).iterdir())
            if len(streams) != 1 or streams[0].suffix != ".ndjson":
                raise ValueError(f"Expected one {entity} telemetry stream for {name}")
            stream = streams[0]
            if stream.resolve(strict=True) != stream:
                raise ValueError(
                    f"Expected canonical {entity} telemetry stream for {name}"
                )
            checked = Path("checked-streams") / f"{entity}.ndjson"
            observed = digest(stream)
            if digest(case / checked) != observed:
                raise ValueError(f"Changed checked {entity} telemetry for {name}")
            files[str(checked)] = observed
            files[str(stream.relative_to(root))] = observed
        evidence[name] = files
    return evidence


def check_xml_structure(root, allowed, phase):
    # A descendant ignored by findall() must not hide a failed or extra case.
    for parent in root.iter():
        if (parent.tail or "").strip() or (
            parent.tag
            not in {"Name", "Tags", "ClassName", "File", "Line", "StdOut", "StdErr"}
            and (parent.text or "").strip()
        ):
            raise ValueError(f"Unexpected text in E2E {phase} {parent.tag}")
        for child in parent:
            if child.tag not in allowed.get(parent.tag, ()):
                raise ValueError(
                    f"Unexpected {child.tag} under {parent.tag} in E2E {phase}"
                )


def check_tags(tags, selector, phase):
    # These opt-in tests must stay out of ordinary shards and run in isolation.
    tokens = re.findall(r"\[[^\[\]]+\]", tags)
    if "".join(tokens) != tags or sorted(tokens) != sorted(
        ("[.]", "[isolated_context]", selector)
    ):
        raise ValueError(f"Unexpected E2E {phase} tags for {selector}: {tags}")


def source_location(filename, line, phase):
    if not (filename or "").strip() or not re.fullmatch(r"[1-9][0-9]*", line or ""):
        raise ValueError(f"Invalid E2E {phase} case location")
    return filename, line


def verify_discovery(raw, expected, selector):
    root = ET.fromstring(raw)
    check_xml_structure(
        root,
        {
            "MatchingTests": {"TestCase"},
            "TestCase": {"Name", "ClassName", "Tags", "SourceInfo"},
            "SourceInfo": {"File", "Line"},
        },
        "discovery",
    )
    locations = {}
    for case in root.findall("TestCase"):
        fields = case.findall("Name")
        if len(fields) != 1 or not fields[0].text:
            raise ValueError("Expected one case name in E2E discovery")
        tags = case.findall("Tags")
        if len(tags) != 1:
            raise ValueError("Expected one tag list in E2E discovery")
        check_tags(tags[0].text or "", selector, "discovery")
        name = fields[0].text
        if name in locations or len(case.findall("ClassName")) != 1:
            raise ValueError("Ambiguous E2E discovery case")
        sources = case.findall("SourceInfo")
        if len(sources) != 1 or any(
            len(sources[0].findall(tag)) != 1 for tag in ("File", "Line")
        ):
            raise ValueError("Expected one E2E discovery case location")
        locations[name] = source_location(
            sources[0].findtext("File"), sources[0].findtext("Line"), "discovery"
        )
    if root.tag != "MatchingTests" or locations.keys() != expected:
        raise ValueError(
            f"Incomplete or unexpected E2E case discovery: {list(locations)}"
        )
    return locations


def verify_xml(raw, expected, selector, locations=None):
    root = ET.fromstring(raw)
    if root.tag != "Catch2TestRun" or root.get("xml-format-version") != "3":
        raise ValueError("Expected Catch2 XML format 3")
    if root.get("filters") != selector:
        raise ValueError(f"Expected E2E execution filter {selector}")
    # These fixed cases have no sections. Without --success, the XML
    # reporter omits passing expressions, so any expression is unexpected.
    check_xml_structure(
        root,
        {
            "Catch2TestRun": {"TestCase", "OverallResults", "OverallResultsCases"},
            "TestCase": {"OverallResult"},
            "OverallResult": {"StdOut", "StdErr"},
        },
        "execution",
    )
    cases = root.findall("TestCase")
    names = [case.get("name") for case in cases]
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError(f"Incomplete or unexpected E2E case execution: {names}")
    for case in cases:
        check_tags(case.get("tags", ""), selector, "execution")
        location = source_location(case.get("filename"), case.get("line"), "execution")
        if locations is not None and locations[case.get("name")] != location:
            raise ValueError("E2E execution location differs from discovery")
        results = case.findall("OverallResult")
        if len(results) != 1 or results[0].attrib != {"success": "true", "skips": "0"}:
            raise ValueError("E2E case failed, skipped or lacks a complete result")
    # --warn NoAssertions requires at least one assertion per passing case.
    for tag in ("OverallResults", "OverallResultsCases"):
        results = root.findall(tag)
        if len(results) != 1:
            raise ValueError(f"Missing or duplicate {tag} aggregate")
        value = results[0]
        if value.get("skipped", "false") != "false" or any(
            value.get(field) != "0"
            for field in ("failures", "expectedFailures", "skips")
        ):
            raise ValueError(f"Unsuccessful {tag} aggregate")
        count = value.get("successes", "")
        if not re.fullmatch(r"[1-9][0-9]*", count):
            raise ValueError(f"Invalid {tag} count")
        if tag == "OverallResultsCases" and int(count) != len(cases):
            raise ValueError("Inconsistent E2E case count")
        if tag == "OverallResults" and int(count) < len(cases):
            raise ValueError("Fewer assertions than E2E cases")
    return names


def read_child_status(descriptor, data, deadline, interrupts=None):
    """Read a closed launch failure or the anchor's direct child PID and exit."""
    while (remaining := deadline - time.monotonic()) > 0:
        if interrupts is not None:
            interrupts.check()
        if len(data) > CHILD_STATUS.size:
            raise RuntimeError("Invalid C++ status length")
        if select.select([descriptor], [], [], min(remaining, 0.02))[0]:
            chunk = os.read(descriptor, CHILD_STATUS.size + 1 - len(data))
            if not chunk:
                if time.monotonic() >= deadline:
                    return None
                if data == LAUNCH_FAILED:
                    return LAUNCH_FAILED
                if len(data) != CHILD_STATUS.size:
                    raise RuntimeError("Missing or truncated C++ status")
                pid, code = CHILD_STATUS.unpack(data)
                if pid == 0 or not -signal.NSIG < code <= 255:
                    raise RuntimeError("Invalid C++ status")
                return pid, code
            data.extend(chunk)
    return None


def run_child(argv, directory, timeout, facts, interrupts):
    process = None
    outcome = None
    primary = None
    channels = []
    data = bytearray()
    cleanup = facts["cleanup"] = {
        "state": "NOT_STARTED",
        "scope": "own_process_group",
        "errors": [],
    }
    # This standalone CLI has one reaper. SIGCHLD must not auto-reap the anchor
    # before the last group signal; no Popen.poll/wait precedes that signal.
    previous_sigchld = None
    logs = []
    try:
        stdout = (directory / "stdout.log").open("wb")
        logs.append(stdout)
        stderr = (directory / "stderr.log").open("wb")
        logs.append(stderr)
        previous_sigchld = signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        control_read, control_write = os.pipe()
        channels.extend([control_read, control_write])
        status_read, status_write = os.pipe()
        channels.extend([status_read, status_write])
        process = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(Path(__file__).with_name("process_anchor.py")),
                str(control_read),
                str(status_write),
                *argv,
            ],
            cwd=directory,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
            close_fds=True,
            pass_fds=(control_read, status_write),
        )
        facts["anchor_pid"] = process.pid
        os.close(control_read)
        channels.remove(control_read)
        os.close(status_write)
        channels.remove(status_write)
        facts["termination"] = "running"
        outcome = read_child_status(
            status_read, data, time.monotonic() + timeout, interrupts
        )
        if outcome is None:
            facts["termination"] = "timeout"
            raise RuntimeError(f"E2E process timed out after {timeout}s")
        if outcome == LAUNCH_FAILED:
            facts["termination"] = "launch_error"
            raise RuntimeError("Could not launch the C++ test binary. See stderr.log")
        _, code = outcome
        facts["termination"] = "signal" if code < 0 else "exited"
        if code:
            raise RuntimeError(f"E2E test binary exited with status {code}")
    except (Exception, KeyboardInterrupt, TerminationRequested) as error:
        primary = error
        if isinstance(error, OSError):
            facts["termination"] = (
                "launch_error" if process is None else "channel_error"
            )
        elif isinstance(error, KeyboardInterrupt):
            facts["termination"] = "interrupted"
        elif isinstance(error, TerminationRequested):
            facts["termination"] = "terminated"
    finally:
        if process is not None:
            # Capture the active exception without replacing it with a later
            # cleanup error. A cancellation asks the anchor to publish the
            # actual C++ status before we stop the retained group.
            if outcome is None:
                try:
                    os.write(control_write, b"x")
                    outcome = read_child_status(status_read, data, time.monotonic() + 3)
                    if outcome is None:
                        cleanup["errors"].append("C++ status remains unknown")
                except Exception as error:
                    cleanup["errors"].append(type(error).__name__ + ": " + str(error))
            try:
                # The anchor has not been reaped, even if it died early.
                # Its reserved PID prevents group-number reassignment.
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as error:
                cleanup["errors"].append(type(error).__name__ + ": " + str(error))
            try:
                cleanup["anchor_exit_status"] = process.wait(timeout=2)
                if cleanup["anchor_exit_status"] != -signal.SIGKILL:
                    cleanup["errors"].append("Anchor ended before group cleanup")
            except Exception as error:
                cleanup["errors"].append(type(error).__name__ + ": " + str(error))
            if outcome is None:
                # Closing the anchor can make a previously incomplete
                # status channel terminal. Retain a newly observed C++ raw
                # status even though the attempt already failed.
                try:
                    outcome = read_child_status(
                        status_read, data, time.monotonic() + 0.02
                    )
                except Exception as error:
                    cleanup["errors"].append(type(error).__name__ + ": " + str(error))
        for descriptor in channels:
            try:
                os.close(descriptor)
            except Exception as error:
                cleanup["errors"].append(type(error).__name__ + ": " + str(error))
        for stream in reversed(logs):
            try:
                stream.close()
            except Exception as error:
                cleanup["errors"].append(type(error).__name__ + ": " + str(error))
        if previous_sigchld is not None:
            try:
                signal.signal(signal.SIGCHLD, previous_sigchld)
            except Exception as error:
                cleanup["errors"].append(type(error).__name__ + ": " + str(error))
        if process is not None:
            cleanup["state"] = (
                "UNKNOWN" if cleanup["errors"] else "GROUP_SIGNALLED_ANCHOR_REAPED"
            )
        if facts["termination"] == "running":
            facts["termination"] = "unknown"
        if isinstance(outcome, tuple):
            facts["child_pid"], facts["exit_status"] = outcome
    if primary is not None:
        raise primary
    if cleanup["errors"]:
        raise RuntimeError("E2E group cleanup failed: " + "; ".join(cleanup["errors"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument(
        "--provider-sha256", help="Expected signed CPU extension digest"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument(
        "--group", choices=("pair", "history", "signed-cpu"), default="pair"
    )
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Require and retain Catch2 discovery before execution",
    )
    parser.add_argument(
        "--input-receipt", type=Path, help="Frozen input pins for qualification"
    )
    parser.add_argument("--ci-build-revisions", type=Path)
    parser.add_argument("--require-runtime-identity", action="store_true")
    args = parser.parse_args(argv)
    if os.name != "posix":
        parser.error("This runner requires POSIX process-group cleanup")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=args.output)).resolve()
    signed_cpu = args.group == "signed-cpu"
    if signed_cpu:
        selector, expected_cases, evidence_names = (
            SIGNED_CPU_SELECTOR,
            SIGNED_CPU_CASES,
            (),
        )
    elif args.group == "pair":
        selector, expected_cases, evidence_names = (
            "[paimon_e2e]",
            CASES,
            ("gpu", "forced-cpu"),
        )
    else:
        selector = "[paimon_e2e_history]"
        expected_cases = HISTORY_CASES
        evidence_names = ("history", "history-latest-control")
    report = {
        "state": "NOT RUN",
        "scope": (
            "Signed DuckDB CPU binding only"
            if signed_cpu
            else f"SDK-to-Arrow reference: selected C++ {args.group} cases"
        ),
        "direct_decode": "NOT RUN",
        "expected_cases": sorted(expected_cases),
        "process": {"termination": "not_started", "exit_status": None},
    }
    status = 1
    interrupts = Interrupts()
    previous = {
        sig: signal.signal(sig, interrupts.request)
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        interrupts.check()
        require_identity = (
            args.require_runtime_identity or args.ci_build_revisions is not None
        )
        if args.provider_sha256 is not None and not signed_cpu:
            raise ValueError("--provider-sha256 applies only to signed-cpu")
        if signed_cpu:
            report.update(reference="NOT RUN", history="NOT RUN", forced_cpu="NOT RUN")
            if args.input_receipt or require_identity:
                raise ValueError("SDK qualification requires the pair or history group")
            report["signed_inputs"] = signed_inputs(args.provider_sha256)
        if require_identity and args.input_receipt is None:
            raise ValueError("Runtime qualification requires a frozen input receipt")
        if args.input_receipt is not None:
            with regular_reader(args.input_receipt) as stream:
                (directory / "input-receipt.json").write_bytes(stream.read())
            report["inputs"] = verify_inputs(args.input_receipt)
            report["loaded_module_identity"] = "NOT RUN by this launcher"
            if (
                digest(directory / "input-receipt.json")
                != report["inputs"]["receipt_sha256"]
            ):
                raise ValueError("Input receipt changed during capture")
            if args.ci_build_revisions is not None:
                with regular_reader(args.ci_build_revisions) as stream:
                    raw_revisions = stream.read()
                (directory / "build-revisions.txt").write_bytes(raw_revisions)
                report["ci_build"] = verify_build_revisions(
                    raw_revisions.decode(), report["inputs"]["revisions"], os.environ
                )
            evidence = Path(os.environ["SIRIUS_PAIMON_E2E_ARTIFACTS"])
            if not evidence.is_absolute() or evidence.resolve(strict=True) != evidence:
                raise ValueError("Expected canonical case evidence directory")
            report["case_evidence_root"] = str(evidence)
            if any(os.path.lexists(evidence / name) for name in evidence_names):
                raise ValueError(
                    "Case evidence directory already contains a selected attempt"
                )
        binary = args.binary.resolve(strict=True)
        observed = digest(binary)
        report.update(
            binary=str(binary), binary_sha256=observed, requested_sha256=args.sha256
        )
        if observed != args.sha256:
            raise ValueError("Test binary SHA256 mismatch")
        if require_identity:
            expected_images = runtime_expectations(report["inputs"], binary)
        locations = None
        if args.discover or signed_cpu or args.input_receipt is not None:
            discovery = directory / "discovery"
            discovery.mkdir()
            xml = discovery / "tests.xml"
            command = [
                str(binary),
                selector,
                "--list-tests",
                "--reporter",
                "xml",
                "--out",
                str(xml),
            ]
            discovery_report = report["discovery"] = {
                "argv": command,
                "process": {"termination": "not_started", "exit_status": None},
            }
            run_child(
                command,
                discovery,
                args.timeout,
                discovery_report["process"],
                interrupts,
            )
            interrupts.check()
            if digest(binary) != observed:
                raise ValueError("Test binary changed during discovery")
            with regular_reader(xml) as stream:
                raw_xml = stream.read()
            discovery_report["xml_sha256"] = hashlib.sha256(raw_xml).hexdigest()
            locations = verify_discovery(raw_xml, expected_cases, selector)
            discovery_report["cases"] = list(locations)
        command = [
            str(binary),
            selector,
            "--warn",
            "NoAssertions",
            "--reporter",
            "xml",
            "--out",
            str(directory / "tests.xml"),
        ]
        report["argv"] = command
        interrupts.check()
        run_child(command, directory, args.timeout, report["process"], interrupts)
        interrupts.check()
        if digest(binary) != observed:
            raise ValueError("Test binary changed during execution")
        with regular_reader(directory / "tests.xml") as stream:
            raw_xml = stream.read()
        report["cases"] = verify_xml(raw_xml, expected_cases, selector, locations)
        if (
            signed_cpu
            and signed_inputs(args.provider_sha256) != report["signed_inputs"]
        ):
            raise ValueError("Signed CPU inputs changed during execution")
        report["xml_sha256"] = hashlib.sha256(raw_xml).hexdigest()
        if args.input_receipt is not None:
            if verify_inputs(args.input_receipt) != report["inputs"]:
                raise ValueError("Input receipt changed during execution")
            report["case_evidence"] = case_evidence(evidence, evidence_names)
        if require_identity:
            report["loaded_module_identity"] = {"state": "FAIL", "statements": {}}
            for name in evidence_names:
                with regular_reader(
                    evidence / name / "runtime-identity.json"
                ) as stream:
                    raw_identity = stream.read()
                (directory / f"{name}-runtime-identity.json").write_bytes(raw_identity)
                with regular_reader(evidence / name / "runtime-maps.txt") as stream:
                    raw_maps = stream.read()
                (directory / f"{name}-runtime-maps.txt").write_bytes(raw_maps)
                with regular_reader(evidence / name / "result.txt") as stream:
                    measured = stream.read().decode()
                report["loaded_module_identity"]["statements"][name] = (
                    verify_runtime_identity(
                        raw_identity,
                        raw_maps,
                        measured,
                        expected_images,
                        observed,
                        report["process"]["child_pid"],
                    )
                )
            report["loaded_module_identity"]["state"] = "PASS"
        interrupts.check()
        report["state"] = "PASS"
        status = 0
    except KeyboardInterrupt:
        report.update(state="FAIL", error="Interrupted", error_type="KeyboardInterrupt")
        status = 130
    except TerminationRequested:
        report.update(
            state="FAIL", error="SIGTERM received", error_type="TerminationRequested"
        )
        status = 143
    except Exception as error:
        report.update(state="FAIL", error=str(error), error_type=type(error).__name__)
    finally:
        try:
            if interrupts.signum is not None:
                report["interrupt_signal"] = interrupts.signum
                if report["state"] == "PASS":
                    report.update(
                        state="FAIL",
                        error="Interrupted before publication",
                        error_type="TerminationRequested",
                    )
                    status = 128 + interrupts.signum
            temporary = directory / "report.json.tmp"
            raw_report = (json.dumps(report, indent=2) + "\n").encode()
            temporary.write_bytes(raw_report)
            temporary.replace(directory / "report.json")
            # The C++ command has redirected stdout/stderr and no inherited
            # launcher stream FD. Outer retains this original single-writer
            # publication record, not a hash reconstructed after drainage.
            print(
                json.dumps(
                    {
                        "event": "inner_report_persisted",
                        "state": report["state"],
                        "attempt": str(directory),
                        "report_sha256": hashlib.sha256(raw_report).hexdigest(),
                    }
                ),
                flush=True,
            )
        except OSError as error:
            report.update(
                state="FAIL", persistence_error=type(error).__name__ + ": " + str(error)
            )
            print(json.dumps(report), file=sys.stderr, flush=True)
            status = status or 1
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    # Requests recorded during publication cannot silently return launcher0.
    # Later signals use the restored handler; outer records the real launcher
    # status separately from the already-persisted scoped C++ pair result.
    if interrupts.signum is not None and status == 0:
        print(
            json.dumps(
                {"event": "interrupt_after_report", "signal": interrupts.signum}
            ),
            file=sys.stderr,
            flush=True,
        )
        status = 128 + interrupts.signum
    return status


if __name__ == "__main__":
    raise SystemExit(main())
