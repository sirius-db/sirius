#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Run the SDK-on Catch2 groups and require discovery and execution evidence."""

import argparse
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


GROUPS = {
    "cursor": (
        "[paimon_cursor]",
        20,
        {
            "Paimon cursor reads retained snapshot from real append files",
            "Paimon native rejects unsupported selectors before filesystem I/O",
            "Paimon native retires the supplied filesystem before its last module owner",
        },
    ),
    "worker": (
        "[paimon_kind_profile],[paimon_worker_open_stop],[paimon_cancel_origin],"
        "[paimon_worker_eof],[paimon_worker_backpressure],[paimon_worker_failure_drain]",
        10,
        {
            "Paimon independent cancellations survive a coordinator normal stop",
            "Paimon honors an already stopped token on first producer entry",
            "Paimon driver preserves the first cancel origin at either entry gate",
        },
    ),
    "gpu": (
        "[paimon_worker_handoff],[paimon_native_gpu]",
        2,
        {
            "Paimon worker holds its next claim until detached data retires on another lane",
            "Paimon native lane detaches roots before GPU import and cancellation drain",
        },
    ),
    "arrow": ("[arrow_driver]~[paimon_native_gpu]", 44, set()),
}


def unique_names(names):
    if not all(names) or len(names) != len(set(names)):
        raise ValueError("missing or duplicate Catch2 case names")
    return set(names)


def verify_reports(discovery_path, execution_path, minimum, required):
    discovery = ET.parse(discovery_path).getroot()
    if discovery.tag != "MatchingTests":
        raise ValueError("unexpected Catch2 discovery report")
    discovered = unique_names(
        [case.findtext("Name") for case in discovery.findall("TestCase")]
    )
    if len(discovered) < minimum:
        raise ValueError(
            f"discovered {len(discovered)} cases, expected at least {minimum}"
        )
    if missing := required - discovered:
        raise ValueError(
            f"required Catch2 cases were not discovered: {sorted(missing)}"
        )

    execution = ET.parse(execution_path).getroot()
    if execution.tag != "Catch2TestRun":
        raise ValueError("unexpected Catch2 execution report")
    cases = execution.findall("TestCase")
    executed = unique_names([case.get("name") for case in cases])
    if executed != discovered:
        raise ValueError(
            f"execution differs from discovery: missing {sorted(discovered - executed)}, "
            f"unexpected {sorted(executed - discovered)}"
        )
    expected = {
        "successes": str(len(discovered)),
        "failures": "0",
        "expectedFailures": "0",
        "skips": "0",
    }
    totals = execution.findall("OverallResultsCases")
    if len(totals) != 1 or totals[0].attrib != expected:
        raise ValueError("Catch2 did not report all cases as passed without skips")
    assertions = execution.findall("OverallResults")
    if len(assertions) != 1:
        raise ValueError("expected one Catch2 assertion summary")
    counts = assertions[0].attrib
    passes = counts.get("successes", "")
    if (
        not passes.isdecimal()
        or int(passes) < 1
        or any(
            counts.get(key) != "0" for key in ("failures", "expectedFailures", "skips")
        )
    ):
        raise ValueError("Catch2 did not report all assertions as passed without skips")
    for case in cases:
        outcome = case.find("OverallResult")
        if (
            outcome is None
            or outcome.get("success") != "true"
            or outcome.get("skips") != "0"
        ):
            raise ValueError(f"case did not pass without skips: {case.get('name')}")
    return len(executed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    for group, (selector, minimum, required) in GROUPS.items():
        output = args.reports / group
        output.mkdir(parents=True)
        env = {**os.environ, "SIRIUS_TEST_LOG_DIR": str(output)}
        command = [
            str(binary),
            selector,
            "--reporter",
            "xml",
            "--rng-seed",
            "3621848082",
        ]
        discovery = output / "discover.xml"
        execution = output / "run.xml"
        subprocess.run(
            [*command, "--list-tests", "--out", str(discovery)], env=env, check=True
        )
        subprocess.run([*command, "--out", str(execution)], env=env, check=True)
        count = verify_reports(discovery, execution, minimum, required)
        message = f"Paimon SDK-on {group}: {count} cases passed"
        print(message, flush=True)
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as stream:
                stream.write(f"- {message}\n")


if __name__ == "__main__":
    main()
