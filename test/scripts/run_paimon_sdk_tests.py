#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Run the SDK-on Catch2 groups and require discovery and execution evidence."""

import argparse
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET


PLAN_CASES = {
    "Paimon checks empty bindings and rejects unsupported inputs before admission",
    "Paimon retires the filesystem before modules on every planning exit",
    "Paimon plans bound and historical append snapshots without authorizing direct reads",
    "Paimon preserves an empty binding and never replaces an expired snapshot",
    "Paimon rejects incompatible bindings and field maps before reading data",
    "Paimon enforces cumulative manifest limits before decoding admitted bytes",
    "Paimon retains the reservation through the last consumer and releases on stop",
    "Paimon preserves corrupt input failures through later refusals and reopens",
}

ORACLE_CASES = {
    "Paimon SDK append batches survive reader close at the bound snapshot",
    "Paimon SDK optimized PK planning omits a live row at the same snapshot",
}


ARROW_STOP_CASES = {
    "Qualified Arrow preserves independent cancellation before and during next",
    "Arrow in-flight reads preserve coordinator stop intent",
}

# Extra tests with these tags must also execute. The common Arrow suite is
# independent of the optional SDK and guards its effect on the linked binary.
GROUPS = {
    "plan": ("[paimon_append_plan]", len(PLAN_CASES), PLAN_CASES),
    "oracle": ("[paimon_sdk_oracle]", len(ORACLE_CASES), ORACLE_CASES),
    "arrow": ("[arrow_driver]", 44, ARROW_STOP_CASES),
}


def unique_names(names):
    if not all(n and n.strip() for n in names) or len(names) != len(set(names)):
        raise ValueError("missing or duplicate Catch2 case names")
    return set(names)


def read_discovery(discovery_path, selector, minimum, required):
    discovery = ET.parse(discovery_path).getroot()
    if discovery.tag != "MatchingTests":
        raise ValueError("unexpected Catch2 discovery report")
    cases = discovery.findall("TestCase")
    if any(selector not in (case.findtext("Tags") or "") for case in cases):
        raise ValueError(f"discovery returned a case outside {selector}")
    discovered = unique_names([case.findtext("Name") for case in cases])
    if len(discovered) < minimum:
        raise ValueError(
            f"discovered {len(discovered)} cases, expected at least {minimum}"
        )
    if missing := required - discovered:
        raise ValueError(
            f"required Catch2 cases were not discovered: {sorted(missing)}"
        )

    return discovered


def verify_execution(execution_path, selector, discovered):
    execution = ET.parse(execution_path).getroot()
    if execution.tag != "Catch2TestRun":
        raise ValueError("unexpected Catch2 execution report")
    cases = execution.findall("TestCase")
    if any(selector not in case.get("tags", "") for case in cases):
        raise ValueError(f"execution returned a case outside {selector}")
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
        outcomes = case.findall("OverallResult")
        if (
            len(outcomes) != 1
            or outcomes[0].get("success") != "true"
            or outcomes[0].get("skips") != "0"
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
        discovered = read_discovery(discovery, selector, minimum, required)
        subprocess.run([*command, "--out", str(execution)], env=env, check=True)
        count = verify_execution(execution, selector, discovered)
        print(f"{group}: {count} cases passed", flush=True)
    message = "All Paimon SDK-on groups passed"
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write(f"- {message}\n")


if __name__ == "__main__":
    main()
