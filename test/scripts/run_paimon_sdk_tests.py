#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Run the SDK-on Catch2 groups and require discovery and execution evidence."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET


PLAN_CASES = {
    "Paimon checks empty bindings and rejects unsupported inputs before admission",
    "Paimon protects progress and shares spare capacity across two scans",
    "Paimon retires the filesystem before modules on every planning exit",
    "Paimon plans bound and historical append snapshots without authorizing direct reads",
    "Paimon preserves an empty binding and never replaces an expired snapshot",
    "Paimon rejects incompatible bindings and field maps before reading data",
    "Paimon plans Java uncompressed Avro manifests and enforces the block limit",
    "Paimon enforces cumulative manifest limits before decoding admitted bytes",
    "Paimon retains the reservation through the last consumer and releases on stop",
    "Paimon preserves corrupt input failures through later refusals and reopens",
}

POLICY_CASES = {
    "A failed physical inventory cannot erase a bound Paimon veto",
    "The replan veto only matches explicit Paimon table functions",
    "A Paimon name can only veto acceleration and cannot override sibling policies",
}

SESSION_CASE = "Paimon GPU planning is a session request"
SIGNED_SQL = "[paimon_signed_sql]"
SIGNED_CASES = {"Bound Paimon joins keep their original rows or fail before execution"}

ORACLE_CASES = {
    "Paimon SDK copies append rows at the bound snapshot before closing the reader",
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
    if (
        not names
        or not all(n and n.strip() for n in names)
        or len(names) != len(set(names))
    ):
        raise ValueError("missing or duplicate Catch2 case names")
    return set(names)


def check_structure(root, children):
    for node in root.iter():
        if (node.tail or "").strip() or (
            node.tag in children and (node.text or "").strip()
        ):
            raise ValueError(f"unexpected text in Catch2 {node.tag}")
        allowed = children.get(node.tag, ())
        if any(item.tag not in allowed for item in node):
            raise ValueError(f"unexpected Catch2 child in {node.tag}")


def valid_location(filename, line):
    return bool((filename or "").strip() and re.fullmatch(r"[1-9][0-9]*", line or ""))


def matches_group(tags, selector):
    if selector == SIGNED_SQL:
        return tags == "[.]" + SIGNED_SQL
    tokens = re.findall(r"\[[^\[\]]+\]", tags)
    return (
        "".join(tokens) == tags
        and len(tokens) == len({token.casefold() for token in tokens})
        and selector in tokens
        and all(tag[1].isalnum() for tag in tokens)
    )


def read_discovery(discovery_path, selector, minimum, required):
    discovery = ET.parse(discovery_path).getroot()
    if discovery.tag != "MatchingTests":
        raise ValueError("unexpected Catch2 discovery report")
    check_structure(
        discovery,
        {
            "MatchingTests": {"TestCase"},
            "TestCase": {"Name", "Tags", "ClassName", "SourceInfo"},
            "SourceInfo": {"File", "Line"},
        },
    )
    cases = discovery.findall("TestCase")
    if any(
        len(case.findall("Name")) != 1
        or len(case.findall("Tags")) != 1
        or len(case.findall("ClassName")) != 1
        or not matches_group(case.findtext("Tags") or "", selector)
        for case in cases
    ):
        raise ValueError(f"discovery returned a case outside {selector}")
    discovered = unique_names([case.findtext("Name") for case in cases])
    locations = {}
    for case in cases:
        (source,) = case.findall("SourceInfo")
        (filename,) = source.findall("File")
        (line,) = source.findall("Line")
        if not valid_location(filename.text, line.text):
            raise ValueError("missing Catch2 test location")
        locations[case.findtext("Name")] = (filename.text, line.text)
    if len(discovered) < minimum:
        raise ValueError(
            f"discovered {len(discovered)} cases, expected at least {minimum}"
        )
    if missing := required - discovered:
        raise ValueError(
            f"required Catch2 cases were not discovered: {sorted(missing)}"
        )

    return locations


def verify_execution(execution_path, selector, locations):
    discovered = locations.keys()
    execution = ET.parse(execution_path).getroot()
    if (
        execution.tag != "Catch2TestRun"
        or execution.get("filters") != selector
        or execution.get("xml-format-version") != "3"
    ):
        raise ValueError("unexpected Catch2 execution report")
    body = {"Expression", "Section", "Info", "Warning"}
    check_structure(
        execution,
        {
            "Catch2TestRun": {"TestCase", "OverallResults", "OverallResultsCases"},
            "TestCase": body | {"OverallResult"},
            "Section": body | {"OverallResults"},
            "OverallResult": {"StdOut", "StdErr"},
            "OverallResults": set(),
            "OverallResultsCases": set(),
            "Expression": {"Original", "Expanded"},
        },
    )
    cases = execution.findall("TestCase")
    if any(not matches_group(case.get("tags", ""), selector) for case in cases):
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
    # --success lets us check each case even when an input-only SECTION
    # leaves its assertions to the surrounding test body.
    count = 0
    for case in cases:
        name = case.get("name")
        if (case.get("filename"), case.get("line")) != locations[name]:
            raise ValueError(f"Catch2 case location differs from discovery: {name}")
        outcomes = case.findall("OverallResult")
        if len(outcomes) != 1 or outcomes[0].attrib != {
            "success": "true",
            "skips": "0",
        }:
            raise ValueError(f"case did not pass without skips: {case.get('name')}")
        expressions = case.findall(".//Expression")
        if not expressions or any(
            node.get("success") != "true"
            or not valid_location(node.get("filename"), node.get("line"))
            or not node.get("type", "").strip()
            or [item.tag for item in node] != ["Original", "Expanded"]
            or any(not (item.text or "").strip() for item in node)
            for node in expressions
        ):
            raise ValueError(f"missing or failed assertions: {case.get('name')}")
        count += len(expressions)
        for section in case.iter("Section"):
            results = section.findall("OverallResults")
            if len(results) != 1 or results[0].attrib != {
                "successes": str(len(section.findall(".//Expression"))),
                "failures": "0",
                "expectedFailures": "0",
                "skipped": "false",
            }:
                raise ValueError("inconsistent Catch2 section summary")
    if assertions[0].attrib != {**expected, "successes": str(count)}:
        raise ValueError("inconsistent Catch2 assertion summary")
    return len(executed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("reports", type=Path)
    parser.add_argument(
        "--stock-controls",
        action="store_true",
        help="Test only the stock SDK and shared Arrow when native planning is absent",
    )
    parser.add_argument("--sql-policy", choices=("bound", "session"))
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    groups = GROUPS.copy()
    if args.sql_policy:
        policy = POLICY_CASES.copy()
        if args.sql_policy == "session":
            policy.add(SESSION_CASE)
        groups["policy"] = ("[paimon_sql_policy]", len(policy), policy)
        groups["signed-sql"] = (SIGNED_SQL, len(SIGNED_CASES), SIGNED_CASES)
    for group, (selector, minimum, required) in groups.items():
        if group == "plan" and args.stock_controls:
            print("plan: NOT RUN (stock controls only)", flush=True)
            continue
        output = args.reports.resolve() / group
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
        locations = read_discovery(discovery, selector, minimum, required)
        subprocess.run(
            [*command, "--success", "--out", str(execution)], env=env, check=True
        )
        count = verify_execution(execution, selector, locations)
        print(f"{group}: {count} cases passed", flush=True)
    message = (
        "Stock SDK and Arrow passed. Native planning NOT RUN."
        if args.stock_controls
        else "All Paimon SDK-on groups passed"
    )
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as stream:
            stream.write(f"- {message}\n")


if __name__ == "__main__":
    main()
