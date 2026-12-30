# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Validate Catch2 XML from discovery and the corresponding execution."""

import re
import xml.etree.ElementTree as ET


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
    if selector in ("[paimon_signed_cpu]", "[paimon_e2e]", "[paimon_e2e_history]"):
        tokens = re.findall(r"\[[^\[\]]+\]", tags)
        return "".join(tokens) == tags and sorted(tokens) == sorted(
            ("[.]", "[isolated_context]", selector)
        )
    if selector in ("[dv3073sdk_host]", "[dv3073sdk_device]"):
        return tags == "[.][dv3073sdk]" + selector
    if selector in ("[paimon_signed_sql]", "[paimon_signed_capabilities]"):
        return tags == "[.]" + selector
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


def verify_execution(execution_path, selector, locations, *, verbose=True):
    discovered = locations.keys()
    execution = ET.parse(execution_path).getroot()
    if (
        execution.tag != "Catch2TestRun"
        or execution.get("filters") != selector
        or execution.get("xml-format-version") != "3"
    ):
        raise ValueError("unexpected Catch2 execution report")
    body = {"Expression", "Section", "Info", "Warning"}
    if not verbose:
        body = set()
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
        if not verbose:
            continue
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
    if not verbose:
        # --warn NoAssertions fails a case without assertions.
        value = assertions[0].get("successes", "")
        if not re.fullmatch(r"[1-9][0-9]*", value) or int(value) < len(cases):
            raise ValueError("missing Catch2 assertions")
        count = int(value)
    if assertions[0].attrib != {**expected, "successes": str(count)}:
        raise ValueError("inconsistent Catch2 assertion summary")
    return len(executed)
