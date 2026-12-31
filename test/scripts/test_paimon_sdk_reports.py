#!/usr/bin/env python3
# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

from io import StringIO
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from run_paimon_sdk_tests import (
    SHARED_NATIVE_MODULES,
    CAPABILITY_CASES,
    COMPONENT_CASES,
    DESCRIPTOR_CASES,
    DV_SDK_CASES,
    MOR_POLICY_CASES,
    NATIVE_CASES,
    GROUPS,
    CASES,
    HISTORY_CASES,
    POLICY_CASES,
    READ_PLAN_CASES,
    SESSION_REQUIRED,
    SIGNED_SQL,
    read_discovery,
    verify_execution,
)


# Keep these regression inputs independent of the driver's required sets.
POOL_CASE = "Paimon protects unreturned scan pools during layout construction"
MAPPING_CASE = "Paimon charges live file mappings once across two scans"
CTE_CASE = "Opaque Paimon fallback respects CTE definition order"
SOURCE = "<SourceInfo><File>plan.cpp</File><Line>10</Line></SourceInfo>"
EXPRESSION = (
    '<Expression success="true" filename="plan.cpp" line="12" type="REQUIRE">'
    "<Original>rows == 3</Original><Expanded>3 == 3</Expanded></Expression>"
)
DISCOVERY = f"<MatchingTests><TestCase><Name>planner</Name><ClassName/><Tags>[planner]</Tags>{SOURCE}</TestCase></MatchingTests>"
ASSERTIONS = (
    '<OverallResults successes="1" failures="0" expectedFailures="0" skips="0"/>'
)
EXECUTION = f"""<Catch2TestRun filters="[planner]" xml-format-version="3">
<TestCase name="planner" tags="[planner]" filename="plan.cpp" line="10">{EXPRESSION}<OverallResult success="true" skips="0"/></TestCase>
{ASSERTIONS}
<OverallResultsCases successes="1" failures="0" expectedFailures="0" skips="0"/>
</Catch2TestRun>"""


class PaimonSdkReportsTest(unittest.TestCase):
    def verify(
        self, discovery=DISCOVERY, execution=EXECUTION, minimum=1, required=frozenset()
    ):
        return verify_execution(
            StringIO(execution),
            "[planner]",
            read_discovery(StringIO(discovery), "[planner]", minimum, required),
        )

    def test_matching_pass(self):
        self.assertEqual(1, self.verify(required={"planner"}))

    def test_bad_group_tokens(self):
        for tags in (
            "[planner]junk",
            "[planner][planner]",
            "[.][planner]",
            "[planner][PLANNER]",
            "[planner][ ]",
            "[planner][!benchmark]",
        ):
            with self.subTest(tags=tags), self.assertRaises(ValueError):
                self.verify(discovery=DISCOVERY.replace("[planner]", tags))
            with self.subTest(tags=tags), self.assertRaises(ValueError):
                self.verify(
                    execution=EXECUTION.replace('tags="[planner]"', f'tags="{tags}"')
                )

    def test_required_case_cannot_be_replaced(self):
        with self.assertRaisesRegex(ValueError, "required Catch2 cases"):
            self.verify(required={"other reader"})

    def test_empty_or_short_discovery(self):
        with self.assertRaises(ValueError):
            self.verify(discovery="<MatchingTests/>")
        with self.assertRaises(ValueError):
            self.verify(minimum=2)

    def test_different_or_duplicate_cases(self):
        with self.assertRaises(ValueError):
            self.verify(execution=EXECUTION.replace("planner", "other reader"))
        with self.assertRaisesRegex(ValueError, "duplicate Catch2 case names"):
            self.verify(
                discovery=DISCOVERY.replace(
                    "</MatchingTests>", DISCOVERY.removeprefix("<MatchingTests>")
                )
            )

    def test_case_location_must_match_discovery(self):
        for bad in (
            EXECUTION.replace('filename="plan.cpp"', "", 1),
            EXECUTION.replace('filename="plan.cpp"', 'filename="other.cpp"', 1),
            EXECUTION.replace('line="10"', ""),
            EXECUTION.replace('line="10"', 'line="12"'),
        ):
            with self.subTest(xml=bad), self.assertRaises(ValueError):
                self.verify(execution=bad)
        with self.assertRaises(ValueError):
            self.verify(discovery=DISCOVERY.replace("<ClassName/>", ""))

    def test_failure_or_skip_with_successful_totals(self):
        for bad_outcome in ('success="false" skips="0"', 'success="true" skips="1"'):
            with self.subTest(bad_outcome=bad_outcome):
                with self.assertRaises(ValueError):
                    self.verify(
                        execution=EXECUTION.replace(
                            'success="true" skips="0"', bad_outcome
                        )
                    )

    def test_conflicting_xml(self):
        for bad in (
            EXECUTION.replace('success="true"', 'success="false"', 1),
            EXECUTION.replace("</TestCase>", '<TestCase name="foreign"/></TestCase>'),
            EXECUTION.replace("</TestCase>", "<Section/></TestCase>"),
            EXECUTION.replace('filters="[planner]"', 'filters="[other]"'),
            EXECUTION.replace('successes="1"', 'successes="2"', 1),
        ):
            with self.subTest(xml=bad), self.assertRaises(ValueError):
                self.verify(execution=bad)
        for bad in (
            DISCOVERY.replace("</Name>", "</Name><Name>incorrect</Name>"),
            DISCOVERY.replace(
                "</Tags>", "</Tags><ClassName>A</ClassName><ClassName>B</ClassName>"
            ),
            DISCOVERY.replace("</Tags>", "</Tags><Tags>[other]</Tags>"),
            DISCOVERY.replace("</TestCase>", "<TestCase/></TestCase>"),
        ):
            with self.subTest(xml=bad), self.assertRaises(ValueError):
                self.verify(discovery=bad)

    def test_summary_text_cannot_hide_failure(self):
        for tag in ("OverallResults", "OverallResultsCases"):
            summary = ASSERTIONS.replace("OverallResults", tag)
            bad = summary[:-2] + f">Fatal Error</{tag}>"
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                self.verify(execution=EXECUTION.replace(summary, bad))

    def test_missing_assertion_evidence(self):
        for invalid in (
            '<Expression success="true"/>',
            EXPRESSION.replace('filename="plan.cpp"', ""),
            EXPRESSION.replace('line="12"', 'line="0"'),
            EXPRESSION.replace('type="REQUIRE"', ""),
            EXPRESSION.replace("<Original>rows == 3</Original>", ""),
            EXPRESSION.replace("3 == 3", "  "),
            EXPRESSION.replace("</Expanded>", "</Expanded><Expanded>3</Expanded>"),
            EXPRESSION + "Fatal Error",
        ):
            with self.subTest(xml=invalid), self.assertRaises(ValueError):
                self.verify(execution=EXECUTION.replace(EXPRESSION, invalid))
        for invalid in (
            "",
            SOURCE * 2,
            SOURCE.replace("</Line>", "</Line><Line>20</Line>"),
        ):
            with self.subTest(xml=invalid), self.assertRaises(ValueError):
                self.verify(discovery=DISCOVERY.replace(SOURCE, invalid))

    def test_nested_evidence(self):
        section = '<Section name="input"><OverallResults successes="0" failures="0" expectedFailures="0" skipped="false"/></Section>'
        valid = EXECUTION.replace("<Expression", section + "<Expression")
        self.assertEqual(1, self.verify(execution=valid))
        for bad in (
            valid.replace('successes="0"', 'successes="77"'),
            valid.replace(
                "</Section>", '<OverallResult success="false" skips="4"/></Section>'
            ),
            valid.replace(
                ASSERTIONS, ASSERTIONS[:-2] + "><TestCase/></OverallResults>"
            ),
            valid.replace("<Expression", "<StdErr><Expression").replace(
                "<OverallResult success=", "</StdErr><OverallResult success="
            ),
        ):
            with self.subTest(xml=bad), self.assertRaises(ValueError):
                self.verify(execution=bad)
        for bad in ("<SourceInfo><TestCase/></SourceInfo>", "<Tags><TestCase/></Tags>"):
            with self.subTest(xml=bad), self.assertRaises(ValueError):
                self.verify(
                    discovery=DISCOVERY.replace("</TestCase>", bad + "</TestCase>")
                )

    def test_missing_totals_and_truncated_output(self):
        with self.assertRaises(ValueError):
            self.verify(
                execution=EXECUTION.replace("OverallResultsCases", "OverallResults")
            )
        with self.assertRaises(ET.ParseError):
            self.verify(execution=EXECUTION.removesuffix("</Catch2TestRun>"))

    def test_incomplete_or_failed_assertion_summary(self):
        for bad_summary in (
            "",
            ASSERTIONS + ASSERTIONS,
            ASSERTIONS.replace('successes="1"', 'successes="0"'),
            ASSERTIONS.replace('successes="1"', 'successes="missing"'),
            ASSERTIONS.replace('failures="0"', 'failures="1"'),
            ASSERTIONS.replace('expectedFailures="0"', 'expectedFailures="1"'),
            ASSERTIONS.replace('skips="0"', 'skips="1"'),
        ):
            with self.subTest(summary=bad_summary):
                with self.assertRaises(ValueError):
                    self.verify(execution=EXECUTION.replace(ASSERTIONS, bad_summary))


class DriverTests(unittest.TestCase):
    def run_driver(self, mode, *, omit=None, component=None, drop=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "catch"
            binary.write_text(
                f"#!{sys.executable}\n"
                + r"""
import json, os, sys
from pathlib import Path
import xml.etree.ElementTree as ET

tag = sys.argv[1]
if tag == "[paimon_signed_capabilities]":
    assert Path(os.environ["SIRIUS_PAIMON_KEYED_DB"]) == Path(os.environ["EXPECTED_KEYED"])
names = json.loads(os.environ["CASE_NAMES"])[tag]
mode = os.environ["MODE"]
listing = "--list-tests" in sys.argv
if mode.startswith("tag-") and tag != "[arrow_driver]":
    mode = "ok"
if tag == "[arrow_driver]" and not mode.startswith(("arrow-", "tag-")):
    mode = "ok"
if tag == "[paimon_sql_policy]" and mode == "policy-omit":
    names[0] = "unrelated policy"
if mode == "signed-empty" and tag == "[paimon_signed_sql]":
    names = []
if mode == "empty":
    names = []
if mode == "replace-java" and tag == "[paimon_append_plan]":
    java = "Paimon plans Java uncompressed Avro manifests and enforces the block limit"
    names = [name for name in names if name != java] + ["unrelated replacement"]
if mode == "omit":
    names = names[1:] + ["unrelated replacement"]
if mode.startswith("arrow-replace-") and tag == "[arrow_driver]":
    names[int(mode[-1])] = "unrelated replacement"
if mode == "arrow-short" and tag == "[arrow_driver]":
    names = names[:-1]
if mode == "missing" and not listing:
    names = names[1:]
doc = ET.Element("MatchingTests" if listing else "Catch2TestRun")
if not listing:
    assert ("--warn" in sys.argv if tag in ("[paimon_e2e]", "[paimon_e2e_history]") else "--success" in sys.argv)
    doc.set("xml-format-version", "3")
    doc.set("filters", tag if mode != "wrong-filter" else "[other]")
tags = "[other]" + tag + "[more]"
if tag in ("[dv3073sdk_host]", "[dv3073sdk_device]"):
    tags = "[.][dv3073sdk]" + tag
    root = Path(os.environ["SIRIUS_TEST_DV_ROOT"])
    assert root.is_absolute() and (root / "groups/snapshot/snapshot-4").is_file() and (root / "history/snapshot/snapshot-6").is_file()
if tag in ("[paimon_signed_sql]", "[paimon_signed_capabilities]") and mode != "signed-visible":
    tags = "[.]" + tag
if tag in ("[paimon_e2e]", "[paimon_e2e_history]"):
    assert listing or mode == "physical-ci-revisions-pass"
    tags = "[.][isolated_context]" + tag
    if mode == "hidden-empty":
        names = []
if mode == "tag-wrong":
    tags = "[unrelated]"
if mode == "tag-missing":
    tags = ""
if mode == "tag-run" and not listing:
    tags = "[unrelated]"
if mode == "tag-list" and listing:
    tags = "[unrelated]"
if mode == "arrow-swapped" and tag == "[arrow_driver]" and not listing:
    names[0], names[1] = names[1], names[0]
for line, name in enumerate(names, start=10):
    if listing:
        node = ET.SubElement(doc, "TestCase")
        ET.SubElement(node, "Name").text = name
        ET.SubElement(node, "ClassName")
        ET.SubElement(node, "Tags").text = tags
        source = ET.SubElement(node, "SourceInfo")
        ET.SubElement(source, "File").text = "plan.cpp"
        ET.SubElement(source, "Line").text = str(line)
    else:
        node = ET.SubElement(doc, "TestCase", name=name, tags=tags, filename="plan.cpp", line=str(line))
        if (mode != "vacant" or name != names[0]) and tag not in ("[paimon_e2e]", "[paimon_e2e_history]"):
            expr = ET.SubElement(node, "Expression", success="true", filename="plan.cpp", line="12", type="REQUIRE")
            if mode != "hollow":
                ET.SubElement(expr, "Original").text = "rows == 3"
                ET.SubElement(expr, "Expanded").text = "3 == 3"
        if mode == "contradiction":
            ET.SubElement(node, "Failure")
        ET.SubElement(node, "OverallResult", success="true", skips=str(int(mode=="skip")))
if not listing:
    totals = dict(successes=str(len(names)), failures="0", expectedFailures="0", skips="0")
    ET.SubElement(doc, "OverallResults", totals)
    ET.SubElement(doc, "OverallResultsCases", totals)
ET.ElementTree(doc).write(sys.argv[sys.argv.index("--out")+1])
if mode == "physical-ci-revisions-pass" and not listing and tag in ("[paimon_e2e]", "[paimon_e2e_history]"):
    import hashlib, pathlib
    sys.path.insert(0, os.environ["MOCK_CORPUS_DIR"])
    from test_direct_decode import write_fixture
    is_history = tag == "[paimon_e2e_history]"
    roles = ("history", "history-latest-control") if is_history else ("gpu", "forced-cpu")
    evidence = pathlib.Path(os.environ["SIRIUS_PAIMON_E2E_ARTIFACTS"])
    runtime_cfg = json.loads(os.environ["MOCK_RUNTIME_IMAGES"])
    for role in roles:
        (evidence / role).mkdir(exist_ok=True)
        for fname in ("sql.log", "sirius-original.yaml"):
            (evidence / role / fname).write_text(role + fname)
        rel_tel = pathlib.Path("telemetry", role)
        (evidence / role / "telemetry-directory.txt").write_text(str(rel_tel))
        checked = evidence / role / "checked-streams"
        checked.mkdir(exist_ok=True)
        entities = ("Query", "Task", "DataBatch")
        if role != "forced-cpu":
            entities += ("Plan", "Operator", "ExecutorThread", "ThreadGroup", "GpuDevice", "QueryGroup", "Worker", "Engine")
        for entity in entities:
            payload = ("{}" + chr(10)) if role != "forced-cpu" else ""
            (evidence / rel_tel / entity).mkdir(parents=True, exist_ok=True)
            (evidence / rel_tel / entity / "observed.ndjson").write_text(payload)
            (checked / (entity + ".ndjson")).write_text(payload)
        mapped = list(runtime_cfg["core"]) + (list(runtime_cfg["plugins"]) if role != "forced-cpu" else [])
        maps = (chr(10).join(
            f'{idx+1:x}000-{idx+2:x}000 r-xp 00000000 {os.major(img["device"]):x}:{os.minor(img["device"]):x} {img["inode"]} {img["path"]}'
            for idx, img in enumerate(mapped)
        ) + chr(10)).encode()
        (evidence / role / "runtime-maps.txt").write_bytes(maps)
        ident = {
            "pid": os.getpid(),
            "images": runtime_cfg["images"],
            "binary_sha256": hashlib.sha256(pathlib.Path(sys.argv[0]).read_bytes()).hexdigest(),
            "maps_sha256": hashlib.sha256(maps).hexdigest(),
        }
        (evidence / role / "runtime-identity.json").write_text(json.dumps(ident))
    write_fixture(is_history, descriptor=True)
if (mode == "exit" and not listing) or (mode=="discovery-exit" and listing) or (mode=="arrow-exit" and tag=="[arrow_driver]" and not listing):
    sys.exit(42)
"""
            )
            binary.chmod(0o700)
            reports = root / "reports"
            installation = Path(
                ".duckdb/extensions/v2.0.1/linux_amd64/paimon.duckdb_extension"
            )
            provider = root / installation
            provider.parent.mkdir(parents=True)
            provider.write_bytes(b"not an ELF")
            names = {
                tag: sorted(required)
                + [f"extra {i}" for i in range(minimum - len(required))]
                for tag, minimum, required in GROUPS.values()
            }
            plan = set(names.pop("[paimon_append_plan]")) | {POOL_CASE}
            names["[paimon_sql_policy]"] = sorted(POLICY_CASES)
            policy = "bound" if mode == "bound" else "session"
            options = []
            if mode.startswith("physical-"):
                policy = "bound"
                options = [
                    (
                        "--planner-read-plan"
                        if mode == "physical-planner"
                        else "--read-plan"
                    )
                ]
                plan.remove(
                    "Paimon plans bound and historical append snapshots without authorizing direct reads"
                )
                plan.update(DESCRIPTOR_CASES, {MAPPING_CASE})
                names["[paimon_read_plan]"] = sorted(READ_PLAN_CASES)
                names["[paimon_sdk_merge]"] = [
                    "Paimon MERGE binds the physical plan to the scheduled files and partition"
                ]
                if mode == "physical-omit":
                    names["[paimon_read_plan]"][0] = "unrelated replacement"
            if mode == "stock":
                options.append("--stock-controls")
                if component:
                    options.extend(["--component", component])
            else:
                names["[paimon_append_plan]"] = sorted(plan)
            for key, cases in COMPONENT_CASES.items():
                if key == component or "--read-plan" in options:
                    for tag, required in cases.items():
                        names[f"[{tag}]"] = sorted(required)
            if "--read-plan" in options:
                for tag, required in DV_SDK_CASES.items():
                    names[f"[{tag}]"] = sorted(required)
                for tag, required in NATIVE_CASES.items():
                    names[f"[{tag}]"].extend(sorted(required))
            extra_env = {}
            expected_ci_revs = None
            if mode in (
                "physical-session",
                "physical-opt-out",
                "physical-ci-revisions-pass",
                "physical-ci-revisions-mismatch",
                "physical-leaf-symlink",
            ):
                policy = "session"
                names["[paimon_signed_capabilities]"] = sorted(CAPABILITY_CASES)
                names["[paimon_sql_policy]"].extend(sorted(MOR_POLICY_CASES))
                revs_obj = dict.fromkeys(
                    ("base", "head", "duckdb", "sirius", "paimon_sdk"), "a" * 40
                )
                for file in [
                    "libpaimon.so",
                    *SHARED_NATIVE_MODULES.values(),
                ]:
                    (root / file).write_bytes(b"not an ELF")
                if mode == "physical-leaf-symlink":
                    (root / "libpaimon.so").unlink()
                    (root / "libpaimon.so.0.5").write_bytes(b"not an ELF")
                    (root / "libpaimon.so").symlink_to(root / "libpaimon.so.0.5")
                alias = root / "parent-link"
                alias.symlink_to(root)
                extra_env = dict(
                    SIRIUS_TEST_PAIMON_SDK_LIB_DIR=str(alias),
                    SIRIUS_PAIMON_TEST_EXTENSION=str(alias / installation),
                )
                if mode == "physical-opt-out":
                    extra_env["SIRIUS_PAIMON_KEYED_DB"] = ""
                elif mode != "physical-session":
                    extra_env["SIRIUS_PAIMON_KEYED_DB"] = str(alias)
                if mode in (
                    "physical-ci-revisions-pass",
                    "physical-ci-revisions-mismatch",
                ):
                    git_env = dict(
                        os.environ,
                        GIT_AUTHOR_NAME="Test",
                        GIT_AUTHOR_EMAIL="test@example.org",
                        GIT_COMMITTER_NAME="Test",
                        GIT_COMMITTER_EMAIL="test@example.org",
                    )

                    def git(directory, *git_args):
                        return subprocess.check_output(
                            ["git", "-C", str(directory), *git_args],
                            env=git_env,
                            text=True,
                        ).strip()

                    ws = root.resolve() / "workspace"
                    duck = ws / "duckdb"
                    duck.mkdir(parents=True)
                    git(duck, "init", "-q")
                    git(duck, "commit", "-qm", "duckdb", "--allow-empty")
                    duck_sha = git(duck, "rev-parse", "HEAD")
                    git(ws, "init", "-q")
                    git(
                        ws,
                        "update-index",
                        "--add",
                        "--cacheinfo",
                        f"160000,{duck_sha},duckdb",
                    )
                    git(ws, "commit", "-qm", "base")
                    base_sha = git(ws, "rev-parse", "HEAD")
                    git(ws, "commit", "-qm", "head", "--allow-empty")
                    head_sha = git(ws, "rev-parse", "HEAD")
                    git(ws, "commit", "-qm", "merge", "--allow-empty")
                    checkout_sha = git(ws, "rev-parse", "HEAD")
                    sdk_sha = "a" * 40
                    event_path = root.resolve() / "event.json"
                    event_path.write_text(
                        json.dumps(
                            {
                                "pull_request": {
                                    "base": {"sha": base_sha},
                                    "head": {"sha": head_sha},
                                }
                            }
                        )
                    )
                    expected_ci_revs = dict(
                        base=base_sha,
                        head=head_sha,
                        checkout=checkout_sha,
                        sirius=checkout_sha,
                        duckdb=duck_sha,
                        paimon_sdk=sdk_sha,
                    )
                    revs_obj = dict(expected_ci_revs)
                    if mode == "physical-ci-revisions-mismatch":
                        revs_obj["paimon_sdk"] = "b" * 40
                    build_revs = root / "build-revisions.txt"
                    build_revs.write_text(
                        f"Sirius {checkout_sha}\nPaimon {sdk_sha}\nc++\n"
                    )
                    options.extend(
                        ["--ci-build-revisions", str(alias / "build-revisions.txt")]
                    )
                    extra_env.update(
                        GITHUB_WORKSPACE=str(ws),
                        GITHUB_EVENT_PATH=str(event_path),
                        GITHUB_EVENT_NAME="pull_request",
                        GITHUB_SHA=checkout_sha,
                    )
                    if mode == "physical-ci-revisions-pass":
                        nm = root.resolve() / "nm"
                        nm.write_text(
                            "#!/bin/sh\n"
                            'case "$3" in\n'
                            "*/libpaimon.so) p='000a T';;\n"
                            "*) p='    U';;\n"
                            "esac\n"
                            'echo "$p paimon::SplitReadDescriptorBuilder::Create(int)"\n'
                            'echo "$p paimon::SplitReadDescriptorBuilder::Build(int) const"\n'
                            'echo "$p paimon::MergeSpec::UseLookupMerge() const"\n'
                            'echo "$p paimon::FileReadDescriptor::ReadRowSelection() const"\n'
                        )
                        nm.chmod(0o755)
                        resolved_bin = binary.resolve()
                        resolved_root = root.resolve()

                        def img_entry(p):
                            st = p.stat()
                            return {
                                "path": str(p),
                                "sha256": __import__("hashlib")
                                .sha256(p.read_bytes())
                                .hexdigest(),
                                "device": st.st_dev,
                                "inode": st.st_ino,
                            }

                        images_map = {
                            "host": img_entry(resolved_bin),
                            "backend": img_entry(resolved_bin),
                            "provider": img_entry(resolved_root / installation),
                            "sdk": img_entry(resolved_root / "libpaimon.so"),
                        }
                        plugins_list = [
                            img_entry(resolved_root / fname)
                            for fname in SHARED_NATIVE_MODULES.values()
                        ]
                        extra_env.update(
                            PATH=f"{resolved_root}:{os.environ['PATH']}",
                            MOCK_CORPUS_DIR=str(
                                Path(__file__).resolve().parents[1]
                                / "cpp/integration/data/paimon_conformance"
                            ),
                            MOCK_RUNTIME_IMAGES=json.dumps(
                                {
                                    "images": images_map,
                                    "core": list(images_map.values()),
                                    "plugins": plugins_list,
                                }
                            ),
                        )
                revisions = root / "revisions.json"
                revisions.write_text(json.dumps(revs_obj))
                options.extend(["--descriptor-revisions", str(revisions)])
            if policy == "session":
                names["[paimon_sql_policy]"].extend(
                    sorted(SESSION_REQUIRED | {CTE_CASE})
                )
            names["[paimon_e2e]"] = sorted(CASES)
            names["[paimon_e2e_history]"] = sorted(HISTORY_CASES)
            # Independent Catch inventory, not derived from the driver's allowlist.
            names[SIGNED_SQL] = [
                "A signed provider loaded before Sirius retains its binding",
                "Bound Paimon joins keep their original rows or fail before execution",
                "Paimon wide scans preserve safe bound fallback",
            ]
            if "--read-plan" in options:
                names["[paimon_sql_policy]"].append(
                    "Paimon trace requires a regular file without following symlinks"
                )
                names[SIGNED_SQL].extend(
                    [
                        "Paimon HOST admission waits outside the execution slot",
                        "Paimon signed scans distinguish schema publication from snapshot expiry",
                        "Paimon signed admission cancels and resumes behind occupied SQL slots",
                        "Paimon planning and device waits honor query deadlines",
                    ]
                )
            if mode in ("ok", "physical-ci-revisions-pass"):
                names[SIGNED_SQL].append("additional signed SQL case")
            if omit:
                tag, fragment = omit
                selected = names[f"[{tag}]"]
                if fragment == "resources":
                    # Remove the resources translation unit, leave the other
                    # policy sources registered under the same selector.
                    selected[:] = [
                        name
                        for name in selected
                        if not name.startswith(
                            (
                                "Paimon dynamic ",
                                "Paimon shares effective ",
                                "Paimon MERGE ",
                            )
                        )
                    ]
                elif fragment:
                    (idx,) = [i for i, case in enumerate(selected) if fragment in case]
                    missing = selected[idx]
                    if drop:
                        del selected[idx]
                    else:
                        selected[idx] = "unrelated replacement"
                else:
                    selected.clear()
            env = os.environ.copy()
            env.pop("SIRIUS_PAIMON_KEYED_DB", None)
            env["SIRIUS_TEST_DV_ROOT"] = str(root / "wrong")
            if mode != "stock":
                extra_env["HOME"] = str(root.resolve())
                if mode == "wrong-home":
                    other = root / "other" / installation
                    other.parent.mkdir(parents=True)
                    other.write_bytes(provider.read_bytes())
                    extra_env["SIRIUS_PAIMON_TEST_EXTENSION"] = str(other)
                extra_env.setdefault("SIRIUS_PAIMON_TEST_EXTENSION", str(provider))
                options.extend(
                    ["--provider-sha256", hashlib.sha256(b"not an ELF").hexdigest()]
                )
                if mode == "missing-provider-pin":
                    del options[-2:]
                if mode == "wrong-provider":
                    provider.write_bytes(b"wrong")
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("run_paimon_sdk_tests.py")),
                    str(binary),
                    str(reports),
                    *options,
                    *([] if mode == "stock" else ["--sql-policy", policy]),
                ],
                env={
                    **env,
                    **extra_env,
                    "MODE": mode,
                    "EXPECTED_KEYED": str(
                        (
                            Path(__file__).resolve().parents[1]
                            / "cpp/integration/data/paimon_keyed/tpch.db"
                        )
                        if mode == "physical-session"
                        else root.resolve()
                    ),
                    "CASE_NAMES": json.dumps(names),
                    "GITHUB_STEP_SUMMARY": str(root / "summary"),
                },
                capture_output=True,
                text=True,
            )
            if mode == "wrong-home":
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Expected signed provider under HOME", result.stderr)
                self.assertFalse((reports / "plan").exists())
                return
            if mode in ("wrong-provider", "missing-provider-pin"):
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(
                    (
                        "Provider SHA256 mismatch"
                        if mode == "wrong-provider"
                        else "requires --provider-sha256"
                    ),
                    result.stderr,
                )
                self.assertFalse((reports / "plan").exists())
                self.assertFalse((root / "summary").exists())
                return
            if omit:
                self.assertNotEqual(result.returncode, 0)
                if tag in ("paimon_sql_policy", "paimon_append_plan"):
                    group = "policy" if tag == "paimon_sql_policy" else "plan"
                    self.assertTrue((reports / group / "discover.xml").exists())
                    self.assertFalse((reports / group / "run.xml").exists())
                if drop or fragment == "resources":
                    self.assertIn("cases, expected at least", result.stderr)
                elif fragment:
                    self.assertIn(
                        "required Catch2 cases were not discovered", result.stderr
                    )
                    self.assertIn(missing, result.stderr)
                else:
                    self.assertIn(
                        "missing or duplicate Catch2 case names", result.stderr
                    )
                self.assertFalse((root / "summary").exists())
                return
            if mode == "stock":
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse((reports / "policy").exists())
                self.assertFalse((reports / "plan").exists())
                for tag in COMPONENT_CASES.get(component, {}):
                    self.assertTrue((reports / tag / "run.xml").is_file())
                return
            self.assertTrue((reports / "plan/discover.xml").exists(), result.stderr)
            if mode in ("empty", "omit", "replace-java", "discovery-exit"):
                self.assertFalse((reports / "plan/run.xml").exists())
            if mode in (
                "policy-omit",
                "signed-empty",
                "signed-visible",
            ):
                self.assertNotEqual(result.returncode, 0)
                group = "signed-sql" if mode.startswith("signed-") else "policy"
                self.assertTrue((reports / group / "discover.xml").exists())
                self.assertFalse((reports / group / "run.xml").exists())
                self.assertFalse((root / "summary").exists())
            elif mode == "physical-opt-out":
                self.assertIn("Signed keyed capabilities NOT RUN", result.stdout)
                self.assertFalse((reports / "capabilities").exists())
                self.assertTrue((reports / "pair").exists())
                self.assertNotEqual(result.returncode, 0)  # no direct evidence
            elif mode == "physical-session":
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(
                    (reports / "capabilities/run.xml").is_file(), result.stderr
                )
                (attempt,) = (reports / "pair").glob("run-*/report.json")
                report = json.loads(attempt.read_text())
                self.assertEqual(report["sdk_mode"], "descriptor")
                self.assertEqual(report["state"], "FAIL")
                self.assertEqual(
                    report["inputs"]["runtime_images"]["sdk"], "paimon_sdk"
                )
                self.assertEqual(
                    report["inputs"]["artifacts"]["paimon_sdk"]["path"],
                    str(root.resolve() / "libpaimon.so"),
                )
                self.assertEqual(
                    report["inputs"]["artifacts"]["paimon_provider"]["path"],
                    str(root.resolve() / installation),
                )
                self.assertFalse((root / "summary").exists())
            elif mode == "physical-ci-revisions-pass":
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                for group in ("pair", "history"):
                    (attempt,) = (reports / group).glob("run-*/report.json")
                    self.assertTrue((attempt.parent / "build-revisions.txt").is_file())
                    report = json.loads(attempt.read_text())
                    self.assertEqual(report["state"], "PASS", report)
                    self.assertEqual(report["sdk_mode"], "descriptor")
                    self.assertEqual(report["direct_decode"], "PASS")
                    self.assertEqual(report["loaded_module_identity"]["state"], "PASS")
                    self.assertEqual(
                        report["ci_build"],
                        {"event": "pull_request", "revisions": expected_ci_revs},
                    )
                self.assertIn("Direct pair and history passed", result.stdout)
                self.assertTrue((root / "summary").is_file())
            elif mode == "physical-ci-revisions-mismatch":
                self.assertNotEqual(result.returncode, 0)
                (attempt,) = (reports / "pair").glob("run-*/report.json")
                self.assertTrue((attempt.parent / "build-revisions.txt").is_file())
                report = json.loads(attempt.read_text())
                self.assertEqual(report["state"], "FAIL")
                self.assertIn(
                    f"Input revision mismatch for paimon_sdk: expected {'a' * 40}",
                    report["error"],
                )
                self.assertFalse((root / "summary").exists())
            elif mode == "physical-leaf-symlink":
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any((reports / "pair").glob("run-*/report.json")))
                self.assertFalse((root / "summary").exists())
            elif mode == "physical-omit":
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(
                    "required Catch2 cases were not discovered", result.stderr
                )
                self.assertFalse((reports / "read-plan/run.xml").exists())
                self.assertFalse((root / "summary").exists())
            elif mode.startswith("physical-"):
                self.assertEqual(result.returncode, 0, result.stderr)
                for group in (
                    "read-plan",
                    "merge",
                    "dv3073sdk_host",
                    "dv3073sdk_device",
                ):
                    self.assertEqual(
                        (reports / group / "run.xml").exists(), mode == "physical-full"
                    )
            elif mode == "hidden-empty":
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue((reports / "pair/discover.xml").exists())
                self.assertFalse((root / "summary").exists())
            elif mode in ("ok", "bound"):
                self.assertEqual(result.returncode, 0, result.stderr)
                count = len(names["[paimon_sql_policy]"])
                self.assertIn(f"policy: {count} cases passed", result.stdout)
                self.assertIn(
                    f"signed-sql: {len(names[SIGNED_SQL])} cases passed", result.stdout
                )
                for group, (tag, _, _) in GROUPS.items():
                    self.assertIn(
                        f"{group}: {len(names[tag])} cases passed", result.stdout
                    )
            else:
                self.assertNotEqual(result.returncode, 0, result.stdout)
                if mode == "arrow-swapped":
                    self.assertIn("case location differs from discovery", result.stderr)
                if mode.startswith("arrow-replace-"):
                    self.assertIn(
                        "required Catch2 cases were not discovered", result.stderr
                    )
                self.assertFalse((root / "summary").exists())
                self.assertNotIn("arrow: 44 cases passed", result.stdout)

    def test_component_builds(self):
        for component in (None, *COMPONENT_CASES):
            with self.subTest(component=component):
                self.run_driver("stock", component=component)

        self.run_driver(
            "stock", component="append", omit=("paimon_append", "projected chunks stay")
        )

    def test_required_signed_sql(self):
        for mode, fragment in (
            ("bound", "loaded before Sirius"),
            ("physical-full", "loaded before Sirius"),
            ("bound", "wide scans"),
            ("physical-full", "wide scans"),
            ("physical-full", "schema publication"),
            ("physical-full", "signed admission cancels"),
            ("physical-full", "honor query deadlines"),
        ):
            for drop in (True, False):
                with self.subTest(mode=mode, fragment=fragment, drop=drop):
                    self.run_driver(
                        mode, omit=("paimon_signed_sql", fragment), drop=drop
                    )

    def test_required_native_cases(self):
        for tag, fragment in (
            ("paimon_sdk_oracle", "complete merge runs"),
            ("paimon_sdk_oracle", "deletion masks"),
            ("paimon_sdk_oracle", "unknown snapshot"),
            ("paimon_append_plan", "budget coordinator"),
            ("paimon_append_plan", "validates corrupt file metadata"),
            ("paimon_append_plan", "SDK predicate pushdown"),
            ("paimon_sql_policy", "regular file without following symlinks"),
            ("paimon_sql_policy", "predicate translator"),
            ("paimon_sql_policy", "resources"),
            ("paimon_signed_capabilities", "statement floor"),
            ("paimon_signed_capabilities", "MOR value pushdown"),
            ("paimon_append", "projected chunks stay"),
            ("paimon_append", "exact reader rows once"),
            ("paimon_append", "minimum grant from compaction"),
            ("paimon_append", "DV compaction accounts"),
            ("paimon_signed_sql", "HOST admission waits"),
            ("paimon_append", "DV pruning fits"),
            ("paimon_admission_failure", None),
            ("paimon_limit_fanout", None),
            ("paimon_dv", None),
            ("dv3073sdk_host", "nonadjacent groups"),
            ("dv3073sdk_device", "snapshots four six and four"),
            ("paimon_deduplicate", "validates decoded runs"),
        ):
            with self.subTest(tag=tag, fragment=fragment):
                self.run_driver("physical-session", omit=(tag, fragment))

    def test_entry(self):
        for mode, tag, case in (
            ("bound", "paimon_append_plan", POOL_CASE),
            ("physical-planner", "paimon_append_plan", MAPPING_CASE),
            ("ok", "paimon_sql_policy", CTE_CASE),
        ):
            for drop in (True, False):
                with self.subTest(case=case, drop=drop):
                    self.run_driver(mode, omit=(tag, case), drop=drop)
        for mode in (
            "ok",
            "physical-full",
            "wrong-home",
            "wrong-provider",
            "missing-provider-pin",
            "physical-session",
            "physical-opt-out",
            "physical-ci-revisions-pass",
            "physical-ci-revisions-mismatch",
            "physical-leaf-symlink",
            "physical-omit",
            "physical-planner",
            "hidden-empty",
            "empty",
            "vacant",
            "hollow",
            "arrow-swapped",
            "wrong-filter",
            "contradiction",
            "omit",
            "replace-java",
            "missing",
            "skip",
            "exit",
            "discovery-exit",
            "arrow-exit",
            "policy-omit",
            "bound",
            "signed-empty",
            "signed-visible",
            "arrow-short",
            "arrow-replace-0",
            "arrow-replace-1",
            "tag-wrong",
            "tag-missing",
            "tag-run",
            "tag-list",
        ):
            with self.subTest(mode=mode):
                self.run_driver(mode)
