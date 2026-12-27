"""Exercise the launcher's real CLI; child fixtures do not execute a GPU."""

import errno
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from run_e2e import (
    SHARED_NATIVE_MODULES,
    runtime_expectations,
    shared_native_modules,
    verify_runtime_identity,
    verify_build_revisions,
)


RUNNER = Path(__file__).resolve().with_name("run_e2e.py")
SOURCE = "<ClassName/><SourceInfo><File>test.cpp</File><Line>4</Line></SourceInfo>"
XML = """<Catch2TestRun catch2-version="3.16.1" xml-format-version="3" filters="[paimon_e2e]">
<TestCase name="Paimon E2E append snapshot GPU" filename="test.cpp" line="4" tags="[.][isolated_context][paimon_e2e]"><OverallResult success="true" skips="0"/></TestCase>
<TestCase name="Paimon E2E forced CPU rejects GPU qualification" filename="test.cpp" line="4" tags="[.][isolated_context][paimon_e2e]"><OverallResult success="true" skips="0"/></TestCase>
<OverallResults successes="8" failures="0" expectedFailures="0" skips="0"/>
<OverallResultsCases successes="2" failures="0" expectedFailures="0" skips="0"/>
</Catch2TestRun>"""


class E2ERunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.binary = self.root / "test-binary"

    def test_signed_discovery_command(self):
        xml = self.root / "discovery.xml"
        case = (
            "<TestCase><Name>Signed Paimon CPU scan delegates the bound snapshot</Name>"
            "<Tags>[.][isolated_context][paimon_signed_cpu]</Tags>"
            + SOURCE
            + "</TestCase>"
        )
        for body in (case, "", case + case, case.replace("isolated_context", "wrong")):
            xml.write_text(f"<MatchingTests>{body}</MatchingTests>")
            proc = subprocess.run(
                [sys.executable, RUNNER, "--check-signed-discovery", xml],
                capture_output=True,
            )
            self.assertEqual(proc.returncode == 0, body == case, proc.stderr)

    def test_anchor_parent_loss(self):
        # Grandchild holds stdout open, even after the direct child exits.
        for lose_status in (False, True):
            control, writer = os.pipe()
            reader, status = os.pipe()
            code = (
                "import subprocess, sys, time; "
                "subprocess.Popen([sys.executable, '-c', "
                "'import time; print(1, flush=True); time.sleep(30)']); "
                + ("" if lose_status else "time.sleep(30)")
            )
            if lose_status:
                os.close(reader)
            with subprocess.Popen(
                [
                    sys.executable,
                    RUNNER.with_name("process_anchor.py"),
                    str(control),
                    str(status),
                    sys.executable,
                    "-c",
                    code,
                ],
                start_new_session=True,
                pass_fds=(control, status),
                stdout=subprocess.PIPE,
            ) as anchor:
                os.close(control)
                os.close(status)
                try:
                    if not lose_status:
                        self.assertTrue(select.select([anchor.stdout], [], [], 5)[0])
                        self.assertEqual(anchor.stdout.readline(), b"1\n")
                        os.close(writer)
                        writer = None
                    self.assertEqual(anchor.wait(timeout=5), -signal.SIGKILL)
                    self.assertIn(anchor.communicate(timeout=5)[0].strip(), (b"", b"1"))
                finally:
                    if writer is not None:
                        os.close(writer)
                    if not lose_status:
                        os.close(reader)
                    if anchor.returncode is None:
                        os.killpg(anchor.pid, signal.SIGKILL)

    def invoke(
        self,
        xml=XML,
        ending="",
        *,
        expected=0,
        bad_hash=False,
        timeout=3,
        mode=0o755,
        extra=(),
        env=None,
        selector="[paimon_e2e]",
        discovery=(
            "<MatchingTests>"
            "<TestCase><Name>Paimon E2E append snapshot GPU</Name>"
            "<Tags>[.][isolated_context][paimon_e2e]</Tags>" + SOURCE + "</TestCase>"
            "<TestCase><Name>Paimon E2E forced CPU rejects GPU qualification</Name>"
            "<Tags>[.][isolated_context][paimon_e2e]</Tags>" + SOURCE + "</TestCase>"
            "</MatchingTests>"
        ),
        runner=RUNNER,
        route=True,
        descriptor=False,
    ):
        self.binary.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, signal, sys, time\n"
            f"assert sys.argv[1] == {selector!r}\n"
            "if sys.argv[2] == '--list-tests':\n"
            "    assert sys.argv[3:5] == ['--reporter', 'xml']\n"
            f"    pathlib.Path(sys.argv[sys.argv.index('--out')+1]).write_text({discovery!r})\n"
            "    raise SystemExit(0)\n"
            "assert sys.argv[2:6] == ['--warn', 'NoAssertions', '--reporter', 'xml']\n"
            "pathlib.Path('launched').write_text('yes')\n"
            + (
                f"pathlib.Path(sys.argv[sys.argv.index('--out')+1]).write_text({xml!r})\n"
                if xml is not None
                else ""
            )
            + ending
            + (
                f"\nsys.path.insert(0, {str(RUNNER.parent)!r})\nfrom test_direct_decode import write_fixture\nwrite_fixture({selector == '[paimon_e2e_history]'}, descriptor={descriptor})\n"
                if route and selector != "[paimon_signed_cpu]"
                else ""
            )
        )
        self.binary.chmod(mode)
        digest = (
            "0" * 64
            if bad_hash
            else hashlib.sha256(self.binary.read_bytes()).hexdigest()
        )
        output = self.root / "attempts"
        result = subprocess.run(
            [
                sys.executable,
                str(runner),
                "--binary",
                str(self.binary),
                "--sha256",
                digest,
                "--output",
                str(output),
                "--timeout",
                str(timeout),
                *extra,
            ],
            capture_output=True,
            text=True,
            timeout=10,
            env={
                "SIRIUS_METADATA_TEST_WAREHOUSE": str(RUNNER.parent / "warehouse"),
                **(env or os.environ),
            },
        )
        reports = list(output.glob("run-*/report.json"))
        self.assertEqual(len(reports), 1, result.stdout + result.stderr)
        self.attempt = reports[0].parent
        report_bytes = reports[0].read_bytes()
        self.report = json.loads(report_bytes)
        self.assertEqual(
            json.loads(result.stdout),
            {
                "event": "inner_report_persisted",
                "attempt": str(self.attempt.resolve()),
                "state": self.report["state"],
                "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            },
        )
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return self.report

    def test_complete_pair_passes_and_preserves_actual_argv_and_hash(self):
        r = self.invoke()
        self.assertEqual(r["state"], "PASS")
        self.assertEqual(r["direct_decode"], "PASS")
        self.assertEqual(r["original_plan"], "NOT RUN")
        self.assertEqual(r["process"]["exit_status"], 0)
        self.assertEqual(
            r["binary_sha256"], hashlib.sha256(self.binary.read_bytes()).hexdigest()
        )
        self.assertEqual(r["argv"][-2:], ["--order", "decl"])
        self.assertEqual((self.attempt / "tests.xml").read_text(), XML)
        self.assertEqual(
            r["xml_sha256"],
            hashlib.sha256((self.attempt / "tests.xml").read_bytes()).hexdigest(),
        )

    def test_descriptor_requires_pins_before_discovery(self):
        report = self.invoke(extra=("--descriptor-sdk",), expected=1)
        self.assertIn("frozen input receipt", report["error"])
        self.assertEqual(report["process"]["termination"], "not_started")

    def test_missing_sdk_counters_never_selects_descriptor(self):
        report = self.invoke(descriptor=True, expected=1)
        self.assertIn("route.sdk", report["error"])
        self.assertEqual(report["sdk_mode"], "instrumented")
        self.assertEqual(report["direct_decode"], "FAIL")

    def test_successful_xml_without_route_fails(self):
        report = self.invoke(route=False, expected=1)
        self.assertEqual(report["direct_decode"], "FAIL")
        self.assertEqual(report["process"]["exit_status"], 0)

    def test_captured_output_belongs_to_overall_result(self):
        xml = XML.replace(
            'success="true" skips="0"/>',
            'success="true" skips="0"><StdOut>message</StdOut>'
            "<StdErr>diagnostic</StdErr></OverallResult>",
            1,
        )
        self.assertEqual(self.invoke(xml)["state"], "PASS")

    def test_signed_cpu_always_discovers_and_never_credits_gpu(self):
        name = "Signed Paimon CPU scan delegates the bound snapshot"
        found = (
            f"<MatchingTests><TestCase><Name>{name}</Name>"
            "<Tags>[.][isolated_context][paimon_signed_cpu]</Tags>"
            + SOURCE
            + "</TestCase></MatchingTests>"
        )
        ran = f"""<Catch2TestRun xml-format-version="3" filters="[paimon_signed_cpu]">
<TestCase name="{name}" filename="test.cpp" line="4" tags="[.][isolated_context][paimon_signed_cpu]"><OverallResult success="true" skips="0"/></TestCase>
<OverallResults successes="1" failures="0" expectedFailures="0" skips="0"/>
<OverallResultsCases successes="1" failures="0" expectedFailures="0" skips="0"/>
</Catch2TestRun>"""
        extension = self.root / "paimon.duckdb_extension"
        extension.write_bytes(b"fixture")
        Path(str(extension) + ".info").write_bytes(b"metadata")
        pin = hashlib.sha256(extension.read_bytes()).hexdigest()
        for digest, discovery, xml, status in [
            (pin, found, ran, 0),
            (pin, found, XML, 1),
            ("0" * 64, found, ran, 1),
            (pin, found.replace(SOURCE, ""), ran, 1),
            (
                pin,
                found.replace("<ClassName/>", "<ClassName/><ClassName>X</ClassName>"),
                ran,
                1,
            ),
            (pin, found.replace("<File>test.cpp</File>", "<File/>"), ran, 1),
            (
                pin,
                found.replace("<Line>4</Line>", "<Line>0</Line><Line>no</Line>"),
                ran,
                1,
            ),
            (pin, found.replace("<Line>4</Line>", "<Line>0</Line>"), ran, 1),
            (pin, found, ran.replace('line="4"', 'line="5"'), 1),
            (pin, found, ran.replace('filename="test.cpp"', ""), 1),
            (pin, found, ran.replace('line="4"', 'line="+4"'), 1),
            (pin, found, ran.replace("</TestCase>", "</TestCase>fatal error"), 1),
            (
                pin,
                found,
                ran.replace(
                    "/>\n<OverallResultsCases",
                    ">fatal error</OverallResults>\n<OverallResultsCases",
                ),
                1,
            ),
        ]:
            with self.subTest(
                discovery=discovery, xml=xml, digest=digest, status=status
            ), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.binary = self.root / "test-binary"
                report = self.invoke(
                    xml,
                    extra=("--group", "signed-cpu", "--provider-sha256", digest),
                    expected=status,
                    selector="[paimon_signed_cpu]",
                    discovery=discovery,
                    env=dict(
                        os.environ,
                        SIRIUS_DISABLE="1",
                        SIRIUS_PAIMON_TEST_EXTENSION=str(extension),
                        SIRIUS_METADATA_TEST_WAREHOUSE=str(
                            Path(__file__).resolve().parent / "warehouse"
                        ),
                    ),
                )
                for key in ("reference", "history", "forced_cpu", "direct_decode"):
                    self.assertEqual(report[key], "NOT RUN")
                if digest == pin:
                    if discovery == found:
                        self.assertEqual(report["discovery"]["cases"], [name])
                    else:
                        self.assertEqual(
                            report["process"]["termination"], "not_started"
                        )
                else:
                    self.assertIn("provider SHA256", report["error"])
                    self.assertEqual(report["process"]["termination"], "not_started")

    def test_signed_cpu_rejects_self_consistent_manifest_drift(self):
        corpus = self.root / "copy"
        corpus.mkdir()
        for name in (
            "run_e2e.py",
            "process_anchor.py",
            "corpus_checks.py",
            "direct_decode.py",
            "catch_reports.py",
        ):
            shutil.copyfile(RUNNER.parent / name, corpus / name)
        shutil.copytree(RUNNER.parent / "warehouse", corpus / "warehouse")
        latest = "warehouse/reference.db/append_basic/snapshot/LATEST"
        (corpus / latest).write_bytes(b"1")
        manifest = json.loads((RUNNER.parent / "manifest.json").read_bytes())
        manifest["files"][latest] = hashlib.sha256(b"1").hexdigest()
        (corpus / "manifest.json").write_text(json.dumps(manifest))
        extension = self.root / "paimon.duckdb_extension"
        extension.write_bytes(b"fixture")
        Path(str(extension) + ".info").write_bytes(b"metadata")
        report = self.invoke(
            runner=corpus / "run_e2e.py",
            selector="[paimon_signed_cpu]",
            expected=1,
            extra=(
                "--group",
                "signed-cpu",
                "--provider-sha256",
                hashlib.sha256(b"fixture").hexdigest(),
            ),
            env=dict(
                os.environ,
                SIRIUS_DISABLE="1",
                SIRIUS_PAIMON_TEST_EXTENSION=str(extension),
                SIRIUS_METADATA_TEST_WAREHOUSE=str(corpus / "warehouse"),
            ),
        )
        self.assertIn("Unexpected signed CPU fixture manifest", report["error"])
        self.assertEqual(report["process"]["termination"], "not_started")
        self.assertNotIn("discovery", report)

    def test_missing_report_and_truncated_xml_fail(self):
        for xml in (None, "", XML[:-20]):
            with self.subTest(xml=xml), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.binary = self.root / "child"
                self.assertEqual(self.invoke(xml, expected=1)["state"], "FAIL")

    def test_history_requires_named_discovery_and_execution(self):
        name = "Paimon E2E binds a retained historical snapshot"
        discovery = (
            f"<MatchingTests><TestCase><Name>{name}</Name>"
            "<Tags>[.][isolated_context][paimon_e2e_history]</Tags>"
            + SOURCE
            + "</TestCase></MatchingTests>"
        )
        execution = (
            '<Catch2TestRun xml-format-version="3" filters="[paimon_e2e_history]">'
            f'<TestCase name="{name}" filename="test.cpp" line="4" tags="[.][isolated_context][paimon_e2e_history]"><OverallResult success="true" skips="0"/></TestCase>'
            '<OverallResults successes="1" failures="0" expectedFailures="0" skips="0"/>'
            '<OverallResultsCases successes="1" failures="0" expectedFailures="0" skips="0"/>'
            "</Catch2TestRun>"
        )
        for found, ran, expected, phase in (
            (discovery, execution, 0, None),
            ("<MatchingTests/>", execution, 1, "discovery"),
            (discovery.replace("[.]", "[.][.]"), execution, 1, "discovery"),
            (discovery.replace("[.]", "[.][paimon_e2e]"), execution, 1, "discovery"),
            (discovery, execution.replace("[.]", "[.][paimon_e2e]"), 1, "execution"),
            (
                discovery,
                execution.replace("[.][isolated_context]", "[isolated_context][.]"),
                0,
                None,
            ),
            (
                discovery.replace("[paimon_e2e_history]", "[paimon_e2e]"),
                execution,
                1,
                "discovery",
            ),
            (
                discovery.replace("</Tags>", "</Tags><Tags>[other]</Tags>"),
                execution,
                1,
                "discovery",
            ),
            (discovery.replace("[.]", ""), execution, 1, "discovery"),
            (discovery, execution.replace("[isolated_context]", ""), 1, "execution"),
            (
                discovery.replace("</TestCase>", "<TestCase/></TestCase>"),
                execution,
                1,
                "discovery",
            ),
            (
                discovery.replace("</TestCase>", "<Name>wrong</Name></TestCase>"),
                execution,
                1,
                "discovery",
            ),
            (
                discovery.replace(
                    "</MatchingTests>", "<Name>extra</Name></MatchingTests>"
                ),
                execution,
                1,
                "discovery",
            ),
            (
                discovery.replace(
                    "</TestCase>", '<OverallResult success="false"/></TestCase>'
                ),
                execution,
                1,
                "discovery",
            ),
            (discovery, XML, 1, "execution"),
        ):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.binary = self.root / "child"
                result = self.invoke(
                    ran,
                    extra=("--group", "history", "--discover"),
                    selector="[paimon_e2e_history]",
                    discovery=found,
                    expected=expected,
                )
                process = result.get("discovery", {}).get("process", {})
                self.assertEqual(
                    (process.get("termination"), process.get("exit_status")),
                    ("exited", 0),
                    result,
                )
                self.assertEqual(
                    (self.attempt / "discovery/tests.xml").read_text(), found, result
                )
                if phase:
                    self.assertIn(phase, result["error"])
                else:
                    self.assertEqual(result["discovery"]["cases"], [name])
                    self.assertEqual(result["cases"], [name])
                self.assertEqual(
                    (self.attempt / "launched").exists(), phase != "discovery"
                )

    def test_missing_input_receipt_stops_before_launch(self):
        report = self.invoke(
            extra=("--input-receipt", str(self.root / "missing.json")), expected=1
        )
        self.assertEqual(report["process"]["termination"], "not_started")

    def ci_fixture(self):
        env = dict(
            os.environ,
            GIT_AUTHOR_NAME="Test",
            GIT_AUTHOR_EMAIL="test@example.invalid",
            GIT_COMMITTER_NAME="Test",
            GIT_COMMITTER_EMAIL="test@example.invalid",
        )

        def git(directory, *args):
            return subprocess.check_output(
                ["git", "-C", str(directory), *args], env=env, text=True
            ).strip()

        duckdb = self.root / "duckdb"
        duckdb.mkdir()
        git(duckdb, "init", "-q")
        git(duckdb, "commit", "-qm", "duckdb", "--allow-empty")
        duckdb_sha = git(duckdb, "rev-parse", "HEAD")
        git(self.root, "init", "-q")
        git(
            self.root,
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{duckdb_sha},duckdb",
        )
        git(self.root, "commit", "-qm", "base")
        base = git(self.root, "rev-parse", "HEAD")
        git(self.root, "commit", "-qm", "head", "--allow-empty")
        head = git(self.root, "rev-parse", "HEAD")
        git(self.root, "commit", "-qm", "tested checkout", "--allow-empty")
        checkout = git(self.root, "rev-parse", "HEAD")
        sdk = "1" * 40
        event = self.root / "event.json"
        event.write_text(
            json.dumps({"pull_request": {"base": {"sha": base}, "head": {"sha": head}}})
        )
        context = {
            "GITHUB_WORKSPACE": str(self.root),
            "GITHUB_EVENT_PATH": str(event),
            "GITHUB_EVENT_NAME": "pull_request",
            "GITHUB_SHA": checkout,
        }
        pins = dict(
            base=base,
            head=head,
            checkout=checkout,
            sirius=checkout,
            duckdb=duckdb_sha,
            paimon_sdk=sdk,
        )
        build = f"Sirius {checkout}\nPaimon {sdk}\n"
        return build, pins, context

    def test_ci_checkout_is_distinct_from_pr_head(self):
        build, pins, context = self.ci_fixture()
        self.assertEqual(
            verify_build_revisions(build, pins, context)["revisions"], pins
        )
        scheduled = dict(pins, base=pins["checkout"], head=pins["checkout"])
        self.assertEqual(
            verify_build_revisions(
                build, scheduled, dict(context, GITHUB_EVENT_NAME="schedule")
            )["revisions"],
            scheduled,
        )
        with self.assertRaisesRegex(ValueError, "revision mismatch for head"):
            verify_build_revisions(build, dict(pins, head=pins["checkout"]), context)
        with self.assertRaisesRegex(ValueError, "revision mismatch for checkout"):
            verify_build_revisions(build, dict(pins, checkout=pins["head"]), context)
        with self.assertRaisesRegex(
            ValueError, "does not match the CI event and build record"
        ):
            verify_build_revisions(
                build.replace(pins["checkout"], pins["head"]), pins, context
            )

    def test_distinct_runtime_roles_cannot_alias_through_hardlinks(self):
        artifacts = {}
        for name in (
            "duckdb_host",
            "sirius",
            "paimon_provider",
            "paimon_sdk",
            "sdk_avro",
        ):
            path = self.root / name
            path.touch()
            artifacts[name] = {"path": str(path)}
        roles = dict(
            host="duckdb_host",
            backend="sirius",
            provider="paimon_provider",
            sdk="paimon_sdk",
            sdk_avro="sdk_avro",
        )
        pins = dict(artifacts=artifacts, runtime_images=roles)
        self.assertEqual(
            runtime_expectations(pins, self.binary)["sdk"], artifacts["paimon_sdk"]
        )
        roles.update(backend="duckdb_host", sdk="duckdb_host", sdk_avro="duckdb_host")
        host = self.root / "duckdb_host"
        self.assertEqual(
            runtime_expectations(pins, host)["sdk_avro"], artifacts["duckdb_host"]
        )
        roles.update(backend="sirius", sdk="sirius", sdk_avro="sirius")
        provider = self.root / "paimon_provider"
        provider.unlink()
        os.link(self.root / "sirius", provider)
        with self.assertRaisesRegex(
            ValueError, "Distinct runtime artifacts share one image"
        ):
            runtime_expectations(pins, self.binary)

    def test_shared_native_modules_are_pinned_mappings(self):
        def pin(name):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            status = path.stat()
            return {
                "path": str(path),
                "sha256": hashlib.sha256(b"").hexdigest(),
                "device": status.st_dev,
                "inode": status.st_ino,
            }

        def mapping(i, image):
            device = image["device"]
            return (
                f"{i+1:x}000-{i+2:x}000 r-xp 00000000 {os.major(device):x}:{os.minor(device):x}"
                f' {image["inode"]} {image["path"]}\n'
            )

        anchors = {"sdk": pin("libpaimon.so")}
        pins = {
            "sdk_local": pin("libpaimon_local_file_system.so"),
            "sdk_avro": pin("libpaimon_avro_file_format.so"),
            "sdk_parquet": pin("libpaimon_parquet_file_format.so"),
        }
        with self.assertRaisesRegex(ValueError, "Expected pinned SDK sibling module"):
            shared_native_modules(anchors, {"sdk": "paimon_sdk"})
        modules = shared_native_modules(anchors | pins, {"sdk": "paimon_sdk"})
        rogue = pin("other/libpaimon_avro_file_format.so")

        def verify(observed, required, **extra):
            maps = "".join(
                (
                    mapping(i, image)
                    for i, image in enumerate([*anchors.values(), *observed])
                )
            ).encode()
            identity = {
                "pid": 123,
                "binary_sha256": "test-binary",
                "maps_sha256": hashlib.sha256(maps).hexdigest(),
                "images": anchors,
                **extra,
            }
            return verify_runtime_identity(
                json.dumps(identity),
                maps,
                "process_id=123\n",
                anchors,
                "test-binary",
                123,
                required,
            )

        self.assertEqual(verify(pins.values(), modules)["native_sdk_modules"], modules)
        self.assertNotIn("native_sdk_modules", verify([], None))
        for role, module in pins.items():
            with self.subTest(role=role):
                with self.assertRaisesRegex(ValueError, "Unexpected runtime mapping"):
                    verify([module], None)
                with self.assertRaisesRegex(ValueError, "Missing SDK module"):
                    verify([v for k, v in pins.items() if k != role], modules)
                with self.assertRaisesRegex(ValueError, "Unexpected runtime mapping"):
                    verify(
                        [
                            {**v, "inode": v["inode"] + 1} if k == role else v
                            for k, v in pins.items()
                        ],
                        modules,
                    )
        with self.assertRaisesRegex(ValueError, "Unexpected runtime mapping"):
            verify(
                [*pins.values(), {**rogue, "path": rogue["path"] + " (deleted)"}],
                modules,
            )
        with self.assertRaisesRegex(ValueError, "Unexpected runtime mapping"):
            verify(
                [
                    *pins.values(),
                    {**rogue, "path": str(self.root / "libpaimon_unknown.so")},
                ],
                modules,
            )
        with self.assertRaisesRegex(ValueError, "launcher-owned native_sdk_modules"):
            verify(pins.values(), None, native_sdk_modules=pins)
        with self.assertRaisesRegex(ValueError, "Unexpected runtime mapping"):
            verify([*pins.values(), rogue], modules)
        replacement = pin("other/replacement.so")
        path = Path(pins["sdk_avro"]["path"])
        Path(replacement["path"]).replace(path)
        pins["sdk_avro"] = {**replacement, "path": str(path)}
        with self.assertRaisesRegex(
            ValueError, "Native SDK module changed since preflight for sdk_avro"
        ):
            verify(pins.values(), modules)

    def test_qualification_records_frozen_inputs_and_case_logs(self):
        warehouse = RUNNER.parent / "warehouse"
        fixture_manifest = RUNNER.parent / "manifest.json"
        providers = ("duckdb_host", "sirius", "paimon_provider", "paimon_sdk", "config")
        paths = {role: self.root / role for role in providers}
        for role, p in paths.items():
            p.write_text(role)
        paths["fixture_manifest"] = fixture_manifest
        artifacts = self.root / "evidence"
        artifacts.mkdir()
        env = dict(
            os.environ,
            SIRIUS_PAIMON_TEST_EXTENSION=str(paths["paimon_provider"]),
            SIRIUS_METADATA_TEST_WAREHOUSE=str(warehouse),
            SIRIUS_TEST_INTEGRATION_CONFIG=str(paths["config"]),
            SIRIUS_PAIMON_E2E_ARTIFACTS=str(artifacts),
        )
        pin_file = self.root / "inputs.json"
        pins = {
            "revisions": {
                role: "1" * 40
                for role in (
                    "base",
                    "head",
                    "duckdb",
                    "sirius",
                    "paimon_provider",
                    "paimon_sdk",
                )
            },
            "artifacts": {
                role: {
                    "path": str(p),
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
                for role, p in paths.items()
            },
        }
        pin_file.write_text(json.dumps(pins))
        extra = ("--input-receipt", str(pin_file))
        report = self.invoke(extra=extra, env=env, expected=1, route=False)
        self.assertEqual(len(report["discovery"]["cases"]), 2)
        self.assertIn("sql.log", report["error"])
        self.assertEqual(report["process"]["exit_status"], 0)
        (self.attempt / "report.json").unlink()
        ending = (
            "root = pathlib.Path(os.environ['SIRIUS_PAIMON_E2E_ARTIFACTS'])\n"
            "for role in ('gpu', 'forced-cpu'):\n"
            "    (root / role).mkdir()\n"
            "    for name in ('sql.log', 'result.txt', 'sirius-original.yaml'):\n"
            "        (root / role / name).write_text(role + name)\n"
            "    telemetry = pathlib.Path('telemetry', role)\n"
            "    (root / role / 'telemetry-directory.txt').write_text(str(telemetry))\n"
            "    checked = root / role / 'checked-streams'\n"
            "    checked.mkdir()\n"
            "    entities = ('Query', 'Task', 'DataBatch')\n"
            "    if role == 'gpu':\n"
            "        entities += ('Plan', 'Operator', 'ExecutorThread', 'ThreadGroup', "
            "'GpuDevice', 'QueryGroup', 'Worker', 'Engine')\n"
            "    for entity in entities:\n"
            "        measured = '{}\\n' if role == 'gpu' else ''\n"
            "        (root / telemetry / entity).mkdir(parents=True)\n"
            "        (root / telemetry / entity / 'observed.ndjson').write_text(measured)\n"
            "        (checked / (entity + '.ndjson')).write_text(measured)\n"
        )
        for change, diagnostic in [
            ("(root / 'gpu/sql.log').write_bytes(b'')", "Empty SQL log"),
            ("(root / 'forced-cpu/sql.log').write_bytes(b'')", "Empty SQL log"),
            (
                "(root / 'telemetry/gpu/Task/observed.ndjson').write_bytes(b'')\n"
                "(root / 'gpu/checked-streams/Task.ndjson').write_bytes(b'')",
                "Empty GPU Task",
            ),
            ("(root / 'telemetry/forced-cpu/Task/observed.ndjson').unlink()", "Task"),
            (
                "(root / 'telemetry/forced-cpu/DataBatch/observed.ndjson').write_text('x')\n"
                "(root / 'forced-cpu/checked-streams/DataBatch.ndjson').write_text('x')",
                "Nonempty forced CPU DataBatch",
            ),
            (
                "(root / 'forced-cpu/telemetry-directory.txt').write_text('telemetry/gpu')",
                "Cases share a telemetry context",
            ),
            (
                "(root / 'telemetry/gpu/Query/observed.ndjson').write_text('')",
                "Changed checked Query telemetry",
            ),
        ]:
            with self.subTest(diagnostic=diagnostic):
                report = self.invoke(
                    ending=ending + change + "\n", extra=extra, env=env, expected=1
                )
                self.assertIn(diagnostic, report["error"])
            shutil.rmtree(artifacts)
            artifacts.mkdir()
            (self.attempt / "report.json").unlink()
        report = self.invoke(ending=ending, extra=extra, env=env)
        self.assertEqual(report["inputs"]["revisions"], pins["revisions"])
        self.assertEqual(report["inputs"]["artifacts"], pins["artifacts"])
        self.assertEqual(set(report["case_evidence"]), {"gpu", "forced-cpu"})
        self.assertIn(
            "telemetry/gpu/Query/observed.ndjson", report["case_evidence"]["gpu"]
        )
        self.assertEqual(
            report["case_evidence"]["forced-cpu"]["result.txt"],
            hashlib.sha256(
                (artifacts / "forced-cpu" / "result.txt").read_bytes()
            ).hexdigest(),
        )
        pins["runtime_images"] = dict(
            host="duckdb_host",
            backend="sirius",
            provider="paimon_provider",
            sdk="sirius",
        )
        pin_file.write_text(json.dumps(pins))
        images = {}
        for role, artifact in pins["runtime_images"].items():
            path = paths[artifact]
            images[role] = dict(
                pins["artifacts"][artifact],
                device=path.stat().st_dev,
                inode=path.stat().st_ino,
            )

        def runtime_witness(plugins=(), arms=(), forced=()):
            return (
                "import hashlib, json\n"
                "assert os.environ['SIRIUS_PAIMON_RUNTIME_IDENTITY']=='1'\n"
                f"images = {images!r}\n"
                "for role in ('gpu', 'forced-cpu'):\n"
                "    (root / role / 'result.txt').write_text(f'process_id={os.getpid()}\\n')\n"
                f"    mapped = list(images.values()) + (list({plugins!r}) if role in {arms!r} else list({forced!r}))\n"
                '    maps = \'\'.join(f\'{i+1:x}000-{i+2:x}000 r-xp 00000000 {os.major(image["device"]):x}:{os.minor(image["device"]):x} {image["inode"]} {image["path"]}\\n\' for i,image in enumerate(mapped)).encode()\n'
                "    (root / role / 'runtime-maps.txt').write_bytes(maps)\n"
                "    receipt = {'pid': os.getpid(), 'images': images, 'binary_sha256': hashlib.sha256(pathlib.Path(sys.argv[0]).read_bytes()).hexdigest(), 'maps_sha256': hashlib.sha256(maps).hexdigest()}\n"
                "    (root / role / 'runtime-identity.json').write_text(json.dumps(receipt))\n"
            )

        witness = runtime_witness()
        for receipt, diagnostic in (
            ("", "runtime-identity.json"),
            (
                witness.replace("os.getpid()", "os.getppid()"),
                "PID differs from the launched test child",
            ),
            (
                witness.replace(
                    "'images': images",
                    "'images': {**images, 'sdk': images['provider']}",
                ),
                "identity mismatch for sdk",
            ),
            (
                witness.replace(
                    "for i,image in enumerate(mapped)",
                    "for i,image in enumerate(mapped) if image != images['provider']",
                ),
                "absent from measured mappings for provider",
            ),
            (witness.replace("r-xp", "r-qp"), "Malformed mapping"),
            (witness.replace("r-xp", "r--p"), "absent from measured mappings"),
            (witness.replace("{i+1:x}000-", "1000-"), "Overlapping"),
            (witness, None),
        ):
            with self.subTest(runtime=diagnostic):
                shutil.rmtree(artifacts)
                artifacts.mkdir()
                (self.attempt / "report.json").unlink()
                report = self.invoke(
                    ending=ending + receipt,
                    extra=(*extra, "--require-runtime-identity"),
                    env=env,
                    expected=int(diagnostic is not None),
                )
                self.assertEqual(
                    (self.attempt / "input-receipt.json").read_bytes(),
                    pin_file.read_bytes(),
                )
                if diagnostic:
                    self.assertIn(diagnostic, report["error"])
                    if receipt:
                        self.assertTrue(
                            (self.attempt / "gpu-runtime-maps.txt").is_file()
                        )
                else:
                    self.assertEqual(report["loaded_module_identity"]["state"], "PASS")
                    self.assertTrue(
                        (self.attempt / "forced-cpu-runtime-identity.json").is_file()
                    )
                    measured = report["loaded_module_identity"]["statements"][
                        "forced-cpu"
                    ]
                    self.assertEqual(measured["pid"], report["process"]["child_pid"])
                    self.assertNotEqual(
                        measured["pid"], report["process"]["anchor_pid"]
                    )
        original_roles = pins["runtime_images"]
        pins["runtime_images"] = dict.fromkeys(original_roles, "paimon_provider")
        pin_file.write_text(json.dumps(pins))
        shutil.rmtree(artifacts)
        artifacts.mkdir()
        (self.attempt / "report.json").unlink()
        report = self.invoke(
            extra=(*extra, "--require-runtime-identity"), env=env, expected=1
        )
        self.assertIn("Invalid artifact alias", report["error"])
        self.assertEqual(report["process"]["termination"], "not_started")
        pins["runtime_images"] = original_roles
        build, revisions, context = self.ci_fixture()
        build_path = self.root / "build-revisions.txt"
        build_path.write_text(build)
        pins["revisions"].update(revisions, head=revisions["checkout"])
        pin_file.write_text(json.dumps(pins))
        (self.attempt / "report.json").unlink()
        report = self.invoke(
            extra=(*extra, "--ci-build-revisions", str(build_path)),
            env={**env, **context},
            expected=1,
        )
        self.assertIn("revision mismatch for head", report["error"])
        self.assertEqual(report["process"]["termination"], "not_started")
        self.assertEqual((self.attempt / "build-revisions.txt").read_text(), build)
        shutil.rmtree(artifacts)
        artifacts.mkdir()
        pins["revisions"].update(revisions)
        # An embedded format uses the backend's existing image.
        pins["runtime_images"]["sdk_avro"] = pins["runtime_images"]["backend"]
        pin_file.write_text(json.dumps(pins))
        (self.attempt / "report.json").unlink()
        report = self.invoke(
            ending=ending + witness,
            extra=(*extra, "--ci-build-revisions", str(build_path)),
            env={**env, **context},
        )
        self.assertEqual(report["ci_build"]["revisions"], revisions)
        self.assertEqual(report["loaded_module_identity"]["state"], "PASS")
        # Keep the anchors fixed across both statements. Only the GPU loads plug-ins.
        plugins = []
        pins["runtime_images"]["sdk"] = "paimon_sdk"
        core = paths["paimon_sdk"].rename(self.root / "libpaimon.so")
        pins["artifacts"]["paimon_sdk"]["path"] = str(core)
        images["sdk"] = dict(
            pins["artifacts"]["paimon_sdk"],
            device=core.stat().st_dev,
            inode=core.stat().st_ino,
        )
        for key, filename in SHARED_NATIVE_MODULES.items():
            p = self.root / filename
            p.write_text(key)
            pins["runtime_images"][key] = key
            pin = pins["artifacts"][key] = dict(
                path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()
            )
            plugins.append(dict(pin, device=p.stat().st_dev, inode=p.stat().st_ino))
        pin_file.write_text(json.dumps(pins))
        alias = self.root / "compat.so"
        avro = next(
            p
            for p in plugins
            if p["path"] == str(self.root / SHARED_NATIVE_MODULES["sdk_avro"])
        )
        os.link(avro["path"], alias)
        for arms, forced, diagnostic in [
            (("gpu",), [], None),
            ((), [], "Missing SDK module"),
            (("gpu", "forced-cpu"), [], "Unexpected runtime mapping"),
            (("gpu",), [dict(avro, path=str(alias))], "Unexpected runtime mapping"),
        ]:
            shutil.rmtree(artifacts)
            artifacts.mkdir()
            (self.attempt / "report.json").unlink()
            script = runtime_witness(plugins, arms, forced)
            report = self.invoke(
                ending=ending + script,
                extra=(*extra, "--require-runtime-identity"),
                env=env,
                expected=int(bool(diagnostic)),
            )
            if diagnostic:
                self.assertIn(diagnostic, report["error"])
            else:
                results = report["loaded_module_identity"]["statements"]
                self.assertEqual(
                    set(results["gpu"]["native_sdk_modules"]),
                    set(SHARED_NATIVE_MODULES),
                )
                self.assertNotIn("native_sdk_modules", results["forced-cpu"])
        # Exercise the real launcher with synthetic nm output and child mappings.
        nm = self.root / "nm"
        nm.write_text(
            "#!/bin/sh\n"
            "request='' export_ver=''\n"
            'case "$ABI" in\n'
            "missing) exit 0;;\n"
            "mixed) echo '    U paimon::ReadPlanBuilder::Build()'; ABI=int;;\n"
            "old) echo '    U paimon::SplitReadDescriptor::Create(int)'; ABI=int;;\n"
            "duplicate) echo '000b T paimon::MergeSpec::UseLookupMerge() const'; ABI=int;;\n"
            "versioned) ABI=int; request=@V1; export_ver=@@V1;;\n"
            "explicit) ABI=int; request=@V1; export_ver=@V1;;\n"
            "default) ABI=int; export_ver=@@V1;;\n"
            "wrong_version) ABI=int; request=@V1; export_ver=@@V2;;\n"
            "no_version) ABI=int; request=@V1;;\n"
            "nondefault) ABI=int; export_ver=@V1;;\n"
            "esac\n"
            'case "$3" in\n'
            "*/libpaimon.so) prefix='000a T'; ver=$export_ver;;\n"
            "*) prefix='    U'\n"
            '   case "$ABI" in no_*|long) ABI=int;; esac\n'
            "   ver=$request;;\n"
            "esac\n"
            'echo "$prefix paimon::SplitReadDescriptorBuilder::Create($ABI)$ver"\n'
            '[ "$ABI" = no_build ] || echo "$prefix paimon::SplitReadDescriptorBuilder::Build(int) const$ver"\n'
            'echo "$prefix paimon::MergeSpec::UseLookupMerge() const$ver"\n'
            '[ "$ABI" = no_selection ] || echo "$prefix paimon::FileReadDescriptor::ReadRowSelection() const$ver"\n'
        )
        nm.chmod(0o755)
        provider_revision = pins["revisions"].pop("paimon_provider")
        pin_file.write_text(json.dumps(pins))
        for abi, plugins_in, descriptor, diagnostic in (
            ("int", ("gpu",), True, None),
            ("versioned", ("gpu",), True, None),
            ("explicit", ("gpu",), True, None),
            ("default", ("gpu",), True, None),
            ("wrong_version", ("gpu",), True, "ABI mismatch"),
            ("no_version", ("gpu",), True, "ABI mismatch"),
            ("nondefault", ("gpu",), True, "ABI mismatch"),
            ("long", ("gpu",), True, "ABI mismatch"),
            (
                "missing",
                ("gpu",),
                True,
                "Expected one SplitReadDescriptorBuilder::Create in backend",
            ),
            (
                "mixed",
                ("gpu",),
                True,
                "Obsolete or private Paimon descriptor ABI in backend",
            ),
            (
                "old",
                ("gpu",),
                True,
                "Obsolete or private Paimon descriptor ABI in backend",
            ),
            (
                "no_build",
                ("gpu",),
                True,
                "Expected one SplitReadDescriptorBuilder::Build in sdk",
            ),
            (
                "no_selection",
                ("gpu",),
                True,
                "Expected one FileReadDescriptor::ReadRowSelection in sdk",
            ),
            (
                "duplicate",
                ("gpu",),
                True,
                "Expected one MergeSpec::UseLookupMerge in sdk",
            ),
            ("int", (), True, "Missing SDK module"),
            ("int", ("gpu",), False, "Unexpected route.sdk"),
        ):
            with self.subTest(abi=abi, diagnostic=diagnostic):
                shutil.rmtree(artifacts)
                artifacts.mkdir()
                (self.attempt / "report.json").unlink()
                report = self.invoke(
                    ending=ending + runtime_witness(plugins, plugins_in),
                    descriptor=descriptor,
                    extra=(*extra, "--descriptor-sdk"),
                    env=dict(env, PATH=f"{self.root}:{os.environ['PATH']}", ABI=abi),
                    expected=int(bool(diagnostic)),
                )
                if diagnostic:
                    self.assertIn(diagnostic, report["error"])
                else:
                    self.assertEqual(report["sdk_reader_counters"], "N/A")
                    self.assertEqual(report["loaded_module_identity"]["state"], "PASS")
                    self.assertEqual(report["direct_decode"], "PASS")
                    self.assertEqual(set(report["trace_sha256"]), {"route"})
        pins["revisions"]["paimon_provider"] = provider_revision
        pin_file.write_text(json.dumps(pins))
        paths["paimon_provider"].write_text("wrong provider")
        (self.attempt / "report.json").unlink()
        report = self.invoke(extra=extra, env=env, expected=1, route=False)
        self.assertIn("paimon_provider", report["error"])
        self.assertEqual(report["process"]["termination"], "not_started")

    def test_fifo_xml_fails_without_waiting_for_a_writer(self):
        report = self.invoke(
            xml=None,
            ending="os.mkfifo(sys.argv[sys.argv.index('--out')+1])\n",
            expected=1,
        )
        self.assertEqual(report["process"]["exit_status"], 0)
        self.assertIn("Expected a regular file", report["error"])

    def test_wrong_duplicate_missing_or_skipped_case_cannot_pass(self):
        bad = [
            XML.replace("append snapshot GPU", "unrelated query"),
            XML.replace('filters="[paimon_e2e]"', 'filters="[paimon_e2e_history]"'),
            XML.replace('tags="[.][isolated_context][paimon_e2e]"', "", 1),
            XML.replace(
                "[isolated_context][paimon_e2e]",
                "[isolated_context][paimon_e2e_history]",
                1,
            ),
            XML.replace(
                "Paimon E2E forced CPU rejects GPU qualification",
                "Paimon E2E append snapshot GPU",
            ),
            XML.replace('success="true"', 'success="false"', 1),
            XML.replace('skips="0"', 'skips="1"', 1),
            XML.replace('successes="2"', 'successes="0"'),
            XML.replace('expectedFailures="0"', 'expectedFailures="1"'),
            XML.replace('successes="8"', 'successes="0"'),
            XML.replace('successes="8"', 'successes="1"'),
            XML.replace('successes="8"', 'successes="+8"'),
            XML.replace(
                "</TestCase>",
                '<TestCase name="extra"><OverallResult success="false" skips="0"/>'
                "</TestCase></TestCase>",
                1,
            ),
            XML.replace(
                "</TestCase>",
                '<Section><OverallResult success="false" skips="0"/></Section></TestCase>',
                1,
            ),
            XML.replace(
                "</TestCase>",
                '<OverallResultsCases failures="1"/></TestCase>',
                1,
            ),
            XML.replace("</TestCase>", "<Section/></TestCase>", 1),
            XML.replace('successes="8"', 'successes="2"').replace(
                "</TestCase>", '<Expression success="true"/>' * 3 + "</TestCase>", 1
            ),
            XML.replace(
                'success="true" skips="0"/>',
                'success="true" skips="0"><StdOut><Failure/></StdOut></OverallResult>',
                1,
            ),
            XML.replace('failures="0"', 'failures="1"'),
        ]
        for index, xml in enumerate(bad):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.binary = self.root / "child"
                self.assertEqual(self.invoke(xml, expected=1)["state"], "FAIL")

    def test_status_failure_wins_over_complete_report_and_expected_text(self):
        r = self.invoke(
            ending="print('expected GPU refusal', flush=True)\nsys.exit(7)\n",
            expected=1,
        )
        self.assertEqual(r["process"]["exit_status"], 7)
        self.assertIn("expected GPU refusal", (self.attempt / "stdout.log").read_text())

    @unittest.skipUnless(os.name == "posix", "process signal status")
    def test_signal_cannot_pass_with_successful_report(self):
        r = self.invoke(ending="os.kill(os.getpid(), signal.SIGTERM)\n", expected=1)
        self.assertEqual(r["process"]["exit_status"], -signal.SIGTERM)
        self.assertEqual(r["process"]["termination"], "signal")

    def test_no_test_exit_is_failure(self):
        self.assertEqual(
            self.invoke(xml=None, ending="sys.exit(2)\n", expected=1)["state"], "FAIL"
        )

    def test_timeout_preserves_partial_output_and_report_but_fails(self):
        r = self.invoke(
            ending="print('partial output', flush=True)\ntime.sleep(30)\n",
            expected=1,
            timeout=2,
        )
        self.assertEqual(r["process"]["termination"], "timeout")
        self.assertIn("partial output", (self.attempt / "stdout.log").read_text())
        self.assertTrue((self.attempt / "tests.xml").exists())

    def test_hash_mismatch_prevents_launch(self):
        r = self.invoke(expected=1, bad_hash=True)
        self.assertEqual(r["process"]["termination"], "not_started")
        self.assertFalse((self.attempt / "launched").exists())

    def test_exec_refusal_preserves_launch_error_without_child_exit_status(self):
        report = self.invoke(expected=1, mode=0o644)
        self.assertEqual(report["state"], "FAIL")
        report = report["discovery"]
        self.assertEqual(report["process"]["termination"], "launch_error")
        self.assertIsNone(report["process"]["exit_status"])
        self.assertEqual(
            report["process"]["cleanup"]["state"], "GROUP_SIGNALLED_ANCHOR_REAPED"
        )
        self.assertIn(
            f"[Errno {errno.EACCES}]",
            (self.attempt / "discovery/stderr.log").read_text(),
        )
        self.assertFalse((self.attempt / "launched").exists())

    def test_executable_mutation_during_run_fails(self):
        self.invoke(
            ending="with open(sys.argv[0], 'a') as out: out.write('# drift')\n",
            expected=1,
        )
        self.assertIn("changed", self.report["error"])

    def test_executable_replaced_by_fifo_fails_without_blocking(self):
        report = self.invoke(
            ending="os.unlink(sys.argv[0])\nos.mkfifo(sys.argv[0])\n", expected=1
        )
        self.assertEqual(report["process"]["exit_status"], 0)
        self.assertIn("Expected a regular file", report["error"])

    def test_same_group_writer_is_stopped_after_cpp_exits(self):
        fifo = self.root / "writer.fifo"
        marker = self.root / "writer-ready"
        os.mkfifo(fifo)
        reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        try:
            helper = (
                "import pathlib,time\n"
                f"with open({str(fifo)!r}, 'wb') as out:\n"
                " out.write(b'ready'); out.flush()\n"
                f" pathlib.Path({str(marker)!r}).write_text('ready')\n"
                " time.sleep(30)\n"
            )
            self.invoke(
                ending="import subprocess\n"
                f"subprocess.Popen([sys.executable, '-c', {helper!r}])\n"
                "deadline=time.monotonic()+2\n"
                f"while not pathlib.Path({str(marker)!r}).exists():\n"
                " if time.monotonic()>deadline: raise RuntimeError('writer not ready')\n"
                " time.sleep(0.01)\n"
            )
            self.assertEqual(self.report["process"]["exit_status"], 0)
            self.assertEqual(
                self.report["process"]["cleanup"]["anchor_exit_status"], -signal.SIGKILL
            )
            # Source-owned writer keeps this descriptor open until exit. EOF
            # proves this fixture's completion without signaling an old PID.
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                try:
                    if os.read(reader, 1024) == b"":
                        break
                except BlockingIOError:
                    pass
                time.sleep(0.01)
            else:
                self.fail("same-group writer did not close; outer cleanup required")
        finally:
            os.close(reader)

    def test_sigterm_cleans_child_and_records_terminal_report(self):
        self.binary.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, time\n"
            "pathlib.Path('child.pid').write_text(str(os.getpid()))\n"
            "time.sleep(30)\n"
        )
        self.binary.chmod(0o755)
        digest = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        output = self.root / "signal-attempts"
        launcher = subprocess.Popen(
            [
                sys.executable,
                str(RUNNER),
                "--binary",
                str(self.binary),
                "--sha256",
                digest,
                "--output",
                str(output),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child_pid = None
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                pids = list(output.glob("run-*/discovery/child.pid"))
                if pids:
                    child_pid = int(pids[0].read_text())
                    break
                if launcher.poll() is not None:
                    self.fail("launcher exited before child started")
                time.sleep(0.01)
            self.assertIsNotNone(child_pid, "child failed to start")
            launcher.terminate()
            stdout, stderr = launcher.communicate(timeout=5)
            self.assertEqual(launcher.returncode, 143, stdout + stderr)
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)
            reports = list(output.glob("run-*/report.json"))
            self.assertEqual(len(reports), 1)
            report = json.loads(reports[0].read_text())
            self.assertEqual(report["state"], "FAIL")
            report = report["discovery"]
            self.assertEqual(report["process"]["termination"], "terminated")
            self.assertEqual(report["process"]["exit_status"], -signal.SIGKILL)
        finally:
            if launcher.poll() is None:
                launcher.kill()
            launcher.communicate()
            # Do not signal an observed grandchild's possibly recycled PID.
            # Any failed/unknown fixture cleanup belongs to the owning outer job.


if __name__ == "__main__":
    unittest.main()
