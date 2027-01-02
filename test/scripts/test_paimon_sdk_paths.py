# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Exercise the fixture resolver and SDK checkout without CUDA or the SDK."""

import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


class RelocationTest(unittest.TestCase):
    def test_relocated_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = Path(__file__).resolve().parents[1] / "cpp"
            original = work / "build"
            relocated = work / "runtime"
            modules = {"LOCAL": "local.so", "AVRO": "avro.so", "PARQUET": "parquet.so"}
            compiler = os.environ.get("CXX", "c++")
            fixture = (
                "test/cpp/integration/data/paimon_conformance/warehouse/reference.db"
            )
            (original / fixture).mkdir(parents=True)
            for name in modules.values():
                subprocess.run(
                    [
                        compiler,
                        "-x",
                        "c++",
                        "-",
                        "-shared",
                        "-fPIC",
                        "-o",
                        original / name,
                    ],
                    input="int fixture;",
                    text=True,
                    check=True,
                )
            # A separate linked core lets dladdr identify the installation
            # without a real SDK. Move the executable and libraries together.
            header = work / "paimon/memory/memory_pool.h"
            header.parent.mkdir(parents=True)
            header.write_text("namespace paimon { void* GetMemoryPool(); }\n")
            mac = sys.platform == "darwin"
            core = "libfixture.dylib" if mac else "libfixture.so"
            subprocess.run(
                [
                    compiler,
                    "-x",
                    "c++",
                    "-",
                    "-shared",
                    "-fPIC",
                    *([f"-Wl,-install_name,@rpath/{core}"] if mac else []),
                    "-o",
                    original / core,
                ],
                input="namespace paimon { void* GetMemoryPool() { return nullptr; } }",
                text=True,
                check=True,
            )
            exe = original / "resolve"
            subprocess.run(
                [
                    compiler,
                    "-std=c++20",
                    "-I",
                    source,
                    "-I",
                    work,
                    "-x",
                    "c++",
                    "-",
                    f'-DSIRIUS_PROJECT_ROOT="{original}"',
                    *(
                        f'-DSIRIUS_PAIMON_{key}_MODULE="{original/name}"'
                        for key, name in modules.items()
                    ),
                    "-L",
                    original,
                    "-lfixture",
                    "-Wl,-rpath,@loader_path" if mac else "-Wl,-rpath,$ORIGIN",
                    "-ldl",
                    "-o",
                    exe,
                ],
                input="""
#include "scan/paimon_test_inputs.hpp"
#include <iostream>
int main() {
  try {
    auto db = sirius::test::paimon_reference_db();
    sirius::test::load_paimon_modules();
    std::cout << db.string();
  } catch (const std::exception& ex) {
    std::cerr << ex.what();
    return 1;
  }
}
""",
                text=True,
                check=True,
            )
            project = "SIRIUS_TEST_PROJECT_ROOT"
            library = "SIRIUS_TEST_PAIMON_SDK_LIB_DIR"

            def probe(expected, **overrides):
                env = {
                    k: v for k, v in os.environ.items() if k not in (project, library)
                }
                result = subprocess.run(
                    [exe], env={**env, **overrides}, text=True, capture_output=True
                )
                if expected:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout, str((expected / fixture).resolve()))
                else:
                    self.assertEqual(result.returncode, 1, result.stderr)
                return result.stderr

            probe(original)
            alias = work / "aliases"
            alias.mkdir()
            for name in modules.values():
                (alias / name).symlink_to(original / name)
            probe(original, **{library: alias})
            for name in modules.values():
                with self.subTest(foreign=name):
                    link = alias / name
                    link.unlink()
                    shutil.copyfile(original / name, link)
                    error = probe(None, **{library: alias})
                    self.assertIn("Paimon module differs from the linked SDK", error)
                    link.unlink()
                    link.symlink_to(original / name)
            # A bad override must fail even when all compiled paths still exist.
            for bad in ("", "relative", str(work / "missing"), str(work)):
                probe(None, **{project: bad, library: original})
                probe(None, **{project: original, library: bad})
            probe(None, **{project: original})
            original.rename(relocated)
            exe = relocated / exe.name
            probe(relocated, **{project: relocated, library: relocated})
            for name in modules.values():
                path = relocated / name
                path.rename(work / name)
                probe(None, **{project: relocated, library: relocated})
                (work / name).rename(path)


class FixtureTests(unittest.TestCase):
    def test_integration_paths(self):
        workflow = (
            Path(__file__).resolve().parents[2] / ".github/workflows/integration.yml"
        )
        paths = (
            workflow.read_text()
            .split("  pull_request:", 1)[1]
            .split("  schedule:", 1)[0]
        )
        patterns = re.findall(r'^      - "([^"]+)"$', paths, re.MULTILINE)
        self.assertIn("test/cpp/scan/data/paimon/**", patterns)
        for name in (
            "pixi.toml",
            "pixi.lock",
            "cmake/sirius-config.cmake.in",
            "src/planner/connector_registry.cpp",
            "src/planner/sirius_physical_plan_generator.cpp",
            "src/creator/task_creator.hpp",
            "src/parallel/task_executor.cpp",
            "src/exec/query_admission.hpp",
            "src/op/scan/composite_scan_driver.hpp",
            "src/op/scan/parquet_materialize.cpp",
            "src/op/scan/parquet_metadata.hpp",
            "src/op/scan/sirius_gpu_scan_operator.cpp",
            "src/op/scan/table_scan/bound_read_view.hpp",
            "src/op/scan/table_scan/parquet_physical_profile.cpp",
            "src/pipeline/task_scheduler.cpp",
            "src/pipeline/sirius_pipeline_converter.cpp",
            "src/sirius_context.cpp",
            "src/sirius_extension.cpp",
            "src/transparent/CMakeLists.txt",
            "src/transparent/physical_sirius_execution.hpp",
            "src/transparent/gpu_plan_validation.cpp",
            "src/transparent/read_view_registry.hpp",
            "test/cpp/scan_manager/test_preparation_ledger.cpp",
            "test/cpp/downgrade/test_downgrade_executor.cpp",
            "test/scripts/generate_paimon_wide.py",
        ):
            with self.subTest(path=name):
                self.assertTrue(
                    any(PurePosixPath(name).match(pattern) for pattern in patterns)
                )
        for name in (
            "test_paimon_resources.cpp",
            "test_paimon_signed_sql.cpp",
            "test_paimon_sql_policy.cpp",
            "paimon_policy_test_helpers.hpp",
            "test_plan_source_policy.cpp",
            "test_other.cpp",
        ):
            path = "test/cpp/transparent/" + name
            with self.subTest(path=path):
                self.assertEqual(
                    any(PurePosixPath(path).match(pattern) for pattern in patterns),
                    name != "test_other.cpp",
                )

    def test_sdk_checkout(self):
        # Exercise the two-runner boundary without building CUDA or downloading an SDK.
        script = Path(__file__).resolve().with_name("paimon_sdk.sh")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "checkout"
            source.mkdir()
            bundle = root / "paimon-sdk-runtime.tar"
            package = root / "package"
            package.mkdir()

            def run(*args):
                return subprocess.check_output(args, cwd=source)

            def write(path, text="data"):
                path = source / path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)

            def commit():
                run("git", "add", ".")
                run(
                    "git",
                    "-c",
                    "user.name=test",
                    "-c",
                    "user.email=test@example.org",
                    "commit",
                    "-qm",
                    "test checkout",
                )
                (package / "sirius-revision.txt").write_bytes(
                    run("git", "rev-parse", "HEAD")
                )

            data = "test/cpp/integration/data"
            fixtures = [f"{data}/paimon_conformance/warehouse/file"]
            configs = [
                "test/cpp/scan/memory.yaml",
                "test/cpp/integration/integration.yaml",
                "test/cpp/integration/integration-2gpu.yaml",
            ]
            run("git", "init", "-q")
            for path in [*fixtures, *configs, "src/transparent/plan_source_policy.hpp"]:
                write(path)
            # Stand in for the loader and record the selected arguments at the CLI boundary.
            write(
                "test/scripts/run_paimon_sdk_tests.py",
                "import os, sys; from pathlib import Path\n"
                "assert Path(os.environ['SIRIUS_TEST_PROJECT_ROOT']) == Path.cwd()\n"
                "if '--read-plan' in sys.argv:\n"
                "    assert sys.argv[sys.argv.index('--provider-sha256') + 1] == "
                + repr(hashlib.sha256(b"").hexdigest())
                + "\n"
                "    print(Path(os.environ['SIRIUS_PAIMON_KEYED_DB']).resolve())\n"
                "else: print(sys.argv[3:])",
            )
            loader = root / "ldd"
            loader.write_text(
                '#!/bin/sh\necho "libpaimon.so => $SIRIUS_TEST_PAIMON_SDK_LIB_DIR/libpaimon.so"\n'
            )
            loader.chmod(0o700)
            (package / "paimon-revision.txt").write_text("sdk\n")
            (package / "runtime.sha256").write_bytes(
                subprocess.check_output(
                    ["sha256sum", "paimon-revision.txt"], cwd=package
                )
            )

            def manifest():
                return run("sha256sum", *sorted(fixtures), *configs)

            def check(
                expected=None, *, native=False, symlink_root=False, fresh_report=False
            ):
                subprocess.run(["tar", "-cf", bundle, "-C", package, "."], check=True)
                with tempfile.TemporaryDirectory(dir=root) as job:
                    (Path(job) / bundle.name).hardlink_to(bundle)
                    ci_root = Path(job)
                    if symlink_root:
                        ci_root = root / "ci-root-link"
                        ci_root.symlink_to(job)
                    report_dir = (
                        ci_root / "nested" / "reports" if fresh_report else ci_root
                    )
                    report_real = (
                        Path(job) / "nested" / "reports" if fresh_report else Path(job)
                    )
                    try:
                        result = subprocess.run(
                            ["bash", script, "test"],
                            cwd=source,
                            capture_output=True,
                            text=True,
                            env={
                                **os.environ,
                                "PATH": f"{root}:{os.environ['PATH']}",
                                "PAIMON_CI_ROOT": str(ci_root),
                                "REPORT_DIR": str(report_dir),
                                "CONDA_PREFIX": str(ci_root),
                                "PAIMON_REVISION": "sdk",
                                "PAIMON_NATIVE": str(int(native)),
                                "SIRIUS_TEST_PROJECT_ROOT": str(package),
                                "SIRIUS_PAIMON_KEYED_DB": str(root / "shadow"),
                                "RUNTIME_SHA": run("sha256sum", bundle)
                                .decode()
                                .split()[0],
                            },
                        )
                    finally:
                        if symlink_root:
                            ci_root.unlink(missing_ok=True)
                    if expected is None:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertFalse((report_real / "tests.log").exists())
                    else:
                        self.assertEqual(
                            result.returncode, 0, result.stdout + result.stderr
                        )
                        self.assertEqual(
                            (report_real / "tests.log").read_text().strip(),
                            str(expected),
                        )

            commit()
            inventory = package / "fixtures.sha256"
            inventory.write_bytes(manifest())
            check(["--stock-controls"])
            check(["--stock-controls"], symlink_root=True, fresh_report=True)
            markers = (
                "cmake/sirius-paimon.cmake",
                "src/op/scan/paimon/paimon_append_plan.cpp",
                "test/cpp/scan/test_paimon_append_plan.cpp",
            )
            # Even a partial source delivery must not silently select stock.
            write(markers[-1])
            check()  # Untracked sources cannot opt out of planner tests either.
            commit()
            check()
            for marker in markers[:-1]:
                write(marker)
            commit()
            for codec in ("uncompressed", "zstd"):
                check()  # The inventory matches, but this table is absent.
                table = f"{data}/paimon_planning/plain.db/{codec}"
                for name in (
                    "schema/schema-0",
                    "snapshot/snapshot-1",
                    "manifest/manifest-a-0",
                    "manifest/manifest-list-a-0",
                    "manifest/manifest-list-a-1",
                    "bucket-0/data-a.parquet",
                ):
                    fixtures.append(f"{table}/{name}")
                    write(fixtures[-1])
                commit()
                check()  # The prior inventory omits the new table.
                inventory.write_bytes(manifest())
            check()  # A planner build must prove the pinned descriptor API was present.
            marker = package / "physical-read-plan"
            marker.touch()
            check(["--planner-read-plan"])
            check(native=True)  # Missing SQL routing must not select planner-only.
            # A corrupt checkout and a matching bad inventory must still fail.
            write(fixtures[-1], "wrong")
            inventory.write_bytes(manifest())
            check()
            write(fixtures[-1])
            for path in [f for f in fixtures if f.endswith(".parquet")]:
                fixtures.remove(path)
                (source / path).unlink()
                commit()
                inventory.write_bytes(manifest())
                check()  # A committed omission also passes a checksum-only test.
                fixtures.append(path)
                write(path)

            # The standalone components are linked even with native scan off.
            for name in ("append_decoder", "deletion_visibility", "deduplicate"):
                write(f"src/op/scan/paimon/{name}.cpp")
            commit()
            inventory.write_bytes(manifest())
            check(
                [
                    "--planner-read-plan",
                    "--component",
                    "append",
                    "--component",
                    "dv",
                    "--component",
                    "mor",
                ]
            )

            # Give the child two byte-identical databases. A result-only check
            # cannot distinguish the unverified override from the CI checkout.
            keyed = Path(data) / "paimon_keyed"
            shutil.copytree(
                Path(__file__).resolve().parents[1]
                / "cpp/integration/data/paimon_keyed",
                source / keyed,
            )
            database = source / keyed / "tpch.db"
            shutil.copytree(database, root / "shadow")
            fixtures.extend(
                str(f.relative_to(source))
                for f in (source / keyed).rglob("*")
                if f.is_file()
            )
            for ext in ("cpp", "hpp"):
                write("src/planner/paimon_sql." + ext)
            commit()
            inventory.write_bytes(manifest())
            # Replace only the remote Community installation and its pinned hash.
            installer = root / "timeout"
            installer.write_text(
                '#!/bin/sh\nbase="$HOME/.duckdb/extensions/test/test"\n'
                'mkdir -p "$base" && touch "$base/paimon.duckdb_extension" "$base/paimon.duckdb_extension.info"\n'
            )
            installer.chmod(0o700)
            fixture_script = root / script.name
            fixture_script.write_text(
                re.sub(
                    r"^provider_sha=.*$",
                    "provider_sha=" + hashlib.sha256(b"").hexdigest(),
                    script.read_text(),
                    flags=re.MULTILINE,
                )
            )
            script = fixture_script
            # Standalone tests above use no native retry files. A full build
            # must reject even a self-consistent inventory missing one input.
            check(native=True)  # No scan directory on either runner.
            scan = "test/cpp/scan/data/paimon"
            for name in (
                "dv-a",
                "dv-b",
                "dv-1536-1",
                "dv-1792-1",
                "dv-1792-8",
                "mor-a",
            ):
                fixtures.append(f"{scan}/{name}.parquet")
                write(fixtures[-1])
            commit()
            inventory.write_bytes(manifest())
            check(native=True)
            last = f"{scan}/mor-b.parquet"
            write(last)
            check(native=True)  # Untracked, present on only this runner.
            commit()
            check(native=True)  # The build inventory still has only six files.
            fixtures.append(last)
            inventory.write_bytes(manifest())
            check(database.resolve(), native=True)
            installer.write_text(
                installer.read_text() + 'echo drift >"$base/paimon.duckdb_extension"\n'
            )
            check(native=True)
            installer.write_text(installer.read_text().split("echo drift")[0])
            extra = f"{scan}/unexpected.parquet"
            write(extra)
            check(native=True)
            (source / extra).unlink()
            write(last, "changed")
            check(native=True)
            inventory.write_bytes(manifest())
            check(native=True)  # Even a matching manifest cannot admit a dirty tree.
            (source / last).unlink()
            check(native=True)

    def test_committed_keyed_fixtures(self):
        keyed_root = (
            Path(__file__).resolve().parents[1] / "cpp/integration/data/paimon_keyed"
        )
        manifest = keyed_root / "manifest.sha256"
        self.assertTrue(manifest.is_file())
        self.assertTrue((keyed_root / "README.md").is_file())
        listed = {}
        for line in manifest.read_text().splitlines():
            sha, rel = line.split("  ", 1)
            listed[rel] = sha
        for snap in range(1, 7):
            self.assertTrue(
                (keyed_root / f"tpch.db/history/snapshot/snapshot-{snap}").is_file()
            )
        for snap in range(1, 5):
            for table in ("mor", "groups"):
                self.assertTrue(
                    (keyed_root / f"tpch.db/{table}/snapshot/snapshot-{snap}").is_file()
                )
        actual = {
            str(path.relative_to(keyed_root)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in (keyed_root / "tpch.db").rglob("*")
            if path.is_file()
        }
        self.assertEqual(actual, listed)

    def test_descriptor_compile_probe(self):
        script = Path(__file__).resolve().with_name("paimon_sdk.sh")
        header = """#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>
struct ArrowSchema;
namespace paimon {
template <class T> struct Result {
  bool ok() const;
  T& value() &;
  const T& value() const&;
  T value() &&;
};
enum class MergeEngine { DEDUPLICATE };
enum class SortOrder { ASCENDING };
struct ReadContext {};
struct Split {};
struct SimpleDataFileMeta {};
class Predicate {};
struct RoaringBitmap64 {};
struct PartitionValue {};
struct MergeReadInfo;
class FileReadDescriptor;
class MergeSpec {
 public:
  MergeEngine GetMergeEngine() const;
  Result<std::unique_ptr<::ArrowSchema>> GetPrimaryKeySchema() const;
  Result<std::unique_ptr<::ArrowSchema>> GetSequenceFieldSchema() const;
  SortOrder GetSequenceFieldSortOrder() const;
  bool IgnoreDelete() const;
  bool UseLookupMerge() const;
  bool HasDeletionVector() const;
};
class FileReaderCapabilities {};
struct FieldReadInfo {};
struct RowSelection {
  enum class Type { ALL, NONE, INCLUDE, EXCLUDE };
  Type type;
  std::optional<RoaringBitmap64> bitmap;
};
class FileReadDescriptor {
 public:
  const SimpleDataFileMeta& FileMeta() const;
  const std::string& FileFormat() const;
  Result<std::unique_ptr<::ArrowSchema>> GetFileReadSchema() const;
  const std::vector<FieldReadInfo>& FieldMapping() const;
  const Predicate* GetPushDownPredicate() const;
  Result<RowSelection> ReadRowSelection() const;
};
class SplitReadDescriptor {
 public:
  enum class ReadType { TABLE_READ, RAW_FILE, MERGE_FILE };
  ReadType GetReadType() const;
  Result<std::unique_ptr<::ArrowSchema>> GetReadSchema() const;
  const std::vector<PartitionValue>& Partition() const;
  const std::vector<FileReadDescriptor>& Files() const;
  const MergeReadInfo* GetMergeReadInfo() const;
};
struct MergeReadInfo {
  MergeSpec merge_spec;
};
class SplitReadDescriptorBuilder {
 public:
  static Result<std::unique_ptr<SplitReadDescriptorBuilder>> Create(
    std::unique_ptr<ReadContext> read_context);
  Result<SplitReadDescriptor> Build(
    const std::shared_ptr<Split>& split,
    const FileReaderCapabilities& capabilities) const;
};
}  // namespace paimon
"""
        special_header = (
            "namespace paimon { struct SpecialFieldIds {"
            " static constexpr int SYSTEM_FIELD_ID_START = 2147483547;"
            " static constexpr int SEQUENCE_NUMBER = 2147483646;"
            " static constexpr int VALUE_KIND = 2147483645; }; }\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sdk_inc = root / "sdk/include"
            arrow_inc = root / "arrow/include"
            desc_file = sdk_inc / "paimon/table/source/split_read_descriptor.h"
            special_file = sdk_inc / "paimon/utils/special_field_ids.h"
            abi_file = arrow_inc / "arrow/c/abi.h"
            desc_file.parent.mkdir(parents=True)
            special_file.parent.mkdir(parents=True)
            abi_file.parent.mkdir(parents=True)
            abi_file.write_text("struct ArrowSchema { const char* format; };\n")
            special_file.write_text(special_header)
            desc_file.write_text(header)

            def probe():
                return subprocess.run(
                    [
                        "bash",
                        str(script),
                        "probe-descriptor",
                        str(sdk_inc),
                        str(arrow_inc),
                    ],
                    capture_output=True,
                    text=True,
                )

            ok = probe()
            self.assertEqual(ok.returncode, 0, ok.stderr)
            for broken in (
                header.replace(
                    "std::optional<RoaringBitmap64> bitmap;", "RoaringBitmap64 bitmap;"
                ),
                header.replace("bool UseLookupMerge() const;", ""),
                header.replace("bool HasDeletionVector() const;", ""),
                header.replace("SortOrder GetSequenceFieldSortOrder() const;", ""),
                header.replace("const MergeReadInfo* GetMergeReadInfo() const;", ""),
                header.replace("Result<RowSelection> ReadRowSelection() const;", ""),
                header.replace("Create(", "LegacyCreate("),
            ):
                desc_file.write_text(broken)
                self.assertNotEqual(probe().returncode, 0)
            desc_file.write_text(header)
            special_file.write_text(special_header.replace("2147483547", "2147483647"))
            self.assertNotEqual(probe().returncode, 0)
