# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Exercise the header check with real compiler dependencies stored by Ninja."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECKER = Path(__file__).with_name("check_headers.py").resolve()


class CheckHeadersTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.build = Path(temporary.name)
        for header in ("duckdb.h", "duckdb.hpp", "duckdb_v2.h"):
            self.write(f"vendored/src/include/{header}", "#define DUCKDB_FIXTURE 1\n")
        self.write("sdk/headers/allowed.hpp", "#pragma once\n")
        self.write(
            "build.ninja",
            "rule compile\n"
            "  command = $$CXX -MD -MF $out.d -isystem sdk/headers -c $in -o $out\n"
            "  depfile = $out.d\n"
            "  deps = gcc\n"
            "build test.o: compile test.cpp\n",
        )

    def write(self, name, contents):
        path = self.build / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)

    def compile(self, source):
        self.write("test.cpp", source)
        env = {"CXX": "c++", **os.environ}
        subprocess.run(["ninja", "test.o"], cwd=self.build, env=env, check=True)

    def check(self):
        return subprocess.run(
            [
                sys.executable,
                str(CHECKER),
                "--ninja",
                "ninja",
                "--duckdb-root",
                "vendored",
                "--duckdb-root",
                "bundled",
                "test.o",
                "--include-dirs",
                "sdk/headers",
            ],
            cwd=self.build,
            capture_output=True,
            text=True,
        )

    def test_allowed_system_header(self):
        self.write("sdk/headers/sirius/duckdb.hpp", "#pragma once\n")
        self.write("sdk/headers/sirius/duckdb.h", "#pragma once\n")
        self.compile(
            "#include <allowed.hpp>\n#include <sirius/duckdb.hpp>\n#include <sirius/duckdb.h>\n"
        )
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_transitive_installed_duckdb_header(self):
        for header in ("duckdb/common.hpp", "duckdb.hpp"):
            with self.subTest(header=header):
                self.write(f"sdk/headers/{header}", "#pragma once\n")
                self.write("sdk/headers/allowed.hpp", f"#include <{header}>\n")
                self.compile("#include <allowed.hpp>\n")
                result = self.check()
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(f"sdk/headers/{header}", result.stderr)

    def test_custom_source_root(self):
        self.write("vendored/private.hpp", "#pragma once\n")
        self.compile('#include "vendored/private.hpp"\n')
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("includes DuckDB:", result.stderr)
        self.assertIn("vendored/private.hpp", result.stderr)

    def test_private_copy_of_public_header(self):
        contents = (self.build / "vendored/src/include/duckdb_v2.h").read_text()
        self.write("bundled/src/include/duckdb_v2.h", "#define OTHER_REVISION 1\n")
        self.write("sdk/headers/vendor/duckdb_v2.h", contents)
        self.write("sdk/headers/allowed.hpp", "#include <vendor/duckdb_v2.h>\n")
        self.compile("#include <allowed.hpp>\n")
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("vendor/duckdb_v2.h", result.stderr)

    def test_nested_package_prefix(self):
        self.write("dependency/duckdb.h", "#pragma once\n")
        self.write("dependency/duckdb/types.hpp", "#pragma once\n")
        self.compile('#include "dependency/duckdb/types.hpp"\n')
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("dependency/duckdb/types.hpp", result.stderr)

    def test_missing_dependency_record(self):
        self.compile("#include <allowed.hpp>\n")
        (self.build / ".ninja_deps").unlink()
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("missing or stale compiler dependencies", result.stderr)

    def test_stale_object(self):
        self.compile("#include <allowed.hpp>\n")
        (self.build / "test.o").unlink()
        result = self.check()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("missing or stale compiler dependencies", result.stderr)


if __name__ == "__main__":
    unittest.main()
