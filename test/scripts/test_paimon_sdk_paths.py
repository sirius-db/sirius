# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Exercise the actual C++ fixture resolver without CUDA or the SDK."""

import os
from pathlib import Path
import subprocess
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
            exe = work / "resolve"
            subprocess.run(
                [
                    compiler,
                    "-std=c++20",
                    "-I",
                    source,
                    "-x",
                    "c++",
                    "-",
                    f'-DSIRIUS_PROJECT_ROOT="{original}"',
                    *(
                        f'-DSIRIUS_PAIMON_{key}_MODULE="{original/name}"'
                        for key, name in modules.items()
                    ),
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

            probe(original)
            # A bad override must fail even when all compiled paths still exist.
            for bad in ("", "relative", str(work / "missing"), str(work)):
                probe(None, **{project: bad, library: original})
                probe(None, **{project: original, library: bad})
            probe(None, **{project: original})
            original.rename(relocated)
            probe(relocated, **{project: relocated, library: relocated})
            for name in modules.values():
                path = relocated / name
                path.rename(work / name)
                probe(None, **{project: relocated, library: relocated})
                (work / name).rename(path)
