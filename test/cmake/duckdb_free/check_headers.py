# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Check the compiler-recorded headers of the selected Ninja objects."""

import argparse
import filecmp
import os
from pathlib import Path
import subprocess
import sys


def compiler_inputs(ninja, obj):
    # Ninja stores build-relative object names and also exits successfully
    # for unknown objects. Require a current, nonempty dependency record.
    name = os.path.relpath(obj)
    # Dry-run mode keeps the nested Ninja from compacting the outer build's logs.
    record = subprocess.check_output([ninja, "-n", "-t", "deps", name], text=True)
    lines = record.rstrip().splitlines()
    if (
        len(lines) < 2
        or not lines[0].startswith(f"{name}: #deps ")
        or not lines[0].endswith("(VALID)")
    ):
        sys.exit(f"{name}: missing or stale compiler dependencies; rebuild the object")
    return [Path(line.removeprefix("    ")) for line in lines[1:]]


def is_duckdb_input(path, roots, include_dirs, public_headers):
    if any(path.is_relative_to(root) for root in roots):
        return True

    # Packaged DuckDB exposes include/duckdb/** plus umbrella headers such
    # as include/duckdb.h. Other libraries can share the same include prefix.
    if path.name in public_headers:
        if path.parent in include_dirs or path.parent.name == "include":
            return True
        # A dependency may carry a standalone DuckDB header in a private
        # directory. Sirius wrappers can have the same basename.
        if not path.is_file():
            sys.exit(f"{path}: missing compiler input; rebuild the object")
        if any(
            filecmp.cmp(path, header, shallow=False)
            for header in public_headers[path.name]
        ):
            return True
    for parent in path.parents:
        if parent.name == "duckdb":
            prefix = parent.parent
            if (
                prefix in include_dirs
                or prefix.name == "include"
                or (prefix / "duckdb.h").is_file()
            ):
                return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ninja", required=True)
    parser.add_argument("--duckdb-root", type=Path, action="append", required=True)
    parser.add_argument("--include-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("objects", type=Path, nargs="+")
    args = parser.parse_args()
    roots = {root.resolve() for root in args.duckdb_root}
    include_dirs = {directory.resolve() for directory in args.include_dirs}
    public_headers = {}
    for root in roots:
        for header in (root / "src/include").glob("duckdb*.h*"):
            if header.is_file():
                public_headers.setdefault(header.name, []).append(header)

    failed = False
    for obj in args.objects:
        for path in compiler_inputs(args.ninja, obj):
            if any(
                is_duckdb_input(candidate, roots, include_dirs, public_headers)
                for candidate in {path.absolute(), path.resolve()}
            ):
                print(f"{obj.name} includes DuckDB: {path}", file=sys.stderr)
                failed = True
                break
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
