# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Expected answers of the benchmark harnesses: how a run's answers are checked against them, and
how stored ones stay tied to the inputs they were made from.

compare_parquet() compares a run's Parquet answer with the expected one. A folder of stored
expected answers (a "reference", --reference and --save-reference of the power tests) holds
manifest.json, written last, with the fingerprint of the inputs; a run refuses a reference made
from other inputs.

Nothing here imports duckdb at load time: distributed/bench.py imports this module on a Slurm
head node that has no duckdb. compare_parquet() takes the caller's connection.
"""

import hashlib
import json
import os
import re

FORMAT = 1
MANIFEST = "manifest.json"
FLOAT_TYPES = ("DOUBLE", "FLOAT", "REAL")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def path_identity(path):
    """Size and mtime of a file, or of every file under a folder.

    Hashing hundreds of GB per run would cost more than the replay a reference replaces, and any
    rewrite of a file moves its mtime.
    """
    if os.path.isfile(path):
        st = os.stat(path)
        return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    digest, files, size = hashlib.sha256(), 0, 0
    for root, dirs, names in os.walk(path):
        dirs.sort()
        for name in sorted(names):
            full = os.path.join(root, name)
            st = os.stat(full)
            rel = os.path.relpath(full, path)
            digest.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
            files += 1
            size += st.st_size
    return {"files": files, "size": size, "sha256": digest.hexdigest()}


def write_manifest(ref_dir, fingerprint, labels):
    """Written last and atomically, so a folder with a manifest holds every state it lists."""
    tmp = os.path.join(ref_dir, MANIFEST + ".tmp")
    with open(tmp, "w") as f:
        json.dump({"fingerprint": fingerprint, "labels": labels}, f, indent=2)
    os.replace(tmp, os.path.join(ref_dir, MANIFEST))


def read_manifest(ref_dir):
    path = os.path.join(ref_dir, MANIFEST)
    try:
        with open(path) as f:
            manifest = json.load(f)
        if not isinstance(manifest["fingerprint"], dict):
            raise TypeError("fingerprint is not an object")
        list(manifest["labels"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"--reference: unreadable {path}: {e}") from None
    return manifest


def mismatch(stored, current):
    """The fingerprint keys whose values differ; empty when the reference fits the run."""
    return sorted(
        k for k in stored.keys() | current.keys() if stored.get(k) != current.get(k)
    )


def _literal(path):
    return "'" + str(path).replace("'", "''") + "'"


def _identifier(name):
    return '"' + name.replace('"', '""') + '"'


def _decimal_scale(type_name):
    """The scale of DECIMAL(p,s); 0 for an integer or any other type."""
    found = re.fullmatch(r"DECIMAL\(\d+,\s*(\d+)\)", type_name)
    return int(found.group(1)) if found else 0


def compare_parquet(con, got, expected, ties=None, rel_tol=1e-6, abs_tol=1e-9):
    """None when the rows of two Parquet answers match, else what differs.

    Columns pair by position, so the names may differ. Rows pair after a sort on every compared
    column, the exact ones first; the order of the files does not count. Float values match
    within rel_tol of the larger one (GPU sums differ in the last digits), when either file has a
    float in that column; infinity and NaN only match themselves. DECIMAL values match exactly,
    at the larger of the two scales; the others as text. ties is the ORDER BY of a query with a
    LIMIT, as [(column, "ASC" or "DESC"), ...] on the expected answer's columns: correct answers can hold different rows among those tied with
    the last row on these keys, so those rows are compared on the keys only, the others in full.
    It runs in DuckDB, so an answer of 100 million rows does not go through Python.
    """
    columns = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet({_literal(expected)})"
    ).fetchall()
    other = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet({_literal(got)})"
    ).fetchall()
    if len(other) != len(columns):
        return f"{len(other)} columns, expected {len(columns)}"
    names = [c[0] for c in columns]
    every = list(range(1, len(names) + 1))
    types = {i: (columns[i - 1][1], other[i - 1][1]) for i in every}
    floats = {i for i in every if any(t.startswith(FLOAT_TYPES) for t in types[i])}
    scales = {
        i: max(_decimal_scale(t) for t in types[i])
        for i in every
        if i not in floats and any(t.startswith("DECIMAL") for t in types[i])
    }

    def target(i):
        if i in floats:
            return "DOUBLE"
        if i in scales:
            return f"DECIMAL(38, {scales[i]})"
        return "VARCHAR"

    cast = ", ".join(f"CAST(#{i} AS {target(i)}) AS c{i}" for i in every)

    def same(a, b, i):
        if i in floats:
            # Infinity and NaN pass the tolerance against anything, so they only match themselves.
            return (
                f"({a}.c{i} IS NOT DISTINCT FROM {b}.c{i} OR (isfinite({a}.c{i}) AND isfinite({b}.c{i}) "
                f"AND abs({a}.c{i} - {b}.c{i}) <= "
                f"{rel_tol} * greatest(abs({a}.c{i}), abs({b}.c{i})) + {abs_tol}))"
            )
        return f"{a}.c{i} IS NOT DISTINCT FROM {b}.c{i}"

    parts = [("", "true", every)]
    if ties:
        keys = [names.index(name) + 1 for name, _ in ties]
        order = ", ".join(f"{_identifier(name)} {way}" for name, way in ties)
        last = (
            f"SELECT {cast} FROM read_parquet({_literal(expected)}) "
            f"QUALIFY row_number() OVER (ORDER BY {order}) = count(*) OVER ()"
        )
        tied = f"EXISTS (SELECT 1 FROM ({last}) b WHERE {' AND '.join(same('x', 'b', k) for k in keys)})"
        parts = [
            ("rows before the tie at the LIMIT: ", f"NOT {tied}", every),
            ("rows tied at the LIMIT, on the sort keys: ", tied, keys),
        ]

    def numbered(path, where, picked):
        order = ", ".join(
            f"c{i}" for i in sorted(picked, key=lambda i: (i in floats, i))
        )
        return (
            f"SELECT row_number() OVER (ORDER BY {order}) AS rn, * "
            f"FROM (SELECT {cast} FROM read_parquet({_literal(path)})) x WHERE {where}"
        )

    for label, where, picked in parts:
        rows, want, differ, first = con.execute(
            f"WITH g AS ({numbered(got, where, picked)}), e AS ({numbered(expected, where, picked)}), "
            f"bad AS (SELECT coalesce(g.rn, e.rn) AS rn FROM g FULL JOIN e ON g.rn = e.rn "
            f"WHERE NOT coalesce({' AND '.join(same('g', 'e', i) for i in picked)}, false)) "
            f"SELECT (SELECT count(*) FROM g), (SELECT count(*) FROM e), "
            f"(SELECT count(*) FROM bad), (SELECT min(rn) FROM bad)"
        ).fetchone()
        if rows != want:
            return f"{label}{rows} rows, expected {want}"
        if differ:
            return f"{label}{differ} of {rows} rows differ, the first at sorted row {first}"
    return None
