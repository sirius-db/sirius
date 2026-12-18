# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Stored references of the benchmark harnesses.

A reference folder holds the results that later runs are validated against, plus manifest.json,
written last, with the fingerprint of the inputs the results were made from. A run refuses a
reference made from other inputs.

Nothing here imports duckdb at load time: distributed/bench.py imports this module on a Slurm
head node that has no duckdb. compare_parquet() takes the caller's connection.
"""

import hashlib
import json
import os

FORMAT = 1
MANIFEST = "manifest.json"
FLOAT_TYPES = ("DOUBLE", "FLOAT", "REAL", "DECIMAL")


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


def compare_parquet(con, got, expected, keys=None, rel_tol=1e-6, abs_tol=1e-9):
    """None when the rows of two Parquet answers match, else what differs.

    Columns pair by position, so the names may differ. Rows pair after a sort on every compared
    column, the exact ones first; the order of the files does not count. Float and decimal values
    match within rel_tol of the larger one (GPU sums differ in the last digits), the others as
    text. keys limits the compare to those columns of the expected answer: where correct answers
    can hold different rows among ties on the sort keys, compare those keys only. It runs in
    DuckDB, so an answer of 100 million rows does not go through Python.
    """
    columns = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet({_literal(expected)})"
    ).fetchall()
    width = len(
        con.execute(f"DESCRIBE SELECT * FROM read_parquet({_literal(got)})").fetchall()
    )
    if width != len(columns):
        return f"{width} columns, expected {len(columns)}"
    names = [c[0] for c in columns]
    picked = [names.index(k) + 1 for k in keys] if keys else range(1, len(names) + 1)
    floats = [i for i in picked if columns[i - 1][1].startswith(FLOAT_TYPES)]
    exact = [i for i in picked if i not in floats]
    select = ", ".join(
        [f"CAST(#{i} AS VARCHAR) AS c{i}" for i in exact]
        + [f"CAST(#{i} AS DOUBLE) AS c{i}" for i in floats]
    )
    order = ", ".join(f"c{i}" for i in exact + floats)
    same = " AND ".join(
        [f"g.c{i} IS NOT DISTINCT FROM e.c{i}" for i in exact]
        + [
            f"((g.c{i} IS NULL AND e.c{i} IS NULL) OR abs(g.c{i} - e.c{i}) <= "
            f"{rel_tol} * greatest(abs(g.c{i}), abs(e.c{i})) + {abs_tol})"
            for i in floats
        ]
    )

    def numbered(path):
        return (
            f"SELECT row_number() OVER (ORDER BY {order}) AS rn, * "
            f"FROM (SELECT {select} FROM read_parquet({_literal(path)}))"
        )

    rows, want, differ, first = con.execute(
        f"WITH g AS ({numbered(got)}), e AS ({numbered(expected)}), "
        f"bad AS (SELECT coalesce(g.rn, e.rn) AS rn FROM g FULL JOIN e ON g.rn = e.rn "
        f"WHERE NOT coalesce({same}, false)) "
        f"SELECT (SELECT count(*) FROM g), (SELECT count(*) FROM e), "
        f"(SELECT count(*) FROM bad), (SELECT min(rn) FROM bad)"
    ).fetchone()
    if rows != want:
        return f"{rows} rows, expected {want}"
    if differ:
        return f"{differ} of {rows} rows differ, the first at sorted row {first}"
    return None
