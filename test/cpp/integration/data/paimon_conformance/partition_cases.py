# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Compare Paimon's batch reader to hand-written answers and emit snapshot SQL cases."""

import argparse
from collections import Counter
import json
from pathlib import Path

from direct_decode import check, number, require, unique_object
from run_conformance import compare_rows, scan_sql


# Logical rows in k,v,p order. A later occurrence of 7 must not cross partitions.
ORIGINAL = [(7, 101, 10), (8, 108, 10), (7, 201, 20), (9, 209, 20)]
NEW_KEYS = [(11, 111, 10), (12, 212, 20)]
REPLACEMENTS = [(7, 102, 10), (7, 202, 20)]
TABLES = ("append", "append_multi", "mor", "dv", "first", "single_first")


def expected(name, snapshot):
    lookup = name in ("dv", "first", "single_first")
    if lookup and snapshot == 1:
        return []
    rows = ORIGINAL
    if snapshot == (4 if lookup else 2):
        rows = ORIGINAL + NEW_KEYS
        if name in ("dv", "mor"):
            rows = [row for row in rows if row[0] != 7] + REPLACEMENTS
        elif name.startswith("append"):
            rows += REPLACEMENTS
    if name == "single_first":
        return [(k, v) for k, v, p in rows if p == 10]
    if name == "append_multi":
        # Physical schema order p,q differs from partition order q,p.
        return [(k, v, None if p == 10 else 0, p) for k, v, p in rows]
    return rows


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_object)


def validate_files(root, name, snapshot, files):
    """Check the specific split shapes required by these examples."""
    parts = ("p=10", "p=20")
    if name == "single_first":
        parts = ("",)
    elif name == "append_multi":
        parts = ("q=10/p=__DEFAULT_PARTITION__", "q=20/p=0")
    if name in ("append", "append_multi", "mor"):
        layout = [(0, 2, 0)] * snapshot
    else:
        layout = [] if snapshot == 1 else [(5, 2, 0)]
        if snapshot == 4:
            layout = [(5, 2, 1), (4, 2, 0)] if name == "dv" else [(5, 2, 0), (4, 1, 0)]
    required = Counter(
        (Path("tpch.db", name, part, "bucket-0"), *shape)
        for part in parts
        for shape in layout
    )
    require(type(files) is list, "expected file list")
    paths = set()
    for file in files:
        path = Path(file["path"])
        require(
            path not in paths and (root / path).is_file(),
            "missing or repeated data file",
        )
        paths.add(path)
        check(file, raw=not (name == "mor" and snapshot == 2))
        key = (
            path.parent,
            number(file, "level"),
            number(file, "rows", 1),
            number(file, "deleted"),
        )
        require(
            required[key] > 0, "unexpected partition, level, rows or deletion count"
        )
        required[key] -= 1
    require(not any(required.values()), "incomplete file inventory")


def validate_schema(table, name, names):
    schema = read_json(table / "schema/schema-0")
    partitions = {"single_first": [], "append_multi": ["q", "p"]}.get(name, ["p"])
    keys = [] if name.startswith("append") else partitions + ["k"]
    check(schema, id=0, partitionKeys=partitions, primaryKeys=keys)
    for i, (field, column) in enumerate(zip(schema["fields"], names, strict=True)):
        check(
            field,
            id=i,
            name=column,
            type="BIGINT NOT NULL" if column in keys else "BIGINT",
        )
    options = schema["options"]
    check(options, bucket="1", **{"bucket-key": "k", "file.format": "parquet"})
    if keys:
        require(
            options["merge-engine"]
            == ("first-row" if name.endswith("first") else "deduplicate"),
            "wrong merge engine",
        )
    require(
        options.get("deletion-vectors.enabled", "false")
        == ("true" if name == "dv" else "false"),
        "wrong DV option",
    )


def cases(root):
    for name in TABLES:
        table = root / "tpch.db" / name
        history = read_json(root / (name + ".json"))
        last = 2 if name in ("append", "append_multi", "mor") else 4
        require(
            len(history) == last
            and (table / "snapshot/LATEST").read_text() == str(last),
            "unexpected history",
        )
        names = {"single_first": "kv", "append_multi": "kvpq"}.get(name, "kvp")
        validate_schema(table, name, names)
        for snapshot, entry in enumerate(history, 1):
            check(entry, snapshot=snapshot)
            metadata = read_json(table / "snapshot" / f"snapshot-{snapshot}")
            check(metadata, id=snapshot, schemaId=0)
            if name == "dv" and snapshot == 4:
                require(
                    (table / "manifest" / metadata["indexManifest"]).is_file(),
                    "missing DV manifest",
                )
            validate_files(root, name, snapshot, entry["files"])
            rows = expected(name, snapshot)
            columns = [[c, "BIGINT"] for c in names]
            require(
                type(entry["rows"]) is list
                and all(type(row) is list for row in entry["rows"]),
                "expected row arrays",
            )
            compare_rows(
                dict(columns=columns, rows=rows),
                [dict(zip(names, row, strict=True)) for row in entry["rows"]],
            )
            if not rows:
                continue  # No visible files before lookup. This cannot prove pruning.
            source = scan_sql(table, snapshot)
            projections = [("full", names[::-1], "", rows)]
            if snapshot == last and "p" in names:
                key = "q" if name == "append_multi" else "p"
                selected = [r for r in rows if r[-1] == 10]
                projections.extend(
                    [
                        ("partial", "vk", f"{key} = 10", selected),
                        ("miss", "kv", f"{key} = 999", []),
                        (
                            "residual",
                            "k",
                            f"{key} = 10 AND v = 102",
                            [r for r in selected if r[1] == 102],
                        ),
                    ]
                )
                if name.startswith("append"):
                    projections.append(("partition_only", names[2:], "", rows))
            for label, fields, predicate, answer in projections:
                sql = f"SELECT {', '.join(fields)} FROM {source}"
                if predicate:
                    sql += " WHERE " + predicate
                yield dict(
                    id=f"{name}_{snapshot}_{label}",
                    table=name,
                    snapshot=snapshot,
                    sql=sql,
                    columns=[[c, "BIGINT"] for c in fields],
                    rows=[[r[names.index(c)] for c in fields] for r in answer],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("warehouse", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(cases(args.warehouse.resolve(strict=True))), indent=2))
