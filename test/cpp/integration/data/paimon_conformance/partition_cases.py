# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Compare Paimon's batch reader to hand-written answers and emit snapshot SQL cases."""

import argparse
from collections import Counter
import json
from pathlib import Path


from corpus_checks import digest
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


def check_first_writes(table, flat):
    # The second value is hidden even in historical visible rows. Verify the
    # conflicting insert in the original level-zero file before compaction.
    files = [str(p) for p in table.rglob("*.parquet")]
    partition = "10" if flat else "p"
    import duckdb

    with duckdb.connect(config={"threads": 1}) as db:
        rows = db.execute(
            f"SELECT {partition}, _SEQUENCE_NUMBER, _VALUE_KIND, k, v "
            "FROM read_parquet(?, hive_partitioning=false) WHERE _KEY_k = 7",
            [files],
        ).fetchall()
    expected = [(10, 0, 0, 7, 101), (10, 2, 0, 7, 102)]
    if not flat:
        expected.extend([(20, 0, 0, 7, 201), (20, 2, 0, 7, 202)])
    require(Counter(rows) == Counter(expected), "missing or changed first-row conflict")


def check_inputs(root, inventory):
    # The inventory is sealed with the writer output, before transfer.
    require(not root.is_symlink() and root.is_dir(), "expected a warehouse directory")
    files = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), "unexpected warehouse symlink")
        if not path.is_dir():
            require(path.is_file(), "unexpected warehouse entry")
            files[str(path.relative_to(root.parent))] = digest(path)
    expected = [line.split("  ", 1) for line in inventory.read_text().splitlines()]
    require(
        files and sorted(expected) == sorted([v, k] for k, v in files.items()),
        "warehouse differs from writer inventory",
    )


def projections_for(name, names, rows, latest):
    projections = [("full", names[::-1], "", rows)]
    if latest and "p" in names:
        key = "q" if name == "append_multi" else "p"
        selected = [r for r in rows if r[-1] == 10]
        projections.extend(
            [
                ("partial", "vk", f"{key} = 10", selected),
                ("miss", "kv", f"{key} = 999", []),
                ("outside", "kv", f"{key} NOT BETWEEN 11 AND 20", selected),
                ("unknown", "kv", f"{key} NOT IN (20, NULL)", []),
                ("distinct", "kv", f"{key} IS DISTINCT FROM 20", selected),
                (
                    "either",
                    "kv",
                    f"{key} = 10 OR v = 209",
                    [r for r in rows if r[-1] == 10 or r[1] == 209],
                ),
                (
                    "residual",
                    "k",
                    f"{key} = 10 AND v = 102",
                    [r for r in selected if r[1] == 102],
                ),
            ]
        )
        if name == "append_multi":
            projections.append(("null_partition", "kv", "p IS NULL", selected))
        if name.startswith("append"):
            projections.append(("partition_only", names[2:], "", rows))
    return projections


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
        if name.endswith("first"):
            check_first_writes(table, name == "single_first")
        for snapshot, entry in enumerate(history, 1):
            check(entry, snapshot=snapshot)
            metadata = read_json(table / "snapshot" / f"snapshot-{snapshot}")
            check(metadata, id=snapshot, schemaId=0)
            for key in ("baseManifestList", "deltaManifestList"):
                manifest = table / "manifest" / metadata[key]
                require(
                    manifest.is_file()
                    and manifest.stat().st_size == number(metadata, key + "Size", 1),
                    "missing or truncated manifest list",
                )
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
            projections = projections_for(name, names, rows, snapshot == last)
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
    parser.add_argument("inventory", type=Path)
    args = parser.parse_args()
    check_inputs(args.warehouse, args.inventory)
    print(json.dumps(list(cases(args.warehouse.resolve(strict=True))), indent=2))
