#!/usr/bin/env python3
"""Build the tables of the position-delete order and row-lineage test.

    python3 test/cpp/integration/data/generate_sequence_lineage_fixtures.py --out DIR

The test runs this once per process, into a scratch directory. Nothing it writes is committed.

  position_order (V2)
      Three data files of five rows and one position-delete file committed at sequence 2:

        a.parquet  data sequence 3   the delete names rows 1 and 3   not applied: the file is newer
        b.parquet  data sequence 1   the delete names row 0          applied
        c.parquet  data sequence 2   the delete names row 4          applied: the same sequence

      A position delete applies to a data file whose data sequence number is not greater than
      its own, so the scan returns 13 rows. A reader that matches by path alone returns 11, and
      one that asks for an older data file returns 14. This is the table after a.parquet was
      removed and added again under the same path.

  position_order_twice (V2)
      The same files, with a.parquet listed a second time at data sequence 1. The delete applies
      to that entry and not to the one at sequence 3, which deletes kept by path cannot serve.

  vector_order (V3)
      The data file and deletion vector of iceberg_v3_deletion_vector, with the data file at
      data sequence 2 and the vector at 1. The vector does not apply: 5 rows, not 3.

  row_lineage (V3)
      manifest   sequence  first row id  file        count   stored `_row_id`  stored sequence
      data.avro  1         100           a.parquet   1..5    none              none
                                         a2.parquet  1..5    none              none
      old.avro   1         none          c0.parquet  1..5    none              none
                                         c.parquet   11..12  50, null          1, null
      more.avro  2         200           b.parquet   6..8    7, null, 9        null, 1, null
                                         b2.parquet  9..10   null, 12          1, null

      a.parquet and a2.parquet inherit `_row_id` 100..104 and 105..109: neither a stored column
      (`count` holds 1..5) nor the position in the file (0..4). b.parquet and b2.parquet store
      both lineage columns, around the data columns and out of the table's column order; a
      stored value wins and a null inherits, so b.parquet reads `_row_id` 7, 201, 9 and
      `_last_updated_sequence_number` 2, 1, 2, and b2.parquet, whose first row id is 203, reads
      203, 12 and 1, 2. c0.parquet and c.parquet have no first row id, so they have no row
      lineage: both columns read NULL, whatever c.parquet stores. c0.parquet has the table's
      schema, as a.parquet and a2.parquet have, and can share a batch with them.

  row_lineage_twice (V3)
      a.parquet of the table above, listed by two manifests whose first row ids are 100 and
      300, which a scan that keeps one lineage a path cannot serve.

Hand-forged from the Avro schemas of iceberg_v2_delete and iceberg_v3_deletion_vector, with the
row-lineage fields laid out as DuckDB 2.0.1 writes them through a REST catalog: `next-row-id`
in the table metadata, `first-row-id` and `added-rows` in the snapshot, and `first_row_id` in
the manifest list. pyiceberg cannot write delete files and applies position deletes by path,
so it is no oracle for these tables; DuckDB's Iceberg reader is, and the test compares
against it.
"""

import argparse
import copy
import json
import pathlib
import shutil

import fastavro
import pyarrow as pa
import pyarrow.parquet as pq

DATA = pathlib.Path(__file__).resolve().parent
V2 = DATA / "iceberg_v2_delete"
V3 = DATA / "iceberg_v3_deletion_vector"
ADDED, EXISTING = 1, 0
# Field ids the spec reserves for lineage a data file stores.
ROW_ID_FIELD = 2147483540
SEQUENCE_NUMBER_FIELD = 2147483539


def snapshot(sequence):
    return 8000000000000000000 + sequence


def template(source, part):
    path = next(p for p in (source / "metadata").glob("*.avro") if part in p.name)
    with path.open("rb") as fh:
        reader = fastavro.reader(fh)
        metadata = {
            k: v for k, v in reader.metadata.items() if not k.startswith("avro.")
        }
        return reader.writer_schema, metadata, list(reader)


def write_avro(path, schema, metadata, records):
    with path.open("wb") as fh:
        fastavro.writer(fh, schema, records, codec="null", metadata=metadata)
    return path.stat().st_size


def entry(base, path, sequence, status=ADDED):
    """The manifest entry of the Parquet file at `path`, at data sequence `sequence`."""
    result = copy.deepcopy(base)
    result["status"], result["snapshot_id"] = status, snapshot(sequence)
    result["sequence_number"] = result["file_sequence_number"] = sequence
    result["data_file"].update(
        file_path=str(path),
        record_count=pq.ParquetFile(path).metadata.num_rows,
        file_size_in_bytes=path.stat().st_size,
        split_offsets=None,
    )
    return result


def write_table(root, source, uuid, sequence, manifests, first_row_ids=False):
    """Write the manifests, manifest list and metadata of the table at `root`.

    `manifests` is (file, content, sequence, schema, metadata, entries, first row id) per
    manifest; the last is the one the current snapshot added. `source` supplies the manifest
    list's schema and the table metadata.
    """
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    list_schema, list_meta, (list_row, _) = template(source, "snap-")
    if first_row_ids:
        list_schema = copy.deepcopy(list_schema)
        list_schema["fields"].append(
            {
                "name": "first_row_id",
                "type": ["null", "long"],
                "default": None,
                "field-id": 520,
            }
        )
    listed = []
    for file, content, at, schema, metadata, entries, first_row_id in manifests:
        path = root / "metadata" / file
        added = [e for e in entries if e["status"] == ADDED]
        existing = [e for e in entries if e["status"] == EXISTING]
        row = copy.deepcopy(list_row)
        row.update(
            manifest_path=str(path),
            manifest_length=write_avro(path, schema, metadata, entries),
            content=content,
            sequence_number=at,
            min_sequence_number=min(e["sequence_number"] for e in entries),
            added_snapshot_id=snapshot(at),
            added_files_count=len(added),
            existing_files_count=len(existing),
            added_rows_count=sum(e["data_file"]["record_count"] for e in added),
            existing_rows_count=sum(e["data_file"]["record_count"] for e in existing),
        )
        if first_row_ids:
            row["first_row_id"] = first_row_id
        listed.append(row)
    manifest_list = root / "metadata" / f"snap-{snapshot(sequence)}.avro"
    write_avro(manifest_list, list_schema, list_meta, listed)

    meta = json.loads((source / "metadata" / "v1.metadata.json").read_text())
    meta["location"] = str(root)
    meta["table-uuid"] = uuid
    meta["last-sequence-number"] = sequence
    meta["current-snapshot-id"] = snapshot(sequence)
    meta["refs"]["main"]["snapshot-id"] = snapshot(sequence)
    meta["snapshot-log"] = [
        {"snapshot-id": snapshot(sequence), "timestamp-ms": 1700000000000}
    ]
    current = {
        "manifest-list": str(manifest_list),
        "schema-id": 0,
        "sequence-number": sequence,
        "snapshot-id": snapshot(sequence),
        "summary": {"added-data-files": "1", "operation": "append"},
        "timestamp-ms": 1700000000000,
    }
    if first_row_ids:
        meta["format-version"] = 3
        meta["next-row-id"] = first_row_id + listed[-1]["added_rows_count"]
        current["first-row-id"] = first_row_id
        current["added-rows"] = listed[-1]["added_rows_count"]
    meta["snapshots"] = [current]
    (root / "metadata" / "v1.metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )
    (root / "metadata" / "version-hint.text").write_text("1")


def position_order_tables(out):
    root = out / "position_order"
    (root / "data").mkdir(parents=True)
    schema, data_meta, (data_entry,) = template(V2, "-m0")
    _, delete_meta, (delete_entry,) = template(V2, "-m1")
    data_schema = pq.read_schema(next((V2 / "data").glob("0*.parquet")))
    delete_schema = pq.read_schema(next((V2 / "data").glob("delete-*.parquet")))

    # (file, data sequence, rows, positions the delete file names)
    files = [
        ("a", 3, ["apple", "banana", "cherry", "date", "elderberry"], [1, 3]),
        ("b", 1, ["fig", "grape", "honeydew", "kiwi", "lemon"], [0]),
        ("c", 2, ["mango", "nectarine", "orange", "papaya", "quince"], [4]),
    ]
    data, deleted_paths, deleted_positions, first = [], [], [], 1
    for name, sequence, fruits, positions in files:
        path = root / "data" / f"{name}.parquet"
        counts = list(range(first, first + len(fruits)))
        first += len(fruits)
        pq.write_table(
            pa.table({"fruit": fruits, "count": counts}, schema=data_schema), path
        )
        data.append(
            entry(data_entry, path, sequence, ADDED if sequence == 3 else EXISTING)
        )
        deleted_paths += [str(path)] * len(positions)
        deleted_positions += positions
    delete_file = root / "data" / "pos-delete.parquet"
    pq.write_table(
        pa.table(
            {"file_path": deleted_paths, "pos": deleted_positions}, schema=delete_schema
        ),
        delete_file,
    )
    deletes = [entry(delete_entry, delete_file, 2, EXISTING)]

    def table(target, uuid, data_entries):
        write_table(
            target,
            V2,
            uuid,
            3,
            [
                ("data.avro", 0, 3, schema, data_meta, data_entries, None),
                ("deletes.avro", 1, 2, schema, delete_meta, deletes, None),
            ],
        )

    table(root, "5f0c2f0e-7a1d-4a65-9d0e-3b6f2a9c8e11", data)
    # a.parquet once more, as it was before it was removed and added again.
    earlier = entry(data_entry, root / "data" / "a.parquet", 1, EXISTING)
    table(
        out / "position_order_twice",
        "8d2b6a4c-1e3f-4b7a-9c5d-2f4e6a8b0c13",
        data + [earlier],
    )


def vector_order_table(out):
    data_schema, data_meta, (data_entry,) = template(V3, "-m0")
    # A delete manifest's entries carry the vector's blob and the data file it names.
    delete_schema, delete_meta, (delete_entry,) = template(V3, "-m1")
    # The data file moves to sequence 2; the vector stays at 1 and names the same path.
    data_entry["snapshot_id"] = snapshot(2)
    data_entry["sequence_number"] = data_entry["file_sequence_number"] = 2
    delete_entry["status"], delete_entry["snapshot_id"] = EXISTING, snapshot(1)
    write_table(
        out / "vector_order",
        V3,
        "3c9e1f7a-5b2d-4e8f-a1c6-7d0b9e2f4a15",
        2,
        [
            ("data.avro", 0, 2, data_schema, data_meta, [data_entry], None),
            ("deletes.avro", 1, 1, delete_schema, delete_meta, [delete_entry], None),
        ],
    )


def row_lineage_tables(out):
    root = out / "row_lineage"
    (root / "data").mkdir(parents=True)
    schema, meta, (base,) = template(V2, "-m0")
    meta = dict(meta, **{"format-version": "3"})
    plain = next((V2 / "data").glob("0*.parquet"))

    def copied(name):
        shutil.copyfile(plain, root / "data" / name)
        return root / "data" / name

    def stored(name, row_ids, counts, fruits, sequence_numbers):
        def field(column, kind, field_id):
            return pa.field(column, kind, metadata={"PARQUET:field_id": str(field_id)})

        table = pa.table(
            [
                pa.array(row_ids, pa.int64()),
                pa.array(counts, pa.int64()),
                pa.array(fruits, pa.string()),
                pa.array(sequence_numbers, pa.int64()),
            ],
            schema=pa.schema(
                [
                    field("_row_id", pa.int64(), ROW_ID_FIELD),
                    field("count", pa.int64(), 2),
                    field("fruit", pa.string(), 1),
                    field(
                        "_last_updated_sequence_number",
                        pa.int64(),
                        SEQUENCE_NUMBER_FIELD,
                    ),
                ]
            ),
        )
        pq.write_table(table, root / "data" / name, compression="snappy")
        return root / "data" / name

    a, a2, c0 = (copied(name) for name in ("a.parquet", "a2.parquet", "c0.parquet"))
    b = stored(
        "b.parquet",
        [7, None, 9],
        [6, 7, 8],
        ["fig", "grape", "honeydew"],
        [None, 1, None],
    )
    b2 = stored("b2.parquet", [None, 12], [9, 10], ["kiwi", "lemon"], [1, None])
    c = stored("c.parquet", [50, None], [11, 12], ["mango", "nectarine"], [1, None])

    def table(target, uuid, manifests):
        write_table(
            target,
            V2,
            uuid,
            2,
            [
                (file, 0, sequence, schema, meta, entries, first_row_id)
                for file, sequence, first_row_id, entries in manifests
            ],
            first_row_ids=True,
        )

    table(
        root,
        "0b7d3c52-41f6-4c0a-8f27-6a1e9d5b2c34",
        [
            ("data.avro", 1, 100, [entry(base, a, 1), entry(base, a2, 1)]),
            # A manifest without a first row id: its files have no row lineage.
            ("old.avro", 1, None, [entry(base, c0, 1), entry(base, c, 1)]),
            ("more.avro", 2, 200, [entry(base, b, 2), entry(base, b2, 2)]),
        ],
    )
    table(
        out / "row_lineage_twice",
        "6e1a9c3b-7d2f-4b85-a4c0-9f3e5d7b1a26",
        [
            ("data.avro", 1, 100, [entry(base, a, 1)]),
            ("again.avro", 2, 300, [entry(base, a, 2)]),
        ],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", required=True, help="directory the tables are written to"
    )
    out = pathlib.Path(parser.parse_args().out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    position_order_tables(out)
    vector_order_table(out)
    row_lineage_tables(out)


if __name__ == "__main__":
    main()
