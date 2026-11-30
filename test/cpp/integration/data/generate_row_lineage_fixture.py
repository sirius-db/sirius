#!/usr/bin/env python3
"""Build a V3 table with row lineage.

Run from the repo root:
    python3 test/cpp/integration/data/generate_row_lineage_fixture.py

  iceberg_v3_row_lineage
      Six data files in three manifests.

      manifest   sequence  first row id  file        count   stored `_row_id`  stored sequence
      data.avro  1         100           a.parquet   1..5    none              none
                                         a2.parquet  1..5    none              none
      old.avro   1         none          c0.parquet  1..5    none              none
                                         c.parquet   11..12  50, null          1, null
      more.avro  2         200           b.parquet   6..8    7, null, 9        null, 1, null
                                         b2.parquet  9..10   null, 12          1, null

      a.parquet and a2.parquet have no lineage column, so their rows inherit 100..104 and
      105..109: neither a stored column (`count` holds 1..5) nor the position in the file
      (0..4). b.parquet and b2.parquet store both lineage columns, around the data columns and
      out of the table's column order; a stored value wins and a null inherits, so b.parquet
      reads `_row_id` 7, 201, 9 and `_last_updated_sequence_number` 2, 1, 2, and b2.parquet,
      whose first row id is 203, reads 203, 12 and 1, 2. The two files have the same physical
      schema and follow one another in the scan. c0.parquet and c.parquet have no first row
      id, so they have no row lineage: both columns read NULL for their rows, whatever
      c.parquet stores. c0.parquet has the table's schema, as a.parquet and a2.parquet have,
      and can share a batch with them.

  iceberg_v3_row_lineage_twice
      a.parquet of the table above, listed by two manifests whose first row ids are 100 and
      300. Its rows read `_row_id` 100..104 from one entry and 300..304 from the other, which a
      scan that keeps one lineage a path cannot serve. Metadata only.

Hand-forged from the Avro schemas of iceberg_v2_delete, with the row-lineage fields laid out as
DuckDB 2.0.1 writes them through a REST catalog: `next-row-id` in the table metadata,
`first-row-id` and `added-rows` in the snapshot, and `first_row_id` in the manifest list. No
manifest entry has a `first_row_id`, so each file's is inherited from its manifest. DuckDB
writes a stored `_row_id` column in an UPDATE, without nulls and without the other column;
the mixes here are written with pyarrow. Not checked with an independent writer; the test
compares against DuckDB's reader.
"""

import copy
import json
import pathlib
import shutil

import fastavro
import pyarrow as pa
import pyarrow.parquet as pq

DATA = pathlib.Path(__file__).resolve().parent
NAME = "iceberg_v3_row_lineage"
TWICE = "iceberg_v3_row_lineage_twice"
LOCATION = f"test/cpp/integration/data/{NAME}"
SOURCE = DATA / "iceberg_v2_delete"
FIRST_SNAPSHOT = 9000000000000000001
SNAPSHOT = 9000000000000000002
FIRST_ROW_ID = 100
SECOND_FIRST_ROW_ID = 200
TWICE_FIRST_ROW_ID = 300
OPTIONAL_LONG = ["null", "long"]
# Field ids the spec reserves for lineage a data file stores.
ROW_ID_FIELD = 2147483540
SEQUENCE_NUMBER_FIELD = 2147483539

# file: (`_row_id`, count, fruit, `_last_updated_sequence_number`)
STORED = {
    "b.parquet": (
        [7, None, 9],
        [6, 7, 8],
        ["fig", "grape", "honeydew"],
        [None, 1, None],
    ),
    "b2.parquet": ([None, 12], [9, 10], ["kiwi", "lemon"], [1, None]),
    "c.parquet": ([50, None], [11, 12], ["mango", "nectarine"], [1, None]),
}


def template(part):
    path = next(p for p in (SOURCE / "metadata").glob("*.avro") if part in p.name)
    with path.open("rb") as fh:
        reader = fastavro.reader(fh)
        metadata = {
            k: v for k, v in reader.metadata.items() if not k.startswith("avro.")
        }
        return reader.writer_schema, metadata, list(reader)


def write_avro(path, schema, metadata, records):
    # A fixed sync marker, so that a second run writes the same bytes.
    with path.open("wb") as fh:
        fastavro.writer(
            fh,
            schema,
            records,
            codec="null",
            metadata=metadata,
            sync_marker=b"row-lineage-0001",
        )
    return path.stat().st_size


def write_stored_lineage_file(path):
    def field(name, kind, field_id):
        return pa.field(name, kind, metadata={"PARQUET:field_id": str(field_id)})

    row_ids, counts, fruits, sequence_numbers = STORED[path.name]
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
                    "_last_updated_sequence_number", pa.int64(), SEQUENCE_NUMBER_FIELD
                ),
            ]
        ),
    )
    pq.write_table(table, path, compression="snappy")
    return table.num_rows, path.stat().st_size


def main():
    root = DATA / NAME
    for name in (NAME, TWICE):
        if (DATA / name).exists():
            shutil.rmtree(DATA / name)
        (DATA / name / "metadata").mkdir(parents=True)
    (root / "data").mkdir()

    source_data = next((SOURCE / "data").glob("0*.parquet"))
    for name in ("a.parquet", "a2.parquet", "c0.parquet"):
        shutil.copyfile(source_data, root / "data" / name)

    manifest_schema, manifest_meta, (template_entry,) = template("-m0")
    manifest_meta["format-version"] = "3"

    def entry(name, snapshot, sequence, rows=None, size=None):
        result = copy.deepcopy(template_entry)
        result["snapshot_id"] = snapshot
        result["sequence_number"] = result["file_sequence_number"] = sequence
        result["data_file"]["file_path"] = f"{LOCATION}/data/{name}"
        if rows is not None:
            result["data_file"].update(
                record_count=rows, file_size_in_bytes=size, split_offsets=None
            )
        return result

    def stored_entry(name, snapshot, sequence):
        rows, size = write_stored_lineage_file(root / "data" / name)
        return entry(name, snapshot, sequence, rows, size)

    list_schema, list_meta, (template_listed, _) = template("snap-")
    list_schema = copy.deepcopy(list_schema)
    list_schema["fields"].append(
        {
            "name": "first_row_id",
            "type": OPTIONAL_LONG,
            "default": None,
            "field-id": 520,
        }
    )

    def table(name, uuid, manifests):
        """`manifests` is (file, snapshot, sequence, first row id, entries) per manifest."""
        target = DATA / name / "metadata"
        listed = []
        for file, snapshot, sequence, first_row_id, entries in manifests:
            length = write_avro(target / file, manifest_schema, manifest_meta, entries)
            row = copy.deepcopy(template_listed)
            row.update(
                manifest_path=f"test/cpp/integration/data/{name}/metadata/{file}",
                manifest_length=length,
                added_snapshot_id=snapshot,
                sequence_number=sequence,
                min_sequence_number=sequence,
                added_files_count=len(entries),
                added_rows_count=sum(e["data_file"]["record_count"] for e in entries),
                first_row_id=first_row_id,
            )
            listed.append(row)
        # The last manifest is the one the current snapshot added.
        first_row_id, added_rows = manifests[-1][3], listed[-1]["added_rows_count"]
        manifest_list = f"snap-{SNAPSHOT}.avro"
        write_avro(target / manifest_list, list_schema, list_meta, listed)

        meta = json.loads((SOURCE / "metadata" / "v1.metadata.json").read_text())
        meta["format-version"] = 3
        meta["location"] = f"test/cpp/integration/data/{name}"
        meta["table-uuid"] = uuid
        meta["next-row-id"] = first_row_id + added_rows
        meta["last-sequence-number"] = 2
        meta["current-snapshot-id"] = SNAPSHOT
        meta["refs"]["main"]["snapshot-id"] = SNAPSHOT
        meta["snapshot-log"] = [
            {"snapshot-id": SNAPSHOT, "timestamp-ms": 1700000000000}
        ]
        meta["snapshots"] = [
            {
                "manifest-list": f"{meta['location']}/metadata/{manifest_list}",
                "schema-id": 0,
                "sequence-number": 2,
                "snapshot-id": SNAPSHOT,
                "summary": {
                    "added-data-files": str(len(manifests[-1][4])),
                    "operation": "append",
                },
                "timestamp-ms": 1700000000000,
                "first-row-id": first_row_id,
                "added-rows": added_rows,
            }
        ]
        (target / "v1.metadata.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n"
        )
        (target / "version-hint.text").write_text("1")
        print(f"wrote {name}")

    table(
        NAME,
        "0b7d3c52-41f6-4c0a-8f27-6a1e9d5b2c34",
        [
            (
                "data.avro",
                FIRST_SNAPSHOT,
                1,
                FIRST_ROW_ID,
                [entry(n, FIRST_SNAPSHOT, 1) for n in ("a.parquet", "a2.parquet")],
            ),
            # A manifest without a first row id: its files have no row lineage.
            (
                "old.avro",
                FIRST_SNAPSHOT,
                1,
                None,
                [
                    entry("c0.parquet", FIRST_SNAPSHOT, 1),
                    stored_entry("c.parquet", FIRST_SNAPSHOT, 1),
                ],
            ),
            (
                "more.avro",
                SNAPSHOT,
                2,
                SECOND_FIRST_ROW_ID,
                [stored_entry(n, SNAPSHOT, 2) for n in ("b.parquet", "b2.parquet")],
            ),
        ],
    )
    table(
        TWICE,
        "6e1a9c3b-7d2f-4b85-a4c0-9f3e5d7b1a26",
        [
            (
                "data.avro",
                FIRST_SNAPSHOT,
                1,
                FIRST_ROW_ID,
                [entry("a.parquet", FIRST_SNAPSHOT, 1)],
            ),
            (
                "again.avro",
                SNAPSHOT,
                2,
                TWICE_FIRST_ROW_ID,
                [entry("a.parquet", SNAPSHOT, 2)],
            ),
        ],
    )


if __name__ == "__main__":
    main()
