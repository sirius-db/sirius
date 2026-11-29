#!/usr/bin/env python3
"""Build a V3 table with row lineage.

Run from the repo root:
    python3 test/cpp/integration/data/generate_row_lineage_fixture.py

  iceberg_v3_row_lineage
      Three data files in two manifests.

      manifest   sequence  first row id  file       rows (count)  stored lineage
      data.avro  1         100           a.parquet  1..5          none
                                         a2.parquet 1..5          none
      more.avro  2         200           b.parquet  6..8          `_row_id` 7, null, 9
                                                                  `_last_updated_sequence_number`
                                                                  null, 1, null

      a.parquet and a2.parquet have no lineage column, so their rows inherit 100..104 and
      105..109: neither a stored column (`count` holds 1..5) nor the position in the file
      (0..4). b.parquet stores both lineage columns, around the data columns and out of the
      table's column order; a stored value wins and a null inherits, so its rows read `_row_id`
      7, 201, 9 and `_last_updated_sequence_number` 2, 1, 2.

Hand-forged from the Avro schemas of iceberg_v2_delete, with the row-lineage fields laid out as
DuckDB 2.0.1 writes them through a REST catalog: `next-row-id` in the table metadata,
`first-row-id` and `added-rows` in the snapshot, and `first_row_id` in the manifest list. No
manifest entry has a `first_row_id`, so each file's is inherited from its manifest. DuckDB
writes a stored `_row_id` column in an UPDATE, without nulls and without the other column;
b.parquet's mix is written with pyarrow. Not checked with an independent writer; the test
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
LOCATION = f"test/cpp/integration/data/{NAME}"
SOURCE = DATA / "iceberg_v2_delete"
FIRST_SNAPSHOT = 9000000000000000001
SNAPSHOT = 9000000000000000002
FIRST_ROW_ID = 100
SECOND_FIRST_ROW_ID = 200
OPTIONAL_LONG = ["null", "long"]
# Field ids the spec reserves for lineage a data file stores.
ROW_ID_FIELD = 2147483540
SEQUENCE_NUMBER_FIELD = 2147483539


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

    table = pa.table(
        [
            pa.array([7, None, 9], pa.int64()),
            pa.array([6, 7, 8], pa.int64()),
            pa.array(["fig", "grape", "honeydew"], pa.string()),
            pa.array([None, 1, None], pa.int64()),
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
    if root.exists():
        shutil.rmtree(root)
    (root / "data").mkdir(parents=True)
    (root / "metadata").mkdir()

    source_data = next((SOURCE / "data").glob("0*.parquet"))
    for name in ("a.parquet", "a2.parquet"):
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

    first = [entry(name, FIRST_SNAPSHOT, 1) for name in ("a.parquet", "a2.parquet")]
    first_rows = sum(e["data_file"]["record_count"] for e in first)
    first_length = write_avro(
        root / "metadata" / "data.avro", manifest_schema, manifest_meta, first
    )
    rows, size = write_stored_lineage_file(root / "data" / "b.parquet")
    second_length = write_avro(
        root / "metadata" / "more.avro",
        manifest_schema,
        manifest_meta,
        [entry("b.parquet", SNAPSHOT, 2, rows, size)],
    )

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

    def listed(name, length, snapshot, sequence, files, file_rows, first_row_id):
        result = copy.deepcopy(template_listed)
        result.update(
            manifest_path=f"{LOCATION}/metadata/{name}",
            manifest_length=length,
            added_snapshot_id=snapshot,
            sequence_number=sequence,
            min_sequence_number=sequence,
            added_files_count=files,
            added_rows_count=file_rows,
            first_row_id=first_row_id,
        )
        return result

    manifest_list = f"snap-{SNAPSHOT}.avro"
    write_avro(
        root / "metadata" / manifest_list,
        list_schema,
        list_meta,
        [
            listed(
                "data.avro",
                first_length,
                FIRST_SNAPSHOT,
                1,
                2,
                first_rows,
                FIRST_ROW_ID,
            ),
            listed(
                "more.avro", second_length, SNAPSHOT, 2, 1, rows, SECOND_FIRST_ROW_ID
            ),
        ],
    )

    meta = json.loads((SOURCE / "metadata" / "v1.metadata.json").read_text())
    meta["format-version"] = 3
    meta["location"] = LOCATION
    meta["table-uuid"] = "0b7d3c52-41f6-4c0a-8f27-6a1e9d5b2c34"
    meta["next-row-id"] = SECOND_FIRST_ROW_ID + rows
    meta["last-sequence-number"] = 2
    meta["current-snapshot-id"] = SNAPSHOT
    meta["refs"]["main"]["snapshot-id"] = SNAPSHOT
    meta["snapshot-log"] = [{"snapshot-id": SNAPSHOT, "timestamp-ms": 1700000000000}]
    meta["snapshots"] = [
        {
            "manifest-list": f"{LOCATION}/metadata/{manifest_list}",
            "schema-id": 0,
            "sequence-number": 2,
            "snapshot-id": SNAPSHOT,
            "summary": {"added-data-files": "1", "operation": "append"},
            "timestamp-ms": 1700000000000,
            "first-row-id": SECOND_FIRST_ROW_ID,
            "added-rows": rows,
        }
    ]
    (root / "metadata" / "v1.metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )
    (root / "metadata" / "version-hint.text").write_text("1")
    print(f"wrote {NAME}")


if __name__ == "__main__":
    main()
