#!/usr/bin/env python3
"""Build a V3 table with row lineage.

Run from the repo root:
    python3 test/cpp/integration/data/generate_row_lineage_fixture.py

  iceberg_v3_row_lineage
      One data file of five rows in a manifest whose first row id is 100, so `_row_id` reads
      100..104: neither a stored column (`count` holds 1..5) nor the position in the file
      (0..4).

Hand-forged from the Avro schemas of iceberg_v2_delete, with the row-lineage fields laid out as
DuckDB 2.0.1 writes them through a REST catalog: `next-row-id` in the table metadata,
`first-row-id` and `added-rows` in the snapshot, and `first_row_id` in the manifest list. The
data file has no `_row_id` column and its manifest entry no `first_row_id`, so every row id is
inherited. Not checked with an independent writer; the test compares against DuckDB's reader.
"""

import copy
import json
import pathlib
import shutil

import fastavro

DATA = pathlib.Path(__file__).resolve().parent
NAME = "iceberg_v3_row_lineage"
LOCATION = f"test/cpp/integration/data/{NAME}"
SOURCE = DATA / "iceberg_v2_delete"
SNAPSHOT = 9000000000000000001
FIRST_ROW_ID = 100
OPTIONAL_LONG = ["null", "long"]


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


def main():
    root = DATA / NAME
    if root.exists():
        shutil.rmtree(root)
    (root / "data").mkdir(parents=True)
    (root / "metadata").mkdir()

    source_data = next((SOURCE / "data").glob("0*.parquet"))
    shutil.copyfile(source_data, root / "data" / "a.parquet")

    manifest_schema, manifest_meta, (entry,) = template("-m0")
    manifest_meta["format-version"] = "3"
    entry = copy.deepcopy(entry)
    entry["snapshot_id"] = SNAPSHOT
    entry["data_file"]["file_path"] = f"{LOCATION}/data/a.parquet"
    rows = entry["data_file"]["record_count"]
    length = write_avro(
        root / "metadata" / "data.avro", manifest_schema, manifest_meta, [entry]
    )

    list_schema, list_meta, (listed, _) = template("snap-")
    list_schema = copy.deepcopy(list_schema)
    list_schema["fields"].append(
        {
            "name": "first_row_id",
            "type": OPTIONAL_LONG,
            "default": None,
            "field-id": 520,
        }
    )
    listed = copy.deepcopy(listed)
    listed.update(
        manifest_path=f"{LOCATION}/metadata/data.avro",
        manifest_length=length,
        added_snapshot_id=SNAPSHOT,
        first_row_id=FIRST_ROW_ID,
    )
    manifest_list = f"snap-{SNAPSHOT}.avro"
    write_avro(root / "metadata" / manifest_list, list_schema, list_meta, [listed])

    meta = json.loads((SOURCE / "metadata" / "v1.metadata.json").read_text())
    meta["format-version"] = 3
    meta["location"] = LOCATION
    meta["table-uuid"] = "0b7d3c52-41f6-4c0a-8f27-6a1e9d5b2c34"
    meta["next-row-id"] = FIRST_ROW_ID + rows
    meta["current-snapshot-id"] = SNAPSHOT
    meta["refs"]["main"]["snapshot-id"] = SNAPSHOT
    meta["snapshot-log"] = [{"snapshot-id": SNAPSHOT, "timestamp-ms": 1700000000000}]
    meta["snapshots"] = [
        {
            "manifest-list": f"{LOCATION}/metadata/{manifest_list}",
            "schema-id": 0,
            "sequence-number": 1,
            "snapshot-id": SNAPSHOT,
            "summary": {"added-data-files": "1", "operation": "append"},
            "timestamp-ms": 1700000000000,
            "first-row-id": FIRST_ROW_ID,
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
