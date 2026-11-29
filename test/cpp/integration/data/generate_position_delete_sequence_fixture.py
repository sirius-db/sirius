#!/usr/bin/env python3
"""Build a fixture whose position-delete file is older than one of the data files it names.

Run from the repo root:
    python3 test/cpp/integration/data/generate_position_delete_sequence_fixture.py

  iceberg_v2_pos_delete_sequence
      Three data files of five rows and one position-delete file committed at sequence 2:

        a.parquet  data sequence 3   the delete names rows 1 and 3   not applied: the file is newer
        b.parquet  data sequence 1   the delete names row 0          applied
        c.parquet  data sequence 2   the delete names row 4          applied: the same sequence

      A position delete applies to a data file whose data sequence number is not greater than
      its own, so the scan returns 13 rows. A reader that matches by path alone returns 11, and
      one that asks for an older data file returns 14.

      This is the table after a.parquet was removed and added again under the same path, while
      the delete file stayed live for b.parquet and c.parquet.

Hand-forged from the Avro schemas of iceberg_v2_delete. pyiceberg cannot write delete files,
and its reader applies position deletes by path, so it is no oracle for this table; DuckDB's
Iceberg reader is, and the test compares against it.
"""

import copy
import json
import pathlib
import shutil

import fastavro
import pyarrow as pa
import pyarrow.parquet as pq

DATA = pathlib.Path(__file__).resolve().parent
NAME = "iceberg_v2_pos_delete_sequence"
LOCATION = f"test/cpp/integration/data/{NAME}"
SOURCE = DATA / "iceberg_v2_delete"
SNAPSHOT = {1: 8000000000000000001, 2: 8000000000000000002, 3: 8000000000000000003}
ADDED, EXISTING = 1, 0

# (file, data sequence, rows, positions the delete file names)
DATA_FILES = [
    ("a", 3, ["apple", "banana", "cherry", "date", "elderberry"], [1, 3]),
    ("b", 1, ["fig", "grape", "honeydew", "kiwi", "lemon"], [0]),
    ("c", 2, ["mango", "nectarine", "orange", "papaya", "quince"], [4]),
]
DELETE_SEQUENCE = 2
CURRENT = 3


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
            sync_marker=b"pos-sequence-001",
        )
    return path.stat().st_size


def main():
    root = DATA / NAME
    if root.exists():
        shutil.rmtree(root)
    (root / "data").mkdir(parents=True)
    (root / "metadata").mkdir()

    data_schema = pq.read_schema(next((SOURCE / "data").glob("0*.parquet")))
    delete_schema = pq.read_schema(next((SOURCE / "data").glob("delete-*.parquet")))
    manifest_schema, data_meta, (data_entry,) = template("-m0")
    _, delete_meta, (delete_entry,) = template("-m1")
    list_schema, list_meta, (list_entry, _) = template("snap-")

    def entry(base, name, rows, status, sequence):
        e = copy.deepcopy(base)
        e["status"], e["snapshot_id"] = status, SNAPSHOT[sequence]
        e["sequence_number"] = e["file_sequence_number"] = sequence
        e["data_file"]["file_path"] = f"{LOCATION}/data/{name}"
        e["data_file"]["record_count"] = rows
        e["data_file"]["file_size_in_bytes"] = (root / "data" / name).stat().st_size
        return e

    data_entries, deleted_paths, deleted_positions = [], [], []
    first = 1
    for name, sequence, fruits, positions in DATA_FILES:
        counts = list(range(first, first + len(fruits)))
        first += len(fruits)
        pq.write_table(
            pa.table({"fruit": fruits, "count": counts}, schema=data_schema),
            root / "data" / f"{name}.parquet",
        )
        status = ADDED if sequence == CURRENT else EXISTING
        data_entries.append(
            entry(data_entry, f"{name}.parquet", len(fruits), status, sequence)
        )
        deleted_paths += [f"{LOCATION}/data/{name}.parquet"] * len(positions)
        deleted_positions += positions
    pq.write_table(
        pa.table(
            {"file_path": deleted_paths, "pos": deleted_positions}, schema=delete_schema
        ),
        root / "data" / "pos-delete.parquet",
    )
    delete_entries = [
        entry(
            delete_entry,
            "pos-delete.parquet",
            len(deleted_positions),
            EXISTING,
            DELETE_SEQUENCE,
        )
    ]

    listed = []
    for name, meta, content, sequence, entries in [
        ("data.avro", data_meta, 0, CURRENT, data_entries),
        ("deletes.avro", delete_meta, 1, DELETE_SEQUENCE, delete_entries),
    ]:
        path = root / "metadata" / name
        length = write_avro(path, manifest_schema, meta, entries)
        added = [e for e in entries if e["status"] == ADDED]
        existing = [e for e in entries if e["status"] == EXISTING]
        row = copy.deepcopy(list_entry)
        row.update(
            manifest_path=f"{LOCATION}/metadata/{name}",
            manifest_length=length,
            content=content,
            sequence_number=sequence,
            min_sequence_number=min(e["sequence_number"] for e in entries),
            added_snapshot_id=SNAPSHOT[sequence],
            added_files_count=len(added),
            existing_files_count=len(existing),
            added_rows_count=sum(e["data_file"]["record_count"] for e in added),
            existing_rows_count=sum(e["data_file"]["record_count"] for e in existing),
        )
        listed.append(row)
    manifest_list = f"snap-{SNAPSHOT[CURRENT]}.avro"
    write_avro(root / "metadata" / manifest_list, list_schema, list_meta, listed)

    meta = json.loads((SOURCE / "metadata" / "v1.metadata.json").read_text())
    meta["location"] = LOCATION
    meta["table-uuid"] = "5f0c2f0e-7a1d-4a65-9d0e-3b6f2a9c8e11"
    meta["last-sequence-number"] = CURRENT
    meta["current-snapshot-id"] = SNAPSHOT[CURRENT]
    meta["refs"]["main"]["snapshot-id"] = SNAPSHOT[CURRENT]
    meta["snapshot-log"] = [
        {"snapshot-id": SNAPSHOT[CURRENT], "timestamp-ms": 1700000000000}
    ]
    meta["snapshots"] = [
        {
            "manifest-list": f"{LOCATION}/metadata/{manifest_list}",
            "schema-id": 0,
            "sequence-number": CURRENT,
            "snapshot-id": SNAPSHOT[CURRENT],
            "summary": {"added-data-files": "1", "operation": "append"},
            "timestamp-ms": 1700000000000,
        }
    ]
    (root / "metadata" / "v1.metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )
    (root / "metadata" / "version-hint.text").write_text("1")
    print(f"wrote {NAME}")


if __name__ == "__main__":
    main()
