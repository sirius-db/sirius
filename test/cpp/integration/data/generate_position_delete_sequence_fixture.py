#!/usr/bin/env python3
"""Build fixtures whose position deletes are older than a data file they name.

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

  iceberg_v2_pos_delete_two_sequences
      The same files, with a.parquet listed a second time at data sequence 1. The delete applies
      to that entry and not to the one at sequence 3, and a reader that keeps deletes by path
      cannot serve both. Metadata only: its manifests name the files of the table above.

  iceberg_v3_dv_sequence
      The data file and deletion vector of iceberg_v3_deletion_vector, with the data file at
      data sequence 2 and the vector at 1. The vector does not apply, so the scan returns all 5
      rows; matching by `referenced_data_file` alone returns 3. Metadata only.

Hand-forged from the Avro schemas of iceberg_v2_delete and iceberg_v3_deletion_vector.
pyiceberg cannot write delete files, and its reader applies position deletes by path, so it is
no oracle for these tables; DuckDB's Iceberg reader is, and the tests compare against it.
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
TWICE = "iceberg_v2_pos_delete_two_sequences"
VECTOR = "iceberg_v3_dv_sequence"
SOURCE = DATA / "iceberg_v2_delete"
VECTOR_SOURCE = DATA / "iceberg_v3_deletion_vector"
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


def location(name):
    return f"test/cpp/integration/data/{name}"


def template(part, source=SOURCE):
    path = next(p for p in (source / "metadata").glob("*.avro") if part in p.name)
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


def fresh(name, with_data):
    root = DATA / name
    if root.exists():
        shutil.rmtree(root)
    (root / "metadata").mkdir(parents=True)
    if with_data:
        (root / "data").mkdir()
    return root


def write_manifest_list(
    root, name, current, manifests, list_schema, list_meta, list_entry
):
    """`manifests` is (file, content, sequence, schema, metadata, entries) per manifest."""
    listed = []
    for file, content, sequence, schema, meta, entries in manifests:
        length = write_avro(root / "metadata" / file, schema, meta, entries)
        added = [e for e in entries if e["status"] == ADDED]
        existing = [e for e in entries if e["status"] == EXISTING]
        row = copy.deepcopy(list_entry)
        row.update(
            manifest_path=f"{location(name)}/metadata/{file}",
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
    manifest_list = f"snap-{SNAPSHOT[current]}.avro"
    write_avro(root / "metadata" / manifest_list, list_schema, list_meta, listed)
    return f"{location(name)}/metadata/{manifest_list}"


def write_metadata(root, name, source, uuid, current, manifest_list):
    meta = json.loads((source / "metadata" / "v1.metadata.json").read_text())
    meta["location"] = location(name)
    meta["table-uuid"] = uuid
    meta["last-sequence-number"] = current
    meta["current-snapshot-id"] = SNAPSHOT[current]
    meta["refs"]["main"]["snapshot-id"] = SNAPSHOT[current]
    meta["snapshot-log"] = [
        {"snapshot-id": SNAPSHOT[current], "timestamp-ms": 1700000000000}
    ]
    meta["snapshots"] = [
        {
            "manifest-list": manifest_list,
            "schema-id": 0,
            "sequence-number": current,
            "snapshot-id": SNAPSHOT[current],
            "summary": {"added-data-files": "1", "operation": "append"},
            "timestamp-ms": 1700000000000,
        }
    ]
    (root / "metadata" / "v1.metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )
    (root / "metadata" / "version-hint.text").write_text("1")
    print(f"wrote {name}")


def position_delete_tables():
    root = fresh(NAME, with_data=True)
    data_schema = pq.read_schema(next((SOURCE / "data").glob("0*.parquet")))
    delete_schema = pq.read_schema(next((SOURCE / "data").glob("delete-*.parquet")))
    manifest_schema, data_meta, (data_entry,) = template("-m0")
    _, delete_meta, (delete_entry,) = template("-m1")
    list_schema, list_meta, (list_entry, _) = template("snap-")

    def entry(base, file, rows, status, sequence):
        e = copy.deepcopy(base)
        e["status"], e["snapshot_id"] = status, SNAPSHOT[sequence]
        e["sequence_number"] = e["file_sequence_number"] = sequence
        e["data_file"]["file_path"] = f"{location(NAME)}/data/{file}"
        e["data_file"]["record_count"] = rows
        e["data_file"]["file_size_in_bytes"] = (root / "data" / file).stat().st_size
        return e

    data_entries, deleted_paths, deleted_positions = [], [], []
    first = 1
    for file, sequence, fruits, positions in DATA_FILES:
        counts = list(range(first, first + len(fruits)))
        first += len(fruits)
        pq.write_table(
            pa.table({"fruit": fruits, "count": counts}, schema=data_schema),
            root / "data" / f"{file}.parquet",
        )
        status = ADDED if sequence == CURRENT else EXISTING
        data_entries.append(
            entry(data_entry, f"{file}.parquet", len(fruits), status, sequence)
        )
        deleted_paths += [f"{location(NAME)}/data/{file}.parquet"] * len(positions)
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

    def table(name, target, uuid, data):
        manifest_list = write_manifest_list(
            target,
            name,
            CURRENT,
            [
                ("data.avro", 0, CURRENT, manifest_schema, data_meta, data),
                (
                    "deletes.avro",
                    1,
                    DELETE_SEQUENCE,
                    manifest_schema,
                    delete_meta,
                    delete_entries,
                ),
            ],
            list_schema,
            list_meta,
            list_entry,
        )
        write_metadata(target, name, SOURCE, uuid, CURRENT, manifest_list)

    table(NAME, root, "5f0c2f0e-7a1d-4a65-9d0e-3b6f2a9c8e11", data_entries)
    # a.parquet once more, as it was before it was removed and added again.
    earlier = entry(data_entry, "a.parquet", len(DATA_FILES[0][2]), EXISTING, 1)
    table(
        TWICE,
        fresh(TWICE, with_data=False),
        "8d2b6a4c-1e3f-4b7a-9c5d-2f4e6a8b0c13",
        data_entries + [earlier],
    )


def deletion_vector_table():
    root = fresh(VECTOR, with_data=False)
    data_schema, data_meta, (data_entry,) = template("-m0", VECTOR_SOURCE)
    # A delete manifest's entries carry the vector's blob and the data file it names.
    delete_schema, delete_meta, (delete_entry,) = template("-m1", VECTOR_SOURCE)
    list_schema, list_meta, (list_entry, _) = template("snap-", VECTOR_SOURCE)
    # The data file moves to sequence 2; the vector stays at 1 and names the same path.
    data_entry["snapshot_id"] = SNAPSHOT[2]
    data_entry["sequence_number"] = data_entry["file_sequence_number"] = 2
    delete_entry["status"], delete_entry["snapshot_id"] = EXISTING, SNAPSHOT[1]
    manifest_list = write_manifest_list(
        root,
        VECTOR,
        2,
        [
            ("data.avro", 0, 2, data_schema, data_meta, [data_entry]),
            ("deletes.avro", 1, 1, delete_schema, delete_meta, [delete_entry]),
        ],
        list_schema,
        list_meta,
        list_entry,
    )
    write_metadata(
        root,
        VECTOR,
        VECTOR_SOURCE,
        "3c9e1f7a-5b2d-4e8f-a1c6-7d0b9e2f4a15",
        2,
        manifest_list,
    )


def main():
    position_delete_tables()
    deletion_vector_table()


if __name__ == "__main__":
    main()
