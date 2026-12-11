#!/usr/bin/env python3
"""Build the tables of the position-delete order and row-lineage test.

    python3 test/cpp/integration/data/generate_sequence_lineage_fixtures.py --out DIR

The test runs this once per process, into a scratch directory. Nothing it writes is committed.
With `--location URI` the metadata records the files under URI and not under DIR, for the
tables that are read from an object store DIR is copied to. The tables built on a committed
fixture or on a path that ends in another keep local paths, and are not for that.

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

  position_order_uri (V2)
      The files of position_order, each named as a `file:` URI by its manifest and by the
      delete. The names equal the paths, so the answer is the same 13 rows. A reader that keeps
      the paths without the scheme and looks the names up with it loses a.parquet, which is
      newer than the delete, and returns 11.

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

  position_partition (V2)
      Spec 0 partitions by identity(fruit); spec 1 does not partition. Three data files of five
      rows at data sequence 1, and two position-delete files committed at sequence 2:

        q.parquet  spec 0, fruit=q   count 1..5
        x.parquet  spec 0, fruit=x   count 6..10
        r.parquet  spec 1            count 11..15, added by snapshot 3 at its old sequence 1
        pos-delete.parquet    spec 0, fruit=q   names q row 0, x rows 1 and 3, r row 2
        plain-delete.parquet  spec 1            names r row 4

      A position delete applies within its partition, the same spec and the same partition
      tuple, so the first applies to q.parquet alone; a spec that does not partition is one
      partition, so the second applies to r.parquet. 13 rows. By sequence number alone
      x.parquet and r.parquet lose three more rows: 10.

  position_other_spec (V2)
      d.parquet (count 1..5) under a spec that partitions by fruit, and a delete of its rows 1
      and 3 stored under a spec that does not partition. The delete is of another spec, so it
      does not apply: 5 rows. DuckDB's reader applies such a delete across specs: 3 rows.

  position_suffix (V2)
      a.parquet (count 1..5) and a data file whose path ends in "/" plus the whole path of
      a.parquet (count 101..105), at data sequences 1 and 3, and a delete at sequence 2 that names
      rows 1 and 3 of a.parquet. The delete names a.parquet and not the other file, which a
      scan that matches the name to its files by path suffix cannot tell: 8 rows. The manifest
      records the range of `count` in each file, so `count > 100` reads the second alone: 5
      rows, not 3.

  position_dangling (V2)
      The second data file of position_suffix at data sequence 1, and a delete that names rows
      1 and 3 of a.parquet and row 0 of that file. a.parquet is no data file of this table, as
      after a rewrite that left its delete behind, so only the last applies: 4 rows. A scan
      that matches the name by path suffix returns 2.

  vector_suffix (V3)
      The data file and deletion vector of iceberg_v3_deletion_vector, and a second data file
      (count 101..105) whose path ends in "/" plus the first's. The vector names the first:
      8 rows, and 5 for `count > 100`.

  vector_dangling (V3)
      The second data file of vector_suffix and its deletion vector, which names a file that
      is no data file of this table: 5 rows, not 3.

  vector_suffix_uri (V3)
      The files of vector_suffix named as `file:` URIs, the first by its absolute path. The
      second name then holds "//", which the path a `file:` URI names does not: neither path
      ends in the other. The vector's entry holds the size of its Puffin file, so the vector is
      read when the scan runs and not while it is planned. 8 rows, and 5 for `count > 100`.

  position_spelled, vector_spelled (V2, V3)
      One data file of five rows and a delete of its rows 1 and 3 that names it with "file://"
      before the path the manifest writes. A name is a data file's when the two are equal, as
      the specification says and as DuckDB compares them, so the delete names no data file: 5
      rows. A reader that compares the two without the scheme returns 3.

  vector_partition, vector_partition_same (V3)
      The data file and deletion vector of iceberg_v3_deletion_vector under a spec that
      partitions by bucket[4](count). In the first the vector is stored under another partition
      than the data file and does not apply: 5 rows. In the second it shares the partition: 3.
      The data file's first row id is 100, so the rows the vector leaves read `_row_id` 100,
      102 and 104: a row id counts the rows of the file, not the ones a delete leaves.

  partition_zero, partition_zeros (V2)
      The table has a column `weight double` and is partitioned by identity(weight). One data
      file of five rows of weight 0.0 and a delete of its row 1. Partition values compare by
      their bits: stored under 0.0 the delete applies, 4 rows; stored under -0.0 it is of
      another partition, 5 rows. A reader that compares the values returns 4.

  partition_types, partition_float, partition_decimal (V2)
      The same with a column that was promoted after the data file and its manifest were
      written and before the delete manifest was: `weight` 7 from int to long, 1.5 from float
      to double, 7.50 from decimal(9, 2) to decimal(12, 2). Tuples of one spec then hold the
      value in two types. The two are one value: 4 rows. The last table's data file is one
      the scan does not read, its decimal column having been promoted.

  partition_decimal_rewritten (V2)
      The decimal table once d.parquet was written again after the promotion, at data sequence
      3: it stores decimal(12, 2), as its manifest does. The delete of its row 1 is still
      listed, under the decimal(9, 2) its manifest wrote before the promotion. It is of the
      file's partition and older than the file: 5 rows.

  partition_names (V2)
      The same with a second data manifest of the spec, holding e.parquet, whose tuple names
      its field `mass`: the tuples of one spec name different fields and are not compared.

  position_pattern (V2)
      q.parquet (count 1..5) under fruit=q and a delete of its rows 1 and 3 stored under
      fruit=q, in manifests named m[1].avro and d[1].avro: 3 rows. As patterns the names match
      m1.avro and d1.avro, which no manifest list names and which store the same two files
      under fruit=x and fruit=y. Read from either, the delete is of another partition: 5 rows.

  missing_pattern (V2)
      The table is partitioned by identity(count) and f.parquet holds `fruit` alone, so its
      three rows read `count` 42, the partition value its manifest m[1].avro stores. As a
      pattern that name matches m1.avro, which lists the file under a spec that does not
      partition: read from it, the file has no partition value and `count` reads NULL.

  partition_day, partition_day_mixed (V2)
      The table has a column `sold date` and is partitioned by day(sold), a value a manifest
      writes as a date or as an int of days since 1970-01-01. d.parquet (count 1..5) is of day
      19723 and e.parquet (count 6..10) of day 19724. The deletes are stored under day 19723
      and name rows 1 and 3 of d.parquet and row 2 of e.parquet, so they apply to d.parquet
      alone: 8 rows, and 7 when every day compares equal. In the first table the data manifest
      writes dates and the delete manifest ints. In the second each data file has a manifest of
      its own and so has each of the two deletes, one writing dates and the other ints: DuckDB
      reads neither pair in one query.

  equality_day (V2)
      The data files of partition_day and an equality delete of (d, 2), (d, 4) and (e, 8),
      stored under day 19723: its manifest writes the day as an int and the data manifest as
      a date. It applies to d.parquet alone: 8 rows, and 7 when every day compares equal.

  equality_suffix (V2)
      The data file and equality delete of iceberg_v2_equality_delete, and a second data file
      (count 101..105) whose path ends in "/" plus the first's: 8 rows, 5 for `count > 100`.

  equality_pattern (V2)
      q.parquet (count 1..5) under fruit=q and an equality delete of counts 2 and 4 stored
      under fruit=q, in manifests named m[1].avro and e[1].avro: 3 rows. As patterns the names
      match m1.avro and e1.avro, which no manifest list names and which store the same two
      files under fruit=x and fruit=y, each under a spec of its own in its header. With the
      entries or the header of either, the delete is of another partition: 5 rows.

  partition_v1_manifest (V2)
      The same with tuples that compare, and a data manifest as format version 1 writes it:
      its header names no `partition-spec-id`, which the manifest list supplies, and its
      entries have no `content` and no sequence numbers. A second data manifest of the spec,
      as format version 2 writes it, holds e.parquet (count 6..10) under weight 8, whose row 2
      the delete names too: 9 rows, as a read that tells the two manifests apart returns.

Hand-forged from the Avro schemas of iceberg_v2_delete and iceberg_v3_deletion_vector, with the
row-lineage fields laid out as DuckDB 2.0.1 writes them through a REST catalog: `next-row-id`
in the table metadata, `first-row-id` and `added-rows` in the snapshot, and `first_row_id` in
the manifest list. pyiceberg cannot write delete files and applies position deletes by path,
so it is no oracle for these tables; DuckDB's Iceberg reader is, and the test compares
against it.
"""

import argparse
import copy
import decimal
import json
import pathlib
import shutil
import struct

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


# (DIR, URI) when the metadata records the files written under DIR as being under URI.
LOCATION = None


def recorded(path):
    """The path the metadata records for the file or directory written at `path`."""
    if LOCATION is None:
        return str(path)
    directory, uri = LOCATION
    return f"{uri}/{pathlib.Path(path).relative_to(directory).as_posix()}"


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
        file_path=recorded(path),
        record_count=pq.ParquetFile(path).metadata.num_rows,
        file_size_in_bytes=path.stat().st_size,
        split_offsets=None,
    )
    return result


def partitioned(schema, fields):
    """`schema` of a manifest with `fields` as those of an entry's partition tuple."""
    schema = copy.deepcopy(schema)
    data = next(f for f in schema["fields"] if f["name"] == "data_file")["type"]
    next(f for f in data["fields"] if f["name"] == "partition")["type"][
        "fields"
    ] = fields
    return schema


def under_spec(metadata, spec_id, fields):
    """`metadata` of a manifest whose entries are stored under partition spec `spec_id`."""
    return dict(
        metadata,
        **{"partition-spec-id": str(spec_id), "partition-spec": json.dumps(fields)},
    )


def write_table(
    root, source, uuid, sequence, manifests, first_row_ids=False, specs=None, columns=()
):
    """Write the manifests, manifest list and metadata of the table at `root`.

    `manifests` is (file, content, sequence, schema, metadata, entries, first row id) per
    manifest; the last is the one the current snapshot added. `source` supplies the manifest
    list's schema and the table metadata. `specs` are the table's partition specs when it has
    more than the one that does not partition, and `columns` the columns it has beyond the
    source's.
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
            manifest_path=recorded(path),
            manifest_length=write_avro(path, schema, metadata, entries),
            content=content,
            sequence_number=at,
            min_sequence_number=min(e.get("sequence_number", at) for e in entries),
            added_snapshot_id=snapshot(at),
            added_files_count=len(added),
            existing_files_count=len(existing),
            added_rows_count=sum(e["data_file"]["record_count"] for e in added),
            existing_rows_count=sum(e["data_file"]["record_count"] for e in existing),
            partition_spec_id=int(metadata.get("partition-spec-id", 0)),
        )
        if json.loads(metadata["partition-spec"]):
            # No field summaries: a reader then prunes no manifest by partition.
            row["partitions"] = None
        if first_row_ids:
            row["first_row_id"] = first_row_id
        listed.append(row)
    manifest_list = root / "metadata" / f"snap-{snapshot(sequence)}.avro"
    write_avro(manifest_list, list_schema, list_meta, listed)

    meta = json.loads((source / "metadata" / "v1.metadata.json").read_text())
    meta["location"] = recorded(root)
    meta["table-uuid"] = uuid
    meta["last-sequence-number"] = sequence
    meta["current-snapshot-id"] = snapshot(sequence)
    meta["refs"]["main"]["snapshot-id"] = snapshot(sequence)
    meta["snapshot-log"] = [
        {"snapshot-id": snapshot(sequence), "timestamp-ms": 1700000000000}
    ]
    current = {
        "manifest-list": recorded(manifest_list),
        "schema-id": 0,
        "sequence-number": sequence,
        "snapshot-id": snapshot(sequence),
        "summary": {"added-data-files": "1", "operation": "append"},
        "timestamp-ms": 1700000000000,
    }
    meta["schemas"][0]["fields"] += columns
    meta["last-column-id"] += len(columns)
    if specs:
        meta["partition-specs"] = specs
        meta["default-spec-id"] = specs[-1]["spec-id"]
        meta["last-partition-id"] = 1000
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
        deleted_paths += [recorded(path)] * len(positions)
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
    # position_order_uri
    uris = copy.deepcopy(data)
    for listed, (name, *_) in zip(uris, files):
        listed["data_file"]["file_path"] = f"file://{root / 'data' / name}.parquet"
    named = root / "data" / "pos-delete-uri.parquet"
    pq.write_table(
        pa.table(
            {
                "file_path": [
                    f"file://{root / 'data' / name}.parquet"
                    for name, _, _, positions in files
                    for _ in positions
                ],
                "pos": deleted_positions,
            },
            schema=delete_schema,
        ),
        named,
    )
    write_table(
        out / "position_order_uri",
        V2,
        "7a3c9e1b-5f2d-4b68-9e0a-4c6e8a2d0f51",
        3,
        [
            ("data.avro", 0, 3, schema, data_meta, uris, None),
            (
                "deletes.avro",
                1,
                2,
                schema,
                delete_meta,
                [entry(delete_entry, named, 2, EXISTING)],
                None,
            ),
        ],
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


def vector_spelled_table(out):
    data_schema, data_meta, (data_entry,) = template(V3, "-m0")
    delete_schema, delete_meta, (delete_entry,) = template(V3, "-m1")
    # The fixture's vector, naming the fixture's data file with a scheme its manifest omits.
    delete_entry["data_file"]["referenced_data_file"] = (
        "file://" + data_entry["data_file"]["file_path"]
    )
    write_table(
        out / "vector_spelled",
        V3,
        "5d1f7b3c-9e4a-4f62-8c0d-6a2e4c8b0f47",
        1,
        [
            ("data.avro", 0, 1, data_schema, data_meta, [data_entry], None),
            ("deletes.avro", 1, 1, delete_schema, delete_meta, [delete_entry], None),
        ],
    )


def position_scope_tables(out):
    schema, data_meta, (data_entry,) = template(V2, "-m0")
    _, delete_meta, (delete_entry,) = template(V2, "-m1")
    data_schema = pq.read_schema(next((V2 / "data").glob("0*.parquet")))
    delete_schema = pq.read_schema(next((V2 / "data").glob("delete-*.parquet")))

    def data_file(path, fruit, counts, third=None):
        """`third` is (name, Arrow type, value) of a column beyond the source's two."""
        path.parent.mkdir(parents=True, exist_ok=True)
        columns, fields = {"fruit": [fruit] * len(counts), "count": counts}, []
        if third:
            name, kind, value = third
            columns[name] = [value] * len(counts)
            fields = [pa.field(name, kind, metadata={"PARQUET:field_id": "3"})]
        pq.write_table(
            pa.table(columns, schema=pa.schema([*data_schema, *fields])), path
        )
        return path

    def column(name, kind):
        return {"id": 3, "name": name, "required": False, "type": kind}

    def of_table(base, added, fields):
        """`base` as the header of a manifest of spec 0 of a table with the column `added`."""
        columns = json.loads(base["schema"])
        columns["fields"].append(added)
        return under_spec(dict(base, schema=json.dumps(columns)), 0, fields)

    def delete_file(path, rows):
        pq.write_table(
            pa.table(
                {
                    "file_path": [recorded(name) for name, _ in rows],
                    "pos": [pos for _, pos in rows],
                },
                schema=delete_schema,
            ),
            path,
        )
        return path

    def stored(base, path, sequence, partition, status=EXISTING):
        result = entry(base, path, sequence, status)
        result["data_file"]["partition"] = partition
        return result

    def field(name, kind):
        return {"name": name, "type": ["null", kind], "default": None, "field-id": 1000}

    def spec(name, transform, source):
        return [
            {
                "name": name,
                "transform": transform,
                "source-id": source,
                "field-id": 1000,
            }
        ]

    # position_partition
    root = out / "position_partition"
    by_fruit = spec("fruit", "identity", 1)
    fruits = partitioned(schema, [field("fruit", "string")])
    q = data_file(root / "data" / "q.parquet", "q", [1, 2, 3, 4, 5])
    x = data_file(root / "data" / "x.parquet", "x", [6, 7, 8, 9, 10])
    r = data_file(root / "data" / "r.parquet", "r", [11, 12, 13, 14, 15])
    scoped = delete_file(
        root / "data" / "pos-delete.parquet", [(q, 0), (x, 1), (x, 3), (r, 2)]
    )
    plain = delete_file(root / "data" / "plain-delete.parquet", [(r, 4)])
    # r.parquet was added by snapshot 3 with the data sequence number it had before.
    again = stored(data_entry, r, 3, {}, ADDED)
    again["sequence_number"] = 1
    write_table(
        root,
        V2,
        "2a6f9d1c-8b3e-4f70-b5a2-1c7e9d3f5b17",
        3,
        [
            (
                "data.avro",
                0,
                1,
                fruits,
                under_spec(data_meta, 0, by_fruit),
                [
                    stored(data_entry, q, 1, {"fruit": "q"}),
                    stored(data_entry, x, 1, {"fruit": "x"}),
                ],
                None,
            ),
            (
                "deletes.avro",
                1,
                2,
                fruits,
                under_spec(delete_meta, 0, by_fruit),
                [stored(delete_entry, scoped, 2, {"fruit": "q"})],
                None,
            ),
            (
                "plain-deletes.avro",
                1,
                2,
                schema,
                under_spec(delete_meta, 1, []),
                [stored(delete_entry, plain, 2, {})],
                None,
            ),
            (
                "again.avro",
                0,
                3,
                schema,
                under_spec(data_meta, 1, []),
                [again],
                None,
            ),
        ],
        specs=[{"spec-id": 0, "fields": by_fruit}, {"spec-id": 1, "fields": []}],
    )

    # position_other_spec
    root = out / "position_other_spec"
    d = data_file(root / "data" / "d.parquet", "d", [1, 2, 3, 4, 5])
    other = delete_file(root / "data" / "pos-delete.parquet", [(d, 1), (d, 3)])
    write_table(
        root,
        V2,
        "0c4e8a2f-6b1d-4f93-a7c5-9e1b3d5f7a08",
        2,
        [
            (
                "data.avro",
                0,
                1,
                fruits,
                under_spec(data_meta, 1, by_fruit),
                [stored(data_entry, d, 1, {"fruit": "d"})],
                None,
            ),
            (
                "deletes.avro",
                1,
                2,
                schema,
                under_spec(delete_meta, 0, []),
                [stored(delete_entry, other, 2, {}, ADDED)],
                None,
            ),
        ],
        specs=[{"spec-id": 0, "fields": []}, {"spec-id": 1, "fields": by_fruit}],
    )

    # position_suffix
    root = out / "position_suffix"
    a = data_file(root / "data" / "a.parquet", "a", [1, 2, 3, 4, 5])
    # `a` is absolute, so this name holds "//": the file is one directory level below.
    longer = f"{root}/nested/{a}"
    b = data_file(pathlib.Path(longer), "b", [101, 102, 103, 104, 105])
    entries = []
    for path, name, low, high, sequence in (
        (a, str(a), 1, 5, 1),
        (b, longer, 101, 105, 3),
    ):
        listed = entry(data_entry, path, sequence, EXISTING)
        listed["data_file"].update(
            file_path=name,
            lower_bounds=[{"key": 2, "value": struct.pack("<q", low)}],
            upper_bounds=[{"key": 2, "value": struct.pack("<q", high)}],
        )
        entries.append(listed)
    deletes = [
        entry(
            delete_entry,
            delete_file(root / "data" / "pos-delete.parquet", [(a, 1), (a, 3)]),
            2,
        )
    ]
    write_table(
        root,
        V2,
        "7c1e5a9d-3f2b-4d86-a0c4-5e8b1d3f7a29",
        3,
        [
            ("data.avro", 0, 3, schema, data_meta, entries, None),
            ("deletes.avro", 1, 2, schema, delete_meta, deletes, None),
        ],
    )
    # The second file alone, older than the delete: a.parquet is no data file of this table.
    alone = copy.deepcopy(entries[1])
    alone["sequence_number"] = alone["file_sequence_number"] = 1
    left_behind = delete_file(
        root / "data" / "left-behind.parquet", [(a, 1), (a, 3), (longer, 0)]
    )
    write_table(
        out / "position_dangling",
        V2,
        "4e8a2c6f-0b3d-4a71-9c5e-7f1b3d5a9c42",
        2,
        [
            ("data.avro", 0, 1, schema, data_meta, [alone], None),
            (
                "deletes.avro",
                1,
                2,
                schema,
                delete_meta,
                [entry(delete_entry, left_behind, 2)],
                None,
            ),
        ],
    )

    # position_spelled
    spelled = out / "position_spelled"
    e = data_file(spelled / "data" / "e.parquet", "e", [1, 2, 3, 4, 5])
    named = spelled / "data" / "pos-delete.parquet"
    pq.write_table(
        pa.table(
            {"file_path": [f"file://{e}"] * 2, "pos": [1, 3]}, schema=delete_schema
        ),
        named,
    )
    write_table(
        spelled,
        V2,
        "3b9d1f5a-7c2e-4d84-a6f0-2e4c8a0b6d39",
        2,
        [
            (
                "data.avro",
                0,
                1,
                schema,
                data_meta,
                [entry(data_entry, e, 1, EXISTING)],
                None,
            ),
            (
                "deletes.avro",
                1,
                2,
                schema,
                delete_meta,
                [entry(delete_entry, named, 2)],
                None,
            ),
        ],
    )

    # One file and a delete of its row 1 under a partition, in manifests that write it apart.
    # The table is partitioned by its column `weight`, of type `kind`, which was `data_kind`
    # when the data files and their manifests were written.
    def digits(precision, size):
        name = f"decimal_{precision}_2"
        avro = dict(type="fixed", name=name, size=size, logicalType="decimal")
        return (pa.decimal128(precision, 2), dict(avro, precision=precision, scale=2))

    # Of a type by its name: the Arrow type of a column and the Avro type of a partition value.
    kinds = {
        "int": (pa.int32(), "int"),
        "long": (pa.int64(), "long"),
        "float": (pa.float32(), "float"),
        "double": (pa.float64(), "double"),
        "decimal(9, 2)": digits(9, 4),
        "decimal(12, 2)": digits(12, 6),
    }

    def weighed(
        name,
        uuid,
        kind,
        value,
        data_kind=None,
        v1_data=False,
        under=None,
        renamed=False,
        delete_kind=None,
    ):
        root = out / name
        was = data_kind or kind
        # `delete_kind` is the type the column had when the delete manifest was written, where
        # that was before d.parquet was written again, at data sequence 3.
        at, deleted_as = (3, delete_kind) if delete_kind else (1, kind)
        by_weight = spec("weight", "identity", 3)

        def of_weight(file, fruit, counts, weight):
            third = ("weight", kinds[was][0], weight)
            return data_file(root / "data" / file, fruit, counts, third)

        file = of_weight("d.parquet", "d", [1, 2, 3, 4, 5], value)
        named = [(file, 1)]
        if v1_data or renamed:
            other = of_weight("e.parquet", "e", [6, 7, 8, 9, 10], value + 1)
            named.append((other, 2))
        deleted = delete_file(root / "data" / "pos-delete.parquet", named)
        tuples = partitioned(schema, [field("weight", kinds[was][1])])
        data_header = of_table(data_meta, column("weight", was), by_weight)
        data_schema, data = tuples, [stored(data_entry, file, at, {"weight": value})]
        more = []
        if v1_data:
            for key in ("partition-spec-id", "format-version", "content"):
                del data_header[key]
            data_schema = copy.deepcopy(tuples)
            data_schema["fields"] = [
                f
                for f in data_schema["fields"]
                if f["name"] not in ("sequence_number", "file_sequence_number")
            ]
            entry_file = next(
                f for f in data_schema["fields"] if f["name"] == "data_file"
            )
            entry_file["type"]["fields"] = [
                f for f in entry_file["type"]["fields"] if f["name"] != "content"
            ]
            for e in data:
                del (
                    e["sequence_number"],
                    e["file_sequence_number"],
                    e["data_file"]["content"],
                )
        if v1_data or renamed:
            field_name = "mass" if renamed else "weight"
            more = [
                (
                    "more.avro",
                    0,
                    1,
                    partitioned(schema, [field(field_name, kinds[was][1])]),
                    of_table(data_meta, column("weight", was), by_weight),
                    [stored(data_entry, other, 1, {field_name: value + 1})],
                    None,
                )
            ]
        write_table(
            root,
            V2,
            uuid,
            max(at, 2),
            [
                ("data.avro", 0, at, data_schema, data_header, data, None),
                *more,
                (
                    "deletes.avro",
                    1,
                    2,
                    partitioned(schema, [field("weight", kinds[deleted_as][1])]),
                    of_table(delete_meta, column("weight", deleted_as), by_weight),
                    [
                        stored(
                            delete_entry,
                            deleted,
                            2,
                            {"weight": value if under is None else under},
                            ADDED,
                        )
                    ],
                    None,
                ),
            ],
            specs=[{"spec-id": 0, "fields": by_weight}],
            columns=[column("weight", kind)],
        )

    weighed("partition_zero", "9e3b7d5f-1a4c-4e62-8d0b-6f2a4c8e0b31", "double", 0.0)
    weighed(
        "partition_zeros",
        "2d6f0a4c-8e1b-4d73-b9a5-1c3e5f7a9b20",
        "double",
        0.0,
        under=-0.0,
    )
    weighed("partition_types", "1f5a9c3e-7b2d-4c84-9e6f-8a0d2b4c6e53", "long", 7, "int")
    weighed(
        "partition_float",
        "7a1c5e9b-3d6f-4a20-b8e4-0c2a4e6b8d13",
        "double",
        1.5,
        "float",
    )
    weighed(
        "partition_decimal",
        "c4e8a2d6-0f3b-4c59-9a7e-5b1d3f7a9c24",
        "decimal(12, 2)",
        decimal.Decimal("7.50"),
        "decimal(9, 2)",
    )
    weighed(
        "partition_decimal_rewritten",
        "8d2f6a0c-4e1b-4c37-b5a9-3f7d1b5e9c68",
        "decimal(12, 2)",
        decimal.Decimal("7.50"),
        delete_kind="decimal(9, 2)",
    )
    weighed(
        "partition_names",
        "4c8e2a6f-0b3d-4e17-9a5c-7f1b3d5e9a02",
        "long",
        7,
        renamed=True,
    )
    weighed(
        "partition_v1_manifest",
        "6b0d4f8a-2c5e-4b95-a7c1-3e5f7a9b1d64",
        "long",
        7,
        v1_data=True,
    )

    # position_pattern
    root = out / "position_pattern"
    q = data_file(root / "data" / "q.parquet", "q", [1, 2, 3, 4, 5])
    named = delete_file(root / "data" / "pos-delete.parquet", [(q, 1), (q, 3)])
    manifests, unlisted = [], []
    for content, letter, header, base, path in (
        (0, "m", data_meta, data_entry, q),
        (1, "d", delete_meta, delete_entry, named),
    ):
        header = under_spec(header, 0, by_fruit)
        entries = [stored(base, path, content + 1, {"fruit": "q"})]
        manifests.append(
            (f"{letter}[1].avro", content, content + 1, fruits, header, entries, None)
        )
        # As a pattern that name matches this one, which stores the file elsewhere.
        elsewhere = [stored(base, path, content + 1, {"fruit": "xy"[content]})]
        unlisted.append((f"{letter}1.avro", header, elsewhere))
    by_fruit_alone = [{"spec-id": 0, "fields": by_fruit}]
    uuid = "b3e7a1c5-9d2f-4b68-8c0e-6a4d2f8b0e71"
    write_table(root, V2, uuid, 2, manifests, specs=by_fruit_alone)
    for file, header, entries in unlisted:
        write_avro(root / "metadata" / file, fruits, header, entries)

    # missing_pattern
    root = out / "missing_pattern"
    f = root / "data" / "f.parquet"
    f.parent.mkdir(parents=True, exist_ok=True)
    fruit_alone = pa.schema([data_schema.field("fruit")])
    pq.write_table(
        pa.table({"fruit": ["apple", "banana", "cherry"]}, schema=fruit_alone), f
    )
    by_count = spec("count", "identity", 2)
    header = under_spec(data_meta, 0, by_count)
    counts = partitioned(schema, [field("count", "long")])
    entries = [stored(data_entry, f, 1, {"count": 42})]
    manifests = [("m[1].avro", 0, 1, counts, header, entries, None)]
    uuid = "e6a0c4f8-2b5d-4e71-8c3a-9f1b5d7e3a46"
    write_table(
        root, V2, uuid, 1, manifests, specs=[{"spec-id": 0, "fields": by_count}]
    )
    # As a pattern that name matches this one, of a spec that does not partition.
    header = under_spec(data_meta, 1, [])
    write_avro(
        root / "metadata" / "m1.avro", schema, header, [stored(data_entry, f, 1, {})]
    )

    # partition_day, partition_day_mixed
    sold = column("sold", "date")
    by_day = spec("sold_day", "day", 3)
    as_date = {"type": "int", "logicalType": "date"}

    def sold_on(path, fruit, counts, day):
        data_file(path, fruit, counts, ("sold", pa.date32(), day))
        return stored(data_entry, path, 1, {"sold_day": day})

    def day_manifest(file, kind, *entries):
        # A manifest of deletes has content 1, whatever its entries delete by.
        content = min(entries[0]["data_file"]["content"], 1)
        header = of_table(delete_meta if content else data_meta, sold, by_day)
        tuples = partitioned(schema, [field("sold_day", kind)])
        return (file, content, content + 1, tuples, header, list(entries), None)

    for name, uuid, mixed in (
        ("partition_day", "5d9f3b7a-1c6e-4a82-b0d4-8f2a6c0e4b15", False),
        ("partition_day_mixed", "8f2b6d0a-4e9c-4f37-a1b5-3d7e9c1a5f48", True),
    ):
        data = out / name / "data"
        d, e = data / "d.parquet", data / "e.parquet"
        of_19723 = sold_on(d, "d", [1, 2, 3, 4, 5], 19723)
        of_19724 = sold_on(e, "e", [6, 7, 8, 9, 10], 19724)

        def deleted(file, rows):
            path = delete_file(data / file, rows)
            return stored(delete_entry, path, 2, {"sold_day": 19723}, ADDED)

        first = deleted("pos-delete.parquet", [(d, 1)])
        rest = deleted("more-deletes.parquet", [(d, 3), (e, 2)])
        if mixed:
            manifests = [
                day_manifest("data.avro", as_date, of_19723),
                day_manifest("more.avro", "int", of_19724),
                day_manifest("deletes.avro", as_date, first),
                day_manifest("more-deletes.avro", "int", rest),
            ]
        else:
            manifests = [
                day_manifest("data.avro", as_date, of_19723, of_19724),
                day_manifest("deletes.avro", "int", first, rest),
            ]
        by_day_alone = [{"spec-id": 0, "fields": by_day}]
        write_table(
            out / name, V2, uuid, 2, manifests, specs=by_day_alone, columns=[sold]
        )

    # equality_day
    data = out / "equality_day" / "data"
    d, e = data / "d.parquet", data / "e.parquet"
    of_19723 = sold_on(d, "d", [1, 2, 3, 4, 5], 19723)
    of_19724 = sold_on(e, "e", [6, 7, 8, 9, 10], 19724)
    keys = data / "eq-delete.parquet"
    pq.write_table(
        pa.table({"fruit": ["d", "d", "e"], "count": [2, 4, 8]}, schema=data_schema),
        keys,
    )
    by_key = stored(delete_entry, keys, 2, {"sold_day": 19723}, ADDED)
    # The source's bounds are those of a position delete.
    by_key["data_file"].update(
        content=2, equality_ids=[1, 2], lower_bounds=None, upper_bounds=None
    )
    write_table(
        out / "equality_day",
        V2,
        "6c0e4a8d-2f5b-4d91-b7c3-1e5a9d3f7b26",
        2,
        [
            day_manifest("data.avro", as_date, of_19723, of_19724),
            day_manifest("deletes.avro", "int", by_key),
        ],
        specs=[{"spec-id": 0, "fields": by_day}],
        columns=[sold],
    )


def vector_partition_tables(out):
    data_schema, data_meta, (data_entry,) = template(V3, "-m0")
    delete_schema, delete_meta, (delete_entry,) = template(V3, "-m1")
    by_bucket = [
        {"name": "bucket", "transform": "bucket[4]", "source-id": 2, "field-id": 1000}
    ]
    bucket = [
        {"name": "bucket", "type": ["null", "int"], "default": None, "field-id": 1000}
    ]
    data_entry["data_file"]["partition"] = {"bucket": 1}
    for name, uuid, stored_under in (
        ("vector_partition", "8a2c6e0b-4d7f-4b19-9c3a-5e7b9d1f3a75", 2),
        ("vector_partition_same", "3e7b1d5f-9a2c-4c60-8e4b-7d9f1b3c5e86", 1),
    ):
        vector = copy.deepcopy(delete_entry)
        vector["data_file"]["partition"] = {"bucket": stored_under}
        write_table(
            out / name,
            V3,
            uuid,
            1,
            [
                (
                    "deletes.avro",
                    1,
                    1,
                    partitioned(delete_schema, bucket),
                    under_spec(delete_meta, 0, by_bucket),
                    [vector],
                    None,
                ),
                # The data manifest last: write_table() takes the table's row ids from it.
                (
                    "data.avro",
                    0,
                    1,
                    partitioned(data_schema, bucket),
                    under_spec(data_meta, 0, by_bucket),
                    [data_entry],
                    100,
                ),
            ],
            first_row_ids=True,
            specs=[{"spec-id": 0, "fields": by_bucket}],
        )


def vector_suffix_table(out):
    root = out / "vector_suffix"
    data_schema, data_meta, (data_entry,) = template(V3, "-m0")
    delete_schema, delete_meta, (delete_entry,) = template(V3, "-m1")
    # The first data file is the fixture's, named relative to the repository root.
    first = data_entry["data_file"]["file_path"]
    longer = pathlib.Path(f"{root}/nested/{first}")
    longer.parent.mkdir(parents=True)
    source = next((V3 / "data").glob("*.parquet"))
    pq.write_table(
        pa.table(
            {"fruit": ["b"] * 5, "count": [101, 102, 103, 104, 105]},
            schema=pq.read_schema(source),
        ),
        longer,
    )
    second = copy.deepcopy(data_entry)
    second["data_file"].update(
        file_path=str(longer),
        file_size_in_bytes=longer.stat().st_size,
        split_offsets=None,
    )
    for listed, low, high in ((data_entry, 1, 5), (second, 101, 105)):
        listed["data_file"].update(
            lower_bounds=[{"key": 2, "value": struct.pack("<q", low)}],
            upper_bounds=[{"key": 2, "value": struct.pack("<q", high)}],
        )
    write_table(
        root,
        V3,
        "9d4f8b2e-6a1c-4e37-b5d9-0c2e4a6f8b08",
        1,
        [
            ("data.avro", 0, 1, data_schema, data_meta, [data_entry, second], None),
            ("deletes.avro", 1, 1, delete_schema, delete_meta, [delete_entry], None),
        ],
    )
    # The second file alone: the vector names a file that is no data file of this table.
    write_table(
        out / "vector_dangling",
        V3,
        "5a9c3e7b-1d4f-4c82-b6e0-8f2a4c6e0b53",
        1,
        [
            ("data.avro", 0, 1, data_schema, data_meta, [second], None),
            ("deletes.avro", 1, 1, delete_schema, delete_meta, [delete_entry], None),
        ],
    )

    # vector_suffix_uri
    root = out / "vector_suffix_uri"
    first = root / "data" / "a.parquet"
    # `first` is absolute, so the name of this file holds "//".
    nested = pathlib.Path(f"{root}/nested/{first}")
    for copied, path in ((source, first), (longer, nested)):
        path.parent.mkdir(parents=True)
        shutil.copyfile(copied, path)
    data_entry, second, delete_entry = (
        copy.deepcopy(listed) for listed in (data_entry, second, delete_entry)
    )
    data_entry["data_file"]["file_path"] = f"file://{first}"
    second["data_file"]["file_path"] = f"file://{root}/nested/{first}"
    # The fixture's blob under a footer that names the first file as this table does.
    puffin = next((V3 / "data").glob("*.puffin")).read_bytes()
    size = struct.unpack("<i", puffin[-12:-8])[0]
    footer = json.loads(puffin[-12 - size : -12])
    footer["blobs"][0]["properties"]["referenced-data-file"] = f"file://{first}"
    footer = json.dumps(footer).encode()
    vector = root / "data" / "dv.puffin"
    vector.write_bytes(
        puffin[: -12 - size] + footer + struct.pack("<i", len(footer)) + puffin[-8:]
    )
    delete_entry["data_file"].update(
        file_path=str(vector),
        file_size_in_bytes=vector.stat().st_size,
        referenced_data_file=f"file://{first}",
    )
    write_table(
        root,
        V3,
        "1f7c3a9e-5d2b-4c86-b0e4-9a3c5e7d1f28",
        1,
        [
            ("data.avro", 0, 1, data_schema, data_meta, [data_entry, second], None),
            ("deletes.avro", 1, 1, delete_schema, delete_meta, [delete_entry], None),
        ],
    )


def equality_suffix_table(out):
    root = out / "equality_suffix"
    equality = DATA / "iceberg_v2_equality_delete"
    data_schema, data_meta, (data_entry,) = template(equality, "-m0")
    delete_schema, delete_meta, (delete_entry,) = template(equality, "-m1")
    first = data_entry["data_file"]["file_path"]
    longer = pathlib.Path(f"{root}/nested/{first}")
    longer.parent.mkdir(parents=True)
    source = equality / "data" / pathlib.Path(first).name
    pq.write_table(
        pa.table(
            {"fruit": ["b"] * 5, "count": [101, 102, 103, 104, 105]},
            schema=pq.read_schema(source),
        ),
        longer,
    )
    second = copy.deepcopy(data_entry)
    second["data_file"].update(
        file_path=str(longer),
        file_size_in_bytes=longer.stat().st_size,
        split_offsets=None,
    )
    for listed, low, high in ((data_entry, 1, 5), (second, 101, 105)):
        listed["data_file"].update(
            lower_bounds=[{"key": 2, "value": struct.pack("<q", low)}],
            upper_bounds=[{"key": 2, "value": struct.pack("<q", high)}],
        )
    write_table(
        root,
        equality,
        "7e1b5d9f-3a6c-4f08-8b2d-4a6c8e0f2b64",
        2,
        [
            ("data.avro", 0, 1, data_schema, data_meta, [data_entry, second], None),
            ("deletes.avro", 1, 2, delete_schema, delete_meta, [delete_entry], None),
        ],
    )


def equality_pattern_table(out):
    root = out / "equality_pattern"
    equality = DATA / "iceberg_v2_equality_delete"
    data_schema, data_meta, (data_entry,) = template(equality, "-m0")
    delete_schema, delete_meta, (delete_entry,) = template(equality, "-m1")
    q = root / "data" / "q.parquet"
    keys = root / "data" / "eq-delete.parquet"
    q.parent.mkdir(parents=True)
    for path, source, counts in (
        (q, "0*.parquet", [1, 2, 3, 4, 5]),
        (keys, "delete-eq-*.parquet", [2, 4]),
    ):
        like = pq.read_schema(next((equality / "data").glob(source)))
        pq.write_table(
            pa.table({"fruit": ["q"] * len(counts), "count": counts}, schema=like), path
        )
    by_fruit = [
        {"name": "fruit", "transform": "identity", "source-id": 1, "field-id": 1000}
    ]
    fruit = [
        {"name": "fruit", "type": ["null", "string"], "default": None, "field-id": 1000}
    ]

    def stored(base, path, sequence, under):
        result = entry(base, path, sequence)
        # The source's bounds are those of its own files.
        result["data_file"].update(
            partition={"fruit": under}, lower_bounds=None, upper_bounds=None
        )
        return result

    manifests, unlisted = [], []
    for content, letter, schema, header, base, path in (
        (0, "m", data_schema, data_meta, data_entry, q),
        (1, "e", delete_schema, delete_meta, delete_entry, keys),
    ):
        schema, listed = partitioned(schema, fruit), under_spec(header, 0, by_fruit)
        entries = [stored(base, path, content + 1, "q")]
        manifests.append(
            (f"{letter}[1].avro", content, content + 1, schema, listed, entries, None)
        )
        # As a pattern that name matches this one, which stores the file elsewhere and names
        # another spec in its header.
        elsewhere = [stored(base, path, content + 1, "xy"[content])]
        other = under_spec(header, content + 1, by_fruit)
        unlisted.append((f"{letter}1.avro", schema, other, elsewhere))
    uuid = "5a9c3e7b-1d4f-4b82-9e6a-0c2e4a6c8e15"
    write_table(
        root, equality, uuid, 2, manifests, specs=[{"spec-id": 0, "fields": by_fruit}]
    )
    for file, schema, header, entries in unlisted:
        write_avro(root / "metadata" / file, schema, header, entries)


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
    parser.add_argument(
        "--location", help="URI the metadata records the tables under, if not --out"
    )
    arguments = parser.parse_args()
    out = pathlib.Path(arguments.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if arguments.location:
        global LOCATION
        LOCATION = (out, arguments.location.rstrip("/"))
    position_order_tables(out)
    vector_order_table(out)
    vector_spelled_table(out)
    row_lineage_tables(out)
    position_scope_tables(out)
    vector_partition_tables(out)
    vector_suffix_table(out)
    equality_suffix_table(out)
    equality_pattern_table(out)


if __name__ == "__main__":
    main()
