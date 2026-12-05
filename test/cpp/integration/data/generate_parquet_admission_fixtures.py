#!/usr/bin/env python3
"""Build the Parquet fixtures of the GPU admission tests (test_parquet_admission.cpp).

Run from the repo root:
    python3 test/cpp/integration/data/generate_parquet_admission_fixtures.py
    python3 test/cpp/integration/data/generate_parquet_admission_fixtures.py --verify

Admission sizes a string column from the decoded size a footer states
(`SizeStatistics.unencoded_byte_array_data_bytes`). The tests need files that state it for every
row group, for some and for none, and one whose byte-array column is not a string. No writer in
the test environment produces these: DuckDB writes no size statistics and no writer at hand stores
a DECIMAL as BYTE_ARRAY. So the files are written here byte by byte, with the standard library
only: uncompressed PLAIN data pages (format v1), required columns, two row groups of 50 rows.

Every file has the columns `id INT64`, `note`, `tag STRING`, in that order.

  strings_sized.parquet     `note STRING`, 100 bytes a row; both row groups state sizes.
  strings_partial.parquet   the same, but only the first row group states sizes.
  strings_unsized.parquet   the same, and no row group states sizes.
  note_decimal.parquet      `note DECIMAL(38, 0)` stored as BYTE_ARRAY, one byte a row, with the
                            same size statistics a string column would have.

--verify reads the files back with the `duckdb` Python package and checks schema and contents.
"""

import argparse
import pathlib
import struct
import sys

OUT_DIR = pathlib.Path(__file__).resolve().parent / "parquet_admission"
ROWS_PER_GROUP = 50
GROUPS = 2

# Parquet enums.
INT64, BYTE_ARRAY = 2, 6
REQUIRED = 0
UTF8, DECIMAL = 0, 5
PLAIN, RLE = 0, 3
UNCOMPRESSED = 0
DATA_PAGE = 0

# Thrift compact protocol type ids.
T_I32, T_I64, T_BINARY, T_LIST, T_STRUCT = 5, 6, 8, 9, 12


def varint(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def zigzag(value):
    return varint((value << 1) ^ (value >> 63))


class Struct:
    """One Thrift struct in the compact protocol. Fields must be added in ascending id order."""

    def __init__(self):
        self.buf = bytearray()
        self.last = 0

    def _header(self, field, type_id):
        delta = field - self.last
        assert 0 < delta <= 15, "fields must ascend by at most 15"
        self.buf.append((delta << 4) | type_id)
        self.last = field

    def i32(self, field, value):
        self._header(field, T_I32)
        self.buf += zigzag(value)
        return self

    def i64(self, field, value):
        self._header(field, T_I64)
        self.buf += zigzag(value)
        return self

    def binary(self, field, value):
        if isinstance(value, str):
            value = value.encode()
        self._header(field, T_BINARY)
        self.buf += varint(len(value)) + value
        return self

    def struct(self, field, value):
        self._header(field, T_STRUCT)
        self.buf += value.done()
        return self

    def list(self, field, elem_type, encoded):
        self._header(field, T_LIST)
        if len(encoded) < 15:
            self.buf.append((len(encoded) << 4) | elem_type)
        else:
            self.buf.append(0xF0 | elem_type)
            self.buf += varint(len(encoded))
        for item in encoded:
            self.buf += item
        return self

    def done(self):
        return bytes(self.buf) + b"\x00"


class Column:
    def __init__(
        self, name, physical, values, converted=None, logical=None, precision=None
    ):
        self.name = name
        self.physical = physical
        self.values = values  # one list of encoded values per row group
        self.converted = converted
        self.logical = logical
        self.precision = precision

    def schema_element(self):
        element = Struct().i32(1, self.physical).i32(3, REQUIRED).binary(4, self.name)
        if self.converted is not None:
            element.i32(6, self.converted)
        if self.precision is not None:
            element.i32(7, 0).i32(8, self.precision)
        if self.logical is not None:
            element.struct(10, self.logical)
        return element.done()


def string_type():
    return Struct().struct(1, Struct())


def decimal_type(precision):
    return Struct().struct(5, Struct().i32(1, 0).i32(2, precision))


def plain(physical, values):
    if physical == INT64:
        return b"".join(struct.pack("<q", v) for v in values)
    return b"".join(struct.pack("<I", len(v)) + v for v in values)


def stat_bytes(physical, value):
    return struct.pack("<q", value) if physical == INT64 else value


def write_file(path, columns, sized_groups):
    """Write @p columns; row group g states byte-array sizes when g is in @p sized_groups."""
    body = bytearray(b"PAR1")
    row_groups = []
    for group in range(GROUPS):
        chunks = []
        group_bytes = 0
        for column in columns:
            values = column.values[group]
            data = plain(column.physical, values)
            page = (
                Struct()
                .i32(1, DATA_PAGE)
                .i32(2, len(data))
                .i32(3, len(data))
                .struct(
                    5,
                    Struct().i32(1, len(values)).i32(2, PLAIN).i32(3, RLE).i32(4, RLE),
                )
                .done()
            )
            offset = len(body)
            body += page + data
            size = len(page) + len(data)
            group_bytes += size
            meta = (
                Struct()
                .i32(1, column.physical)
                .list(2, T_I32, [zigzag(PLAIN)])
                .list(3, T_BINARY, [varint(len(column.name)) + column.name.encode()])
                .i32(4, UNCOMPRESSED)
                .i64(5, len(values))
                .i64(6, size)
                .i64(7, size)
                .i64(9, offset)
                .struct(
                    12,
                    Struct()
                    .i64(3, 0)
                    .binary(5, stat_bytes(column.physical, max(values)))
                    .binary(6, stat_bytes(column.physical, min(values))),
                )
            )
            if column.physical == BYTE_ARRAY and group in sized_groups:
                meta.struct(16, Struct().i64(1, sum(len(v) for v in values)))
            chunks.append(Struct().i64(2, offset).struct(3, meta).done())
        row_groups.append(
            Struct()
            .list(1, T_STRUCT, chunks)
            .i64(2, group_bytes)
            .i64(3, ROWS_PER_GROUP)
            .done()
        )
    root = Struct().binary(4, "schema").i32(5, len(columns)).done()
    footer = (
        Struct()
        .i32(1, 1)
        .list(2, T_STRUCT, [root] + [c.schema_element() for c in columns])
        .i64(3, ROWS_PER_GROUP * GROUPS)
        .list(4, T_STRUCT, row_groups)
        .binary(6, "sirius admission test fixture")
        .list(7, T_STRUCT, [Struct().struct(1, Struct()).done() for _ in columns])
        .done()
    )
    body += footer + struct.pack("<I", len(footer)) + b"PAR1"
    path.write_bytes(bytes(body))


def groups_of(make, first_id):
    return [
        [make(first_id + g * ROWS_PER_GROUP + i) for i in range(ROWS_PER_GROUP)]
        for g in range(GROUPS)
    ]


def note_of(row):
    return (f"{row % 10:04d}" + "x" * 96).encode()


def tag_of(row):
    return f"tag{row % 100:05d}".encode()


def decimal_of(row):
    # Big-endian two's complement, as short as the value allows: 1..100 take one byte.
    return bytes([row % 100 + 1])


FILES = {
    # name: (first id, note is a decimal, row groups that state sizes)
    "strings_sized.parquet": (0, False, {0, 1}),
    "strings_partial.parquet": (100, False, {0}),
    "strings_unsized.parquet": (200, False, set()),
    "note_decimal.parquet": (300, True, {0, 1}),
}


def generate():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (first_id, decimal, sized) in FILES.items():
        if decimal:
            note = Column(
                "note",
                BYTE_ARRAY,
                groups_of(decimal_of, first_id),
                converted=DECIMAL,
                logical=decimal_type(38),
                precision=38,
            )
        else:
            note = Column(
                "note",
                BYTE_ARRAY,
                groups_of(note_of, first_id),
                converted=UTF8,
                logical=string_type(),
            )
        columns = [
            Column("id", INT64, groups_of(lambda row: row, first_id)),
            note,
            Column(
                "tag",
                BYTE_ARRAY,
                groups_of(tag_of, first_id),
                converted=UTF8,
                logical=string_type(),
            ),
        ]
        write_file(OUT_DIR / name, columns, sized)
        print(f"wrote {OUT_DIR / name}")


def verify():
    import duckdb

    con = duckdb.connect()
    for name, (first_id, decimal, _) in FILES.items():
        path = str(OUT_DIR / name)
        rows = ROWS_PER_GROUP * GROUPS
        ids = range(first_id, first_id + rows)
        types = [
            r[1]
            for r in con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [path]
            ).fetchall()
        ]
        assert types == [
            "BIGINT",
            "DECIMAL(38,0)" if decimal else "VARCHAR",
            "VARCHAR",
        ], types
        physical = con.execute(
            "SELECT name, type, converted_type FROM parquet_schema(?) ORDER BY name",
            [path],
        ).fetchall()
        assert physical == [
            ("id", "INT64", None),
            ("note", "BYTE_ARRAY", "DECIMAL" if decimal else "UTF8"),
            ("schema", None, None),
            ("tag", "BYTE_ARRAY", "UTF8"),
        ], physical
        got = con.execute(
            "SELECT id, note, tag FROM read_parquet(?) ORDER BY id", [path]
        ).fetchall()
        expected = [
            (i, i % 100 + 1 if decimal else note_of(i).decode(), tag_of(i).decode())
            for i in ids
        ]
        assert [(a, int(b) if decimal else b, c) for a, b, c in got] == expected, name
        print(f"verified {name}: {rows} rows, note is {types[1]}")
    # A scan bound from the string file reads the decimal file's column as a string.
    both = [str(OUT_DIR / n) for n in ("strings_sized.parquet", "note_decimal.parquet")]
    mixed = con.execute(
        "SELECT count(*), count(note), typeof(any_value(note)) FROM read_parquet(?)",
        [both],
    ).fetchall()
    assert mixed == [(200, 200, "VARCHAR")], mixed
    print("verified the mixed VARCHAR / DECIMAL scan")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--verify", action="store_true", help="read the files back with duckdb"
    )
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        generate()
    sys.exit(0)
