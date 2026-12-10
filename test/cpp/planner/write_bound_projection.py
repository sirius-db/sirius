"""Write a projection fixture and check its persisted schema before the GPU reads it."""

import json
import sys
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq


def write_sql_projection(kind, path):
    if kind == "sql-scalar":
        table = pa.table(
            {
                "a": pa.array([{"b": 701}], type=pa.struct([("b", pa.int64())])),
                "a.b": [17],
                "k": [5],
            }
        )
        paths = [("a.b", "INT64", 2), ("a.b", "INT64", 1), ("k", "INT64", 1)]
    elif kind in ("sql-carrier-twin-wide", "sql-carrier-control-wide"):
        group = "a" if kind == "sql-carrier-twin-wide" else "other"
        table = pa.table(
            {
                "k": pa.array([123], pa.int64()),
                group: pa.array([{"b": 7}], type=pa.struct([("b", pa.int32())])),
                "a.b": [True],
            }
        )
        paths = [("k", "INT64", 1), (group + ".b", "INT32", 2), ("a.b", "BOOLEAN", 1)]
    elif kind == "sql-case-struct":
        names = ["x", "X", "X_1"]
        table = pa.table(
            [
                pa.StructArray.from_arrays([pa.array([v])], names=["b"])
                for v in (1, 17, 99)
            ],
            names=names,
        )
        paths = [(name + ".b", "INT64", 2) for name in names]
    elif kind.startswith("sql-case"):
        names = [
            "x",
            "y" if kind.removesuffix("-wide") == "sql-case-control" else "X",
            "X_1",
        ]
        table = pa.table([[1], [17], [99]], names=names)
        paths = [(name, "INT64", 1) for name in names]
    else:
        names = {
            "sql-twins": ["a", "a.b"],
            "sql-twins-wide": ["a", "a.b"],
            "sql-twins-reversed": ["a.b", "a"],
            "sql-literal": ["a.b"],
        }[kind]
        field_type = pa.struct([("b", pa.int32())])
        table = pa.table(
            {
                name: pa.array([{"b": 7 if name == "a" else 99}], type=field_type)
                for name in names
            }
        )
        paths = [(name + ".b", "INT32", 2) for name in names]
    if kind.endswith("-wide"):
        table = table.append_column(
            "wide", pa.array([Decimal("9" * 39)], type=pa.decimal256(39, 0))
        )
        paths.append(("wide", "FIXED_LEN_BYTE_ARRAY", 1))

    # Min/max on the single scalar row would let DuckDB remove the filter-only read.
    pq.write_table(
        table,
        path,
        compression="NONE",
        use_dictionary=False,
        write_statistics=kind != "sql-scalar",
    )
    file = pq.ParquetFile(path)
    assert file.metadata.num_row_groups == file.metadata.num_rows == 1
    assert file.schema.to_arrow_schema() == table.schema
    leaves = [file.schema.column(i) for i in range(len(file.schema))]
    assert [(c.path, c.physical_type, c.max_definition_level) for c in leaves] == paths
    if kind == "sql-scalar":
        assert all(
            file.metadata.row_group(0).column(i).statistics is None
            for i in range(len(leaves))
        )
    if kind.endswith("-wide"):
        assert (leaves[-1].converted_type, leaves[-1].precision, leaves[-1].scale) == (
            "DECIMAL",
            39,
            0,
        )
    assert file.read().equals(table)


def main(kind, path):
    if kind.startswith("sql-"):
        return write_sql_projection(kind, path)
    ids = pa.array([17, 31], type=pa.int64())
    other = pa.array([701, 903], type=pa.int64())
    if kind in ("pandas", "plain", "range", "mapped"):
        label = "name" if kind == "range" else "idx"
        table = pa.table({label: other, "id": ids})
        index = (
            {"kind": "range", "name": None, "start": 0, "stop": len(ids), "step": 1}
            if kind == "range"
            else "idx"
        )
        if kind == "mapped":
            schema = pa.schema(
                [
                    pa.field(n, pa.int64(), metadata={"PARQUET:field_id": str(fid)})
                    for n, fid in [(label, 4), ("id", 9)]
                ]
            )
            table = pa.Table.from_arrays([other, ids], schema=schema)
        if kind != "plain":
            metadata = {
                "index_columns": [index],
                "column_indexes": [],
                "columns": [
                    {
                        "name": n,
                        "field_name": n,
                        "pandas_type": "int64",
                        "numpy_type": "int64",
                        "metadata": None,
                    }
                    for n in table.column_names
                ],
                "creator": {"library": "pyarrow", "version": pa.__version__},
                "pandas_version": "2.2.0",
            }
            table = table.replace_schema_metadata({"pandas": json.dumps(metadata)})
    elif kind in ("struct-first", "dot-first", "dotted"):
        orders = {
            "struct-first": ["a", "a.b"],
            "dot-first": ["a.b", "a"],
            "dotted": ["a.b"],
        }
        table = pa.table(
            {"a": pa.StructArray.from_arrays([other], names=["b"]), "a.b": ids}
        ).select(orders[kind])
    elif kind == "null":
        table = pa.table({"n": pa.nulls(2), "id": ids})
    elif kind in ("uint32-v1", "uint32-v2"):
        table = pa.table({"u": pa.array([0, 2**32 - 1], type=pa.uint32()), "id": ids})
    elif kind == "paths":
        nested = pa.StructArray.from_arrays([other], names=["c"])
        group = pa.StructArray.from_arrays(
            [nested, other, other], names=["b", "d.e", "bb"]
        )
        table = pa.table({"a": group, "xs": pa.array([[1], [2]], pa.list_(pa.int64()))})
        for root in ("a.b.c", "a.d.e", "xs.list.element", "A.b.c"):
            table = table.append_column(root, ids)
    elif kind == "near-paths":
        group = pa.StructArray.from_arrays([other, other], names=["c", "bb"])
        table = pa.table({"a": group})
        for root in ("ab.c", "a.b"):
            table = table.append_column(root, ids)
    else:
        raise ValueError(kind)

    options = (
        {"version": "1.0" if kind == "uint32-v1" else "2.6"}
        if kind.startswith("uint32-")
        else {}
    )
    pq.write_table(table, path, compression="NONE", use_dictionary=False, **options)
    footer = pq.ParquetFile(path)
    schema = footer.schema
    assert footer.metadata.num_rows == 2
    assert schema.to_arrow_schema().names == table.column_names
    leaves = [schema.column(i) for i in range(len(schema))]
    if kind in ("pandas", "plain", "range", "mapped"):
        assert [(c.name, c.physical_type) for c in leaves] == [
            (label, "INT64"),
            ("id", "INT64"),
        ]
        stored = footer.metadata.metadata
        if kind != "plain":
            assert json.loads(stored[b"pandas"])["index_columns"] == [index]
        else:
            assert b"pandas" not in (stored or {})
    elif kind in ("uint32-v1", "uint32-v2"):
        physical, legacy = (
            ("INT64", "NONE") if kind == "uint32-v1" else ("INT32", "UINT_32")
        )
        assert (leaves[0].name, leaves[0].physical_type, leaves[0].converted_type) == (
            "u",
            physical,
            legacy,
        )
    elif kind == "null":
        assert [(c.name, c.physical_type) for c in leaves] == [
            ("n", "INT32"),
            ("id", "INT64"),
        ]
        assert leaves[0].logical_type.type == "UNKNOWN"
    elif kind == "paths":
        assert [c.path for c in leaves[:4]] == [
            "a.b.c",
            "a.d.e",
            "a.bb",
            "xs.list.element",
        ]
        assert [c.name for c in leaves[:4]] == ["c", "d.e", "bb", "element"]
    elif kind == "near-paths":
        assert [c.path for c in leaves] == ["a.c", "a.bb", "ab.c", "a.b"]
    else:
        assert all(c.path == "a.b" and c.physical_type == "INT64" for c in leaves)
        assert [(c.name, c.max_definition_level) for c in leaves] == {
            "struct-first": [("b", 2), ("a.b", 1)],
            "dot-first": [("a.b", 1), ("b", 2)],
            "dotted": [("a.b", 1)],
        }[kind]


if __name__ == "__main__":
    main(*sys.argv[1:])
