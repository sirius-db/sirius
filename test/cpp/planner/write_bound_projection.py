"""Write a projection fixture and check its persisted schema before the GPU reads it."""

import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq


def main(kind, path):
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
