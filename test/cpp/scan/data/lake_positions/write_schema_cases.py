# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Generate footer fixtures that the SQL writer cannot express."""
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def field(name, dtype, field_id):
    meta = {b"PARQUET:field_id": str(field_id).encode()} if field_id else None
    return pa.field(name, dtype, metadata=meta)


for filename, extra in [
    ("partial", field("extra", pa.int64(), None)),
    ("ambiguous", field("file_path", pa.int64(), 71)),
    ("ambiguous_pos", field("pos", pa.int64(), 71)),
]:
    schema = pa.schema(
        [
            field("file_path", pa.string(), 2147483546),
            field("pos", pa.int64(), 2147483545),
            extra,
        ]
    )
    table = pa.Table.from_arrays(
        [pa.array(["exact-key"]), pa.array([1]), pa.array([0])], schema=schema
    )
    pq.write_table(table, Path(__file__).with_name(filename + ".parquet"))
