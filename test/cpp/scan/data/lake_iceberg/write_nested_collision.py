# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""Write a duplicate id across a struct boundary; the SQL writer rejects this schema."""
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def tagged(name, dtype, field_id):
    return pa.field(name, dtype, metadata={"PARQUET:field_id": str(field_id)})


details = pa.struct([tagged("child", pa.int64(), 9)])
schema = pa.schema([tagged("details", details, 7), tagged("old", pa.int64(), 9)])
table = pa.Table.from_pylist([{"details": {"child": 11}, "old": 73}], schema=schema)
pq.write_table(table, Path(__file__).with_name("nested_collision.parquet"))
