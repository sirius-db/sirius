"""Write a legal Parquet decimal beyond DuckDB's maximum precision, between two read columns."""

import sys
from decimal import Decimal

import pyarrow as pa
import pyarrow.parquet as pq


def main(path):
    table = pa.table(
        {
            "id": pa.array([17, 31], type=pa.int64()),
            "wide": pa.array([Decimal("9" * 39), None], type=pa.decimal256(39, 0)),
            "flag": [False, True],
        }
    )
    pq.write_table(table, path, compression="NONE", use_dictionary=False)
    schema = pq.ParquetFile(path).schema
    assert schema.names == ["id", "wide", "flag"]
    assert schema.column(1).physical_type == "FIXED_LEN_BYTE_ARRAY"
    assert schema.column(1).precision == 39


if __name__ == "__main__":
    main(sys.argv[1])
