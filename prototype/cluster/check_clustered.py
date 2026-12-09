#!/usr/bin/env python3
"""Says whether a TPC-H dataset is clustered on its join keys, as key-range splits need.

A column is clustered when its row groups, sorted by their minimum, do not overlap (touching is
fine): the planner splits only such scans, and otherwise leaves them to hash exchanges.

  check_clustered.py <data dir>
"""
import sys

import duckdb

data = sys.argv[1]
columns = {
    "lineitem": "l_orderkey",
    "orders": "o_orderkey",
    "customer": "c_custkey",
    "part": "p_partkey",
    "partsupp": "ps_partkey",
    "supplier": "s_suppkey",
}
con = duckdb.connect()
for table, column in columns.items():
    groups = con.execute(
        f"""
        SELECT stats_min_value::BIGINT, stats_max_value::BIGINT, row_group_num_rows
        FROM parquet_metadata('{data}/{table}/*.parquet')
        WHERE path_in_schema = '{column}'
        ORDER BY 1, 2
        """
    ).fetchall()
    overlaps = sum(1 for a, b in zip(groups, groups[1:]) if b[0] < a[1])
    rows = sum(g[2] for g in groups)
    state = "clustered" if overlaps == 0 else f"NOT clustered ({overlaps} overlaps)"
    print(f"{table}.{column}: {len(groups)} row groups, {rows} rows, {state}")
