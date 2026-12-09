#!/usr/bin/env python3
"""Writes gateway/test/sql/distributed/key_range.test: TPC-H Q3, Q4, Q12, Q18 and Q21, and joins and
groupings over tables whose keys tie across row groups or are NULL, on 2 and 4 GPU workers sharing
GPU 0, with distributed_key_range_splits off and on, each checked against the runner's DuckDB.
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
queries = root / "test/performance/tpch_queries/orig"
tables = [
    "customer",
    "lineitem",
    "nation",
    "orders",
    "part",
    "partsupp",
    "region",
    "supplier",
]
tpch = {
    q: (queries / f"q{q}.sql").read_text().strip().rstrip(";")
    for q in (3, 4, 12, 18, 21)
}
synthetic = {
    "tie_group": "SELECT k, count(*), sum(v) FROM kt GROUP BY k",
    "tie_join": "SELECT a.k, count(*), sum(a.v * b.v) FROM kt a JOIN kt2 b ON a.k = b.k GROUP BY a.k",
    "null_group": "SELECT k, count(*), sum(v) FROM kn GROUP BY k",
    "null_join": "SELECT count(*), sum(a.v + b.v) FROM kn a JOIN kt b ON a.k = b.k",
    "null_left_join": "SELECT count(*), count(b.k), sum(a.v) FROM kn a LEFT JOIN kt b ON a.k = b.k",
    "unsorted_partner": "SELECT u.k % 10, count(*), sum(a.v) FROM kt a JOIN ku u ON a.k = u.k GROUP BY ALL",
}


def columns(sql_name):
    return {
        3: 4,
        4: 2,
        12: 3,
        18: 6,
        21: 2,
        "tie_group": 3,
        "tie_join": 3,
        "null_group": 3,
        "null_join": 2,
        "null_left_join": 3,
        "unsorted_partner": 3,
    }[sql_name]


def quoted(sql):
    return sql.replace("'", "''")


out = []
w = out.append
w("# name: test/sql/distributed/key_range.test")
w("# description: key-range splits on 2 and 4 GPU workers answer as plain DuckDB does")
w("# group: [distributed]")
w("")
w("require-env SIRIUS_TEST_GPU")
w("")
w(
    "# A TPC-H directory whose tables are ordered by their keys, e.g. /datasets/tpch_sf10."
)
w("require-env SIRIUS_TPCH_DIR")
w("")
w("require sirius_gateway")
w("")
w("require quack")
w("")
w("require parquet")
w("")
w(
    "test-env SIRIUS_EXTENSION_PATH ../sirius-duckdb/build/release/extension/sirius/sirius.duckdb_extension"
)
w("")
w("set ignore_error_messages")
w("")
w(
    "# kt: k = i // 3 in row groups of 2,000 rows, so a key's rows straddle row groups. kt2 the same"
)
w(
    "# keys in row groups of 3,001. kn: every seventh key NULL. ku: kt's keys in no order."
)
synth_tables = {
    "kt": ("SELECT i // 3 AS k, i % 7 AS v FROM range(0, 300000) t(i)", 2000),
    "kt2": ("SELECT i // 3 AS k, i % 5 AS v FROM range(0, 240000) t(i)", 3001),
    "kn": (
        "SELECT CASE WHEN i % 7 = 0 THEN NULL ELSE i END AS k, i % 11 AS v FROM range(0, 100000) t(i)",
        2000,
    ),
    "ku": (
        "SELECT (i * 7919) % 100000 AS k, i % 3 AS v FROM range(0, 100000) t(i)",
        2000,
    ),
}
for name, (sql, rg) in synth_tables.items():
    w("statement ok")
    w(
        f"COPY ({sql}) TO '{{TEST_DIR}}/key_range_{name}.parquet' (FORMAT PARQUET, ROW_GROUP_SIZE {rg});"
    )
    w("")


def views(run):
    lines = []
    for t in tables:
        lines.append(
            f"CREATE OR REPLACE VIEW {t} AS FROM read_parquet('{{SIRIUS_TPCH_DIR}}/{t}/*.parquet')"
        )
    for name in synth_tables:
        lines.append(
            f"CREATE OR REPLACE VIEW {name} AS FROM read_parquet('{{TEST_DIR}}/key_range_{name}.parquet')"
        )
    for line in lines:
        w("statement ok")
        w(run(line) + ";")
        w("")


views(lambda s: s)
all_queries = {**{q: s for q, s in tpch.items()}, **synthetic}
w("# The runner's DuckDB answers first; every distributed run must match it.")
for name, sql in all_queries.items():
    w(f"query {'I' * columns(name)} rowsort q_{name}")
    w(sql + ";")
    w("----")
    w("")

w("statement ok")
w("SET GLOBAL sirius_gateway_duckdb_binary = '{BUILD_DIRECTORY}/duckdb';")
w("")
w("statement ok")
w("SET GLOBAL sirius_gateway_sirius_extension = '{SIRIUS_EXTENSION_PATH}';")
w("")
port = 0
for workers in (2, 4):
    for splits in ("false", "true"):
        w("statement ok")
        w(
            f"SET GLOBAL sirius_gateway_log_dir = '{{TEST_DIR}}/key_range_{workers}_{splits}';"
        )
        w("")
        gpus = ",".join(["0"] * workers)
        w(
            f"# {workers} workers on GPU 0, key-range splits {'on' if splits == 'true' else 'off'}."
        )
        w("query I")
        w(
            f"SELECT count(*) FROM sirius_gateway_start({workers}, gpus := '{gpus}', "
            f"quack_base_port := {19870 + port}, exchange_base_port := {27870 + port}) WHERE state = 'up';"
        )
        w("----")
        w(f"{workers}")
        w("")
        port += 10
        views(lambda s: f"FROM sirius_gateway_run('{quoted(s)}')")
        w("statement ok")
        w(f"FROM sirius_gateway_run('SET distributed_key_range_splits = {splits}');")
        w("")
        for name, sql in all_queries.items():
            w(f"query {'I' * columns(name)} rowsort q_{name}")
            w(f"FROM sirius_gateway_run('{quoted(sql)}');")
            w("----")
            w("")
        w("query I")
        w("SELECT count(*) FROM sirius_gateway_stop() WHERE state = 'up';")
        w("----")
        w("0")
        w("")

(root / "gateway/test/sql/distributed/key_range.test").write_text("\n".join(out))
print("wrote", root / "gateway/test/sql/distributed/key_range.test")
