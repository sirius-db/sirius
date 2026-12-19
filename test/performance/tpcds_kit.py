# Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
"""TPC-DS kit (dsdgen/dsqgen) support for tpcds_power_throughput.py --flat-data.

The load test, the dsqgen query streams and the data maintenance refresh runs of
TPC-DS v4.0.0 clauses 4.3, 5 and 7.4. generate_tpcds_flat.sh builds the kit and
writes the flat files these functions read:
    <flat-data>/base/<table>.dat or <table>_<child>_<n>.dat   (dsdgen)
    <flat-data>/refresh/<source table>_<set>.dat, delete_<set>.dat,
        inventory_delete_<set>.dat                             (dsdgen -update)
"""

import glob
import os
import re
import shutil
import subprocess
import tempfile
import time

# Clause 5.3.2: the source schema tables a refresh run loads, by the fact table
# their view inserts into and the table whose row count the view must match.
SOURCE_TABLES = (
    "s_catalog_order",
    "s_catalog_order_lineitem",
    "s_catalog_returns",
    "s_inventory",
    "s_purchase",
    "s_purchase_lineitem",
    "s_store_returns",
    "s_web_order",
    "s_web_order_lineitem",
    "s_web_returns",
)
INSERTS = (
    ("LF_CR", "crv", "catalog_returns", "s_catalog_returns"),
    ("LF_CS", "csv", "catalog_sales", "s_catalog_order_lineitem"),
    ("LF_I", "iv", "inventory", "s_inventory"),
    ("LF_SR", "srv", "store_returns", "s_store_returns"),
    ("LF_SS", "ssv", "store_sales", "s_purchase_lineitem"),
    ("LF_WR", "wrv", "web_returns", "s_web_returns"),
    ("LF_WS", "wsv", "web_sales", "s_web_order_lineitem"),
)
# Method 2 (clause 5.3.8): returns R of the sales S sold between the dates, then S.
SALES_DELETES = (
    ("DF_CS", "catalog_sales", "cs", "catalog_returns", "cr", "order_number"),
    ("DF_SS", "store_sales", "ss", "store_returns", "sr", "ticket_number"),
    ("DF_WS", "web_sales", "ws", "web_returns", "wr", "order_number"),
)
VIEWS_SQL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "tpcds_data_maintenance.sql"
)
_CREATE_TABLE = re.compile(r"create table (\w+)\s*(\(.*?\));", re.S | re.I)
_PRIMARY_KEY = re.compile(r",\s*primary key\s*\([^)]*\)", re.I)
_QUERY = re.compile(
    r"-- start query \d+ in stream \d+ using template query(\d+)\.tpl\n(.*?)"
    r"-- end query",
    re.S,
)
# Clause 4.2.3 minor modifications: DuckDB spells "date + 30 days" with INTERVAL,
# and AT is a keyword (query90's subquery alias).
_DAYS = re.compile(r"([+-])\s*(\d+)\s+days\b")
_AT_ALIAS = re.compile(r"\)\s+at\s*,")


def _ddl(kit_tools, filename, tables=None):
    """{table: CREATE TABLE} from a kit DDL file, without primary keys.

    The spec does not require declared constraints (clause 2.5.4), and DuckDB
    would build an index per key during the load and every refresh run.
    """
    with open(os.path.join(kit_tools, filename)) as f:
        text = f.read()
    return {
        name: f"CREATE TABLE {name} {_PRIMARY_KEY.sub('', body)}"
        for name, body in _CREATE_TABLE.findall(text)
        if tables is None or name in tables
    }


def flat_files(directory, table):
    """dsdgen output for @p table: <table>.dat, or the -parallel <table>_<i>_<n>.dat."""
    single = os.path.join(directory, f"{table}.dat")
    if os.path.isfile(single):
        return [single]
    pattern = os.path.join(directory, f"{table}_[0-9]*_[0-9]*.dat")
    return sorted(glob.glob(pattern))


def _copy_sql(table, path):
    return f"COPY {table} FROM '{path}' (DELIMITER '|', HEADER false, NULL '')"


def load_database(cur, kit_tools, base_dir):
    """The load test's timed work (clause 7.4.3.7): create the tables, load every
    flat file, checkpoint. Returns {table: rows}."""
    rows = {}
    for table, ddl in _ddl(kit_tools, "tpcds.sql").items():
        files = flat_files(base_dir, table)
        if not files:
            raise FileNotFoundError(f"no dsdgen file for {table} in {base_dir}")
        cur.execute(ddl)
        for path in files:
            cur.execute(_copy_sql(table, path))
        rows[table] = cur.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    cur.execute("CHECKPOINT")
    return rows


def queried_tables(tables):
    """@p tables without dbgen_version, which no query or refresh run reads (and
    whose TIME column Sirius cannot pin)."""
    return [t for t in tables if t != "dbgen_version"]


def pin_tables(cur, tables, tier):
    """Pin @p tables in Sirius. Its unpinned DuckDB scan reads the checkpointed
    image and ignores deleted rows (sirius #1143); a pin applies the refresh runs'
    deletes and inserts to the cached rows on every query."""
    for table in tables:
        cur.execute(
            f"CALL pin_table(format = 'duckdb', name = '{table}', tier = '{tier}')"
        )


def unpin_tables(cur, tables):
    for table in tables:
        cur.execute(f"CALL unpin_table('{table}')")


def rng_seed(when):
    """dsqgen's RNGSEED from the Load End Time, as mmddhhmmsss (clause 4.3.1)."""
    return when.strftime("%m%d%H%M%S") + str(when.microsecond // 100000)


def rewrite(statement):
    return _AT_ALIAS.sub(') "at",', _DAYS.sub(r"\1 INTERVAL (\2) DAY", statement))


def parse_stream(path):
    """[(template, [statement, ...]), ...] in the stream's execution order."""
    with open(path) as f:
        text = f.read()
    stream = []
    for template, body in _QUERY.findall(text):
        statements = [rewrite(s.strip()) for s in body.split(";") if s.strip()]
        stream.append((int(template), statements))
    return stream


def generate_streams(kit_tools, sf, streams, seed, output_dir):
    """Run dsqgen for streams 0..@p streams; returns {stream: parse_stream(...)}."""
    os.makedirs(output_dir, exist_ok=True)
    # dsqgen reads tpcds.idx from its working directory, truncates every option
    # value to 80 characters, and -streams N writes query_0.sql .. query_<N-1>.sql.
    # Relative template paths and a short scratch directory keep the paths short.
    with tempfile.TemporaryDirectory(prefix="dsqgen.") as scratch:
        done = subprocess.run(
            [
                "./dsqgen",
                "-directory",
                "../query_templates",
                "-input",
                "../query_templates/templates.lst",
                "-dialect",
                "netezza",
                "-scale",
                f"{sf:g}",
                "-streams",
                str(streams + 1),
                "-rngseed",
                seed,
                "-output_dir",
                scratch,
                "-quiet",
                "y",
            ],
            cwd=kit_tools,
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"dsqgen failed ({done.returncode}): {done.stdout}{done.stderr}"
            )
        for s in range(streams + 1):
            name = f"query_{s}.sql"
            shutil.move(os.path.join(scratch, name), os.path.join(output_dir, name))
    return {
        s: parse_stream(os.path.join(output_dir, f"query_{s}.sql"))
        for s in range(streams + 1)
    }


def _delete_dates(cur, path):
    return cur.execute(
        f"SELECT * FROM read_csv('{path}', delim='|', header=false, "
        "columns={'date1': 'DATE', 'date2': 'DATE'})"
    ).fetchall()


def _changed(cur, statement):
    return cur.execute(statement).fetchone()[0]


def refresh_run(cur, kit_tools, refresh_dir, n):
    """One refresh run on refresh data set @p n (clauses 5.1-5.3).

    Loads the set's flat files into staging tables, runs every delete before any
    insert (clause 5.1.3 d), then drops the staging area. Returns {function:
    rows changed}; an insert whose view row count differs from its source table's
    raises ValueError (clause 5.3.2).
    """
    with open(VIEWS_SQL) as f:
        views_sql = f.read()
    changed = {}
    for table, ddl in _ddl(kit_tools, "tpcds_source.sql", SOURCE_TABLES).items():
        cur.execute(ddl)
        cur.execute(_copy_sql(table, os.path.join(refresh_dir, f"{table}_{n}.dat")))
    for date1, date2 in _delete_dates(
        cur, os.path.join(refresh_dir, f"delete_{n}.dat")
    ):
        sold = f"SELECT d_date_sk FROM date_dim WHERE d_date BETWEEN '{date1}' AND '{date2}'"
        for function, sales, s, returns, r, key in SALES_DELETES:
            deleted = _changed(
                cur,
                f"DELETE FROM {returns} WHERE {r}_{key} IN (SELECT {s}_{key} "
                f"FROM {sales} WHERE {s}_sold_date_sk IN ({sold}))",
            )
            deleted += _changed(
                cur, f"DELETE FROM {sales} WHERE {s}_sold_date_sk IN ({sold})"
            )
            changed[function] = changed.get(function, 0) + deleted
    inventory_dates = os.path.join(refresh_dir, f"inventory_delete_{n}.dat")
    for date1, date2 in _delete_dates(cur, inventory_dates):
        changed["DF_I"] = changed.get("DF_I", 0) + _changed(
            cur,
            "DELETE FROM inventory WHERE inv_date_sk IN (SELECT d_date_sk FROM "
            f"date_dim WHERE d_date BETWEEN '{date1}' AND '{date2}')",
        )
    for statement in views_sql.split(";"):
        if statement.strip():
            cur.execute(statement)
    for function, view, fact, source in INSERTS:
        inserted = _changed(cur, f"INSERT INTO {fact} BY NAME SELECT * FROM {view}")
        expected = cur.execute(f"SELECT count(*) FROM {source}").fetchone()[0]
        if inserted != expected:
            raise ValueError(
                f"refresh set {n} {function}: view {view} gave {inserted} rows, "
                f"{source} has {expected}"
            )
        changed[function] = inserted
    for _, view, _, _ in INSERTS:
        cur.execute(f"DROP VIEW {view}")
    for table in SOURCE_TABLES:
        cur.execute(f"DROP TABLE {table}")
    return changed


def data_maintenance_test(cur, kit_tools, refresh_dir, sets, log):
    """Refresh runs on @p sets, one after another (clause 7.4.8). Returns the
    elapsed seconds and {set: {function: rows}}."""
    runs = {}
    start = time.perf_counter()
    for n in sets:
        run_start = time.perf_counter()
        runs[n] = refresh_run(cur, kit_tools, refresh_dir, n)
        log(f"  refresh run {n}: {time.perf_counter() - run_start:.2f}s {runs[n]}")
    return time.perf_counter() - start, runs
