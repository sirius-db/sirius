#!/usr/bin/env python3
"""Turn the recorded plan fragments of one StarRocks query into engine-neutral stage JSON.

usage: stages_from_fragments.py <query dir> <out dir> [--thrift-dir DIR]

<query dir> holds `manifest.json` and `cn<i>/fragment-NNNN.json`, each one
TExecPlanFragmentParams dumped as JSON (a struct is a dict with "__t__", an enum is
{"__t__": name, "__v__": [number]}). <out dir> receives `query.json` and one `stage-NN.json`
per fragment instance; one line per stage is printed to stdout and notes go to stderr.

A worker set is one plan fragment, named F<id of the fragment's root plan node>, and its
workers are the fragment's instances. Every plan node becomes a NODE whose output is an ordered
list of columns; expressions name their input columns by position.

A stage file states no name of its stage: the plan API derives it from the terminal,
`S<exchange>` for a stream sink, whose exchange is the id of the exchange node it sends to, and
`S:result` for the result sink. An exchange source states the worker set that sends on its
exchange ("sender_set") and what the stream sink that feeds it states: its "mode", its "keys"
(a hash only) and its "target_set", the fragment that holds the exchange node.

The script stops with a message on every node, expression, type or set Thrift field it does
not translate. Fields it reads past on purpose are listed in the IGNORED_* tables below.

Two things are written that the plain translation has no word for, each with a note: an
UNPARTITIONED stream sink with more than one destination is a broadcast, and its terminal gets
"mode": "broadcast" (one destination is "gather"); and an inner join's condition beyond its
equalities (other_join_conjuncts) is a filter above the join, over the join's output columns.
So is the condition of a nested-loop join (join_conjuncts).

A join is an inner join, a left semi join, a left outer join, a right semi join, a right anti
join or a null-aware left anti join ("type": "inner", "left_semi", "left", "right_semi",
"right_anti" or "null_aware_left_anti"); its first child probes and its second builds, as
StarRocks runs it. A left semi join's output is its probe's columns, and a right semi join's
and a right anti join's its build's.
A null-aware left anti join is a NOT IN: its output is its probe's columns, it has one key, and
it is a broadcast join.
A left outer join's output is an inner join's with the build's columns nullable. Neither it, a
right semi join, a right anti join nor a null-aware left anti join builds a runtime filter, so
one that the plan gives it is left out with a note.
An inner join's output is its probe's columns, then its build's, and the names are unique: a
build column that has the name of a probe column (the query reads a table twice) is named with
its slot id, "n_name_52", by the project or the exchange source that brings it to the join, and
keeps that name from there on. No other column's name changes.

A NESTLOOP_JOIN_NODE is an inner nested-loop join ("nested_loop_join"): each pair of a row of
its first child, which probes, and a row of its second, which builds. Its output is its probe's
columns, then its build's. It builds no runtime filter, so one that the plan gives it is left
out with a note.

A scan is an HDFS_SCAN_NODE (an Iceberg table) or a FILE_SCAN_NODE (FILES()).
A SELECT_NODE is a filter over its child.
An AGGREGATION_NODE that finalizes functions that do not merge computes final values from raw
rows: its "phase" is "single".
An AGGREGATION_NODE without functions gives its distinct keys ("measures" is empty). It is
"final" where an exchange brings it the keys of such a partial aggregate, whether it finalizes
or not; otherwise "partial" where it does not finalize and "single" where it does.
An INT column is an int32 and a DATE column a date32. An integer literal is an int64, or an
int32 where it is compared with an int32.
The year of a date is an int64, though the frontend types it SMALLINT: a column has the type of
the expression that computes it, so the columns, keys and exchanges that carry a year are int64.
A NULL literal has the type the frontend gives it.
A COMPOUND_NOT is a "not" of its operand: a NOT LIKE is a "not" of a "like".
A cast of an int32 or an int64 that is not a literal to DOUBLE is a "cast" to float64.
A substring of a string from a literal start, at least 1, for a literal length is a "substring".
A count of an expression ("count") counts its values that are not NULL. A count that merges is
a "count_star" over its states, whichever count they are of.

A runtime filter is written where it is local: a join filter that a hash join builds from one of
its build keys for one scan under its probe child, in the same fragment, which applies it to one
of its columns. The join's "runtime_filters" then names the filter id and the position of the
key, and the scan's names the id and the column and states "wait": "build": the scan gives no
row before the join has its build input complete. Every other runtime filter (one with targets
in another fragment, or with a target that is not a scan) is left out with a note that says
why; it would only drop rows that its join drops anyway.
"""

import copy
import datetime
import glob
import json
import math
import os
import re
import sys

DEFAULT_THRIFT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "experimental",
    "starrocks",
    "starrocks",
    "gensrc",
    "thrift",
)

ENUMS = {}
NOTES = []


def die(message):
    sys.exit("stages_from_fragments: error: " + message)


def note(where, message):
    """Print a note once per plan node; `where` starts with the instance's file name."""
    key = (where.partition(" ")[2], message)
    if key not in NOTES:
        NOTES.append(key)
        print(f"stages_from_fragments: note: {where}: {message}", file=sys.stderr)


# ---- Thrift values -------------------------------------------------------------------------


def load_enums(thrift_dir):
    files = sorted(glob.glob(os.path.join(thrift_dir, "*.thrift")))
    if not files:
        die(f"no .thrift files in {thrift_dir} (pass --thrift-dir)")
    for path in files:
        with open(path) as f:
            text = f.read()
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        text = re.sub(r"(//|#)[^\n]*", "", text)
        for match in re.finditer(r"\benum\s+(\w+)\s*\{([^}]*)\}", text):
            values, following = {}, 0
            for item in re.split(r"[,;\n]", match.group(2)):
                item = item.strip()
                if not item:
                    continue
                parsed = re.fullmatch(r"(\w+)(?:\s*=\s*(-?\d+))?", item)
                if not parsed:
                    die(f"{path}: cannot parse '{item}' in enum {match.group(1)}")
                number = (
                    int(parsed.group(2)) if parsed.group(2) is not None else following
                )
                values[number] = parsed.group(1)
                following = number + 1
            if ENUMS.get(match.group(1), values) != values:
                die(f"enum {match.group(1)} is defined twice with different values")
            ENUMS[match.group(1)] = values


def enum_name(value, enum, where):
    if (
        not isinstance(value, dict)
        or value.get("__t__") != enum
        or not isinstance(value.get("__v__"), list)
        or len(value["__v__"]) != 1
    ):
        die(f"{where}: expected a {enum} value, found {short(value)}")
    if enum not in ENUMS or value["__v__"][0] not in ENUMS[enum]:
        die(f"{where}: {enum} has no value {value['__v__'][0]} in the Thrift IDL")
    return ENUMS[enum][value["__v__"][0]]


def short(value):
    text = json.dumps(value, sort_keys=True)
    return text if len(text) <= 160 else text[:157] + "..."


def is_set(value):
    return not (value is None or value is False or value == [] or value == {})


def only(struct, where, used, ignored=()):
    """Stop if `struct` sets a field that is neither translated (`used`) nor in `ignored`."""
    for key, value in struct.items():
        if key == "__t__" or key in used or key in ignored or not is_set(value):
            continue
        die(
            f"{where}: field {struct.get('__t__', '?')}.{key} is set to {short(value)} "
            "and this script does not translate it"
        )


def tree_of(nodes, where):
    """The tree of a pre-order node list whose nodes carry `num_children`."""
    position = 0

    def take():
        nonlocal position
        if position >= len(nodes):
            die(f"{where}: the pre-order list ends before its tree is complete")
        node = nodes[position]
        position += 1
        return node, [take() for _ in range(node["num_children"])]

    root = take()
    if position != len(nodes):
        die(f"{where}: {len(nodes) - position} nodes are left after the tree")
    return root


# ---- types ---------------------------------------------------------------------------------

T_OF = {
    "BIGINT": "int64",
    "INT": "int32",
    "DOUBLE": "float64",
    "DATE": "date32",
    "VARCHAR": "string",
    "CHAR": "string",
    "BOOLEAN": "bool",
}
# TINYINT and SMALLINT: literals only, and a SMALLINT the year of a date.
NARROW_INTS = ("TINYINT", "SMALLINT", "INT")


def primitive(type_desc, where):
    types = type_desc["types"]
    if (
        len(types) != 1
        or enum_name(types[0]["type_"], "TTypeNodeType", where) != "SCALAR"
    ):
        die(f"{where}: a nested type is not supported")
    return enum_name(types[0]["scalar_type"]["type_"], "TPrimitiveType", where)


def column_type(type_desc, where):
    name = primitive(type_desc, where)
    if name not in T_OF:
        die(f"{where}: column type {name} is not supported")
    return T_OF[name]


def loose_types(type_desc, where):
    """The Ts an expression of this StarRocks type may have here. A narrow integer counts as
    int64 because integer literals are int64; an INT is also a column's int32."""
    name = primitive(type_desc, where)
    return ("int64", T_OF.get(name)) if name in NARROW_INTS else (T_OF.get(name),)


# ---- expressions ---------------------------------------------------------------------------

IGNORED_EXPR = {
    "output_scale",
    "has_nullable_child",
    "is_nullable",
    "is_monotonic",
    "is_index_only_filter",
    "vector_opcode",
    "child_type",
    "child_type_desc",
}
COMPARE = {"EQ": "eq", "NE": "ne", "LT": "lt", "LE": "le", "GT": "gt", "GE": "ge"}
ARITHMETIC = {"ADD": "add", "SUBTRACT": "sub", "MULTIPLY": "mul", "DIVIDE": "div"}
LITERAL_FIELD = {
    "INT_LITERAL": "int_literal",
    "FLOAT_LITERAL": "float_literal",
    "DATE_LITERAL": "date_literal",
    "STRING_LITERAL": "string_literal",
    "BOOL_LITERAL": "bool_literal",
}


def expr_kind(node, where):
    return enum_name(node["node_type"], "TExprNodeType", where)


def slot_of(tree, where):
    """The slot id of an expression that is one slot reference, else None."""
    node, kids = tree
    if expr_kind(node, where) != "SLOT_REF" or kids:
        return None
    only(node, where, {"node_type", "type_", "num_children", "slot_ref"}, IGNORED_EXPR)
    return node["slot_ref"]["slot_id"]


def slot_index(cols, slot, where):
    found = [i for i, c in enumerate(cols) if c["slot"] == slot]
    if len(found) != 1:
        die(
            f"{where}: slot {slot} names {len(found)} columns of the input "
            f"(input slots: {[c['slot'] for c in cols]})"
        )
    return found[0]


def number(value, where):
    if (
        isinstance(value, dict)
        and set(value) == {"__t__", "__v__"}
        and len(value["__v__"]) == 1
    ):
        value = value["__v__"][0]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        die(f"{where}: {short(value)} is not a finite number")
    return float(value)


def literal(node, kind, where):
    only(
        node,
        where,
        {"node_type", "type_", "num_children", LITERAL_FIELD[kind]},
        IGNORED_EXPR,
    )
    sr_type = primitive(node["type_"], where)
    value = node[LITERAL_FIELD[kind]]["value"]
    if kind == "INT_LITERAL" and sr_type in NARROW_INTS + ("BIGINT",):
        if isinstance(value, bool) or not isinstance(value, int):
            die(f"{where}: integer literal {short(value)} is not an integer")
        return "int64", value
    if kind == "FLOAT_LITERAL" and sr_type == "DOUBLE":
        return "float64", number(value, where)
    if kind == "DATE_LITERAL" and sr_type == "DATE":
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            die(f"{where}: date literal {short(value)} is not YYYY-MM-DD")
        return (
            "date32",
            (datetime.date.fromisoformat(value) - datetime.date(1970, 1, 1)).days,
        )
    if (
        kind == "STRING_LITERAL"
        and sr_type in ("VARCHAR", "CHAR")
        and isinstance(value, str)
    ):
        return "string", value
    if kind == "BOOL_LITERAL" and sr_type == "BOOLEAN" and isinstance(value, bool):
        return "bool", value
    die(f"{where}: a {kind} of type {sr_type} is not supported")


def int32_literal(expr, t, other, where):
    """(EXPR, T) of one side of a comparison whose other side is a T `other`: an integer
    literal compared with an int32 is an int32 literal."""
    if other != "int32" or t != "int64" or expr["e"] != "lit":
        return expr, t
    if not -(2**31) <= expr["value"] < 2**31:
        die(f"{where}: literal {expr['value']} compared with an int32 is not one")
    return {"e": "lit", "type": "int32", "value": expr["value"]}, "int32"


def translate_expr(tree, cols, where):
    """(EXPR, T, nullable) of a Thrift expression tree over the input columns `cols`."""
    node, kids = tree
    kind = expr_kind(node, where)
    where = f"{where} / {kind}"
    base = {"node_type", "type_", "num_children"}
    function = node["fn_"]["name"]["function_name"] if kind == "FUNCTION_CALL" else None

    def children():
        return [translate_expr(kid, cols, where) for kid in kids]

    def checked(expr, t, nullable):
        if t not in loose_types(node["type_"], where):
            die(
                f"{where}: StarRocks types this {primitive(node['type_'], where)} "
                f"but it translates to {t}"
            )
        return expr, t, nullable

    def need(count):
        if len(kids) != count:
            die(f"{where}: {len(kids)} operands where {count} are expected")

    if kind == "SLOT_REF":
        need(0)
        index = slot_index(cols, slot_of(tree, where), where)
        return checked(
            {"e": "col", "index": index}, cols[index]["type"], cols[index]["nullable"]
        )

    if kind in LITERAL_FIELD:
        need(0)
        t, value = literal(node, kind, where)
        return {"e": "lit", "type": t, "value": value}, t, False

    if kind == "NULL_LITERAL":
        only(node, where, base, IGNORED_EXPR)
        need(0)
        t = column_type(node["type_"], where)
        return {"e": "null", "type": t}, t, True

    if kind == "BINARY_PRED":
        only(node, where, base | {"opcode"}, IGNORED_EXPR)
        need(2)
        opcode = enum_name(node["opcode"], "TExprOpcode", where)
        if opcode not in COMPARE:
            die(f"{where}: comparison {opcode} is not supported")
        (l, lt, ln), (r, rt, rn) = children()
        (l, lt), (r, rt) = int32_literal(l, lt, rt, where), int32_literal(
            r, rt, lt, where
        )
        if lt != rt:
            die(f"{where}: compares {lt} with {rt}")
        return checked(
            {"e": "cmp", "op": COMPARE[opcode], "l": l, "r": r}, "bool", ln or rn
        )

    if kind == "COMPOUND_PRED":
        only(node, where, base | {"opcode"}, IGNORED_EXPR)
        opcode = enum_name(node["opcode"], "TExprOpcode", where)
        negates = opcode == "COMPOUND_NOT" and len(kids) == 1
        if not negates and (
            opcode not in ("COMPOUND_AND", "COMPOUND_OR") or len(kids) < 2
        ):
            die(f"{where}: {opcode} with {len(kids)} operands is not supported")
        parts = children()
        if any(t != "bool" for _, t, _ in parts):
            die(f"{where}: an operand is not a bool")
        if negates:
            return checked({"e": "not", "input": parts[0][0]}, "bool", parts[0][2])
        expr = parts[0][0]
        for part, _, _ in parts[1:]:
            expr = {
                "e": "and" if opcode == "COMPOUND_AND" else "or",
                "l": expr,
                "r": part,
            }
        return checked(expr, "bool", any(n for _, _, n in parts))

    if kind == "ARITHMETIC_EXPR":
        only(node, where, base | {"opcode"}, IGNORED_EXPR)
        need(2)
        opcode = enum_name(node["opcode"], "TExprOpcode", where)
        if opcode not in ARITHMETIC:
            die(f"{where}: arithmetic {opcode} is not supported")
        (l, lt, ln), (r, rt, rn) = children()
        allowed = ("float64",) if opcode == "DIVIDE" else ("int64", "float64")
        if lt != rt or lt not in allowed:
            die(f"{where}: {opcode} of {lt} and {rt} is not supported")
        return checked(
            {"e": "arith", "op": ARITHMETIC[opcode], "l": l, "r": r}, lt, ln or rn
        )

    if kind == "IN_PRED":
        only(node, where, base | {"opcode", "in_predicate"}, IGNORED_EXPR)
        opcode = enum_name(node["opcode"], "TExprOpcode", where)
        if node["in_predicate"]["is_not_in"] or opcode != "FILTER_IN" or len(kids) < 2:
            die(
                f"{where}: {opcode} (not_in={node['in_predicate']['is_not_in']}) with "
                f"{len(kids)} operands is not supported"
            )
        (value, vt, vn), *items = children()
        expr = None
        for item, it, _ in items:
            item, it = int32_literal(item, it, vt, where)
            if it != vt:
                die(f"{where}: compares {vt} with {it}")
            equal = {"e": "cmp", "op": "eq", "l": copy.deepcopy(value), "r": item}
            expr = equal if expr is None else {"e": "or", "l": expr, "r": equal}
        return checked(expr, "bool", vn or any(n for _, _, n in items))

    if kind == "CASE_EXPR" or function == "if":
        if kind == "CASE_EXPR":
            only(node, where, base | {"case_expr"}, IGNORED_EXPR)
            case = node["case_expr"]
            if case["has_case_expr"] or not case["has_else_expr"] or len(kids) % 2 != 1:
                die(f"{where}: only CASE WHEN .. THEN .. ELSE .. END is supported")
        else:
            only(node, where, base | {"fn_"}, IGNORED_EXPR)
            need(3)
        parts = children()
        expr, t, nullable = parts[-1]
        for i in range(len(parts) - 3, -1, -2):
            (when, wt, _), (then, tt, tn) = parts[i], parts[i + 1]
            if wt != "bool" or tt != t:
                die(f"{where}: WHEN is {wt}, THEN is {tt}, ELSE is {t}")
            expr, nullable = {
                "e": "case",
                "when": when,
                "then": then,
                "else": expr,
            }, nullable or tn
        return checked(expr, t, nullable)

    if kind == "CAST_EXPR":
        only(node, where, base | {"opcode", "fn_"}, IGNORED_EXPR)
        need(1)
        target = primitive(node["type_"], where)
        ((expr, t, nullable),) = children()
        if expr["e"] == "lit" and t == "int64" and target in NARROW_INTS + ("BIGINT",):
            return expr, t, nullable
        if expr["e"] == "lit" and t == "int64" and target == "DOUBLE":
            return (
                {"e": "lit", "type": "float64", "value": float(expr["value"])},
                "float64",
                False,
            )
        if T_OF.get(target) == t:
            return expr, t, nullable
        if t in ("int32", "int64") and target == "DOUBLE":
            return (
                {"e": "cast", "type": "float64", "input": expr},
                "float64",
                nullable,
            )
        die(f"{where}: a cast of {t} to {target} is not supported")

    if kind == "CLONE_EXPR":
        # A copy of its operand for a second reader of it: the same value.
        only(node, where, base, IGNORED_EXPR)
        need(1)
        ((expr, t, nullable),) = children()
        return checked(expr, t, nullable)

    if function == "like":
        only(node, where, base | {"fn_"}, IGNORED_EXPR)
        need(2)
        (value, vt, vn), (pattern, pt, _) = children()
        if vt != "string" or pt != "string" or pattern["e"] != "lit":
            die(f"{where}: LIKE of a {vt} and a {pt} that is not a literal")
        # StarRocks escapes with a backslash; the pattern written has no escape character.
        if "\\" in pattern["value"]:
            die(f"{where}: a LIKE pattern with a backslash is not supported")
        return checked(
            {"e": "like", "input": value, "pattern": pattern["value"]}, "bool", vn
        )

    if function in ("is_null_pred", "is_not_null_pred") or kind == "IS_NULL_PRED":
        if kind == "IS_NULL_PRED":
            only(node, where, base | {"is_null_pred"}, IGNORED_EXPR)
            test = "is_not_null" if node["is_null_pred"]["is_not_null"] else "is_null"
        else:
            only(node, where, base | {"fn_"}, IGNORED_EXPR)
            test = function[: -len("_pred")]
        need(1)
        ((expr, _, _),) = children()
        return checked({"e": test, "input": expr}, "bool", False)

    if function == "year":
        only(node, where, base | {"fn_"}, IGNORED_EXPR)
        need(1)
        ((expr, t, nullable),) = children()
        if t != "date32":
            die(f"{where}: the year of a {t} is not supported")
        return checked({"e": "year", "input": expr}, "int64", nullable)

    if function == "substring":
        only(node, where, base | {"fn_"}, IGNORED_EXPR)
        need(3)
        (value, vt, vn), (start, st, _), (length, lt, _) = children()
        if (
            vt != "string"
            or (st, lt) != ("int64", "int64")
            or start["e"] != "lit"
            or length["e"] != "lit"
        ):
            die(
                f"{where}: substring of a {vt} whose start and length are not integer "
                "literals"
            )
        if start["value"] < 1 or length["value"] < 0:
            die(
                f"{where}: substring from {start['value']} for {length['value']} is not "
                "supported"
            )
        return checked(
            {
                "e": "substring",
                "input": value,
                "start": start["value"],
                "length": length["value"],
            },
            "string",
            vn,
        )

    if kind == "FUNCTION_CALL":
        die(f"{where}: function {function} is not supported")
    die(f"{where}: this expression kind is not supported")


def substitute(expr, exprs):
    """`expr` with each column reference replaced by the expression of that position."""
    if expr["e"] == "col":
        return copy.deepcopy(exprs[expr["index"]])
    return {
        k: substitute(v, exprs) if isinstance(v, dict) else v for k, v in expr.items()
    }


def conjunction(parts):
    expr = parts[0]
    for part in parts[1:]:
        expr = {"e": "and", "l": expr, "r": part}
    return expr


# ---- plan nodes ----------------------------------------------------------------------------

# Read past on purpose.
IGNORED_PLAN_NODE = {
    "row_tuples",
    "connector_scan_node",
}
# min_max_conjuncts repeat the conjuncts for row-group pruning; the rest is display text,
# storage credentials and cache settings.
IGNORED_SCAN = {
    "min_max_conjuncts",
    "min_max_tuple_id",
    "sql_predicates",
    "min_max_sql_predicates",
    "cloud_configuration",
    "datacache_options",
}
IGNORED_SCAN_RANGE = {
    "partition_id",
    "modification_time",
    "table_id",
    "record_count",
    "is_first_split",
    "datacache_options",
}
# Execution hints and display text; intermediate_aggr_exprs is checked, not ignored.
# has_outer_join_child has the backend take every input column as nullable; the columns here
# carry the nullability their join gives them.
IGNORED_AGG = {
    "has_outer_join_child",
    "use_streaming_preaggregation",
    "streaming_preaggregation_mode",
    "sql_grouping_keys",
    "sql_aggregate_functions",
    "agg_func_set_version",
    "interpolate_passthrough",
    "enable_pipeline_share_limit",
}
# output_columns names the slots a parent reads; the join here outputs every input column, or
# every probe column for a left semi join. partition_exprs names the probe columns a bucket
# shuffle hashes its inputs on; the sinks that feed the join say the same, and so they do of
# distribution_mode, which is read for a null-aware left anti join only.
IGNORED_JOIN = {
    "is_push_down",
    "sql_join_predicates",
    "build_runtime_filters_from_planner",
    "distribution_mode",
    "partition_exprs",
    "output_columns",
    "enable_partition_hash_join",
}
JOIN_TYPE = {
    "INNER_JOIN": "inner",
    "LEFT_SEMI_JOIN": "left_semi",
    "LEFT_OUTER_JOIN": "left",
    "RIGHT_SEMI_JOIN": "right_semi",
    "RIGHT_ANTI_JOIN": "right_anti",
    "NULL_AWARE_LEFT_ANTI_JOIN": "null_aware_left_anti",
}
# How StarRocks partitions a filter among its drivers and merges it across its nodes. A filter
# written here is the build keys of one join of one worker.
IGNORED_RUNTIME_FILTER = {"build_join_mode", "layout", "runtime_filter_merge_nodes"}
# The key types the engine builds a runtime filter from.
FILTER_KEY_TYPES = ("int64", "int32", "date32", "string")
# per_pipeline lets each pipeline keep its own first rows; a top-N that keeps the first rows of
# them all returns no row that this one would drop from the query's result.
# has_outer_join_child is the nullability hint that IGNORED_AGG reads past.
IGNORED_SORT = {
    "has_outer_join_child",
    "sql_sort_keys",
    "late_materialization",
    "enable_parallel_merge",
    "parallel_merge_late_materialize_mode",
    "per_pipeline",
}
IGNORED_EXCHANGE = {"enable_parallel_merge", "parallel_merge_late_materialize_mode"}
# The fragment's own input partitioning; the sinks that feed it say the same.
IGNORED_FRAGMENT = {"partition"}


def public(cols):
    return [
        {"name": c["name"], "type": c["type"], "nullable": c["nullable"]} for c in cols
    ]


def column(name, t, nullable, slot, role=None):
    return {"name": name, "type": t, "nullable": nullable, "slot": slot, "role": role}


def check_names(cols, where):
    names = [c["name"] for c in cols]
    if len(set(names)) != len(names):
        die(f"{where}: output column names are not unique: {names}")
    slots = [c["slot"] for c in cols if c["slot"] is not None]
    if len(set(slots)) != len(slots):
        die(f"{where}: output slots are not unique: {slots}")


def rename(node, index, name, where):
    """Name output column `index` of a NODE `name`, in the project or the exchange source that
    names it."""
    if node["op"] in ("filter", "sort", "top_n"):
        rename(node["input"], index, name, where)
    elif node["op"] in ("project", "exchange_source"):
        node["columns"][index]["name"] = name
    else:
        die(f"{where}: a column of a {node['op']} cannot be named {name}")


def ids_below(tree):
    """The ids of a plan node and of the nodes under it."""
    node, kids = tree
    return {node["node_id"]}.union(*(ids_below(kid) for kid in kids))


def sort_keys(info, cols, where):
    only(
        info,
        where,
        {"ordering_exprs", "is_asc_order", "nulls_first", "sort_tuple_slot_exprs"},
    )
    exprs, ascending, nulls_first = (
        info["ordering_exprs"],
        info["is_asc_order"],
        info["nulls_first"],
    )
    if not exprs or not len(exprs) == len(ascending) == len(nulls_first):
        die(f"{where}: sort info lists do not agree in length")
    keys = []
    for i, expr in enumerate(exprs):
        slot = slot_of(tree_of(expr["nodes"], where), where)
        if slot is None:
            die(f"{where}: sort key {i} is not a plain column")
        keys.append(
            {
                "column": slot_index(cols, slot, where),
                "desc": not ascending[i],
                "nulls_first": nulls_first[i],
            }
        )
    return keys


class Instance:
    def __init__(self, query_dir, entry):
        self.file = entry["file"]
        match = re.fullmatch(r"cn(\d+)", entry["cn"])
        if not match:
            die(f"{self.file}: cannot read a CN index from '{entry['cn']}'")
        self.cn = int(match.group(1))
        with open(os.path.join(query_dir, self.file + ".json")) as f:
            top = json.load(f)
        if top.get("__t__") != "TExecPlanFragmentParams":
            die(f"{self.file}: not a TExecPlanFragmentParams")
        self.fragment, self.params = top["fragment"], top["params"]
        self.backend_num = top["backend_num"]
        if self.backend_num != entry["backend_num"]:
            die(f"{self.file}: backend_num differs from the manifest")
        self.id = (
            self.params["fragment_instance_id"]["hi"],
            self.params["fragment_instance_id"]["lo"],
        )
        self.query_id = (self.params["query_id"]["hi"], self.params["query_id"]["lo"])
        self.sender_id = self.params["sender_id"]
        self.destinations = [
            (d["fragment_instance_id"]["hi"], d["fragment_instance_id"]["lo"])
            for d in self.params["destinations"] or []
        ]
        only(
            self.fragment,
            self.file,
            {"plan", "output_exprs", "output_sink"},
            IGNORED_FRAGMENT,
        )
        if is_set(self.params.get("node_to_per_driver_seq_scan_ranges")):
            die(f"{self.file}: per-driver scan ranges are not supported")
        self.plan = tree_of(self.fragment["plan"]["nodes"], self.file)
        self.nodes = {n["node_id"]: n for n in self.fragment["plan"]["nodes"]}
        self.root_id = self.fragment["plan"]["nodes"][0]["node_id"]
        self.exchange_ids = [
            n["node_id"]
            for n in self.fragment["plan"]["nodes"]
            if enum_name(n["node_type"], "TPlanNodeType", self.file) == "EXCHANGE_NODE"
        ]
        self.slots = {}
        for slot in top["desc_tbl"]["slot_descriptors"]:
            self.slots.setdefault(slot["parent"], []).append(slot)
        self.tuple_table = {
            t["id"]: t.get("table_id") for t in top["desc_tbl"]["tuple_descriptors"]
        }
        self.table_name = {
            t["id"]: t["table_name"] for t in top["desc_tbl"]["table_descriptors"] or []
        }
        self.scans_read = set()

    def tuple_slots(self, tuple_id, where):
        if tuple_id not in self.slots:
            die(f"{where}: tuple {tuple_id} has no slot descriptors")
        return self.slots[tuple_id]


class Translator:
    """Translates the plan of one fragment instance. `exchange_input(node id)` gives
    (sender set name, sender instance count, sender output columns, sender sink, sender NODE,
    sender terminal).
    """

    def __init__(self, instance, exchange_input):
        self.inst = instance
        self.exchange_input = exchange_input
        self.trees = {}  # plan node id -> its Thrift tree
        self.scans = {}  # plan node id of a scan -> (NODE, cols)
        # plan node id of a scan -> {id of a filter written on it: plan node id of its join}
        self.written = {}
        # The ids of the filters that the joins of this fragment build, written or not.
        self.built_here = set()

    def node(self, tree):
        node, kids = tree
        kind = enum_name(node["node_type"], "TPlanNodeType", self.inst.file)
        where = f"{self.inst.file} node {node['node_id']} ({kind})"
        self.trees[node["node_id"]] = tree
        handlers = {
            "HDFS_SCAN_NODE": ("hdfs_scan_node", self.scan, 0),
            "FILE_SCAN_NODE": ("file_scan_node", self.file_scan, 0),
            "PROJECT_NODE": ("project_node", self.project, 1),
            "AGGREGATION_NODE": ("agg_node", self.aggregate, 1),
            "HASH_JOIN_NODE": ("hash_join_node", self.join, 2),
            "NESTLOOP_JOIN_NODE": ("nestloop_join_node", self.nested_loop_join, 2),
            "SORT_NODE": ("sort_node", self.sort, 1),
            "SELECT_NODE": ("select_node", self.select, 1),
            "EXCHANGE_NODE": ("exchange_node", self.exchange, 0),
        }
        if kind not in handlers:
            die(f"{where}: this plan node kind is not supported")
        field, handler, arity = handlers[kind]
        only(
            node,
            where,
            {
                "node_id",
                "node_type",
                "num_children",
                "limit",
                "nullable_tuples",
                "conjuncts",
                "probe_runtime_filters",
                "local_rf_waiting_set",
                field,
            },
            IGNORED_PLAN_NODE,
        )
        # A limit is the row count of a top-N; sort() and exchange() read it.
        if node["limit"] != -1 and kind not in ("SORT_NODE", "EXCHANGE_NODE"):
            die(f"{where}: limit {node['limit']} is not supported")
        # Only a join has nullable tuples; join() checks that they are a left outer join's.
        if any(node["nullable_tuples"]) and kind != "HASH_JOIN_NODE":
            die(f"{where}: nullable tuples are not supported on this node kind")
        if len(kids) != arity or node.get(field) is None:
            die(f"{where}: {len(kids)} children or a missing {field}")
        out, cols = handler(node, node[field], [self.node(kid) for kid in kids], where)
        if arity == 0 and out["op"] == "scan":
            self.scans[node["node_id"]] = (out, cols)
        if node.get("conjuncts"):
            if kind == "EXCHANGE_NODE" or kind == "SORT_NODE" or kind == "PROJECT_NODE":
                die(f"{where}: conjuncts on this node kind are not supported")
            out = self.filter(node["conjuncts"], out, cols, where)
        check_names(cols, where)
        return out, cols

    def filter(self, conjuncts, out, cols, where):
        parts = []
        for i, conjunct in enumerate(conjuncts):
            at = f"{where} conjunct {i}"
            expr, t, _ = translate_expr(tree_of(conjunct["nodes"], at), cols, at)
            if t != "bool":
                die(f"{at}: a {t}, not a bool")
            parts.append(expr)
        return {"op": "filter", "input": out, "predicate": conjunction(parts)}

    def scan(self, node, scan, _, where):
        inst = self.inst
        only(scan, where, {"tuple_id", "table_name"}, IGNORED_SCAN)
        tuple_id = scan["tuple_id"]
        if node["row_tuples"] != [tuple_id]:
            die(
                f"{where}: row_tuples {node['row_tuples']} is not the scan tuple {tuple_id}"
            )
        table = scan["table_name"]
        if inst.table_name.get(inst.tuple_table.get(tuple_id)) != table:
            die(f"{where}: tuple {tuple_id} does not belong to table {table}")
        cols = []
        for slot in inst.tuple_slots(tuple_id, where):
            if not slot["col_name"]:
                die(f"{where}: slot {slot['id']} has no column name")
            cols.append(
                column(
                    slot["col_name"],
                    column_type(
                        slot["slot_type"], f"{where} column {slot['col_name']}"
                    ),
                    slot["is_nullable"],
                    slot["id"],
                )
            )
        ranges = inst.params["per_node_scan_ranges"].get(str(node["node_id"]))
        if ranges is None:
            die(f"{where}: no scan ranges for this node")
        inst.scans_read.add(str(node["node_id"]))
        splits = []
        for i, entry in enumerate(ranges):
            at = f"{where} scan range {i}"
            only(entry, at, {"scan_range", "empty", "has_more", "volume_id"})
            if entry.get("has_more"):
                die(f"{at}: has_more is set, so the scan ranges are incomplete")
            only(entry["scan_range"], at, {"hdfs_scan_range"})
            hdfs = entry["scan_range"]["hdfs_scan_range"]
            if entry.get("empty"):
                if hdfs is not None:
                    die(f"{at}: an empty entry holds a scan range")
                continue
            if hdfs is None:
                die(f"{at}: no HDFS scan range")
            only(
                hdfs,
                at,
                {
                    "offset",
                    "length",
                    "full_path",
                    "file_format",
                    "file_length",
                    "partition_value",
                },
                IGNORED_SCAN_RANGE,
            )
            only(hdfs.get("partition_value") or {}, at, set())
            if enum_name(hdfs["file_format"], "THdfsFileFormat", at) != "PARQUET":
                die(f"{at}: the file is not Parquet")
            match = re.fullmatch(r"file:(?://)?(/[^/].*)", hdfs["full_path"] or "")
            if not match:
                die(f"{at}: '{hdfs['full_path']}' is not a local file: path")
            offset, length = hdfs["offset"], hdfs["length"]
            if offset < 0 or length <= 0 or offset + length > hdfs["file_length"]:
                die(
                    f"{at}: bytes {offset}+{length} lie outside the file of {hdfs['file_length']}"
                )
            splits.append({"path": match.group(1), "offset": offset, "length": length})
        return {
            "op": "scan",
            "table": table,
            "columns": public(cols),
            "splits": splits,
        }, cols

    def file_scan(self, node, scan, _, where):
        """A scan of FILES(): one broker scan range that lists the files, each read whole or in
        part, and names the file column each column of the scan's tuple is read from."""
        inst = self.inst
        only(scan, where, {"tuple_id"}, {"enable_pipeline_load"})
        tuple_id = scan["tuple_id"]
        if node["row_tuples"] != [tuple_id]:
            die(
                f"{where}: row_tuples {node['row_tuples']} is not the scan tuple {tuple_id}"
            )
        ranges = inst.params["per_node_scan_ranges"].get(str(node["node_id"]))
        if ranges is None:
            die(f"{where}: no scan ranges for this node")
        inst.scans_read.add(str(node["node_id"]))
        if len(ranges) != 1:
            die(f"{where}: {len(ranges)} scan ranges, not the one of a FILES() scan")
        only(ranges[0], where, {"scan_range"})
        only(ranges[0]["scan_range"], where, {"broker_scan_range"})
        broker = ranges[0]["scan_range"]["broker_scan_range"]
        if broker is None:
            die(f"{where}: no broker scan range")
        only(broker, where, {"ranges", "params"}, {"broker_addresses"})
        params = broker["params"]
        if params["dest_tuple_id"] != tuple_id:
            die(f"{where}: the scan range fills tuple {params['dest_tuple_id']}")
        if params.get("use_broker"):
            die(f"{where}: the scan reads through a broker")
        source = {
            slot["id"]: slot for slot in inst.tuple_slots(params["src_tuple_id"], where)
        }
        cols = []
        for slot in inst.tuple_slots(tuple_id, where):
            name = slot["col_name"]
            if not name:
                die(f"{where}: slot {slot['id']} has no column name")
            at = f"{where} column {name}"
            expr = (params["expr_of_dest_slot"] or {}).get(str(slot["id"]))
            ref = (
                expr["nodes"][0].get("slot_ref")
                if expr and len(expr["nodes"]) == 1
                else None
            )
            if not ref or ref["tuple_id"] != params["src_tuple_id"]:
                die(f"{at}: it is not read from a file column as it is")
            from_file = source.get(ref["slot_id"])
            if from_file is None or from_file["col_name"] != name:
                die(f"{at}: it is read from another file column")
            t = column_type(slot["slot_type"], at)
            if column_type(from_file["slot_type"], at) != t:
                die(f"{at}: the file column has another type")
            cols.append(column(name, t, slot["is_nullable"], slot["id"]))
        splits, tables = [], set()
        for i, entry in enumerate(broker["ranges"]):
            at = f"{where} file {i}"
            only(
                entry,
                at,
                {"path", "start_offset", "size", "file_size", "format_type"},
                {"file_type", "splittable", "num_of_columns_from_file"},
            )
            if (
                enum_name(entry["format_type"], "TFileFormatType", at)
                != "FORMAT_PARQUET"
            ):
                die(f"{at}: the file is not Parquet")
            match = re.fullmatch(r"file:(?://)?(/[^/].*)", entry["path"] or "")
            if not match:
                die(f"{at}: '{entry['path']}' is not a local file: path")
            offset, length = entry["start_offset"], entry["size"]
            if offset < 0 or length <= 0 or offset + length > entry["file_size"]:
                die(
                    f"{at}: bytes {offset}+{length} lie outside the file of {entry['file_size']}"
                )
            tables.add(os.path.basename(os.path.dirname(match.group(1))))
            splits.append({"path": match.group(1), "offset": offset, "length": length})
        if len(tables) != 1:
            die(f"{where}: the files are in {len(tables)} folders, not one table's")
        return {
            "op": "scan",
            "table": tables.pop(),
            "columns": public(cols),
            "splits": splits,
        }, cols

    def project(self, node, project, inputs, where):
        ((child, cols),) = inputs
        only(project, where, {"slot_map", "common_slot_map"})
        # A common slot is a sub-expression the slot map names by slot; it is written out
        # again wherever it is used. `scope` is the input columns, then the common slots.
        scope = list(cols)
        inlined = [{"e": "col", "index": i} for i in range(len(cols))]
        pending = dict(project.get("common_slot_map") or {})
        while pending:
            known = {c["slot"] for c in scope}
            ready = [
                slot
                for slot in sorted(pending, key=int)
                if all(
                    n["slot_ref"]["slot_id"] in known
                    for n in pending[slot]["nodes"]
                    if n.get("slot_ref")
                )
            ]
            if not ready:
                die(
                    f"{where}: common slots {sorted(pending)} read slots that nothing defines"
                )
            for slot in ready:
                at = f"{where} common slot {slot}"
                expr, t, nullable = translate_expr(
                    tree_of(pending.pop(slot)["nodes"], at), scope, at
                )
                inlined.append(substitute(expr, inlined))
                scope.append(column(f"common_{slot}", t, nullable, int(slot)))
        out_cols, columns = [], []
        for slot in sorted(project["slot_map"], key=int):
            at = f"{where} slot {slot}"
            expr, t, nullable = translate_expr(
                tree_of(project["slot_map"][slot]["nodes"], at), scope, at
            )
            expr = substitute(expr, inlined)
            name = cols[expr["index"]]["name"] if expr["e"] == "col" else f"expr_{slot}"
            columns.append({"name": name, "expr": expr})
            out_cols.append(column(name, t, nullable, int(slot)))
        if not columns:
            die(f"{where}: the projection has no columns")
        return {"op": "project", "input": child, "columns": columns}, out_cols

    def aggregate(self, node, agg, inputs, where):
        ((child, cols),) = inputs
        only(
            agg,
            where,
            {
                "grouping_exprs",
                "aggregate_functions",
                "intermediate_tuple_id",
                "output_tuple_id",
                "need_finalize",
                "intermediate_aggr_exprs",
            },
            IGNORED_AGG,
        )
        functions = []
        for i, function in enumerate(agg["aggregate_functions"]):
            at = f"{where} aggregate {i}"
            call, args = tree_of(function["nodes"], at)
            if expr_kind(call, at) != "AGG_EXPR":
                die(f"{at}: not an aggregate call")
            only(
                call,
                at,
                {"node_type", "type_", "num_children", "agg_expr", "fn_"},
                IGNORED_EXPR,
            )
            name = call["fn_"]["name"]["function_name"]
            if (
                name not in ("sum", "avg", "count", "min", "max")
                or call["fn_"]["aggregate_fn"]["is_distinct"]
            ):
                die(
                    f"{at}: aggregate function {name} (or its DISTINCT form) is not supported"
                )
            functions.append((name, call["agg_expr"]["is_merge_agg"], args, at))
        keys = [tree_of(g["nodes"], where) for g in agg["grouping_exprs"] or []]
        merges = {merge for _, merge, _, _ in functions}
        if not functions:
            # The distinct keys. No function says whether it merges, so the input does: the
            # aggregate is final where an exchange brings it the keys of a partial one, also
            # where it does not finalize (an aggregate above it reads its keys): a partial
            # aggregate gives a key once a batch, and that one counts each key once.
            if not keys:
                die(f"{where}: an aggregate without keys and measures is not supported")
            finalizes = agg["need_finalize"]
            out_tuple = agg["output_tuple_id" if finalizes else "intermediate_tuple_id"]
            if self.partial_keys(child):
                phase = "final"
            else:
                phase = "single" if finalizes else "partial"
        elif merges == {False} and not agg["need_finalize"]:
            phase, out_tuple = "partial", agg["intermediate_tuple_id"]
        elif merges == {True} and agg["need_finalize"]:
            phase, out_tuple = "final", agg["output_tuple_id"]
        elif merges == {False}:
            # Final values from raw rows, in one phase.
            phase, out_tuple = "single", agg["output_tuple_id"]
        else:
            die(
                f"{where}: merge={sorted(merges)} with need_finalize={agg['need_finalize']} "
                "is not a partial, a final or a one-phase aggregate"
            )
        out_slots = [s["id"] for s in self.inst.tuple_slots(out_tuple, where)]
        if node["row_tuples"] != [out_tuple] or len(out_slots) != len(keys) + len(
            functions
        ):
            die(
                f"{where}: tuple {out_tuple} does not have one slot per key and measure"
            )
        for i, expr in enumerate(agg.get("intermediate_aggr_exprs") or []):
            if (
                slot_of(tree_of(expr["nodes"], where), where)
                != out_slots[len(keys) + i]
            ):
                die(
                    f"{where}: intermediate_aggr_exprs[{i}] is not slot {out_slots[len(keys) + i]}"
                )
        measure_slots = out_slots[len(keys) :]
        if phase == "final":
            return self.final(
                child, cols, keys, functions, out_slots, measure_slots, where
            )
        return self.from_rows(
            child, cols, keys, functions, out_slots, measure_slots, phase, where
        )

    def partial_keys(self, child):
        """Whether `child` is an exchange fed by a partial aggregate without measures."""
        if child["op"] != "exchange_source":
            return False
        sender = self.exchange_input(child["exchange"])[4]
        return (
            sender["op"] == "aggregate"
            and sender["phase"] == "partial"
            and not sender["measures"]
        )

    def from_rows(
        self, child, cols, keys, functions, out_slots, measure_slots, phase, where
    ):
        """A partial or a one-phase aggregate: its measures read the input's rows."""
        # Each key and each measure argument, as an expression over the input.
        wanted = [
            translate_expr(key, cols, f"{where} key {i}") + (None,)
            for i, key in enumerate(keys)
        ]
        measures = []
        for (name, _, args, at), slot in zip(functions, measure_slots):
            if name == "count" and not args:
                measures.append(("count_star", None, f"count_{slot}"))
                continue
            if len(args) != 1:
                die(f"{at}: {name} takes one argument")
            expr, t, nullable = translate_expr(args[0], cols, at)
            if t not in (("float64",) if name == "avg" else ("int64", "float64")):
                die(f"{at}: {name} of a {t} is not supported")
            measures.append((name, len(wanted), f"{name}_{slot}"))
            wanted.append((expr, t, nullable, f"{name}_{slot}_arg"))
        if all(expr["e"] == "col" for expr, _, _, _ in wanted):
            position = [expr["index"] for expr, _, _, _ in wanted]
            typed = [
                (cols[i]["name"], t, nullable)
                for i, (_, t, nullable, _) in zip(position, wanted)
            ]
        else:
            # The engine's measures read a column, so a projection computes the arguments.
            columns, typed, position = [], [], []
            for expr, t, nullable, arg_name in wanted:
                same = [i for i, c in enumerate(columns) if c["expr"] == expr]
                if same and arg_name is not None:
                    position.append(same[0])
                    continue
                name = cols[expr["index"]]["name"] if expr["e"] == "col" else arg_name
                if name is None:
                    name = f"key_{out_slots[len(columns)]}"
                if any(c["name"] == name for c in columns):
                    name = f"{name}_{len(columns)}"
                position.append(len(columns))
                columns.append({"name": name, "expr": expr})
                typed.append((name, t, nullable))
            if child["op"] == "project":
                inner = [c["expr"] for c in child["columns"]]
                columns = [
                    {"name": c["name"], "expr": substitute(c["expr"], inner)}
                    for c in columns
                ]
                child = child["input"]
            child = {"op": "project", "input": child, "columns": columns}
        key_positions = position[: len(keys)]
        out_cols = [
            column(typed[i][0], typed[i][1], typed[i][2], out_slots[i])
            for i in range(len(keys))
        ]
        out_measures = []
        for (fn, at_wanted, name), slot in zip(measures, measure_slots):
            if fn == "count_star":
                out_measures.append({"fn": fn, "column": 0, "name": name})
                out_cols.append(column(name, "int64", False, slot))
                continue
            out_measures.append({"fn": fn, "column": position[at_wanted], "name": name})
            if fn == "count":
                out_cols.append(column(name, "int64", False, slot))
            elif fn != "avg":
                out_cols.append(column(name, wanted[at_wanted][1], True, slot))
            else:
                out_cols.append(column(name, "float64", True, slot))
                if phase == "partial":
                    out_cols.append(
                        column(name + ".count", "int64", False, None, "avg_count")
                    )
        return {
            "op": "aggregate",
            "input": child,
            "phase": phase,
            "keys": key_positions,
            "measures": out_measures,
        }, out_cols

    def final(self, child, cols, keys, functions, out_slots, measure_slots, where):
        out_cols = []
        for i, key in enumerate(keys):
            slot = slot_of(key, where)
            if slot is None or slot_index(cols, slot, where) != i:
                die(f"{where}: key {i} of a final aggregate must be input column {i}")
            out_cols.append(
                column(
                    cols[i]["name"], cols[i]["type"], cols[i]["nullable"], out_slots[i]
                )
            )
        measures, expected = [], len(keys)
        for (name, _, args, at), slot in zip(functions, measure_slots):
            state = slot_of(args[0], at) if len(args) == 1 else None
            if state is None:
                die(
                    f"{at}: the argument of a merging aggregate must be one state column"
                )
            at_input = slot_index(cols, state, at)
            if at_input != expected:
                die(
                    f"{at}: its state is input column {at_input}, not {expected}; the states "
                    "must follow the keys in measure order"
                )
            state_type = cols[at_input]["type"]
            if name == "avg":
                paired = (
                    at_input + 1 < len(cols)
                    and cols[at_input + 1]["role"] == "avg_count"
                )
                if state_type != "float64" or not paired:
                    die(
                        f"{at}: the avg state is not a float64 sum followed by its count"
                    )
                fn, t, nullable, width = "avg", "float64", True, 2
            elif name == "count":
                if state_type != "int64":
                    die(f"{at}: the count state is a {state_type}")
                fn, t, nullable, width = "count_star", "int64", False, 1
            else:
                if state_type not in ("int64", "float64") or cols[at_input]["role"]:
                    die(f"{at}: the {name} state is a {state_type}")
                fn, t, nullable, width = name, state_type, True, 1
            measures.append({"fn": fn, "column": at_input, "name": f"{name}_{slot}"})
            out_cols.append(column(f"{name}_{slot}", t, nullable, slot))
            expected += width
        if expected != len(cols):
            die(
                f"{where}: the input has {len(cols)} columns but keys and states cover {expected}"
            )
        return {
            "op": "aggregate",
            "input": child,
            "phase": "final",
            "keys": list(range(len(keys))),
            "measures": measures,
        }, out_cols

    def join(self, node, join, inputs, where):
        (probe, probe_cols), (build, build_cols) = inputs
        only(
            join,
            where,
            {
                "join_op",
                "eq_join_conjuncts",
                "other_join_conjuncts",
                "build_runtime_filters",
            },
            IGNORED_JOIN,
        )
        join_op = enum_name(join["join_op"], "TJoinOp", where)
        if join_op not in JOIN_TYPE:
            die(f"{where}: a {join_op} is not supported")
        kind = JOIN_TYPE[join_op]
        # A left outer join fills its build's tuples, the last of its row, with NULLs.
        filled = [i for i, nullable in enumerate(node["nullable_tuples"]) if nullable]
        row = len(node["nullable_tuples"])
        build_row = len(self.trees[node["node_id"]][1][1][0]["row_tuples"])
        if filled != (list(range(row - build_row, row)) if kind == "left" else []):
            die(
                f"{where}: nullable tuples {node['nullable_tuples']} are not those of a "
                f"{kind} join"
            )
        probe_keys, build_keys, build_slots = [], [], []
        for i, condition in enumerate(join["eq_join_conjuncts"]):
            at = f"{where} condition {i}"
            only(condition, at, {"left", "right", "opcode"})
            if enum_name(condition["opcode"], "TExprOpcode", at) != "EQ":
                die(f"{at}: only '=' is supported")
            left = slot_of(tree_of(condition["left"]["nodes"], at), at)
            right = slot_of(tree_of(condition["right"]["nodes"], at), at)
            if left is None or right is None:
                die(f"{at}: a join key is not a plain column")
            probe_keys.append(slot_index(probe_cols, left, at))
            build_keys.append(slot_index(build_cols, right, at))
            build_slots.append(right)
            if probe_cols[probe_keys[-1]]["type"] != build_cols[build_keys[-1]]["type"]:
                die(f"{at}: the key types differ")
        if not probe_keys:
            die(f"{where}: a join without an equality is not supported")
        if kind == "null_aware_left_anti":
            if len(probe_keys) != 1:
                die(f"{where}: a {kind} join with more than one key is not supported")
            # A build key that is NULL empties the output of every worker, so each reads them
            # all.
            mode = enum_name(join["distribution_mode"], "TJoinDistributionMode", where)
            if mode != "BROADCAST":
                die(f"{where}: a {kind} join that is {mode} is not supported")
        out = {
            "op": "join",
            "type": kind,
            "probe": probe,
            "build": build,
            "probe_keys": probe_keys,
            "build_keys": build_keys,
        }
        filters = self.runtime_filters(
            node, join, kind, build_cols, build_keys, build_slots, where
        )
        if filters:
            out["runtime_filters"] = filters
        cols = [] if kind in ("right_semi", "right_anti") else copy.deepcopy(probe_cols)
        if kind not in ("left_semi", "null_aware_left_anti"):
            taken = {c["name"] for c in cols}
            for i, c in enumerate(copy.deepcopy(build_cols)):
                if c["name"] in taken:
                    note(where, f"build column {c['name']} is named with its slot id")
                    c["name"] = f"{c['name']}_{c['slot']}"
                    rename(build, i, c["name"], where)
                c["nullable"] = c["nullable"] or kind == "left"
                cols.append(c)
        if join.get("other_join_conjuncts"):
            # Only for an inner join does a filter above it keep the rows the join would: a
            # semi join's output has the columns of one side only for the filter to read, and
            # a left outer join returns the probe rows that the condition leaves without a
            # match.
            if kind != "inner":
                die(
                    f"{where}: a {kind} join's condition beyond its equalities is not "
                    "supported"
                )
            note(
                where,
                "the join's condition beyond its equalities is written as a filter above "
                "the join",
            )
            out = self.filter(
                join["other_join_conjuncts"], out, cols, f"{where} other join"
            )
        return out, cols

    def nested_loop_join(self, node, join, inputs, where):
        (probe, probe_cols), (build, build_cols) = inputs
        only(
            join,
            where,
            {"join_op", "join_conjuncts", "build_runtime_filters"},
            {"sql_join_conjuncts"},
        )
        join_op = enum_name(join["join_op"], "TJoinOp", where)
        if join_op != "INNER_JOIN":
            die(f"{where}: a {join_op} is not supported")
        self.runtime_filters(node, join, "nested-loop", build_cols, [], [], where)
        out = {"op": "nested_loop_join", "probe": probe, "build": build}
        cols = copy.deepcopy(probe_cols) + copy.deepcopy(build_cols)
        if join.get("join_conjuncts"):
            note(where, "the join's condition is written as a filter above the join")
            out = self.filter(join["join_conjuncts"], out, cols, f"{where} join")
        return out, cols

    def runtime_filters(
        self, node, join, kind, build_cols, build_keys, build_slots, where
    ):
        """The local runtime filters a join builds, as its "runtime_filters"; each is also
        written on the scan that applies it. The others are left out with a note."""
        probe_ids = ids_below(self.trees[node["node_id"]][1][0])
        filters = []
        for description in join.get("build_runtime_filters") or []:
            filter_id = description["filter_id"]
            at = f"{where} runtime filter {filter_id}"
            self.built_here.add(filter_id)
            local = (
                f"a {kind.replace('_', ' ')} join builds none"
                if kind
                in (
                    "left",
                    "right_semi",
                    "right_anti",
                    "null_aware_left_anti",
                    "nested-loop",
                )
                else self.local_filter(
                    description, probe_ids, build_cols, build_keys, build_slots, at
                )
            )
            if isinstance(local, str):
                note(where, f"runtime filter {filter_id} is left out: {local}")
                continue
            only(
                description,
                at,
                {
                    "filter_id",
                    "build_expr",
                    "expr_order",
                    "plan_node_id_to_target_expr",
                    "filter_type",
                    "build_plan_node_id",
                },
                IGNORED_RUNTIME_FILTER,
            )
            if description["build_plan_node_id"] != node["node_id"]:
                die(
                    f"{at}: it names join {description['build_plan_node_id']} as its builder"
                )
            scan, column, key = local
            self.scans[scan][0].setdefault("runtime_filters", []).append(
                {"id": filter_id, "column": column, "wait": "build"}
            )
            self.written.setdefault(scan, {})[filter_id] = node["node_id"]
            filters.append({"id": filter_id, "key": key})
        return filters

    def local_filter(
        self, description, probe_ids, build_cols, build_keys, build_slots, at
    ):
        """(plan node id of the scan, its column, the position of the join key) of a runtime
        filter that a stage can state, else why it cannot."""
        if description.get("has_remote_targets"):
            return "it has targets in other fragments"
        if (
            description.get("filter_type") is None
            or enum_name(description["filter_type"], "TRuntimeFilterBuildType", at)
            != "JOIN_FILTER"
        ):
            return "it is not a join filter"
        key = description.get("expr_order")
        built = slot_of(tree_of(description["build_expr"]["nodes"], at), at)
        if (
            key is None
            or not 0 <= key < len(build_slots)
            or built is None
            or built != build_slots[key]
        ):
            return "its build expression is not the build key of the equality it names"
        targets = description.get("plan_node_id_to_target_expr") or {}
        if len(targets) != 1:
            return f"it has {len(targets)} targets"
        ((target, expr),) = targets.items()
        target = int(target)
        if target not in self.scans or target not in probe_ids:
            return (
                f"its target, node {target}, is not a scan under the join's probe child"
            )
        cols = self.scans[target][1]
        slot = slot_of(tree_of(expr["nodes"], at), at)
        column = [i for i, c in enumerate(cols) if c["slot"] == slot]
        if slot is None or len(column) != 1:
            return f"its target expression is not a column of the scan, node {target}"
        key_type = build_cols[build_keys[key]]["type"]
        if key_type not in FILTER_KEY_TYPES or cols[column[0]]["type"] != key_type:
            return (
                f"its key is a {key_type} and its target a {cols[column[0]]['type']}, "
                f"not one of {', '.join(FILTER_KEY_TYPES)} on both sides"
            )
        return target, column[0], key

    def unwritten_filters(self):
        """Notes on the runtime filters that the nodes of the fragment apply or wait for and
        that are not written."""
        for node in self.inst.fragment["plan"]["nodes"]:
            kind = enum_name(node["node_type"], "TPlanNodeType", self.inst.file)
            where = f"{self.inst.file} node {node['node_id']} ({kind})"
            written = self.written.get(node["node_id"], {})
            probes = {d["filter_id"] for d in node.get("probe_runtime_filters") or []}
            remote = sorted(probes - set(written) - self.built_here)
            if remote:
                note(
                    where,
                    f"runtime filter probes {remote} are left out: a join of another "
                    "fragment builds them",
                )
            local = sorted((probes & self.built_here) - set(written))
            if local:
                note(
                    where,
                    f"runtime filter probes {local} are left out, as the notes of the joins "
                    "that build them say",
                )
            waited = set(node.get("local_rf_waiting_set") or [])
            unbuilt = sorted(waited - set(written.values()))
            if unbuilt:
                note(
                    where,
                    f"local_rf_waiting_set names joins {unbuilt}, whose runtime filters "
                    "for this node are left out",
                )

    def select(self, node, select, inputs, where):
        """A carrier of conjuncts: its child, which node() then filters."""
        only(select, where, set())
        return inputs[0]

    def sort(self, node, sort, inputs, where):
        ((child, cols),) = inputs
        only(
            sort,
            where,
            {
                "sort_info",
                "use_top_n",
                "offset",
                "ordering_exprs",
                "is_asc_order",
                "nulls_first",
                "sort_tuple_slot_exprs",
                "partition_limit",
                "topn_type",
            },
            IGNORED_SORT,
        )
        top_n = bool(sort.get("use_top_n"))
        if top_n != (node["limit"] != -1):
            die(
                f"{where}: limit {node['limit']} with use_top_n={top_n} is not supported"
            )
        if top_n and enum_name(sort["topn_type"], "TTopNType", where) != "ROW_NUMBER":
            die(f"{where}: a top-N by rank is not supported")
        if sort.get("offset") not in (None, 0) or sort.get("partition_limit") not in (
            None,
            -1,
        ):
            die(f"{where}: an offset or a partition limit is not supported")
        info = sort["sort_info"]
        for key in (
            "ordering_exprs",
            "is_asc_order",
            "nulls_first",
            "sort_tuple_slot_exprs",
        ):
            if sort.get(key) is not None and sort[key] != info.get(key):
                die(f"{where}: {key} differs from sort_info.{key}")
        # The sort keeps the input columns; its output tuple renames their slots.
        out_cols = copy.deepcopy(cols)
        if info.get("sort_tuple_slot_exprs") is not None:
            if len(node["row_tuples"]) != 1:
                die(f"{where}: more than one output tuple")
            sort_slots = self.inst.tuple_slots(node["row_tuples"][0], where)
            if len(sort_slots) != len(info["sort_tuple_slot_exprs"]):
                die(
                    f"{where}: the sort tuple and sort_tuple_slot_exprs differ in length"
                )
            for c in out_cols:
                c["slot"] = None
            for sort_slot, expr in zip(sort_slots, info["sort_tuple_slot_exprs"]):
                source = slot_of(tree_of(expr["nodes"], where), where)
                if source is None:
                    die(f"{where}: a sort tuple slot is not a plain column")
                target = out_cols[slot_index(cols, source, where)]
                if target["slot"] is not None:
                    die(f"{where}: input slot {source} fills two sort tuple slots")
                target["slot"] = sort_slot["id"]
        out = {"op": "sort", "input": child, "keys": sort_keys(info, out_cols, where)}
        if top_n:
            out.update(op="top_n", limit=node["limit"])
        return out, out_cols

    def exchange(self, node, exchange, _, where):
        inst = self.inst
        only(
            exchange,
            where,
            {"input_row_tuples", "sort_info", "offset", "partition_type"},
            IGNORED_EXCHANGE,
        )
        if exchange.get("offset") not in (None, 0):
            die(f"{where}: an offset is not supported")
        sender_set, sender_count, cols, sink, _, sent = self.exchange_input(
            node["node_id"]
        )
        cols = copy.deepcopy(cols)
        senders = inst.params["per_exch_num_senders"].get(str(node["node_id"]))
        if senders != sender_count:
            die(
                f"{where}: per_exch_num_senders says {senders} but set {sender_set} has "
                f"{sender_count} instances"
            )
        expected = {
            s["id"]
            for t in exchange["input_row_tuples"]
            for s in inst.tuple_slots(t, where)
        }
        if {c["slot"] for c in cols if c["slot"] is not None} != expected:
            die(
                f"{where}: the sender's slots {[c['slot'] for c in cols]} are not the slots "
                f"{sorted(expected)} of the exchange's input tuples"
            )
        if bool(sink["is_merge"]) != (exchange.get("sort_info") is not None):
            die(f"{where}: the sender's is_merge and the exchange's sort_info disagree")
        if enum_name(exchange["partition_type"], "TPartitionType", where) != enum_name(
            sink["output_partition"]["type_"], "TPartitionType", where
        ):
            die(f"{where}: the exchange's partition type is not the sender's")
        out = {
            "op": "exchange_source",
            "exchange": node["node_id"],
            "sender_set": sender_set,
            "senders": senders,
            "columns": public(cols),
            "mode": sent["mode"],
            "target_set": sent["target_set"],
        }
        if sent["mode"] == "hash":
            out["keys"] = sent["keys"]
        if exchange.get("sort_info") is not None:
            # The engine has no ordered exchange, so the receiver sorts again, or takes the
            # first rows again where the exchange has a limit.
            out = {
                "op": "sort",
                "input": out,
                "keys": sort_keys(exchange["sort_info"], cols, where),
            }
            if node["limit"] != -1:
                out.update(op="top_n", limit=node["limit"])
        elif node["limit"] != -1:
            die(f"{where}: limit {node['limit']} is not supported")
        return out, cols


# ---- fragments -----------------------------------------------------------------------------


class Fragment:
    def __init__(self, root_id, instances):
        self.name = f"F{root_id}"
        self.instances = instances
        first = instances[0]
        for inst in instances[1:]:
            if inst.fragment != first.fragment:
                die(
                    f"{inst.file} and {first.file} are instances of fragment {self.name} "
                    "but their plans differ"
                )
        self.exchange_ids = first.exchange_ids
        self.sink = first.fragment["output_sink"]
        self.sink_kind = enum_name(self.sink["type_"], "TDataSinkType", first.file)
        self.workers = None  # instances in worker order
        self.results = None  # per worker: (NODE, cols)


class Query:
    def __init__(self, query_dir):
        with open(os.path.join(query_dir, "manifest.json")) as f:
            manifest = json.load(f)
        instances = [Instance(query_dir, entry) for entry in manifest["fragments"]]
        if not instances:
            die("the manifest lists no fragments")
        query_ids = {inst.query_id for inst in instances}
        if len(query_ids) != 1:
            die(f"the fragments belong to {len(query_ids)} queries")
        hi, lo = (value & (2**64 - 1) for value in query_ids.pop())
        if f"{hi:016x}-{lo:016x}" != manifest["query_id"]:
            die(f"the fragments' query id {hi:016x}-{lo:016x} is not the manifest's")
        self.query = lo & (2**44 - 1)
        if self.query == 0:
            die("the low 44 bits of the query id are zero")
        if len({inst.id for inst in instances}) != len(instances):
            die("two fragments share a fragment instance id")
        by_root = {}
        for inst in instances:
            by_root.setdefault(inst.root_id, []).append(inst)
        self.fragments = [
            Fragment(root, group) for root, group in sorted(by_root.items())
        ]
        self.receiver = {}  # exchange node id -> fragment that holds the node
        for fragment in self.fragments:
            for exchange in fragment.exchange_ids:
                if exchange in self.receiver:
                    die(f"exchange node {exchange} is in two fragments")
                self.receiver[exchange] = fragment
        self.sender = {}  # exchange node id -> fragment whose sink sends to it
        roots = []
        for fragment in self.fragments:
            where = fragment.instances[0].file
            if fragment.sink_kind == "RESULT_SINK":
                roots.append(fragment)
            elif fragment.sink_kind == "DATA_STREAM_SINK":
                only(fragment.sink, where, {"type_", "stream_sink"})
                target = fragment.sink["stream_sink"]["dest_node_id"]
                if target not in self.receiver or target in self.sender:
                    die(
                        f"{where}: exchange {target} has no receiver or a second sending fragment"
                    )
                self.sender[target] = fragment
            else:
                die(f"{where}: sink {fragment.sink_kind} is not supported")
        if len(roots) != 1 or len(roots[0].instances) != 1:
            die(f"expected one result fragment with one instance, found {len(roots)}")
        self.root = roots[0]
        self.order = []  # senders before receivers
        self.visit(self.root, [])
        if len(self.order) != len(self.fragments):
            die("a fragment does not feed the result fragment")
        for fragment in self.order:
            self.order_workers(fragment)
        for fragment in self.order:
            self.translate(fragment)

    def visit(self, fragment, trail):
        if fragment in trail:
            die(f"fragment {fragment.name} feeds itself")
        if fragment in self.order:
            return
        for exchange in fragment.exchange_ids:
            if exchange not in self.sender:
                die(f"no fragment sends to exchange {exchange} of {fragment.name}")
            self.visit(self.sender[exchange], trail + [fragment])
        self.order.append(fragment)

    def order_workers(self, fragment):
        """Worker i is the instance senders address as destination i; a fragment no exchange
        feeds is ordered by sender_id if distinct, else by backend_num."""
        by_id = {inst.id: inst for inst in fragment.instances}
        orders = []
        for exchange in fragment.exchange_ids:
            sender = self.sender[exchange]
            destinations = sender.instances[0].destinations
            for inst in sender.instances:
                if inst.destinations != destinations:
                    die(
                        f"{inst.file}: the senders of exchange {exchange} list their "
                        "destinations in different orders"
                    )
            partition = enum_name(
                sender.sink["stream_sink"]["output_partition"]["type_"],
                "TPartitionType",
                sender.instances[0].file,
            )
            if len(set(destinations)) != len(destinations) or set(destinations) != set(
                by_id
            ):
                die(
                    f"exchange {exchange}: the destinations of {sender.name} are not exactly "
                    f"the instances of {fragment.name}"
                )
            orders.append((partition != "HASH_PARTITIONED", exchange, destinations))
        if orders:
            hashed = [o[2] for o in orders if not o[0]]
            if any(o != hashed[0] for o in hashed):
                die(
                    f"{fragment.name}: its hash exchanges order the instances differently"
                )
            fragment.workers = [by_id[i] for i in min(orders)[2]]
        elif len({inst.sender_id for inst in fragment.instances}) == len(
            fragment.instances
        ):
            fragment.workers = sorted(
                fragment.instances, key=lambda inst: inst.sender_id
            )
        else:
            fragment.workers = sorted(
                fragment.instances, key=lambda inst: inst.backend_num
            )

    def exchange_input(self, exchange):
        sender = self.sender[exchange]
        columns = [public(cols) for _, cols in sender.results]
        if any(c != columns[0] for c in columns):
            die(f"the senders of exchange {exchange} produce different column lists")
        return (
            sender.name,
            len(sender.instances),
            sender.results[0][1],
            sender.sink["stream_sink"],
            sender.results[0][0],
            self.terminal(sender, sender.results[0][1]),
        )

    def translate(self, fragment):
        fragment.results = []
        for inst in fragment.workers:
            translator = Translator(inst, self.exchange_input)
            out, cols = translator.node(inst.plan)
            translator.unwritten_filters()
            unread = set(inst.params["per_node_scan_ranges"]) - inst.scans_read
            if unread:
                die(
                    f"{inst.file}: scan ranges for nodes {sorted(unread)} that are not scans here"
                )
            if fragment.sink_kind == "RESULT_SINK":
                out, cols = self.result_columns(inst, out, cols)
            elif is_set(inst.fragment.get("output_exprs")):
                die(f"{inst.file}: output_exprs on a fragment with a stream sink")
            fragment.results.append((out, cols))

    def result_columns(self, inst, out, cols):
        """Order the result stage's columns as output_exprs, the SELECT list, gives them."""
        where = f"{inst.file} output_exprs"
        only(inst.fragment["output_sink"], where, {"type_", "result_sink"})
        only(inst.fragment["output_sink"]["result_sink"], where, {"type_"})
        if inst.destinations:
            die(f"{inst.file}: a result sink with destinations")
        exprs = inst.fragment.get("output_exprs")
        if not exprs:
            die(f"{where}: missing")
        columns, out_cols = [], []
        for i, expr in enumerate(exprs):
            translated, t, nullable = translate_expr(
                tree_of(expr["nodes"], where), cols, f"{where}[{i}]"
            )
            name = (
                cols[translated["index"]]["name"]
                if translated["e"] == "col"
                else f"expr_{i}"
            )
            columns.append({"name": name, "expr": translated})
            out_cols.append(column(name, t, nullable, None))
        check_names(out_cols, where)
        if [c["expr"] for c in columns] == [
            {"e": "col", "index": i} for i in range(len(cols))
        ]:
            return out, cols
        return {"op": "project", "input": out, "columns": columns}, out_cols

    def terminal(self, fragment, cols):
        inst = fragment.instances[0]
        if fragment.sink_kind == "RESULT_SINK":
            return {"kind": "output", "name": "result"}
        where = f"{inst.file} stream sink"
        sink = fragment.sink["stream_sink"]
        only(
            sink, where, {"dest_node_id", "output_partition", "is_merge"}, {"dest_dop"}
        )
        only(sink["output_partition"], where, {"type_", "partition_exprs"})
        target = self.receiver[sink["dest_node_id"]]
        partition = enum_name(
            sink["output_partition"]["type_"], "TPartitionType", where
        )
        exprs = sink["output_partition"].get("partition_exprs") or []
        keys = []
        if partition == "UNPARTITIONED":
            if exprs:
                die(f"{where}: an unpartitioned sink with partition expressions")
            mode = "gather" if len(inst.destinations) == 1 else "broadcast"
            if mode == "broadcast":
                note(
                    where,
                    f"an UNPARTITIONED sink with {len(inst.destinations)} destinations "
                    'is a broadcast; its mode is written as "broadcast"',
                )
        elif partition == "HASH_PARTITIONED":
            mode = "hash"
            for expr in exprs:
                slot = slot_of(tree_of(expr["nodes"], where), where)
                if slot is None:
                    die(f"{where}: a partition expression is not a plain column")
                keys.append(slot_index(cols, slot, where))
            if not keys:
                die(f"{where}: a hash sink without keys")
        else:
            die(f"{where}: partition type {partition} is not supported")
        return {
            "kind": "exchange_sink",
            "exchange": sink["dest_node_id"],
            "mode": mode,
            "keys": keys,
            "target_set": target.name,
        }

    def stages(self):
        out = []
        for fragment in self.order:
            for worker, (inst, (root, cols)) in enumerate(
                zip(fragment.workers, fragment.results)
            ):
                out.append(
                    {
                        "set": fragment.name,
                        "worker": worker,
                        "workers": len(fragment.workers),
                        "cn": inst.cn,
                        "terminal": self.terminal(fragment, cols),
                        "root": root,
                    }
                )
        return out


# ---- one line per stage --------------------------------------------------------------------

SYMBOL = {
    "eq": "=",
    "ne": "<>",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
}


def show_expr(expr, names):
    kind = expr["e"]
    if kind == "col":
        return names[expr["index"]]
    if kind == "lit":
        if expr["type"] == "date32":
            day = datetime.date(1970, 1, 1) + datetime.timedelta(days=expr["value"])
            return f"date'{day.isoformat()}'({expr['value']})"
        return json.dumps(expr["value"]) + ("" if expr["type"] != "int64" else "i")
    if kind == "null":
        return f"null({expr['type']})"
    if kind == "case":
        return (
            f"case({show_expr(expr['when'], names)} ? {show_expr(expr['then'], names)} : "
            f"{show_expr(expr['else'], names)})"
        )
    if kind == "like":
        return f"({show_expr(expr['input'], names)} like {json.dumps(expr['pattern'])})"
    if kind == "is_not_null":
        return f"({show_expr(expr['input'], names)} is not null)"
    if kind == "is_null":
        return f"({show_expr(expr['input'], names)} is null)"
    if kind == "not":
        return f"(not {show_expr(expr['input'], names)})"
    if kind == "year":
        return f"year({show_expr(expr['input'], names)})"
    if kind == "cast":
        return f"cast({show_expr(expr['input'], names)} as {expr['type']})"
    if kind == "substring":
        return (
            f"substring({show_expr(expr['input'], names)}, {expr['start']}, "
            f"{expr['length']})"
        )
    op = SYMBOL[expr["op"]] if kind in ("cmp", "arith") else kind
    return f"({show_expr(expr['l'], names)} {op} {show_expr(expr['r'], names)})"


def show_node(node):
    """(text, output column names) of a NODE, from the JSON alone."""
    op = node["op"]
    if op == "scan":
        names = [c["name"] for c in node["columns"]]
        size = sum(s["length"] for s in node["splits"])
        filters = "".join(
            f"{', ' if i else '; '}rf{f['id']}:{names[f['column']]}"
            for i, f in enumerate(node.get("runtime_filters", []))
        )
        return (
            f"scan {node['table']}[{','.join(names)}; {len(node['splits'])} splits, {size} bytes"
            f"{filters}]",
            names,
        )
    if op == "exchange_source":
        names = [c["name"] for c in node["columns"]]
        columns = ",".join(f"{c['name']}:{c['type']}" for c in node["columns"])
        return (
            f"exchange_source#{node['exchange']}[{node['senders']} senders of "
            f"{node['sender_set']}; {columns}]"
        ), names
    if op == "join":
        probe, probe_names = show_node(node["probe"])
        build, build_names = show_node(node["build"])
        on = " and ".join(
            f"probe.{probe_names[p]}=build.{build_names[b]}"
            for p, b in zip(node["probe_keys"], node["build_keys"])
        )
        built = ", ".join(f"rf{f['id']}" for f in node.get("runtime_filters", []))
        return (
            f"join.{node['type']}[{on}{'; builds ' + built if built else ''}]"
            f"(probe: {probe}, build: {build})",
            ([] if node["type"] in ("right_semi", "right_anti") else probe_names)
            + (
                []
                if node["type"] in ("left_semi", "null_aware_left_anti")
                else build_names
            ),
        )
    if op == "nested_loop_join":
        probe, probe_names = show_node(node["probe"])
        build, build_names = show_node(node["build"])
        return (
            f"nested_loop_join(probe: {probe}, build: {build})",
            probe_names + build_names,
        )
    child, names = show_node(node["input"])
    if op == "filter":
        return f"filter[{show_expr(node['predicate'], names)}]({child})", names
    if op == "project":
        columns = ", ".join(
            (
                c["name"]
                if c["expr"]
                == {
                    "e": "col",
                    "index": names.index(c["name"]) if c["name"] in names else -1,
                }
                else f"{c['name']}={show_expr(c['expr'], names)}"
            )
            for c in node["columns"]
        )
        return f"project[{columns}]({child})", [c["name"] for c in node["columns"]]
    if op in ("sort", "top_n"):
        keys = ", ".join(
            f"{names[k['column']]} {'desc' if k['desc'] else 'asc'} "
            f"nulls {'first' if k['nulls_first'] else 'last'}"
            for k in node["keys"]
        )
        limit = f"{node['limit']}; " if op == "top_n" else ""
        return f"{op}[{limit}{keys}]({child})", names
    if op == "aggregate":
        out = [names[k] for k in node["keys"]]
        measures = []
        for m in node["measures"]:
            from_rows = node["phase"] != "final"
            argument = (
                "*" if m["fn"] == "count_star" and from_rows else names[m["column"]]
            )
            measures.append(f"{m['name']}={m['fn']}({argument})")
            out += (
                [m["name"], m["name"] + ".count"]
                if m["fn"] == "avg" and node["phase"] == "partial"
                else [m["name"]]
            )
        return (
            f"aggregate.{node['phase']}[keys: {','.join(names[k] for k in node['keys'])}; "
            f"{', '.join(measures)}]({child})"
        ), out
    die(f"cannot show node {op}")


def show_stage(file_name, stage):
    text, names = show_node(stage["root"])
    terminal = stage["terminal"]
    if terminal["kind"] == "output":
        end = f"output {terminal['name']}[{','.join(names)}]"
    else:
        keys = ",".join(names[k] for k in terminal["keys"])
        end = (
            f"exchange_sink#{terminal['exchange']} {terminal['mode']}"
            f"{'[' + keys + ']' if keys else ''} -> {terminal['target_set']}"
        )
    return (
        f"{file_name} {stage['set']} worker {stage['worker']}/{stage['workers']} "
        f"cn{stage['cn']}: {text} => {end}"
    )


def main(argv):
    thrift_dir = DEFAULT_THRIFT_DIR
    if "--thrift-dir" in argv:
        at = argv.index("--thrift-dir")
        if at + 1 >= len(argv):
            die("--thrift-dir needs a directory")
        thrift_dir = argv[at + 1]
        argv = argv[:at] + argv[at + 2 :]
    if len(argv) != 3:
        sys.exit(__doc__)
    query_dir, out_dir = argv[1], argv[2]
    load_enums(thrift_dir)
    query = Query(query_dir)
    stages = query.stages()
    os.makedirs(out_dir, exist_ok=True)
    index = {
        "query": query.query,
        "worker_sets": {f.name: [inst.cn for inst in f.workers] for f in query.order},
        "stages": [],
    }
    for number, stage in enumerate(stages):
        file_name = f"stage-{number:02d}.json"
        with open(os.path.join(out_dir, file_name), "w") as f:
            json.dump(stage, f, indent=1)
            f.write("\n")
        index["stages"].append(
            {
                "file": file_name,
                "cn": stage["cn"],
                "set": stage["set"],
                "worker": stage["worker"],
            }
        )
        print(show_stage(file_name, stage))
    with open(os.path.join(out_dir, "query.json"), "w") as f:
        json.dump(index, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv)
