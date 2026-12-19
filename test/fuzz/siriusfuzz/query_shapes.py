# Copyright 2026, Sirius Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file at the repo root for the full text.
"""Bounded templates for operators that need specific data or optimizer shapes."""

import random

from . import sqltypes as st
from .config import Features
from .sqlast import (
    Agg,
    ColumnRef,
    Compare,
    Func,
    InList,
    IsNull,
    Join,
    Literal,
    Logical,
    OrderItem,
    QuantifiedComparison,
    Query,
    Select,
    SelectItem,
    SetOp,
    TableRef,
    Window,
)

TEMPLATE_AGGS = {"first_ordered", "last_ordered", "list"}


def enabled(f: Features) -> list[str]:
    if not f.targeted_query_share:
        return []
    tags = []
    if f.expressions.in_list:
        tags.extend(("in_list:16", "in_list:17", "in_list:400"))
    if f.window_functions and f.order_by.enabled:
        tags.extend(("window:bounded_rows", "window:empty_frame", "window:range_peers"))
    if f.order_by.enabled:
        if f.distinct:
            tags.append("distinct:ordered_on")
        for name in ("first", "last"):
            if name + "_ordered" in f.aggregates.functions:
                tags.append("agg:ordered_" + name)
    if "list" in f.aggregates.functions:
        tags.extend(("agg:list_grouped", "agg:list_global", "agg:list_empty"))
    sq = f.subqueries
    if sq.in_ and sq.correlated and sq.max_depth >= 1 and sq.correlated_in_share > 0:
        tags.extend(("subquery:correlated_any", "subquery:correlated_all"))
    if f.set_ops.union_all and f.joins.max_tables >= 2 and "inner" in f.joins.types:
        tags.extend(("join:repeated_equal", "join:repeated_different_filter"))
    return tags


def generate(tag: str, f: Features, rng: random.Random) -> Query:
    source = TableRef("sample_rows", "s")
    row_id, group, score, value = (
        ColumnRef("s", name, st.INTEGER) for name in ("id", "grp", "score", "v")
    )
    row = SelectItem(row_id, "id")
    nulls = rng.choice(("FIRST", "LAST")) if f.order_by.nulls_first_last else None
    score_order = OrderItem(score, desc=rng.choice((True, False)), nulls=nulls)
    total_order = [score_order, OrderItem(row_id)]

    if tag.startswith("in_list:"):
        size = int(tag.split(":")[1])
        typ = st.VARCHAR if size == 400 else st.INTEGER
        probe = ColumnRef("s", "word", typ) if typ == st.VARCHAR else value
        # Even numbers leave holes among the fixture probes. Keep exact lengths
        # around the evaluator's 16-element cutoff, including a possible NULL.
        offset = rng.randrange(3)
        keys = [2 * i + offset for i in range(size)]
        items = [Literal(f"word{k}" if typ == st.VARCHAR else k, typ) for k in keys]
        if rng.choice((True, False)):
            items[-1] = Literal(None, typ)
        rng.shuffle(items)
        query = Select(
            [
                row,
                SelectItem(InList(probe, items), "hit"),
                SelectItem(InList(probe, items, negated=True), "miss"),
            ],
            source,
        )
    elif tag.startswith("window:"):
        bound = rng.randint(1, 4)
        frames = {
            "window:bounded_rows": f"ROWS BETWEEN {bound} PRECEDING AND {bound} FOLLOWING",
            "window:empty_frame": f"ROWS BETWEEN 1 FOLLOWING AND {bound} FOLLOWING",
            "window:range_peers": "RANGE BETWEEN CURRENT ROW AND CURRENT ROW",
        }
        order = [score_order] if tag == "window:range_peers" else total_order
        items = [
            SelectItem(Window(name, value, [group], order, "int", frames[tag]), name)
            for name in ("sum", "count")
        ]
        query = Select([row, *items], source)
    elif tag == "distinct:ordered_on":
        query = Select(
            [SelectItem(group, "g"), row, SelectItem(value, "v")],
            source,
            distinct_on=[group],
            order_by=[OrderItem(group), *total_order],
        )
    elif tag in ("agg:ordered_first", "agg:ordered_last"):
        # The GPU planner admits one effective order per aggregate node.
        name = tag.removeprefix("agg:ordered_")
        agg = Agg(name, value, kind="int", order_by=total_order)
        query = Select(
            [SelectItem(group, "g"), SelectItem(agg, "v")], source, group_by=[group]
        )
    elif tag.startswith("agg:list_"):
        items = [
            SelectItem(Func(name, [Agg("list", value, kind="list")], kind), name)
            for name, kind in (
                ("len", "int"),
                ("list_sum", "int"),
                ("list_avg", "float"),
            )
        ]
        query = Select(items, source)
        if tag == "agg:list_grouped":
            query.items.insert(0, SelectItem(group, "g"))
            query.group_by = [group]
        elif tag == "agg:list_empty":
            # Group 1 exists and every v in it is NULL.
            query.where = Logical(
                "AND",
                [
                    Compare("=", group, Literal(1, st.INTEGER)),
                    IsNull(value, negated=True),
                ],
            )
    elif tag in ("subquery:correlated_any", "subquery:correlated_all"):
        rhs = Select(
            [SelectItem(ColumnRef("r", "v", st.INTEGER), "v")],
            TableRef("sample_lookup", "r"),
            where=Compare("=", ColumnRef("r", "grp", st.INTEGER), group),
        )
        op, quantifier = ("<>", "ANY") if tag.endswith("_any") else ("=", "ALL")
        query = Select(
            [row, SelectItem(QuantifiedComparison(value, op, quantifier, rhs), "mark")],
            source,
        )
    elif tag in ("join:repeated_equal", "join:repeated_different_filter"):
        cutoff = rng.randint(2, 5)
        arms = []
        for branch in range(2):
            right_id = ColumnRef("r", "id", st.INTEGER)
            join = Join(
                source,
                TableRef("sample_lookup", "r"),
                "inner",
                Compare("=", row_id, right_id),
            )
            threshold = cutoff + (
                branch if tag == "join:repeated_different_filter" else 0
            )
            # Different projections keep the UNION arms distinct above an equal join.
            payload = value if branch == 0 else ColumnRef("r", "v", st.INTEGER)
            arms.append(
                Select(
                    [row, SelectItem(payload, "v")],
                    join,
                    where=Compare(">=", right_id, Literal(threshold, st.INTEGER)),
                )
            )
        query = SetOp("UNION ALL", arms)
    else:
        raise ValueError(f"unknown targeted query: {tag}")
    return query.tagged(tag)
