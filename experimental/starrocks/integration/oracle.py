"""Compare MySQL text results with typed DuckDB rows, without loading Sirius."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
from itertools import groupby
import math
from xml.etree import ElementTree as ET


def mysql_rows(text, *, named=False, statement=None):
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        raise ValueError("missing or malformed mysql XML result") from error
    if root.tag != "resultset":
        raise ValueError("expected a single mysql resultset")
    if statement is not None and root.get("statement", "").strip() != statement.strip():
        raise ValueError("MySQL result belongs to a different statement")
    rows = []
    for row in root:
        if row.tag != "row" or not len(row):
            raise ValueError("malformed mysql result row")
        values = []
        for field in row:
            if field.tag != "field":
                raise ValueError("malformed mysql field")
            null = field.get("{http://www.w3.org/2001/XMLSchema-instance}nil")
            values.append(None if null == "true" else field.text or "")
        if named:
            rows.append(dict(zip((f.attrib["name"] for f in row), values)))
        else:
            rows.append(tuple(values))
    return rows


def _convert(text, sample):
    if text is None:
        return None
    if isinstance(sample, bool):
        return {"1": True, "0": False, "true": True, "false": False}[text.lower()]
    if isinstance(sample, (int, Decimal)):
        return Decimal(text)
    if isinstance(sample, float):
        return float(text)
    return text


def _match_group(expected, actual, floats):
    # Bucket by exact columns first. A tolerance match must consume a distinct row.
    def key(row):
        return tuple(v for i, v in enumerate(row) if i not in floats)

    def close(row, other):
        return all(
            row[j] == other[j]
            or (
                row[j] is not None
                and other[j] is not None
                and math.isclose(row[j], other[j], rel_tol=1e-9, abs_tol=1e-12)
            )
            for j in floats
        )

    candidates = defaultdict(list)
    for i, row in enumerate(actual):
        candidates[key(row)].append(i)
    matched = {}

    def assign(row, seen):
        # Overlapping tolerance intervals may require reassigning an earlier match.
        bucket = candidates[key(row)]
        for i in reversed(bucket):
            if i not in matched and close(row, actual[i]):
                matched[i] = row
                return True
        for i in reversed(bucket):
            if i in seen or not close(row, actual[i]):
                continue
            seen.add(i)
            if assign(matched[i], seen):
                matched[i] = row
                return True
        return False

    for row in expected:
        if not floats and candidates[key(row)]:
            candidates[key(row)].pop()
        elif not floats or not assign(row, set()):
            raise AssertionError(
                f"missing or out-of-order row {row!r}; got {actual[:3]!r}"
            )


def compare(expected, actual, order=()):
    """Order contains zero-based sort columns. DuckDB supplies the ordered keys."""
    if len(expected) != len(actual):
        raise AssertionError(f"expected {len(expected)} rows, got {len(actual)}")
    if not expected:
        return
    columns = list(zip(*expected, strict=True))
    samples = [next((v for v in values if v is not None), None) for values in columns]
    floats = {i for i, value in enumerate(samples) if isinstance(value, float)}
    try:
        actual = [
            tuple(_convert(v, s) for v, s in zip(row, samples, strict=True))
            for row in actual
        ]
    except (ValueError, InvalidOperation, KeyError) as error:
        raise AssertionError(f"wrong column count or type: {error}") from error
    expected = [
        tuple(
            v if v is None or isinstance(v, (int, float, Decimal)) else str(v)
            for v in row
        )
        for row in expected
    ]
    start = 0
    for _, group in groupby(expected, key=lambda row: tuple(row[i] for i in order)):
        rows = list(group)
        _match_group(rows, actual[start : start + len(rows)], floats)
        start += len(rows)
