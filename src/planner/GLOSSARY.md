# Planner Rewrites

Terms for the plan rewrites Sirius applies to DuckDB's optimized logical plan before building its
GPU plan, such as sharing a scan between an outer query and its subquery.

## Language

**Paired condition**:
A subquery condition matched one-to-one with an outer-side condition that selects exactly the same
rows of the same table.
_Avoid_: matched predicate, common condition

**Added condition**:
A subquery condition that pairs with no outer-side condition, and so narrows the shared rows further
for the subquery alone.
_Avoid_: extra condition, residual (a join term), moved predicate

**Ambiguous constant**:
A constant that DuckDB's expression equality treats as equal to another that behaves differently:
-0.0 (equal to 0.0), NaN (equal to any NaN), or an interval inside a nested constant (1 month equal
to 30 days); conservatively also any non-NULL VARIANT constant or nested constant whose type holds
floats or intervals. A condition holding one, even inside a lambda body, is never a paired
condition.
_Avoid_: conflated constant, bit-different constant

**Shared rows**:
The rows of a scan that both the outer query and a subquery read after a rewrite: the scan's rows
that meet every outer-side condition.
_Avoid_: common rows, R (outside derivations)

**Hint**:
A scan condition that may skip rows its own consumer does not need but promises nothing, such as a
Top-N dynamic filter or a zone-map filter for an OR or an IN list.
_Avoid_: optional filter (except when naming DuckDB's type)
