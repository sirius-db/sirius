# Sirius C++ API

Sirius is a GPU-native analytics engine. This reference documents its public C++
API.

## Getting started

New fallible public C++ operations report errors through
`std::expected<T, sirius::Error>`. Factory methods return allocation failures as
`ErrorCode::allocation_failure`; the default constructors of the builders and of the
object-store registry may throw.
Constructing an argument, such as a filesystem path, can also throw before entering a factory.
The public API therefore requires C++23 and standard-library support for
`std::expected`; the object-store builder and registry also use its monadic operations
(`__cpp_lib_expected >= 202211L`).

- @ref sirius::Context "Engine context" owns an initialized engine. Only one active context per process is supported.
- @ref sirius::ContextConfigBuilder "Configuration builder" assembles settings from defaults or YAML.
- @ref sirius::ContextConfig "Context configuration" holds an immutable, validated configuration.
- @ref sirius::ObjectStoreConfigBuilder "Object-store configuration builder" assembles the settings of one object store.
- @ref sirius::ObjectStoreConfig "Object-store configuration" holds an immutable, validated set of those settings.
- @ref sirius::ObjectStoreRegistry "Object-store registry" maps URI prefixes to object-store configurations.
- @ref sirius::Plan "Physical plans" describe typed scans, filters and aggregates without
  creating a context.
- @ref sirius::Error "Errors" describe failures returned by the API.

The API is under active development. These pages describe the headers on the
repository's default branch; they do not promise ABI stability.

## Construct a physical plan {#cpp_plan_construction}

This example describes a Parquet scan and a filter on its first column. The caller supplies
the schema for the local file or S3 object. Construction does not open the source or initialize a GPU.

```cpp
#include <sirius/plan/plan.hpp>

std::expected<sirius::Plan, sirius::Error> make_plan()
{
  using namespace sirius;
  Field fields[] = {{"id", DataType::int64, false}};
  auto schema = Schema::create(fields);
  if (!schema) return std::unexpected(schema.error());
  auto scan = PlanNode::scan_parquet("data.parquet", *schema);
  if (!scan) return std::unexpected(scan.error());
  auto id = scan->column(0);
  if (!id) return std::unexpected(id.error());
  auto ten = Expression::literal_int64(10);
  if (!ten) return std::unexpected(ten.error());
  auto predicate = id->compare(Comparison::greater, *ten);
  if (!predicate) return std::unexpected(predicate.error());
  auto filtered = scan->filter(*predicate);
  if (!filtered) return std::unexpected(filtered.error());
  return Plan::from_root(*filtered);
}
```

If the caller already has a serialized Substrait protobuf plan, pass its bytes to
sirius::Plan::from_substrait(). The factory returns an owned plan that can be
inspected with `root()` or `describe()` before creating a context. It supports
one local Parquet scan with nullable i64 columns and comparison filters. Set both
byte-range fields (`start` and `length`) to zero for a whole-file scan.

`Expression::not_()` is the opposite of a Boolean expression: over a `like()`, a NOT LIKE.
`Expression::cast()` gives an Int32 or an Int64 expression as a Float64, to compare it with one.
`Expression::substring()` gives the characters of a String expression from a start, where the
first character is 1, for a length: the first two of a phone number are its country code.

An aggregate with keys and no measure gives the distinct keys, in any phase. A measure is a count of rows, a
sum, an average, or with `AggregateFunction::min` and `AggregateFunction::max` the least and the
greatest value of an Int64 or Float64 column. `AggregateFunction::count` counts the values of
such a column that are not NULL: over a `case_()` whose other choice is
`Expression::literal_null()`, the rows that meet a condition.

`PlanNode::project()` computes one named column per expression for each row of a node.
`PlanNode::sort()` orders the rows of a node by its keys, the first key most significant, and
`PlanNode::top_n()` keeps the first rows of that order, up to a limit. Both keep the node's
columns.

`PlanNode::hash_join()` joins a node, the probe side, with the node whose rows make the hash
table. It is an inner join, or with `JoinType::left_semi` a left semi join: each probe row that
has a match, one time, with the probe's columns only. With `JoinType::left` it is a left
outer join: each probe row with each of its matches, or one time with NULL build columns if it
has none. The build's columns are nullable in its output, and `Expression::is_null()` tells
the rows without a match. With `JoinType::right_semi` it is a right semi join: each build row that
has a match in the probe side, one time, with the build's columns only; the node still probes.
With `JoinType::null_aware_left_anti` it is SQL's NOT IN: each probe row that has no match, with
the probe's columns only, but no row at all if a build key is NULL, and no probe row whose key
is NULL unless the build side has no row. It has one key, and each worker of its stage reads
the whole build side, as a broadcast gives it. With `JoinType::right_anti` it is a right anti
join: each build row that has no match in the probe side, with the build's columns only; the
node still probes. With `JoinType::right` it is a right outer join: each build row with
each of its matches, or one time with NULL probe columns if it has none; the probe's columns are
nullable in its output, and the node still probes.

`PlanNode::nested_loop_join()` is an inner nested-loop join: each row of a node, the probe
side, with each row of the build side, with the probe's columns, then the build's. It states no
condition. One on the pairs is a `filter()` of the join, whose predicate reads the columns of
both sides: a HAVING against a scalar subquery is the groups, each paired with the subquery's
one row, under a filter. Each worker of its stage reads the whole build side, as a broadcast
gives it, and the join builds no runtime filter.

An inner or a left semi join can build runtime filters for the scans of its probe side;
a left outer join, which keeps the probe rows without a match, builds none,
and neither does a right semi, a right anti, a null-aware left anti or a right outer
join. A
`RuntimeFilter` is an id the host chooses and a column: in the `JoinOptions` of `hash_join()` a
position in the key lists. The join's end
states `FilterWait::never`. A filter can let extra rows through; the join still decides.

## More documentation

- [Build and development guide](https://github.com/sirius-db/sirius/blob/main/docs/DEVELOPMENT.md)
- [Engine architecture](https://github.com/sirius-db/sirius/tree/main/docs/super-sirius)
- [Sirius on GitHub](https://github.com/sirius-db/sirius)

## Binary compatibility

The C++ configuration, context, plan, and object-store classes are header-only wrappers over
the public C ABI.
Their standard-library objects are created and destroyed by the application's
C++ toolchain. Link `sirius::sirius` (or `sirius::sirius_static`) and enable C++23
on your target:

```cmake
target_link_libraries(my_app PRIVATE sirius::sirius)
target_compile_features(my_app PRIVATE cxx_std_23)
```
