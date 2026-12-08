// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Typed immutable physical plan construction. */
#pragma once
#include <sirius-c/schema.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/** An immutable physical operator with an explicit output schema.
 * All handles in this API are immutable and own their metadata. Construction performs no
 * I/O, hardware discovery, planning, or optimization. Successful construction establishes
 * structural and type correctness, not support by a particular engine or device.
 *
 * Factories borrow arguments, copy or retain their contents, and clear required output slots
 * before work. Inputs survive failure. Output slots must not alias inputs or contain unreleased
 * references. Missing required pointers, invalid descriptors, types, scopes, or limits return
 * SIRIUS_INVALID_ARGUMENT; allocation and unexpected failures use the common error codes.
 * Non-NULL pointers must refer to live handles or accessible storage of the stated size.
 * Optional diagnostics follow sirius_error's ownership contract. No exceptions cross the ABI.
 *
 * A plan is a tree of nodes. Its leaves are Parquet scans of a local file or of an S3 object.
 * Over them are filters, project nodes, aggregates in a partial, a final or a single phase,
 * sorts, top-N nodes, hash joins of seven types that can build runtime filters, and nested-loop
 * joins. Expressions are column references, literals, comparisons, AND, OR and NOT, arithmetic,
 * CASE, LIKE, NULL tests, a cast to Float64, the year of a date and substrings. Each node
 * retains its inputs. Nodes are never fused or reordered. Node chains and expression trees are
 * limited to 256 levels to bound traversal and destruction stack use.
 *
 * @par Thread safety
 * Handles may be transferred between threads. Concurrent reads and construction are safe.
 * Retain/release distinct owning references on any thread; keep a live reference throughout
 * every call. Never release a reference concurrently with its use. Output slots require
 * exclusive access. Borrowed inspection results live until their owning handle is released.
 */
typedef struct sirius_plan_node sirius_plan_node;
/** Immutable typed expression. Retains its input scope and child expressions. Literals have
 * no scope. Ownership, thread safety and failure rules are those of sirius_plan_node.
 */
typedef struct sirius_expression sirius_expression;
/** Immutable single-root physical plan. Owns its root and an inspectable description.
 * Ownership, thread safety and failure rules are those of sirius_plan_node.
 */
typedef struct sirius_plan sirius_plan;
/** Fixed-width physical operator kind. Zero is reserved for null-handle inspection. */
typedef uint32_t sirius_plan_node_kind;
enum {
  SIRIUS_NODE_PARQUET_SCAN     = 1,
  SIRIUS_NODE_FILTER           = 2,
  SIRIUS_NODE_AGGREGATE        = 4,
  SIRIUS_NODE_PROJECT          = 8,
  SIRIUS_NODE_SORT             = 9,
  SIRIUS_NODE_HASH_JOIN        = 10,
  SIRIUS_NODE_TOP_N            = 11,
  SIRIUS_NODE_NESTED_LOOP_JOIN = 12
};
/** Fixed-width comparison selector. Comparisons do not implicitly coerce types. */
typedef uint32_t sirius_comparison;
enum {
  SIRIUS_COMPARISON_EQUAL         = 0,
  SIRIUS_COMPARISON_NOT_EQUAL     = 1,
  SIRIUS_COMPARISON_LESS          = 2,
  SIRIUS_COMPARISON_LESS_EQUAL    = 3,
  SIRIUS_COMPARISON_GREATER       = 4,
  SIRIUS_COMPARISON_GREATER_EQUAL = 5
};
/** Describe one Parquet source, a local file or an S3 object, with an explicit schema.
 * `location` is a nonempty range of `location_size` bytes without NUL. It is stored as given:
 * never decoded, trimmed, case-folded or normalized, and glob characters are never expanded.
 *
 * A name without a URI scheme is a native-byte local path. A name with a scheme-shaped
 * prefix, such as data:1.parquet, is not a local path; use ./data:1.parquet to identify that
 * literal POSIX filename. Relative paths use the working directory at future preparation time.
 * A leading space or quote is part of the name. A name without a leading URI scheme remains a
 * local path even if it looks like an S3 URI, and its escaped path appears in plan
 * descriptions. Only a location accepted as S3 is displayed as `s3://<redacted>`.
 *
 * The only accepted URI form is `s3://bucket/key`, with the scheme in either ASCII case. The
 * bucket is one or more ASCII letters, digits, `.`, `_` or `-`, other than `.` or `..`.
 * User-info and a port cannot be written, and a host name there is a bucket name, not an
 * endpoint. The key is nonempty and names one literal object: `@`, `:` and `%` are ordinary
 * bytes and percent sequences are not decoded. `?` and `#` are rejected anywhere in the URI,
 * so a key that contains one cannot be expressed. A name with a leading URI scheme that does
 * not meet the S3 rules returns `SIRIUS_INVALID_ARGUMENT`; it is not treated as a local path.
 * A diagnostic for an invalid location describes the rule without copying the supplied
 * location into the message. A scan takes no credentials or configuration reference, and
 * construction does not select a store. Future preparation can refuse an S3 location that
 * construction accepts: the current object-store prefix matcher cannot serve a key containing
 * `%`, an empty segment, a `.` or `..` segment, or a trailing slash.
 *
 * No source is opened or schema inferred; preparation must bind the source
 * and check its schema and engine support. schema and out_node must not be NULL.
 * @code{.c}
 * sirius_plan_node *scan = NULL;
 * sirius_status status = sirius_plan_scan_parquet("data.parquet", 12, schema, &scan, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_scan_parquet(const char* location,
                                                     size_t location_size,
                                                     const sirius_schema* schema,
                                                     sirius_plan_node** out_node,
                                                     sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** What the scan end of a runtime filter waits for. SIRIUS_FILTER_WAIT_NEVER: the scan starts
 * at once and applies the filter to what it reads after the filter arrives.
 * SIRIUS_FILTER_WAIT_BUILD: the scan produces no row before the hash join that builds the filter
 * has its build input complete. */
typedef uint32_t sirius_filter_wait;
enum { SIRIUS_FILTER_WAIT_NEVER = 0, SIRIUS_FILTER_WAIT_BUILD = 1 };
/** One end of a runtime filter. id is chosen by the host and names the filter. On a hash join,
 * column is a zero-based position in its key lists: the filter holds the build input's values
 * of that key. wait is stated on the scan end, as one of the two values above; on a hash join
 * it is SIRIUS_FILTER_WAIT_NEVER. Factories copy the descriptors.
 */
typedef struct sirius_runtime_filter {
  uint32_t id;
  size_t column;
  sirius_filter_wait wait;
} sirius_runtime_filter;
/** Create a reference scoped to input at a zero-based column position. Its type and
 * nullability come from the schema. input and out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *column = NULL;
 * sirius_status status = sirius_expression_column(scan, 0, &column, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_column(const sirius_plan_node* input,
                                                     size_t column,
                                                     sirius_expression** out_expression,
                                                     sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Create a non-null Int64 literal with no input scope. out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *ten = NULL;
 * sirius_status status = sirius_expression_literal_int64(10, &ten, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_literal_int64(
  int64_t value, sirius_expression** out_expression, sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Create a non-null Int32 literal with no input scope. out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *zero = NULL;
 * sirius_status status = sirius_expression_literal_int32(0, &zero, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_literal_int32(
  int32_t value, sirius_expression** out_expression, sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Create a non-null Boolean literal with no input scope. value is exactly 0 or 1;
 * out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *yes = NULL;
 * sirius_status status = sirius_expression_literal_boolean(1, &yes, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_literal_boolean(
  uint32_t value, sirius_expression** out_expression, sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Create a non-null Float64 literal with no input scope. value is finite; out_expression must
 * not be NULL.
 * @code{.c}
 * sirius_expression *rate = NULL;
 * sirius_status status = sirius_expression_literal_float64(0.05, &rate, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_literal_float64(
  double value, sirius_expression** out_expression, sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Create a non-null Date32 literal with no input scope: days since 1970-01-01. out_expression
 * must not be NULL.
 * @code{.c}
 * sirius_expression *day = NULL;
 * sirius_status status = sirius_expression_literal_date32(8766, &day, NULL);  // 1994-01-01
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_literal_date32(
  int32_t days, sirius_expression** out_expression, sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Create a non-null String literal with no input scope. text is UTF-8 of text_size bytes
 * without NUL, and may be empty with text_size 0; out_expression must not be NULL. The literal
 * owns a copy.
 * @code{.c}
 * sirius_expression *mode = NULL;
 * sirius_status status = sirius_expression_literal_string("MAIL", 4, &mode, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_literal_string(const char* text,
                                                             size_t text_size,
                                                             sirius_expression** out_expression,
                                                             sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
/** Create a NULL literal of a stated type with no input scope, as the choice of a
 * sirius_expression_case() that gives no value. The result is nullable. out_expression must
 * not be NULL.
 * @code{.c}
 * sirius_expression *none = NULL;
 * sirius_status status = sirius_expression_literal_null(SIRIUS_TYPE_INT64, &none, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_literal_null(sirius_data_type type,
                                                           sirius_expression** out_expression,
                                                           sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
/** Fixed-width selector of a logical connective. */
typedef uint32_t sirius_logical;
enum { SIRIUS_LOGICAL_AND = 0, SIRIUS_LOGICAL_OR = 1 };
/** Combine two Boolean expressions of compatible scopes with SQL three-valued AND or OR. The
 * result is Boolean, nullable if either operand is nullable.
 * @code{.c}
 * sirius_expression *both = NULL;
 * sirius_status status = sirius_expression_logical(first, SIRIUS_LOGICAL_AND, second, &both,
 *                                                  NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_logical(const sirius_expression* left,
                                                      sirius_logical operation,
                                                      const sirius_expression* right,
                                                      sirius_expression** out_expression,
                                                      sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Fixed-width selector of an arithmetic operation. */
typedef uint32_t sirius_arithmetic;
enum {
  SIRIUS_ARITHMETIC_ADD      = 0,
  SIRIUS_ARITHMETIC_SUBTRACT = 1,
  SIRIUS_ARITHMETIC_MULTIPLY = 2,
  SIRIUS_ARITHMETIC_DIVIDE   = 3
};
/** Add, subtract, multiply or divide two expressions of one type, Int64 or Float64, and of
 * compatible scopes. Operands are not coerced. The result has the operands' type and is nullable
 * if either operand is nullable. Only Float64 operands can be divided; a zero divisor gives an
 * infinity or NaN, as IEEE 754 defines, not NULL.
 * @code{.c}
 * sirius_expression *revenue = NULL;
 * sirius_status status = sirius_expression_arithmetic(price, SIRIUS_ARITHMETIC_MULTIPLY,
 *                                                     discount, &revenue, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_arithmetic(const sirius_expression* left,
                                                         sirius_arithmetic operation,
                                                         const sirius_expression* right,
                                                         sirius_expression** out_expression,
                                                         sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
/** Compare two expressions with identical types and compatible scopes. An unscoped
 * expression is compatible with either scope; otherwise both must reference the same input node.
 * Int64, Int32, Float64, Date32 and String support all comparisons, strings by byte order; Boolean
 * supports equality and inequality. The result is
 * Boolean, nullable if either operand is nullable. SQL NULL comparisons produce NULL.
 * left, right, and out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *predicate = NULL;
 * sirius_status status = sirius_expression_compare(column, SIRIUS_COMPARISON_GREATER, ten,
 * &predicate, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_compare(const sirius_expression* left,
                                                      sirius_comparison operation,
                                                      const sirius_expression* right,
                                                      sirius_expression** out_expression,
                                                      sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Create an explicit filter preserving the input schema. Only TRUE rows survive;
 * FALSE and NULL rows are discarded. predicate must be Boolean and either unscoped or
 * scoped to input. input, predicate, and out_node must not be NULL.
 * @code{.c}
 * sirius_plan_node *filtered = NULL;
 * sirius_status status = sirius_plan_filter(scan, predicate, &filtered, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_filter(const sirius_plan_node* input,
                                               const sirius_expression* predicate,
                                               sirius_plan_node** out_node,
                                               sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Choose between two expressions of one type and of compatible scopes: then where the Boolean
 * condition is true, otherwise where it is false or NULL. The result has that type and is
 * nullable if either choice is.
 * @code{.c}
 * sirius_expression *urgent = NULL;
 * sirius_status status = sirius_expression_case(is_urgent, one, zero, &urgent, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_case(const sirius_expression* condition,
                                                   const sirius_expression* then,
                                                   const sirius_expression* otherwise,
                                                   sirius_expression** out_expression,
                                                   sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Match a String expression against a pattern: `%` matches any run of characters, also an
 * empty one, `_` matches one character, and any other character matches itself. There is no
 * escape character. pattern is UTF-8 of pattern_size bytes without NUL, and may be empty with
 * pattern_size 0; the expression owns a copy. The result is Boolean, with the nullability and
 * the scope of input. input and out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *promo = NULL;
 * sirius_status status = sirius_expression_like(type, "PROMO%", 6, &promo, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_like(const sirius_expression* input,
                                                   const char* pattern,
                                                   size_t pattern_size,
                                                   sirius_expression** out_expression,
                                                   sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Test that an expression of any type is not NULL. The result is Boolean and never NULL, with
 * the scope of input. input and out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *present = NULL;
 * sirius_status status = sirius_expression_is_not_null(key, &present, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_is_not_null(const sirius_expression* input,
                                                          sirius_expression** out_expression,
                                                          sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
/** Test that an expression of any type is NULL. The result is Boolean and never NULL, with the
 * scope of input. input and out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *missing = NULL;
 * sirius_status status = sirius_expression_is_null(count, &missing, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_is_null(const sirius_expression* input,
                                                      sirius_expression** out_expression,
                                                      sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** The opposite of a Boolean expression: true where input is false, false where it is true, and
 * NULL where it is NULL. The result is Boolean, with the nullability and the scope of input. A
 * NOT LIKE is the opposite of a sirius_expression_like(). input and out_expression must not be
 * NULL.
 * @code{.c}
 * sirius_expression *plain = NULL;
 * sirius_status status = sirius_expression_not(special, &plain, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_not(const sirius_expression* input,
                                                  sirius_expression** out_expression,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** The value of an Int32 or Int64 expression as a Float64. type, the type of the result, is
 * SIRIUS_TYPE_FLOAT64; an input of any other type and any other type are refused. The result
 * has the nullability and the scope of input. input and out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *available = NULL;
 * sirius_status status =
 *   sirius_expression_cast(availqty, SIRIUS_TYPE_FLOAT64, &available, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_cast(const sirius_expression* input,
                                                   sirius_data_type type,
                                                   sirius_expression** out_expression,
                                                   sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** The calendar year of a Date32 expression, as 1995 for 1995-03-15. The result is Int64, with
 * the nullability and the scope of input. input and out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *order_year = NULL;
 * sirius_status status = sirius_expression_year(order_date, &order_year, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_year(const sirius_expression* input,
                                                   sirius_expression** out_expression,
                                                   sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** length characters of a String expression from character start, where the first character is
 * 1: fewer where the string ends before, and an empty string where it ends before start. start
 * is at least 1 and length at least 0; any other is refused, as is an input that is not a
 * String. The result is String, with the nullability and the scope of input. input and
 * out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *country_code = NULL;
 * sirius_status status = sirius_expression_substring(phone, 1, 2, &country_code, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_substring(const sirius_expression* input,
                                                        int32_t start,
                                                        int32_t length,
                                                        sirius_expression** out_expression,
                                                        sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Borrowed descriptor of one output column of a project node: an expression and its name, as
 * for a field name. */
typedef struct sirius_named_expression {
  const sirius_expression* expression;
  const char* name;
  size_t name_size;
} sirius_named_expression;
/** Compute one output column per expression, in the given order, for each row of the input.
 * Column references must belong to this exact input node. An output column has its
 * expression's type and nullability. column_count is at least 1 and names are unique.
 * @code{.c}
 * sirius_named_expression columns[] = {{revenue, "revenue", 7}};
 * sirius_plan_node *projected = NULL;
 * sirius_status status = sirius_plan_project(filtered, columns, 1, &projected, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_project(const sirius_plan_node* input,
                                                const sirius_named_expression* columns,
                                                size_t column_count,
                                                sirius_plan_node** out_node,
                                                sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Fixed-width aggregate function selector. */
typedef uint32_t sirius_aggregate_function;
enum {
  SIRIUS_AGGREGATE_COUNT_STAR = 1,
  SIRIUS_AGGREGATE_SUM        = 2,
  SIRIUS_AGGREGATE_AVG        = 3,
  SIRIUS_AGGREGATE_MIN        = 4,
  SIRIUS_AGGREGATE_MAX        = 5,
  SIRIUS_AGGREGATE_COUNT      = 6
};
/** Fixed-width selector of the half of a two-phase aggregation a node computes, or of the
 * whole of it: SIRIUS_AGGREGATE_SINGLE computes final values from raw rows in one stage. A host
 * states it only where all rows of a group are on one worker. */
typedef uint32_t sirius_aggregate_phase;
enum { SIRIUS_AGGREGATE_PARTIAL = 1, SIRIUS_AGGREGATE_FINAL = 2, SIRIUS_AGGREGATE_SINGLE = 3 };
/** Borrowed description of one aggregate output column. name follows the rules of a field
 * name; factories copy it.
 *
 * In the partial phase, COUNT_STAR counts the rows of a group and ignores column, SUM adds the
 * Int64 or Float64 input column at column, MIN and MAX give the least and the greatest value of
 * one, COUNT counts the values of one that are not NULL, and AVG reads a Float64 one. In the
 * final phase, column is the input column that holds the measure's partial state, and the
 * states of a group are merged. A COUNT_STAR and a COUNT are Int64 and not nullable, and their
 * state is that count; a SUM, a MIN and a MAX have their column's type and are nullable. An AVG
 * is Float64 and nullable: its partial phase gives its sum under the measure's name and its
 * Int64 count under `<name>.count`, and its final phase reads the sum at column and the count
 * after it. In the single phase a measure reads its input as in the partial phase and gives its
 * final value: an AVG is one column.
 */
typedef struct sirius_measure {
  sirius_aggregate_function function;
  size_t column;
  const char* name;
  size_t name_size;
} sirius_measure;
/** Create one phase of a grouped aggregation. keys are distinct zero-based input column
 * positions. The output schema is the key columns in the given order, as the input declares
 * them, followed by one column per measure (two for a partial SIRIUS_AGGREGATE_AVG: its sum,
 * then its count as `<name>.count`), so the output of a partial aggregate is the state a final
 * aggregate reads. A partial aggregate may run once per worker; a final aggregate
 * needs every state of a group in its input, and a single aggregate every row of it. At least
 * one key or measure is required, and
 * output names must be unique. With keys and no measure, every phase gives the distinct keys:
 * the output schema is the keys, which are also the state between a partial and a final
 * aggregate. input and out_node must not be NULL; keys may be NULL when
 * key_count is zero, and measures when measure_count is zero.
 * @code{.c}
 * size_t key = 0;
 * sirius_measure count = {SIRIUS_AGGREGATE_COUNT_STAR, 0, "cnt", 3};
 * sirius_plan_node *partial = NULL;
 * sirius_status status = sirius_plan_aggregate(scan, SIRIUS_AGGREGATE_PARTIAL, &key, 1,
 * &count, 1, &partial, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_aggregate(const sirius_plan_node* input,
                                                  sirius_aggregate_phase phase,
                                                  const size_t* keys,
                                                  size_t key_count,
                                                  const sirius_measure* measures,
                                                  size_t measure_count,
                                                  sirius_plan_node** out_node,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Fixed-width selector of the rows a hash join returns. */
typedef uint32_t sirius_join_type;
enum {
  SIRIUS_JOIN_INNER                = 1,
  SIRIUS_JOIN_LEFT_SEMI            = 2,
  SIRIUS_JOIN_LEFT                 = 3,
  SIRIUS_JOIN_RIGHT_SEMI           = 4,
  SIRIUS_JOIN_RIGHT_ANTI           = 5,
  SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI = 6,
  SIRIUS_JOIN_RIGHT                = 7
};
/** Borrowed options of sirius_plan_hash_join(). filters are the runtime filters the join
 * builds, and may be NULL when filter_count is zero. Factories copy the descriptors.
 */
typedef struct sirius_join_options {
  const sirius_runtime_filter* filters;
  size_t filter_count;
} sirius_join_options;
/** Join two inputs on equal keys with a hash table of the second input, the build side; the
 * first input, the probe side, is matched against it. `probe_keys[i]` and `build_keys[i]` are
 * zero-based columns of one type, and key_count is at least 1. The two sides are not swapped.
 *
 * SIRIUS_JOIN_INNER returns the pairs of rows whose keys are equal and not NULL: the output is
 * the probe's columns, then the build's, and their names are unique together.
 * SIRIUS_JOIN_LEFT_SEMI returns each probe row that has such a match in the build input, one
 * time: the output is the probe's columns only. SIRIUS_JOIN_LEFT, a left outer join, returns
 * each probe row with each of its matches, and one time with NULL build columns if it has none:
 * the output is the inner join's, with the build's columns nullable. SIRIUS_JOIN_RIGHT_SEMI
 * returns each build row that has a match in the probe input, one time: the output is the
 * build's columns only, and the first input still probes. SIRIUS_JOIN_RIGHT_ANTI returns each
 * build row that has no match in the probe input: the output is the build's columns only, and
 * the first input still probes. SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI is SQL's NOT IN: it returns
 * each probe row that has no match in the build input, but no row at all if a build key is
 * NULL, and no probe row whose key is NULL unless the build input is empty. Its output is the
 * probe's columns only and key_count is 1. A NULL build key counts where the join sees it, so
 * each worker of a stage reads the whole build input, as a broadcast gives it.
 * SIRIUS_JOIN_RIGHT, a right outer join, returns each build row with each of its matches, and
 * one time with NULL probe columns if it has none: the output is the inner join's, with the
 * probe's columns nullable, and the first input still probes. Any other type is refused.
 *
 * options may be NULL: the join then builds no runtime filter. options->filters are the runtime
 * filters the join builds, for the scans of its probe input that name the same ids. column is
 * less than key_count, wait is SIRIUS_FILTER_WAIT_NEVER, as the wait is stated on the scan end,
 * and the join names an id once. An inner and a left semi join build filters; a left join keeps
 * the probe rows without a match, so it builds none, and a right semi, a right anti, a null-aware
 * left anti and a right join build none either: for the five filter_count is zero.
 * @code{.c}
 * size_t order_key = 0, line_key = 0;
 * sirius_plan_node *joined = NULL;
 * sirius_status status = sirius_plan_hash_join(orders, lines, SIRIUS_JOIN_INNER, &order_key,
 *                                              &line_key, 1, NULL, &joined, NULL);
 * sirius_runtime_filter filter = {7, 0, SIRIUS_FILTER_WAIT_NEVER};
 * sirius_join_options merged = {&filter, 1};
 * sirius_plan_node *filtering = NULL;
 * if (status == SIRIUS_SUCCESS)
 *   status = sirius_plan_hash_join(lines, orders, SIRIUS_JOIN_INNER, &line_key, &order_key, 1,
 *                                  &merged, &filtering, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_hash_join(const sirius_plan_node* probe,
                                                  const sirius_plan_node* build,
                                                  sirius_join_type type,
                                                  const size_t* probe_keys,
                                                  const size_t* build_keys,
                                                  size_t key_count,
                                                  const sirius_join_options* options,
                                                  sirius_plan_node** out_node,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Pair each row of the first input, the probe side, with each row of the second, the build
 * side: an inner nested-loop join without a condition. The output is the probe's columns, then
 * the build's, and their names are unique together. The two sides are not swapped. A condition
 * on the pairs is a filter over this node (sirius_plan_filter()), whose predicate reads the
 * output columns. A worker pairs the rows it reads: on a stage of several workers each reads
 * the whole build input, as a broadcast gives it. The join builds no runtime filter. probe,
 * build and out_node must not be NULL.
 * @code{.c}
 * sirius_plan_node *pairs = NULL;
 * sirius_status status = sirius_plan_nested_loop_join(sums, total, &pairs, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_nested_loop_join(const sirius_plan_node* probe,
                                                         const sirius_plan_node* build,
                                                         sirius_plan_node** out_node,
                                                         sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
/** Borrow the build input of a hash join or a nested-loop join; NULL for any other node.
 * sirius_plan_node_input() returns its probe input. The returned node is owned by node.
 * @code{.c}
 * sirius_plan_node *build = sirius_plan_node_build_input(joined);
 * @endcode
 */
SIRIUS_EXPORT sirius_plan_node* sirius_plan_node_build_input(const sirius_plan_node* node)
  SIRIUS_C_NOEXCEPT;
/** Borrowed descriptor of one sort key: a zero-based input column, its direction, and where
 * its NULLs go. descending and nulls_first are exactly 0 or 1. */
typedef struct sirius_sort_key {
  size_t column;
  uint32_t descending;
  uint32_t nulls_first;
} sirius_sort_key;
/** Order the rows of the input by the keys, the first key most significant. The node keeps
 * its input's schema. key_count is at least 1, and a column is a key at most once.
 * @code{.c}
 * sirius_sort_key keys[] = {{0, 0, 0}, {1, 0, 0}};
 * sirius_plan_node *sorted = NULL;
 * sirius_status status = sirius_plan_sort(merged, keys, 2, &sorted, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_sort(const sirius_plan_node* input,
                                             const sirius_sort_key* keys,
                                             size_t key_count,
                                             sirius_plan_node** out_node,
                                             sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Keep the first limit rows of the input in the order of the keys, the first key most
 * significant. The node keeps its input's schema. key_count and limit are at least 1, and a
 * column is a key at most once.
 * @code{.c}
 * sirius_sort_key keys[] = {{0, 1, 0}, {1, 0, 0}};
 * sirius_plan_node *first = NULL;
 * sirius_status status = sirius_plan_top_n(merged, 100, keys, 2, &first, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_top_n(const sirius_plan_node* input,
                                              uint64_t limit,
                                              const sirius_sort_key* keys,
                                              size_t key_count,
                                              sirius_plan_node** out_node,
                                              sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Return the expression result type; zero for NULL.
 * @code{.c}
 * sirius_data_type type = sirius_expression_type(predicate);
 * @endcode
 */
SIRIUS_EXPORT sirius_data_type sirius_expression_type(const sirius_expression* expression)
  SIRIUS_C_NOEXCEPT;
/** Return 1 when the result may be NULL, otherwise 0. Returns 0 for a NULL handle.
 * @code{.c}
 * uint32_t nullable = sirius_expression_nullable(predicate);
 * @endcode
 */
SIRIUS_EXPORT uint32_t sirius_expression_nullable(const sirius_expression* expression)
  SIRIUS_C_NOEXCEPT;
/** Return the physical node kind; zero for NULL.
 * @code{.c}
 * sirius_plan_node_kind kind = sirius_plan_node_get_kind(filtered);
 * @endcode
 */
SIRIUS_EXPORT sirius_plan_node_kind sirius_plan_node_get_kind(const sirius_plan_node* node)
  SIRIUS_C_NOEXCEPT;
/** Borrow the input of a node that has one, or the probe input of a hash join or a nested-loop
 * join; NULL for a scan or a NULL node. The returned node is
 * owned by node. Retain it before releasing node if it is needed independently.
 * @code{.c}
 * sirius_plan_node *input = sirius_plan_node_input(filtered);
 * @endcode
 */
SIRIUS_EXPORT sirius_plan_node* sirius_plan_node_input(const sirius_plan_node* node)
  SIRIUS_C_NOEXCEPT;
/** Borrow the immutable output schema; NULL for a NULL node. The returned schema is
 * owned by node. Retain it before releasing node if it is needed independently.
 * @code{.c}
 * sirius_schema *schema = sirius_plan_node_schema(scan);
 * @endcode
 */
SIRIUS_EXPORT sirius_schema* sirius_plan_node_schema(const sirius_plan_node* node)
  SIRIUS_C_NOEXCEPT;
/** Create a single-root physical plan without binding any runtime resources.
 * root and out_plan must not be NULL. The result retains root independently.
 * @code{.c}
 * sirius_plan *plan = NULL;
 * sirius_status status = sirius_plan_from_root(filtered, &plan, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_from_root(const sirius_plan_node* root,
                                                  sirius_plan** out_plan,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Translate a serialized Substrait protobuf into an owned immutable plan using the public
 * builder. No source is opened and no GPU or engine context is required. The bytes are
 * borrowed only for this call. Supported relations and types are limited by the consumer;
 * malformed or unsupported plans return SIRIUS_INVALID_ARGUMENT.
 *
 * out must not be NULL and is cleared before work. data may be NULL only when size is zero.
 * Encoded input is limited to 16 MiB. Decoder allocations have no separate budget, and
 * exhaustion during decoding can abort the process. On success, release *out with
 * sirius_plan_release. On failure, *out is NULL and the common diagnostic rules apply.
 * Native allocation failures preserve SIRIUS_ALLOCATION_FAILURE; unexpected failures,
 * including caught Rust panics, return SIRIUS_INTERNAL_ERROR. No exceptions or panics cross
 * the ABI. Thread safety and output-slot rules are those of sirius_plan_node.
 */
SIRIUS_EXPORT sirius_status sirius_plan_from_substrait(const uint8_t* data,
                                                       size_t size,
                                                       sirius_plan** out,
                                                       sirius_error** error) SIRIUS_C_NOEXCEPT;
/** Borrow the immutable root; NULL for a NULL plan. Retain it before releasing plan
 * if it is needed independently.
 * @code{.c}
 * sirius_plan_node *root = sirius_plan_root(plan);
 * @endcode
 */
SIRIUS_EXPORT sirius_plan_node* sirius_plan_root(const sirius_plan* plan) SIRIUS_C_NOEXCEPT;
/** Borrow a NUL-terminated, human-readable description until plan is released.
 * Returns an empty string for NULL. Names and local paths are escaped. Only a scan location
 * accepted as S3 is shown as `s3://<redacted>` instead of its bucket or key; a local path that
 * resembles an S3 URI is still displayed as a path. A plan of one file scan and filters is
 * printed as an indented chain followed by its output schema; any other plan is printed as a
 * tree, one operator per line, root first. Formatting is diagnostic, not a
 * serialization format or stable machine-readable interface.
 * @code{.c}
 * const char *description = sirius_plan_describe(plan);
 * @endcode
 */
SIRIUS_EXPORT const char* sirius_plan_describe(const sirius_plan* plan) SIRIUS_C_NOEXCEPT;
/** Acquire another owning reference without allocating; NULL is allowed.
 * @code{.c}
 * sirius_expression_retain(predicate);
 * @endcode
 */
SIRIUS_EXPORT void sirius_expression_retain(sirius_expression* value) SIRIUS_C_NOEXCEPT;
/** Release one owning reference; NULL is allowed.
 * @code{.c}
 * sirius_expression_release(predicate);
 * predicate = NULL;
 * @endcode
 */
SIRIUS_EXPORT void sirius_expression_release(sirius_expression* value) SIRIUS_C_NOEXCEPT;
/** Acquire another owning reference without allocating; NULL is allowed.
 * @code{.c}
 * sirius_plan_node_retain(scan);
 * @endcode
 */
SIRIUS_EXPORT void sirius_plan_node_retain(sirius_plan_node* value) SIRIUS_C_NOEXCEPT;
/** Release one owning reference; NULL is allowed.
 * @code{.c}
 * sirius_plan_node_release(scan);
 * scan = NULL;
 * @endcode
 */
SIRIUS_EXPORT void sirius_plan_node_release(sirius_plan_node* value) SIRIUS_C_NOEXCEPT;
/** Acquire another owning reference without allocating; NULL is allowed.
 * @code{.c}
 * sirius_plan_retain(plan);
 * @endcode
 */
SIRIUS_EXPORT void sirius_plan_retain(sirius_plan* value) SIRIUS_C_NOEXCEPT;
/** Release one owning reference; NULL is allowed.
 * @code{.c}
 * sirius_plan_release(plan);
 * plan = NULL;
 * @endcode
 */
SIRIUS_EXPORT void sirius_plan_release(sirius_plan* value) SIRIUS_C_NOEXCEPT;
#ifdef __cplusplus
}
#endif
