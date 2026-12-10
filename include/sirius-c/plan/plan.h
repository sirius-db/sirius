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
 * A plan is a tree of nodes. Its leaves are Parquet scans, of a local file, of an S3 object or of
 * a list of byte-range splits of local files, and exchange sources. Over them are filters,
 * project nodes, aggregates, sorts, top-N nodes, hash joins of seven types, nested-loop joins
 * and the sinks and sources of runtime filters. The root can be a terminal, an exchange sink or a
 * named output, which is the input of no node. An exchange sink and an exchange source are the
 * ports of a plan: each states the contract of its edge, and nothing in this API connects two ports
 * or compares their contracts. Expressions are column references, literals, comparisons, AND, OR
 * and NOT, arithmetic, CASE, NULL tests, casts and calls of the builtin functions `like`, `year`
 * and `substring`. Each node retains its inputs. Nodes are never fused or reordered. Node chains
 * and expression trees are limited to 256 levels to bound traversal and destruction stack use.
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
  SIRIUS_NODE_PARQUET_SCAN          = 1,
  SIRIUS_NODE_FILTER                = 2,
  SIRIUS_NODE_AGGREGATE             = 3,
  SIRIUS_NODE_PROJECT               = 4,
  SIRIUS_NODE_SORT                  = 5,
  SIRIUS_NODE_TOP_N                 = 6,
  SIRIUS_NODE_HASH_JOIN             = 7,
  SIRIUS_NODE_NESTED_LOOP_JOIN      = 8,
  SIRIUS_NODE_PARQUET_SPLIT_SCAN    = 9,
  SIRIUS_NODE_EXCHANGE_SINK         = 10,
  SIRIUS_NODE_EXCHANGE_SOURCE       = 11,
  SIRIUS_NODE_OUTPUT                = 12,
  SIRIUS_NODE_RUNTIME_FILTER_SINK   = 13,
  SIRIUS_NODE_RUNTIME_FILTER_SOURCE = 14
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
 * literal POSIX filename. Relative paths use the working directory at preparation time.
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
 * construction does not select a store. Preparation currently refuses S3 sources. Once it
 * supports them, it can still refuse an S3 location that construction accepts: the current
 * object-store prefix matcher cannot serve a key containing `%`, an empty segment, a `.` or
 * `..` segment, or a trailing slash.
 *
 * Construction opens no source and infers no schema. Preparation binds the source
 * and checks engine support. The file schema is checked at open and optionally
 * during preparation. schema and out_node must not be NULL.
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
/** Borrowed description of one split: the byte range [offset, offset + length) of one local
 * Parquet file. path follows the rules of sirius_plan_scan_parquet. length is nonzero and
 * offset + length does not overflow. A split owns the row groups that start inside its range,
 * so splits that cover a file without overlap read each of its rows once. Factories copy paths.
 */
typedef struct sirius_scan_split {
  const char* path;
  size_t path_size;
  uint64_t offset;
  uint64_t length;
} sirius_scan_split;
/** Describe a scan of local Parquet files by an explicit, nonempty list of splits. table is a
 * nonempty UTF-8 display name for the source. schema names the columns the scan reads, in output
 * order; they are matched to file columns by name, and other file columns are not read. Two
 * splits of one path must not overlap. No file is opened; preparation must bind the files and
 * check their schemas. splits, schema, and out_node must not be NULL.
 * @code{.c}
 * sirius_scan_split split = {"data.parquet", 12, 0, 4096};
 * sirius_plan_node *scan = NULL;
 * sirius_status status =
 *   sirius_plan_scan_parquet_splits("weather", 7, &split, 1, schema, &scan, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_scan_parquet_splits(const char* table,
                                                            size_t table_size,
                                                            const sirius_scan_split* splits,
                                                            size_t split_count,
                                                            const sirius_schema* schema,
                                                            sirius_plan_node** out_node,
                                                            sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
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
/** Create a non-null Float64 literal with no input scope. Every value is accepted, also an
 * infinity and NaN; sirius_expression_compare() states their order. out_expression must not be
 * NULL.
 * @code{.c}
 * sirius_expression *half = NULL;
 * sirius_status status = sirius_expression_literal_float64(0.5, &half, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_literal_float64(
  double value, sirius_expression** out_expression, sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Create a non-null IEEE 754 binary32 literal with no input scope. Every value is accepted,
 * including infinity and NaN. Comparisons follow the Float64 rules. out_expression must not
 * be NULL.
 * @code{.c}
 * sirius_expression *half = NULL;
 * sirius_status status = sirius_expression_literal_float32(0.5f, &half, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_literal_float32(
  float value, sirius_expression** out_expression, sirius_error** out_error) SIRIUS_C_NOEXCEPT;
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
/** Combine two or more Boolean expressions of compatible scopes with SQL three-valued AND or
 * OR. operands holds operand_count expressions, at least 2. The result is Boolean, nullable if
 * any operand is nullable. Its depth is one more than that of its deepest operand, whatever
 * their number, so a long conjunction needs no balancing. operands, each operand and
 * out_expression must not be NULL.
 * @code{.c}
 * const sirius_expression *operands[] = {first, second, third};
 * sirius_expression *all = NULL;
 * sirius_status status = sirius_expression_logical(SIRIUS_LOGICAL_AND, operands, 3, &all, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_logical(sirius_logical operation,
                                                      const sirius_expression* const* operands,
                                                      size_t operand_count,
                                                      sirius_expression** out_expression,
                                                      sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Fixed-width selector of a binary operator. */
typedef uint32_t sirius_binary_operator;
enum {
  SIRIUS_BINARY_ADD      = 0,
  SIRIUS_BINARY_SUBTRACT = 1,
  SIRIUS_BINARY_MULTIPLY = 2,
  SIRIUS_BINARY_DIVIDE   = 3
};
/** Apply a binary operator to two expressions of one type and of compatible scopes. Operands
 * are not coerced; sirius_expression_cast() converts one. The operators add, subtract, multiply
 * and divide Int64 or Float64 operands. The result has the operands' type and is nullable if
 * either operand is nullable. Only Float64 operands can be divided; a zero divisor gives an
 * infinity or NaN, as IEEE 754 defines, not NULL. The result of an Int64 addition, subtraction
 * or multiplication that does not fit in Int64 is not specified yet: a caller cannot rely on an
 * error or on wrapping until a selector of the overflow behaviour, an error or wrapping to
 * begin with, is added. left, right and out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *area = NULL;
 * sirius_status status =
 *   sirius_expression_binary(width, SIRIUS_BINARY_MULTIPLY, height, &area, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_binary(const sirius_expression* left,
                                                     sirius_binary_operator operation,
                                                     const sirius_expression* right,
                                                     sirius_expression** out_expression,
                                                     sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Compare two expressions with identical types and compatible scopes. An unscoped
 * expression is compatible with either scope; otherwise both must reference the same input node.
 * Int64, Int32, Float32, Float64, Date32 and String support all comparisons, strings by byte order;
 * Boolean supports equality and inequality. Floating-point values compare as numbers, where -0.0 is
 * equal to 0.0; NaN is equal to NaN and greater than every other value, also than positive
 * infinity. The result is Boolean, nullable if either operand is nullable. SQL NULL comparisons
 * produce NULL. left, right, and out_expression must not be NULL.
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
/** Create a named local output terminal, preserving the input schema. The name is copied
 * and must be nonempty UTF-8 without embedded NUL bytes.
 * Prepare requires this node at the root. input must be a nonterminal node.
 * The terminal retains its input. For counts-only execution, select SIRIUS_OUTPUT_DISCARD
 * with sirius_prepare_options_create_with_output_delivery() before preparing the plan.
 */
SIRIUS_EXPORT sirius_status sirius_plan_output(const sirius_plan_node* input,
                                               const char* name,
                                               size_t name_size,
                                               sirius_plan_node** out_node,
                                               sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** One branch of a sirius_expression_case(): value where the Boolean condition is true. Both
 * are borrowed for the call. */
typedef struct sirius_case_branch {
  const sirius_expression* condition;
  const sirius_expression* value;
} sirius_case_branch;
/** Choose between expressions of one type and of compatible scopes: the value of the first of
 * the branch_count branches, at least 1, whose condition is true, and otherwise where no
 * condition is true. A condition that is false or NULL does not choose its branch. The result
 * has the type of the values and is nullable if a value or otherwise is. Its depth is one more
 * than that of the deepest of the conditions, the values and otherwise, whatever the number of
 * branches. branches, each condition and value, otherwise and out_expression must not be NULL.
 * @code{.c}
 * const sirius_case_branch branches[] = {{is_urgent, two}, {is_high, one}};
 * sirius_expression *priority = NULL;
 * sirius_status status = sirius_expression_case(branches, 2, zero, &priority, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_case(const sirius_case_branch* branches,
                                                   size_t branch_count,
                                                   const sirius_expression* otherwise,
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
 * NOT LIKE is the opposite of a `like` call. input and out_expression must not be NULL.
 * @code{.c}
 * sirius_expression *plain = NULL;
 * sirius_status status = sirius_expression_not(special, &plain, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_not(const sirius_expression* input,
                                                  sirius_expression** out_expression,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Convert an expression to another type. No operation converts an operand by itself, so every
 * conversion in a plan is a cast. type is the type of the result. The casts are:
 *
 * Every pair of distinct types among Boolean, Int32, Int64, Float32 and Float64 is supported:
 * - Boolean to numeric gives exactly 0 for false and 1 for true. Numeric to Boolean gives
 *   false for either signed zero and true otherwise, including NaN and infinities. It does not
 *   round or convert to an integer first.
 * - Integer to integer is exact when the value fits. Int64 to Int32 fails at execution if the
 *   value is outside [-2147483648, 2147483647]; it never wraps or clamps.
 * - Integer to floating point rounds to the nearest representable value, with ties to even.
 *   Int32 to Float64 is exact. Float32 represents every integer through magnitude 2^24, and
 *   Float64 through 2^53; larger integers can lose precision.
 * - Floating point to integer rounds to the nearest integer, with ties to even, then checks
 *   the target range. NaN, infinities and rounded values outside that range fail at execution.
 * - Float32 to Float64 is exact. Float64 to Float32 rounds to nearest with ties to even and
 *   allows precision loss, subnormal results and underflow to signed zero. A finite input
 *   whose conversion becomes infinity fails at execution; existing infinities and NaNs convert.
 *
 * Conversion failure is an execution error, not NULL or a wrapped value. Construction does
 * not evaluate literal operands or check their values. This function is an ordinary cast,
 * not TRY_CAST. Engine preparation checks support before execution.
 *
 * Any other pair of types, also a cast to the type of input, is refused. The result has the
 * nullability and the scope of input, and is NULL where input is. input and out_expression must
 * not be NULL.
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
/** Call a builtin function by name. name is name_size bytes that need not end in NUL, matched
 * exactly: the names are lower case. arguments holds the argument_count expressions that the
 * function takes, as stated below. The result has the nullability and the scope of the first
 * argument. An unknown name, another argument count, an argument of another type and an
 * expression where a literal is required are refused, with a diagnostic that names the
 * function. name, arguments, each argument and out_expression must not be NULL.
 *
 * - `like` takes a String expression and a pattern, a String literal that is not NULL, and
 *   states whether the expression matches it, as a Boolean. In the pattern `%` matches any run
 *   of characters, also an empty one, `_` matches one character, and any other character
 *   matches itself. There is no escape character.
 * - `year` takes a Date32 expression and gives its calendar year as an Int64, 1995 for
 *   1995-03-15.
 * - `substring` takes a String expression, a start and a length, and gives length characters of
 *   the expression from character start, where the first character is 1, as a String: fewer
 *   where the string ends before, and an empty string where it ends before start. start is an
 *   Int32 literal of at least 1 and length an Int32 literal of at least 0.
 * @code{.c}
 * const sirius_expression *arguments[] = {type, pattern};
 * sirius_expression *promo = NULL;
 * sirius_status status = sirius_expression_call("like", 4, arguments, 2, &promo, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_expression_call(const char* name,
                                                   size_t name_size,
                                                   const sirius_expression* const* arguments,
                                                   size_t argument_count,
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
 * sirius_named_expression columns[] = {{area, "area", 4}};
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
/** Fixed-width selector of what an aggregate computes from its input.
 * SIRIUS_AGGREGATE_SINGLE computes the final value of each measure from the rows of the input.
 * SIRIUS_AGGREGATE_PARTIAL computes the state of each measure, per group, from the rows of the
 * input. SIRIUS_AGGREGATE_FINAL merges the states of its input into the final value of each
 * measure. */
typedef uint32_t sirius_aggregate_phase;
enum { SIRIUS_AGGREGATE_SINGLE = 1, SIRIUS_AGGREGATE_PARTIAL = 2, SIRIUS_AGGREGATE_FINAL = 3 };
/** Borrowed description of one aggregate output column. name follows the rules of a field
 * name; factories copy it.
 *
 * COUNT_STAR counts the rows of a group and ignores column. It is Int64 and not nullable. Every
 * other function reads the input column at column:
 * - COUNT counts the values that are not NULL, of a column of any type. It is Int64 and not
 *   nullable.
 * - MIN and MAX give the least and greatest value, with the column's type and a nullable
 *   result. Boolean false is less than true. Results for Float32 or Float64 NaN are unspecified.
 * - SUM adds Int32, Int64, Float32 or Float64 values. Integer inputs produce nullable Int64;
 *   floating inputs produce nullable Float64. In SINGLE, an integer sum outside Int64 fails
 *   the query. Overflow in PARTIAL and FINAL is unspecified. Selecting error or wrapping
 *   behavior is future work, as for sirius_expression_binary().
 * - AVG gives the mean of an Int32, Int64, Float32 or Float64 column. It is Float64 and nullable.
 *
 * A SUM or an AVG of a column of another type is refused. In a FINAL aggregate column is the
 * first column of the measure's state, also for a COUNT_STAR.
 */
typedef struct sirius_measure {
  sirius_aggregate_function function;
  size_t column;
  const char* name;
  size_t name_size;
} sirius_measure;
/** The state of one measure of a PARTIAL aggregate: the function and the type of its input
 * column (COUNT_STAR has no input: input is 0). A state is one column, of the type the function
 * has over that input and nullable as a measure of that function is. The state of an AVG is two
 * columns: the sum of its input, typed and nullable as a SUM of that input, then the Int64
 * count of its values that are not NULL, which is not nullable. */
typedef struct sirius_aggregate_state {
  sirius_aggregate_function function;
  sirius_data_type input;
} sirius_aggregate_state;
/** Create a grouped aggregation in the stated phase; any other phase is refused. keys are
 * distinct zero-based input column positions. At least one key or measure is required, and
 * output names must be unique. input and out_node must not be NULL; keys may be NULL when
 * key_count is zero, and measures when measure_count is zero.
 *
 * SIRIUS_AGGREGATE_SINGLE computes final values from the rows of the input. The output schema is
 * the key columns in the given order, as the input declares them, followed by one column per
 * measure. With keys and no measure, the aggregate gives the distinct keys: the output schema is
 * the keys. Without keys the output is exactly one row, also over an input of no rows: there a
 * COUNT_STAR and a COUNT are 0 and every other measure is NULL. With keys, an input of no rows
 * gives no rows.
 *
 * SIRIUS_AGGREGATE_PARTIAL computes, for the rows of its input, the state of each measure per
 * group. Its measures read the input as those of a SINGLE do. The output schema is the key
 * columns, followed by the state columns of each measure in order (sirius_aggregate_state). A
 * state of one column has the measure's name. The sum of an AVG has the measure's name and its
 * count the name `<name>[count]`. The names of state columns only label them: a FINAL aggregate
 * and a port find a state by its position.
 *
 * A node has states when it is a PARTIAL aggregate, which has one sirius_aggregate_state per
 * measure, or an exchange source whose port states them. Its key columns are the columns before
 * its state columns. No other node has states: a filter or a project node over one has none.
 *
 * SIRIUS_AGGREGATE_FINAL merges states into final values. Its input has states equal, in order,
 * to its measures: `measures[i].function` is the function of state i and `measures[i].column`
 * the first column of state i. Its keys are the key columns of its input in order: `keys[i]` is
 * i, and key_count is their number. With no measure its input has no state columns, and its
 * keys are all the columns of its input in order. Anything else is refused. The output schema
 * is what a SINGLE gives over the rows the states were computed from: the keys, then one column
 * per measure, of the type a SINGLE gives for that function and input type.
 * @code{.c}
 * size_t key = 0;
 * sirius_measure count = {SIRIUS_AGGREGATE_COUNT_STAR, 0, "cnt", 3};
 * sirius_plan_node *counted = NULL;
 * sirius_status status = sirius_plan_aggregate(scan, SIRIUS_AGGREGATE_SINGLE, &key, 1,
 * &count, 1, &counted, NULL);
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
/** Fixed-width selector of the rows a hash join returns, named by its left and right input. */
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
/** Fixed-width selector of the build side of a join: the input whose rows the join holds, a
 * hash join in its hash table, while it reads the other input. SIRIUS_JOIN_BUILD_AUTO states no
 * side and leaves the choice to preparation. The build side changes neither the rows a join
 * returns nor its output columns. */
typedef uint32_t sirius_join_build_side;
enum { SIRIUS_JOIN_BUILD_AUTO = 0, SIRIUS_JOIN_BUILD_LEFT = 1, SIRIUS_JOIN_BUILD_RIGHT = 2 };
/** Join two inputs on equal keys. left is the first input and right the second: `left_keys[i]`
 * and `right_keys[i]` are zero-based columns of one type, and key_count is at least 1. The inputs
 * are not swapped.
 *
 * SIRIUS_JOIN_INNER returns the pairs of rows whose keys are equal and not NULL: the output is
 * left's columns, then right's, and their names are unique together. SIRIUS_JOIN_LEFT_SEMI
 * returns each left row that has such a match in right, one time: the output is left's columns
 * only. SIRIUS_JOIN_LEFT, a left outer join, returns each left row with each of its matches,
 * and one time with NULL right columns if it has none: the output is the inner join's, with
 * right's columns nullable. SIRIUS_JOIN_RIGHT_SEMI returns each right row that has a match in
 * left, one time: the output is right's columns only. SIRIUS_JOIN_RIGHT_ANTI returns each right
 * row that has no match in left: the output is right's columns only.
 * SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI is SQL's NOT IN: it returns each left row that has no match
 * in right, but no row at all if a right key is NULL, and no left row whose key is NULL unless
 * right is empty. Its output is left's columns only and key_count is 1. A NULL right key counts
 * only where the join reads it, so the join must read every right row, not a part of them.
 * SIRIUS_JOIN_RIGHT, a right outer join, returns each right row with each of its
 * matches, and one time with NULL left columns if it has none: the output is the inner join's,
 * with left's columns nullable. Any other type is refused.
 *
 * build_side names the input whose rows make the hash table: left for SIRIUS_JOIN_BUILD_LEFT and
 * right for SIRIUS_JOIN_BUILD_RIGHT. SIRIUS_JOIN_BUILD_AUTO leaves the choice to preparation.
 * Any other value is refused. Every type takes each of the three: construction checks types,
 * not what an engine supports. left, right and out_node must not be NULL.
 * @code{.c}
 * size_t order_key = 0, line_key = 0;
 * sirius_plan_node *joined = NULL;
 * sirius_status status =
 *   sirius_plan_hash_join(orders, lines, SIRIUS_JOIN_INNER, SIRIUS_JOIN_BUILD_RIGHT, &order_key,
 *                         &line_key, 1, &joined, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_hash_join(const sirius_plan_node* left,
                                                  const sirius_plan_node* right,
                                                  sirius_join_type type,
                                                  sirius_join_build_side build_side,
                                                  const size_t* left_keys,
                                                  const size_t* right_keys,
                                                  size_t key_count,
                                                  sirius_plan_node** out_node,
                                                  sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** Pair each row of left, the first input, with each row of right, the second: an inner
 * nested-loop join without a condition. The output is left's columns, then right's, and their
 * names are unique together. The inputs are not swapped. A condition on the pairs is a filter
 * over this node (sirius_plan_filter()), whose predicate reads the output columns. build_side
 * names the input whose rows the join holds while it reads the other, as for
 * sirius_plan_hash_join(): any of the three values is accepted and any other is refused. The
 * join pairs the rows it reads, so it must read every row of the input it holds, not a part of
 * them. left, right and out_node must not be NULL.
 * @code{.c}
 * sirius_plan_node *pairs = NULL;
 * sirius_status status =
 *   sirius_plan_nested_loop_join(sums, total, SIRIUS_JOIN_BUILD_RIGHT, &pairs, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_nested_loop_join(const sirius_plan_node* left,
                                                         const sirius_plan_node* right,
                                                         sirius_join_build_side build_side,
                                                         sirius_plan_node** out_node,
                                                         sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
/** Borrow the right input, the second, of a hash join or a nested-loop join; NULL for any other
 * node and for a NULL node. sirius_plan_node_input() gives the left input. The returned node is
 * owned by node. Retain it before releasing node if it is needed independently.
 * @code{.c}
 * sirius_plan_node *right = sirius_plan_node_right_input(joined);
 * @endcode
 */
SIRIUS_EXPORT sirius_plan_node* sirius_plan_node_right_input(const sirius_plan_node* node)
  SIRIUS_C_NOEXCEPT;
/** Return the build side that a hash join or a nested-loop join states. Any other node and a
 * NULL node state none and also give SIRIUS_JOIN_BUILD_AUTO, so check the node kind to tell a
 * join that leaves the choice to preparation from a node that is not a join.
 * @code{.c}
 * sirius_join_build_side side = sirius_plan_node_join_build_side(joined);
 * @endcode
 */
SIRIUS_EXPORT sirius_join_build_side sirius_plan_node_join_build_side(const sirius_plan_node* node)
  SIRIUS_C_NOEXCEPT;
/** Fixed-width selector of the direction of a sort key: least value first, or greatest. */
typedef uint32_t sirius_sort_direction;
enum { SIRIUS_SORT_ASCENDING = 0, SIRIUS_SORT_DESCENDING = 1 };
/** Fixed-width selector of where the NULLs of a sort key go: after every value, or before. */
typedef uint32_t sirius_null_order;
enum { SIRIUS_NULLS_LAST = 0, SIRIUS_NULLS_FIRST = 1 };
/** Borrowed descriptor of one sort key: a zero-based input column, its direction, and where
 * its NULLs go. */
typedef struct sirius_sort_key {
  size_t column;
  sirius_sort_direction direction;
  sirius_null_order nulls;
} sirius_sort_key;
/** Order the rows of the input by the keys, the first key most significant. The node keeps
 * its input's schema. key_count is at least 1, and a column is a key at most once.
 * @code{.c}
 * sirius_sort_key keys[] = {{0, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST},
 *                           {1, SIRIUS_SORT_DESCENDING, SIRIUS_NULLS_FIRST}};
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
 * sirius_sort_key keys[] = {{0, SIRIUS_SORT_DESCENDING, SIRIUS_NULLS_LAST},
 *                           {1, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST}};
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
/** How the rows of an edge are spread over its partitions. HASH: a row goes to the partition
 * chosen by the hash of its key columns, so rows with equal keys reach one partition. SINGLE: the
 * edge has one partition, which gets every row. BROADCAST: every partition gets every row. */
typedef uint32_t sirius_partition_scheme;
enum { SIRIUS_PARTITION_HASH = 1, SIRIUS_PARTITION_SINGLE = 2, SIRIUS_PARTITION_BROADCAST = 3 };
/** The hash function of a HASH scheme. SIRIUS_HASH_MURMUR3: the 32-bit MurmurHash3 of the key
 * columns, modulo the partition count. */
typedef uint32_t sirius_hash_function;
enum { SIRIUS_HASH_MURMUR3 = 1 };
/** Borrowed contract of one end of an edge. The sink and every source of an edge state the same
 * contract. edge_id is the number the ends of the edge share. keys are the key columns of a HASH
 * scheme: one or more distinct zero-based positions in the columns that cross the edge; hash is
 * its hash function. SINGLE and BROADCAST take no keys and hash 0. partition_count is the number
 * of partitions, at least 1, and 1 for SINGLE. sender_count is the number of sinks that send on
 * the edge, at least 1. states are the states that cross the edge, in the order of their columns,
 * which are the last columns that cross it: those of a PARTIAL aggregate whose output is sent.
 * state_count is 0, and states may be NULL, for an edge that carries no states. Factories copy
 * the keys and the states. */
typedef struct sirius_port {
  uint32_t edge_id;
  sirius_partition_scheme scheme;
  sirius_hash_function hash;
  const size_t* keys;
  size_t key_count;
  uint32_t partition_count;
  uint32_t sender_count;
  const sirius_aggregate_state* states;
  size_t state_count;
} sirius_port;
/** Send the rows of input on an edge. The node is a terminal: it keeps its input's schema, which
 * is what crosses the edge, and cannot be the input of another node. The key positions of a HASH
 * scheme are columns of input. Over an input that has states, a port with a state_count of 0
 * states the states of the input, and any other states must equal them; over an input without
 * states state_count is 0. A port that breaks a rule of sirius_port is refused. input, port and
 * out_node must not be NULL.
 * @code{.c}
 * size_t key = 0;
 * sirius_port port = {2, SIRIUS_PARTITION_HASH, SIRIUS_HASH_MURMUR3, &key, 1, 4, 2, NULL, 0};
 * sirius_plan_node *sink = NULL;
 * sirius_status status = sirius_plan_exchange_sink(counted, &port, &sink, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_exchange_sink(const sirius_plan_node* input,
                                                      const sirius_port* port,
                                                      sirius_plan_node** out_node,
                                                      sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** The rows of one partition of an edge. schema declares the columns that arrive, by position;
 * the key positions of a HASH scheme are columns of schema. partition is the partition this
 * source receives, less than port->partition_count. The source ends once port->sender_count
 * senders have ended the edge. The states of the port fit schema: its last columns have the
 * types of the state columns in order, as a PARTIAL aggregate gives them. Each state names a
 * known function and an input type that function reads. A port that breaks a rule of
 * sirius_port is refused. schema, port and out_node must not be NULL.
 * @code{.c}
 * size_t key = 0;
 * sirius_aggregate_state count = {SIRIUS_AGGREGATE_COUNT_STAR, 0};
 * sirius_port port = {2, SIRIUS_PARTITION_HASH, SIRIUS_HASH_MURMUR3, &key, 1, 4, 2, &count, 1};
 * sirius_plan_node *source = NULL;
 * sirius_status status = sirius_plan_exchange_source(schema, &port, 3, &source, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_exchange_source(const sirius_schema* schema,
                                                        const sirius_port* port,
                                                        uint32_t partition,
                                                        sirius_plan_node** out_node,
                                                        sirius_error** out_error) SIRIUS_C_NOEXCEPT;
/** What the source end of a runtime filter waits for. NEVER: its input starts at once and the
 * filter applies to the rows read after it arrives. BUILD: the node produces no row before the
 * sink of the filter has its input complete. */
typedef uint32_t sirius_filter_wait;
enum { SIRIUS_FILTER_WAIT_NEVER = 0, SIRIUS_FILTER_WAIT_BUILD = 1 };
/** The sink of runtime filter filter_id: lets every row of input pass, and gives the filter the
 * values of column once its input is complete. The node keeps its input's schema. column is a
 * zero-based column of input.
 *
 * A filter id names one filter port of an execution: one sink gives the filter its values, and
 * any number of sources, in any plan of the execution, apply it. The contract of the port is
 * the type of the column. Construction checks neither that contract nor that a sink and a
 * source of one id are in one plan, and it accepts either node over any input: which positions
 * an engine runs is not checked here. input and out_node must not be NULL.
 * @code{.c}
 * sirius_plan_node *held = NULL;
 * sirius_status status = sirius_plan_runtime_filter_sink(orders, 5, 0, &held, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_runtime_filter_sink(const sirius_plan_node* input,
                                                            uint32_t filter_id,
                                                            size_t column,
                                                            sirius_plan_node** out_node,
                                                            sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
/** A source of runtime filter filter_id: keeps the rows of input whose column can match a value
 * the filter holds. It can let extra rows pass and never drops a row that matches. The node
 * keeps its input's schema. column is a zero-based column of input, and wait is one of the two
 * values of sirius_filter_wait; any other is refused. The filter id is that of
 * sirius_plan_runtime_filter_sink(). input and out_node must not be NULL.
 * @code{.c}
 * sirius_plan_node *kept = NULL;
 * sirius_status status =
 *   sirius_plan_runtime_filter_source(lines, 5, 0, SIRIUS_FILTER_WAIT_BUILD, &kept, NULL);
 * @endcode
 */
SIRIUS_EXPORT sirius_status sirius_plan_runtime_filter_source(const sirius_plan_node* input,
                                                              uint32_t filter_id,
                                                              size_t column,
                                                              sirius_filter_wait wait,
                                                              sirius_plan_node** out_node,
                                                              sirius_error** out_error)
  SIRIUS_C_NOEXCEPT;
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
/** Borrow the input of a node that has one, or the left input of a hash join or a nested-loop
 * join; NULL for a scan, an exchange source or a NULL node. The returned node is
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
 * sirius_plan_release(). On failure, *out is NULL and the common diagnostic rules apply.
 * Native allocation failures preserve SIRIUS_ALLOCATION_FAILURE; unexpected failures,
 * including caught Rust panics, return SIRIUS_INTERNAL_ERROR. No exceptions or panics cross
 * the ABI. Thread safety and output-slot rules are those of sirius_plan_node.
 *
 * @code{.c}
 * sirius_plan *plan = NULL;
 * sirius_error *error = NULL;
 * sirius_status status = sirius_plan_from_substrait(data, size, &plan, &error);
 * if (status == SIRIUS_SUCCESS) { sirius_plan_release(plan); }
 * sirius_error_destroy(error);
 * @endcode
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
 * printed as an indented chain; any other plan is printed as a tree, one operator per line,
 * root first. Both end with a line that gives the output schema of the root. Formatting is
 * diagnostic, not a serialization format or stable machine-readable interface.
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
