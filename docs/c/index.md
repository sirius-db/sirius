# Sirius C API

The public C API provides a C ABI for embedding Sirius. Include the headers under
`sirius-c/` and link the Sirius library. No C++ types cross this interface.

## Headers and linking

- `<sirius-c/export.h>` defines visibility and C/C++ declaration helpers.
- `<sirius-c/context/config_builder.h>` builds immutable context configurations.
- `<sirius-c/object_store/config_builder.h>` builds immutable object-store configurations.
- `<sirius-c/object_store/registry.h>` maps URI prefixes to object-store configurations.
- `<sirius-c/context/context.h>` creates and owns an engine context.
- `<sirius-c/plan/prepare.h>` binds, inspects, and starts plans.
- `<sirius-c/execution/execution.h>` waits for or releases a running plan.
- `<sirius-c/schema.h>` constructs and inspects immutable typed schemas.
- `<sirius-c/plan/plan.h>` constructs and inspects immutable physical plans.
- `<sirius-c/error.h>` defines fixed-width status codes and owned diagnostics.
- `<sirius-c/version.h>` declares the library's ABI revision.

With CMake, link `sirius::sirius`, or `sirius::sirius_static` when the static package
is enabled. Static consumers must enable CXX in their CMake project and link with
the C++ driver to include the required C++ runtime support. The headers use
C99-compatible declarations.

```c
#include <sirius-c/version.h>

int main(void)
{
    return sirius_abi_version() == SIRIUS_ABI_VERSION ? 0 : 1;
}
```

## Configuration

Create immutable configuration snapshots without accessing GPUs:

```c
#include <sirius-c/context/config_builder.h>
#include <stdio.h>

int main(void)
{
    sirius_context_config_builder *builder = NULL;
    sirius_context_config *config = NULL;
    sirius_error *error = NULL;
    sirius_status status = sirius_context_config_builder_create(&builder, &error);
    if (status == SIRIUS_SUCCESS) {
        status = sirius_context_config_builder_build(builder, &config, &error);
    }
    if (status != SIRIUS_SUCCESS) {
        fprintf(stderr, "Sirius error %u: %s\n", (unsigned)status,
                sirius_error_message(error));
    }
    sirius_error_destroy(error);
    sirius_context_config_release(config);
    sirius_context_config_builder_release(builder);
    return status == SIRIUS_SUCCESS ? 0 : 1;
}
```

Use sirius_context_config_builder_from_yaml() to load the
[YAML configuration schema](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/configuration.md).
The file is read once; builders and built configurations retain its settings independently.
Hardware availability and capacity are checked when initializing an engine.

## Object-store configuration

Describe an S3-compatible object store without contacting it: an endpoint, a region,
credentials, a transport, a signing mode and a CA bundle path. Builders are immutable. Each
`with` function returns a new builder with one field replaced; release the input once the
result replaces it:

```c
#include <sirius-c/object_store/config_builder.h>
#include <string.h>

static sirius_status set_region(sirius_object_store_config_builder **builder,
                                const char *region)
{
    sirius_object_store_config_builder *next = NULL;
    sirius_status status = sirius_object_store_config_builder_with_region(
        *builder, region, strlen(region), &next, NULL);
    if (status == SIRIUS_SUCCESS) {
        sirius_object_store_config_builder_release(*builder);
        *builder = next;
    }
    return status;
}
```

Text fields are byte ranges: they are copied as given, without trimming, and need no
terminator; a size of zero means empty. A range that contains a NUL byte is
SIRIUS_INVALID_ARGUMENT. sirius_object_store_config_builder_build() checks the endpoint, the
region and the keys, and returns SIRIUS_INVALID_CONFIGURATION for the first one it refuses. It
reads no file and consults no I/O backend: the CA bundle path is not opened, and every declared
transport and signing mode is accepted. Diagnostics never contain a field's value; a
diagnostic for SIRIUS_INVALID_CONFIGURATION names the field and the reason. No function
returns a field. See the
[complete C example](https://github.com/sirius-db/sirius/blob/main/test/cmake/installed_consumer/object_store.c).

## Object-store registry

A registry lists the stores a caller may read from: each store is a URI prefix and the
configuration that serves the URIs under it. Registries are immutable.
sirius_object_store_registry_with_store() returns a new registry with one store added, or
replaced when the prefix is already present; release the input once the result replaces it.
One configuration can serve several prefixes.

Register an empty prefix for the S3 fallback, or a prefix such as `s3://bucket/` or
`s3://bucket/data/`. Write the scheme in lowercase. The bucket may contain ASCII letters,
digits, `.`, `_` and `-`; it must not be empty, `.` or `..`. End each prefix component with `/`;
components after the bucket must not be empty, equal `.` or `..`, or contain `%`. A prefix
cannot contain `?` or `#`.

Matching compares the lookup scheme without regard to ASCII case and compares bucket and key
bytes exactly. A nonempty registry refuses an empty key after the bucket/key separator, an
empty, `.` or `..` key segment, a trailing slash, or a literal `%` in the key before selecting
any store, even if only the fallback is registered. For example, plan construction keeps `%2F`
as written; the matcher refuses that key rather than treating it as `/`. Otherwise the longest
matching prefix wins. If no nonempty prefix matches, the fallback can serve only a URI beginning
with `s3://` in either ASCII case.

A NULL prefix pointer with a nonzero size or a NUL byte in the supplied range gives
`SIRIUS_INVALID_ARGUMENT`. A prefix that fails the grammar checks gives
`SIRIUS_INVALID_CONFIGURATION`; an available diagnostic names `uri_prefix` and the reason, not
the supplied value. Building a registry reads no file and consults no I/O backend. No engine API
consumes a registry yet.

## Engine context

Use sirius_context_create() with a built configuration and release the result
with sirius_context_destroy(). Hardware discovery and resource allocation happen
at creation. Only one active Sirius engine per process is supported, including
other Sirius integrations. Before creating another engine, destroy the context and
all of its prepared plans, executions, native batch readers, and Arrow streams. Destroy
readers and release streams even after they reach end of output. The last owner shuts down
the engine on the releasing thread.
Exported Arrow batches own independent host memory. See sirius_context for other
process-wide settings.

## Physical plan construction

Construct plans without a context, a GPU, or any file or network access. The initial subset
supports Boolean and Int64 fields, a Parquet scan of a local file or an S3 object with an
explicit schema, typed column references and literals, comparisons, filters, and a named output
terminal. Each factory returns a complete immutable object or an error. Schema names and column
types are checked during construction. Field names are case-sensitive. Preparation checks engine
support. The scan verifies each file's schema at open. An opt-in mode also verifies it during
preparation.

```text
ParquetScan(schema, location) → Filter(predicate) → Output → Plan
predicate = comparison(column, literal)
```

Use sirius_schema_create(), sirius_plan_scan_parquet(), sirius_expression_column(),
sirius_expression_literal_int64(), sirius_expression_compare(), sirius_plan_filter(),
sirius_plan_output(), and sirius_plan_from_root() to build an executable plan. See
the [complete C example](https://github.com/sirius-db/sirius/blob/main/test/cmake/installed_consumer/plan.c)
for error handling and ownership cleanup.

Use sirius_plan_from_substrait() to construct the same owned plan handle from
serialized Substrait protobuf bytes. It accepts a single local Parquet scan with
nullable i64 columns and optional column-to-literal comparison filters. Set both
byte-range fields (`start` and `length`) to zero for a whole-file scan. The
caller can release the input buffer when the call returns. Release a successful
result with sirius_plan_release().

Nodes retain their inputs and expressions. Releasing temporary handles does not
invalidate the finished plan. Column references belong to one exact input node;
even a node with an identical schema has a different scope. Obtain new references
from a filter's output when constructing another filter.

Inspect the tree structure and output schemas through sirius_plan_root(), sirius_plan_node_get_kind(),
sirius_plan_node_input(), sirius_plan_node_schema(), and sirius_schema_field().
These functions expose node kinds, input links, and schemas; construction neither combines
filters nor changes the chosen operators. sirius_plan_describe() provides a readable
explanation with shared expression definitions. Its text is diagnostic, not a
serialization format. Full expression-tree accessors are a separate addition.
Borrowed inspection handles may be retained independently.

A scan source is a nonempty byte string without NUL, denoting a local path or an S3
location. Its bytes are stored as given and identify a single literal file or object; glob
characters are never expanded. Relative local paths are resolved using the working
directory at preparation time; the same relative description can therefore refer to
different files in different directories.

For example, `s3//b/k`, a name consisting of a space followed by `s3://b/k`, and `"s3://b/k"`
with the quote bytes included are local paths. Their escaped names appear in the description.
By contrast, `s3:/b/k` has a URI scheme but is not a valid S3 location, so construction
refuses it.

An S3 location is `s3://bucket/key`, with the scheme in either ASCII case. The bucket is one
or more ASCII letters, digits, `.`, `_` or `-`, other than `.` or `..`. User-info and a port
cannot be written, and a host name there is a bucket name, not an endpoint. The key is not
empty: `@`, `:` and `%` are ordinary bytes in it and percent sequences are not decoded. `?`
and `#` are rejected anywhere in the location, so a key that contains one cannot be
expressed. Any other URI scheme or malformed S3 location returns SIRIUS_INVALID_ARGUMENT; its
diagnostic does not repeat the input.

A scan takes no credentials or object-store configuration, and construction does not select
a store. Preparation currently refuses S3 sources. Once it supports them, it can still refuse
a location that construction accepts: object-store prefix matching cannot serve a key that
contains `%`, an empty, `.` or `..` segment, or a trailing slash. For the scan source,
`sirius_plan_describe()` shows `s3://<redacted>` only for a location accepted as S3; it does
not print that location's bucket or key.

Beyond the filtered file scan, a plan can hold String fields, Float64, Date32 and Int32 fields, typed
literals, a NULL of a stated type (sirius_expression_literal_null()),
AND and OR (sirius_expression_logical()), arithmetic (sirius_expression_arithmetic(), with
division for Float64 only), an IS NOT NULL
test (sirius_expression_is_not_null()), an IS NULL test (sirius_expression_is_null()), the
opposite of a Boolean (sirius_expression_not(), which over a LIKE is a NOT LIKE), an Int32 or an Int64 as a Float64 (sirius_expression_cast()), a CASE between two expressions (sirius_expression_case()) and a call of a builtin function by name (sirius_expression_call()): `like` for a LIKE pattern match, `year` for the year of a Date32 as an Int64 and `substring` for the characters of a String from a start for a length.

Plan nodes and expression trees currently support up to 256 levels. Unknown type
and comparison identifiers, mismatched scopes, invalid schemas, and unsupported
construction operations return SIRIUS_INVALID_ARGUMENT.

## Prepare a plan

sirius_context_prepare() checks that a context can run a plan and binds it, using
bindings from sirius_bindings_local(). The local runtime selects GPUs when execution starts.
The plan root must be an explicit output terminal. To prepare an imported Substrait plan,
pass its root to sirius_plan_output() and create a new plan from that terminal.
Preparation opens no files unless sirius_context_prepare_with() asks for an early source check.
`<sirius-c/plan/prepare.h>` documents each function.

## Starting a prepared plan

`sirius_prepared_plan_start()` consumes a prepared plan, lowers it and dispatches a native
execution. A lowering or dispatch failure is returned by start. Admission, file-open and
query failures are returned by `sirius_execution_wait()`, which consumes the execution and
returns an owned report with the output name, rows and nonempty batch counts on success.
The execution retains the engine after its context handle is destroyed.

With the default materialized delivery, start returns one `sirius_batch_reader` across the
admitted GPUs. Read batches with `sirius_batch_reader_next()` for typed Sirius errors,
or transfer the cursor to an [ArrowArrayStream](https://arrow.apache.org/docs/format/CStreamInterface.html)
as shown below. To skip Arrow conversion and still get counts, select `SIRIUS_OUTPUT_DISCARD`
with `sirius_prepare_options_create_with_output_delivery()` before preparation.
Discard delivery produces no reader.

The schema is available immediately. Reads wait for execution to finish and return
buffered batches. A successful read with a NULL array release callback marks end of output.

```c
sirius_batch_reader *reader = NULL;
sirius_execution *execution = NULL;
sirius_status status = sirius_prepared_plan_start(&prepared, &execution, &reader, NULL);
struct ArrowArrayStream stream = {0};
if (status == SIRIUS_SUCCESS &&
    sirius_batch_reader_into_arrow_stream(&reader, &stream, NULL) == SIRIUS_SUCCESS) {
  struct ArrowArray batch = {0};
  int rc;
  while ((rc = stream.get_next(&stream, &batch)) == 0 && batch.release) {
    /* Consume the batch here. */
    batch.release(&batch);
  }
  if (rc != 0) {
    const char *message = stream.get_last_error(&stream);
    if (message) fprintf(stderr, "%s\n", message);
  }
  stream.release(&stream);
  sirius_execution_report *report = NULL;
  status = sirius_execution_wait(&execution, &report, NULL);
  sirius_execution_report_destroy(report);
}
sirius_batch_reader_destroy(reader);
sirius_execution_destroy(execution);
```

Stream callbacks return errno codes. For example, cancellation yields `ECANCELED`
and wait returns `SIRIUS_CANCELLED`. Copy any diagnostic before the next stream operation.
Release schemas obtained with `stream.get_schema` and batches independently. Both can
outlive the stream and engine.

Releasing the stream discards unread batches and skips new conversions. When a host allocation
failure is observed after the stream closes, the in-flight export is discarded and the query
continues. `sirius_execution_destroy()` requests cancellation and waits for retirement.

## Ownership and errors

Status values 1–3 report configuration errors.

- Factories return owning handles. Builders, configurations, schemas, expressions, plan nodes,
  and plans support retain/release: retain acquires another reference without allocating;
  release each owning reference exactly once. Inspection returns borrowed handles unless
  documented otherwise; retain one before using it independently of its owner.
- Destroy engine context handles with sirius_context_destroy().
- Destroy preparation handles with sirius_bindings_destroy(),
  sirius_prepare_options_destroy(), and sirius_prepared_plan_destroy().
- Destroy error diagnostics with sirius_error_destroy(). Never use `free()` on Sirius handles.
- Fallible operations return a status, clear their output slots, and optionally provide
  an owned diagnostic. Release previous results before reusing their output slots.
- Diagnostics are best effort. A nonzero status is a failure even if no message is available.
- No C++ exception crosses the C interface. Treat unknown nonzero status codes as failures.
- Keep every borrowed handle alive throughout each call; do not release it concurrently with
  its use. Immutable builders, configurations, schemas, expressions, plan nodes, and plans support
  concurrent reads, construction, and ownership transfer between threads. Give output slots
  exclusive access.

### Diagnostic output convention

Status-returning functions use an optional `sirius_error **out_error` parameter.
Pass `NULL` to omit diagnostics, or the address of a `sirius_error *` output slot.
Functions clear the slot before doing work. It remains `NULL` on success; on failure,
it receives an owned diagnostic if one can be allocated, otherwise `NULL`.
The status code determines success or failure independently of the diagnostic.

Destroy any previous diagnostic before reusing its output slot. Functions overwrite
slots without reading or releasing previous contents; an unreleased diagnostic
would be leaked, not reported as an argument error. Output slots require exclusive
access for the duration of the call.

Messages may contain embedded NUL bytes. Use sirius_error_message_size() as the
complete byte length rather than `strlen()`. The borrowed bytes remain valid until
the diagnostic is destroyed.

## Compatibility

The C ABI assumes a matching platform and architecture; Sirius and its dependencies
must still meet the platform's runtime requirements.

SIRIUS_ABI_VERSION and sirius_abi_version() are reserved for future ABI versioning and
currently return zero. Matching values do not guarantee compatibility during development;
use matching headers and library releases. We will define the versioning policy before
promising ABI stability.
