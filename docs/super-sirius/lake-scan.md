# Lake Scan Request

A lake scan request is a complete declaration of one scan handed to Sirius by a host that has
already planned it: the files, their byte ranges, the declared columns and, for Iceberg, the
delete files that apply to each data file. It tells Sirius exactly what to read, so that Sirius
does not have to resolve the table again.

The request is defined in `src/op/scan/lake/`. This page describes the value, how it is checked,
what its checks report and how a declared scan of local Parquet files is read.

## The request

`lake::request_builder` collects a declaration and `build()` returns an immutable
`lake::request`:

- a header: the request version, the profile (`parquet_files` or `iceberg`) and its version, the
  file format, an optional selector and a diagnostic label;
- the declared columns in order: name, type, nullability, field id and what to do when a file
  lacks the column;
- the data files: location, exact size, an optional object version, either the whole file or a
  list of byte ranges, an advisory row count, the key position deletes name the file by, the
  declared delete state and references to delete files;
- the delete files: kind, location, exact size and an optional object version.

A request holds locations only: no credentials, endpoints, projection or filter. A request
without files is valid: it declares an empty scan that still has its schema.

## Checks

Checks happen in two phases, and each refusal says in which one it arose.

| Phase | Where | What |
|---|---|---|
| construction | `request_builder` | The request is well formed: bounds of the grammar, required fields, the schema, byte ranges, duplicates, delete references and the declared delete state. A refusal here is `invalid`. |
| validation | `lake::validate`, `lake::validate_statement` | This build serves the request: versions, the profile, column types, delete kinds and the limits of one request and of one statement. A refusal here is `unsupported`. |

A builder call that refuses its argument leaves the argument untouched and the builder usable.
It copies accepted values, so that modifying the caller's arguments cannot change the built
request.
The byte ranges of a file are sorted and adjacent ranges are merged; an empty list, an empty
range, overlapping ranges and a range that ends beyond the declared size are refused.

`lake::lake_capabilities` says what the build reads. Its defaults serve whole and ranged
`parquet_files` only; the Iceberg profile and position deletes are off until their readers
exist. Equality deletes and deletion vectors are always refused.

## Three kinds of limit

| Kind | Beyond it | Where |
|---|---|---|
| Structural bounds of grammar version 1: the bytes of one string and the counts of columns, files, delete files, ranges and references | `invalid`, before the value is copied or retained | constants of `lake::lake_limits` |
| Capability limits of this build: the files, delete files, ranges, references and columns of one request and of one statement, and the charged bytes of a statement | `unsupported` | members of `lake::lake_limits`; the defaults are provisional |
| Resource bounds of the process | `failed` | none yet: no separate process-wide admission limit in this build |

## Outcomes

A refusal is a `lake::lake_scan_error` with a class, a reason and the phase in which it arose.
`lake::classify` turns any exception into a `lake::outcome`: a `lake_scan_error` keeps its
class, reason and phase; `std::bad_alloc` is `failed` / `lake_allocation`; anything else is
`failed` / `lake_internal`. An allocation failure is therefore never reported as bad input, and
a refusal keeps its class, reason and phase when its text cannot be allocated. The detail text
is for people; class, reason and phase are the data a caller acts on.

Every reason belongs to exactly one class, and `lake::reason_name` gives the enumerator's
spelling. The names are provisional until they are agreed with the other callers of the engine.

## Canonical identity

`lake::canonical_identity` encodes the whole declaration: versions, profile, format, selector,
the ordered schema, every data file with its size, version, ranges, delete key and delete
state, and the delete files each one refers to. File order, the order of references, labels
and advisory row counts are not part of it. Two requests with equal identities declare the same
read; that is not proof that two opens saw the same object. The identity is defined for every
built request, and `request::identity_bytes()` gives its size without building it.

## Reading a declared scan

An authorized caller declares the scans of one build with `lake::declare_scans`
(`src/op/scan/lake/lake_scan_catalog.hpp`). There is no SQL statement that declares a scan. The
call validates every request and the statement's totals, checks that this build can route every
location, and then installs all the scans as one generation or none of them. It opens nothing.
`lake::retire_scans` removes a generation; a statement that has bound a scan keeps its request.
Scan ids only grow: an id that is repeated, or not above every id declared on the connection
before, is refused as `lake_duplicate_scan`. An id therefore names one declaration for the life
of its connection, whenever a statement that names it is bound.

A plan reads a declared scan through the table function `sirius_lake_scan(BIGINT)`
(`src/planner/lake_scan_source.hpp`), whose argument is the scan's id. Its bind returns the
declared columns and opens nothing. The function has no CPU implementation, and a statement
that reads it is never replayed on the CPU.

An id that is NULL, negative, not declared or retired is refused at bind as
`lake_scan_undeclared`. When DuckDB binds the function for a statement that is being prepared,
the bind is refused as `lake_prepared_statement`. DuckDB does not bind every prepared handle
when it is created. A batch of several statements binds its statements when it is executed: its
marker reads a live id and refuses an undeclared or retired one. A statement whose id is a
parameter can also be prepared without a bind, but executing it binds it again as a prepared
statement, so the marker refuses it with `lake_prepared_statement`, also for a live id.
DuckDB's binder replaces the error it is given,
so a caller that needs the class, reason and phase of a refused bind installs a report on the
connection with `lake::on_bind_refusal`.

| | What this build does |
|---|---|
| Locations | An absolute path, taken as it is, or a `file:` URI without an authority, whose path is percent-decoded. A URI path with a malformed escape, an escaped NUL or slash, a query or a fragment names no file and is refused as a location scheme, as is every other form. `s3://` is refused because no object store is configured. Schemes are matched without regard to case. |
| Versions | A version on a local file is refused: a local file cannot prove one. |
| Identity | The scan's read identity is the request's canonical identity, byte for byte. |
| At open | The opened file must have the declared size, and it must have every declared column with the declared type, whether or not the query reads the column. |
| Ranges | A row group belongs to the range its start offset falls in; each row group is looked up in the file's sorted ranges. |
| COUNT | Rows are counted after a data page is decoded, never from footers or the advisory row count. |
| No files | A request without files is a typed empty source: the declared schema and no rows. |
| Pinned tables | A pinned table of the same files does not serve the scan. |

A failing statement reports one cause, the first that was found, as a class, a reason and a
phase when that statement ends: for example
`lake_object_size`, `lake_file_schema`, `lake_data_corrupt` or `lake_physical_encoding` from a
file, `lake_missing_evidence` when the scan cannot be certified, and `lake_executor` when a GPU
task fails.
