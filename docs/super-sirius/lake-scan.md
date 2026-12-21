# Lake Scan Request

A lake scan request is an engine-internal contract for a scan the host has already planned.
It records the files, their byte ranges, the declared columns and, for Iceberg, the delete
files that apply to each data file. Resolving the table again could select a different snapshot.

The engine can install a batch of requests on a connection and read local Parquet files
on the GPU by scan ID. No SQL statement can declare a request, and no FFI or public plan API
accepts one. The SQL marker `sirius_lake_scan(BIGINT)` names an installed scan.

## The request

`lake::request_builder` collects a declaration and `build()` returns a `lake::request` with no
field mutators:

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

Construction and validation open no files. Only execution checks the actual inputs.

| Phase | Where | What |
|---|---|---|
| construction | `request_builder` | The request is well formed: bounds of the grammar, required fields, the schema, byte ranges, duplicates, delete references and the declared delete state. A refusal here is `invalid`. |
| validation | `lake::declare_scans` | `lake::validate` checks each request's versions, profile, column types, missing-column policies, delete kinds and limits. `lake::validate_statement` checks only aggregate counts and bytes. Installation also checks IDs and file locations. |
| execution | Parquet reader and split validator | Check the opened file, its footer, schema and row groups, and the evidence that travels with each split. |

If `set_header`, `add_column`, `add_file` or `add_delete_file` refuses an argument, it leaves
the argument untouched and the builder usable. These calls copy accepted values. Discard the
builder if the final `build() &&` fails.

The byte ranges of a file are sorted and adjacent ranges are merged; an empty list, an empty
range, overlapping ranges and a range that ends beyond the declared size are refused.

With the default `lake::lake_capabilities`, `lake::validate` accepts only `parquet_files`
requests for whole files or byte ranges. The Iceberg profile and position deletes require
separate flags. A file with both byte ranges and position deletes also requires
`ranged_position_deletes`. The validator rejects equality deletes and deletion vectors
regardless of the flags. The engine uses the defaults. Passing validation with different
flags does not enable a reader.

## Declaring and binding scans

`lake::declare_scans` in `src/op/scan/lake/lake_scan_catalog.hpp` installs the whole batch
as one generation or leaves the catalog unchanged, keeping an immutable copy of each admitted
request so replacing a caller's `lake::request` cannot change an installed or bound scan. IDs
are nonnegative `BIGINT` values. Within a batch they can appear in any order, but must be
distinct and greater than every ID previously installed on that connection.
`lake::retire_scans` removes a generation from lookup without making its IDs reusable. A
statement that has already bound an ID keeps its request and schema.

For example, after the engine installs ID 7, `SELECT * FROM sirius_lake_scan(7)` reads that
assignment on the same connection. A null, negative, unknown or retired ID fails to bind.
Binding in `PREPARE` mode is unsupported. DuckDB can defer binding until execution: a
parameterized marker can be refused then, and a deferred batch that binds as ordinary
statements still needs live IDs.

The reader accepts absolute paths and `file:/path` or `file:///path` URIs without a host.
Only URI paths decode percent escapes. Malformed escapes, escaped slashes or NULs, queries
and fragments are not valid in those URIs. A local file cannot enforce an object version.
Versioned local files, `s3://` locations and other schemes are refused at declaration.

## Reading the assignment

The planner verifies the marker's callbacks and bind data, then certifies it with the other
scans in the plan. Each Parquet split must carry evidence of the footer, physical profile
and schema checks for its files. The assignment already belongs to one worker: Sirius does
not split it across workers, substitute pinned rows or replay the statement on the CPU.

- **File and schema.** The opened size must match the declaration. After any cache repair the
  footer must belong to the opened object. Each declared name must identify exactly one
  top-level field with the declared decoded type and compatible physical type and annotation.
  A name that also identifies a nested field by its dotted path is ambiguous. The check
  includes unprojected columns and files with no row groups. Even `SELECT *` reads by
  declared name, not by file position or SQL alias.
- **Nullability.** `missing_policy::required` requires the field to exist. `nullable` is part
  of the declaration and its identity, but does not impose a row-level check or require
  Parquet `REQUIRED` storage. A [bound Parquet scan](scan.md#bound-parquet-scan) does require
  that physical evidence for a non-nullable column.
- **Byte ranges.** A row group belongs to the half-open interval `[start, start + length)`
  containing its first byte. For a ranged file the reader takes the least positive offset
  among the group's file offset and its first column's data, index and dictionary page
  offsets. A missing start or one at or past EOF fails the scan, even in a gap. A binary
  search of the sorted ranges assigns each group at most once, before pruning.
- **Counts and empty inputs.** `COUNT(*)` reads a physical column for surviving groups,
  even for a string-only schema. Neither footer counts nor the advisory count replace that
  read. A valid range can own no groups. A request with no files needs no open at all:
  a typed empty `GPU_VALUES` keeps the scan's contract without inventing a split, so a
  downstream `COUNT(*)` returns zero.

## Three kinds of limit

| Kind | Beyond it | Where |
|---|---|---|
| Structural bounds of grammar version 1: the bytes of one string and the counts of columns, files, delete files, ranges and references | `invalid`, before the value is copied or retained | constants of `lake::lake_limits` |
| Capability limits of this build: the files, delete files, ranges, references and columns per request and per batch, and the charged bytes per batch | `unsupported` | members of `lake::lake_limits`; the defaults are provisional |
| Resource bounds of the process | `failed` | none yet: no separate process-wide admission limit in this build |

`lake::declare_scans` checks the `statement_*` limits over the requests in that call.
If a SQL statement uses IDs from different generations, binding them does not recheck
the combined totals. A caller that needs a limit across generations can pass all the
participating requests together to `lake::validate_statement` before running the query.

## Outcomes

Construction and validation refusals throw `lake::lake_scan_error`. `lake::classify` converts
an exception into a `lake::outcome`: a `lake_scan_error` keeps its class, reason and phase
even if its diagnostic text cannot be allocated. `std::bad_alloc` maps to
`failed` / `lake_allocation` and any other exception to `failed` / `lake_internal`.
Callers use the class, reason and phase, not the diagnostic text.

Every reason belongs to exactly one class, and `lake::reason_name` gives the enumerator's
spelling. The names are provisional until they are agreed with the other callers of the engine.

`lake::on_bind_refusal` reports marker bind refusals separately. If a statement fails,
`StatementEnd` notifies each watching observer once. The statement report keeps the first
reason and phase recorded, not necessarily the earliest failure in wall-clock order.
A declined certification records `lake_missing_evidence` during validation, before opening
the declared files. During execution a malformed footer reports `lake_data_corrupt`,
a footer identity mismatch after repair reports
`lake_opened_identity`, and a missing required split check reports `lake_certificate_mismatch`
when the certificate error wins. A throwing observer cannot replace the SQL error or prevent
other deliveries.

With no recorded cause, the report defaults to `failed / lake_executor / execution` if a
declared scan was lowered and `failed / lake_internal / validation` otherwise.

## Canonical identity

`lake::canonical_identity` encodes the whole declaration: versions, profile, format, selector,
the ordered schema, every data file with its size, version, ranges, delete key and delete
state, and the delete files each one refers to. File order, the order of references, labels
and advisory row counts are not part of it. Two requests with equal identities declare the same
read; that is not proof that two opens saw the same object. The identity is defined for every
built request, and `request::identity_bytes()` gives its size without building it.

The marker uses the complete canonical bytes, including embedded zeros, as the provider key
in its [bound read view](scan-contracts-design.md#matching-the-bound-input). The scan ID,
generation and plan occurrence are not part of that key.
