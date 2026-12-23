# Lake Scan Request

A lake scan request is an engine-internal contract for a scan the host has already planned.
It records the files, their byte ranges, the declared columns and, for Iceberg, the delete
files that apply to each data file. Resolving the table again could select a different snapshot.

The engine can install a batch of requests on a connection and read Parquet files on the GPU
by scan ID. A single request can mix local files and S3 objects. The host supplies the stores
separately from the request. An embedder can [declare scans on a Fragment](#declaring-scans-on-a-fragment)
in C++ or Rust. Neither SQL nor the public C plan API can declare one. The SQL marker
`sirius_lake_scan(BIGINT)` names an installed scan.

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

Construction and validation open no data or delete files. Only execution checks the actual inputs.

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

## Store selection

The host passes a checked `lake::store_set` in `declare_options::stores`.
`lake::make_store_set` copies each store's endpoint, region, credentials, optional session
token, transport, signing mode, CA bundle path and authorized URI prefix. It checks a
nonempty CA path for a readable regular file; it does not snapshot the file or contact the
store. Identical entries for a prefix collapse. Conflicting entries, invalid settings and
RDMA transport raise `std::invalid_argument` naming the field, not its value.

`lake::bind_routes` assigns each data and delete location to a store or the local backend.
Binding a delete location does not enable delete execution.

- An absolute path is literal. Only `file:/path` and `file:///path` URIs decode percent
  escapes. A host, malformed escape, escaped slash or NUL, query or fragment is invalid in
  those URIs. Local files cannot enforce an object version.
- An S3 location needs a bucket and a nonempty key. Only the `s3://` scheme is case
  insensitive. Bucket and key bytes must match literally: no percent decoding or path
  normalization. A `%` byte or an empty, `.` or `..` key segment prevents a match.
- The longest matching `s3://bucket/` or `s3://bucket/prefix/` wins. Only an explicit
  prefixless entry serves the remaining objects. No supplied set (`lake_store_unconfigured`)
  and no matching entry (`lake_location_out_of_scope`) are both refusals. Neither falls
  back to SQL secrets, a connection default or another reader.
- A requested S3 version must be one strong, quoted ETag. The quoted empty tag `""` is
  valid. Weak or malformed tags and object version IDs are unsupported.

## Declaring and binding scans

`lake::declare_scans` in `src/op/scan/lake/lake_scan_catalog.hpp` installs the whole batch
as one generation or leaves the catalog unchanged, keeping an immutable copy of each admitted
request so replacing a caller's `lake::request` cannot change an installed or bound scan.
It validates the requests and batch limits, checks the retained copies against the batch
limits and binds their routes before publishing any ID. This needs no object probe or I/O
context. IDs are nonnegative `BIGINT` values. Within a batch they can appear in any order,
but must be distinct and greater than every ID previously installed on that connection.
`lake::retire_scans` removes a generation from lookup without making its IDs reusable. A
statement that has already bound an ID keeps its request, schema, routes, store settings and
caller stop token through execution.

For example, after the engine installs ID 7, `SELECT * FROM sirius_lake_scan(7)` reads that
assignment on the same connection. A null, negative, unknown or retired ID fails to bind.
Binding in `PREPARE` mode is unsupported. DuckDB can defer binding until execution: a
parameterized marker can be refused then, and a deferred batch that binds as ordinary
statements still needs live IDs.

## Declaring scans on a Fragment

Enable `sirius.lake_scan.enabled` in the engine YAML. The default is `false`: declaring a
scan or binding a store set fails with `unsupported / lake_disabled / construction`.
The C++ [`Fragment`](../../include/sirius/ffi.hpp) borrows its `Context`; destroy the
fragment first. The [Rust wrapper](../../rust/README.md) keeps an `Arc<Engine>` and can
outlive the Rust context handle. It destroys the native fragment under the engine lock.

**Before build.** Choose an ID in `0..INT64_MAX` (inclusive) for each scan. Call `scan_begin`,
add columns, delete files and data files in dependency order, then call `scan_end`. In Rust
use `Fragment::declare_scan` with a `LakeScan`. This constructs a version 1 Parquet request;
the Rust `lake_scan_shape` helper checks construction and normalization, not whether the
engine can execute it. A failed declaration cannot be built, even as a prefix. Start a new
fragment after a declaration error.

Presence is explicit. A whole file has no ranges; a ranged file has equally many starts and
lengths, at least one. An absent version has an empty value. A present field ID is positive;
an advisory row count of zero is distinct from an absent count. Both bindings check tags,
texts, counts, sizes and range ends before copying the file's ranges. The request builder
also checks for overlap after sorting.

For S3, make an immutable checked set with `make_object_store_set` (`ObjectStoreSet::new`
in Rust). `bind_object_stores` designates it once for the **next build attempt**. Only this
set can serve a declared scan. Changing the stores published on the context does not change
these routes, and a missing binding never falls back to that registry.

**Plan.** Read each declared scan exactly once as the single-part Substrait named table
`lake_scan_name(id)`, for example `sirius_lake_scan_7`. The marker itself and names starting
with `sirius_lake_scan_` are reserved, ignoring case, in every component. Qualified names,
alternate spellings and direct marker calls are not shortcuts. `Context::execute_substrait`
cannot declare scans and rejects reserved names.

The base schema must list all declared names and types in order. The supported spellings
are `bool`, `i8`, `i16`, `i32`, `i64`, `fp32`, `fp64`, and `string` or `varchar`.
Substrait has no matching unsigned integer type. This check does not compare nullability.
Put projections and filters above the source. The consumer cannot honor `common.emit` on
a read or enhancements on the read, its common part or its named table; these fail validation.

**Build.** The [fragment build](streaming-fragments.md#embedder-api-siriusfficontext-plus-fragment)
checks the raw reads and installs one batch under fresh connection IDs. Two fragments can
reuse a host ID. Each generated view calls the system function by its full name; an existing
object with the reserved view name fails the build with `lake_namespace_collision`.

After optimization there must still be one source per declaration. A Parquet scan and a
typed empty source both retain the exact installed binding, not the host's original request.
The planner checks the generation, connection ID, source kind, binary provider key, selected
slots, types and absence of a source predicate. Equal keys do not prove store ownership.
A missing, duplicated or substituted source fails with `lake_occurrence`.

Build drops its views and detaches its generation before commit. On failure it detaches
before rollback. No protected view or live declaration survives a failed attempt, including
a failed commit. Complete declarations remain retryable; designate the stores again.

**Run and results.** `prepare` is optional and does no work for this profile. `run` is
synchronous. Until its transaction commits, export and relay from the fragment fail and
valid output counts are zero, even inside a commit callback. An unmet precondition
(`lake_call_order`) starts nothing. A second run cannot retire a committed result.
An input rejecting a batch after the relay pulled it is a transfer error, not a precondition
failure; the batch is not put back.

An entered run failure or failed run commit is terminal. Later export, relay and counts
report the same cause. A commit failure is `lake_commit` in validation for build and in
execution for run. After a successful commit, export failure is `lake_export`; the Rust
wrapper distinguishes `lake_arrow_import` and `lake_arrow_drain` for declared scans.

`LakeStatus` is cleared on entry and carries class, reason and phase even without diagnostic
text. A marker refusal that escapes plan binding keeps its outcome; a handled notification
does not classify a later error. Host errors, including participant errors in `CREATE VIEW`
or `DROP VIEW`, leave the status clear. The typed Rust calls distinguish `Outcome` from
`Other` and preserve unknown numbers. `lake_reason_catalog` lists the compiled reasons;
`sirius_lake_abi_version_v1` returns 1.

## Reading the assignment

The planner verifies the marker's callbacks and bind data, then certifies it with the other
scans in the plan. Each Parquet split must carry evidence of the footer, physical profile
and schema checks for its files. The assignment already belongs to one worker: Sirius does
not split it across workers, substitute pinned rows or replay the statement on the CPU.

- **Opened handle.** The reader checks the actual size (`lake_object_size`) and any requested
  ETag (`lake_object_version`) on the handle it will read, before using a cached footer or
  bytes from a suffix GET. Opening an object can itself issue a HEAD or a suffix GET.
  A missing, weak, malformed or different ETag cannot satisfy a requested strong tag.
- **Subsequent reads.** A strong ETag observed at open conditions subsequent range GETs
  with `If-Match`, even if the request specified only a size. A 412 or a complete, accepted
  response without the same strong tag gives `lake_object_changed`. A short transfer alone
  does not establish a change. Without a declared tag, a same-size replacement before open
  can pass. Without a strong observed tag there is no validator across opens. Duplicating a
  datasource shares its opened object; it is not a second version check.
- **Footer and schema.** After any cache repair the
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

On a declared remote read a typed credential failure gives `lake_credentials`. A store
refusing the signed open or a REST context failing to start ordinarily gives `lake_io`.
The backend does not expose every HTTP status as a typed error. An untyped 404 during a
later data GET gives `lake_executor`, not a diagnosis inferred from the error text.
Retryable device allocation failures do not establish a terminal host allocation failure.

With no recorded cause, the report defaults to `failed / lake_executor / execution` if a
declared scan was lowered and `failed / lake_internal / validation` otherwise.

**Cancellation.** When the host's `declare_options::stop` wins, the statement reports
`cancelled / lake_cancelled / execution`. The reader checks before and after open, during
interruptible footer waits and around decoding. An in-flight open or data GET can still
run to completion. The final check after the engine drains covers empty scans and explicit
GPU execution, before returning rows or finalizing COPY. A later stop cannot undo a published
result. DuckDB interruption (`INTERRUPT`) and task cancellation are separate signals.

**Diagnostics.** Sirius omits remote object identifiers and raw backend errors from its
declared-read errors and its own diagnostics. The [I/O backend](scan.md#sirius-wiring)
can still log bucket names, object paths or endpoints, even on a successful retry. These
cuCascade records can reach `duckdb_logs` when logging is enabled. Treat logs as sensitive.

## Canonical identity

`lake::canonical_identity` encodes the whole declaration: versions, profile, format, selector,
the ordered schema, every data file with its size, version, ranges, delete key and delete
state, and the delete files each one refers to. File order, the order of references, labels
and advisory row counts are not part of it. Two requests with equal identities declare the same
read; that is not proof that two opens saw the same object. The identity is defined for every
built request, and `request::identity_bytes()` gives its size without building it.

The marker uses the complete canonical bytes, including embedded zeros, as the provider key
in its [bound read view](scan-contracts-design.md#matching-the-bound-input). The scan ID,
generation, plan occurrence and store settings are not part of that key. The same URI can
name different objects at two stores. Within a query, only scans bound to the same store
entry share its REST context and metadata cache.
