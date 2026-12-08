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
| Locations | An absolute path, taken as it is, or a `file:` URI without an authority, whose path is percent-decoded. A URI path with a malformed escape, an escaped NUL or slash, a query or a fragment names no file and is refused as a location scheme, as is every other form except `s3://`, which is bound to a store ([Object stores](#object-stores)). Schemes are matched without regard to case. |
| Versions | A version on a local file is refused: a local file cannot prove one. On a remote file a strong ETag is checked at the open; an object version id is refused. |
| Identity | The scan's read identity is the request's canonical identity, byte for byte. |
| At open | The opened file must have the declared size and, when it declares one, the declared strong ETag. It must have every declared column with the declared type, whether or not the query reads the column. |
| Ranges | A row group belongs to the range its start offset falls in; each row group is looked up in the file's sorted ranges. |
| COUNT | Rows are counted after a data page is decoded, never from footers or the advisory row count. |
| No files | A request without files is a typed empty source: the declared schema and no rows. |
| Pinned tables | A pinned table of the same files does not serve the scan. |

A failing statement reports one cause, the first that was found, as a class, a reason and a
phase when that statement ends: for example
`lake_object_size`, `lake_file_schema`, `lake_data_corrupt` or `lake_physical_encoding` from a
file, `lake_missing_evidence` when the scan cannot be certified, and `lake_executor` when a GPU
task fails.

## Object stores

The stores a caller's scans may read are a `lake::store_set`
(`src/op/scan/lake/lake_store_route.hpp`). `lake::make_store_set` builds it once, before any
scan is declared, from the settings of each store: endpoint, region, credentials, transport,
signing mode, CA bundle and the `s3://` prefix the store is authorized for. It checks every
field without network access, collapses equal duplicates of a prefix and refuses conflicting
ones. A rejection is a `std::invalid_argument` that names the field and never its value. The set
is immutable; `declare_scans` takes it in its options.

`declare_scans` binds every data and delete location of its scans to a route before it installs
anything, without I/O. A local location gets the local route. An `s3://` location gets the entry
with the longest authorized prefix that contains it, or the entry without a prefix when the set
has one. A location that cannot be bound is refused in phase validation:

| Reason | When |
|---|---|
| `lake_store_unconfigured` | an `s3://` location, and no store set |
| `lake_location_out_of_scope` | no entry's prefix contains the location |
| `lake_location_unmatchable` | the location has no bucket or no key, or the key cannot be matched byte for byte: it has an empty, `.` or `..` segment or a raw `%` |
| `lake_location_scheme` | another scheme |
| `lake_route_unavailable` | the entry asks for a transport this build cannot open |
| `lake_version_weak_validator` | the declared ETag is weak, or is not a quoted entity tag |
| `lake_version_id_unserved` | the version is an object version id, which this build cannot read by |
| `lake_version_local` | a version on a local file |

The local route is not a fallback: an `s3://` location that cannot be bound is refused even when
a local file of that name exists.

**A declared file is read through its route and through nothing else.** The scan carries the
configuration of each remote file's entry, and the scan manager builds a REST backend from that
configuration for the query. What the connection knows about a path — a secret, a configuration
another statement published for it, a default — is not consulted for a declared file: a path of
such a scan without an entry is served only when it is a local pathname, and anything else is
an error, not a lookup. The backend of a route and its caches belong to the query that reads
through it. They are kept apart from the backends of SQL scans and are not shared with another
query.

**The opened object is what is checked.** Before anything is read through a handle:

- its size is the declared size, or the scan fails with `lake_object_size`;
- when the file declares a strong ETag, the object's validator is strong and equal to it, or
  the scan fails with `lake_object_version`.

The backend sends the strong validator it saw at the open as `If-Match` with every later read of
that object. A read that the store answers with 412, or answers successfully and in full
without that validator, fails the scan with `lake_object_changed`. A file without a declared
version is read the same way when the store returns a strong validator, but nothing ties its
first open to the object the caller meant: a replacement of the same size before the open is
not detected.

**Failures.** A failed open of a remote file is `lake_credentials` when the backend could not
sign the request with the entry's credentials, and `lake_io` otherwise. A store that refuses a
signed request is reported as `lake_io`: the backend does not pass the status of a refused
request on in a typed form (NVIDIA/cuCascade#329), and the cause is not read from an error text.
A route whose backend cannot be built is `lake_io` as well. After the open, a read that fails
without a type the scan knows, a 404 for a range for example, is reported as `lake_executor`.

The texts of the backend name the object, so a failure of a remote file's open, or of the read
of its metadata, leaves with a fixed text. When a split is decoded, a failed read is replaced in
the same way if the declaration holds a remote file at all. A local file's failure at its open
or in its metadata keeps its own text, which can name the file. So does a failure that the
engine handles by its type: an allocation failure, a failure of the device, a cancellation. The
cause is the reason the statement reports, and the engine's own classification of the failure
is kept.

**Stop.** `declare_options::stop` is the caller's `std::stop_token` for the statements that read
the scans. A scan checks it before and after each open, after a file's metadata is built, and
before and after each split is decoded. The engine checks it once more when it has returned
from executing the statement, before it returns a result and before it finalizes a Parquet
export. A stop that is requested by then fails the statement with `lake_cancelled`, class
`cancelled`, also when its scan read nothing; a stop that is requested later does not. Once the
stop is requested the scan issues no further open, and a task that waits for another task's
footer resolution is released. An open, a footer read and a data read that have been issued are
not interrupted: the stop takes effect when they return.
