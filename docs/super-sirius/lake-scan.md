# Lake Scan Request

A lake scan request is a complete declaration of one scan handed to Sirius by a host that has
already planned it: the files, their byte ranges, the declared columns and, for Iceberg, the
delete files that apply to each data file. It tells Sirius exactly what to read, so that Sirius
does not have to resolve the table again.

The request is defined in `src/op/scan/lake/`. Nothing reads one yet: this page describes the
value, how it is checked and what its checks report.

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
| Resource bounds of the process | `failed` | none yet: nothing holds a request |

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
