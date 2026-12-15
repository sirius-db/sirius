# Lake Scan Request

A lake scan request is a complete declaration of one scan handed to Sirius by a host that has
already planned it: the files, their byte ranges, the declared columns and, for Iceberg, the
delete files that apply to each data file. It tells Sirius exactly what to read, so that Sirius
does not have to resolve the table again.

The request is defined in `src/op/scan/lake/`. This page describes the value, how it is checked,
what its checks report, how a declared scan is read, and how a host declares scans on a
`Fragment`.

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

`lake::lake_capabilities` says what a build reads, and `lake::validate` checks a request against
one. Its defaults serve whole and ranged `parquet_files` only. `lake::engine_capabilities()` is
what this engine reads: both profiles, and position deletes, also for a file that is read by
ranges. Equality deletes and deletion vectors are always refused.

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
call validates every request against `engine_capabilities()`, checks what this build executes of
it, validates the statement's totals, checks that this build can route every location, and then
installs all the scans as one generation or none of them. It opens nothing. `lake::retire_scans`
removes a generation; a statement that has bound a scan keeps its request. Scan ids only grow:
an id that is repeated, or not above every id declared on the connection before, is refused as
`lake_duplicate_scan`. An id therefore names one declaration for the life of its connection,
whenever a statement that names it is bound.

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

### Profile `iceberg`

A request of profile `iceberg` names its columns by field id, and a file is read by those ids,
never by its column names: a column that was renamed is read, and a column that has the declared
name under another id is not. The request is lowered without a table: no manifest is read and no
catalog or secret is asked.

**What this build executes.** Six column types: BOOLEAN, INTEGER, BIGINT, FLOAT, DOUBLE and
VARCHAR. The grammar admits six more, and `lake::validate` passes them; `declare_scans` refuses
a request of this profile that declares one of them as `lake_column_type`, in validation,
whether or not a statement would read the column, and opens nothing. A file that lists a
position delete is read only by a build that prepares its deletes, which a Fragment does; from
any other caller `declare_scans` refuses the request in validation as `lake_position_deletes`.

**At open.** Every declared column is proved against the file's footer before anything of the
file is read, also a column the statement does not read and also in a file without row groups
(`check_declared_parquet_fields`):

- a field id occurs once in the footer, nested fields included;
- the footer has field ids, and every top-level field has one;
- a declared column whose id the file has is one top-level field of exactly the declared type,
  stored as the Parquet format stores that type;
- a declared column whose id no top-level field of the file has reads NULL when the column
  is declared `null_if_absent`, and refuses the file when it is `required`; a nested field
  that carries the id is not that column. A value that is present is always read.

A refusal of the proof is `lake_file_schema`, except a footer with a repeated id, which is
`lake_data_corrupt`; both fail the statement in execution, and no row of the refused file is
given out. Nothing is converted: a BIGINT column over a 32-bit field and a DOUBLE column over a
FLOAT field are refused.

**Reading.** The columns a statement reads are selected by id through an immutable mapping that
is compiled for each file from its footer (`field_id_mapping`), so the files of one scan may
store their fields in different orders and under different names. The scan is read by the
Iceberg source: each file has a visibility of its own: complete and empty for a file that lists
no delete, and the positions its build prepared for a file that lists one. Ranges, COUNT and
pinned tables are as for `parquet_files`: a row group belongs to the range its start falls in,
rows are counted after they are decoded, and a pinned table of the same files does not serve the
scan.

### Position deletes

A data file of the profile `iceberg` may list position delete files, its sidecars. A sidecar is
a Parquet file containing a path (field id 2147483546) and a position (2147483545). Either
field can be optional in the schema, but neither may contain a NULL. A matching row removes
one row of a data file: the row at that position, counted from
the start of the whole file.

**Which rows apply.** A row applies to a data file when two things hold: the file lists the
sidecar, and the row's path equals the file's delete key byte for byte. The key is what the
declaration gives for the file, or its location when it gives none, so a file may be read from
one place and named by another. Every other row is ignored and is no error, however close its
path is: the same base name, a suffix, a doubled slash, another scheme for the same object. A
position that several rows name is removed once. A file's visibility is found by the path the
scan reads the file by. So a request that lists a delete and two of whose files are read by one
path — one object under two spellings, such as a pathname and its `file://` form — is refused
when it is declared, in validation, as `lake_duplicate_file`, and nothing is opened.

**Preparation.** The deletes of a build are prepared in a step of their own,
`lake::prepare_positions`, which `Fragment::prepare` runs after the build and before the run. It
holds no lock of the connection and no transaction. It reads each distinct sidecar of the build
once, through the route the declaration bound for it, never through a secret or a file system of
the connection:

- it opens the sidecar and checks its declared size and version, as for a data file;
- it checks both magic values and the footer length. The two top-level fields must be a
  string and a signed 64-bit integer. Their names must be nonempty and unambiguous. Every
  top-level field needs a positive id, and no positive id may occur twice, even in a nested
  field. The reader skips the values of any other field, including a deleted-row payload;
- when every sidecar of the build is verified, it checks what the footers show against the
  bounds below; nothing is decoded before that;
- it decodes just the two columns, one row group at a time, into reserved host buffers.
  The GPU compares the paths with the listed keys and keeps the matching positions.

The GPU sorts and deduplicates each file's positions before copying them to charged host
blocks. The last stop check follows assembly of all the sets. Publication waits for every
outstanding use, a successful wait on the preparation stream and return of its reservation.
Then all files receive their visibility together, including empty sets for files without
deletes. A failed final wait fails preparation with `lake_internal` even if a cleanup wait
succeeds. Cleanup never replaces an earlier cause. If completion cannot be established, the
stream and transfer storage stay reserved rather than being reused. Neither failure nor a
stop observed before the drain publishes any sets.

**Bounds.** `lake::position_limits` holds them; the defaults are provisional. What the verified
footers show to be over a bound is refused as `lake_position_budget`, unsupported, before
anything is decoded. The row limit (`decode_rows`) applies across distinct sidecars.
Sidecars use the ordinary open (HEAD on the REST backend), without a speculative suffix read.
The reader checks `footer_bytes` and obtains space for the whole footer before requesting its
body. It reads directly into the backing of the reservation. The parser keeps views into
those bytes rather than building a second copy of the metadata.

`host_work_bytes` limits the reader's live backing across the build, including block rounding:

- the directory of sidecars and all their footer bytes;
- one reusable buffer for field ids, then for the largest row group. It holds encoded and
  decompressed pages, codec workspace, dictionary offsets, path slices, offsets and positions.
  The two columns share the page and codec storage;
- the expanded path bytes for one group. The reader obtains these only after it knows the
  actual length and the stream allocator has accepted a device buffer of that size.

Each buffer has its own host reservation. A single block comes from the pool. A larger
buffer needs one address range for the parser or decoder, so the ledger takes the entire
rounded size from the pool's pinned upstream allocator, not a second set of pool blocks.
The reservation stays charged until the buffer is freed. Idle pool blocks remain pinned.

The limit applies to reader buffers, not process memory. Declaration limits cover the input
descriptors and edges. The engine manages the I/O contexts and open handles. The retained
positions have a separate reservation and outlive the temporary buffers.

The device admission check (`device_work_bytes`) includes 16 MiB, the largest row
group — its encoded bytes, twice its uncompressed page bytes and 320 bytes a row — and, for
the positions that stay on the device, 8 bytes for each row a file lists and 24 for each
row the largest file lists. A footer does not say which rows will apply, so what a file retains
is charged when it is known: a count or a size beyond `retained_positions_per_target`,
`retained_bytes_per_target` or the two totals is refused at that charge as
`lake_reservation_denied`, failed. The same reason is given when the host does not reserve what
the positions may take, when the device does not reserve the decode work, and when the decode
allocates beyond its reservation.

**Outcomes.** All in phase preparation, and all failed except the budget and a stop:

- `lake_position_file_format`: the bytes are not Parquet, by the magic at either end;
- `lake_position_file_corrupt`: malformed footer or page, including a failed page checksum;
- `lake_physical_encoding`: an unsupported encoding, compression codec or encrypted sidecar;
- `lake_position_file_schema`: the path or the position field is missing or has another id or
  type, a top-level field has no field id, one id names two fields, or another top-level field
  has the name of one of the two;
- `lake_position_null_path`, `lake_position_null_pos`, `lake_position_negative`: a row without
  a path, without a position, or with a negative one — in any row of the sidecar;
- `lake_object_size`, `lake_object_version`, `lake_object_changed`, `lake_credentials`,
  `lake_io`: the sidecar is not the declared object, or the store or the transport failed;
- `lake_position_budget` (unsupported) and `lake_reservation_denied`, as above;
- `lake_cancelled` (cancelled): the caller stopped the preparation.

**At the run.** A position is checked against the whole data file when its footer is read,
whichever row groups the scan reads and also when it reads none: a position beyond the file's
rows fails the statement as `lake_position_bounds`, in execution. A scan that reads a file by
ranges removes the rows of its own row groups only; the ranges of several requests that cover a
file give together what a whole read gives.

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

## Declaring scans on a Fragment

A host that embeds Sirius declares its scans on a `sirius::ffi::Fragment`
(`include/sirius/ffi.hpp`), and from Rust on `sirius_ffi::Fragment`. The engine setting
`lake_scan.enabled` turns this on; it is off by default, and while it is off every declaring
call is refused as `lake_disabled`.

**Declaring.** A fragment declares each scan under an id of its own choice, from 0 to
INT64_MAX, with `scan_begin`, `scan_add_column`, `scan_add_delete_file`, `scan_add_file` and
`scan_end`, before `build`. The calls build a request of version 1 for Parquet files. Numbers
cross as the values of the engine's enumerations. An optional value carries a flag that says
whether it is present: a file is whole or has byte ranges, given as two slices of equal length;
a version has a kind; a field id that is present is positive. The value of a version that is
absent is empty; the kind of an absent version and the value of an absent field id or row count
are not read.

A call checks on the caller's memory what can be checked there, before it copies any of it: the
pairing of the slices, the tags, the sizes, the counts — those of the scan's columns, files and
delete files too — the texts, and for every byte range that it has bytes and ends within the
file. Ranges that are given in order are also checked against each other there. The request's
builder checks the copies again and is what decides; ranges that are not given in order are
compared by it, on its sorted copy. The Rust wrapper has to copy a file's ranges into the two
slices `scan_add_file` takes; it has the engine check the file and each range first, on its own
memory, and does not copy the ranges of a file that these checks refuse. After a call for a scan
failed, every later call for that scan fails and so does `build`: no part of a declaration that
failed is built. A scan whose declaration is complete stays declared when a `build` fails, and
can be built again.

**Stores.** `make_object_store_set` checks the configurations of the stores once and returns
an immutable set; `bind_object_stores` designates it for the next `build`. A build attempt
takes the set, and an attempt that fails keeps nothing of it. A fragment's declared scans read
their `s3://` locations through that set only: the object stores published on the `Context`
serve the plan's other reads, as before, and never a declared scan.

**The plan.** The plan reads scan `id` as the named table `lake_scan_name(id)`. A name is
reserved when it is the marker function's name itself, or that name followed by an underscore,
in any letter case. A plan reads a reserved name only as `lake_scan_name` spells it and as a
name of that one part: any other form is refused as `lake_reserved_read`, and so is a name of
several parts of which any is reserved, because the plan's consumer resolves a table by the
first part of its name alone. A fragment's plan reads each scan it declares exactly once, and
no other: anything else is refused as `lake_occurrence`.

The read states the scan's columns. Its base schema lists the declared names, in the declared
order, each with the Substrait type of its declared type: `bool`, `i8`, `i16`, `i32`, `i64`,
`fp32`, `fp64`, and `string` or `varchar`. A read without a base schema, or with one that lists
other columns, another order or another type, is refused as `lake_occurrence`: a plan addresses
the columns of a read by position, and the consumer lines a named table up with the read's
schema by name only when that schema is narrower than the table. Nullability is not compared.
Substrait has no unsigned integer type, so a scan that declares an unsigned column cannot be
read by a plan.

A read of a declared scan carries no output mapping (`common.emit`) and no enhancement: the
plan's consumer applies an output mapping to a projection only and knows no enhancement, so on
a read either would be dropped without a word. Such a read is refused as `lake_occurrence`. A
plan reorders the columns of a declared scan with a projection above the read. What the
consumer does with the other relations of a plan is not checked here.

`Context::execute_substrait` declares no scan and refuses every reserved read.

**Build.** `build` runs these steps in one transaction, one build at a time per `Context`:

1. It inspects the raw plan for its reserved reads and for what they state, before anything is
   declared or bound.
2. It declares the fragment's scans as one generation of the connection (`lake::declare_scans`):
   every request, the limits of the statement and the routes of every location are validated,
   and nothing is opened. A scan id of the host is a name within its fragment; the generation
   uses the connection's next free ids, so two fragments can use the same id. The ids of a
   connection only grow and are not used again.
3. It creates a view for each scan under its reserved name. The view calls the marker function
   by its full name in the system catalog, so that no macro and no function of that name in a
   schema of the connection can stand in for it. An object of the connection that has the
   view's name is never replaced: the build fails as `lake_namespace_collision`.
4. It binds, optimizes and lowers the plan. A refusal of the marker's bind — of a view over a
   declaration that is no longer live, for example — fails the build with that refusal's
   outcome. The refusal does not pass through the binder's error handling on its way, so its
   outcome does not depend on memory being available there. No other failure of the build is
   looked at: it stays what it is. That holds for a refusal raised while the plan is bound.
   The statements that create and drop the build's views are statements of the host: a
   refusal that another participant of the connection raises inside one of them, for
   something it binds itself, is that statement's error, and the build fails with it as with
   any error of the host, without a lake outcome. The build's transaction is not one of these
   statements: a failed commit is `lake_commit`, a failure of the rollback does not replace
   the error that caused it, and what a participant does to the build by binding the marker
   inside a callback of that transaction is not specified.
5. It checks the finished plan: one surviving source for each declared scan, and none for a
   scan that is not the fragment's. The source is bound to the request that was declared, has
   its identity and is bound to its columns; every column it reads is a declared column, every
   column it gives has the declared type of the column it reads, and it carries no predicate:
   the marker takes none, so every predicate of the plan is evaluated above the source. A
   source that was eliminated, duplicated or exchanged, and a surviving source of a declared
   scan that the plan reaches under another name, fail the build as `lake_occurrence`. A read
   that the optimizer removed leaves no source to check.
6. It drops the views and takes the generation off the connection: the plan keeps what it
   bound.

A build that fails, a failed commit included, leaves no protected view and no live declaration
on the connection, and the fragment unbuilt. The generation leaves the connection before the
build releases it to another call; taking it off looks nothing up and allocates nothing.

**Outcomes.** The calls that take a `LakeStatus` report a failure that is a lake outcome as
three numbers: the class, the reason and the phase. A call clears the status on entry and
leaves it clear on success and on a failure that is not a lake outcome. Filling it allocates
nothing, so the numbers survive a failure to allocate the detail. A call whose precondition is
unmet fails as `lake_call_order` in the phase of the call and has started nothing. A failed
commit is `lake_commit`: in phase validation for `build`, in phase execution for `run`.

`relay_from` checks what it can before a batch moves, and only such a check is a precondition.
An input that has already ended refuses a batch that has left the source: that failure is not
`lake_call_order`, the batch is not returned, and the call fails as it does without a status.

A fragment that declares scans gives nothing out of a run before the commit of that run has
succeeded. Until then `result_to_arrow` and `relay_from` from it refuse, as before a run, and
`output_batch_count` and `output_row_count` are 0 — also for a call that another thread, or a
callback of the commit, makes while the run or its commit is under way. Such a call does not
wait.

A failed `run` of such a fragment is a lake outcome: the first cause its scans recorded, and
`lake_executor` when none was recorded. That failure, and a failed commit of a run that
succeeded, end the fragment: `relay_from` with it as either side, `result_to_arrow`,
`output_batch_count` and `output_row_count` then fail with the same cause. After a failed
commit the output streams are emptied and the result is dropped; after a failed run the engine
has poisoned the outputs. Whether a call of `run` entered a run is decided under the lock that
serializes the runs of a `Context`: a call that finds the fragment already run — also one that
waited while another call ran it — enters nothing and changes nothing, and a result that was
committed stays exportable. A failed export is `lake_export` and is not the fragment's
cause. On a fragment that declared a scan, the Rust wrapper reports its own failures to import
or to drain the Arrow stream as `lake_arrow_import` and `lake_arrow_drain`.

`prepare` is the call for what declared scans need before they run. A fragment none of whose
scans lists a position delete needs none: it runs without the call, and the call starts nothing.
A fragment that lists one is prepared before it runs, as the section on position deletes says:
`run` before a successful `prepare` is `lake_call_order` in execution and opens nothing, a
second `prepare` starts nothing more, and after a `prepare` that failed or was stopped every
later `prepare`, `run`, `relay_from` — as source and as receiver — and export fails with the
cause of that preparation.

`lake_reason_catalog` lists every reason the library was compiled with, and
`sirius_lake_abi_version_v1` returns the version of this interface, 1. A loader can look that
symbol up before it binds any other of these symbols.

## Submitting declared scans from the StarRocks compute node

The experimental StarRocks compute node (`experimental/starrocks`) hands a translated plan that
has declared scans to its engine with `FragmentExecutor::submit`, on a fragment of the kind
described above. A plan without declared scans is executed with `execute`, as before, and keeps
its errors and their text.

**The gate.** Declared scans are submitted only when the compute node is started with
`--lake-scan`, the engine library that is loaded reports version 1 of the interface, and the
engine's own setting `lake_scan.enabled` is on; the compute node reads that setting once, when
its engine comes up. Otherwise the service refuses the plan as `lake_disabled` in phase
construction, before anything is declared, enqueued or executed. The engine's worker, asked
directly, refuses the same way when the library lacks the interface or the engine's setting is
off; the compute node's switch is the service's. The compute node looks the interface up when it
starts and binds the engine's functions when they are first called, so it also starts against a
library that is older than the interface: the gate is then closed, no set of stores is made, and
plans without declared scans run as before. A plan with declared scans is gated whatever its
sink. Only the root of a MySQL result is served: another fragment with declared scans is refused
as `cn_lake_unsupported_topology`.

**Acceptance.** A submission is accepted when the build of its fragment is committed. The worker
tells the submission's `SubmissionObserver` at that point, with the attempt and the set of
stores the fragment is bound to, before the fragment is prepared or run. A failure before that
is a refusal; a failure after it — preparation, the run, its commit, the result — is the failure
of an accepted submission. Both carry the class, the reason and the phase as the engine reported
them. The observer's other notice, that the submission was handed to the queue, is for counting:
it is not ordered with the acceptance.

**Bounds.** `QueueLimits` bounds what the engine holds for submissions: how many wait or are
worked on and what they weigh, how many fragments are built and have not run, and the bytes of
the results that wait. The queue keeps a submission's plan encoded, as the bytes the build is
given, and lets the decoded plan go before the submission is enqueued. A submission weighs those
bytes, its declarations by the capacity of their names, locations, entity tags and ranges —
twice, because the worker converts them into the engine's form — and its set of stores by the
settings the set keeps. A share is taken before the thing it stands for is enqueued or kept and
is given back when that thing is dropped. A submission that would pass a bound when it is
admitted is refused as `lake_process_limit` in phase construction, a reason of the compute node
that is not in the engine's catalog; the engine works on one submission at a time, so a further
one is also refused there while the bound of built fragments or of waiting results is reached. A
result that does not fit the bound of waiting results when it is ready fails its accepted
submission as `lake_process_limit` in phase execution.

**Stores.** The service checks the stores of a plan once, with `StoreSetHandle::checked`, and
the worker binds the set it is given: the factory does not run on the worker. The same sets pass
with and without the engine: a store needs its endpoint, its region and both keys; the endpoint
is `http://host[:port]` or `https://host[:port]` with a port from 1 to 65535; the prefix is
empty, `s3://bucket/` or `s3://bucket/prefix/`; equal stores of one prefix are one and different
stores of one prefix are refused. A set that does not pass is refused as `cn_lake_invalid_store`
in phase construction; a factory that fails for another reason is not such a refusal. The handle
shows its stores without keys, user information or query. The properties themselves are plain
data of whoever built them.

**Results.** The service's store of results is the one owner of an instance id. It keeps one
record per id, of one dispatch, with or without declared scans: a dispatch takes the id as soon
as its request names the instance, before its plan is translated, so a fetch never gets the rows
of an earlier dispatch of that id, however the new one ends. Until a dispatch is known to have
declared scans it yields the id to a newer dispatch, and what it publishes later is dropped. For
a dispatch with declared scans the record holds the encoded rows or the outcome the dispatch
ended with. While such a dispatch is worked on, another dispatch of its id is refused — one with
declared scans as `cn_lake_duplicate_instance` — and changes nothing, and a fetch waits for it
and is answered from that dispatch or, when the id was dispatched again meanwhile, with an
error. A fetch of a refused or failed instance fails with the outcome that was latched. The rows
have a share of the bound of waiting results — or, when their executor has no such bound, of a
bound of the store itself — until the transport has written and flushed the reply that carries
them; a second fetch waits for that. When the transport reports that the reply was not written,
the instance fails as `cn_result_delivery`, and later fetches get that failure, not an empty
result. A result the service cannot encode is `cn_result_encoding`. A dispatch with declared
scans that is given up before it ended — its executor unwound — fails its instance and replies
with that failure, not with what unwound. Of the records of dispatches with declared scans that
hold no rows, the last 4096 are kept.

**What the frontend sees.** A status code for the class — `INVALID_ARGUMENT`,
`NOT_IMPLEMENTED_ERROR`, `INTERNAL_ERROR` or `CANCELLED` — on the dispatch and on a fetch alike,
and a message that holds the class, the engine's reason number or the name of one of the compute
node's reasons listed here, and the phase. Nothing of the engine's text, of a location, of a
column or of another reason's text goes to the frontend.

The crate's feature `testing` adds seams for its tests — the service with an injected
translation, and a witness of one attempt on the engine's worker. It is not for production
builds.

## Translating scans of lake tables on the StarRocks compute node

The translator of the experimental StarRocks compute node
(`experimental/starrocks/crates/starrocks-plan-translator`) turns an `HDFS_SCAN_NODE` of a
fragment into a declared scan. The plan reads the scan as the named table
`lake_scan_table_name(id)`, the name the engine reserves for scan `id`; the id is the node's id.
Such a node is declared or the fragment is refused: it is never read by the name of its table.
The entries are `PlanTranslator::translate_fragment_with_receipt` and
`translate_fragment_with_exchange_inputs_and_receipt`; the entries without a receipt refuse a
fragment that has such a node.

**What the translation is given.** Beside the fragment it takes three things. `HostConfig` is
what the host designates for this compute node: the `s3://` prefixes declared scans may read
under. `AttemptKey` is the ticket of the attempt — the query and an epoch — which the caller
selects on its own. `AssignmentReceipt` is the evidence of that attempt, made by the host or
read from a manifest that was frozen before the run (`AssignmentReceipt::from_manifest`; the
module `lake_evidence` describes the manifest). The translator never derives evidence from the
fragment it judges. The receipt says what a fragment cannot show: which frontend build and
settings produced the assignment, the instances of the attempt, and per scan that its assignment
is complete, the exact ranges, the files with their sizes and whether they can change, and for
an Iceberg table the snapshot, the delete files with their edges and where the value of each
field comes from.

**Two profiles.** A scan of a file external table with a receipt for plain files is declared
with the profile `parquet_files`: its columns are bound by exact name, have no field id and must
be in every file; a file has no visibility and no delete. A scan of an Iceberg table with a
receipt for Iceberg is declared with the profile `iceberg`: a column has the one current field
id of the table's schema with its name; a field the receipt calls `null_when_absent` is declared
`null_if_absent`, a `physical` one `required`, and any other source refuses the scan. A data
file whose ranges list delete files is `listed` with those files, which have to be position
deletes in Parquet and exactly the edges of the receipt; a file whose ranges carry no list is
`proved_empty`; a list that is present and empty proves nothing and is refused. Another kind of
table is refused.

**What is checked.** The descriptor table is read first: in a fragment that scans a lake table a
materialized slot without a type is `cn_lake_missing_evidence`, a slot without its id or its
tuple is `cn_lake_invalid_assignment`, and a type the plan cannot carry is
`cn_lake_unsupported_scan`. Then the checks run in this order, and the first that fails refuses
the fragment before anything is declared. The id of a scan node of a lake table is the id of no
other node of the plan. A range of a lake table is assigned to a scan node of that kind and
selects no other kind of scan; assigned to anything else, the fragment is refused and is not
read in another way. The ticket is of the query the request names, and the receipt is of the
ticket; the frontend build is the one this workspace's Thrift definitions come from, and its
incremental scan ranges and its identity-column optimization are off; the host designated at
least one prefix. The attempt has one instance, which is this fragment, a root with a result
sink and without an exchange, and what the request says of it agrees: one instance on this node,
the only sender of its fragment, which sends to no one and to which no one sends. Every scan of
the receipt names a scan node of the fragment, and every such node has one scan in the receipt,
complete and of this instance. Every field of the scan node and of a range is used as it is
meant, is known not to change the rows, or refuses the scan: a payload refuses whatever its flag
says, a flag that is present and false refuses nothing, and what only prunes — the min/max
conjuncts — is dropped. The scan's tuple is the one row of its node and names one table. The
ranges of both assignment maps, taken together, are exactly the ranges of the receipt, no two
ranges of a file share a byte, whatever empty range lies between them, and the files they name
are exactly its inventory, with its sizes. A file that can change needs a strong entity tag in
the receipt, for data files and delete files alike; a tag that is given has to be one by the
rule the engine opens a file with, and it is carried on the declaration.

**Locations and ranges.** A location is the producer's spelling: the full path of a range, or
the table's location followed by the relative path, with nothing joined or normalized; when both
are given they have to agree. One file is declared once, with all its ranges in the order they
were sent, or as a whole file when its one range is `[0, size)`. `TranslatedPlan::raw_ranges`
keeps every range as it was sent, with the map and the list it came in.

**Stores.** The cloud configuration of the scan nodes gives the settings of the store, property
by property: the endpoint, the region, the access key, the secret key and the session token of
S3 with path-style addressing. A property without a value is not set. A setting for a role, for
the SDK's or the instance's own credentials or for another cloud, an unknown property with a
value, a location that is not `s3://`, and two nodes with different settings are refused;
nothing is replaced by a default. The plan gets one `StoreProperties` per prefix the host
designated. A location outside those prefixes is not refused here: the route refuses it when the
scan is opened.

**Reasons.** A refusal is `TranslateError::Lake` with an outcome and the name of the rule that
refused, from a fixed list; it never holds a location, a key or a value.

| Reason | Class | Phase | When |
|---|---|---|---|
| `cn_lake_missing_evidence` | unsupported | validation | No receipt, a receipt of another attempt or of an unqualified producer, no designated prefix, an assignment not known to be complete, a file that can change without an entity tag, a column or a field without evidence |
| `cn_lake_invalid_assignment` | invalid | construction | The fragment contradicts the receipt or itself: a range, a size, a table, a delete list or an edge; two nodes with different store settings |
| `cn_lake_unsupported_scan` | unsupported | validation | A table, a format, a field of the scan node or of a range, a delete kind or a column type that a declared scan does not serve |
| `cn_lake_unsupported_store` | unsupported | validation | A store that is not S3 with static credentials and path-style addressing |
| `cn_lake_unsupported_topology` | unsupported | validation | The attempt is neither a standalone instance with a result sink nor a supported gather |

**On the compute node.** `--lake-authorized-prefix` (repeatable) designates the prefixes,
`--lake-epoch` the epoch of this node's tickets (1 unless given), and `--lake-receipt-dir` a
directory with one manifest per attempt, named by the query id as the frontend prints it and the
epoch: `7c1d8d68-bbbe-11ec-af65-00163e1e238f-1.json`. The service selects the ticket of a
dispatch — the query of the request and the node's epoch — before it translates, reads the
manifest of that ticket, and submits the plan under the same ticket. A manifest has to be there
before the frontend sends the fragment. Without a prefix, a directory or a manifest every scan
of a lake table is refused as `cn_lake_missing_evidence`. A refusal by the translation submits
nothing; it is the outcome of the instance, so the dispatch replies with its class and a fetch
of the instance gets the same.

**What is written.** With `SIRIUS_CN_DUMP_FRAGMENTS` set the service writes each fragment it
receives. The dump keeps the shape of the request, the names of columns, tables, databases,
functions and connectors, the numbers that are ids, kinds, counts, sizes or positions of the
plan, and its flags. Everything else is replaced: a location, a credential, an entity tag, a
default value, the value of a literal of an expression whatever its type, the bytes of a token
or of a dictionary, the key of a map that is not keyed by node, slot or driver ids, and whatever
the rule does not recognize, with all that is below it. The log line of a translated plan holds
the plan, which reads a declared scan by its reserved name.

**Not served yet.** A fragment is admitted as the one, complete instance of its attempt, or as
one of the two instances of a gather, which the next section describes; any other plan of
several fragments is refused as a whole. Only Parquet is read. The engine reads both profiles,
and position deletes. Equality deletes, deletion vectors, partition values and row lineage are
refused here.

## Running two fragments of a query on the StarRocks compute node

The frontend plans most scans as two fragments: one scans and sends its rows through a data
stream, the other receives them through an exchange and holds the result sink. The compute node
runs such a pair when both instances are assigned to it. `QueryController`
(`experimental/starrocks/src/query_controller.rs`) is the controller of these attempts; the
service of the compute node hands it every dispatch that belongs to one.

**What is admitted.** A gather: a root with the MySQL result sink and no scan, and one sender
that scans and sends everything it produces to the root's one exchange, unpartitioned and
unmerged; one instance per fragment, both on this compute node, and no service of the node
beside its RPC. The members, their roles, their address and the exchange come from the receipt
of the attempt, and each arrival is checked against it: a sink whose destination is not the root
the receipt names, an instance that arrives twice, a second instance for the sender's place, a
count of senders that is not one and a fragment that is not what the receipt calls its instance
are `cn_lake_invalid_assignment`; a member on another node, a hash or a merging edge and a
further required service are `cn_lake_unsupported_topology`; an attempt without a receipt is
`cn_lake_missing_evidence`, and so is a member whose receipt has two members and declares no
scan: without a declared producer nothing of a pair is admitted. A refusal that shows the
attempt cannot be served ends it immediately, including a failure to translate either member.
A request that is not a member's first arrival is refused and changes nothing.

**Exchange input.** The root is translated with its exchange bound to an input stream
(`translate_fragment_with_exchange_inputs_and_receipt`). Without that binding it is
`cn_lake_unsupported_topology`. The descriptor table can describe both fragments. For a
qualified receiver consisting of the exchange, an optional merge aggregate and an optional
projection, the translator can leave a scalar `NULL_TYPE` unmapped only on a tuple it proves
the receiver never uses. It checks every materialized slot of each tuple the receiver uses.
The cached table stays complete, including for a sender that supplies only a cache reference.

**BIGINT results.** On a `BIGINT` input stream the root can compute `ifnull(sum(c0), 0)`
with the two-`BIGINT` builtin. The result is zero for an empty stream or one containing only
nulls. If the sum is outside the signed 64-bit range, the root fails without returning rows.
The checked cast applies to the result of `ifnull`, not to the stream: it cannot turn a
sender's `HUGEINT` partial sum into a `BIGINT` input. A scan with `can_use_count_opt` set
to true is unsupported (`cn_lake_unsupported_scan` at validation), even if the root has
already been built.

**Tickets.** Everything is addressed by the ticket of the attempt — the query and an epoch — and
the instance. Each successful open gets an epoch higher than every epoch previously issued to
that query. If no new epoch is available, an explicit open returns a refusal-only ID: a dispatch
or fetch with it gets `lake_process_limit` in construction and a cancel with it has no effect.
No live or retained record is replaced. This ID is the value just before the configured first
epoch (the maximum unsigned value if the first is zero); it is never a live epoch for that query.
A dispatch from the frontend carries no epoch: the service gives it the ticket of
the newest attempt of its query whose record is kept, ended or not, and opens an attempt only
for a query of which no record is kept; the first epoch of a query is `--lake-epoch`. So a
member that arrives late is told what became of its attempt, and no new attempt takes the ids of
one that a request under way could still address. The record of an attempt is kept while a
fragment of it is held or is being built, or a dispatch still needs its outcome. A completion,
fetch or cancellation with an older ticket has no effect on a newer attempt, however long ago
the older record was dropped. A
dispatch of a query whose records were all dropped needs evidence for the new ticket, or is
refused without opening a new attempt if its epochs are exhausted. A fetch from the wire
carries the instance alone and is answered only
when exactly one attempt holds that instance.

**Progress.** A dispatch never waits for another instance. A root that arrives first is built
and kept; a sender that arrives first is built and run and its output is kept. The arrival that
completes the pair moves the sender's output into the root once — also when it is empty; the
move closes the sender — runs the root and keeps its rows for the fetch, on its own thread,
before its dispatch returns.

**Acceptance and replies.** A member is accepted only when its build commits while the
attempt is still live. A root whose build never commits gets `declared scan refused` on
dispatch and fetch, even if the sender has not arrived. A committed root can get OK while
parked: the frontend can then send the next fragment. A stop that wins before the reply
decision gives that dispatch and the root's fetch the same `declared scan failed` outcome.
After OK, a later failure goes to the root's fetch without changing the earlier reply.
Neither kind of failure delivers rows. An encoding or result-capacity failure is reported by
the dispatch keeping the rows and by the root's fetch. The sender has no result of its own.

**Stores.** The set of stores of the first scanning member is selected when the member is
admitted, given to its build, and bound to the attempt when the member is accepted. A later
scanning member with an equal set is built with the set that was bound; an unequal set is
`lake_store_set_mismatch`. A build that fails binds nothing. Two sets are equal when their
stores have the same settings, however they were made.

**Failure and stop.** The first cause is latched before any stop is told, and a later cause — a
cancellation included — does not replace it. Nothing that depends on a member starts after the
latch, the run of a sender whose preparation was under way included; a built fragment is given
back once, after its last use. A member that arrives after a failure gets the latched cause;
after a success it gets `group_closed`, for as long as the record of the attempt is kept. A
cancellation is `cancelled` with the phase in which it is observed: the validation while a
member is being built, the execution once one is accepted. The engine is not told to stop: a
step that is under way ends by itself, and its result is dropped.

| Reason | Class | Phase | When |
|---|---|---|---|
| `lake_store_set_mismatch` | invalid | validation | A later scanning member supplies a set of stores that is not equal to the bound one |
| `group_closed` | failed | validation | An instance arrives for an attempt that ended with success, while its record is kept |
| `missing_sender` | failed | where observed | The sender did not arrive within the bound |
| `missing_root` | failed | where observed | The root did not arrive within the bound |
| `deadline` | failed | where observed | The deadline of the query passed |
| `peer_failure` | failed | where observed | A step of a member ended without a cause of its own: it unwound. With a cause, that cause is reported as it is |
| `cancelled` | cancelled | where observed | The attempt was cancelled |

**Bounds.** `ControllerLimits` bounds the attempts that have not ended, what the built fragments
the controller keeps weigh, how long a missing member is waited for and how long the record of
an attempt that ended is kept. The room of a fragment is reserved when it is admitted, before it
is built, so the fragments that are kept and those that are being built stay within the bound
together. `ControllerUsage` shows what is held: the fragments kept and their uses that have not
ended are zero after an attempt is drained, and the records of ended attempts are zero after
their retention. An attempt that is opened beyond the bound on attempts is opened as one that
ended with `lake_process_limit`; the attempts opened before it are not touched. The engine's own
bounds on built fragments and waiting results apply to the fragments of a pair as to a single
submission.

**On the compute node.** `--lake-self-address` is the address the receipts name this compute
node by, its RPC address as the frontend knows it. With it and with `--lake-scan`, an attempt
whose receipt has two members is run; without it only an attempt with one instance is. The
root's rows go through the encoder of every result and wait for the fetch as the rows of a
single submission do; a fetch of the root waits while the attempt is under way.
`TranslatedPlan::output_stream` is the stream a sender sends to — the exchange its sink names —
and the id of the stream on both sides of the edge.

**Not served yet.** More than two fragments, more than one instance of a fragment, a member on
another compute node, a hash or a merging edge. A fragment that is running is not interrupted.
The frontend's cancellation RPC is not wired to the controller and no final report of a member
is sent to the frontend.
