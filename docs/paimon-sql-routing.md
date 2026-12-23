# Paimon SQL routing

A second bind of `paimon_scan` can select a newer snapshot. When Sirius
declines a local query containing this scan, it keeps DuckDB's original
plan for the entire statement. A scan name can block acceleration. It
does not establish the identity of the provider or grant permission to
read files directly.

| Session settings | When the scan cannot be accelerated |
| --- | --- |
| `gpu_execution=false` | DuckDB runs the query without Sirius interception. |
| `gpu_execution=true`, `enable_duckdb_fallback=true` | Keep the original plan only if all sources allow CPU execution. |
| `gpu_execution=true`, `enable_duckdb_fallback=false` | Refuse the query before execution. |

The session boolean `enable_paimon_gpu` defaults to false. When enabled,
Sirius compares the original binding, optimized scan and physical plan.
A changed identity fails even with fallback enabled. A provider alone
cannot authorize independent reads. A build without the SDK split
descriptor or the native scan uses the table above.

With both components, a local, directly executed SELECT can use the
native reader. Each occurrence must retain its bound snapshot and schema,
pass resource admission and receive eligible SDK splits. The reader
supports BIGINT and DECIMAL(12,2) or DECIMAL(15,2) on eligible append
files. For keyed tables the supported layout has a BIGINT key and value
plus any supported BIGINT partition fields. Deduplicate can use deletion
vectors or merge-on-read. First Row requires a snapshot for which the SDK
proves independent RAW reads without deletion vectors. It uses the keyed
decoder and conservatively shares its index descriptor allowance even
when no index is opened. A missing proof never authorizes an append read
or a merge.

Sirius can pass a non-null BIGINT equality from a filter directly above
the scan to partition planning. It maps the optimized column position
back to the bound field ID for each scan. For example, in
`SELECT v FROM paimon_scan('…') WHERE p = 10 AND v = 102` only the
partition equality on `p` is eligible for pruning. The whole filter
remains above the scan. Keyed scans restore partition values and then
restore the requested columns in optimizer order, including filter inputs.

A trace `bind` event follows successful planning. It reports
`partition_equals` by field ID, `planned_splits`, `planned_files` and
`partition_pruned_empty`. A verified filter miss on a bound snapshot
returns an exhausted source with zero data files. An unbound snapshot,
missing eligibility or a planning error cannot establish a filter miss.

Mixed sources and prepared execution stay outside this path. A missing
snapshot, stale validated plan or late native failure cannot trigger a
second bind or whole-query replay.

The supported provider is the signed Linux amd64 Community build for
DuckDB 8d78114e90, paimon v0.1.4-cyanoptera (587ede24). On first request
the connection checks the loaded image against its pinned digest, ABI
and callback addresses; later connections recheck the security settings,
installation provenance, live mapped inode and callback offsets before
reusing the verified file digest while its stat identity is unchanged.
It retries an absent provider after a later load.
Every capture checks the live binding and callbacks before calling
`get_bind_info`. Keep the loaded image immutable. In-process code that
can overwrite memory is outside this trust boundary.

With this provider, column aliases can affect storage predicates. A query
such as `SELECT amount FROM paimon_scan(...) AS t(amount,id) WHERE id = 10`
can silently lose rows when the physical columns are `(id, amount)` and
both are BIGINT. For transparent SELECT and GPU-eligible COPY
with planning requested, Sirius restores physical field
names on the bound scan by ordinal before predicate pushdown. SQL output
names and the complete filter remain in place. The check supports at most
64 fields. When the provider cannot be authenticated, Sirius leaves its
callbacks untouched. Filtered aliases, potentially negated conjunctions
(including a negated or aliased BETWEEN, which binds as an AND) and opaque
predicates that cannot be checked are rejected. A safe scan
may use the original CPU plan when fallback is enabled.
The signed provider also [partially converts negated conjunctions](https://github.com/polardb/duckdb-paimon/issues/158).
For the verified scan, Sirius withholds filters containing an AND under
NOT from pruning. Other top-level predicates can still prune files.

Queries outside transparent planning, including CTAS and INSERT SELECT
with extension optimizers disabled, have no such protection. With the
request off or GPU execution disabled, DuckDB uses the provider unchanged.
Avoid negated conjunctions and column alias lists on filtered scans in those modes.
Use physical names in predicates and alias the output in the SELECT list.

For example, a join cannot keep one input on the GPU and silently
rebind the Paimon side. An incomplete source inventory or another input
that forbids fallback can veto the entire query. A discard COPY may stay
on DuckDB before any GPU attempt. A failed GPU discard cannot be replayed.

With the extension optimizer enabled, Sirius records the scan before
DuckDB can optimize it away. Otherwise the physical inventory and explicit
table functions in the SQL being replanned provide the remaining checks.
They cannot identify a scan hidden by a view or macro if optimization
has already removed it.

DuckDB can bind a prepared statement again on execution. To request a
particular snapshot across executions, supply `snapshot_from_id`. If the
requested snapshot has expired, the query must fail. A new unqualified
query may see a more recent snapshot. Distributed planning is outside
this check.

## Host memory and open files

An undriven DuckDB submission keeps the bound logical plan without reserving
HOST memory. The first source task waits in a cancellable FIFO before
sizing its HOST reservation. At most `max_concurrent_queries` such statements
per runtime can size or hold a reservation. The scans in a statement share
one place until the last reference releases the reservation. Only Paimon
enters this FIFO. Its next step is to acquire the normal execution slot
before requesting HOST memory. The same slot excludes maintenance and
opens the execution window without a second wait. SDK planning occupies
that slot, which can delay other queries. No window opens on a refusal.

Within a runtime, only one Paimon statement at a time may size its grant
and check the allocator's response. This turn ends before SDK planning.
Other HOST consumers may still change the balance. Admission and SDK
planning check for a closed DuckDB result buffer as well as interruption.
A blocking SDK call must return before cooperative cancellation can finish.

Sirius requests one HOST reservation before the SDK returns the file plan.
It limits each HOST space by its stop and trigger thresholds and leaves at
least one allocator block per GPU downgrade worker below the reservation
limit. The statement uses the smaller of its configured query share and the
remaining room on the selected NUMA node, rounded down to whole blocks.
The allocator already counts outstanding reservations in usage. Other
HOST users can still change the available space. After the allocator grants the
request, Sirius rechecks the node and the remaining space before binding
the SDK plans. A stale grant that consumes the protected slack or the
unspent portion of this query share rolls back. This check does not
guarantee a fixed spill size across concurrent queries.

Before the file list is available, Sirius budgets one SDK pool per scan.
It sets aside one allocator block and divides the remaining HOST bytes
among SDK users, scan inputs (scans plus execution and lookahead slots),
downstream execution slots and downgrade workers. Each plan gets one SDK
share. Parallel index reads draw from the same pool after planning.
The pool stays fixed through execution. From the bytes outside the pools, Sirius
budgets equal shares for live scan positions, downstream pipeline slots and
downgrade workers. Scan positions include one per scan and the shared
execution and lookahead slots. Independent reads also respect the number
of groups that can hold open files. The request leaves at least one block
outside the scan even after rounding. A large file may use more than one
position's estimated share if the other scans can still make progress.
The reservation stays in force until its last owner releases it. Smaller
groups reduce live charges but do not return unused credit to the allocator.

On Linux, the soft open-file limit and the descriptors already in use can
change batch width. Sirius aims to leave one future open per pipeline,
and metadata worker. With a disk tier, it also budgets two opens per
downgrade worker across both GPU and HOST pools for buffered and direct
writes. Under pressure it preserves at least one
spare descriptor and reduces the number of live groups. A local file can
need both buffered and direct descriptors. When a query includes deletion
vectors, each live independent group also has room for an index open.
Other processes or threads can still cause a later open to fail.

Merge-on-read admits only complete groups. The per-file footer allowance
is bounded by both 2 MiB and the possible footer extent. The HOST limit
is the smaller of 80 MiB and the statement input budget. Before planning,
Sirius protects a share for the full 64 MiB compressed input with maximum
footer allowances and distributes remaining handles among scans. For each
merge scan it then divides the scan's share by twice the widest actual
split's file count to bound live groups. Running and retiring groups keep
their slots until their final leases are released.
Each nonempty ordered run must use distinct files from its split, and
together the runs must cover all files. The decoder still enforces the
64 MiB compressed input limit and a 1440 MiB device limit including
224 MiB for decode workspace, output and the layout-dependent merge
workspace. The actual device grant and shared HOST budget can be tighter.
When a merge split exceeds the file-handle share or whole-split capacity
limits during planning, Sirius declines the native plan before execution
and keeps the original bound DuckDB plan if fallback is enabled.
Independent reads retain the 2 MiB serialized footer check. The per-file allowance
is capped by the file's possible footer extent and does not measure parser
memory.

Preparation shares the metadata pool's permitted CPUs, SQL
threads and workers among concurrent queries and scans. The configured
lookahead, metadata job limit, execution slots and file handles also bound
the window. Each nonempty scan has at least one queue position. After
planning, the window shrinks to the available files. The query enforces `max_inflight_dv_jobs` across
scans with nonzero DV scratch requests (zero means unlimited). A job
claims scratch with its HOST and device bytes before reading. On contention
it waits without a partial grant. Releasing the SDK result returns scratch
while the input and workspace stay charged. A single request larger than
the remaining pool after planning fails before IO.

With `SIRIUS_PAIMON_TRACE`, compare `fd_limit`, `fd_headroom` (including
the directory probe in the open count), `fd_reserved`, `fd_query_limit`,
`handle_share` and `max_live_groups` between runs. The bind event separates
the HOST allocator snapshot (`host_available`), usable query share
(`host_share`), logical request (`host_retained`), rounded request
(`host_requested`) and grant (`host_granted`). The bind event also records
`configured_scan_cpus`, `scan_cpus` (manager-wide), `sql_threads`,
`window_limit`, `sdk_pool_bytes`, the current and peak SDK charges after
planning, and `dv_capacity_bytes`. The complete
event's `budgets` array joins by `scan_id`. It separates SDK allocations
(`sdk_current_bytes`, `sdk_peak_bytes`) from logical HOST, device and DV
reservations. `peak_live` counts held groups. `peak_query_dv_jobs` counts
concurrent DV reservations across the query. `wake_count` counts requests
to notify pending work, including cancellation. Notifications may coalesce.
`wait_ns` sums completed intervals from denial to retry or budget
cancellation, including immediate retries. A pending interval still open
at early end of input is excluded.
These counters do not measure overlapping IO. A failed execution without
a complete event has no final counters.

## Run the routing checks

The standalone routing checks require a GPU test environment and no
Paimon C++ SDK. When testing alongside the optional planning component,
use separate build directories for SDK-off and SDK-on builds.
Run the signed case in its own process with the matching Community extension
already installed. The test disables extension installation and autoloading.
Keep the signed fixture under `data/paimon_conformance` alongside the
integration configuration on the machine running the test.
For a fresh test user, use the matching DuckDB CLI to verify the version
and platform, then install the signed extension once.

```sh
duckdb -init /dev/null -c "SELECT version(); PRAGMA platform;"
duckdb -init /dev/null -c "INSTALL paimon FROM community;"
```

```sh
set -eu
# For DuckDB v2.0.1 (8d78114e) on Linux amd64, verify the signed
# Community build v0.1.4-cyanoptera before loading it.
ext="$HOME/.duckdb/extensions/v2.0.1/linux_amd64/paimon.duckdb_extension"
test -f "$ext.info"
echo "79e70c45fd422c9ce859c6e30797dde739c0c08f2a19fe77950b46cf509e8eed  $ext" | sha256sum -c -
build=build/paimon-policy
pixi run cmake --preset release -B "$build" -DSIRIUS_BUILD_TESTS=ON
pixi run cmake --build "$build" --target sirius_unittest
pixi run "$build/test/cpp/sirius_unittest" '[paimon_sql_policy]'
pixi run "$build/test/cpp/sirius_unittest" '[paimon_signed_sql]'
```

The first filter selects policy cases, including session setting validation,
an eliminated scan, COPY and a COPY inside a CTE. The second selects one
signed SQL case. It publishes snapshot 2 after binding snapshot 1, checks
a prepared request after snapshot 1 expires, refuses an unpaired inlined
CTE, and runs a join in both snapshot orders. The predicate reads `amount`
while only `id` is projected. A temporary Paimon table checks swapped
BIGINT aliases in both predicate directions and the output column names.
It also checks refusal with fallback disabled and a forced CPU control.
In a native build the signed test requires GPU execution of the single
scan and two-snapshot join with fallback disabled. In a policy-only build
it requires refusal with fallback disabled and checks CPU results.
The provider accepts at most 64 options and the schema check permits at
most 64 columns. The first successful check hashes the loaded file once
per connection. Unsuccessful checks may be retried.
