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
files and the supported two-field keyed layouts with deletion vectors
or merge-on-read. A keyed reader reads both fields and restores the
requested projection before applying residual filters. Partitioned
tables, mixed sources and prepared execution stay outside this path.
A missing snapshot, stale validated plan or late native failure cannot
trigger a second bind or whole-query replay.

The supported provider is the signed Linux amd64 Community build for
DuckDB 8d78114e90, paimon v0.1.4-cyanoptera (587ede24). On first request
the connection checks the loaded image against its pinned digest, ABI
and callback addresses. It retries an absent provider after a later load.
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
and opaque predicates that cannot be checked are rejected. A safe scan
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
