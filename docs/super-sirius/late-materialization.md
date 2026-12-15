# Late materialization: carrying a rowid instead of the values

A query that selects wide columns usually carries them from the scan to whatever finally looks
at them — through joins that copy them beside their keys, partitions that write them to a
repository and read them back, and aggregates that group on them. Nothing in that stretch reads
what is IN them.

Late materialization replaces those columns at the scan with a pin-order **rowid**, carries that
instead, and puts the values back at the far end by gathering them out of the pinned table. It
works only for a **GPU-tier pinned** table — the values have to still exist somewhere
addressable when the far end asks for them, and that is what the pin guarantees.

## Configuration

```sql
SET enable_late_materialization = true; -- enabled by default; false disables deferrals
```

The group-by-rowid ride and the riders need a key proven distinct over the pinned table. The pin
proves every integer and string column, and every column of a small table, automatically (setting
`pin_table_prove_unique_keys`, on by default;
see [Proving a column distinct](#proving-a-column-distinct-at-pin-time)), so nothing else has to be
named: on TPC-H SF1000, q10's ride is admitted through `c_custkey`, and q5's and q9's through
`nation.n_name`, with no further configuration.
With `pin_table_prove_unique_keys = false` no column is proven and no ride or rider is admitted.

Enabled by default and inert when disabled for the query. The census goes to the log under the `[late-mat]` tag, and
every refusal says which refusal it was — a deferral that silently did not happen looks exactly
like one that did nothing.

| Variable | Default | Effect |
|---|---|---|
| `enable_late_materialization` | true | Connection-local SQL master setting; also YAML `sirius.operator_params`. |
| `late_materialization_min_boundaries` | 4 | Port crossings a ride must save. |
| `late_materialization_min_value_x_boundaries` | 128 | Net bytes/row TIMES crossings saved — value and crossings trade off, so this is the floor that matters. |
| `late_materialization_count_defer` | false | Count-on-deferred (below). |
| `late_materialization_min_value_compressed` | 1 | Separate floor for compressed origins; matches the ordinary floor by default. |

All entries are connection-local SQL settings, also accepted under YAML
`sirius.operator_params`. Integer thresholds must be nonnegative. Each query retains its own
immutable snapshot; `RESET` restores the startup default and `SET GLOBAL` is rejected. The
former `SIRIUS_EXP_LATE_MAT_*` environment controls in this table are no longer read.

## What a deferral is

**A pair of instructions, installed together or not at all.** The scan stops emitting the
values; the consumer puts them back. Either half alone is a wrong answer, so
`planner::install_deferral` writes both or neither. (Count-on-deferred, below, is the one
exception: when NOTHING downstream reads the values — every reader only counts — there is no
"putting them back" to do, so that deferral installs a single half by design, not by omission.)

Between the two ends the deferred columns ride as ordinary data: a rowid at the FIRST deferred
position and 1-byte placeholders at the rest. Arity and positions are preserved, so every
operator in between sees the shape it expected and needs to know nothing about any of this.

**The two ends speak different coordinate systems.** A join widens and reorders the table, so
both halves carry their own schema and positions, and the consumer matches a batch by its WHOLE
schema — materializing against the wrong batch would read arbitrary rows of the pinned table.
`port_materialize_directive` (`defer_directive.hpp`) carries only that schema and the origins it
was installed for — no producer or operator id. The schema match is the entire identity check.

The match is exact at the deferred positions: the rowid and placeholder types. Everywhere else a
column may also arrive in a strictly narrower carrier of its expected type (`can_restore_to`). The
expected schema is the port input's DECLARED one, and batches legitimately arrive narrower than
declared. A grouped SUM over `DECIMAL(7,2)` emits `DECIMAL64` partials where DuckDB declares
`DECIMAL(38,2)`, and a pin narrows integer columns chunk by chunk. Exact equality there declined the
deferral's own batch, and TPC-DS q68 returned `c_first_name` as its rowid. A batch that carries the
rowid and placeholders but still does not match is a deferred batch nobody will restore, so the
port throws (`check_port_batch_is_not_orphaned`) instead of declining it.

That sounds thinner than it is. Two structurally identical batches from different producers can
only collide at a PORT that has more than one producer feeding it — and `trace_through`'s switch
(`late_mat_plan_pass.cpp`) gives ride-preserving handling to only PARTITION, CONCAT, HASH_JOIN,
DYNAMIC_FILTER, the two group-by shapes, TOP_N/MERGE_TOP_N, FILTER, and PROJECTION. Every other
operator type — UNION, CROSS_PRODUCT, and every join variant except HASH_JOIN (NESTED_LOOP_JOIN,
BLOCKWISE_NL_JOIN, PIECEWISE_MERGE_JOIN, IE_JOIN, POSITIONAL_JOIN, ASOF_JOIN) —
falls to the walk's default (`return step::reads()`), which ends any ride there: no rowid crosses
a UNION or a non-hash join, so neither can converge two independently-deferred batches on one
port. HASH_JOIN is therefore the only multi-producer operator a ride can cross — which is exactly
the self-join / two-scans-of-one-table case — and it is handled by the RIDER mechanism, not by
hoping schemas differ: `install_rider` (`late_mat_plan_pass.cpp`) requires the merged directive's
`expected_schema` to match the existing one at every position except the new rider's own, and
`port_materialize_directive::valid()` re-checks self-consistency and position collisions before
the merge is accepted. Two scans converging at one port get ONE directive with each side's rowid
at its own fixed position — disambiguated structurally, not by a runtime schema coincidence.

## Which columns, and how far

`planner::analyze_column_lifetimes` walks up from the scan and asks, per column: which operator
first reads its CONTENT, and how many PORT crossings did it cross to get there? A crossing is
counted when the operator being left is a pipeline sink; a filter or projection hands its
columns on inside one pipeline and a wide column rides past it for free.

**The walk fails closed.** Any operator shape it does not model reads everything, which can only
end a ride early.

`sirius_physical_dynamic_filter` needs the values of columns registered in its consumer channel, even when no filter has been published yet. Registration is complete before lifetime analysis. `trace_through` matches `planned_target_columns()` against each column's current endpoint input position, after any projection, filter or join remapping.

Registered targets end their deferred ride at that endpoint; an unscoped producer ends every column's ride there. A profitable deferral may still restore values immediately before the endpoint executes. Untargeted payload can continue through a scoped endpoint, and an endpoint with no consumer or no registered producers is transparent.

Two things then decide whether the ride is taken:

- **It has to repay.** Value per row and crossings saved TRADE OFF — a thin ride over many
  crossings can pay where a fat one over few does not — so what is weighed is their product.
- **It must not sit above a fan-out.** A join emits one scan row once per match, so a port above
  one gathers a row set larger than the scan produced. The walk tracks whether a join below a
  column multiplied the rows and whether a reduction has undone it, and a port that is still
  fanned out is refused. This is the difference between a ride that wins and one that costs
  more than an order of magnitude.

One bundle installs per scan (one rowid rides), and arbitration is widest-wins.

A consumer carries one ride as well. When two scans' bundles land at the same consumer, the scan that installs first owns it and the other can only join as a rider (below). The scan manager therefore visits scans in order of what their own bundle would save, net bytes per row times port crossings, largest first, instead of the order the plan lists them. A scan that finds its consumer already taken is offered to the rider pass rather than refused. DuckDB v2 lists q10's `nation` scan before `customer`, because it joins nation to customer first; without the ordering, nation's one-column ride claimed the consumer and customer's five wide columns were materialized early.

## Riding through a group-by, and riders

If the deferred columns are the GROUP BY keys, the sound stop is the aggregate's input — which
is the join output, one row per match. Grouping by the rowid instead moves the materialization
to the aggregate's OUTPUT, one row per group. That reduction is also what clears the fan-out,
which is why it is the shape that pays.

**Why the answer does not change:** the ride is admitted only when a column that rides REAL is
proven distinct over the whole pinned table AND is a group key at every ridden aggregate. Each
group is then exactly one row of that table, so every row of a group carries the same rowid. A
deferred column that is itself unique proves it just as well.

The same argument is why a partition ABOVE a local aggregate may hash a riding key while a
partition below a JOIN may not. A rowid is a bijective relabelling of a proven-unique column, so
equal values on THIS side really do still imply equal rowids — that alone would not break a
partition hashing only this side. What breaks it is the OTHER side of the join: it still hashes
the real value, since it is not the side the deferral was proven against, so a row pair that
matches on value can land in different partitions once one side is rehashed by rowid and the
other is not. Equal keys must land in one partition, and a rowid does not preserve that agreement
across the two sides. That narrow exception is the difference between a fast query and a wrong
one.

Two pinned tables can materialize at one consumer: each **rider** carries its own rowid and
origins, because a rowid means nothing outside the table it indexes. A rider is admitted either
by its own columns being distinct, or by meeting the ride's scan on the two sides of one
equality condition with its side proven distinct. It is weighed at "any saving at all" — the
ride it joins has already paid the crossing, so a rider repays only its own rowid.

## Proving a column distinct, at pin time

Established once, at pin time, in two stages (`late_mat::unique_probe`): per chunk, no nulls
with distinct count equal to row count and pairwise disjoint ranges; then, exactly, for what the
ranges leave undecided, by sorting the concatenated chunks and counting runs. The exact stage is
load-bearing rather than a fallback, because chunk ranges usually overlap.

The same facts also serve joins: with `pin_table_prove_unique_keys` (on by default), a pinned
parquet column proven distinct counts as a unique build key. The pin observes every integer and
string column (and every other column of a table under one million rows) of a parquet pin, and of
a native table's pin when late materialization is on; a native table's join takes its PRIMARY KEY
instead. A string column of a larger table, such as TPC-DS `customer.c_customer_id`, stays in the
running while each of its chunks holds no value twice; a fact table's flags and comments repeat
within a chunk and are refused there. An unsorted chunk is sorted on the spot, its first million
rows before the rest where it holds two million or more, so a value repeated
within a chunk refuses the column at once; a repeat across chunks is caught only by the exact
stage's final check. That sort is optional: the pin reserves
GPU memory for it first, and a column whose sort cannot be reserved, or fails, simply gets no proof
while the pin goes on. See
[Pin-Proven Unique Join Keys](optimizations.md#pin-proven-unique-join-keys).

The exact stage is bounded in bytes, across all the columns it retains together, by
`pin_table_unique_exact_max_bytes` (default 10% of the GPU memory space capacity), which replaces
the former row cap `SIRIUS_EXP_LATE_MAT_EXACT_MAX_ROWS`. Each retained chunk holds a GPU
reservation. The stage holds the retained chunks, the concatenation of one column and its sorted
copy at once, so its peak is about three times the cap, on top of the pin itself. When the cap,
the free GPU memory or a reservation is short, integer columns keep their check ahead of the
others (a non-integer column is a candidate only while its table is small or, for a string, while
no chunk repeats a value, so it must not crowd out an integer key and then be refused itself),
then earlier columns ahead of later ones: a copy
gives up the retained copies of lower priority to make room, and the columns that lose theirs stay
UNKNOWN. A copy that fails has the same effect, and the pin goes on.

**Absence of a fact means UNKNOWN, never "not unique."** A false positive would collapse
distinct groups into one — wrong answers, not slow ones. Facts attach to the pinned entry BY
NAME, since a re-pin that merges columns would make a positional attach mark the wrong one.

## Filtered scans, and count-on-deferred

A filtered batch is no longer the chunk's rows in order, so the rowid comes from the surviving
row positions, taken from the same mask the scan filters with.

**A batch off a compressed pin can be restricted twice.** The fused decode drops rows while
decoding (see [Compressed Pinning](compressed-pinning.md)), and whatever conjuncts it could not
carry are evaluated again on what it kept. Each stage reports positions in ITS OWN input, so the
second stage's positions index the first stage's output rather than the chunk, and the pin-order
rowid is only right once the two are composed — `compose_survivors`
(`sirius_gpu_scan_operator.cpp`) gathers the decode's list by the residual's.

The decode reports its half because it is asked to: a split carrying a deferral sets
`late_mat_wants_survivors`, which `prepare_for_processing` turns into
`decompression_pushdown_scan::with_survivor_reporting()`, and the decode then expands the
selection mask it already balloted into an ascending INT32 index list
(`pushdown_outcome::survivor_rows`). Off a deferring scan the decode does neither, so the cost is
one index-list expansion plus 4 bytes per surviving row, paid only where a ride uses it.

Admitting the shape is not the same as it paying. On TPC-H SF1000 (`bench/sf1000-repro`) it
turns 84 structural refusals into ordinary policy decisions, and most of the newly reachable
candidates are still withheld because a partition hashes them or refused on the
value-times-crossings floor. The one that pays is q10's `customer` scan: it now defers five
columns to the result collector on the group-by-rowid ride keyed by `c_custkey`, and q10 drops
from 0.382 s to 0.215 s. Every other query is within noise, and suite time goes from 3.938 s /
3.924 s to 3.771 s / 3.759 s (−4.3%, same build and machine, alternating runs).

Both directions fail closed. A decode that compacted without accounting for its survivors throws
rather than emit a rowid, at `prepare_for_processing` and again at substitution; a survivor list
whose length does not match the rows handed on throws too. A scan whose INGESTIBLE cannot report
survivors (the duckdb-native one filters with a plain select) is still refused at install, since
the residual half would have nothing to say.

Admission asks the port's own resolver (`resolve_pinned_layout` / `resolve_pinned_column`) about
every deferred origin, primary bundle and riders alike, before it installs anything. Pinning
narrows each chunk from its own range, so one column can be INT8 in one chunk and INT32 in the
next; the port reads a deferred column at one width, so such a column is declined at plan time
rather than failing at the port after the scan gave its values up.

A deferring split never hands its freshly decoded table straight out of the cached wrapper.
Substitution allocates the rowid after that point, so a direct steal would leave an
out-of-memory retry nothing to re-read; the split takes the view-backed path and the wrapper keeps
the decoded table until substitution commits.

Dynamic membership filters do not meet a deferral during decode: `sirius_gpu_scan_operator::decode_consumer` is null once a deferral is installed, and `prepare_for_query` installs every deferral, riders included, before it builds any provider, so the scan's dynamic-filter endpoint applies those filters after substitution instead. Should a deferring scan's decode remove rows without reporting its survivors, `execute` fails with a named internal error, before any filtering or projection, rather than addressing rows the batch no longer holds.

With the internal resident Parquet checkpoint enabled, the scan can apply membership masks before substitution. It checks the original materialized row count against the chunk origin before any mask, then selects original positions with the same conjunction used for the payload. Substitution forms each rowid from the origin offset plus that selected position, including when all deferred output columns were elided. The scan keeps the ordinary owned output representation. The placement flag is true by default.

Port restoration changes values, not rows, so it keeps the payload it restores: its dynamic type, original batch IDs, preferred device, partition index and scan receipt (see [Dynamic Filters](dynamic-filters.md#scan-receipts-and-decode-history)).

A column every reader only COUNTs needs no far end at all: `install_count_deferral` is the one
deferral with a single half, admitted only over pinned columns with no nulls. Off by default.

## Known limits

- A column an outer join could null is withheld: a null rowid must materialize a null, which the
  materializer does not do yet.
- A nullable PINNED SOURCE column is admitted for any origin whose gather path propagates
  validity, which is now every one of them. The uncompressed shapes (single-batch, multi-batch
  fixed-width, multi-batch variable-width) do it natively. A COMPRESSED origin does it through
  the validity sidecar compression stores beside each column's plan tree: the count is readable
  from the `.hpln` header without decoding (`simpatico::column_null_count`), so the install gate
  can tell "no nulls" apart from "unknown", and the decode routes reattach the mask
  (`materialize.cpp`'s `attach_selected_validity`). The two COMPACTING routes gather the stored
  bitmask by the same rows they selected the values by — the mask describes the whole chunk while
  a compacted output holds only the selection, so copying it verbatim would pair each value with
  another row's validity. A chunk carrying no blob still answers nothing and is refused.
- A compressed origin cannot skip its decode — the scan substitutes on the FINISHED output, so a
  deferred column from a compressed pin is decompressed and then discarded. A deferring scan's
  decode also gives up dynamic membership compaction (`decode_consumer` withholds the probes),
  although the decode's survivor reporting above is what lifting that would need.
- Deferred-value widths are ESTIMATED for variable-width columns, not measured, and the error runs
  both ways: underestimating a wide column can refuse a bundle that would have qualified, but
  overestimating a short one can just as easily admit a bundle that does not actually repay (a
  handful of short strings can clear the floor on the estimate while saving fewer bytes/row than
  the measured value would show). The real fix is measuring the width — the scan already has the
  offsets for it.
- **Host-tier pins are refused**, not just unpinned scans: `install_late_materialization`
  declines on tier, and `resolve_pinned_layout`/`resolve_pinned_column` refuse independently at
  the far end. Supporting them would mean staging a chunk back to the device per gather, so the
  ride would have to repay a host round trip rather than a device read.
- **A non-pinned scan cannot defer at all.** A fresh parquet or DuckDB-native read consumes its
  decoded batch, so there is nothing for the port to gather from. Deferring against a file would
  mean a rowid addressing a file offset and a re-read per gather — the shape classic disk-based
  late materialization takes, and a different cost model from this one, whose floors are
  calibrated against a device-memory gather.
- **A pin's lifecycle is `pin_table`/`unpin_table`, not the downgrade executor** — pinned entries
  are not spilled to reclaim memory the way ordinary data batches are, so a chunk backing an
  installed deferral does not move tiers mid-query on its own. `unpin_table` and a replacing re-pin
  remove the old entry from the registry immediately, but do not revoke queries that already
  acquired it: each handle identifies that exact entry weakly, and resolution promotes it to an
  owning lease for the whole deferred gather. The old entry expires after its last serving query
  releases it, while a new query sees only the replacement (or no pin). Column merges also build
  a replacement entry privately and publish it with a fresh handle and generation
  (`pin_entry_handle`, `column_origin.hpp`); they do not mutate the previous entry's metadata or
  invalidate its handle. A failure before publication leaves the previous entry intact. SQL pin
  operations require exclusive maintenance, and the direct column-merge API rejects a merge
  while readers retain the existing entry. A consumer resolving an expired or
  generation-mismatched origin gets `nullopt`, never a dangling pointer and never an entry later
  installed under the same name. Fail-closed here means the PORT THROWS, not that the query quietly
  re-reads: by that point the scan has emitted rowids in place of values, so no local fallback is
  possible.
- **A compressed chunk on a multi-GPU pin is refused.** Its decode runs on the GPU that holds
  it, against a selection that lives on the consumer's; the installer declines such a pin
  rather than stage the selection across, and the query runs as an ordinary scan. (Compressed
  origins are refused on nullability grounds today anyway, above.) A pin whose chunks have no
  recorded placement is refused the same way, since a consumer on another GPU could not reach
  them. `materialize_remote_batch` still refuses such a batch if one reaches it, as an internal
  error: by then the scan has emitted rowids, so there is nothing to fall back to.

## More than one GPU

A pin is spread round-robin over every GPU memory space, one coalesced batch per chunk, and the
port may run on any GPU the scheduler hands its task to. So on a multi-GPU host most pins have
chunks a consumer cannot dereference: pool memory on another device.

Each `batch_source` therefore carries the `memory_space` its chunk lives in (the resolver reads
it off `device_pin_chunk::memory_space` or `pinned_entry::chunk_memory_spaces`), and
`materialize()` treats a batch on another GPU differently (`materialize_remote_batch`):

1. The batch-local gather indices are peer-copied to the owning GPU, on a stream of that GPU's
   memory space, ordered behind the consumer's selection build by an event.
2. The gather runs THERE, with the owner's allocator, so only the surviving rows are produced.
3. The gathered column is rebuilt on the consumer's GPU buffer by buffer (data, validity,
   children, recursively — any dtype crosses), ordered behind the owner's gather by an event.
4. The owner's temporaries are freed on the owner's stream only after an event records that the
   consumer's copies have been enqueued.

Both transfers use Sirius's shared byte-copy utility (`memory::enqueue_device_copy`). Each direction requests access to its actual source pool: the consumer's pool for indices and the owner's pool for gathered buffers. A successful grant selects `cudaMemcpyPeerAsync`; unavailable access selects explicit GPU -> pinned HOST -> GPU copies using managed HOST blocks for the entire transfer. Each leg is submitted as a batch where supported, with one completion wait per leg. The direct path stays asynchronous, while staging completes before returning. Existing selection-ready and gather-ready events order the stream that actually reads each source. Exceptions drain both participating streams while the borrowed selection and pinned source still exist; normal completion reports ordering failures instead of discarding them.

What crosses is the size of the selection, not the chunk. A remote batch forces the canonical path (per-batch selections), because the one-pass raw gather dereferences every batch from the consumer's GPU. HOST staging space is borrowed from the task's configured memory resources; it is required only when a remote transfer needs staging.

The `[multi_gpu]`-tagged cases in `test_materialize.cpp` and `test_late_mat_deferred_query.cpp`
exercise this with a batch pinned on GPU 1 and a consumer on GPU 0, and the latter also pins the
table compressed across both GPUs to show the installer declines and the query still comes back
right; `run_unit_tests.py`'s `late_mat` step runs them with every GPU visible.

## Results

GB300, TPC-H SF1000, unpatched libcudf, GPU-pinned, `SIRIUS_EXP_FUSED_SCAN_FILTER=1` held on in
both arms, best-of-3, 22/22 byte-identical validated vs DuckDB CPU. The suite gain is q9 and
q10; no other query moves outside noise.

| | Suite | q9 | q10 |
|---|---|---|---|
| Gate off | 7.3911 s | 0.8481 s | 0.4991 s |
| Gate on | **7.0031 s** | **0.7611 s** | **0.2250 s** |

## Where the code is

| Piece | File |
|---|---|
| What a deferral is (the pair, the substituted schemas) | `src/late_mat/defer_directive.hpp` |
| Whether a bundle is worth deferring, and the floors | `src/late_mat/defer_policy.hpp` |
| How long each scanned column's values are needed | `src/planner/late_mat_plan_pass.cpp` |
| Admission (uniqueness proof, pipelines, riders) | `src/scan_manager/sirius_scan_manager.cpp` |
| Pin-time distinctness proof | `src/late_mat/pin_uniqueness.cpp` |
| Putting the values back | `src/late_mat/port_materialize.cpp`, `materialize.cpp` |
| Reading a pinned entry the way the materializer needs it | `src/scan_manager/late_mat_resolver.cpp` |
